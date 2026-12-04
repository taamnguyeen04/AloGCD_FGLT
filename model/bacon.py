import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD, lr_scheduler
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import sys
sys.path.append('./')
from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits

from util.general_utils import AverageMeter, init_experiment
from util.cluster_and_log_utils import log_accs_from_preds
from util.visualize_utils import generate_eval_visualizations
from config import exp_root
from model.loss import info_nce_logits, SupConLoss, DistillLoss, ContrastiveLearningViewGenerator, get_params_groups
from copy import deepcopy
from sklearn.cluster import KMeans
# from cuml.cluster import KMeans as cuKMeans
from data.cifar import CustomCIFAR100, cifar_100_root
import random
from model.dist_est import dist_est
from model.reg_loss import compute_reg_loss
from model.softconloss import compute_softconloss
import os
import sys

class CE_Head(nn.Module):
    def __init__(self, in_dim, out_dim, use_bn=False, norm_last_layer=True,
                 nlayers=3, hidden_dim=2048, bottleneck_dim=256):
        super().__init__()
        self.apply(self._init_weights)
        self.last_layer = nn.utils.weight_norm(nn.Linear(in_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = nn.functional.normalize(x, dim=-1, p=2)
        logits = self.last_layer(x)
        return logits


def get_mean_lr(optimizer):
    return torch.mean(torch.Tensor([param_group['lr'] for param_group in optimizer.param_groups])).item()


def _teacher_momentum(epoch, epochs, m0=0.996):
    """DINO-style cosine schedule m0 -> 1.0 (teacher cang ve sau cang bao thu)."""
    import math
    return 1.0 - (1.0 - m0) * 0.5 * (1.0 + math.cos(math.pi * epoch / max(epochs, 1)))


@torch.no_grad()
def _ema_update_teacher(teacher_ce, student_ce, m):
    """teacher <- m*teacher + (1-m)*student. Khong gradient, khong optimizer."""
    # foreach: 2 kernel launch cho ca cay tham so thay vi 2*N -> EMA chay moi
    # step nen tiet kiem du ke. Fallback vong for neu foreach khong kha dung.
    params_t = list(teacher_ce.parameters())
    params_s = [p.detach() for p in student_ce.parameters()]
    if len(params_t) == len(params_s) and params_t:
        try:
            torch._foreach_mul_(params_t, m)
            torch._foreach_add_(params_t, params_s, alpha=1.0 - m)
            return
        except Exception:
            pass
    for pt, ps in zip(teacher_ce.parameters(), student_ce.parameters()):
        pt.mul_(m).add_(ps.detach(), alpha=1.0 - m)


def _build_teacher_ce(student_ce, args, device):
    """Dung teacher = copy CE (backbone+head), requires_grad=False, eval mode.

    deepcopy truc tiep thuong du, NHUNG CE_Head dung weight_norm nen module
    deepcopy sap tren torch>=2.1 (non-leaf tensors) -> fallback: deepcopy
    backbone (ViT thuan, an toan) + rebuild head + load_state_dict.
    """
    try:
        teacher_ce = deepcopy(student_ce)
    except RuntimeError:
        bb, head = student_ce[0], student_ce[1]
        teacher_bb = deepcopy(bb)
        teacher_head = CE_Head(in_dim=args.feat_dim, out_dim=args.mlp_out_dim,
                               nlayers=args.num_mlp_layers).to(device)
        teacher_head.load_state_dict(head.state_dict())
        teacher_ce = nn.Sequential(teacher_bb, teacher_head).to(device)
    for p in teacher_ce.parameters():
        p.requires_grad = False
    teacher_ce.eval()
    return teacher_ce


def _log_eval_compact(args, tag, epoch, all_acc, old_acc, new_acc, acc_list,
                      nmi=None, ari=None, breakdown_label='Test'):
    """Log 1 eval round giong style prototail: 1 dong headline greppable
    (`[<tag> EVAL] Epoch N: ...`) + dong shot breakdown many/med/few."""
    h = (2.0 * old_acc * new_acc / (old_acc + new_acc)) \
        if (old_acc is not None and new_acc is not None and (old_acc + new_acc) > 0) else 0.0
    args.logger.info(f'[{tag} EVAL] Epoch {epoch}: All {all_acc:.2f} | Known {old_acc:.2f} | '
                     f'Novel {new_acc:.2f} | H-Score {h:.2f}')
    args.logger.info(
        f'  Shot Breakdown ({breakdown_label}): Known [Many: {acc_list[0]:.2f}, '
        f'Med: {acc_list[1]:.2f}, Few: {acc_list[2]:.2f}] | '
        f'Novel [Many: {acc_list[3]:.2f}, Med: {acc_list[4]:.2f}, Few: {acc_list[5]:.2f}]')
    if nmi is not None or ari is not None:
        nmi_str = f'{nmi:.3f}' if nmi is not None else 'n/a'
        ari_str = f'{ari:.3f}' if ari is not None else 'n/a'
        args.logger.info(f'  Clustering structure: NMI {nmi_str} | ARI {ari_str}')
    return h


def train_dual(ce_backbone, ce_head, cl_backbone, cl_head, train_loader, test_loader, args,
               unlabeled_train_eval_loader=None, labeled_eval_loader=None, calib_eval_loader=None):
    def set_model(train=False, eval=False):
        assert (train ^ eval)
        if train:
            student_ce.train()
            student_cl.train()
        elif eval:
            student_ce.eval()
            student_cl.eval()

    from util.cluster_and_log_utils import set_args_mmf
    set_args_mmf(args, train_loader)

    # ---- LOG / CHẨN ĐOÁN: hạ tầng debug (không đổi huấn luyện) ----
    from model.debug_log import RunDebugger, tensor_stats
    from model import diagnostics as diag
    args.dbg = RunDebugger(args)
    dbg = args.dbg
    _groups = diag.class_group_sets(args)  # chụp nhóm Many/Med/Few 1 lần
    dbg.dump_run_info()
    args.logger.info('[GROUPS] known many/med/few = {}/{}/{} | novel many/med/few = {}/{}/{}'.format(
        len(_groups['k_many']), len(_groups['k_med']), len(_groups['k_few']),
        len(_groups['u_many']), len(_groups['u_med']), len(_groups['u_few'])))
    dbg.event('groups', **{k: sorted(v) for k, v in _groups.items()})
    _dump_epochs = diag.parse_epoch_list(getattr(args, 'dump_feat_epochs', ''), args.epochs)
    if _dump_epochs:
        args.logger.info(f'[DUMP] feature dump at epochs {sorted(_dump_epochs)} -> '
                         f'{os.path.join(args.log_dir, "feats")}')
    if labeled_eval_loader is None:
        # train_labelled_test_trans_loader là biến global tạo ở __main__
        try:
            labeled_eval_loader = train_labelled_test_trans_loader
        except NameError:
            labeled_eval_loader = None
    _prev_protos = None
    args._calib_loader = calib_eval_loader   # tập giữ ngoài (split-conformal), None nếu tắt

    save_path = args.model_dir
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # ----------------------
    # RUN CONFIG BANNER (debug-friendly, prototail style)
    # ----------------------
    try:
        _n_lab = len(train_loader.dataset.labelled_dataset)
        _n_unl = len(train_loader.dataset.unlabelled_dataset)
        _n_test = len(test_loader.dataset)
        _n_unl_eval = (len(unlabeled_train_eval_loader.dataset)
                       if unlabeled_train_eval_loader is not None else -1)
        _unl_freq = getattr(args, 'unl_eval_freq', None)
        args.logger.info("=" * 65)
        args.logger.info("        BACON TRAINING RUN — CONFIG SUMMARY")
        args.logger.info("=" * 65)
        args.logger.info(f"Dataset:          {args.dataset_name} (imb_ratio={args.imb_ratio} | "
                         f"labeled={args.num_labeled_classes} novel={args.num_unlabeled_classes})")
        args.logger.info(f"Backbone:         {getattr(args, 'backbone', 'unknown')} | Views: {args.n_views}")
        args.logger.info(f"Epochs:           {args.epochs} | test_freq={args.test_freq} | "
                         f"est_freq={args.est_freq} | print_freq={args.print_freq} | "
                         f"unl_eval_freq={_unl_freq if _unl_freq is not None else '=test_freq'} | "
                         f"quick_eval_freq={getattr(args, 'quick_eval_freq', None) or 'OFF'}")
        args.logger.info(f"Batch Size:       {args.batch_size} | Workers: {args.num_workers} | LR: {args.lr} | "
                         f"Precision: {'fp16 AMP' if getattr(args, 'fp16', False) else 'fp32'}")
        args.logger.info(f"Seed:             {getattr(args, 'train_seed', '?')} | Early stop: "
                         f"{getattr(args, 'early_stop_patience', 0)} rounds | "
                         f"Time budget: {getattr(args, 'time_budget_hours', 0)}h")
        args.logger.info(f"Train Loaders:    labeled={_n_lab} | unlabeled={_n_unl} | merged={_n_lab + _n_unl}")
        args.logger.info(f"Eval Loaders:     disjoint-test={_n_test} | "
                         f"unlabeled-train-pool={_n_unl_eval if _n_unl_eval >= 0 else 'OFF'}")
        args.logger.info(f"Pseudo Labeling:  "
                         f"{'ACTIVE (mode ' + str(args.pseudo_mode) + ', warmup=' + str(args.pseudo_warmup_epoch) + ')' if args.enable_pseudo_labeling else 'DISABLED'}")
        args.logger.info(f"Novel Pseudo (D2):"
                         f"{'ACTIVE' if getattr(args, 'enable_novel_pseudo', False) else 'DISABLED'}")
        if getattr(args, 'use_parts', False):
            args.logger.info(f"AdaPart:          ACTIVE (M={args.num_slots}, lambda={args.part_lambda} | "
                             f"fused_ce={'ON' if not args.ablate_fused_ce else 'OFF'}, "
                             f"spatial={'ON' if not args.ablate_spatial_loss else 'OFF'}, "
                             f"conf_filter={'ON' if not args.ablate_confidence else 'OFF'}, "
                             f"adaptive_cap={'ON' if not args.ablate_adaptive_capacity else 'OFF'}, "
                             f"concat_eval={'ON' if not args.ablate_concat_eval else 'OFF'})")
        else:
            args.logger.info("AdaPart:          DISABLED")
        args.logger.info(f"Logit Adjust:     {'ACTIVE' if getattr(args, 'use_logit_adjust', False) else 'OFF'} | "
                         f"Teacher: {'ACTIVE (m0=' + str(getattr(args, 'teacher_m0', 0.996)) + ')' if getattr(args, 'use_momentum_teacher', False) else 'OFF'}")
        args.logger.info(f"Base fixes:       F1 reload-aug={'ON' if getattr(args, 'pseudo_reload_aug', False) else 'OFF'} | "
                         f"F2 kmeans n_init={getattr(args, 'kmeans_n_init', 10)} "
                         f"also-CLS={'ON' if getattr(args, 'eval_also_cls', False) else 'OFF'}")
        args.logger.info(f"SPARE:            proto={getattr(args, 'proto_update', 'ema')} "
                         f"(gamma={getattr(args, 'sumcount_gamma', 0.5)}, start ep {getattr(args, 'proto_start_epoch', 30)}) | "
                         f"ownership={'ON' if getattr(args, 'ownership', False) else 'OFF'} "
                         f"(k0={getattr(args, 'own_k0', 5.0)}, eps={getattr(args, 'own_eps', 0.1)}) | "
                         f"mode4={'ON' if getattr(args, 'pseudo_mode', 1) == 4 else 'OFF'} "
                         f"(alpha={getattr(args, 'spare_alpha', 0.05)}, score={getattr(args, 'spare_score', 'max')}, "
                         f"cap={getattr(args, 'spare_cap', 30)}) | birth={'ON' if getattr(args, 'spare_birth', False) else 'OFF'}")
        args.logger.info(f"Diagnostics:      debug_level={getattr(args, 'debug_level', 1)} | "
                         f"swallow={'ON' if getattr(args, 'diag_swallow', False) else 'OFF'} | "
                         f"dump={getattr(args, 'dump_feat_epochs', '') or 'OFF'} | "
                         f"slim_ckpt={'ON' if getattr(args, 'save_slim_ckpt', False) else 'OFF'} | "
                         f"oracle={getattr(args, 'oracle_reroute', 'off')}")
        args.logger.info("=" * 65)
    except Exception as e:
        args.logger.warning(f'[BANNER] skipped: {e}')

    student_ce = nn.Sequential(ce_backbone, ce_head).to(device)
    student_cl = nn.Sequential(cl_backbone, cl_head).to(device)

    # A1 momentum teacher (opt-in): ban copy CE chay cham (EMA), lam dap an on
    # dinh cho cluster loss thay vi student.detach() (thay = tro). set_model()
    # chi bat/tat students -> teacher mai eval, khong doi.
    teacher_ce = None
    teacher_m0 = float(getattr(args, 'teacher_m0', 0.996))
    if getattr(args, 'use_momentum_teacher', False):
        teacher_ce = _build_teacher_ce(student_ce, args, device)
        args.logger.info(f'[TEACHER] Momentum teacher ON (m0={teacher_m0} -> 1.0 cosine).')
    else:
        args.logger.info('[TEACHER] OFF — cluster loss targets = student.detach() (legacy).')

    params_groups_cl = list(cl_head.parameters()) + list(cl_backbone.parameters())
    params_groups_ce = get_params_groups(student_ce)
    optimizer_ce = SGD(params_groups_ce, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    exp_lr_scheduler_ce = lr_scheduler.CosineAnnealingLR(
        optimizer_ce,
        T_max=args.epochs,
        eta_min=args.lr * 1e-3,
    )

    optimizer_cl = SGD(params_groups_cl, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    exp_lr_scheduler_cl = lr_scheduler.CosineAnnealingLR(
        optimizer_cl,
        T_max=args.epochs,
        eta_min=args.lr * 1e-3,
    )
    # AMP fp16 (bat bang --fp16): autocast quanh forward, GradScaler quanh
    # backward/step. Moi loss van tinh o fp32 (upcast sau forward) nen so hoc
    # giong he che do khong AMP. Khi --fp16 khong bat: scaler la passthrough.
    try:  # torch>=2.3: API moi, khong deprecated
        scaler = torch.amp.GradScaler('cuda', enabled=getattr(args, 'fp16', False))
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=getattr(args, 'fp16', False))
    args.current_epoch = 0
    best_test_acc_all_cl = -1
    best_test_acc_old_cl = -1
    best_test_acc_new_cl = -1
    all_acc_test_cl = None
    old_acc_test_cl = None
    new_acc_test_cl = None
    best_unl_acc_all = -1
    best_unl_epoch = -1
    best_epoch = -1
    epochs_since_best = 0  # early-stop counter (test rounds without new best)
    start_epoch = 0  # resume may push forward

    # ----------------------
    # ADAPART MODULE INIT
    # ----------------------
    part_module = None
    part_bank = None
    optimizer_part = None
    optimizer_gate = None
    scheduler_part = None
    scheduler_gate = None

    if getattr(args, 'use_parts', False):
        from model.part_modules import (
            LatentPartModule, PartPrototypeBank,
            compute_spatial_loss, compute_fused_ce_loss,
            compute_margin_confidence, compute_target_capacity,
            compute_dist_adaptive_gate_loss, compute_gate_reg_loss,
        )
        d = args.feat_dim  # 768 for ViT-B (v1 /16 or v2 /14)
        M = args.num_slots
        C = args.num_classes

        part_module = LatentPartModule(dim=d, num_slots=M).to(device)
        part_bank = PartPrototypeBank(
            num_classes=C, num_slots=M, dim=d,
            proto_mode=getattr(args, 'proto_update', 'ema'),
            weight_mode=('ownership' if getattr(args, 'ownership', False) else 'gate'),
            own_k0=getattr(args, 'own_k0', 5.0), own_eps=getattr(args, 'own_eps', 0.1)).to(device)
        # số mẫu thật mỗi lớp (cho nhiễu trong Z); cập nhật lại sau mỗi vòng pseudo
        _cnt0 = {}
        count_labeled_per_class(train_loader.dataset.labelled_dataset, _cnt0)
        part_bank.set_class_counts(_cnt0)
        args.logger.info(f'[AdaPart] bank proto_mode={part_bank.proto_mode} weight_mode={part_bank.weight_mode}')

        # part queries + cl late blocks learnable; gate LR riêng; prototypes EMA-only
        nn.init.constant_(part_bank.gate_logits, -1.0)  # a≈0.27, để fused CE mở dần thay vì sập
        optimizer_part = SGD(part_module.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)
        optimizer_gate = SGD([part_bank.gate_logits], lr=0.01, momentum=0.9)
        # Cho part loss update trực tiếp backbone nó đang đứng (fix dead-gradient)
        from model.backbone import is_late_block_param
        cl_late_params = [p for n, p in cl_backbone.named_parameters()
                          if (is_late_block_param(n, 11) or 'norm' in n) and p.requires_grad]
        if len(cl_late_params) > 0:
            optimizer_part.add_param_group({'params': cl_late_params, 'lr': 0.01})
        scheduler_part = lr_scheduler.CosineAnnealingLR(
            optimizer_part, T_max=args.epochs, eta_min=0.05 * 1e-3)
        scheduler_gate = lr_scheduler.CosineAnnealingLR(
            optimizer_gate, T_max=args.epochs, eta_min=0.01 * 1e-3)

        # MVP default: spatial OFF (harmful: Row4_NoSpatial 53.62 > Row2 52.87).
        # Muốn bật lại phải opt-in rõ ràng: --use-spatial-loss (và không truyền --ablate-spatial-loss).
        if not getattr(args, 'use_spatial_loss', False):
            args.ablate_spatial_loss = True
        # Expose part refs cho test() ngay từ đầu (tránh phụ thuộc scheduler step).
        args._part_module_ref = part_module
        args._part_bank_ref = part_bank

        args.logger.info(f'[AdaPart] Enabled: M={M} slots, C={C} classes, d={d}')
        args.logger.info(f'[AdaPart] Ablations: fused_ce={not args.ablate_fused_ce}, '
                         f'spatial={not args.ablate_spatial_loss}, '
                         f'confidence={not args.ablate_confidence}, '
                         f'adaptive_cap={not args.ablate_adaptive_capacity}, '
                         f'concat_eval={not args.ablate_concat_eval}')


    # Pseudo labeling state (Fine-Grained GCD)
    if args.enable_pseudo_labeling:
        pseudo_iteration = 0
        pseudo_samples_added = 0
        used_pseudo_uq_idxs = set()   # uq_idxs already promoted to labeled, avoid duplicates
        args.pseudo_events = []       # one entry per pseudo update (bias evidence)
        # Ground-truth maps used ONLY for diagnostics (contamination audit),
        # never fed back into training.
        args.uq2true = build_uq_to_true_label(train_loader.dataset.unlabelled_dataset)
        orig_labeled_counts = {}
        count_labeled_per_class(train_loader.dataset.labelled_dataset, orig_labeled_counts)
        labeled_class_counts = dict(orig_labeled_counts)
        pseudo_added_per_class = {}
        args.logger.info("\n[PSEUDO LABELING] Enabled - Mode {mode}".format(mode=args.pseudo_mode))
        args.logger.info("[PSEUDO LABELING] Original labeled distribution: {}".format(
            dict(sorted(orig_labeled_counts.items()))))
        # Novel-door (D2) state: cong tac --enable-novel-pseudo. Tat = known-only nhu cu.
        args._novel_iteration = 0
        args._novel_dim_members = {}  # dim -> set(uq) accepted last novel iter (no-remap guard)
        args._novel_prev_dbi = None   # DBI cau dao: te hon >5% -> skip iter
        # SPARE / oracle state
        args._promoted_labels = {}    # uq -> nhãn pseudo đã promote (mọi cửa)
        args._spare_round = 0
        args._spare_born_dims = {}    # dim novel -> {parent, slot, epoch, size}
        args._spare_prev_groups = None
        args._spare_conf_bar = (float(args.spare_conf_bar) if getattr(args, 'spare_conf_bar', -1) >= 0
                                else _resolve_conf_bar(args))
        if args.pseudo_mode == 4:
            args.logger.info(f"[SPARE] known door: alpha={args.spare_alpha} score={args.spare_score} "
                             f"cap/class={args.spare_cap} max_total={args.spare_max_total} "
                             f"conf_bar={args._spare_conf_bar:.4f} (k/C) | stats include pseudo="
                             f"{args.spare_stats_include_pseudo} | birth={args.spare_birth}")
        if getattr(args, 'enable_novel_pseudo', False):
            args.logger.info("[NOVEL-PSEUDO] Enabled - warmup {w}, freq {f}, max_iters {m}, "
                             "cap/dim {c}, jaccard>={j}, agree>={a}, min_size {s}".format(
                                 w=getattr(args, 'novel_warmup_epoch', 50),
                                 f=getattr(args, 'novel_update_freq', 10),
                                 m=getattr(args, 'max_novel_iterations', 2),
                                 c=getattr(args, 'novel_max_samples', 100),
                                 j=getattr(args, 'novel_jaccard_th', 0.6),
                                 a=getattr(args, 'novel_agree_th', 0.7),
                                 s=getattr(args, 'novel_min_size', 10)))
        else:
            args.logger.info("[NOVEL-PSEUDO] Disabled - known-only selection (D1).")
    # ----------------------
    # RESUME (legacy-checkpoint compatible)
    # ----------------------
    _resume_path = getattr(args, 'resume', '') or ''
    if _resume_path:
        import re as _re
        args.logger.info(f'[RESUME] Loading {_resume_path}')
        _ckpt = torch.load(_resume_path, map_location=device)
        ce_backbone.load_state_dict(_ckpt['ce_backbone'])
        ce_head.load_state_dict(_ckpt['ce_head'])
        cl_backbone.load_state_dict(_ckpt['cl_backbone'])
        cl_head.load_state_dict(_ckpt['cl_head'])
        if part_module is not None and _ckpt.get('part_module') is not None:
            part_module.load_state_dict(_ckpt['part_module'])
        if part_bank is not None and _ckpt.get('part_bank') is not None:
            part_bank.load_state_dict(_ckpt['part_bank'])
        # Epoch: saved value, else parsed from model_epoch<N>.pt filename.
        if 'epoch' in _ckpt:
            start_epoch = int(_ckpt['epoch']) + 1
        else:
            _m = _re.search(r'model_epoch(\d+)\.pt', _resume_path)
            start_epoch = int(_m.group(1)) + 1 if _m else 0
        # Optimizer/scheduler states (new-format ckpts); legacy -> fresh
        # optimizers (momentum reset, documented) + schedulers fast-forwarded.
        for _opt, _key in ((optimizer_ce, 'opt_ce'), (optimizer_cl, 'opt_cl')):
            if _ckpt.get(_key) is not None:
                try:
                    _opt.load_state_dict(_ckpt[_key])
                except Exception as e:
                    args.logger.warning(f'[RESUME] skip {_key}: {e}')
        for _sch, _key in ((exp_lr_scheduler_ce, 'sch_ce'),
                           (exp_lr_scheduler_cl, 'sch_cl'),
                           (scheduler_part, 'sch_part'),
                           (scheduler_gate, 'sch_gate')):
            if _sch is None:
                continue
            if _ckpt.get(_key) is not None:
                try:
                    _sch.load_state_dict(_ckpt[_key])
                except Exception as e:
                    args.logger.warning(f'[RESUME] skip {_key}: {e}')
            else:
                _sch.last_epoch = start_epoch - 1
        # AMP GradScaler state (chi co khi checkpoint da luu voi --fp16)
        if _ckpt.get('scaler') is not None:
            try:
                scaler.load_state_dict(_ckpt['scaler'])
            except Exception as e:
                args.logger.warning(f'[RESUME] skip scaler: {e}')
        # Best scores: restored if present, else re-discovered (old best .pt
        # file stays on disk and is never overwritten by a different epoch).
        best_epoch = int(_ckpt.get('best_epoch', -1))
        best_test_acc_all_cl = float(_ckpt.get('best_all', -1))
        best_test_acc_old_cl = float(_ckpt.get('best_old', -1))
        best_test_acc_new_cl = float(_ckpt.get('best_new', -1))
        if _ckpt.get('current_all') is not None:
            all_acc_test_cl = float(_ckpt.get('current_all'))
        if _ckpt.get('current_old') is not None:
            old_acc_test_cl = float(_ckpt.get('current_old'))
        if _ckpt.get('current_new') is not None:
            new_acc_test_cl = float(_ckpt.get('current_new'))
        if float(_ckpt.get('best_unl_all', -1)) > best_unl_acc_all:
            best_unl_acc_all = float(_ckpt.get('best_unl_all'))
            best_unl_epoch = int(_ckpt.get('best_unl_epoch', -1))
            args.logger.info(f'[RESUME] unlabeled-train best restored: '
                             f'all={best_unl_acc_all:.2f} @ ep{best_unl_epoch}')
        # Teacher must mirror the LOADED student, not the init weights.
        if teacher_ce is not None:
            teacher_ce = _build_teacher_ce(student_ce, args, device)
            args.logger.info('[RESUME] teacher rebuilt from loaded student '
                             '(~1 epoch EMA discontinuity, negligible).')
        # Pseudo counters: skip iters whose window already passed so promoted
        # samples are not duplicated.
        if getattr(args, 'enable_pseudo_labeling', False):
            _pw, _pf, _pm = (getattr(args, 'pseudo_warmup_epoch', 30),
                             getattr(args, 'pseudo_update_freq', 10),
                             getattr(args, 'max_pseudo_iterations', 3))
            pseudo_iteration = sum(1 for i in range(_pm) if _pw + i * _pf <= start_epoch)
        if getattr(args, 'enable_novel_pseudo', False):
            _nw, _nf, _nm = (getattr(args, 'novel_warmup_epoch', 50),
                             getattr(args, 'novel_update_freq', 10),
                             getattr(args, 'max_novel_iterations', 2))
            args._novel_iteration = sum(1 for i in range(_nm) if _nw + i * _nf <= start_epoch)
        args.logger.info(f'[RESUME] start_epoch={start_epoch} best_ep={best_epoch} '
                         f'best_all={best_test_acc_all_cl:.2f}')

    import time as _time
    args._train_t0 = _time.time()

    cluster_criterion = DistillLoss(
        args.warmup_teacher_temp_epochs,
        args.epochs,
        args.n_views,
        args.warmup_teacher_temp,
        args.teacher_temp,
        args=args,
    )

    set_model(eval=True)
    est_count = dist_est(ce_backbone, cl_backbone, ce_head, train_all_test_trans_loader, args)
    set_model(train=True)

    def _save_last_checkpoint(ep):
        if getattr(args, 'no_full_ckpt', False):
            return
        last_dict = {
            'epoch': ep,
            'best_epoch': int(best_epoch),
            'best_all': float(best_test_acc_all_cl),
            'best_old': float(best_test_acc_old_cl),
            'best_new': float(best_test_acc_new_cl),
            'current_all': float(all_acc_test_cl) if all_acc_test_cl is not None else None,
            'current_old': float(old_acc_test_cl) if old_acc_test_cl is not None else None,
            'current_new': float(new_acc_test_cl) if new_acc_test_cl is not None else None,
            'best_unl_all': float(best_unl_acc_all),
            'best_unl_epoch': int(best_unl_epoch),
            'opt_ce': optimizer_ce.state_dict(),
            'opt_cl': optimizer_cl.state_dict(),
            'sch_ce': exp_lr_scheduler_ce.state_dict(),
            'sch_cl': exp_lr_scheduler_cl.state_dict(),
            'sch_part': (scheduler_part.state_dict()
                         if scheduler_part is not None else None),
            'sch_gate': (scheduler_gate.state_dict()
                         if scheduler_gate is not None else None),
            'scaler': (scaler.state_dict()
                       if getattr(args, 'fp16', False) else None),
            'ce_backbone': ce_backbone.state_dict(),
            'ce_head': ce_head.state_dict(),
            'cl_backbone': cl_backbone.state_dict(),
            'cl_head': cl_head.state_dict(),
            'part_module': (part_module.state_dict()
                            if part_module is not None else None),
            'part_bank': (part_bank.state_dict()
                          if part_bank is not None else None),
            'args_backbone': getattr(args, 'backbone', 'unknown'),
        }
        last_path = os.path.join(save_path, 'model_last.pt')
        torch.save(last_dict, last_path)
        args.logger.info(f'[CHECKPOINT] Saved last checkpoint to {last_path} (epoch {ep + 1}/{args.epochs}).')


    for epoch in range(start_epoch, args.epochs):
        args.current_epoch = epoch
        # A1: momentum theo lich cosine (chi dung khi teacher bat)
        args._teacher_m = _teacher_momentum(epoch, args.epochs, teacher_m0)
        loss_record_ce = AverageMeter()
        loss_record_cl = AverageMeter()
        ema_purity_record = AverageMeter()
        # Per-component loss meters (debug-friendly epoch summary)
        comp_meters = {name: AverageMeter() for name in
                       ('cls', 'cps', 'reg', 'sup_con', 'contrastive',
                        'fused', 'spatial', 'gate_reg', 'dist_gate')}
        # bộ đếm debug theo epoch
        _dbg_ep = {'n_lab': 0, 'n_unl': 0, 'unl_pred_novel': 0, 'unl_conf_sum': 0.0,
                   'att_ent': None, 'att_n': 0, 'nan_batches': 0}
        _proto_start = min(int(getattr(args, 'proto_start_epoch', 30)), args.epochs - 1)
        _use_sumcount = part_bank is not None and getattr(args, 'proto_update', 'ema') == 'sumcount'
        _use_own = part_bank is not None and getattr(args, 'ownership', False)
        if _use_sumcount and epoch > _proto_start:
            part_bank.decay_sumcount(float(getattr(args, 'sumcount_gamma', 0.5)))
        if _use_own:
            part_bank.refresh_ownership()
        _ep_t0 = _time.time()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        for batch_idx, batch in enumerate(pbar):
            images_, class_labels, uq_idxs, mask_lab = batch
            mask_lab = mask_lab[:, 0]
            class_labels, mask_lab = class_labels.cuda(non_blocking=True), mask_lab.cuda(non_blocking=True).bool()
            images = torch.cat(images_, dim=0).cuda(non_blocking=True)

            from model.backbone import (forward_blocks_from,
                                             forward_frozen_prefix,
                                             split_cls_patches)
            # Toan bo forward chay trong autocast fp16 khi --fp16 (phan lon
            # compute la frozen prefix + teacher, deu khong luu activation graph).
            with torch.autocast(device_type='cuda', dtype=torch.float16,
                                enabled=getattr(args, 'fp16', False)):
                # Frozen prefix (blocks < grad_from_block) shared by both branches
                # (identical init + frozen, saves compute). Works for DINOv1/v2.
                x = forward_frozen_prefix(ce_backbone, images, args.grad_from_block)

                ce_out = forward_blocks_from(x, ce_backbone, args.grad_from_block)
                ce_out = ce_backbone.norm(ce_out)
                ce_backbone_feature, _ = split_cls_patches(ce_out, ce_backbone)
                student_out = ce_head(ce_backbone_feature)

                cl_out = forward_blocks_from(x, cl_backbone, args.grad_from_block)
                cl_full = cl_backbone.norm(cl_out)
                cl_backbone_feature, cl_patch_tokens = split_cls_patches(cl_full, cl_backbone)
                cl_proj_feature = cl_head(cl_backbone_feature)

            # Upcast ket qua ve fp32: cac loss ben duoi giuyen dung so hoc fp32
            # giong he 100% voi che do khong AMP (grad van chay qua graph fp16).
            student_out = student_out.float()
            cl_backbone_feature = cl_backbone_feature.float()
            cl_patch_tokens = cl_patch_tokens.float()
            cl_proj_feature = cl_proj_feature.float()

            ####################### COMPUTE LOSS #######################
            pstr = ''
            if teacher_ce is not None:
                # A1: dap an tu teacher cham (on dinh), khong phai student.detach()
                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16,
                                                     enabled=getattr(args, 'fp16', False)):
                    teacher_out = teacher_ce(images)
                teacher_out = teacher_out.float()
            else:
                teacher_out = student_out.detach()

            # clustering, unsup
            cluster_loss = cluster_criterion(student_out, teacher_out, epoch)
            comp_meters['cps'].update(cluster_loss.item(), class_labels.size(0))

            # clustering, sup
            sup_logits = torch.cat([f[mask_lab] for f in (student_out / 0.1).chunk(2)], dim=0)
            sup_labels = torch.cat([class_labels[mask_lab] for _ in range(2)], dim=0)

            # A4 logit-adjust (opt-in): diem cong cho class hiem (tail), tru theo
            # tan suat uoc luong tu dist_est — cung chieu voi softconloss.
            _la = getattr(args, 'est_adjustment', None) \
                if getattr(args, 'use_logit_adjust', False) else None
            if _la is not None:
                sup_logits = sup_logits - _la

            cls_loss = nn.CrossEntropyLoss()(sup_logits, sup_labels)
            comp_meters['cls'].update(cls_loss.item(), class_labels.size(0))

            me_max_loss = compute_reg_loss(student_out, est_count, args)
            comp_meters['reg'].update(me_max_loss.item(), class_labels.size(0))

            pstr += f'cls_loss: {cls_loss.item():.2f} '
            pstr += f'cps_loss: {cluster_loss.item():.2f} '
            pstr += f'reg_loss: {me_max_loss.item():.2f} '
            cluster_loss += args.memax_weight * me_max_loss
            loss_ce = (1 - args.sup_weight) * cluster_loss + args.sup_weight * cls_loss

            # ---- AdaPart losses (appended to loss_ce) ----
            if part_module is not None:
                # Forward: patch_tokens -> part features (B*n_views, M, d)
                r_norm, A = part_module(cl_patch_tokens)

                # 1. Spatial diversity loss on attention maps
                if not args.ablate_spatial_loss and epoch >= 50:
                    loss_spatial, _, _ = compute_spatial_loss(A)
                    loss_ce = loss_ce + 0.05 * loss_spatial
                    pstr += f'spatial: {loss_spatial.item():.2f} '
                    comp_meters['spatial'].update(loss_spatial.item(), class_labels.size(0))

                # 2. Fused CE loss on labeled subset only (using view 0)
                if not args.ablate_fused_ce:
                    B_total = class_labels.shape[0]
                    B_half = B_total // args.n_views
                    r_norm_v0 = r_norm[:B_half]           # (B, M, d) view 0
                    mask_lab_v0 = mask_lab[:B_half]

                    if mask_lab_v0.sum() > 0:
                        g_part, _, a = part_bank(r_norm_v0)

                        # Fused with global logits (normalized to same scale)
                        g_global_v0 = student_out[:B_half]
                        fused_labels = class_labels[:B_half][mask_lab_v0]

                        loss_fused, g_fused = compute_fused_ce_loss(
                            g_global_v0[mask_lab_v0],
                            g_part[mask_lab_v0],
                            fused_labels,
                            lambda_part=args.part_lambda,
                            tau=args.tau_c,
                            est_adjustment=(getattr(args, 'est_adjustment', None)
                                            if getattr(args, 'use_logit_adjust', False)
                                            else None),
                        )
                        loss_ce = loss_ce + loss_fused
                        pstr += f'fused_ce: {loss_fused.item():.2f} '
                        comp_meters['fused'].update(loss_fused.item(), class_labels.size(0))
                        
                        gate_max = a.max(dim=-1)[0].mean().item()
                        pstr += f'gate_max: {gate_max:.2f} '

                        # Gate regularization (v1). Với --ownership trọng số slot là
                        # eps+Z (buffer, không học) -> bỏ L_gate và L_cap.
                        if not _use_own:
                            loss_gate, _, _ = compute_gate_reg_loss(a)
                            loss_ce = loss_ce + 0.05 * loss_gate
                            comp_meters['gate_reg'].update(loss_gate.item(), class_labels.size(0))

                        # Distribution-adaptive gating
                        if (not _use_own) and not args.ablate_adaptive_capacity and est_count is not None:
                            pi_hat = est_count.detach().clone().float().to(device)
                            M_target = compute_target_capacity(pi_hat, args.num_slots)
                            loss_dist = compute_dist_adaptive_gate_loss(a, M_target)
                            loss_ce = loss_ce + 0.05 * loss_dist
                            pstr += f'dist_gate: {loss_dist.item():.2f} '
                            comp_meters['dist_gate'].update(loss_dist.item(), class_labels.size(0))

                optimizer_part.zero_grad()
                optimizer_gate.zero_grad()
                optimizer_ce.zero_grad()
                optimizer_cl.zero_grad()
                scaler.scale(loss_ce).backward(retain_graph=True)
                # loss_ce chứa fused CE -> grad đi vào ce + part queries/gate + cl late blocks.
                # Giữ grad cl lại, cộng dồn loss_cl bên dưới rồi mới step một lần.
                loss_record_ce.update(loss_ce.item(), class_labels.size(0))
            else:
                loss_record_ce.update(loss_ce.item(), class_labels.size(0))
                optimizer_ce.zero_grad()
                scaler.scale(loss_ce).backward()
                scaler.step(optimizer_ce)
                if teacher_ce is not None:
                    _ema_update_teacher(teacher_ce, student_ce, args._teacher_m)

            # --- prototype update (after warmup) ---
            # ema (v1): EMA theo batch + cửa sổ novel conf>0.7 ở epoch 30–60
            # sumcount (SPARE): tổng/đếm, chỉ mẫu labeled + đã promote (mask_lab)
            ema_start = _proto_start
            if part_module is not None and epoch >= ema_start:
                with torch.no_grad():
                    B_half = class_labels.shape[0] // args.n_views
                    r_v0 = r_norm[:B_half].detach()
                    lab_v0 = class_labels[:B_half]
                    mask_v0 = mask_lab[:B_half]

                    # Known class (labeled + promoted)
                    if mask_v0.sum() > 0:
                        if _use_sumcount:
                            part_bank.update_sumcount(r_v0[mask_v0], lab_v0[mask_v0])
                        else:
                            part_bank.update_ema(r_v0[mask_v0], lab_v0[mask_v0])
                    if _use_own and batch_idx > 0 and \
                            batch_idx % max(1, int(getattr(args, 'own_refresh_iters', 20))) == 0:
                        part_bank.refresh_ownership()

                    # Novel class EMA with confidence filtering (chỉ v1/ema)
                    if (not _use_sumcount) and not mask_v0.all() and not args.ablate_confidence:
                        if ema_start <= epoch <= 60:
                            g_fused_all = student_out[:B_half] + args.part_lambda * part_bank(r_v0)[0]
                            novel_mask = ~mask_v0
                            pseudo_pred = g_fused_all[novel_mask].argmax(dim=-1)
                            w = torch.softmax(g_fused_all[novel_mask] / args.tau_c, dim=-1).max(dim=-1)[0]
                            part_bank.update_ema_novel(
                                r_v0[novel_mask], pseudo_pred, w)
                            
                            if novel_mask.sum() > 0:
                                purity = (pseudo_pred == lab_v0[novel_mask]).float().mean()
                                ema_purity_record.update(purity.item(), novel_mask.sum().item())

            loss_cl = 0

            # for CL part
            # represent learning, unsup
            cl_proj_feature = torch.nn.functional.normalize(cl_proj_feature, dim=-1)

            contrastive_logits, contrastive_labels = info_nce_logits(features=cl_proj_feature)
            contrastive_loss = torch.nn.CrossEntropyLoss()(contrastive_logits, contrastive_labels)
            comp_meters['contrastive'].update(contrastive_loss.item(), class_labels.size(0))

            # representation learning, sup
            sup_cl_proj_feature = torch.cat([f[mask_lab].unsqueeze(1) for f in cl_proj_feature.chunk(2)], dim=1)
            sup_con_labels = class_labels[mask_lab]

            if epoch >= args.ce_warmup:
                sup_con_loss = SupConLoss()(sup_cl_proj_feature, labels=sup_con_labels)
                soft_con_loss = compute_softconloss(student_out, cl_proj_feature, sup_con_labels, sup_cl_proj_feature, mask_lab, args)
                loss_cl += ((1 - args.sup_weight) * contrastive_loss + (args.sup_weight / 2) * sup_con_loss)
                loss_cl += (args.sup_weight / 2) * soft_con_loss
            else:
                sup_con_loss = SupConLoss()(sup_cl_proj_feature, labels=sup_con_labels)
                loss_cl += ((1 - args.sup_weight) * contrastive_loss + args.sup_weight * sup_con_loss)
            comp_meters['sup_con'].update(sup_con_loss.item(), class_labels.size(0))

            pstr += f'sup_con_loss: {sup_con_loss.item():.2f} '
            pstr += f'contrastive_loss: {contrastive_loss.item():.2f} '

            # ---- DEBUG: NaN guard + bộ đếm epoch (không đổi huấn luyện) ----
            if dbg.level >= 1:
                _fin = dbg.check_finite(epoch, batch_idx, {
                    'loss_ce': float(loss_ce.item()), 'loss_cl': float(loss_cl.item()),
                    'cls': float(cls_loss.item()), 'cps': float(cluster_loss.item()),
                    'sup_con': float(sup_con_loss.item()),
                    'contrastive': float(contrastive_loss.item())},
                    extra={'n_lab': int(mask_lab.sum()), 'uq_head': uq_idxs[:8].tolist()})
                if not _fin:
                    _dbg_ep['nan_batches'] += 1
                with torch.no_grad():
                    _B2 = class_labels.shape[0] // args.n_views
                    _ml = mask_lab[:_B2]
                    _so = student_out[:_B2].detach()
                    _dbg_ep['n_lab'] += int(_ml.sum())
                    if (~_ml).any():
                        _pu = torch.softmax(_so[~_ml] / 0.1, dim=-1)
                        _cf, _pd = _pu.max(-1)
                        _dbg_ep['n_unl'] += int((~_ml).sum())
                        _dbg_ep['unl_pred_novel'] += int((_pd >= args.num_labeled_classes).sum())
                        _dbg_ep['unl_conf_sum'] += float(_cf.sum())
                    if part_module is not None and batch_idx % max(1, args.print_freq) == 0:
                        _A = A.detach().float()
                        _ent = (-(_A * torch.log(_A + 1e-8)).sum(-1) /
                                np.log(max(_A.shape[-1], 2))).mean(0).cpu()
                        _dbg_ep['att_ent'] = _ent if _dbg_ep['att_ent'] is None else _dbg_ep['att_ent'] + _ent
                        _dbg_ep['att_n'] += 1
            if dbg.level >= 2 and batch_idx % max(1, args.print_freq) == 0:
                _ts = {'student_out': tensor_stats(student_out),
                       'cl_proj': tensor_stats(cl_proj_feature)}
                if part_module is not None:
                    _ts['r_norm'] = tensor_stats(r_norm)
                    _ts['attn_max'] = tensor_stats(A.max(-1)[0])
                args.logger.info(f'[DBG-TENSOR] ep{epoch} b{batch_idx}: {_ts}')
                dbg.event('tensor_stats', batch=int(batch_idx), **_ts)

            loss_record_cl.update(loss_cl.item(), class_labels.size(0))
            if part_module is not None:
                # Cộng dồn grad contrastive vào grad part đã có, rồi step cả 4 optimizer một lần.
                # Không zero_grad ở đây vì đã zero trước loss_ce.backward().
                scaler.scale(loss_cl).backward()
                scaler.step(optimizer_ce)
                scaler.step(optimizer_cl)
                scaler.step(optimizer_part)
                if not _use_own:
                    # --ownership: gate_logits không nhận gradient; GradScaler (fp16)
                    # sẽ assert nếu step optimizer không có grad -> bỏ qua.
                    scaler.step(optimizer_gate)
                scaler.update()
                if teacher_ce is not None:
                    _ema_update_teacher(teacher_ce, student_ce, args._teacher_m)
            else:
                optimizer_cl.zero_grad()
                scaler.scale(loss_cl).backward()
                scaler.step(optimizer_cl)
                scaler.update()

            if batch_idx % args.print_freq == 0:
                pbar.set_postfix({
                    'loss_ce': f"{loss_ce.item():.4f}", 
                    'loss_cl': f"{loss_cl.item():.4f}", 
                    'metrics': pstr.strip()
                })
            # Detached-run friendly progress line (greppable trong log.txt)
            if batch_idx % max(1, args.print_freq * 5) == 0:
                args.logger.info(
                    f'Epoch {epoch} progress {100.0 * (batch_idx + 1) / max(1, len(pbar)):.0f}% '
                    f'[{batch_idx + 1}/{len(pbar)}] loss_ce={loss_ce.item():.3f} '
                    f'loss_cl={loss_cl.item():.3f} '
                    f'lr_ce={optimizer_ce.param_groups[0]["lr"]:.5f} '
                    f'lr_cl={optimizer_cl.param_groups[0]["lr"]:.5f}')

        _ep_time = _time.time() - _ep_t0
        _elapsed_min = (_time.time() - args._train_t0) / 60.0
        _done_eps = max(1, epoch - start_epoch + 1)
        _eta_min = _elapsed_min / _done_eps * (args.epochs - epoch - 1)
        _gpu_peak_gb = 0.0
        try:
            _gpu_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        _comp_str = ' '.join(f'{k}={m.avg:.2f}' for k, m in comp_meters.items() if m.count > 0)
        args.logger.info(
            'Train Epoch: {} Avg Loss_ce: {:.2f} Avg Loss_cl: {:.2f} | '
            'lr_ce {:.5f} lr_cl {:.5f} | epoch_time {:.1f}s | gpu_peak {:.1f}GB | '
            'ETA {:.0f}min'.format(
                epoch, loss_record_ce.avg, loss_record_cl.avg,
                optimizer_ce.param_groups[0]['lr'], optimizer_cl.param_groups[0]['lr'],
                _ep_time, _gpu_peak_gb, _eta_min))
        if _comp_str:
            args.logger.info(f'  Loss Components (epoch avg): {_comp_str}')
        if (epoch % 10 == 0 or epoch == args.epochs - 1) and ema_purity_record.count > 0:
            args.logger.info(f"[EMA-Novel] purity={ema_purity_record.avg:.3f}")

        # ---- DEBUG: tóm tắt epoch ----
        if dbg.level >= 1:
            _ep_rec = {'loss_ce': float(loss_record_ce.avg), 'loss_cl': float(loss_record_cl.avg),
                       'epoch_time_s': float(_ep_time),
                       'comp': {k: float(m.avg) for k, m in comp_meters.items() if m.count > 0},
                       'n_lab_seen': _dbg_ep['n_lab'], 'n_unl_seen': _dbg_ep['n_unl'],
                       'unl_pred_novel_pct': (100.0 * _dbg_ep['unl_pred_novel'] / _dbg_ep['n_unl']
                                              if _dbg_ep['n_unl'] else None),
                       'unl_conf_mean': (_dbg_ep['unl_conf_sum'] / _dbg_ep['n_unl']
                                         if _dbg_ep['n_unl'] else None),
                       'nan_batches': _dbg_ep['nan_batches'],
                       'train_set_size': len(train_loader.dataset)}
            _msg = (f"[DBG-EPOCH] ep{epoch}: train set {_ep_rec['train_set_size']} | batches lab/unl seen "
                    f"{_dbg_ep['n_lab']}/{_dbg_ep['n_unl']} | unlabeled->novel-dim "
                    f"{(_ep_rec['unl_pred_novel_pct'] or 0):.1f}% | unl conf {(_ep_rec['unl_conf_mean'] or 0):.3f}")
            if _dbg_ep['att_n'] > 0:
                _ent = (_dbg_ep['att_ent'] / _dbg_ep['att_n']).tolist()
                _ep_rec['attn_entropy_per_slot'] = _ent
                _msg += ' | attn entropy/slot ' + '/'.join(f'{e:.2f}' for e in _ent)
            if _dbg_ep['nan_batches']:
                _msg += f" | NaN batches {_dbg_ep['nan_batches']} (!)"
            args.logger.info(_msg)
            if part_bank is not None and epoch >= _proto_start:
                try:
                    _bank_rec, _prev_protos = diag.log_bank_stats(part_bank, args, epoch, _prev_protos)
                    _ep_rec['bank'] = _bank_rec
                except Exception as e:
                    args.logger.warning(f'[DBG-BANK] failed: {e}')
            dbg.event('epoch', **_ep_rec)

        if (epoch+1) % args.est_freq == 0:
            set_model(eval=True)
            est_count = dist_est(ce_backbone, cl_backbone, ce_head, train_all_test_trans_loader, args)

        # ---- Quick KMeans eval (nhe) — moi quick_eval_freq epoch ----
        # Chi de theo doi tien do: fit subsample <=15k + 1 dong log, khong
        # checkpoint, khong per-class/chart. Bo qua nhung epoch da co test().
        _qf = getattr(args, 'quick_eval_freq', None)
        if _qf and epoch % _qf == 0 and epoch % args.test_freq != 0:
            set_model(eval=True)
            _q_loader = (unlabeled_train_eval_loader if unlabeled_train_eval_loader is not None
                         else test_loader)
            _q_set = ('unlabeled-train-pool' if unlabeled_train_eval_loader is not None
                      else 'disjoint-test')
            _q_t0 = _time.time()
            with torch.no_grad():
                q_all, q_old, q_new = quick_kmeans_eval(student_cl, _q_loader, args, epoch)
            args.logger.info(
                f'[QUICK-KMEANS] epoch {epoch}: All {q_all:.1f} | Old {q_old:.1f} | '
                f'New {q_new:.1f} | {_time.time() - _q_t0:.1f}s '
                f'(moi {_qf} epoch, subsample <=15k, set={_q_set})')
            set_model(train=True)

        if epoch % args.test_freq == 0:
            args.logger.info('Testing on disjoint test set...')
            with torch.no_grad():
                (all_acc_test_cl, old_acc_test_cl, new_acc_test_cl,
                 acc_list_cl, cl_ind_map, nmi_cl, ari_cl) = test(
                    student_cl,
                    test_loader,
                    epoch=epoch,
                    save_name='Test ACC',
                    args=args,
                    train_loader=train_loader)

            args.logger.info(
                    'Test Accuracies CL: All {:.1f} | Old {:.1f} | New {:.1f}'.format(all_acc_test_cl,
                                                                                      old_acc_test_cl,
                                                                                      new_acc_test_cl))
            _log_eval_compact(args, 'DISJOINT-TEST', epoch, all_acc_test_cl, old_acc_test_cl,
                              new_acc_test_cl, acc_list_cl, nmi_cl, ari_cl,
                              breakdown_label='Test')

            # ------------------------------
            # UNLABELED-TRAIN EVAL (GCD in-distribution protocol)
            # Cluster KMeans tren unlabeled pool cua train split (unl_k + unl_unk,
            # test transform, co GT) — dung de doc ket qua theo protocol GCD
            # chuan (Vaze/SimGCD/BaCon). GT chi dung de tinh metric.
            # ------------------------------
            all_acc_unl, old_acc_unl, new_acc_unl, acc_list_unl, nmi_unl, ari_unl = (None,) * 6
            _unl_freq = getattr(args, 'unl_eval_freq', None)
            _do_unl = (unlabeled_train_eval_loader is not None) and \
                      ((_unl_freq is None) or (epoch % _unl_freq == 0))
            if _do_unl:
                args.logger.info('Testing on unlabeled train pool (GCD in-distribution protocol)...')
                with torch.no_grad():
                    (all_acc_unl, old_acc_unl, new_acc_unl,
                     acc_list_unl, _ind_map_unl, nmi_unl, ari_unl) = test(
                        student_cl,
                        unlabeled_train_eval_loader,
                        epoch=epoch,
                        save_name='Unlabeled-Train ACC',
                        args=args,
                        train_loader=train_loader)
                args.logger.info(
                    'Unlabeled-Train Accuracies CL: All {:.1f} | Old {:.1f} | New {:.1f}'.format(
                        all_acc_unl, old_acc_unl, new_acc_unl))
                _log_eval_compact(args, 'UNLABELED-TRAIN', epoch, all_acc_unl, old_acc_unl,
                                  new_acc_unl, acc_list_unl, nmi_unl, ari_unl,
                                  breakdown_label='Train')

                if all_acc_unl > best_unl_acc_all:
                    best_unl_acc_all = all_acc_unl
                    best_unl_epoch = epoch
                    save_dict_unl = {
                        'epoch': epoch,
                        'best_epoch': int(best_epoch),
                        'best_all': float(best_test_acc_all_cl),
                        'best_old': float(best_test_acc_old_cl),
                        'best_new': float(best_test_acc_new_cl),
                        'best_unl_all': float(all_acc_unl),
                        'best_unl_epoch': int(epoch),
                        'opt_ce': optimizer_ce.state_dict(),
                        'opt_cl': optimizer_cl.state_dict(),
                        'sch_ce': exp_lr_scheduler_ce.state_dict(),
                        'sch_cl': exp_lr_scheduler_cl.state_dict(),
                        'sch_part': (scheduler_part.state_dict()
                                     if scheduler_part is not None else None),
                        'sch_gate': (scheduler_gate.state_dict()
                                     if scheduler_gate is not None else None),
                        'ce_backbone': ce_backbone.state_dict(),
                        'ce_head': ce_head.state_dict(),
                        'cl_backbone': cl_backbone.state_dict(),
                        'cl_head': cl_head.state_dict(),
                        'part_module': (part_module.state_dict()
                                        if part_module is not None else None),
                        'part_bank': (part_bank.state_dict()
                                      if part_bank is not None else None),
                        'args_backbone': getattr(args, 'backbone', 'unknown'),
                    }
                    if not getattr(args, 'no_full_ckpt', False):
                        torch.save(save_dict_unl, save_path + '/model_best_unlabeled.pt')
                    args.logger.info(f'  [*] New best Unlabeled-Train All Acc: '
                                     f'{best_unl_acc_all:.2f} (epoch {best_unl_epoch}) '
                                     + ('-> model_best_unlabeled.pt' if not getattr(args, 'no_full_ckpt', False)
                                        else '(not saved: --no-full-ckpt)'))

            # ---- CHẨN ĐOÁN: bị nuốt theo head CE trên D_U (GT chỉ để đo) ----
            _swallow_head = None
            if getattr(args, 'diag_swallow', False) and unlabeled_train_eval_loader is not None:
                try:
                    with dbg.timer('diag_swallow', log=False):
                        _outU_diag = diag.forward_eval_outputs(
                            unlabeled_train_eval_loader, args,
                            ce_backbone=ce_backbone, ce_head=ce_head)
                        _swallow_head = diag.log_head_swallow(_outU_diag, args, epoch, tag='D_U')
                    dbg.event('swallow_head', **_swallow_head)
                    del _outU_diag
                except Exception as e:
                    import traceback
                    args.logger.warning(f'[SWALLOW-HEAD] failed: {e}\n{traceback.format_exc(limit=3)}')

            # Per-epoch test history (viec 5: novel-tax line ve post-hoc tu JSON,
            # khong parse log). Lazy-init de run cu khong anh huong.
            if getattr(args, '_test_history', None) is None:
                args._test_history = []
            try:
                _h_test = (2.0 * old_acc_test_cl * new_acc_test_cl / (old_acc_test_cl + new_acc_test_cl)) \
                    if (old_acc_test_cl + new_acc_test_cl) > 0 else 0.0
                args._test_history.append({
                    'epoch': int(epoch),
                    'all': float(all_acc_test_cl), 'old': float(old_acc_test_cl),
                    'new': float(new_acc_test_cl),
                    'h_score': float(_h_test),
                    'k_many': float(acc_list_cl[0]), 'k_med': float(acc_list_cl[1]),
                    'k_few': float(acc_list_cl[2]),
                    'u_many': float(acc_list_cl[3]), 'u_med': float(acc_list_cl[4]),
                    'u_few': float(acc_list_cl[5]),
                    'nmi': float(nmi_cl) if nmi_cl is not None else None,
                    'ari': float(ari_cl) if ari_cl is not None else None,
                    'pseudo_total': int(pseudo_samples_added) if args.enable_pseudo_labeling else 0,
                    'unl_all': (float(all_acc_unl) if all_acc_unl is not None else None),
                    'unl_old': (float(old_acc_unl) if old_acc_unl is not None else None),
                    'unl_new': (float(new_acc_unl) if new_acc_unl is not None else None),
                    'unl_k_many': (float(acc_list_unl[0]) if acc_list_unl is not None else None),
                    'unl_k_med': (float(acc_list_unl[1]) if acc_list_unl is not None else None),
                    'unl_k_few': (float(acc_list_unl[2]) if acc_list_unl is not None else None),
                    'unl_u_many': (float(acc_list_unl[3]) if acc_list_unl is not None else None),
                    'unl_u_med': (float(acc_list_unl[4]) if acc_list_unl is not None else None),
                    'unl_u_few': (float(acc_list_unl[5]) if acc_list_unl is not None else None),
                    # chẩn đoán bị nuốt (None nếu không bật)
                    'swallow_head_novel_to_known': (_swallow_head or {}).get('novel_to_known'),
                    'swallow_head_u_few': (_swallow_head or {}).get('novel_to_known_u_few'),
                    'swallow_km_test': (getattr(args, '_last_km_swallow', {}) or {}).get('Test ACC'),
                    'swallow_km_unl': (getattr(args, '_last_km_swallow', {}) or {}).get('Unlabeled-Train ACC'),
                    'cls_only_test': (getattr(args, '_last_cls_only', {}) or {}).get('Test ACC'),
                    'cls_only_unl': (getattr(args, '_last_cls_only', {}) or {}).get('Unlabeled-Train ACC'),
                })
            except Exception as e:
                args.logger.warning(f'[HISTORY] append failed: {e}')
            # ghi ngay (không đợi hết run) để run chết giữa chừng vẫn còn lịch sử
            dbg.save_json('test_history.json', args._test_history)

            # Evaluate and log per-class accuracy
            student_cl.eval()
            per_class_stats, pred_dist = evaluate_per_class_accuracy(
                student_cl, test_loader, args.train_classes, args.num_classes
            )
            log_per_class_stats(per_class_stats, epoch, args)

            # Chart every 10 epochs so bias evolution is visible over time
            if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
                save_per_class_accuracy_chart(per_class_stats, epoch, args)

            student_cl.train()
        
        # Pseudo Labeling Update Logic (Fine-Grained GCD)
        if args.enable_pseudo_labeling and args.pseudo_update_freq > 0:
            warmup = getattr(args, 'pseudo_warmup_epoch', 30)
            should_update = (epoch >= warmup) and ((epoch - warmup) % args.pseudo_update_freq == 0)
            
            if should_update and pseudo_iteration < args.max_pseudo_iterations:
                pseudo_iteration += 1
                # Reset per-iter novel gate summary (events entry takes whatever
                # D2 sets this iter; None = D2 did not run).
                args._novel_gate_summary = None
                args.logger.info("\n" + "="*60)
                args.logger.info(f"[PSEUDO LABELING] Iteration {pseudo_iteration}")
                args.logger.info("="*60)
                
                # Get unlabeled loader
                unlab_loader = DataLoader(
                    train_loader.dataset.unlabelled_dataset,
                    batch_size=256, shuffle=False, num_workers=0
                )
                
                if args.pseudo_mode == 1:
                    # Cach A: best TRAIN-acc (sach). Dung train GT, khong dung test GT.
                    # train_labelled_test_trans_loader la global duoc tao o __main__
                    # (train labelled + test transform, single view).
                    try:
                        lab_loader = train_labelled_test_trans_loader
                    except NameError:
                        lab_loader = DataLoader(
                            train_loader.dataset.labelled_dataset,
                            batch_size=256, shuffle=False, num_workers=0
                        )
                    train_stats = evaluate_train_labeled_per_class_accuracy(
                        student_ce, lab_loader, args.num_labeled_classes)
                    best_class = max(train_stats.keys(),
                                     key=lambda c: train_stats[c]['acc'])
                    best_acc = train_stats[best_class]['acc']
                    if getattr(args, 'mode1_tiebreak', 'first') == 'rotate':
                        # F6: nhiều lớp cùng acc cao nhất -> chọn ngẫu nhiên trong lớp CHƯA chọn lần nào
                        _ties = sorted(c for c in train_stats if train_stats[c]['acc'] >= best_acc - 1e-9)
                        _h = getattr(args, '_mode1_history', [])
                        _fresh = [c for c in _ties if c not in _h]
                        _pool = _fresh if _fresh else sorted(_ties, key=lambda c: (_h.count(c), c))[:1]
                        _rng = np.random.RandomState(int(getattr(args, 'train_seed', 0)) + 7919 * pseudo_iteration)
                        best_class = int(_pool[_rng.randint(len(_pool))])
                        args.logger.info(f"[MODE 1-ROTATE] {len(_ties)} classes tied at train-acc {best_acc:.3f}; "
                                         f"{len(_fresh)} never chosen -> pick class {best_class}")

                    args.logger.info(f"[MODE 1-CachA] Best train class: {best_class} (train-acc: {best_acc:.3f})")
                    # DEBUG: phát hiện "kẹt ở 1 lớp" (nhiều lớp acc=1.0 -> max() luôn trả lớp nhỏ nhất)
                    _n_perfect = sum(1 for c in train_stats if train_stats[c]['acc'] >= 0.999)
                    _hist = getattr(args, '_mode1_history', [])
                    _hist.append(int(best_class))
                    args._mode1_history = _hist
                    _top5 = sorted(train_stats, key=lambda c: -train_stats[c]['acc'])[:5]
                    args.logger.info(f"[MODE 1-DBG] classes with train-acc=1.0: {_n_perfect}/{len(train_stats)} | "
                                     f"top5 {[(c, round(train_stats[c]['acc'], 3)) for c in _top5]} | "
                                     f"history of chosen classes {_hist}")
                    if _hist.count(int(best_class)) > 1:
                        args.logger.warning(f"[MODE 1-DBG] class {best_class} chosen again "
                                            f"({_hist.count(int(best_class))} times) — its unused candidates "
                                            f"are likely exhausted (expect ~0 new samples).")
                    target_class = best_class
                elif args.pseudo_mode == 4:
                    # SPARE: xét MỌI lớp known, phủ quyết theo part (xem model/spare.py)
                    target_class = None
                    args.logger.info("[MODE 4-SPARE] part-wise veto over all known classes")
                elif args.pseudo_mode == 3:
                    # Cach B: class co NHIEU mau high-conf nhat (khong can GT nao).
                    # Tra None khi khong class nao qua san -> SKIP iteration (khong bom rac).
                    bar = _resolve_conf_bar(args)
                    best_class, scores, details, cstats = compute_unsupervised_class_scores(
                        student_ce, unlab_loader, args.num_labeled_classes,
                        min_count=50,
                        conf_bar=bar,
                        min_hi=getattr(args, 'pseudo_min_hi', 10))
                    args.logger.info(f"[MODE 3-CachB] Unlabeled conf dist: "
                                     f"p50={cstats['p50']:.3f} p90={cstats['p90']:.3f} max={cstats['max']:.3f} "
                                     f"(bar={bar:.4f} = k/C, k={getattr(args, 'pseudo_bar_k', 2.0)})")
                    if best_class is None:
                        args.logger.info("[MODE 3-CachB] SKIP iteration: no class has "
                                         f">={getattr(args, 'pseudo_min_hi', 10)} samples "
                                         f"above bar — model not confident enough yet.")
                        target_class = None
                        args._mode3_skip = True
                    else:
                        d = details[best_class]
                        args.logger.info(f"[MODE 3-CachB] Best count class: {best_class} "
                                         f"(n_hi: {d['n_hi']}, n: {d['n']}, "
                                         f"mean_conf: {d['mean_conf']:.3f})")
                        target_class = best_class
                        args._mode3_skip = False
                elif args.pseudo_mode == 0:
                    # Cua known TAT: chi novel (ablation sach). Khong chon, khong audit D1.
                    target_class = None
                    args.logger.info(f"[MODE 0] Known door OFF — novel-only run.")
                else:
                    target_class = None
                    args.logger.info(f"[MODE 2] High confidence threshold across all classes: {args.confidence_threshold}")

                # Collect pseudo labels (Mode 3 skip / Mode 0 -> empty, khong bom rac)
                _spare_log = None
                _pseudo_t0 = _time.time()
                if args.pseudo_mode == 0 or \
                        (args.pseudo_mode == 3 and getattr(args, '_mode3_skip', False)):
                    new_pseudo, newly_used = [], set()
                elif args.pseudo_mode == 4:
                    from model.spare import merge_collapsed_born_dims, spare_known_door
                    args._spare_round += 1
                    _spare_merged = merge_collapsed_born_dims(
                        part_bank, args, args._spare_round,
                        train_loader=train_loader,
                        labeled_class_counts=labeled_class_counts,
                        pseudo_added_per_class=pseudo_added_per_class)
                    with dbg.timer('spare_known_door'):
                        new_pseudo, newly_used, _spare_log = spare_known_door(
                            student_ce, cl_backbone, part_module, part_bank,
                            labeled_eval_loader, unlabeled_train_eval_loader,
                            used_pseudo_uq_idxs, args, epoch, args._spare_round,
                            uq2true=args.uq2true, promoted_labels=args._promoted_labels)
                    if _spare_merged:
                        _spare_log['merged'] = _spare_merged
                        dbg.event('spare_merge', round=int(args._spare_round),
                                  epoch=int(epoch), merged=_spare_merged)
                    dbg.event('spare_round', **_spare_log)
                else:
                    new_pseudo, newly_used = collect_pseudo_labels_from_unlabeled(
                        student_ce, unlab_loader,
                        mode=args.pseudo_mode,
                        target_class=target_class,
                        max_samples=args.max_samples_per_class,
                        threshold=getattr(args, 'confidence_threshold', 0.9),
                        used_uq_idxs=used_pseudo_uq_idxs,
                        top_ratio=getattr(args, 'pseudo_top_ratio', 0.8),
                        max_label=args.num_labeled_classes if args.pseudo_mode == 2 else None
                    )
                    for _s in new_pseudo:
                        _s.setdefault('door', f'known_m{args.pseudo_mode}')
                used_pseudo_uq_idxs |= newly_used

                if args.pseudo_mode == 0:
                    args.logger.info(f"[MODE 0] Known door OFF — skipping known collection.")
                elif args.pseudo_mode in (1, 3):
                    args.logger.info(f"Collected {len(new_pseudo)} pseudo samples for class {target_class}")
                elif args.pseudo_mode == 4:
                    _nb = sum(1 for s in new_pseudo if s.get('door') == 'spare_birth')
                    args.logger.info(f"Collected {len(new_pseudo) - _nb} known pseudo samples (SPARE) "
                                     f"+ {_nb} born-class samples")
                else:
                    args.logger.info(f"Collected {len(new_pseudo)} pseudo samples across classes (th>={getattr(args, 'confidence_threshold', 0.9)})")

                # ---- T0.8: oracle định tuyến lại (GT, CHỈ chẩn đoán) ----
                _oracle_log = None
                if getattr(args, 'oracle_reroute', 'off') in ('perfect', 'noisy') \
                        and unlabeled_train_eval_loader is not None:
                    with dbg.timer('oracle_reroute'):
                        _outU_or = diag.forward_eval_outputs(unlabeled_train_eval_loader, args,
                                                             ce_backbone=ce_backbone, ce_head=ce_head)
                        _known_before = {int(s['uq_idx']) for s in new_pseudo}
                        new_pseudo, _or_samples, _oracle_log = diag.oracle_reroute(
                            _outU_or, new_pseudo, used_pseudo_uq_idxs - _known_before,
                            args.uq2true, args, epoch, args._spare_conf_bar)
                        del _outU_or
                    new_pseudo = new_pseudo + _or_samples
                    used_pseudo_uq_idxs |= {int(s['uq_idx']) for s in _or_samples}
                    dbg.event('oracle', **_oracle_log)

                # ---- Novel door (D2): 1 co duy nhat --enable-novel-pseudo ----
                # Chay SAU cua known, chung used-set (anh known-da-lay thi novel bo qua).
                # Merge vao new_pseudo -> 1 audit + 1 loader update duy nhat.
                new_novel_pseudo = []
                if getattr(args, 'enable_novel_pseudo', False):
                    n_warm = getattr(args, 'novel_warmup_epoch', 50)
                    n_freq = getattr(args, 'novel_update_freq', 10)
                    n_max = getattr(args, 'max_novel_iterations', 2)
                    args._novel_iteration = getattr(args, '_novel_iteration', 0)
                    if epoch >= n_warm and ((epoch - n_warm) % n_freq == 0) \
                            and args._novel_iteration < n_max:
                        args._novel_iteration += 1
                        args.logger.info(f"[NOVEL-PSEUDO] Iteration {args._novel_iteration} "
                                         f"(epoch {epoch})")
                        with dbg.timer('novel_door'):
                            new_novel_pseudo = collect_novel_pseudo_from_unlabeled(
                                student_ce, cl_backbone, unlab_loader,
                                train_loader, args,
                                used_uq_idxs=used_pseudo_uq_idxs)
                        for _s in new_novel_pseudo:
                            _s.setdefault('door', 'novel_km')
                        used_pseudo_uq_idxs |= {s['uq_idx'] for s in new_novel_pseudo}
                    else:
                        args.logger.info(f"[NOVEL-PSEUDO] Skipped (epoch {epoch}: "
                                         f"warmup={n_warm} freq={n_freq} "
                                         f"done={args._novel_iteration}/{n_max})")
                if new_novel_pseudo:
                    args.logger.info(f"Collected {len(new_novel_pseudo)} NOVEL pseudo samples "
                                     f"(+{len(new_pseudo)} known = {len(new_pseudo) + len(new_novel_pseudo)} total)")
                    new_pseudo = new_pseudo + new_novel_pseudo

                # ---------------------------------------------------------
                # GROUND-TRUTH AUDIT of the selected pseudo samples.
                # Diagnostics only — never touches training. Shows how many
                # promoted samples are actually NOVEL-class images (contam-
                # ination) or the WRONG old class (confirmation-bias fuel).
                # ---------------------------------------------------------
                audit = audit_pseudo_samples(new_pseudo, args.uq2true,
                                             num_labeled=args.num_labeled_classes, args=args)
                log_pseudo_audit(audit, pseudo_iteration, target_class, args)

                if new_pseudo:
                    # Update train loader. F1: đọc lại ảnh gốc theo uq_idx (2 view augment thật)
                    _reload_src = (train_loader.dataset.unlabelled_dataset
                                   if getattr(args, 'pseudo_reload_aug', False) else None)
                    train_loader = update_train_loader(
                        train_loader, train_loader.dataset, new_pseudo,
                        reload_source=_reload_src, args=args
                    )
                    pseudo_samples_added += len(new_pseudo)
                    for s in new_pseudo:
                        pseudo_added_per_class[s['label']] = pseudo_added_per_class.get(s['label'], 0) + 1
                        args._promoted_labels[int(s['uq_idx'])] = int(s['label'])
                        s.pop('image', None)   # giải phóng RAM (tensor ảnh không còn dùng)

                    # Labeled-set distribution after injection
                    count_pseudo_into(labeled_class_counts, new_pseudo)
                    log_labeled_distribution(orig_labeled_counts, labeled_class_counts,
                                             pseudo_added_per_class, args)
                    # số mẫu thật mỗi lớp cho Z (gồm mẫu đã promote)
                    if part_bank is not None:
                        part_bank.set_class_counts(labeled_class_counts)
                        if _use_own:
                            part_bank.refresh_ownership()

                # Ghi event MỖI vòng (kể cả vòng không chọn được gì) để debug.
                args.pseudo_events.append({
                    'iteration': pseudo_iteration,
                    'epoch': epoch,
                    'n_selected': len(new_pseudo),
                    'empty': len(new_pseudo) == 0,
                    **audit,   # d1 keys + d2 keys (n_novel_correct / n_known_leakage / ...)
                    # novel gate funnel (None when D2 did not run this iter)
                    'novel_gate': getattr(args, '_novel_gate_summary', None),
                    'spare': _spare_log,
                    'oracle': _oracle_log,
                    'pseudo_seconds': round(_time.time() - _pseudo_t0, 1),
                    'pseudo_samples_total': pseudo_samples_added,
                    **{f'labeled_c{c}': labeled_class_counts.get(c, 0)
                        for c in sorted(set(orig_labeled_counts) | set(labeled_class_counts))},
                })
                dbg.save_json('pseudo_events.json', args.pseudo_events)
                if new_pseudo:
                    save_bias_evidence_chart(args.pseudo_events, pseudo_iteration, args)
                args.logger.info(f"Total pseudo samples added: {pseudo_samples_added} "
                                 f"(this round {len(new_pseudo)}, {_time.time() - _pseudo_t0:.1f}s)")
                args.logger.info("="*60 + "\n")
        
        # Step schedule
        exp_lr_scheduler_ce.step()
        exp_lr_scheduler_cl.step()
        if scheduler_part is not None:
            scheduler_part.step()
        if scheduler_gate is not None:
            scheduler_gate.step()
        if part_module is not None:
            # Giữ refs tươi cho test() (concat eval gate-weighted).
            args._part_module_ref = part_module
            args._part_bank_ref = part_bank

        if epoch % args.test_freq == 0:
            epochs_since_best += 1
        if epoch % args.test_freq == 0 and all_acc_test_cl > best_test_acc_all_cl:

            epochs_since_best = 0  # reset early-stop counter
            best_test_acc_new_cl = new_acc_test_cl
            best_test_acc_old_cl = old_acc_test_cl
            best_test_acc_all_cl = all_acc_test_cl
            best_epoch = epoch

            save_dict_cl = {
                'epoch': epoch,
                'best_epoch': epoch,
                'best_all': float(all_acc_test_cl),
                'best_old': float(old_acc_test_cl),
                'best_new': float(new_acc_test_cl),
                'opt_ce': optimizer_ce.state_dict(),
                'opt_cl': optimizer_cl.state_dict(),
                'sch_ce': exp_lr_scheduler_ce.state_dict(),
                'sch_cl': exp_lr_scheduler_cl.state_dict(),
                'sch_part': (scheduler_part.state_dict()
                             if scheduler_part is not None else None),
                'sch_gate': (scheduler_gate.state_dict()
                             if scheduler_gate is not None else None),
                # AMP scaler state (None khi khong dung --fp16)
                'scaler': (scaler.state_dict()
                           if getattr(args, 'fp16', False) else None),
                'ce_backbone': ce_backbone.state_dict(),
                'ce_head': ce_head.state_dict(),
                'cl_backbone': cl_backbone.state_dict(),
                'cl_head': cl_head.state_dict(),
                # AdaPart states (None when --use-parts off). Old checkpoints
                # lack these keys — loaders must use ckpt.get(), never ckpt[].
                'part_module': (part_module.state_dict()
                                if part_module is not None else None),
                'part_bank': (part_bank.state_dict()
                              if part_bank is not None else None),
                'args_backbone': getattr(args, 'backbone', 'unknown'),
            }

            if not getattr(args, 'no_full_ckpt', False):
                torch.save(save_dict_cl, save_path + f'/model_epoch{epoch}.pt')
                args.logger.info("model saved to {}.".format(save_path))
            else:
                args.logger.info(f"[CHECKPOINT] best epoch {epoch} (full ckpt not saved: --no-full-ckpt)")

        # ---- ĐƯỜNG 2: dump feature + checkpoint gọn ở các epoch chỉ định ----
        _is_final_epoch = (epoch == args.epochs - 1) or (epoch >= args.stop_epoch)
        if (epoch in _dump_epochs) or (_is_final_epoch and _dump_epochs):
            _dump_and_slim(epoch, args, ce_backbone, ce_head, cl_backbone, part_module, part_bank,
                           labeled_eval_loader, unlabeled_train_eval_loader, test_loader)

        # Periodic last-checkpoint saving (default: every 5 epochs) & on completion
        save_freq = int(getattr(args, 'save_freq', 5) or 5)
        if (epoch + 1) % save_freq == 0 or epoch == args.epochs - 1 or (epoch + 1) >= args.stop_epoch:
            _save_last_checkpoint(epoch)

        _esp = int(getattr(args, 'early_stop_patience', 0) or 0)
        _will_stop = (_esp > 0 and epochs_since_best >= _esp) or \
            (float(getattr(args, 'time_budget_hours', 0) or 0) > 0 and
             (_time.time() - args._train_t0) / 3600.0 >= float(getattr(args, 'time_budget_hours', 0) or 0))
        if _will_stop and _dump_epochs and not _is_final_epoch and epoch not in _dump_epochs:
            args.logger.info(f'[DUMP] run is stopping early at ep{epoch} -> dump as "last"')
            _dump_and_slim(epoch, args, ce_backbone, ce_head, cl_backbone, part_module, part_bank,
                           labeled_eval_loader, unlabeled_train_eval_loader, test_loader)
        if _esp > 0 and epochs_since_best >= _esp:
            _save_last_checkpoint(epoch)
            args.logger.info(
                f'[EARLY-STOP] no new best for {_esp} test rounds '
                f'(best_ep={best_epoch}, best_all={best_test_acc_all_cl:.1f}). '
                'Stopping, keeping best checkpoint + final report.')
            break

        _tb = float(getattr(args, 'time_budget_hours', 0) or 0)
        if _tb > 0 and (_time.time() - args._train_t0) / 3600.0 >= _tb:
            _save_last_checkpoint(epoch)
            args.logger.info(
                f'[TIME-BUDGET] {_tb}h reached at ep{epoch} '
                f'(best_ep={best_epoch}). Stopping gracefully + final report.')
            break

        if epoch >= args.stop_epoch:
            _save_last_checkpoint(epoch)
            break

    args.logger.info(
        f'Metrics with best model on test set: All: {best_test_acc_all_cl:.1f} Old: {best_test_acc_old_cl:.1f} New: {best_test_acc_new_cl:.1f} ')

    # ----------------------
    # FINAL SUMMARY (prototail-style, 3 giao thức)
    # ----------------------
    try:
        _h_best_test = (2.0 * best_test_acc_old_cl * best_test_acc_new_cl /
                        (best_test_acc_old_cl + best_test_acc_new_cl)) \
            if (best_test_acc_old_cl + best_test_acc_new_cl) > 0 else 0.0
        args.logger.info("=" * 65)
        args.logger.info("                    FINAL SUMMARY")
        args.logger.info("=" * 65)
        args.logger.info(f'[BEST DISJOINT-TEST MODEL]   (Epoch {best_epoch}): '
                         f'All {best_test_acc_all_cl:.2f} | Known {best_test_acc_old_cl:.2f} | '
                         f'Novel {best_test_acc_new_cl:.2f} | H-Score {_h_best_test:.2f} | '
                         f'ckpt: model_epoch{best_epoch}.pt')
        if best_unl_epoch >= 0:
            args.logger.info(f'[BEST UNLABELED-TRAIN MODEL] (Epoch {best_unl_epoch}): '
                             f'All {best_unl_acc_all:.2f} | ckpt: model_best_unlabeled.pt')
        else:
            args.logger.info('[BEST UNLABELED-TRAIN MODEL] none recorded '
                             '(unlabeled eval never ran — check unlabeled_train_eval_loader)')
        args.logger.info(f'[PAPER PROTOCOL NOTE] GCD ACC chuan = report tren unlabeled-train pool; '
                         f'disjoint-test la thuc do generalization.')
        args.logger.info("=" * 65)
    except Exception as e:
        args.logger.warning(f'[FINAL SUMMARY] failed: {e}')

    # ----------------------
    # FINAL EVALUATION with best checkpoint → final_report.txt / .csv
    # ----------------------
    try:
        _final_on = getattr(args, 'final_eval_on', 'best')
        if getattr(args, 'no_full_ckpt', False):
            _final_on = 'last'
        ckpt_path = os.path.join(save_path, f'model_epoch{best_epoch}.pt')
        if _final_on == 'last':
            # Giao thức "epoch cuối": đánh giá đúng trọng số hiện tại, không nạp ckpt.
            args.logger.info(f'\n[FINAL EVAL] --final-eval-on last: evaluating CURRENT weights '
                             f'(epoch {args.current_epoch}), no checkpoint reload.')
            best_epoch = int(args.current_epoch)
            ckpt_path = '__current__'
        elif not (best_epoch >= 0 and os.path.exists(ckpt_path)):
            last_path = os.path.join(save_path, 'model_last.pt')
            if os.path.exists(last_path):
                ckpt_path = last_path
                args.logger.info(f'\n[FINAL EVAL] Best checkpoint not found, falling back to {last_path}...')
        def _reload_final_ckpt(ckpt_path):
            args.logger.info(f'\n[FINAL EVAL] Reloading checkpoint from {ckpt_path}...')
            ckpt = torch.load(ckpt_path, map_location='cuda')
            ce_backbone.load_state_dict(ckpt['ce_backbone'])
            ce_head.load_state_dict(ckpt['ce_head'])
            cl_backbone.load_state_dict(ckpt['cl_backbone'])
            cl_head.load_state_dict(ckpt['cl_head'])
            # Restore AdaPart states when present (missing in pre-5.3.0
            # checkpoints — .get() keeps those loadable for backbone eval).
            try:
                if part_module is not None and ckpt.get('part_module') is not None:
                    part_module.load_state_dict(ckpt['part_module'])
                    args.logger.info('[FINAL EVAL] Restored part_module from checkpoint.')
                if part_bank is not None and ckpt.get('part_bank') is not None:
                    part_bank.load_state_dict(ckpt['part_bank'])
                    args.logger.info('[FINAL EVAL] Restored part_bank from checkpoint.')
            except Exception as e:
                args.logger.warning(f'[FINAL EVAL] Part restore skipped: {e}')
            del ckpt

        if ckpt_path == '__current__' or os.path.exists(ckpt_path):
            if ckpt_path != '__current__':
                _reload_final_ckpt(ckpt_path)

            student_cl = nn.Sequential(cl_backbone, cl_head)
            set_model(eval=True)
            # Always visualize the final best model regardless of vis_freq phase
            saved_vis_freq = args.vis_freq
            args.vis_freq = 1
            (all_acc, old_acc, new_acc, acc_list,
             ind_map, nmi, ari) = test(
                student_cl, test_loader, epoch=best_epoch,
                save_name='Final ACC', args=args, train_loader=train_loader)
            args.vis_freq = saved_vis_freq

            accs = {
                'all': all_acc, 'old': old_acc, 'new': new_acc,
                'k_many': acc_list[0], 'k_med': acc_list[1], 'k_few': acc_list[2],
                'k_std': np.array(acc_list[:3]).std(),
                'u_many': acc_list[3], 'u_med': acc_list[4], 'u_few': acc_list[5],
                'u_std': np.array(acc_list[3:6]).std(),
                'nmi': nmi, 'ari': ari,
            }

            # Final unlabeled-train eval tren cung best checkpoint (GCD protocol)
            final_unl = {}
            if unlabeled_train_eval_loader is not None:
                try:
                    (all_acc_unl_f, old_acc_unl_f, new_acc_unl_f,
                     acc_list_unl_f, _m_unl, nmi_unl_f, ari_unl_f) = test(
                        student_cl, unlabeled_train_eval_loader, epoch=best_epoch,
                        save_name='Final Unlabeled-Train ACC', args=args,
                        train_loader=train_loader)
                    _h_unl_f = (2.0 * old_acc_unl_f * new_acc_unl_f /
                                (old_acc_unl_f + new_acc_unl_f)) \
                        if (old_acc_unl_f + new_acc_unl_f) > 0 else 0.0
                    args.logger.info(
                        f'[UNLABELED-TRAIN EVAL - FINAL] (best disjoint ckpt, ep {best_epoch}): '
                        f'All {all_acc_unl_f:.2f} | Known {old_acc_unl_f:.2f} | '
                        f'Novel {new_acc_unl_f:.2f} | H-Score {_h_unl_f:.2f}')
                    final_unl = {
                        'unlabeled_all': float(all_acc_unl_f),
                        'unlabeled_old': float(old_acc_unl_f),
                        'unlabeled_new': float(new_acc_unl_f),
                        'unlabeled_h_score': float(_h_unl_f),
                    }
                except Exception as e:
                    args.logger.warning(f'[FINAL EVAL] unlabeled eval failed: {e}')

            from util.visualize_utils import save_final_report
            save_final_report(accs, args, extra_info={
                'dataset': args.dataset_name,
                'backbone': getattr(args, 'backbone', 'unknown'),
                'train_seed': getattr(args, 'train_seed', 'unknown'),
                'imb_ratio': args.imb_ratio,
                'epochs': args.epochs,
                'best_epoch': best_epoch,
                'pseudo_labeling': args.enable_pseudo_labeling,
                'pseudo_mode': getattr(args, 'pseudo_mode', 0),
                'logit_adjust': getattr(args, 'use_logit_adjust', False),
                'momentum_teacher': getattr(args, 'use_momentum_teacher', False),
                'best_unl_epoch': best_unl_epoch,
                'best_unl_all': (float(best_unl_acc_all) if best_unl_epoch >= 0 else None),
                **final_unl,
            })
        else:
            args.logger.warning('[FINAL EVAL] No best checkpoint found — skipping final report.')
    except Exception as e:
        args.logger.warning(f'[FINAL EVAL] Final evaluation failed: {e}')

    # ----------------------
    # MACHINE-READABLE HISTORIES for post-hoc visualization (viec 5).
    # test_history: per-epoch all/old/new (+NMI/ARI, pseudo_total).
    # pseudo_events: per-iteration audit (D1+D2 keys via **audit spread).
    # Old runs lack these files — plot scripts fall back to parsing log.txt.
    # ----------------------
    try:
        import json as _json
        hist_dir = os.path.abspath(os.path.join(args.model_dir, os.pardir))
        os.makedirs(hist_dir, exist_ok=True)
        from model.debug_log import atomic_json_dump
        atomic_json_dump(os.path.join(hist_dir, 'test_history.json'),
                         getattr(args, '_test_history', []) or [])
        atomic_json_dump(os.path.join(hist_dir, 'pseudo_events.json'),
                         getattr(args, 'pseudo_events', []) or [])
        if getattr(args, 'dbg', None) is not None:
            _tt = args.dbg.timer_totals
            if _tt:
                args.logger.info('[TIMER] totals (min): ' + ', '.join(
                    f'{k}={v / 60:.1f}' for k, v in sorted(_tt.items(), key=lambda kv: -kv[1])))
            if args.dbg.nan_count:
                args.logger.warning(f'[NAN-GUARD] {args.dbg.nan_count} non-finite batches in this run!')
        args.logger.info('[HISTORY] Saved test_history.json + pseudo_events.json '
                         f'({len(getattr(args, "_test_history", []) or [])} test rounds, '
                         f'{len(getattr(args, "pseudo_events", []) or [])} pseudo iters).')
    except Exception as e:
        args.logger.warning(f'[HISTORY] Failed to write history JSONs: {e}')


def _dump_and_slim(epoch, args, ce_backbone, ce_head, cl_backbone, part_module, part_bank,
                   labeled_eval_loader, unl_eval_loader, test_loader):
    """Đường 2: dump feature (labeled / D_U / test) fp16 + checkpoint gọn.
    Không đổi huấn luyện; mọi lỗi chỉ cảnh báo."""
    from model import diagnostics as diag
    dbg = getattr(args, 'dbg', None)
    try:
        import time as _t
        t0 = _t.time()
        kw = dict(ce_backbone=ce_backbone, ce_head=ce_head, cl_backbone=cl_backbone,
                  part_module=part_module, want_attn=bool(getattr(args, 'dump_attn', False)))
        splits = {}
        if labeled_eval_loader is not None:
            splits['L'] = diag.forward_eval_outputs(labeled_eval_loader, args, **kw)
        if unl_eval_loader is not None:
            splits['U'] = diag.forward_eval_outputs(unl_eval_loader, args, **kw)
        if test_loader is not None:
            splits['T'] = diag.forward_eval_outputs(test_loader, args, **kw)
        groups = diag.class_group_sets(args)
        meta = {'epoch': int(epoch), 'source': 'train',
                'dataset': args.dataset_name, 'imb_ratio': getattr(args, 'imb_ratio', None),
                'num_labeled_classes': int(args.num_labeled_classes),
                'num_classes': int(args.num_classes),
                'groups': {k: sorted(v) for k, v in groups.items()},
                'promoted_labels': dict(getattr(args, '_promoted_labels', {}) or {}),
                'born_dims': dict(getattr(args, '_spare_born_dims', {}) or {}),
                'part_bank': ({k: v.detach().cpu() for k, v in part_bank.state_dict().items()}
                              if part_bank is not None else None),
                'flags': {k: getattr(args, k, None) for k in (
                    'pseudo_mode', 'proto_update', 'ownership', 'use_parts', 'num_slots',
                    'use_momentum_teacher', 'enable_novel_pseudo', 'oracle_reroute', 'train_seed')}}
        path = os.path.join(args.log_dir, 'feats', f'feats_ep{epoch}.pt')
        mb = diag.dump_features(path, splits, meta)
        sizes = {k: int(v['uq'].numel()) for k, v in splits.items()}
        att = {k: v.get('attn_stats') for k, v in splits.items() if v.get('attn_stats')}
        args.logger.info(f'[DUMP] ep{epoch}: {path} ({mb:.1f} MB) sizes={sizes} | {_t.time() - t0:.1f}s')
        if att:
            args.logger.info(f'[DUMP] attention stats: {att}')
        if dbg is not None:
            dbg.event('dump', path=path, mb=mb, sizes=sizes, attn=att)
        if getattr(args, 'save_slim_ckpt', False):
            spath = os.path.join(args.model_dir, f'model_slim_ep{epoch}.pt')
            smb = diag.save_slim_checkpoint(spath, epoch, args, ce_backbone, ce_head, cl_backbone,
                                            part_module, part_bank)
            args.logger.info(f'[SLIM-CKPT] ep{epoch}: {spath} ({smb:.1f} MB)')
    except Exception as e:
        import traceback
        args.logger.warning(f'[DUMP] failed at ep{epoch}: {e}\n{traceback.format_exc(limit=4)}')


def quick_kmeans_eval(model, loader, args, epoch, subsample_max=15000, n_init=10):
    """Eval KMeans NHE de theo doi tien do giua cac lan test() chinh.

    Giong protocol GCD cua test(): CL backbone feats (test transform) ->
    KMeans voi K = num_classes. Khac biet: fit tren subsample <=subsample_max
    roi assign full set (cung chien luoc voi khoi novel-pseudo), khong co
    per-class breakdown, PCA/t-SNE hay checkpoint — chi tra ve (all, old, new).
    """
    model.eval()
    n_lab = len(args.train_classes)
    all_feats, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch[:3]
            images, label, _ = batch
            images = images.cuda(non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16,
                                enabled=getattr(args, 'fp16', False)):
                feats = model[0](images)
            feats = torch.nn.functional.normalize(feats.float(), dim=-1)
            all_feats.append(feats.detach().cpu().numpy())
            all_targets.append(label.cpu().numpy())

    all_feats = np.concatenate(all_feats)
    targets = np.concatenate(all_targets).astype(int)
    mask = (targets < n_lab)  # old classes = labeled (0..n_lab-1)

    K = args.num_labeled_classes + args.num_unlabeled_classes
    rng = np.random.RandomState(epoch)
    if len(all_feats) > subsample_max:
        fit_idx = rng.choice(len(all_feats), size=subsample_max, replace=False)
    else:
        fit_idx = np.arange(len(all_feats))
    kmeans = KMeans(n_clusters=K, random_state=0, n_init=n_init).fit(all_feats[fit_idx])
    preds = kmeans.predict(all_feats)

    (all_acc, old_acc, new_acc, _acc_list, _ind_map,
     _nmi, _ari) = log_accs_from_preds(
        y_true=targets, y_pred=preds, mask=mask,
        eval_funcs=args.eval_funcs, save_name='Quick-KMeans ACC', T=epoch,
        print_output=False, args=args, train_loader=None)
    return all_acc, old_acc, new_acc


def test(model, test_loader, epoch, save_name, args, train_loader):
    model.eval()

    all_feats = []
    cls_only_feats = []   # F2: CLS-only song song (chỉ dùng khi --eval-also-cls)
    _used_concat = False
    targets = np.array([])
    mask = np.array([])
    print('Collating features...')
    # First extract all features
    for batch_idx, batch in enumerate(test_loader):
        batch = batch[:3]
        (images, label, _) = batch
        images = images.cuda()

        # Pass features through base model and then additional learnable transform (linear layer)
        with torch.autocast(device_type='cuda', dtype=torch.float16,
                            enabled=getattr(args, 'fp16', False)):
            feats = model[0](images)  # follow GCD: clustering on normalized backbone feature
        if getattr(args, 'eval_also_cls', False):
            cls_only_feats.append(torch.nn.functional.normalize(feats.float(), dim=-1).detach().cpu().numpy())

        # AdaPart Concat Eval: [z_cls || r_pool] khi bật.
        # r_pool = gate-weighted (không mean đều): slot nào gate của class dự đoán
        # cao thì đóng góp nhiều. Tránh pha loãng cue mà gate vừa học (việc 3).
        if (getattr(args, 'use_parts', False)
                and not getattr(args, 'ablate_concat_eval', False)
                and getattr(args, '_part_module_ref', None) is not None):
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16,
                                                 enabled=getattr(args, 'fp16', False)):
                from model.backbone import forward_backbone_tokens
                backbone = model[0]
                _, patch_tokens, x = forward_backbone_tokens(backbone, images)
                r_norm, _ = args._part_module_ref(patch_tokens)
                bank = getattr(args, '_part_bank_ref', None)
                if bank is not None:
                    # part-only pred (eval không có ce_head/fused logits) để chọn gate.
                    g_part_eval, _, a_eval = bank(r_norm)
                    pred_eval = g_part_eval.argmax(dim=-1)  # (B,)
                    a_pred = a_eval[pred_eval]              # (B, M)
                    r_pool = (r_norm * a_pred.unsqueeze(-1)).sum(dim=1) / (a_pred.sum(dim=1, keepdim=True) + 1e-6)
                else:
                    r_pool = r_norm.mean(dim=1)  # fallback khi thiếu bank ref
                feats = torch.cat([x[:, 0], r_pool], dim=-1)
                _used_concat = True

        feats = feats.float()
        feats = torch.nn.functional.normalize(feats, dim=-1)

        all_feats.append(feats.detach().cpu().numpy())
        targets = np.append(targets, label.cpu().numpy())
        mask = np.append(mask, np.array([True if x.item() in range(len(args.train_classes))
                                         else False for x in label]))

    # -----------------------
    # K-MEANS
    # -----------------------
    # F2: n_init=10 mặc định (code cũ không đặt -> sklearn>=1.4 chỉ chạy 1 init, số đo nhiễu).
    # Muốn tái lập số cũ: --kmeans-n-init 1
    _n_init = int(getattr(args, 'kmeans_n_init', 10) or 1)
    print(f'Fitting K-Means (n_init={_n_init})...')
    all_feats = np.concatenate(all_feats)
    import time as _tmod
    _t_km = _tmod.time()
    kmeans = KMeans(n_clusters=args.num_labeled_classes + args.num_unlabeled_classes, random_state=0,
                    n_init=_n_init).fit(all_feats)
    preds = kmeans.labels_
    print('Done!')

    (all_acc, old_acc, new_acc, acc_list,
     ind_map, nmi, ari) = log_accs_from_preds(y_true=targets, y_pred=preds, mask=mask,
                                              T=epoch, eval_funcs=args.eval_funcs, save_name=save_name,
                                              args=args, train_loader=train_loader)
    try:
        args.logger.info(f'[EVAL-INFO] {save_name} ep{epoch}: n={len(targets)} feat_dim={all_feats.shape[1]} '
                         f'({"concat CLS||r_pool" if _used_concat else "CLS-only"}) | kmeans n_init={_n_init} '
                         f'inertia={kmeans.inertia_:.1f} | {_tmod.time() - _t_km:.1f}s')
        # Chẩn đoán: mẫu novel rơi vào cụm khớp lớp known (GT chỉ để đo)
        from model.diagnostics import kmeans_swallow
        _sw = kmeans_swallow(targets, preds, ind_map, args, save_name, epoch)
        if getattr(args, '_last_km_swallow', None) is None:
            args._last_km_swallow = {}
        args._last_km_swallow[save_name] = _sw.get('novel_in_known_cluster')
        if getattr(args, 'dbg', None) is not None:
            args.dbg.event('kmeans_eval', all=float(all_acc), old=float(old_acc),
                           new=float(new_acc), acc_list=[float(a) for a in acc_list],
                           nmi=nmi, ari=ari, n_init=_n_init, concat=_used_concat, **_sw)
    except Exception as e:
        args.logger.warning(f'[EVAL-INFO] diag failed: {e}')

    # F2: K-means thêm trên CLS-only để thấy phần part đóng góp bao nhiêu vào số eval
    if getattr(args, 'eval_also_cls', False) and _used_concat and cls_only_feats:
        try:
            _cf = np.concatenate(cls_only_feats)
            _km2 = KMeans(n_clusters=args.num_labeled_classes + args.num_unlabeled_classes,
                          random_state=0, n_init=_n_init).fit(_cf)
            (_a2, _o2, _n2, _l2, _m2, _nmi2, _ari2) = log_accs_from_preds(
                y_true=targets, y_pred=_km2.labels_, mask=mask, T=epoch, eval_funcs=args.eval_funcs,
                save_name=save_name + ' [CLS-only]', print_output=False, args=args, train_loader=train_loader)
            args.logger.info(f'[EVAL-CLS-ONLY] {save_name} ep{epoch}: All {_a2:.2f} | Old {_o2:.2f} | '
                             f'New {_n2:.2f} (concat gave All {all_acc:.2f} | Old {old_acc:.2f} | New {new_acc:.2f}) '
                             f'| UFew {_l2[5]:.1f} vs {acc_list[5]:.1f}')
            if getattr(args, '_last_cls_only', None) is None:
                args._last_cls_only = {}
            args._last_cls_only[save_name] = {'all': float(_a2), 'old': float(_o2), 'new': float(_n2)}
        except Exception as e:
            args.logger.warning(f'[EVAL-CLS-ONLY] failed: {e}')

    # PCA / t-SNE / confusion matrix — reuse features & preds already computed
    vis_freq = getattr(args, 'vis_freq', 1)
    if vis_freq > 0 and epoch % vis_freq == 0:
        generate_eval_visualizations(
            features=all_feats,
            targets=targets,
            mask=mask,
            preds=preds,
            ind_map=ind_map,
            epoch=epoch,
            args=args,
            save_name=save_name)

    return all_acc, old_acc, new_acc, acc_list, ind_map, nmi, ari


# ============================================================================
# PSEUDO LABELING FUNCTIONS (Fine-Grained GCD)
# ============================================================================

def evaluate_per_class_accuracy(model, test_loader, known_classes, num_classes, device='cuda'):
    """Evaluate per-class accuracy using K-Means clustering (same as test())."""
    from sklearn.cluster import KMeans
    from scipy.optimize import linear_sum_assignment as linear_assignment

    model.eval()

    # Extract features
    all_feats = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            images, labels = batch[0], batch[1]
            images = images.to(device)

            with torch.autocast(device_type='cuda', dtype=torch.float16,
                                enabled=getattr(args, 'fp16', False)):
                feats = model[0](images)
            feats = F.normalize(feats.float(), dim=-1)
            all_feats.append(feats.cpu().numpy())
            all_labels.append(labels.numpy())

    all_feats = np.concatenate(all_feats)
    all_labels = np.concatenate(all_labels).astype(int)

    # K-Means clustering
    kmeans = KMeans(n_clusters=num_classes, random_state=0).fit(all_feats)
    preds = kmeans.labels_

    # Hungarian match cluster id -> gt label id (same alignment as split_cluster_acc_v2);
    # raw K-Means cluster ids are arbitrary, comparing them to labels directly is meaningless
    D = max(preds.max(), all_labels.max()) + 1
    w = np.zeros((D, D), dtype=int)
    for p_, t_ in zip(preds, all_labels):
        w[p_, t_] += 1
    ind = np.vstack(linear_assignment(w.max() - w)).T
    gt_to_pred = {int(gt): int(cl) for cl, gt in ind}

    # Calculate per-class accuracy
    per_class_stats = {c: {'correct': 0, 'total': 0} for c in range(num_classes)}
    known_set = set(known_classes)

    for pred, label in zip(preds, all_labels):
        if label in known_set:
            per_class_stats[label]['total'] += 1
            if pred == gt_to_pred[int(label)]:
                per_class_stats[label]['correct'] += 1

    for c in per_class_stats:
        stats = per_class_stats[c]
        stats['acc'] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
    
    # Debug: prediction distribution
    pred_dist = {}
    for p in preds:
        pred_dist[p] = pred_dist.get(p, 0) + 1
    
    return per_class_stats, pred_dist

def log_per_class_stats(per_class_stats, epoch=None, args=None):
    """Log per-class accuracy statistics."""
    header = "PER-CLASS ACCURACY (for Pseudo Labeling)"
    if epoch is not None:
        header += f" — epoch {epoch}"
    args.logger.info("\n" + "="*60)
    args.logger.info(header)
    args.logger.info("="*60)

    accuracies = []
    for c in sorted(per_class_stats.keys()):
        stats = per_class_stats[c]
        acc = stats['acc']
        accuracies.append(acc)
        marker = "★★★" if acc >= 0.8 else ("★★" if acc >= 0.6 else "")
        args.logger.info(f"  Class {c}: {stats['correct']:3d}/{stats['total']:3d} = {acc:.3f} {marker}")

    if accuracies:
        mean_acc = sum(accuracies) / len(accuracies)
        std_acc = (sum((a - mean_acc)**2 for a in accuracies) / len(accuracies)) ** 0.5
        best_class = max(per_class_stats.keys(), key=lambda c: per_class_stats[c]['acc'])
        worst_class = min(per_class_stats.keys(), key=lambda c: per_class_stats[c]['acc'])
        gap = per_class_stats[best_class]['acc'] - per_class_stats[worst_class]['acc']

        args.logger.info(f"\n  Mean Acc: {mean_acc:.3f} | Std: {std_acc:.3f}")
        args.logger.info(f"  Best Class: {best_class} ({per_class_stats[best_class]['acc']:.3f}) | "
                         f"Worst Class: {worst_class} ({per_class_stats[worst_class]['acc']:.3f}) | "
                         f"Bias Gap: {gap:.3f}")

    args.logger.info("="*60 + "\n")



# ============================================================================
# PSEUDO LABELING UPDATE LOGIC
# ============================================================================

def evaluate_train_labeled_per_class_accuracy(model, labelled_loader, num_labeled, device='cuda'):
    """Cach A (Mode 1 moi): per-class accuracy tren TAP TRAIN-LABELED (sach, khong dung test).

    Dung classifier cua CE branch (backbone+head), khong KMeans, khong Hungarian.
    Chi dung train GT labels -> khong leak test.
    Returns dict {c: {'correct','total','acc'}} cho c in range(num_labeled).
    """
    import torch.nn.functional as F

    model.eval()
    stats = {c: {'correct': 0, 'total': 0} for c in range(num_labeled)}
    with torch.no_grad():
        for batch in labelled_loader:
            images = batch[0]
            labels = batch[1]
            if isinstance(images, (list, tuple)):
                images = images[0]
            images = images.to(device)
            if not torch.is_tensor(labels):
                labels = torch.tensor(labels)
            labels = labels.to(device)

            with torch.autocast(device_type='cuda', dtype=torch.float16,
                                enabled=getattr(args, 'fp16', False)):
                feats = model[0](images)
            feats = F.normalize(feats.float(), dim=-1)
            logits = model[1](feats)
            preds = logits.argmax(dim=1)
            for p, t in zip(preds, labels):
                t = int(t.item())
                if 0 <= t < num_labeled:
                    stats[t]['total'] += 1
                    if int(p.item()) == t:
                        stats[t]['correct'] += 1
    for c in stats:
        tot = stats[c]['total']
        stats[c]['acc'] = stats[c]['correct'] / tot if tot > 0 else 0.0
    return stats


def _resolve_conf_bar(args, default=0.5):
    """Vach voi tuong doi theo so class: bar = k / C.

    Doan bua duoc 1/C, thi 'tu tin that' nen gap vai lan muc do.
    --pseudo-bar-k > 0 (default 5): bar = k / num_classes (CUB-200 -> 0.025,
    CIFAR-100 -> 0.05, CIFAR-10 -> 0.5 = trung so cu).
    --pseudo-bar-k <= 0: dung --pseudo-conf-bar tuyet doi (default 0.5).
    """
    try:
        k = float(getattr(args, 'pseudo_bar_k', 2.0))
    except Exception:
        k = 2.0
    if k > 0:
        try:
            nc = int(getattr(args, 'num_classes', 0) or 0)
        except Exception:
            nc = 0
        if nc > 0:
            return k / nc
    try:
        return float(getattr(args, 'pseudo_conf_bar', default))
    except Exception:
        return default


def compute_unsupervised_class_scores(model, unlab_loader, num_labeled, device='cuda', min_count=50,
                                        conf_bar=0.5, min_hi=10):
    """Cach B (Mode 3): chon best class bang confidence tren TRAIN-UNLABELED, khong can GT nao.

    Quy tac (fix 2026-09: truoc day xep theo mean max-softmax + fallback tu go rao,
    tren 200-way chon phai class mean_conf ~0.01 gan nhu random):
      1. Moi predicted old class c: dem n_hi = so mau co conf >= conf_bar.
      2. Eligible: n_hi >= min_hi. KHONG fallback — khong class nao qua thi tra
         best_class=None de caller SKIP iteration (that trung thuc hon bom rac).
      3. Xep hang: n_hi desc, tiebreak mean_conf desc (tranh head-bias thuan tuy
         cua count: class dong nhung conf le te khong tu dong thang neu co class
         it mau hon nhung conf cao hon? Khong — count van uu tien truoc; tiebreak
         chi xu ly hoa. Muon chong head-bias manh hon thi tang conf_bar.)
    Returns (best_class_or_None, scores, details, conf_stats) trong do
      scores[c] = n_hi (so mau high-conf, dung de rank),
      details[c] = {'n','mean_conf','n_hi09','n_hi'} (giu key cu cho compat),
      conf_stats = {'p50','p90','max'} cua max-conf toan unlabeled (de calibrate bar).
    """
    import torch.nn.functional as F

    model.eval()
    conf_lists = {c: [] for c in range(num_labeled)}
    all_confs = []
    with torch.no_grad():
        for batch in unlab_loader:
            images = batch[0]
            if isinstance(images, (list, tuple)):
                images = images[0]
            images = images.to(device)

            with torch.autocast(device_type='cuda', dtype=torch.float16,
                                enabled=getattr(args, 'fp16', False)):
                feats = model[0](images)
            feats = F.normalize(feats.float(), dim=-1)
            logits = model[1](feats)
            probs = F.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            for p, c in zip(preds, confs):
                p = int(p.item())
                cf = float(c.item())
                all_confs.append(cf)
                if 0 <= p < num_labeled:
                    conf_lists[p].append(cf)
    import numpy as _np
    if all_confs:
        _a = _np.array(all_confs)
        conf_stats = {'p50': float(_np.percentile(_a, 50)),
                      'p90': float(_np.percentile(_a, 90)),
                      'max': float(_a.max())}
    else:
        conf_stats = {'p50': 0.0, 'p90': 0.0, 'max': 0.0}
    scores, details = {}, {}
    for c, lst in conf_lists.items():
        n = len(lst)
        mean_c = sum(lst) / n if n > 0 else 0.0
        hi = sum(1 for v in lst if v >= conf_bar)
        hi09 = sum(1 for v in lst if v >= 0.9)
        scores[c] = hi
        details[c] = {'n': n, 'mean_conf': mean_c, 'n_hi09': hi09, 'n_hi': hi}
    eligible = [c for c in scores if details[c]['n_hi'] >= min_hi]
    if not eligible:
        return None, scores, details, conf_stats
    best_class = max(eligible, key=lambda c: (scores[c], details[c]['mean_conf']))
    return best_class, scores, details, conf_stats


def collect_pseudo_labels_from_unlabeled(model, unlabeled_loader, mode, target_class, max_samples, threshold,
                                         used_uq_idxs=None, top_ratio=0.8, max_label=None, device='cuda'):
    """Collect high-confidence samples based on the selected pseudo labeling mode.

    mode 1 (Cach A: best TRAIN-acc) / mode 3 (Cach B: best unsupervised conf):
            samples predicted as target_class, keep the top_ratio fraction with
            highest confidence (capped at max_samples). Khong dung test GT.
    mode 2: any class with confidence >= threshold, capped at max_samples per
            predicted class; if max_label is set, only classes < max_label are
            eligible (their head dims are trained with real CE labels).

    used_uq_idxs: set of uq_idxs already taken in earlier iterations; those are
            skipped so the same image is never added to the labeled set twice.
    """
    import torch.nn.functional as F

    model.eval()
    if used_uq_idxs is None:
        used_uq_idxs = set()

    candidates = []   # (confidence, uq_idx, image tensor, pred)
    seen_uq = []

    with torch.no_grad():
        for batch in unlabeled_loader:
            images = batch[0]
            uq_idxs = batch[2]
            if isinstance(images, (list, tuple)):
                images = images[0]
            images = images.to(device)

            with torch.autocast(device_type='cuda', dtype=torch.float16,
                                enabled=getattr(args, 'fp16', False)):
                feats = model[0](images)
            feats = F.normalize(feats.float(), dim=-1)
            logits = model[1](feats)
            probs = F.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)

            for img, pred, conf, uq in zip(images, preds, confs, uq_idxs):
                uq = int(uq)
                seen_uq.append(uq)
                if uq in used_uq_idxs:
                    continue
                p = pred.item()
                c = conf.item()

                if mode in (1, 3):
                    if p == target_class:
                        candidates.append({'image': img.cpu(), 'label': p,
                                           'confidence': c, 'uq_idx': uq})
                elif mode == 2:
                    if c >= threshold and (max_label is None or p < max_label):
                        candidates.append({'image': img.cpu(), 'label': p,
                                           'confidence': c, 'uq_idx': uq})

    # Mode 1/3: keep top_ratio fraction by confidence (user request: e.g. best 80%)
    if mode in (1, 3):
        candidates.sort(key=lambda s: s['confidence'], reverse=True)
        n_keep = int(len(candidates) * top_ratio)
        n_keep = min(n_keep, max_samples)
        selected = candidates[:n_keep]
    else:
        # Mode 2: per-class cap, prefer highest confidence within each class
        per_class = {}
        for s in candidates:
            per_class.setdefault(s['label'], []).append(s)
        selected = []
        for lbl, items in per_class.items():
            items.sort(key=lambda s: s['confidence'], reverse=True)
            selected.extend(items[:max_samples])
        selected.sort(key=lambda s: s['confidence'], reverse=True)

    new_used = {s['uq_idx'] for s in selected}
    return selected, new_used


def _first_view(images):
    """Unwrap ContrastiveLearningViewGenerator output (list of views -> view 0)."""
    if isinstance(images, (list, tuple)):
        return images[0]
    return images


def _infer_device(module):
    try:
        return str(next(module.parameters()).device)
    except Exception:
        return 'cpu'


def collect_novel_pseudo_from_unlabeled(student_ce, cl_backbone, unlab_loader,
                                       train_loader, args, used_uq_idxs=None):
    """Novel-door (D2) pseudo-labeling: cluster-anchored consensus. Never raises.

    Pipeline moi pseudo iteration:
      1. Forward 1 pass tren unlabeled: CL-feature (de cluster) + CE-logit (de gán).
      2. KMeans x2 seeds (fit tren subsample ≤15000, assign full) tren CL-feature.
      3. Align bang LABELED: gan labeled vao centroid gan nhat -> Hungarian ->
         cluster map vao known thi bo, cluster thua (leftover) = ung vien novel.
      4. 3 gates consensus cho moi cum leftover: (i) stability Jaccard vs run seed
         khac (so tap uq_idx, KHONG so cluster ID); (ii) silhouette TB >= median;
         (iii) agreement: ti le CE-pred cung 1 novel dim >= nguong. + size guard.
      5. Cau dao DBI: DBI te hon iter truoc >5% -> skip iter nay.
      6. No-remap: cum map vao dim D nhung dan so dao lon vs iter truoc -> drop.
      7. Cap moi dim, uu tien CE-confidence cao, bo uq da dung (chung set voi cua known).

    Tra ve list sample cung schema {'image','label','confidence','uq_idx'} de tai
    dung update_train_loader. Bat ky loi gi -> warning + [] (khong crash train).
    """
    import torch
    import torch.nn.functional as F

    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import davies_bouldin_score, silhouette_samples
        from scipy.optimize import linear_sum_assignment as linear_assignment
    except Exception as e:
        args.logger.warning(f"[NOVEL-PSEUDO] sklearn/scipy missing ({e}) — skipping.")
        try:
            args._novel_gate_summary = {'status': 'skipped-no-sklearn'}
        except Exception:
            pass
        return []

    try:
        import numpy as np
        device = _infer_device(cl_backbone)
        NL = int(args.num_labeled_classes)
        K = int(args.num_classes)
        j_th = float(getattr(args, 'novel_jaccard_th', 0.6))
        a_th = float(getattr(args, 'novel_agree_th', 0.7))
        min_size = int(getattr(args, 'novel_min_size', 10))
        cap = int(getattr(args, 'novel_max_samples', 100))
        # used-set CHUNG voi cua known (caller truyen used_pseudo_uq_idxs sau khi
        # cua known da lay phan cua no) -> 1 anh khong bao gio vao ca 2 cua.
        used_uq = used_uq_idxs if used_uq_idxs is not None else set()

        # NOTE: eval() without restore mirrors collect_pseudo_labels_from_unlabeled
        # (known door) on purpose — C2 vs C3 ablation stays unconfounded.
        # Harmless here: ViT/DINO heads use LayerNorm + zero dropout rates.
        student_ce.eval()
        cl_backbone.eval()

        # ---- 1. Single fused pass: CL feats + CE logits ----
        U_feats, U_pred, U_conf, U_uq, U_imgs = [], [], [], [], []
        with torch.no_grad():
            for batch in unlab_loader:
                images = _first_view(batch[0]).to(device)
                uq = batch[2]
                with torch.autocast(device_type='cuda', dtype=torch.float16,
                                    enabled=getattr(args, 'fp16', False)):
                    cf_raw = cl_backbone(images)
                    ce_f_raw = student_ce[0](images)
                cf = F.normalize(cf_raw.float(), dim=-1)
                ce_f = F.normalize(ce_f_raw.float(), dim=-1)
                logits = student_ce[1](ce_f)
                probs = F.softmax(logits, dim=1)
                conf, pred = probs.max(dim=1)
                U_feats.append(cf.cpu())
                U_pred.append(pred.cpu())
                U_conf.append(conf.cpu())
                U_uq.extend([int(x) for x in uq])
                U_imgs.extend([im.cpu() for im in _first_view(batch[0])])
        U_feats = torch.cat(U_feats).numpy()
        U_pred = torch.cat(U_pred).numpy().astype(int)
        U_conf = torch.cat(U_conf).numpy()
        U_uq = np.array(U_uq)
        N = len(U_feats)

        # ---- 2. KMeans x2 seeds (fit subsample, assign full) ----
        rng = np.random.RandomState(getattr(args, '_novel_iteration', 0) + 12345)
        fit_idx = rng.choice(N, size=min(N, 15000), replace=False)
        km0 = KMeans(n_clusters=K, random_state=0, n_init=10).fit(U_feats[fit_idx])
        km1 = KMeans(n_clusters=K, random_state=1, n_init=10).fit(U_feats[fit_idx])
        cent0 = km0.cluster_centers_
        d0 = ((U_feats[:, None, :] - cent0[None, :, :]) ** 2).sum(-1)
        lab0 = d0.argmin(axis=1)
        d1 = ((U_feats[:, None, :] - km1.cluster_centers_[None, :, :]) ** 2).sum(-1)
        lab1 = d1.argmin(axis=1)

        # ---- 3. Align via LABELED nearest-centroid + Hungarian ----
        from torch.utils.data import DataLoader
        lab_loader = DataLoader(train_loader.dataset.labelled_dataset,
                                batch_size=256, shuffle=False, num_workers=0)
        L_feats, L_true = [], []
        with torch.no_grad():
            for batch in lab_loader:
                images = _first_view(batch[0]).to(device)
                labels = batch[1]
                if not torch.is_tensor(labels):
                    labels = torch.tensor(labels)
                with torch.autocast(device_type='cuda', dtype=torch.float16,
                                    enabled=getattr(args, 'fp16', False)):
                    f_raw = cl_backbone(images)
                f = F.normalize(f_raw.float(), dim=-1)
                L_feats.append(f.cpu())
                L_true.extend([int(x) for x in labels])
        L_feats = torch.cat(L_feats).numpy()
        L_true = np.array(L_true)
        L_assign = ((L_feats[:, None, :] - cent0[None, :, :]) ** 2).sum(-1).argmin(axis=1)
        w = np.zeros((K, NL), dtype=int)
        for c, t in zip(L_assign, L_true):
            if 0 <= t < NL:
                w[c, t] += 1
        rows, _ = linear_assignment(w.max() - w)
        known_clusters = set(int(r) for r in rows)
        leftover = [c for c in range(K) if c not in known_clusters]

        # ---- 4a. Stability (Jaccard on uq member sets, both runs) ----
        mem0 = {c: set(U_uq[lab0 == c].tolist()) for c in range(K)}
        mem1 = {c: set(U_uq[lab1 == c].tolist()) for c in range(K)}

        def _jacc(a, b):
            u = len(a | b)
            return len(a & b) / u if u > 0 else 0.0

        # ---- 4b. Silhouette on subsample (<=2000) + DBI gate ----
        sub_idx = rng.choice(N, size=min(N, 2000), replace=False)
        sil = silhouette_samples(U_feats[sub_idx], lab0[sub_idx])
        sil_mean = {}
        for c in range(K):
            m = lab0[sub_idx] == c
            sil_mean[c] = float(sil[m].mean()) if m.any() else -1.0
        sil_med = float(np.median(list(sil_mean.values())))
        dbi = float(davies_bouldin_score(U_feats[sub_idx], lab0[sub_idx]))
        prev_dbi = getattr(args, '_novel_prev_dbi', None)
        if prev_dbi is not None and dbi > prev_dbi * 1.05:
            args.logger.info(f"[NOVEL-PSEUDO] DBI {dbi:.3f} worse than prev {prev_dbi:.3f} "
                             f"(>5%) — skipping novel inject this iter.")
            try:
                args._novel_gate_summary = {'status': 'skipped-dbi',
                                            'dbi': dbi, 'prev_dbi': prev_dbi}
            except Exception:
                pass
            return []
        args._novel_prev_dbi = dbi

        # ---- 4c/5/6. Gates + mapping + no-remap + cap ----
        dim_members = getattr(args, '_novel_dim_members', None)
        if dim_members is None:
            dim_members = {}
            args._novel_dim_members = dim_members
        selected = []
        gate_rows = []
        assign_mode = getattr(args, 'novel_assign', 'head')
        born_dims = set(int(k) for k in (getattr(args, '_spare_born_dims', None) or {}))
        head_counts = np.bincount(U_pred, minlength=K)
        round_taken = set()
        for c in leftover:
            members = np.where(lab0 == c)[0]
            size = len(members)
            stab = max((_jacc(mem0[c], mem1[b]) for b in range(K)), default=0.0)
            s_mean = sil_mean.get(c, -1.0)
            if assign_mode == 'free':
                # F5: không dựa vào head (head v1 không bao giờ đoán dim novel).
                # Cổng size/stab/sil giữ nguyên; dim = dim cũ nếu trùng thành viên
                # (Jaccard >= 0.3), ngược lại = dim novel còn trống, head ít dùng nhất.
                top_dim, agree = '-', float('nan')
                reason = 'keep'
                if size < min_size:
                    reason = f'drop:size<{min_size}'
                elif stab < j_th:
                    reason = f'drop:stab<{j_th}'
                elif s_mean < sil_med:
                    reason = 'drop:sil<median'
                else:
                    mem_set = set(U_uq[members].tolist())
                    best_k, best_j = None, 0.0
                    for k_, prev in dim_members.items():
                        if int(k_) in round_taken or not prev:
                            continue
                        j_ = _jacc(mem_set, prev)
                        if j_ > best_j:
                            best_k, best_j = int(k_), j_
                    if best_k is not None and best_j >= 0.3:
                        top_dim, agree = best_k, best_j        # agree = Jaccard với dim cũ
                        reason = 'keep'
                    else:
                        free = [k_ for k_ in range(NL, K) if k_ not in round_taken
                                and k_ not in born_dims and not dim_members.get(k_)]
                        if not free:
                            reason = 'drop:no-free-dim'
                        else:
                            top_dim = int(min(free, key=lambda k_: (int(head_counts[k_]), k_)))
                            reason = 'keep:new-dim'
                if reason.startswith('keep'):
                    round_taken.add(int(top_dim))
                gate_rows.append((c, size, stab, s_mean, top_dim, agree, reason))
                if not reason.startswith('keep'):
                    continue
            else:
                mpred = U_pred[members] if size else np.array([], dtype=int)
                novel_mask = mpred >= NL
                if novel_mask.sum() == 0:
                    gate_rows.append((c, size, stab, s_mean, '-', 0.0, 'drop:no-novel-pred'))
                    continue
                vals, counts = np.unique(mpred[novel_mask], return_counts=True)
                top_dim = int(vals[counts.argmax()])
                agree = float(counts.max() / size)
                reason = 'keep'
                if size < min_size:
                    reason = f'drop:size<{min_size}'
                elif stab < j_th:
                    reason = f'drop:stab<{j_th}'
                elif s_mean < sil_med:
                    reason = 'drop:sil<median'
                elif agree < a_th:
                    reason = f'drop:agree<{a_th}'
                else:
                    prev_set = dim_members.get(top_dim, set())
                    if prev_set and _jacc(set(U_uq[members].tolist()), prev_set) < 0.3:
                        reason = 'drop:remap-flip'
                gate_rows.append((c, size, stab, s_mean, top_dim, agree, reason))
                if reason != 'keep':
                    continue
            # rank members by CE confidence, skip used, cap per dim
            order = members[np.argsort(-U_conf[members])]
            kept = 0
            new_member_uqs = set()
            for idx in order:
                if kept >= cap:
                    break
                uq = int(U_uq[idx])
                if uq in used_uq:
                    continue
                used_uq.add(uq)
                new_member_uqs.add(uq)
                selected.append({'image': U_imgs[idx], 'label': top_dim,
                                 'confidence': float(U_conf[idx]), 'uq_idx': uq})
                kept += 1
            if assign_mode == 'free':
                # lưu TOÀN BỘ thành viên cụm vòng này để vòng sau nhận ra cùng cụm (Jaccard)
                dim_members[top_dim] = set(U_uq[members].tolist())
            else:
                dim_members[top_dim] = new_member_uqs

        _n_keep = sum(1 for r in gate_rows if str(r[-1]).startswith('keep'))
        args.logger.info(f"[NOVEL-PSEUDO] K={K} leftover={len(leftover)} assign={assign_mode} "
                         f"sil_med={sil_med:.3f} dbi={dbi:.3f} -> kept clusters {_n_keep}, selected {len(selected)}")
        for (c, size, stab, s_mean, td, agree, reason) in gate_rows:
            args.logger.info(f"  cluster {c:>3}: n={size:5d} stab={stab:.2f} "
                             f"sil={s_mean:+.2f} dim={td} agree={agree:.2f} {reason}")
        # Gate funnel summary for post-hoc chart (viec 5): reason histogram +
        # per-dim kept counts. Stored on args, merged into pseudo_events by caller.
        try:
            from collections import Counter as _Counter
            reason_hist = dict(_Counter(r for (_, _, _, _, _, _, r) in gate_rows))
            per_dim = dict(_Counter(int(s['label']) for s in selected))
            args._novel_gate_summary = {'status': 'kept',
                                        'n_leftover': int(len(leftover)),
                                        'n_selected': int(len(selected)),
                                        'sil_med': float(sil_med), 'dbi': float(dbi),
                                        'reason_hist': reason_hist,
                                        'per_dim': per_dim}
        except Exception:
            pass
        return selected
    except Exception as e:
        import traceback
        args.logger.warning(f"[NOVEL-PSEUDO] Failed (non-fatal, known-door unaffected): {e}")
        args.logger.warning(traceback.format_exc(limit=5))
        try:
            args._novel_gate_summary = {'status': 'failed', 'error': str(e)[:200]}
        except Exception:
            pass
        return []


def _build_uq_position_map(dataset):
    """uq_idx -> vị trí trong dataset (hỗ trợ ConcatDataset lồng nhau)."""
    pos = {}
    inner = getattr(dataset, 'datasets', None)
    if inner is not None:
        offset = 0
        for d in inner:
            sub = _build_uq_position_map(d)
            for u, p in sub.items():
                pos[u] = offset + p
            offset += len(d)
        return pos
    uqs = getattr(dataset, 'uq_idxs', None)
    if uqs is None:
        raise AttributeError(f'{type(dataset).__name__} has no uq_idxs — cannot reload pseudo images')
    for p, u in enumerate(uqs):
        pos[int(u)] = p
    return pos


class ReloadPseudoDataset(torch.utils.data.Dataset):
    """F1: mẫu pseudo đọc lại ảnh GỐC từ dataset unlabeled (transform train,
    n_views augment thật) thay vì 1 tensor đã biến đổi lưu sẵn nhân đôi.
    Trả (list views, nhãn pseudo, uq_idx) — giống item của dataset thật."""

    def __init__(self, samples, source, pos_map=None):
        self.source = source
        self.pos_map = pos_map if pos_map is not None else _build_uq_position_map(source)
        self.labels = [int(s['label']) for s in samples]
        self.uq_idxs = [int(s['uq_idx']) for s in samples]
        missing = [u for u in self.uq_idxs if u not in self.pos_map]
        if missing:
            raise KeyError(f'{len(missing)} pseudo uq_idx not found in unlabeled source, e.g. {missing[:5]}')
        self.positions = [self.pos_map[u] for u in self.uq_idxs]
        self.targets = self.labels   # để count_labeled_per_class / get_dataset_targets đọc được
        self._checked = 0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img, _true_label_unused, uq = self.source[self.positions[idx]]
        if self._checked < 3:   # kiểm tra ánh xạ vài lần đầu (rẻ)
            assert int(uq) == self.uq_idxs[idx], f'uq mismatch {int(uq)} != {self.uq_idxs[idx]}'
            self._checked += 1
        return img, self.labels[idx], self.uq_idxs[idx]


def create_pseudo_dataset(pseudo_samples, reload_source=None, pos_map=None):
    """Create dataset from pseudo samples.
    reload_source != None -> F1 (ReloadPseudoDataset). None -> hành vi v1."""
    import torch

    if reload_source is not None:
        return ReloadPseudoDataset(pseudo_samples, reload_source, pos_map=pos_map)
    if any('image' not in s for s in pseudo_samples):
        raise ValueError('pseudo samples without image tensor need reload_source '
                         '(bật --pseudo-reload-aug)')

    class PseudoDataset(torch.utils.data.Dataset):
        def __init__(self, samples):
            self.images = [s['image'] for s in samples]
            self.labels = [s['label'] for s in samples]
            # keep the real uq_idxs from the unlabeled pool so exclusion logic works
            self.uq_idxs = [s['uq_idx'] for s in samples]
        
        def __len__(self):
            return len(self.images)
        
        def __getitem__(self, idx):
            # Training loop expects 2 contrastive views per sample
            # (ContrastiveLearningViewGenerator); emit duplicated views so
            # collate/chunk(2) work like real dataset items.
            img = self.images[idx]
            return [img, img.clone()], self.labels[idx], self.uq_idxs[idx]
    
    return PseudoDataset(pseudo_samples)


def update_train_loader(train_loader, train_dataset, new_pseudo_samples, reload_source=None, args=None):
    """Create new train loader with pseudo samples added.
    reload_source: dataset unlabeled (transform train) để F1 đọc lại ảnh gốc."""
    import torch

    if not new_pseudo_samples:
        return train_loader

    pos_map = None
    if reload_source is not None and args is not None:
        pos_map = getattr(args, '_uq_pos_map', None)
        if pos_map is None:
            pos_map = _build_uq_position_map(reload_source)
            args._uq_pos_map = pos_map
    pseudo_dataset = create_pseudo_dataset(new_pseudo_samples, reload_source=reload_source, pos_map=pos_map)
    if args is not None:
        args.logger.info(f'[F1-PSEUDO] {type(pseudo_dataset).__name__}: {len(pseudo_dataset)} samples '
                         f'({"reloaded from original images, real 2-view aug" if reload_source is not None else "v1: stored tensor duplicated"})')
        if reload_source is not None:
            try:
                _it = pseudo_dataset[0]
                _views = _it[0]
                if isinstance(_views, (list, tuple)) and len(_views) >= 2:
                    _diff = float((_views[0] - _views[1]).abs().mean())
                    args.logger.info(f'[F1-PSEUDO] sanity: item0 has {len(_views)} views, '
                                     f'mean |v0-v1| = {_diff:.4f} (>0 means real augmentation)')
            except Exception as e:
                args.logger.warning(f'[F1-PSEUDO] sanity check failed: {e}')
    
    # Get original labeled and unlabeled
    original_labeled = train_dataset.labelled_dataset
    original_unlabeled = train_dataset.unlabelled_dataset
    
    # Create combined labeled dataset
    class CombinedLabeledDataset(torch.utils.data.Dataset):
        def __init__(self, ds1, ds2):
            self.ds1 = ds1
            self.ds2 = ds2
        
        def __len__(self):
            return len(self.ds1) + len(self.ds2)
        
        def __getitem__(self, idx):
            if idx < len(self.ds1):
                return self.ds1[idx]
            return self.ds2[idx - len(self.ds1)]
    
    combined_labeled = CombinedLabeledDataset(original_labeled, pseudo_dataset)
    
    # Create new merged dataset
    from data.data_utils import MergedDataset
    new_train_dataset = MergedDataset(
        labelled_dataset=combined_labeled,
        unlabelled_dataset=original_unlabeled
    )
    
    # Create new sampler
    label_len = len(combined_labeled)
    unlab_len = len(original_unlabeled)
    
    sample_weights = [1 if i < label_len else label_len / unlab_len 
                     for i in range(len(new_train_dataset))]
    sample_weights = torch.DoubleTensor(sample_weights)
    sampler = torch.utils.data.WeightedRandomSampler(
        sample_weights, num_samples=len(new_train_dataset)
    )
    
    # Create new loader
    new_loader = DataLoader(
        new_train_dataset,
        batch_size=train_loader.batch_size,
        shuffle=False,
        sampler=sampler,
        drop_last=True,
        pin_memory=True,
        num_workers=train_loader.num_workers
    )
    
    return new_loader



# ============================================================================
# PSEUDO LABELING UPDATE LOGIC
# ============================================================================

# ============================================================================
# PSEUDO-LABEL BIAS EVIDENCE (charts + ground-truth audit for diagnostics)
# All outputs are diagnostics only — nothing here feeds back into training.
# ============================================================================

def _pseudo_vis_dir(args):
    path = os.path.abspath(os.path.join(args.model_dir, os.pardir, 'visualizations'))
    os.makedirs(path, exist_ok=True)
    return path


def build_uq_to_true_label(unlabelled_dataset):
    """Map uq_idx -> true label over the whole unlabeled pool.

    Works for ConcatDataset (recursing) and plain datasets exposing .targets.
    Used ONLY by the contamination audit.
    """
    mapping = {}

    def _walk(ds):
        # ConcatDataset of LT subsets (the cifar pipeline builds 2 sub-datasets)
        inner = getattr(ds, 'datasets', None)
        if inner is not None:
            for d in inner:
                _walk(d)
            return
        targets = getattr(ds, 'targets', None)
        uq_idxs = getattr(ds, 'uq_idxs', None)
        if targets is not None and uq_idxs is not None:
            for t, u in zip(targets, uq_idxs):
                mapping[int(u)] = int(t)

    _walk(unlabelled_dataset)
    return mapping


def count_labeled_per_class(labeled_dataset, out):
    """Accumulate per-class counts of the original labeled set into `out`."""
    targets = getattr(labeled_dataset, 'targets', None)
    if targets is not None:
        for t in targets:
            c = int(t)
            out[c] = out.get(c, 0) + 1
    else:
        # ConcatDataset-style labeled set without .targets
        inner = getattr(labeled_dataset, 'datasets', None)
        if inner is not None:
            for d in inner:
                count_labeled_per_class(d, out)


def count_pseudo_into(class_counts, pseudo_samples):
    """Add pseudo samples into a running per-class count dict."""
    for s in pseudo_samples:
        c = int(s['label'])
        class_counts[c] = class_counts.get(c, 0) + 1


def audit_pseudo_samples(pseudo_samples, uq2true, num_labeled, args=None):
    """Wrapper: audit v1 + F3 (ánh xạ Hungarian cho dim novel) + F4 (rò rỉ theo
    nhóm Many/Med/Few) + thống kê theo cửa (door). Mọi key v1 giữ nguyên."""
    audit = _audit_pseudo_samples_v1(pseudo_samples, uq2true, num_labeled)
    try:
        audit.update(_audit_extra(pseudo_samples, uq2true, num_labeled, args))
    except Exception as e:
        if args is not None:
            args.logger.warning(f'[PSEUDO AUDIT] extra audit failed: {e}')
    return audit


def _audit_extra(pseudo_samples, uq2true, num_labeled, args):
    from collections import Counter, defaultdict
    from scipy.optimize import linear_sum_assignment
    out = {}
    # ---- F3: dim novel không có tương ứng cố định với nhãn thật ----
    # (a) purity theo dim: lớp thật chiếm đa số trong mỗi dim (không cần ánh xạ)
    # (b) Hungarian 1-1 giữa dim novel và lớp thật trên chính các mẫu đã chọn
    d2 = [(int(s['label']), uq2true.get(int(s['uq_idx']))) for s in pseudo_samples
          if int(s['label']) >= num_labeled and uq2true.get(int(s['uq_idx'])) is not None]
    out['n_novel_majority'] = 0
    out['n_novel_hungarian'] = 0
    out['novel_dim_purity'] = {}
    if d2:
        by_dim = defaultdict(Counter)
        for dim, t in d2:
            by_dim[dim][t] += 1
        for dim, cnt in by_dim.items():
            maj_t, maj_n = cnt.most_common(1)[0]
            out['n_novel_majority'] += maj_n
            out['novel_dim_purity'][int(dim)] = {'n': int(sum(cnt.values())), 'majority_true': int(maj_t),
                                                 'purity': round(maj_n / sum(cnt.values()), 3),
                                                 'majority_is_known': bool(maj_t < num_labeled)}
        dims = sorted(by_dim)
        trues = sorted({t for _, t in d2})
        W = np.zeros((len(dims), len(trues)), dtype=int)
        for i, dm in enumerate(dims):
            for j, t in enumerate(trues):
                W[i, j] = by_dim[dm][t]
        r, c = linear_sum_assignment(W.max() - W)
        out['n_novel_hungarian'] = int(W[r, c].sum())
    # ---- F4: mẫu novel bị cửa known nuốt, tách theo nhóm tần suất ----
    if args is not None:
        from model.diagnostics import class_group_sets, group_of
        groups = class_group_sets(args)
        sw = Counter()
        sel_by_kgroup = Counter()
        wrong_by_kgroup = Counter()
        for s in pseudo_samples:
            lbl = int(s['label'])
            t = uq2true.get(int(s['uq_idx']))
            if t is None or lbl >= num_labeled:
                continue
            kg = group_of(lbl, groups)
            sel_by_kgroup[kg] += 1
            if t != lbl:
                wrong_by_kgroup[kg] += 1
            if t >= num_labeled:
                sw[group_of(t, groups)] += 1
        out['d1_swallowed_by_ugroup'] = dict(sw)
        out['d1_selected_by_kgroup'] = dict(sel_by_kgroup)
        out['d1_wrong_by_kgroup'] = dict(wrong_by_kgroup)
    # ---- theo cửa ----
    doors = defaultdict(lambda: {'n': 0, 'correct': 0, 'true_novel': 0, 'true_known': 0})
    for s in pseudo_samples:
        dname = s.get('door', 'known' if int(s['label']) < num_labeled else 'novel')
        t = uq2true.get(int(s['uq_idx']))
        doors[dname]['n'] += 1
        if t is None:
            continue
        doors[dname]['correct'] += int(t == int(s['label']))
        doors[dname]['true_novel'] += int(t >= num_labeled)
        doors[dname]['true_known'] += int(t < num_labeled)
    out['by_door'] = {k: dict(v) for k, v in doors.items()}
    return out


def _audit_pseudo_samples_v1(pseudo_samples, uq2true, num_labeled):
    """Classify each selected pseudo sample against its true label, both doors.

    Pseudo-labels are already class IDs (head dims), so no Hungarian is needed —
    this is a direct comparison. Samples split by which door they were selected for:
      Direction 1 (known door, label < num_labeled) — existing keys, unchanged:
        n_true_correct         — pseudo label == true old-class label
        n_wrong_old            — truly another OLD class (confirmation-bias fuel)
        n_novel_contamination  — truly a NOVEL class mislabeled as old (novel swallowing)
        novel_true_labels      — Counter {true novel class: n} (which classes got eaten)
      Direction 2 (novel door, label >= num_labeled) — new keys (0 when
      known-only modes run, so old logs stay comparable):
        n_novel_correct        — pseudo novel dim == true novel label
        n_known_leakage        — truly a KNOWN class mislabeled as novel (reverse leak;
                                 pollutes both sides: known loses samples, novel gets noise)
        n_novel_confused       — truly another NOVEL class (novel-vs-novel mixup)
        known_leak_sources     — Counter {true known class: n} (which known classes leak out)
        novel_confused_true    — Counter {true novel class: n} (which novel classes get mixed)
      n_selected_d1 / n_selected_d2 — per-door sample counts.
    """
    from collections import Counter
    n_true_correct = n_wrong_old = n_novel = 0
    novel_true_labels = Counter()
    n_novel_correct = n_known_leak = n_novel_conf = 0
    known_leak_sources = Counter()
    novel_confused_true = Counter()
    n_d1 = n_d2 = 0
    # Per-outcome confidences (viec 5: reliability diagram ve post-hoc tu JSON).
    # pseudo sample nao thieu 'confidence' thi bo qua rieng diem conf (van dem so luong).
    c_ok, c_wo, c_sw, c_nok, c_lk, c_cf = [], [], [], [], [], []
    for s in pseudo_samples:
        true_lbl = uq2true.get(int(s['uq_idx']))
        if true_lbl is None:
            continue
        pseudo_lbl = int(s['label'])
        try:
            conf = float(s.get('confidence', float('nan')))
        except Exception:
            conf = float('nan')
        import math as _math
        has_conf = not _math.isnan(conf)
        if pseudo_lbl < num_labeled:
            # ---- Direction 1: selected as known ----
            n_d1 += 1
            if true_lbl < num_labeled:
                if true_lbl == pseudo_lbl:
                    n_true_correct += 1
                    if has_conf:
                        c_ok.append(conf)
                else:
                    n_wrong_old += 1
                    if has_conf:
                        c_wo.append(conf)
            else:
                n_novel += 1
                novel_true_labels[true_lbl] += 1
                if has_conf:
                    c_sw.append(conf)
        else:
            # ---- Direction 2: selected as novel ----
            n_d2 += 1
            if true_lbl >= num_labeled:
                if true_lbl == pseudo_lbl:
                    n_novel_correct += 1
                    if has_conf:
                        c_nok.append(conf)
                else:
                    n_novel_conf += 1
                    novel_confused_true[true_lbl] += 1
                    if has_conf:
                        c_cf.append(conf)
            else:
                n_known_leak += 1
                known_leak_sources[true_lbl] += 1
                if has_conf:
                    c_lk.append(conf)
    return {
        'n_selected_gt': len(pseudo_samples),
        'n_selected_d1': n_d1,
        'n_selected_d2': n_d2,
        'n_true_correct': n_true_correct,
        'n_wrong_old': n_wrong_old,
        'n_novel_contamination': n_novel,
        'novel_true_labels': dict(novel_true_labels),
        'n_novel_correct': n_novel_correct,
        'n_known_leakage': n_known_leak,
        'n_novel_confused': n_novel_conf,
        'known_leak_sources': dict(known_leak_sources),
        'novel_confused_true': dict(novel_confused_true),
        'conf_correct': c_ok,
        'conf_wrong_old': c_wo,
        'conf_swallowed': c_sw,
        'conf_novel_correct': c_nok,
        'conf_leak': c_lk,
        'conf_confused': c_cf,
    }


def _pct(n, d):
    return 100.0 * n / d if d > 0 else 0.0


def _top(counter_dict, k=5):
    """Top-k {class: n} entries sorted by count desc, for evidence logs."""
    return dict(sorted(counter_dict.items(), key=lambda kv: kv[1], reverse=True)[:k])


def log_pseudo_audit(audit, pseudo_iteration, target_class, args):
    """Print the 2-door audit verdict for one pseudo-labeling iteration.

    Direction 1 (known door) keeps the exact legacy format so old logs stay
    comparable. Direction 2 (novel door) prints only when novel pseudo samples
    exist. Ends with a cumulative evidence table over all iterations so far
    (history from args.pseudo_events + current audit).
    """
    sel = audit['n_selected_gt']
    if sel == 0:
        args.logger.info(f"[PSEUDO AUDIT iter {pseudo_iteration}] No samples selected — nothing to audit.")
        return
    d1 = audit.get('n_selected_d1', sel)
    d2 = audit.get('n_selected_d2', 0)

    args.logger.info("\n" + "-" * 60)
    args.logger.info(f"[PSEUDO AUDIT iter {pseudo_iteration}] Ground-truth check of selected pseudo labels"
                     + (f" (target class {target_class})" if target_class is not None else ""))

    # ---- Direction 1: known door (legacy format, unchanged) ----
    pct_ok = _pct(audit['n_true_correct'], d1)
    pct_wrong_old = _pct(audit['n_wrong_old'], d1)
    pct_novel = _pct(audit['n_novel_contamination'], d1)
    args.logger.info(f"  [D1 known door] n={d1}")
    args.logger.info(f"    Correct (old==old):        {audit['n_true_correct']:4d}/{d1} = {pct_ok:5.1f}%")
    args.logger.info(f"    WRONG OLD class:           {audit['n_wrong_old']:4d}/{d1} = {pct_wrong_old:5.1f}%")
    args.logger.info(f"    NOVEL class swallowed:     {audit['n_novel_contamination']:4d}/{d1} = {pct_novel:5.1f}%")
    if audit['novel_true_labels']:
        args.logger.info(f"    True identities of swallowed novel samples: "
                         f"{dict(sorted(audit['novel_true_labels'].items()))}")
    verdict = ("OK (<10% wrong)" if pct_ok >= 90 else
               "BIASED (10-30% wrong)" if pct_ok >= 70 else
               "HEAVILY BIASED (>30% wrong)")
    args.logger.info(f"    VERDICT D1: {verdict}")
    # F4: tách theo nhóm tần suất
    if audit.get('d1_selected_by_kgroup'):
        args.logger.info(f"    F4 selected by known group: {audit['d1_selected_by_kgroup']} | "
                         f"wrong by known group: {audit.get('d1_wrong_by_kgroup', {})}")
    if audit.get('d1_swallowed_by_ugroup'):
        args.logger.info(f"    F4 swallowed novel by U group: {audit['d1_swallowed_by_ugroup']}")
    if audit.get('by_door'):
        _bd = ' | '.join(f"{k}: n={v['n']} correct={_pct(v['correct'], v['n']):.0f}% "
                         f"trueNovel={v['true_novel']} trueKnown={v['true_known']}"
                         for k, v in sorted(audit['by_door'].items()))
        args.logger.info(f"    By door: {_bd}")

    # ---- Direction 2: novel door (new; silent when known-only modes run) ----
    if d2 == 0:
        args.logger.info(f"  [D2 novel door] n=0 — known-only selection, nothing to audit.")
    else:
        pct_nok = _pct(audit.get('n_novel_correct', 0), d2)
        pct_leak = _pct(audit.get('n_known_leakage', 0), d2)
        pct_conf = _pct(audit.get('n_novel_confused', 0), d2)
        args.logger.info(f"  [D2 novel door] n={d2}")
        args.logger.info(f"    Raw id match (dim==true):  {audit.get('n_novel_correct', 0):4d}/{d2} = {pct_nok:5.1f}%"
                         f"   (chỉ có nghĩa với oracle; dim novel KHÔNG cố định với nhãn)")
        args.logger.info(f"    F3 majority-purity:        {audit.get('n_novel_majority', 0):4d}/{d2} = "
                         f"{_pct(audit.get('n_novel_majority', 0), d2):5.1f}%   | F3 Hungarian 1-1: "
                         f"{audit.get('n_novel_hungarian', 0):4d}/{d2} = {_pct(audit.get('n_novel_hungarian', 0), d2):5.1f}%")
        _pur = audit.get('novel_dim_purity', {}) or {}
        if _pur:
            _bad = [d for d, v in _pur.items() if v['purity'] < 0.7 or v['majority_is_known']]
            args.logger.info(f"    F3 dims: {len(_pur)} used | purity<0.7 or majority-known: {len(_bad)} "
                             f"{sorted(_bad)[:10]}")
        args.logger.info(f"    KNOWN leaked as novel:     {audit.get('n_known_leakage', 0):4d}/{d2} = {pct_leak:5.1f}%")
        args.logger.info(f"    NOVEL-vs-NOVEL confused:   {audit.get('n_novel_confused', 0):4d}/{d2} = {pct_conf:5.1f}%")
        if audit.get('known_leak_sources'):
            args.logger.info(f"    Known classes leaking out: {_top(audit['known_leak_sources'])}")
        if audit.get('novel_confused_true'):
            args.logger.info(f"    Novel classes getting mixed: {_top(audit['novel_confused_true'])}")
        verdict2 = ("OK (<15% bad)" if (pct_leak + pct_conf) < 15 else
                    "RISKY (15-40% bad)" if (pct_leak + pct_conf) < 40 else
                    "HEAVILY BIASED (>40% bad)")
        args.logger.info(f"    VERDICT D2: {verdict2}")

    # ---- Cumulative evidence table (this iter + history) ----
    _log_audit_evidence_table(audit, pseudo_iteration, args)
    args.logger.info("-" * 60 + "\n")


def _log_audit_evidence_table(audit, pseudo_iteration, args):
    """Evidence table: per-iteration + cumulative contamination, both doors.

    History comes from args.pseudo_events (entries carry the same audit keys via
    **audit spread); the current audit is appended on top. Shows whether errors
    accumulate (drift) or stabilize — the core evidence for window decisions.
    """
    history = list(getattr(args, 'pseudo_events', []) or [])
    rows = []
    cum_d1_eaten = cum_d2_leak = cum_d2_conf = 0
    for ev in history:
        cum_d1_eaten += ev.get('n_novel_contamination', 0)
        cum_d2_leak += ev.get('n_known_leakage', 0)
        cum_d2_conf += ev.get('n_novel_confused', 0)
        rows.append((ev.get('iteration', '?'), ev.get('epoch', '?'),
                     ev.get('n_selected_d1', ev.get('n_selected_gt', 0)),
                     ev.get('n_novel_contamination', 0), cum_d1_eaten,
                     ev.get('n_selected_d2', 0),
                     ev.get('n_known_leakage', 0), cum_d2_leak))
    cum_d1_eaten += audit.get('n_novel_contamination', 0)
    cum_d2_leak += audit.get('n_known_leakage', 0)
    cum_d2_conf += audit.get('n_novel_confused', 0)
    cur_epoch = getattr(args, 'current_epoch', '?')
    rows.append((pseudo_iteration, cur_epoch,
                 audit.get('n_selected_d1', audit.get('n_selected_gt', 0)),
                 audit.get('n_novel_contamination', 0), cum_d1_eaten,
                 audit.get('n_selected_d2', 0),
                 audit.get('n_known_leakage', 0), cum_d2_leak))

    args.logger.info("  [EVIDENCE] Contamination across iterations (per-iter | cumulative):")
    args.logger.info("    iter | epoch | d1_sel | d1_novel_eaten(iter|cum) | d2_sel | d2_known_leak(iter|cum)")
    for r in rows:
        args.logger.info(f"    {r[0]:>4} | {str(r[1]):>5} | {r[2]:6d} | "
                         f"{r[3]:6d} | {r[4]:6d}          | {r[5]:6d} | "
                         f"{r[6]:6d} | {r[7]:6d}")
    # Cumulative top offenders on both doors (merged over history + current)
    from collections import Counter
    eaten, leaked = Counter(), Counter()
    for ev in history:
        eaten.update(ev.get('novel_true_labels', {}) or {})
        leaked.update(ev.get('known_leak_sources', {}) or {})
    eaten.update(audit.get('novel_true_labels', {}) or {})
    leaked.update(audit.get('known_leak_sources', {}) or {})
    if eaten:
        args.logger.info(f"    Cumulative novel classes eaten (top5): {_top(dict(eaten))}")
    if leaked:
        args.logger.info(f"    Cumulative known classes leaked (top5): {_top(dict(leaked))}")
    if cum_d2_conf:
        args.logger.info(f"    Cumulative novel-vs-novel confused: {cum_d2_conf}")


def log_labeled_distribution(orig_counts, cur_counts, pseudo_added_per_class, args):
    """Log how the labeled-set distribution drifts as pseudo samples pile up."""
    all_classes = sorted(set(orig_counts) | set(cur_counts))
    orig_vals = np.array([orig_counts.get(c, 0) for c in all_classes], dtype=float)
    cur_vals = np.array([cur_counts.get(c, 0) for c in all_classes], dtype=float)

    orig_max = orig_vals.max() if orig_vals.max() > 0 else 1.0
    cur_max = cur_vals.max() if cur_vals.max() > 0 else 1.0
    imb_orig = orig_max / max(orig_vals.min(), 1)
    imb_cur = cur_max / max(cur_vals.min(), 1)

    args.logger.info("[PSEUDO DISTRIBUTION] Labeled-set composition after injection:")
    for c, o, v in zip(all_classes, orig_vals, cur_vals):
        delta = int(v - o)
        args.logger.info(f"  Class {c}: {int(o):5d} -> {int(v):5d}  (+{delta})")
    args.logger.info(f"  Imbalance ratio (max/min): {imb_orig:.2f} -> {imb_cur:.2f}"
                     f"   {'(WORSE)' if imb_cur > imb_orig * 1.05 else '(~same/better)'}")


def save_per_class_accuracy_chart(per_class_stats, epoch, args):
    """Bar chart of per-class accuracy on known classes; saved every 10 epochs."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        classes = sorted(per_class_stats.keys())
        accuracies = [per_class_stats[c]['acc'] for c in classes]

        fig, ax = plt.subplots(figsize=(max(6, len(classes) * 0.7), 4.5))
        colors = ['green' if a >= 0.8 else 'orange' if a >= 0.5 else 'red' for a in accuracies]
        ax.bar(classes, accuracies, color=colors)
        mean_acc = float(np.mean(accuracies)) if len(accuracies) else 0.0
        ax.axhline(mean_acc, color='blue', linestyle='--',
                   label=f'Mean {mean_acc:.3f}')
        ax.set_ylim(0, 1)
        ax.set_xlabel('Known class')
        ax.set_ylabel('Cluster-matched accuracy')
        ax.set_title(f'Per-Class Accuracy — epoch {epoch}')
        ax.legend()
        plt.tight_layout()

        path = os.path.join(_pseudo_vis_dir(args), f'per_class_acc_epoch{epoch}.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        args.logger.info(f'[VISUALIZATION] Per-class accuracy chart: {path}')
        return path
    except Exception as e:
        args.logger.warning(f'[VISUALIZATION] Per-class chart failed: {e}')
        return None


def save_bias_evidence_chart(events, pseudo_iteration, args):
    """One figure per pseudo iteration: contamination pie + labeled drift bars."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        ev = events[-1]
        sel = max(ev['n_selected_gt'], 1)
        ok, wrong, novel = ev['n_true_correct'], ev['n_wrong_old'], ev['n_novel_contamination']

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

        # Panel 1: what did the model actually promote?
        sizes = [ok, wrong, novel]
        labels = [f'true correct\n{ok}', f'wrong old class\n{wrong}', f'novel swallowed\n{novel}']
        colors = ['#2e7d32', '#f9a825', '#c62828']
        total = sum(sizes)
        if total > 0:
            axes[0].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                        startangle=90, textprops={'fontsize': 9})
        axes[0].set_title(f'Select quality — iter {pseudo_iteration}\n'
                          f'{ev["n_selected_gt"]} samples promoted')

        # Panel 2: cumulative contamination across iterations
        iters = list(range(1, len(events) + 1))
        cum_sel = np.cumsum([e['n_selected_gt'] for e in events])
        cum_novel = np.cumsum([e['n_novel_contamination'] for e in events])
        cum_wrong = np.cumsum([e['n_wrong_old'] for e in events])
        with np.errstate(divide='ignore', invalid='ignore'):
            pct_bad = np.where(cum_sel > 0, 100.0 * (cum_novel + cum_wrong) / cum_sel, 0.0)
        axes[1].plot(iters, pct_bad, 'r-o')
        axes[1].set_xlabel('Pseudo iteration')
        axes[1].set_ylabel('% selected that are wrong/novel (cumulative)')
        axes[1].set_title('Cumulative pseudo-label error rate')
        axes[1].grid(True, alpha=0.3)

        # Panel 3: labeled-set drift (orig vs current, incl. pseudo)
        class_keys = sorted(k for k in events[-1] if k.startswith('labeled_c'))
        classes = [int(k[len('labeled_c'):]) for k in class_keys]
        vals = [events[-1][k] for k in class_keys]
        axes[2].bar([str(c) for c in classes], vals,
                    color=['steelblue'] * len(classes))
        axes[2].set_xlabel('Labeled class')
        axes[2].set_ylabel('Count (original + pseudo)')
        axes[2].set_title('Labeled-set distribution after injection')

        plt.tight_layout()
        path = os.path.join(_pseudo_vis_dir(args),
                            f'bias_evidence_iter{pseudo_iteration}.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        args.logger.info(f'[VISUALIZATION] Bias evidence chart: {path}')
        return path
    except Exception as e:
        args.logger.warning(f'[VISUALIZATION] Bias evidence chart failed: {e}')
        return None


def check_spare_args(args, parser):
    """Kiểm tra tổ hợp cờ SPARE / oracle; báo lỗi sớm thay vì chết giữa run."""
    if args.pseudo_mode == 4 and not args.use_parts:
        parser.error('--pseudo-mode 4 (SPARE) can --use-parts')
    if args.pseudo_mode == 4 and not args.enable_pseudo_labeling:
        parser.error('--pseudo-mode 4 can --enable-pseudo-labeling')
    if args.spare_birth and args.pseudo_mode != 4:
        parser.error('--spare-birth can --pseudo-mode 4')
    if (args.proto_update == 'sumcount' or args.ownership) and not args.use_parts:
        parser.error('--proto-update sumcount / --ownership can --use-parts')
    if args.ownership and args.proto_update != 'sumcount':
        parser.error('--ownership can --proto-update sumcount (Z tinh tu S, N)')
    if args.oracle_reroute != 'off' and not args.enable_pseudo_labeling:
        parser.error('--oracle-reroute can --enable-pseudo-labeling')
    if args.oracle_reroute in ('veto', 'purify') and args.pseudo_mode != 4:
        parser.error('--oracle-reroute veto/purify can --pseudo-mode 4')
    if args.oracle_reroute == 'purify' and not args.spare_birth:
        parser.error('--oracle-reroute purify can --spare-birth')
    if args.spare_calib == 'holdout' and args.calib_holdout_per_class <= 0:
        parser.error('--spare-calib holdout can --calib-holdout-per-class >= 1')
    if args.pseudo_mode == 4 or args.oracle_reroute != 'off' or args.spare_birth \
            or args.novel_assign == 'free':
        # mẫu từ các cửa mới không mang tensor ảnh -> bắt buộc đọc lại ảnh gốc
        args.pseudo_reload_aug = True


def get_parser():
    """Toàn bộ cờ dòng lệnh (tách ra hàm để tests/smoke_train_cpu.py dùng chung mặc định)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', default=256, type=int)
    parser.add_argument('--num-workers', default=8, type=int)
    parser.add_argument('--eval-funcs', type=list, default=['v2'])
    parser.add_argument('--dataset-name', type=str, default='cifar100')
    parser.add_argument('--prop-train-labels', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=-1,
                        help='Train seed cho repeats (paper: r1/r2/r3 dung 1/2/3). '
                             '-1 = legacy (luon 20364, khop moi run cu). '
                             'Split data van fix 416, KMeans eval van fix 0 — '
                             'seed chi doi init + sampler + aug.')
    parser.add_argument('--grad-from-block', type=int, default=11)
    parser.add_argument('--backbone', type=str, default='dinov2_vitb14',
                        choices=['dino_vitb16', 'dinov2_vitb14', 'dinov2_vitb14_reg'],
                        help='ViT backbone: DINOv1 B/16 or DINOv2 B/14 (default: dinov2_vitb14)')
    parser.add_argument('--use-logit-adjust', action='store_true', default=False,
                        help='A4: diem cong tail vao sup CE + fused CE theo tan suat '
                             'dist_est (tail gap). Tat = legacy.')
    parser.add_argument('--use-momentum-teacher', action='store_true', default=False,
                        help='A1: teacher CE rieng update EMA (m0->1 cosine) lam dap an '
                             'cluster loss thay vi student.detach(). Tat = legacy.')
    parser.add_argument('--teacher-m0', type=float, default=0.996,
                        help='A1: momentum khoi dau (cosine -> 1.0 cuoi train).')
    parser.add_argument('--early-stop-patience', type=int, default=50,
                        help='Dung train sau N test-rounds lien tiep khong co best moi '
                             '(giu best checkpoint + chay final report). 0 = tat. '
                             'Voi test_freq=1 thi N rounds = N epochs.')
    parser.add_argument('--resume', type=str, default='',
                        help='Duong dan checkpoint .pt de train tiep (tiep epoch, giu '
                             'best da biet). Cuu runs bi preempt.')
    parser.add_argument('--time-budget-hours', type=float, default=0,
                        help='Gioi han gio train (0 = tat). Het gio thi dung nhe nhang '
                             '+ chay final report, khong mat best.')
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=5e-5)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--exp-root', type=str, default=exp_root)
    parser.add_argument('--transform', type=str, default='imagenet')
    parser.add_argument('--sup-weight', type=float, default=0.35)
    parser.add_argument('--n-views', default=2, type=int)
    parser.add_argument('--memax-weight', type=float, default=1)
    parser.add_argument('--warmup-teacher-temp', default=0.07, type=float)
    parser.add_argument('--teacher-temp', default=0.04, type=float)
    parser.add_argument('--warmup-teacher-temp-epochs', default=30, type=int)
    parser.add_argument('--fp16', action='store_true', default=False)
    parser.add_argument('--print-freq', default=10, type=int)
    parser.add_argument('--exp-name', default='cifar100', type=str)
    parser.add_argument('--local-rank', default=-1, type=int)
    parser.add_argument('--p', default=1.1, type=float)
    parser.add_argument('--test-freq', default=1, type=int)
    parser.add_argument('--save-freq', '--save_freq', dest='save_freq', default=5, type=int,
                        help="Tan suat (so epoch) de luu model_last.pt (mac dinh: 5).")
    parser.add_argument('--unl-eval-freq', default=None, type=int,
                        help="Tan suat eval tren unlabeled-train pool (GCD protocol). "
                             "None = cung nhac voi --test-freq.")
    parser.add_argument('--quick-eval-freq', '--quick_eval_freq', dest='quick_eval_freq',
                        default=None, type=int,
                        help="Eval KMeans nhe moi N epoch (CL feats tren unlabeled pool, fit "
                             "subsample <=15k, 1 dong log [QUICK-KMEANS]). Khong anh huong "
                             "test() chinh, checkpoint hay per-class chart; bo qua nhung epoch "
                             "da co test(). Vi du: --quick-eval-freq 5")
    parser.add_argument('--ce-warmup', default=1, type=int)
    parser.add_argument('--est-freq', default=10, type=int)
    parser.add_argument('--labeled-classes', default=80, type=int)
    parser.add_argument('--config-file', default='', type=str)
    parser.add_argument('--alpha', default=0.8, type=float)
    parser.add_argument('--beta', default=0.5, type=float)
    parser.add_argument('--tro', default=0.5, type=float)
    parser.add_argument('--stop-epoch', default=200, type=int)
    parser.add_argument('--imb-ratio', default=100, type=int)
    parser.add_argument("--enable-pseudo-labeling", action="store_true", default=False)
    parser.add_argument("--pseudo-mode", type=int, default=1, choices=[0, 1, 2, 3, 4],
                        help="0=tat cua known (chi novel, ablation sach cho novel-door), "
                             "1=best TRAIN-acc (Cach A, sach), 2=threshold rai deu, "
                             "3=best conf unsupervised (Cach B, sach), "
                             "4=SPARE: moi lop known, phu quyet theo part (can --use-parts)")
    parser.add_argument("--confidence-threshold", type=float, default=0.9)
    parser.add_argument("--pseudo-conf-bar", type=float, default=0.5,
                        help="Mode 3: mau duoc tinh high-conf khi conf >= bar. "
                             "Class tot nhat = class co NHIEU mau high-conf nhat. "
                             "Chi dung khi --pseudo-bar-k <= 0.")
    parser.add_argument("--pseudo-bar-k", type=float, default=2.0,
                        help="Mode 3: bar tuong doi bar = k / num_classes "
                             "(CUB-200 -> 0.01 ~ giua p50-p90 thuc do; k <= 0 thi "
                             "dung --pseudo-conf-bar).")
    parser.add_argument("--pseudo-min-hi", type=int, default=10,
                        help="Mode 3: class can >= min_hi mau high-conf, khong thi SKIP "
                             "iteration (khong fallback nhu cu).")
    parser.add_argument("--pseudo-top-ratio", type=float, default=0.8,
                        help="Mode 1/3: fraction of highest-confidence target-class samples to keep")
    parser.add_argument("--max-samples-per-class", type=int, default=500)
    parser.add_argument("--pseudo-update-freq", type=int, default=1)
    parser.add_argument("--max-pseudo-iterations", type=int, default=3)
    parser.add_argument("--pseudo-warmup-epoch", type=int, default=30,
                        help="Chi bat dau bom pseudo tu epoch nay (cho feature/head on dinh)")
    # ---- Novel-door pseudo (D2): cluster-anchored, 1 cong tac duy nhat ----
    # Tat ca nguong duoi da co default; muon chay novel-pseudo chi can them
    # --enable-novel-pseudo (yeu cau --enable-pseudo-labeling bat truoc).
    parser.add_argument("--enable-novel-pseudo", action="store_true", default=False,
                        help="Bat cua novel (D2): KMeans tren CL-feature + 3 gates consensus "
                             "(stability/silhouette/agreement). Tat = known-only nhu cu.")
    parser.add_argument("--novel-warmup-epoch", type=int, default=50,
                        help="Mo cua novel muon hon known 20 epoch (feature novel can chin)")
    parser.add_argument("--novel-update-freq", type=int, default=10)
    parser.add_argument("--max-novel-iterations", type=int, default=2,
                        help="So iter novel toi da (50,60 voi default) — dong som chong drift")
    parser.add_argument("--novel-max-samples", type=int, default=100,
                        help="Cap moi novel dim (known dang 500) — de dat, it nhung chac")
    parser.add_argument("--novel-jaccard-th", type=float, default=0.6,
                        help="Stability: Jaccard tap thanh vien voi run seed khac")
    parser.add_argument("--novel-agree-th", type=float, default=0.7,
                        help="Agreement: ti le CE-pred cung 1 novel dim trong cum")
    parser.add_argument("--novel-min-size", type=int, default=10,
                        help="Cum nho hon thi bo (chong collapse)")
    parser.add_argument("--use-exact-exp-root", action="store_true", default=False)
    parser.add_argument("--vis-freq", type=int, default=10,
                        help="How often (epochs) to generate PCA, t-SNE, Confusion Matrices")
    
    # Phase 5: AdaPart-BaCon arguments and Ablations
    parser.add_argument("--use-parts", action="store_true", default=False, help="Enable AdaPart-BaCon architecture")
    parser.add_argument("--num-slots", type=int, default=3, help="Number of latent part slots (M)")
    parser.add_argument("--part-lambda", type=float, default=0.5, help="Weight for part logits in fused score")
    parser.add_argument("--tau-c", type=float, default=0.1, help="Temperature for Fused CE Loss")
    
    parser.add_argument("--ablate-fused-ce", action="store_true", default=False, help="Disable fused CE loss (W1 baseline)")
    parser.add_argument("--ablate-spatial-loss", action="store_true", default=False, help="Disable spatial diversity loss")
    parser.add_argument("--use-spatial-loss", action="store_true", default=False,
                        help="Opt-in to enable spatial diversity loss (MVP default OFF: harmful, see Row4_NoSpatial)")
    parser.add_argument("--ablate-confidence", action="store_true", default=False, help="Disable confidence filtering for novel updates")
    parser.add_argument("--ablate-adaptive-capacity", action="store_true", default=False, help="Disable distribution-adaptive gating")
    parser.add_argument("--ablate-concat-eval", action="store_true", default=False, help="Evaluate using CLS only instead of Concat (W2 baseline)")

    # ---------------- SỬA NỀN (F1–F4) ----------------
    parser.add_argument("--pseudo-reload-aug", action="store_true", default=False,
                        help="F1: mẫu pseudo đọc lại ảnh gốc theo uq_idx với transform train "
                             "(2 view augment thật) thay vì 1 tensor lưu sẵn nhân đôi. "
                             "Tự bật khi dùng --pseudo-mode 4 / --oracle-reroute / --spare-birth.")
    parser.add_argument("--kmeans-n-init", type=int, default=10,
                        help="F2: số lần khởi tạo K-means khi test (code cũ = 1 với sklearn>=1.4).")
    parser.add_argument("--eval-also-cls", action="store_true", default=False,
                        help="F2: khi eval concat bật, chạy thêm K-means trên CLS-only để so.")

    # ---------------- LOG / CHẨN ĐOÁN (Đường 2) ----------------
    parser.add_argument("--debug-level", type=int, default=1, choices=[0, 1, 2],
                        help="0 = log cũ; 1 = + tóm tắt epoch, chẩn đoán mỗi lần test, "
                             "debug/events.jsonl; 2 = + thống kê tensor mỗi print_freq batch")
    parser.add_argument("--debug-nan-stop", action="store_true", default=False,
                        help="Dừng run ngay khi loss NaN/Inf (mặc định chỉ log [NAN-GUARD]).")
    parser.add_argument("--diag-swallow", action="store_true", default=False,
                        help="Mỗi lần test: đo tỉ lệ novel bị head nuốt trên D_U ([SWALLOW-HEAD]).")
    parser.add_argument("--dump-feat-epochs", type=str, default="",
                        help="VD '50,100,last': dump feature fp16 (labeled, D_U, test) vào "
                             "<log_dir>/feats/feats_ep{E}.pt thay cho checkpoint nặng.")
    parser.add_argument("--dump-attn", action="store_true", default=False,
                        help="Dump thêm attention map của slot (cho visualize / hit-rate).")
    parser.add_argument("--save-slim-ckpt", action="store_true", default=False,
                        help="Lưu checkpoint gọn (chỉ tham số được train) ở các epoch dump "
                             "và cuối run: <model_dir>/model_slim_ep{E}.pt.")
    parser.add_argument("--final-eval-on", type=str, default="best", choices=["best", "last"],
                        help="final_report: best = nạp ckpt tốt nhất trên test (v1); last = trọng số "
                             "epoch cuối (giao thức của plan). --no-full-ckpt tự chuyển sang last.")
    parser.add_argument("--no-full-ckpt", action="store_true", default=False,
                        help="Không lưu model_last.pt / model_epoch*.pt / model_best_unlabeled.pt "
                             "(tiết kiệm ổ đĩa khi đã có slim ckpt + feature dump).")

    # ---------------- T0.8: ORACLE (dùng nhãn thật, chỉ chẩn đoán) ----------------
    parser.add_argument("--oracle-reroute", type=str, default="off",
                        choices=["off", "perfect", "noisy", "veto", "purify"],
                        help="perfect/noisy: đưa nhãn thật của mẫu bị nuốt vào train (đo GIÁ TRỊ NHÃN, không "
                             "phải định tuyến). veto: cửa known mode 4 phủ quyết theo nhãn thật (detector hoàn hảo). "
                             "purify: tách nhóm sinh lớp theo nhãn thật (gom nhóm hoàn hảo, cần --spare-birth).")
    parser.add_argument("--oracle-recall", type=float, default=0.3)
    parser.add_argument("--oracle-false-frac", type=float, default=0.3)
    parser.add_argument("--oracle-cap", type=int, default=20, help="tối đa mẫu / lớp novel / vòng")
    parser.add_argument("--oracle-seed", type=int, default=0)

    # ---------------- SỬA NỀN ĐỢT 2 (F5, F6, hiệu chỉnh split-conformal) ----------------
    parser.add_argument("--novel-assign", type=str, default="head", choices=["head", "free"],
                        help="F5. head = v1: cụm novel chỉ được giữ khi head đã đoán dim novel (head v1 không "
                             "bao giờ đoán -> cửa novel chết). free: cụm qua cổng size/stab/sil được gán dim novel "
                             "còn trống (hoặc dim cũ nếu trùng thành viên), không cần head.")
    parser.add_argument("--mode1-tiebreak", type=str, default="first", choices=["first", "rotate"],
                        help="F6. first = v1 (nhiều lớp acc=1.0 -> luôn lớp 0). rotate: chọn ngẫu nhiên trong các "
                             "lớp đồng hạng chưa chọn lần nào.")
    parser.add_argument("--calib-holdout-per-class", type=int, default=0,
                        help="Giữ ngoài k mẫu labeled mỗi lớp (lớp có >= --calib-holdout-min-n mẫu) khỏi MỌI loss, "
                             "dùng làm tập hiệu chỉnh. 0 = tắt. Bật ở cả run so sánh để tập labeled giống nhau.")
    parser.add_argument("--calib-holdout-min-n", type=int, default=3)
    parser.add_argument("--spare-calib", type=str, default="loo", choices=["loo", "holdout"],
                        help="Ngưỡng tau của mode 4: loo = từ mẫu labeled đã train (bị học thuộc -> quá chặt); "
                             "holdout = split-conformal trên tập giữ ngoài (cần --calib-holdout-per-class > 0).")
    parser.add_argument("--spare-birth-split-size", type=int, default=0,
                        help="Nhóm sinh lớp lớn hơn số này được tách bằng k-means trên CLS (k = ceil(n/size)). "
                             "0 = không tách. Gợi ý CUB-LT: 12.")

    # ---------------- SPARE tầng A ----------------
    parser.add_argument("--proto-update", type=str, default="ema", choices=["ema", "sumcount"],
                        help="ema = v1; sumcount = tổng/đếm kiểu e-means (chỉ mẫu labeled + đã promote)")
    parser.add_argument("--sumcount-gamma", type=float, default=0.5,
                        help="hệ số quên mỗi epoch của S, N (1.0 = không quên)")
    parser.add_argument("--proto-start-epoch", type=int, default=30,
                        help="epoch bắt đầu cập nhật prototype (v1 = 30)")
    parser.add_argument("--ownership", action="store_true", default=False,
                        help="thay sigmoid gate + L_gate/L_cap bằng trọng số eps+Z và prototype mượn anh em")
    parser.add_argument("--own-k0", type=float, default=5.0, help="độ co phương sai về trung bình chung")
    parser.add_argument("--own-eps", type=float, default=0.1, help="trọng số sàn của slot")
    parser.add_argument("--own-refresh-iters", type=int, default=20,
                        help="tính lại Z sau mỗi bao nhiêu batch (ngoài đầu mỗi epoch)")
    parser.add_argument("--spare-alpha", type=float, default=0.05, help="mức FPR mục tiêu của phủ quyết")
    parser.add_argument("--spare-tau-inflate", type=float, default=1.0,
                        help="nhân ngưỡng tau (>1 nếu null từ labeled quá chặt)")
    parser.add_argument("--spare-score", type=str, default="max", choices=["max", "mean"],
                        help="gộp z theo slot: max (SPARE) hoặc mean (ablation)")
    parser.add_argument("--spare-conf-bar", type=float, default=-1.0,
                        help="ngưỡng confidence (softmax(logit/0.1)) của ứng viên; <0 = k/C theo --pseudo-bar-k. "
                             "Dùng chung cho --oracle-reroute.")
    parser.add_argument("--spare-cap", type=int, default=30, help="tối đa mẫu nhận / lớp / vòng")
    parser.add_argument("--spare-max-total", type=int, default=600, help="tối đa mẫu nhận / vòng")
    parser.add_argument("--spare-stats-include-pseudo", action="store_true", default=False,
                        help="dựng thống kê kiểm định từ cả mẫu đã promote (mặc định: chỉ labeled gốc)")

    # ---------------- SPARE tầng B ----------------
    parser.add_argument("--spare-birth", action="store_true", default=False,
                        help="gom mẫu bị phủ quyết thành lớp con ở dim novel trống (cần --pseudo-mode 4)")
    parser.add_argument("--spare-birth-gamma", type=float, default=0.5, help="cos tối thiểu giữa hướng lệch")
    parser.add_argument("--spare-birth-min", type=int, default=5, help="số mẫu tối thiểu của 1 nhóm")
    parser.add_argument("--spare-birth-persist", type=int, default=2,
                        help="nhóm phải xuất hiện bao nhiêu vòng liên tiếp (1 = không cần)")
    parser.add_argument("--spare-max-births", type=int, default=10, help="tối đa lớp sinh / vòng")
    return parser


if __name__ == "__main__":

    parser = get_parser()

    # ----------------------
    # INIT
    # ----------------------

    args = parser.parse_args()
    pid = os.getpid()
    print('MY PID:', pid)

    if args.config_file != '':
        with open('configs/' + args.config_file, 'r') as f:
            args = parser.parse_args(f.read().split())

    check_spare_args(args, parser)


    device = torch.device('cuda:0')
    args = get_class_splits(args)
    if args.dataset_name == 'cifar10':
        total_class = 10
    elif args.dataset_name == 'cub200':
        total_class = 200
    elif args.dataset_name == 'stanford_cars':
        total_class = 196
    elif args.dataset_name == 'fgvc_aircraft':
        total_class = 100
    elif args.dataset_name in ('herbarium19', 'herbarium_19', 'herb19', 'her19', 'herbarium'):
        total_class = 683
    else:
        total_class = 100

    if hasattr(args, 'train_classes') and args.train_classes is not None and getattr(args, 'labeled_classes', 80) == 80 and args.dataset_name != 'cifar100':
        args.labeled_classes = len(args.train_classes)
    else:
        args.train_classes = range(args.labeled_classes)
    args.unlabeled_classes = range(len(args.train_classes), total_class)

    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.num_classes = args.num_labeled_classes + args.num_unlabeled_classes
    args.mlp_out_dim = args.num_labeled_classes + args.num_unlabeled_classes
    init_experiment(args, runner_name=['BaCon'])
    args.logger.info(f'Using evaluation function {args.eval_funcs[0]} to print results')
    
    torch.backends.cudnn.benchmark = True

    args.interpolation = 3
    args.crop_pct = 0.875

    from model.backbone import load_backbone, backbone_spec, set_finetune_blocks
    backbone = load_backbone(args.backbone)

    spec = backbone_spec(args.backbone)
    args.image_size = spec['image_size']
    args.feat_dim = spec['feat_dim']
    args.patch_size = spec['patch_size']
    args.num_mlp_layers = 3

    # ----------------------
    # HOW MUCH OF BASE MODEL TO FINETUNE
    # ----------------------
    # Only finetune layers from block 'args.grad_from_block' onwards.
    # set_finetune_blocks handles both DINOv1 (block.<i>) and DINOv2
    # (blocks.<i> / chunked blocks.<c>.<i>) param names.
    set_finetune_blocks(backbone, args.grad_from_block)

    args.logger.info(f"model build: backbone={args.backbone} "
                     f"(feat_dim={args.feat_dim}, patch={args.patch_size})")

    # --------------------
    # CONTRASTIVE TRANSFORM
    # --------------------
    train_transform, test_transform = get_transform(args.transform, image_size=args.image_size, args=args)
    train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=args.n_views)
    # --------------------
    # DATASETS
    # --------------------
    train_dataset, test_dataset, unlabelled_train_examples_test, datasets = get_datasets(args.dataset_name,
                                                                                         train_transform,
                                                                                         test_transform,
                                                                                         args)

    # Train seed: --seed >= 0 -> dung seed do (repeats r1/r2/r3 cho paper).
    # --seed -1 (default) -> legacy: randint sau khi pipeline da seed cung 416
    # nen LUON ra 20364 (da verify) — giu de so duoc voi moi run cu.
    if getattr(args, 'seed', -1) is not None and int(getattr(args, 'seed', -1)) >= 0:
        seed = int(args.seed)
    else:
        seed = torch.randint(0, 100000, (1,)).item()
    args.train_seed = seed
    try:
        args.logger.info(f'[SEED] train_seed={seed} '
                         f"({'explicit --seed' if getattr(args, 'seed', -1) is not None and int(getattr(args, 'seed', -1)) >= 0 else 'legacy-20364'})")
    except Exception:
        print(f'[SEED] train_seed={seed}')
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    # --------------------
    # TẬP HIỆU CHỈNH (split-conformal): giữ ngoài vài mẫu labeled khỏi mọi loss
    # --------------------
    calib_dataset = None
    if int(getattr(args, 'calib_holdout_per_class', 0) or 0) > 0:
        from model.spare import split_labeled_holdout
        _lab_train, calib_dataset, _ho_info = split_labeled_holdout(
            train_dataset.labelled_dataset, int(args.calib_holdout_per_class),
            int(getattr(args, 'calib_holdout_min_n', 3)), seed=12345 + int(seed))
        train_dataset.labelled_dataset = _lab_train
        args.logger.info(f"[HOLDOUT] calibration split: kept {_ho_info['n_train']} labeled for training, "
                         f"held out {_ho_info['n_holdout']} samples from {_ho_info['n_classes']} classes "
                         f"(classes with >= {_ho_info['min_n']} labeled, {_ho_info['per_class']}/class)")

    # --------------------
    # SAMPLER
    # Sampler which balances labelled and unlabelled examples in each batch
    # --------------------
    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)

    sample_weights = [1 if i < label_len else label_len / unlabelled_len for i in range(len(train_dataset))]
    sample_weights = torch.DoubleTensor(sample_weights)
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(train_dataset))

    train_all_test_trans = deepcopy(train_dataset)
    train_labelled_test_trans = deepcopy(train_dataset.labelled_dataset)
    train_unlabelled_test_trans = deepcopy(train_dataset.unlabelled_dataset)

    train_all_test_trans.labelled_dataset.transform = test_transform

    train_all_test_trans.unlabelled_dataset.datasets[0].transform = test_transform
    train_all_test_trans.unlabelled_dataset.datasets[1].transform = test_transform
    train_unlabelled_test_trans.datasets[0].transform = test_transform
    train_unlabelled_test_trans.datasets[1].transform = test_transform
    train_labelled_test_trans.transform = test_transform


    # --------------------
    # DATALOADERS
    # --------------------
    train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False,
                              sampler=sampler, drop_last=True, pin_memory=True,
                              persistent_workers=args.num_workers > 0)
    test_loader_unlabelled = DataLoader(unlabelled_train_examples_test, num_workers=args.num_workers,
                                        batch_size=256, shuffle=False, pin_memory=False)
    test_loader_labelled = DataLoader(test_dataset, num_workers=args.num_workers,
                                      batch_size=256, shuffle=False, pin_memory=False)

    train_all_test_trans_loader = DataLoader(train_all_test_trans, num_workers=args.num_workers,
                                      batch_size=256, shuffle=False, pin_memory=False)
    train_labelled_test_trans_loader = DataLoader(train_labelled_test_trans, num_workers=args.num_workers,
                                      batch_size=256, shuffle=False, pin_memory=False)
    train_unlabelled_test_trans_loader = DataLoader(train_unlabelled_test_trans, num_workers=args.num_workers,
                                      batch_size=256, shuffle=False, pin_memory=False)
    calib_test_trans_loader = None
    if calib_dataset is not None:
        calib_test_trans = deepcopy(calib_dataset)
        calib_test_trans.transform = test_transform
        calib_test_trans_loader = DataLoader(calib_test_trans, num_workers=args.num_workers,
                                             batch_size=256, shuffle=False, pin_memory=False)

    # ----------------------
    # PROJECTION HEAD
    # ----------------------

    from model import vision_transformer as vits


    cl_head = vits.__dict__['DINOHead'](in_dim=args.feat_dim, out_dim=65536, nlayers=args.num_mlp_layers)
    ce_head = CE_Head(in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers)

    cl_backbone = deepcopy(backbone)
    ce_backbone = deepcopy(backbone)

    # ----------------------
    # TRAIN
    # ----------------------

    ce_backbone = ce_backbone.to(device)
    ce_head = ce_head.to(device)
    cl_backbone = cl_backbone.to(device)
    cl_head = cl_head.to(device)
    
    try:
        train_dual(ce_backbone, ce_head, cl_backbone, cl_head, train_loader, test_loader_labelled, args,
                   unlabeled_train_eval_loader=train_unlabelled_test_trans_loader,
                   labeled_eval_loader=train_labelled_test_trans_loader,
                   calib_eval_loader=calib_test_trans_loader)
    except Exception:
        # Ghi traceback đầy đủ vào log.txt + CRASH.txt để debug sau (run trên server/Kaggle).
        import traceback
        _tb = traceback.format_exc()
        try:
            args.logger.error('[CRASH] train_dual raised:\n' + _tb)
            with open(os.path.join(args.log_dir, 'CRASH.txt'), 'w', encoding='utf-8') as _f:
                _f.write(f'epoch={getattr(args, "current_epoch", "?")}\n{_tb}')
        except Exception:
            print(_tb)
        raise







