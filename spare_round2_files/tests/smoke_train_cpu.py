"""Smoke test: chạy THẬT train_dual() của model/bacon.py trên CPU, dữ liệu giả,
ViT tí hon — để bắt lỗi code (crash, sai shape, sai cờ) trong vài phút mà
không cần GPU, CUB hay DINOv2.

Chạy từ thư mục gốc repo:
    python tests/smoke_train_cpu.py            # chạy mọi cấu hình
    python tests/smoke_train_cpu.py spare_full # chỉ 1 cấu hình
    SMOKE_KEEP=1 python tests/smoke_train_cpu.py spare_full   # giữ lại log để xem

Kết quả mong đợi: dòng cuối "ALL SMOKE CONFIGS PASSED". Số accuracy ở đây
KHÔNG có ý nghĩa (dữ liệu giả, 6 epoch) — chỉ kiểm tra code chạy hết và
log/feature/ckpt được ghi ra.

Dữ liệu giả: 5 lớp known + 5 lớp novel, ảnh 36x36 chia 4 ô màu ("part").
Lớp novel 5+k là "anh em" của lớp known k: giống hệt trừ 1 ô — đúng tình huống
SPARE nhắm tới.
"""

import glob
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Vá các chỗ code repo gọi thẳng CUDA để chạy được trên CPU (chỉ trong test)
# ---------------------------------------------------------------------------
torch.Tensor.cuda = lambda self, *a, **k: self
_orig_to = torch.Tensor.to


def _cpu_to(self, *args, **kwargs):
    def fix(a):
        if isinstance(a, str) and a.startswith('cuda'):
            return 'cpu'
        if isinstance(a, torch.device) and a.type == 'cuda':
            return torch.device('cpu')
        return a
    args = tuple(fix(a) for a in args)
    if 'device' in kwargs:
        kwargs['device'] = fix(kwargs['device'])
    return _orig_to(self, *args, **kwargs)


torch.Tensor.to = _cpu_to
_orig_load = torch.load
torch.load = lambda *a, **k: _orig_load(*a, **{**k, 'map_location': 'cpu', 'weights_only': False})

import warnings
warnings.filterwarnings('ignore')

from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset

import model.bacon as B
from data.augmentations import get_transform
from data.data_utils import MergedDataset
from model.loss import ContrastiveLearningViewGenerator, info_nce_logits
from util.general_utils import init_experiment


# ---------------------------------------------------------------------------
# ViT tí hon cùng giao diện DINOv2 mà repo dùng
# ---------------------------------------------------------------------------
class TinyBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 2, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        # đặt tên fc1/fc2 như DINOv2 (KHÔNG dùng nn.Sequential: tên 'mlp.2.weight' làm
        # parse_block_index của repo hiểu nhầm là block 2 -> prefix bị mở gradient)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm2(x))))


class TinyViT(nn.Module):
    num_register_tokens = 0

    def __init__(self, d=32, depth=2, patch=8, img=32):
        super().__init__()
        n = (img // patch) ** 2
        self.patch_embed = nn.Conv2d(3, d, patch, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, 1 + n, d) * 0.02)
        self.blocks = nn.ModuleList([TinyBlock(d) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Identity()

    def prepare_tokens_with_masks(self, x, masks=None):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        return torch.cat([cls, x], 1) + self.pos

    def forward(self, x):
        x = self.prepare_tokens_with_masks(x)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x)[:, 0])


# ---------------------------------------------------------------------------
# Dữ liệu giả có cấu trúc part
# ---------------------------------------------------------------------------
class FakeDataset(Dataset):
    def __init__(self, imgs, targets, uq_idxs, transform):
        self.imgs = imgs
        self.targets = list(targets)
        self.uq_idxs = np.array(uq_idxs)
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        img = Image.fromarray(self.imgs[i])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i], self.uq_idxs[i]


def make_data(seed=0, NL=5):
    rng = np.random.RandomState(seed)
    base = rng.randint(30, 225, size=(NL, 4, 3))
    colors = {}
    for k in range(NL):
        colors[k] = base[k].copy()
        nov = base[k].copy()
        nov[k % 4] = 255 - nov[k % 4]          # khác đúng 1 ô
        colors[NL + k] = nov

    def img_of(c):
        a = np.zeros((36, 36, 3), dtype=np.float32)
        q = [(slice(0, 18), slice(0, 18)), (slice(0, 18), slice(18, 36)),
             (slice(18, 36), slice(0, 18)), (slice(18, 36), slice(18, 36))]
        for j, (ys, xs) in enumerate(q):
            a[ys, xs] = colors[c][j]
        a += rng.normal(0, 25, size=a.shape)
        return np.clip(a, 0, 255).astype(np.uint8)

    lab_n = [12, 8, 5, 3, 2]
    unl_k_n = [20, 15, 10, 6, 4]
    unl_u_n = [20, 14, 9, 6, 4]
    test_n = 8
    uq = [0]

    def build(spec):
        imgs, ts, us = [], [], []
        for c, n in spec:
            for _ in range(n):
                imgs.append(img_of(c))
                ts.append(c)
                us.append(uq[0])
                uq[0] += 1
        return imgs, ts, us
    L = build([(c, lab_n[c]) for c in range(NL)])
    UK = build([(c, unl_k_n[c]) for c in range(NL)])
    UU = build([(NL + k, unl_u_n[k]) for k in range(NL)])
    T = build([(c, test_n) for c in range(2 * NL)])
    return L, UK, UU, T


# ---------------------------------------------------------------------------
BASE = ['--epochs', '6', '--stop-epoch', '6', '--batch-size', '16', '--num-workers', '0',
        '--test-freq', '2', '--est-freq', '3', '--grad-from-block', '1', '--print-freq', '2',
        '--vis-freq', '0', '--early-stop-patience', '0', '--warmup-teacher-temp-epochs', '2',
        '--imb-ratio', '10', '--labeled-classes', '5', '--dataset-name', 'cub200']
PSEUDO = ['--enable-pseudo-labeling', '--pseudo-warmup-epoch', '2', '--pseudo-update-freq', '1',
          '--max-pseudo-iterations', '3', '--max-samples-per-class', '20']
NOVEL = ['--enable-novel-pseudo', '--novel-warmup-epoch', '3', '--novel-update-freq', '1',
         '--max-novel-iterations', '2', '--novel-min-size', '2', '--novel-agree-th', '0.0',
         '--novel-jaccard-th', '0.0']
PARTS = ['--use-parts', '--num-slots', '3', '--proto-start-epoch', '1']
DIAG = ['--diag-swallow', '--dump-feat-epochs', '3,last', '--save-slim-ckpt', '--eval-also-cls',
        '--debug-level', '2']

CONFIGS = {
    # v1 giữ nguyên hành vi (pseudo tensor lưu sẵn), có teacher + novel door
    'v1_full': BASE + PSEUDO + NOVEL + PARTS + DIAG + ['--pseudo-mode', '1', '--use-momentum-teacher'],
    # F1 bật
    'v1_fixbase': BASE + PSEUDO + NOVEL + PARTS + ['--pseudo-mode', '1', '--pseudo-reload-aug',
                                                   '--final-eval-on', 'last'],
    # BaCon không part + pseudo
    'bacon_dual': BASE + PSEUDO + ['--pseudo-mode', '1', '--diag-swallow'],
    # part, không pseudo
    'proto_only': BASE + PARTS + ['--diag-swallow', '--dump-feat-epochs', 'last'],
    # oracle T0.8
    'oracle_noisy': BASE + PSEUDO + PARTS + ['--pseudo-mode', '1', '--oracle-reroute', 'noisy',
                                             '--oracle-recall', '0.5'],
    'oracle_perfect': BASE + PSEUDO + PARTS + ['--pseudo-mode', '1', '--oracle-reroute', 'perfect'],
    # SPARE tầng A: sumcount, không ownership, mode 4, gộp mean
    'spare_A_mean': BASE + PSEUDO + PARTS + ['--pseudo-mode', '4', '--proto-update', 'sumcount',
                                             '--spare-score', 'mean', '--spare-alpha', '0.2',
                                             '--pseudo-bar-k', '0.5'],
    # SPARE đủ: sumcount + ownership + mode 4 + sinh lớp + novel door + chẩn đoán
    'spare_full': BASE + PSEUDO + NOVEL + PARTS + DIAG + [
        '--pseudo-mode', '4', '--proto-update', 'sumcount', '--ownership', '--spare-alpha', '0.3',
        '--spare-birth', '--spare-birth-min', '2', '--spare-birth-persist', '1',
        '--spare-birth-gamma', '0.0', '--no-full-ckpt', '--spare-cap', '5', '--pseudo-bar-k', '0.5'],
    # ---- đợt 2 ----
    # F5 (cửa novel không cần head) + F6 (mode 1 xoay vòng)
    'v1_f5f6': BASE + PSEUDO + NOVEL + PARTS + ['--pseudo-mode', '1', '--novel-assign', 'free',
                                               '--mode1-tiebreak', 'rotate', '--use-momentum-teacher'],
    # mode 4 + hiệu chỉnh split-conformal + F5
    'spare_cal': BASE + PSEUDO + NOVEL + PARTS + [
        '--pseudo-mode', '4', '--proto-update', 'sumcount', '--ownership', '--novel-assign', 'free',
        '--calib-holdout-per-class', '1', '--spare-calib', 'holdout', '--spare-alpha', '0.3',
        '--pseudo-bar-k', '0.5'],
    # sinh lớp có tách nhóm + oracle purify
    'spare_b2_purify': BASE + PSEUDO + PARTS + [
        '--pseudo-mode', '4', '--proto-update', 'sumcount', '--ownership', '--spare-alpha', '0.3',
        '--spare-birth', '--spare-birth-min', '2', '--spare-birth-persist', '1', '--spare-birth-gamma', '0.0',
        '--spare-birth-split-size', '4', '--oracle-reroute', 'purify', '--pseudo-bar-k', '0.5',
        '--calib-holdout-per-class', '1', '--spare-calib', 'holdout'],
    # sinh lớp có tách nhóm lớn bằng k-means (không oracle)
    'spare_b2_split': BASE + PSEUDO + PARTS + [
        '--pseudo-mode', '4', '--proto-update', 'sumcount', '--ownership', '--spare-alpha', '0.3',
        '--spare-birth', '--spare-birth-min', '2', '--spare-birth-persist', '1', '--spare-birth-gamma', '0.0',
        '--spare-birth-split-size', '3', '--pseudo-bar-k', '0.5'],
    # oracle veto (detector hoàn hảo)
    'oracle_veto': BASE + PSEUDO + PARTS + ['--pseudo-mode', '4', '--oracle-reroute', 'veto',
                                            '--pseudo-bar-k', '0.5'],
}


def build_and_run(name, cli, exp_root):
    parser = B.get_parser()
    args = parser.parse_args(cli + ['--exp-name', name, '--exp-root', exp_root])
    B.check_spare_args(args, parser)
    NL = 5
    args.train_classes = range(NL)
    args.unlabeled_classes = range(NL, 2 * NL)
    args.num_labeled_classes = NL
    args.num_unlabeled_classes = NL
    args.num_classes = 2 * NL
    args.mlp_out_dim = 2 * NL
    init_experiment(args, runner_name=['smoke'])
    args.interpolation = 3
    args.crop_pct = 0.875
    args.image_size = 32
    args.feat_dim = 32
    args.patch_size = 8
    args.num_mlp_layers = 3
    args.backbone = 'tiny'
    args.train_seed = 0
    torch.manual_seed(0)
    np.random.seed(0)

    train_t, test_t = get_transform('imagenet', image_size=32, args=args)
    train_t = ContrastiveLearningViewGenerator(base_transform=train_t, n_views=2)
    L, UK, UU, T = make_data()
    lab = FakeDataset(*L, transform=train_t)
    unl = ConcatDataset([FakeDataset(*UK, transform=train_t), FakeDataset(*UU, transform=train_t)])
    train_dataset = MergedDataset(lab, unl)
    calib_ds = None
    if args.calib_holdout_per_class > 0:      # giống __main__ của bacon.py
        from model.spare import split_labeled_holdout
        train_dataset.labelled_dataset, calib_ds, info = split_labeled_holdout(
            train_dataset.labelled_dataset, args.calib_holdout_per_class, args.calib_holdout_min_n, seed=12345)
        args.logger.info(f"[HOLDOUT] calibration split: {info}")
        lab = train_dataset.labelled_dataset
    test_ds = FakeDataset(*T, transform=test_t)

    from copy import deepcopy
    tr_all = deepcopy(train_dataset)
    tr_lab = deepcopy(train_dataset.labelled_dataset)
    tr_unl = deepcopy(train_dataset.unlabelled_dataset)
    tr_all.labelled_dataset.transform = test_t
    tr_all.unlabelled_dataset.datasets[0].transform = test_t
    tr_all.unlabelled_dataset.datasets[1].transform = test_t
    tr_unl.datasets[0].transform = test_t
    tr_unl.datasets[1].transform = test_t
    tr_lab.transform = test_t

    ll, ul = len(lab), len(unl)
    w = torch.DoubleTensor([1 if i < ll else ll / ul for i in range(len(train_dataset))])
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(train_dataset))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    all_loader = DataLoader(tr_all, batch_size=64, shuffle=False)
    lab_loader = DataLoader(tr_lab, batch_size=64, shuffle=False)
    unl_loader = DataLoader(tr_unl, batch_size=64, shuffle=False)
    calib_loader = None
    if calib_ds is not None:
        cal = deepcopy(calib_ds)
        cal.transform = test_t
        calib_loader = DataLoader(cal, batch_size=64, shuffle=False)
        assert train_dataset.labelled_dataset.transform is not test_t, 'holdout transform leaked into train'

    # biến global mà bacon.py dùng
    B.args = args
    B.device = torch.device('cpu')
    B.train_all_test_trans_loader = all_loader
    B.train_labelled_test_trans_loader = lab_loader
    B.info_nce_logits = lambda features, **k: info_nce_logits(features, device='cpu', **k)

    from model import vision_transformer as vits
    from model.backbone import set_finetune_blocks
    backbone = TinyViT()
    set_finetune_blocks(backbone, args.grad_from_block)
    _tr = [n for n, p in backbone.named_parameters() if p.requires_grad]
    assert all(n.startswith(f'blocks.{args.grad_from_block}') for n in _tr), _tr
    cl_head = vits.__dict__['DINOHead'](in_dim=32, out_dim=256, nlayers=3)
    ce_head = B.CE_Head(in_dim=32, out_dim=args.mlp_out_dim, nlayers=3)
    cl_backbone = deepcopy(backbone)
    ce_backbone = deepcopy(backbone)
    B.train_dual(ce_backbone, ce_head, cl_backbone, cl_head, train_loader, test_loader, args,
                 unlabeled_train_eval_loader=unl_loader, labeled_eval_loader=lab_loader,
                 calib_eval_loader=calib_loader)
    return args


def check_outputs(name, args):
    """Kiểm tra file đầu ra + các dòng log quan trọng."""
    log = open(os.path.join(args.log_dir, 'log.txt'), encoding='utf-8').read()
    problems = []
    must = ['[RUN-INFO]', '[GROUPS]', '[DBG-EPOCH]', '[EVAL-INFO]', '[SWALLOW-KM]', 'FINAL SUMMARY']
    if getattr(args, 'diag_swallow', False):
        must.append('[SWALLOW-HEAD]')
    if getattr(args, 'enable_pseudo_labeling', False):
        must += ['[PSEUDO AUDIT', 'By door']
    if getattr(args, 'pseudo_mode', 1) == 4:
        must += ['[SPARE-ROUND', '[SPARE-VETO-GT] AUROC', '[SPARE-OWN]']
    if getattr(args, 'spare_birth', False):
        must.append('[SPARE-BIRTH]')
        if getattr(args, 'ownership', False):
            must.append('[DBG-BORN]')
    if getattr(args, 'ownership', False):
        must.append('[DBG-OWN]')
    if getattr(args, 'oracle_reroute', 'off') in ('perfect', 'noisy', 'veto'):
        must.append('[ORACLE-')
    if getattr(args, 'calib_holdout_per_class', 0) > 0:
        must.append('[HOLDOUT]')
        if getattr(args, 'pseudo_mode', 1) == 4:
            must.append('[SPARE-CALIB-HOLDOUT]')
    if getattr(args, 'novel_assign', 'head') == 'free' and getattr(args, 'enable_novel_pseudo', False):
        must.append('assign=free')
    if getattr(args, 'mode1_tiebreak', 'first') == 'rotate':
        must.append('[MODE 1-ROTATE]')
    if getattr(args, 'spare_birth_split_size', 0) > 0 or getattr(args, 'oracle_reroute', 'off') == 'purify':
        must.append('[SPARE-BIRTH-SPLIT]')
    if getattr(args, 'pseudo_reload_aug', False):
        must.append('[F1-PSEUDO] sanity')
    if getattr(args, 'eval_also_cls', False):
        must.append('[EVAL-CLS-ONLY]')
    if getattr(args, 'dump_feat_epochs', ''):
        must.append('[DUMP] ep')
    if getattr(args, 'save_slim_ckpt', False):
        must.append('[SLIM-CKPT]')
    for m in must:
        if m not in log:
            problems.append(f'missing log line: {m}')
    for bad in ('[DUMP] failed', 'diag failed', '[SWALLOW-HEAD] failed', 'extra audit failed',
                '[DBG-BANK] failed', 'Traceback', '[NOVEL-PSEUDO] Failed'):
        if bad in log:
            problems.append(f'found error marker in log: {bad}')
    for f in ('test_history.json', 'pseudo_events.json', os.path.join('debug', 'events.jsonl'),
              os.path.join('debug', 'run_info.json')):
        p = os.path.join(args.log_dir, f)
        if not os.path.exists(p):
            problems.append(f'missing file {f}')
    th = json.load(open(os.path.join(args.log_dir, 'test_history.json')))
    if not th:
        problems.append('empty test_history.json')
    if getattr(args, 'dump_feat_epochs', ''):
        dumps = glob.glob(os.path.join(args.log_dir, 'feats', 'feats_ep*.pt'))
        if not dumps:
            problems.append('no feature dump')
        else:
            pk = torch.load(dumps[0])
            for sp in ('L', 'U', 'T'):
                if sp not in pk['splits']:
                    problems.append(f'dump missing split {sp}')
    if getattr(args, 'save_slim_ckpt', False):
        slims = glob.glob(os.path.join(args.model_dir, 'model_slim_ep*.pt'))
        if not slims:
            problems.append('no slim ckpt')
        else:
            # nạp lại qua tools/part_viz_common (đường dùng bởi part_keypoint_hitrate.py)
            import model.backbone as MB
            from tools.part_viz_common import load_backbone_and_parts
            _orig_lb = MB.load_backbone
            MB.load_backbone = lambda name, pretrained=True: TinyViT()
            try:
                bb, pm, pb, meta = load_backbone_and_parts(slims[0], 'tiny')
                if 'slim' not in meta['weights_from']:
                    problems.append('slim ckpt not detected as slim')
            except Exception as e:
                problems.append(f'slim ckpt reload failed: {e}')
            finally:
                MB.load_backbone = _orig_lb
    if getattr(args, 'no_full_ckpt', False) and glob.glob(os.path.join(args.model_dir, 'model_last.pt')):
        problems.append('--no-full-ckpt but model_last.pt exists')
    return problems


def main():
    names = sys.argv[1:] or list(CONFIGS)
    exp_root = tempfile.mkdtemp(prefix='smoke_')
    results = {}
    for name in names:
        t0 = time.time()
        print(f'\n===== SMOKE {name} =====', flush=True)
        try:
            args = build_and_run(name, CONFIGS[name], exp_root)
            probs = check_outputs(name, args)
            results[name] = ('OK' if not probs else 'PROBLEMS', probs, time.time() - t0, args.log_dir)
        except Exception:
            results[name] = ('CRASH', [traceback.format_exc()], time.time() - t0, None)
        print(f'===== {name}: {results[name][0]} ({results[name][2]:.0f}s) =====', flush=True)
    print('\n\nSUMMARY')
    ok = True
    for name, (st, probs, dt, ld) in results.items():
        print(f'  {name:16s} {st:9s} {dt:5.0f}s  {ld or ""}')
        for p in probs:
            print('     -', p.strip()[-2000:])
        ok &= (st == 'OK')
    print('\nALL SMOKE CONFIGS PASSED' if ok else '\nSOME SMOKE CONFIGS FAILED')
    if ok and not os.environ.get('SMOKE_KEEP'):
        shutil.rmtree(exp_root, ignore_errors=True)
    else:
        print(f'(logs kept in {exp_root})')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
