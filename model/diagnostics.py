"""Chẩn đoán trong lúc train (Đường 2 của plan) — CHỈ ĐỂ LOG, không đổi huấn luyện.

Gồm:
  * forward_eval_outputs : 1 lượt forward trên loader eval, trả CLS, slot,
                           logit CE, nhãn, uq_idx (+ thống kê attention)
  * class_group_sets     : nhóm Many/Med/Few của known và novel (chụp 1 lần)
  * log_head_swallow     : tỉ lệ mẫu novel bị head đoán thành lớp known
  * kmeans_swallow       : tỉ lệ mẫu novel rơi vào cụm K-means khớp lớp known
  * dump_features        : lưu feature ra file fp16 (thay cho checkpoint nặng)
  * save_slim_checkpoint : chỉ lưu tham số được train (vài chục MB)
  * log_bank_stats       : gate / Z / kappa / độ trôi prototype theo nhóm
  * oracle_reroute       : thí nghiệm T0.8 (dùng nhãn thật — CHỈ cho chẩn đoán)

Nhãn thật (GT) chỉ được dùng trong các hàm log và trong oracle_reroute (thí
nghiệm có chủ đích, bật bằng --oracle-reroute).
"""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

# head CE trả cos -> chia 0.1 (như loss CE lúc train) trước softmax
HEAD_TEMP = 0.1


def _device_of(*modules):
    for m in modules:
        if m is None:
            continue
        try:
            return next(m.parameters()).device
        except StopIteration:
            continue
        except Exception:
            continue
    return torch.device('cpu')


def _autocast(args, device):
    dev_type = 'cuda' if (device.type == 'cuda') else 'cpu'
    enabled = bool(getattr(args, 'fp16', False)) and dev_type == 'cuda'
    return torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=enabled)


# =============================================================================
# Forward 1 lượt trên loader eval
# =============================================================================

@torch.no_grad()
def forward_eval_outputs(loader, args, ce_backbone=None, ce_head=None,
                         cl_backbone=None, part_module=None, want_attn=False,
                         max_batches=None):
    """Batch của loader phải có dạng (img, label, uq_idx[, mask]).
    img có thể là list view -> lấy view 0.

    Trả dict tensor CPU:
      uq (N,) long, label (N,) long (nhãn của dataset: GT với D_U/test),
      cls (N, d) float32 đã chuẩn hoá  [nếu có cl_backbone]
      slots (N, M, d) float32           [nếu có part_module]
      attn (N, M, P) float16            [nếu want_attn]
      ce_logits (N, C) float32          [nếu có ce_backbone + ce_head]
      attn_stats: dict entropy/overlap trung bình theo slot
    """
    from model.backbone import forward_backbone_tokens
    device = _device_of(cl_backbone, ce_backbone, part_module)
    mods = [m for m in (ce_backbone, ce_head, cl_backbone, part_module) if m is not None]
    was_training = [m.training for m in mods]
    for m in mods:
        m.eval()
    out = {'uq': [], 'label': []}
    if cl_backbone is not None:
        out['cls'] = []
    if part_module is not None:
        out['slots'] = []
        if want_attn:
            out['attn'] = []
    if ce_backbone is not None and ce_head is not None:
        out['ce_logits'] = []
    ent_sum, ovl_sum, n_att = None, 0.0, 0
    try:
        for bi, batch in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            images = batch[0]
            if isinstance(images, (list, tuple)):
                images = images[0]
            labels = batch[1]
            uq = batch[2]
            if not torch.is_tensor(labels):
                labels = torch.as_tensor(labels)
            if not torch.is_tensor(uq):
                uq = torch.as_tensor(uq)
            images = images.to(device, non_blocking=True)
            out['uq'].append(uq.long().cpu())
            out['label'].append(labels.long().cpu())
            if cl_backbone is not None:
                with _autocast(args, device):
                    if part_module is not None:
                        cls, patches, _ = forward_backbone_tokens(cl_backbone, images)
                    else:
                        cls = cl_backbone(images)
                        patches = None
                out['cls'].append(F.normalize(cls.float(), dim=-1).cpu())
                if part_module is not None:
                    r, A = part_module(patches.float())
                    out['slots'].append(r.float().cpu())
                    if want_attn:
                        out['attn'].append(A.half().cpu())
                    # thống kê attention: entropy chuẩn hoá theo log(P), overlap giữa slot
                    P = A.shape[-1]
                    ent = -(A * torch.log(A + 1e-8)).sum(-1) / math.log(max(P, 2))  # (B, M)
                    ent_sum = ent.sum(0).cpu() if ent_sum is None else ent_sum + ent.sum(0).cpu()
                    M = A.shape[1]
                    if M > 1:
                        ov = torch.einsum('bmn,bkn->bmk', A, A)
                        mask = 1.0 - torch.eye(M, device=A.device)
                        ovl_sum += float((ov * mask).sum() / (M * (M - 1)))
                    n_att += A.shape[0]
            if ce_backbone is not None and ce_head is not None:
                with _autocast(args, device):
                    f = ce_backbone(images)
                logits = ce_head(F.normalize(f.float(), dim=-1))
                out['ce_logits'].append(logits.float().cpu())
    finally:
        for m, w in zip(mods, was_training):
            m.train(w)
    res = {}
    for k, v in out.items():
        res[k] = torch.cat(v) if len(v) else torch.zeros(0)
    if n_att > 0:
        res['attn_stats'] = {'entropy_per_slot': (ent_sum / n_att).tolist(),
                             'overlap_mean': ovl_sum / n_att}
    return res


# =============================================================================
# Nhóm tần suất
# =============================================================================

def class_group_sets(args):
    """Trả dict set lớp: k_many/k_med/k_few/u_many/u_med/u_few.
    Chụp 1 lần (lần gọi đầu) vì split_cluster_acc_v2 có thể ghi đè args."""
    cache = getattr(args, '_class_groups', None)
    if cache is not None:
        return cache

    def _s(x):
        if x is None:
            return set()
        try:
            return set(int(v) for v in (x.tolist() if hasattr(x, 'tolist') else x))
        except Exception:
            return set()
    cache = {'k_many': _s(getattr(args, 'known_many_cls', None)),
             'k_med': _s(getattr(args, 'known_median_cls', None)),
             'k_few': _s(getattr(args, 'known_few_cls', None)),
             'u_many': _s(getattr(args, 'unknown_many_cls', None)),
             'u_med': _s(getattr(args, 'unknown_median_cls', None)),
             'u_few': _s(getattr(args, 'unknown_few_cls', None))}
    args._class_groups = cache
    return cache


def group_of(c, groups):
    for g in ('k_many', 'k_med', 'k_few', 'u_many', 'u_med', 'u_few'):
        if c in groups.get(g, ()):
            return g
    return 'other'


def _pct(a, b):
    return 100.0 * a / b if b else float('nan')


# =============================================================================
# Bị nuốt (swallow)
# =============================================================================

def log_head_swallow(outU, args, epoch, tag='D_U'):
    """Tỉ lệ bị nuốt theo HEAD CE trên D_U (dùng nhãn thật để đo)."""
    NL = int(args.num_labeled_classes)
    logits = outU['ce_logits'].float()
    gt = outU['label'].long()
    probs = torch.softmax(logits / HEAD_TEMP, 1)
    conf, pred = probs.max(1)
    groups = class_group_sets(args)
    nov = gt >= NL
    kn = gt < NL
    rec = {'tag': tag, 'n': int(len(gt)), 'n_novel': int(nov.sum()), 'n_known': int(kn.sum())}
    rec['novel_to_known'] = _pct(int((nov & (pred < NL)).sum()), int(nov.sum()))
    rec['known_correct'] = _pct(int((kn & (pred == gt)).sum()), int(kn.sum()))
    rec['known_to_novel'] = _pct(int((kn & (pred >= NL)).sum()), int(kn.sum()))
    rec['known_to_other_known'] = _pct(int((kn & (pred < NL) & (pred != gt)).sum()), int(kn.sum()))
    nd = pred[pred >= NL]
    if nd.numel():
        cnt = torch.bincount(nd - NL, minlength=int(args.num_classes) - NL)
        rec['novel_dims_used_ge1'] = int((cnt >= 1).sum())
        rec['novel_dims_used_ge5'] = int((cnt >= 5).sum())
    else:
        rec['novel_dims_used_ge1'] = rec['novel_dims_used_ge5'] = 0
    rec['conf_mean_novel'] = float(conf[nov].mean()) if nov.any() else float('nan')
    rec['conf_mean_known'] = float(conf[kn].mean()) if kn.any() else float('nan')
    for g in ('u_many', 'u_med', 'u_few'):
        cs = groups.get(g, set())
        m = torch.tensor([int(x) in cs for x in gt.tolist()], dtype=torch.bool)
        rec[f'novel_to_known_{g}'] = _pct(int((m & (pred < NL)).sum()), int(m.sum()))
    for g in ('k_many', 'k_med', 'k_few'):
        cs = groups.get(g, set())
        m = torch.tensor([int(x) in cs for x in gt.tolist()], dtype=torch.bool)
        rec[f'known_correct_{g}'] = _pct(int((m & (pred == gt)).sum()), int(m.sum()))
    args.logger.info(
        f"[SWALLOW-HEAD] {tag} ep{epoch}: novel->known {rec['novel_to_known']:.1f}% "
        f"(UMany {rec['novel_to_known_u_many']:.1f} | UMed {rec['novel_to_known_u_med']:.1f} | "
        f"UFew {rec['novel_to_known_u_few']:.1f}) | known correct {rec['known_correct']:.1f}% "
        f"known->novel {rec['known_to_novel']:.1f}% | novel dims used {rec['novel_dims_used_ge1']} "
        f"(>=5 samples: {rec['novel_dims_used_ge5']}) | conf novel/known "
        f"{rec['conf_mean_novel']:.3f}/{rec['conf_mean_known']:.3f}")
    return rec


def kmeans_swallow(targets, preds, ind_map, args, save_name, epoch):
    """Tỉ lệ mẫu novel nằm trong cụm K-means mà Hungarian khớp với lớp known.
    ind_map: {lớp thật: cụm} (định dạng của split_cluster_acc_v2)."""
    NL = int(args.num_labeled_classes)
    targets = np.asarray(targets).astype(int)
    preds = np.asarray(preds).astype(int)
    inv = {int(cl): int(c) for c, cl in ind_map.items()}
    mapped = np.array([inv.get(int(p), -1) for p in preds])
    nov = targets >= NL
    kn = targets < NL
    groups = class_group_sets(args)
    rec = {'set': save_name,
           'novel_in_known_cluster': _pct(int((nov & (mapped >= 0) & (mapped < NL)).sum()), int(nov.sum())),
           'known_in_novel_cluster': _pct(int((kn & (mapped >= NL)).sum()), int(kn.sum()))}
    for g in ('u_many', 'u_med', 'u_few'):
        cs = groups.get(g, set())
        m = np.array([int(t) in cs for t in targets])
        rec[f'novel_in_known_cluster_{g}'] = _pct(int((m & (mapped >= 0) & (mapped < NL)).sum()), int(m.sum()))
    args.logger.info(
        f"[SWALLOW-KM] {save_name} ep{epoch}: novel in known-matched cluster "
        f"{rec['novel_in_known_cluster']:.1f}% (UMany {rec['novel_in_known_cluster_u_many']:.1f} | "
        f"UMed {rec['novel_in_known_cluster_u_med']:.1f} | UFew {rec['novel_in_known_cluster_u_few']:.1f}) "
        f"| known in novel-matched cluster {rec['known_in_novel_cluster']:.1f}%")
    return rec


# =============================================================================
# Dump feature / checkpoint gọn
# =============================================================================

def parse_epoch_list(spec, total_epochs):
    """'50,100,last' -> {50, 100, total_epochs-1}. Rỗng -> set()."""
    out = set()
    if not spec:
        return out
    for tok in str(spec).split(','):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok in ('last', '-1'):
            out.add(int(total_epochs) - 1)
        else:
            out.add(int(tok))
    return out


def dump_features(path, splits, meta):
    """splits: {'L': out, 'U': out, 'T': out} (output của forward_eval_outputs).
    Lưu fp16 cho cls/slots/logits để file nhỏ."""
    pack = {'meta': meta, 'splits': {}}
    for name, o in splits.items():
        if o is None:
            continue
        d = {'uq': o['uq'].long(), 'label': o['label'].long()}
        if 'cls' in o and o['cls'].numel():
            d['cls'] = o['cls'].half()
        if 'slots' in o and o['slots'].numel():
            d['parts'] = {'slots': o['slots'].half()}
        if 'ce_logits' in o and o['ce_logits'].numel():
            d['ce_logits'] = o['ce_logits'].half()
        if 'attn' in o and o['attn'].numel():
            d['attn'] = o['attn'].half()
        pack['splits'][name] = d
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    torch.save(pack, tmp)
    os.replace(tmp, path)
    return os.path.getsize(path) / 1e6


def trainable_state(module):
    """Chỉ tham số requires_grad=True (phần block cuối của ViT)."""
    if module is None:
        return None
    return {k: v.detach().cpu().clone() for k, v in module.named_parameters() if v.requires_grad}


def save_slim_checkpoint(path, epoch, args, ce_backbone, ce_head, cl_backbone,
                         part_module, part_bank):
    """Checkpoint gọn: backbone chỉ lưu tham số được train (block >= grad_from_block),
    phần còn lại là DINOv2 gốc. Nạp lại bằng tools/part_viz_common.py
    (load_backbone_and_parts tự nhận 'slim': True)."""
    pack = {
        'slim': True, 'epoch': int(epoch),
        'args_backbone': getattr(args, 'backbone', 'unknown'),
        'grad_from_block': int(getattr(args, 'grad_from_block', 11)),
        'cl_backbone': trainable_state(cl_backbone),
        'ce_backbone': trainable_state(ce_backbone),
        'ce_head': ce_head.state_dict() if ce_head is not None else None,
        'part_module': part_module.state_dict() if part_module is not None else None,
        'part_bank': part_bank.state_dict() if part_bank is not None else None,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    torch.save(pack, tmp)
    os.replace(tmp, path)
    return os.path.getsize(path) / 1e6


# =============================================================================
# Thống kê bank prototype (mỗi epoch)
# =============================================================================

@torch.no_grad()
def log_bank_stats(part_bank, args, epoch, prev_protos=None):
    """Gate (v1) hoặc Z/kappa (ownership) theo nhóm tần suất + độ trôi prototype.
    Trả (rec, protos_now) để epoch sau tính trôi."""
    groups = class_group_sets(args)
    NL = int(args.num_labeled_classes)
    P = F.normalize(part_bank.prototypes.float(), dim=-1)
    rec = {}
    mode_w = getattr(part_bank, 'weight_mode', 'gate')
    if mode_w == 'ownership':
        W = part_bank.own_Z.float()
        wname = 'Z'
    else:
        W = torch.sigmoid(part_bank.gate_logits.float())
        wname = 'gate'
    parts = []
    for g in ('k_many', 'k_med', 'k_few'):
        cs = sorted(c for c in groups.get(g, set()) if c < W.shape[0])
        if not cs:
            continue
        w = W[cs]
        rec[f'{wname}_mean_{g}'] = float(w.mean())
        rec[f'{wname}_sum_{g}'] = float(w.sum(1).mean())
        parts.append(f"{g} mean={float(w.mean()):.3f} sum={float(w.sum(1).mean()):.2f}")
    if hasattr(part_bank, 'N'):
        has = part_bank.N > 0
        rec['classes_with_stats'] = int(has.sum())
        rec['novel_dims_with_stats'] = int(has[NL:].sum())
    drift = None
    if prev_protos is not None and prev_protos.shape == P.shape:
        cos = (P * prev_protos).sum(-1).mean(1)          # (C,)
        drift_known = float((1 - cos[:NL]).mean())
        drift = drift_known
        rec['proto_drift_known'] = drift_known
    msg = f"[DBG-BANK] ep{epoch} {wname}: " + ' | '.join(parts)
    if 'classes_with_stats' in rec:
        msg += f" | classes with stats {rec['classes_with_stats']} (novel dims {rec['novel_dims_with_stats']})"
    if drift is not None:
        msg += f" | proto drift(known, 1-cos) {drift:.4f}"
    args.logger.info(msg)
    if mode_w == 'ownership' and getattr(part_bank, 'last_own', None) is not None:
        own = part_bank.last_own
        kap = own['kappa'].float().cpu()
        n = own['n'].float().cpu()
        rows = []
        for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 30), (30, 10 ** 9)):
            m = (n >= lo) & (n < hi)
            m[NL:] = False
            if m.any():
                rows.append(f"n[{lo},{hi if hi < 10 ** 9 else 'inf'}): kappa={float(kap[m].mean()):.2f} (k={int(m.sum())})")
        if rows:
            args.logger.info('[DBG-OWN] capacity vs n_c: ' + ' | '.join(rows))
            rec['kappa_by_n'] = rows
    # lớp sinh từ anh em: Z ở slot lệch (luật gộp của plan: Z_{k,m*} < 0.5 hai vòng -> nên gộp)
    born = getattr(args, '_spare_born_dims', None) or {}
    if born:
        Zb = []
        for k, info in sorted(born.items()):
            m = int(info.get('slot', 0))
            z = float(part_bank.own_Z[int(k), m]) if mode_w == 'ownership' else float('nan')
            Zb.append(f"dim{k}(parent {info.get('parent')}, slot {m}, n={info.get('size')}): Z={z:.2f}")
        args.logger.info('[DBG-BORN] ' + ' | '.join(Zb))
        rec['born'] = Zb
    return rec, P.clone()


# =============================================================================
# Thí nghiệm T0.8: oracle định tuyến lại (dùng nhãn thật — chỉ chẩn đoán)
# =============================================================================

def oracle_reroute(outU, known_selected, used_uq, uq2true, args, epoch, conf_bar):
    """--oracle-reroute perfect|noisy.

    Tập "bị nuốt" = mẫu D_U chưa dùng, head argmax là lớp known, conf >= bar,
    nhưng nhãn thật là novel.
      perfect: bắt hết (tối đa --oracle-cap mẫu mỗi lớp novel), promote với
               nhãn = lớp novel thật (dim novel = nhãn thật, hợp lệ vì head có
               đủ C dim).
      noisy  : chỉ bắt --oracle-recall phần; thêm cờ sai (mẫu known thật) sao cho
               --oracle-false-frac số cờ là sai; mẫu cờ sai bị đưa vào 1 dim novel
               ngẫu nhiên (mô phỏng sinh lớp sai).
    Mọi mẫu bị cờ đều bị gỡ khỏi danh sách cửa known (mô phỏng phủ quyết).
    Trả (known_kept, oracle_samples, log_dict).
    """
    mode = getattr(args, 'oracle_reroute', 'off')
    NL = int(args.num_labeled_classes)
    C = int(args.num_classes)
    rng = np.random.RandomState(int(getattr(args, 'oracle_seed', 0)) + int(epoch))
    probs = torch.softmax(outU['ce_logits'].float() / HEAD_TEMP, 1)
    conf, pred = probs.max(1)
    uq = outU['uq'].long()
    gt = torch.tensor([int(uq2true.get(int(u), -1)) for u in uq.tolist()])
    used = used_uq or set()
    not_used = torch.tensor([int(u) not in used for u in uq.tolist()], dtype=torch.bool)
    cand = not_used & (pred < NL) & (conf >= conf_bar)
    sw = torch.where(cand & (gt >= NL))[0].numpy()
    kn = torch.where(cand & (gt >= 0) & (gt < NL))[0].numpy()
    cap = int(getattr(args, 'oracle_cap', 20))
    # cap theo lớp novel thật, ưu tiên conf cao
    by_cls = {}
    for i in sw[np.argsort(-conf[sw].numpy())] if len(sw) else []:
        c = int(gt[i])
        by_cls.setdefault(c, [])
        if len(by_cls[c]) < cap:
            by_cls[c].append(int(i))
    sw_capped = np.array([i for v in by_cls.values() for i in v], dtype=int)
    if mode == 'noisy' and len(sw_capped):
        rec_frac = float(getattr(args, 'oracle_recall', 0.3))
        # Mỗi mẫu bị nuốt chỉ được "bốc thăm" 1 lần trong cả run -> recall tích luỹ ~ rec_frac.
        # (Bản đầu bốc lại mỗi vòng nên recall tích luỹ lên ~82% — lộ nhãn quá nhiều.)
        seen = getattr(args, '_oracle_seen', None)
        if seen is None:
            seen = set()
            args._oracle_seen = seen
        fresh = np.array([i for i in sw_capped if int(uq[i]) not in seen], dtype=int)
        seen.update(int(uq[i]) for i in fresh)
        n_c = int(round(rec_frac * len(fresh)))
        caught = rng.choice(fresh, size=n_c, replace=False) if n_c > 0 else np.array([], dtype=int)
        ff = float(getattr(args, 'oracle_false_frac', 0.3))
        n_false = int(round(ff / max(1e-6, 1 - ff) * len(caught)))
        n_false = min(n_false, len(kn))
        false = rng.choice(kn, size=n_false, replace=False) if n_false > 0 else np.array([], dtype=int)
    else:
        caught = sw_capped
        false = np.array([], dtype=int)
    samples = []
    for i in caught:
        samples.append({'label': int(gt[i]), 'confidence': float(conf[i]),
                        'uq_idx': int(uq[i]), 'door': 'oracle'})
    for i in false:
        samples.append({'label': int(rng.randint(NL, C)), 'confidence': float(conf[i]),
                        'uq_idx': int(uq[i]), 'door': 'oracle_false'})
    flagged = {s['uq_idx'] for s in samples}
    kept = [s for s in known_selected if int(s['uq_idx']) not in flagged]
    if mode == 'noisy':
        tot = getattr(args, '_oracle_caught_total', 0) + int(len(caught))
        args._oracle_caught_total = tot
    rec = {'mode': mode, 'n_cand': int(cand.sum()), 'n_swallowed_cand': int(len(sw)),
           'caught_total': int(getattr(args, '_oracle_caught_total', 0)),
           'n_swallowed_capped': int(len(sw_capped)), 'n_caught': int(len(caught)),
           'n_false_flags': int(len(false)),
           'n_removed_from_known': int(len(known_selected) - len(kept)),
           'n_novel_classes_hit': int(len(set(int(gt[i]) for i in caught)))}
    args.logger.info(
        f"[ORACLE-{mode.upper()}] ep{epoch}: cand={rec['n_cand']} swallowed={rec['n_swallowed_cand']} "
        f"(capped {rec['n_swallowed_capped']}, cap/class={cap}) -> caught={rec['n_caught']} "
        f"false-flags={rec['n_false_flags']} | removed from known door={rec['n_removed_from_known']} "
        f"| novel classes hit={rec['n_novel_classes_hit']}"
        + (f" | caught so far={rec['caught_total']}" if mode == 'noisy' else ''))
    return kept, samples, rec
