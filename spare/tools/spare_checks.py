"""Kiểm tra khả thi SPARE ngoài vòng train (T0.3–T0.7 của plan).

Hai bước:

1) extract-frozen  [MÁY, cần GPU vài phút hoặc CPU 30–60 phút]
   Forward DINOv2 GỐC (đóng băng) qua labeled / D_U / test, tạo part KHÔNG cần
   học: K-means trên patch tiền cảnh (kiểu PartCo) với M = 3, 8 và lưới cố định.
       python tools/spare_checks.py extract-frozen --dataset-name cub200 \
           --labeled-classes 100 --imb-ratio 10 --out spare_out/frozen_cub.pt

2) analyze  [MÁY, CPU vài phút]
   Chạy T0.3 (bị nuốt), T0.4b (thưa theo part), T0.5 (detector), T0.6 (mô phỏng
   sinh lớp), T0.7 (mượn) trên file feature. File có thể là:
     - output của extract-frozen (chọn part bằng --part-key km3 / km8 / grid4 ...)
     - feature dump lúc train (--dump-feat-epochs) : <log_dir>/feats/feats_epXX.pt
       (part-key = slots, có thêm logit head nên đo được "bị nuốt" thật)
       python tools/spare_checks.py analyze --feats spare_out/frozen_cub.pt \
           --part-key km3 --out-dir spare_out/frozen_km3

Kết quả: <out-dir>/report.md (đọc cái này trước), results.json, vài hình .png.
Nhãn thật CHỈ dùng để đánh giá (đây là phép thử chẩn đoán).
"""

import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from model.spare import (calibrate_tau, class_sums, group_vetoed,
                         ownership_from_stats, part_scores, safe_auroc)


# =============================================================================
# Nhóm tần suất (giống util.cluster_and_log_utils.set_args_mmf)
# =============================================================================

def freq_groups(y_all, NL):
    """y_all: nhãn của toàn bộ train (labeled + D_U). Trả dict set lớp."""
    y_all = np.asarray(y_all).astype(int)

    def split(classes):
        classes = np.asarray(classes)
        cnt = np.array([(y_all == c).sum() for c in classes])
        order = np.sort(cnt)[::-1]
        if len(classes) == 5:
            many_t, few_t = order[1], order[2]
        else:
            many_t, few_t = order[int(len(classes) / 3)], order[int(2 * len(classes) / 3)]
        many = set(classes[cnt > many_t].tolist())
        few = set(classes[cnt < few_t].tolist())
        med = set(classes.tolist()) - many - few
        return many, med, few
    k = np.unique(y_all[y_all < NL])
    u = np.unique(y_all[y_all >= NL])
    km, kmed, kf = split(k)
    um, umed, uf = split(u) if len(u) else (set(), set(), set())
    return {'k_many': km, 'k_med': kmed, 'k_few': kf, 'u_many': um, 'u_med': umed, 'u_few': uf}


# =============================================================================
# 1. extract-frozen
# =============================================================================

def _build_data_args(a):
    from model.backbone import backbone_spec
    spec = backbone_spec(a.backbone)
    ns = argparse.Namespace(
        dataset_name=a.dataset_name, labeled_classes=a.labeled_classes, imb_ratio=a.imb_ratio,
        interpolation=3, crop_pct=0.875, image_size=spec['image_size'], prop_train_labels=0.5)
    return ns, spec


@torch.no_grad()
def _forward_tokens(backbone, images):
    from model.backbone import forward_backbone_tokens
    cls, patches, _ = forward_backbone_tokens(backbone, images)
    return cls.float(), patches.float()


def cmd_extract_frozen(a):
    from torch.utils.data import DataLoader
    from data.augmentations import get_transform
    from data.get_datasets import get_datasets
    from model.backbone import load_backbone
    from sklearn.cluster import KMeans

    t0 = time.time()
    # split LT đọc theo đường dẫn tương đối data_uq_idxs/... -> chạy từ gốc repo
    a.out = os.path.abspath(a.out)
    os.chdir(ROOT)
    device = torch.device(a.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    dargs, spec = _build_data_args(a)
    _, test_t = get_transform('imagenet', image_size=dargs.image_size, args=dargs)
    _, _, _, datasets = get_datasets(a.dataset_name, test_t, test_t, dargs)
    splits = {'L': datasets['train_labelled'], 'U': datasets['train_unlabelled'], 'T': datasets['test']}
    NL = int(a.labeled_classes)
    print(f'[extract] sizes L={len(splits["L"])} U={len(splits["U"])} T={len(splits["T"])} | device={device}')

    backbone = load_backbone(a.backbone).to(device).eval()
    Ms = [int(m) for m in a.M.split(',') if m.strip()]

    # ---- lượt 1: học tiền cảnh (PCA) + tâm part (K-means) trên ảnh mẫu ----
    rng = np.random.RandomState(a.seed)
    fit_pool = [('L', i) for i in range(len(splits['L']))] + [('U', i) for i in range(len(splits['U']))]
    pick = rng.choice(len(fit_pool), size=min(a.fit_images, len(fit_pool)), replace=False)
    toks = []
    batch = []
    for j in pick:
        s, i = fit_pool[j]
        batch.append(splits[s][i][0])
        if len(batch) == a.batch_size:
            toks.append(_forward_tokens(backbone, torch.stack(batch).to(device))[1].cpu())
            batch = []
    if batch:
        toks.append(_forward_tokens(backbone, torch.stack(batch).to(device))[1].cpu())
    toks = torch.cat(toks)                        # (n_img, P, d)
    n_img, P, d = toks.shape
    side = int(round(math.sqrt(P)))
    flat = toks.reshape(-1, d)
    sub = flat[torch.randperm(flat.shape[0], generator=torch.Generator().manual_seed(a.seed))[:100000]]
    mean = sub.mean(0)
    _, _, V = torch.pca_lowrank(sub - mean, q=3, center=False)
    v1 = V[:, 0]
    proj = ((toks - mean) @ v1)                   # (n_img, P)
    grid = proj.reshape(n_img, side, side)
    border = torch.cat([grid[:, 0], grid[:, -1], grid[:, :, 0], grid[:, :, -1]], dim=1).mean()
    center = grid[:, side // 4: 3 * side // 4, side // 4: 3 * side // 4].mean()
    sign = 1.0 if center > border else -1.0
    fg_mask = (sign * proj) > a.fg_thresh
    fg_frac = float(fg_mask.float().mean())
    print(f'[extract] PCA foreground: sign={sign:+.0f} thresh={a.fg_thresh} -> fg fraction {fg_frac:.2f} '
          f'(nên khoảng 0.2–0.6; nếu lệch hãy chỉnh --fg-thresh)')
    fg_tok = F.normalize(toks[fg_mask], dim=-1).numpy()
    if len(fg_tok) > 60000:
        fg_tok = fg_tok[rng.choice(len(fg_tok), 60000, replace=False)]
    centers = {}
    for M in Ms:
        km = KMeans(n_clusters=M, n_init=5, random_state=a.seed).fit(fg_tok)
        centers[M] = torch.tensor(km.cluster_centers_, dtype=torch.float32)
        centers[M] = F.normalize(centers[M], dim=-1)
        print(f'[extract] part K-means M={M}: cluster sizes {np.bincount(km.labels_).tolist()}')

    # ---- lượt 2: mọi ảnh ----
    rows = torch.arange(P) // side
    cols = torch.arange(P) % side
    band3 = torch.clamp(rows * 3 // side, max=2)
    quad4 = (rows >= side // 2).long() * 2 + (cols >= side // 2).long()
    out = {}
    for name, ds in splits.items():
        loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)
        acc = {'uq': [], 'label': [], 'cls': [], 'parts': {f'km{M}': [] for M in Ms},
               'present': {f'km{M}': [] for M in Ms}}
        acc['parts']['grid3'] = []
        acc['parts']['grid4'] = []
        for bi, (img, lab, uq) in enumerate(loader):
            cls, pt = _forward_tokens(backbone, img.to(device))
            pt = pt.cpu()
            acc['uq'].append(torch.as_tensor(uq).long())
            acc['label'].append(torch.as_tensor(lab).long())
            acc['cls'].append(F.normalize(cls.cpu(), dim=-1).half())
            fg = (sign * ((pt - mean) @ v1)) > a.fg_thresh          # (B, P)
            fg_any = fg.any(1, keepdim=True)
            fg = torch.where(fg_any, fg, torch.ones_like(fg))       # ảnh không có fg -> dùng hết
            ptn = F.normalize(pt, dim=-1)
            for M in Ms:
                assign = (ptn @ centers[M].t()).argmax(-1)          # (B, P)
                onehot = F.one_hot(assign, M).float() * fg.unsqueeze(-1).float()   # (B, P, M)
                cnt = onehot.sum(1)                                  # (B, M)
                pooled = torch.einsum('bpm,bpd->bmd', onehot, pt)
                fg_mean = (pt * fg.unsqueeze(-1)).sum(1) / fg.sum(1, keepdim=True).clamp(min=1)
                pooled = torch.where((cnt > 0).unsqueeze(-1), pooled / cnt.clamp(min=1).unsqueeze(-1),
                                     fg_mean.unsqueeze(1).expand_as(pooled))
                acc['parts'][f'km{M}'].append(F.normalize(pooled, dim=-1).half())
                acc['present'][f'km{M}'].append(cnt > 0)
            for key, part_id, K in (('grid3', band3, 3), ('grid4', quad4, 4)):
                oh = F.one_hot(part_id, K).float()                   # (P, K)
                pooled = torch.einsum('pk,bpd->bkd', oh, pt) / oh.sum(0).view(1, K, 1)
                acc['parts'][key].append(F.normalize(pooled, dim=-1).half())
            if bi % 20 == 0:
                print(f'[extract] {name}: batch {bi}/{len(loader)} ({time.time() - t0:.0f}s)', flush=True)
        out[name] = {'uq': torch.cat(acc['uq']), 'label': torch.cat(acc['label']),
                     'cls': torch.cat(acc['cls']),
                     'parts': {k: torch.cat(v) for k, v in acc['parts'].items()},
                     'part_present': {k: torch.cat(v) for k, v in acc['present'].items()}}
    y_all = torch.cat([out['L']['label'], out['U']['label']]).numpy()
    groups = freq_groups(y_all, NL)
    meta = {'source': 'frozen', 'backbone': a.backbone, 'dataset': a.dataset_name,
            'imb_ratio': a.imb_ratio, 'num_labeled_classes': NL,
            'num_classes': int(max(int(out['T']['label'].max()), int(out['U']['label'].max())) + 1),
            'groups': {k: sorted(v) for k, v in groups.items()},
            'fg': {'sign': sign, 'thresh': a.fg_thresh, 'fraction': fg_frac},
            'part_centers': {f'km{M}': centers[M] for M in Ms}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({'meta': meta, 'splits': out}, a.out)
    print(f'[extract] saved {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB) in {time.time() - t0:.0f}s')


# =============================================================================
# 2. analyze
# =============================================================================

def hungarian_acc(y_true, y_pred, NL):
    from scipy.optimize import linear_sum_assignment
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=int)
    for p, t in zip(y_pred, y_true):
        w[p, t] += 1
    r, c = linear_sum_assignment(w.max() - w)
    m = {int(t): int(p) for p, t in zip(r, c)}
    ok = np.array([m.get(int(t), -1) == int(p) for p, t in zip(y_pred, y_true)])
    old = y_true < NL
    return 100 * ok.mean(), 100 * ok[old].mean() if old.any() else float('nan'), \
        100 * ok[~old].mean() if (~old).any() else float('nan')


def ss_kmeans(XL, yL, XU, K, NL, iters=30, seed=0):
    """Semi-supervised K-means kiểu GCD (Vaze 2022) trên vector đã chuẩn hoá.
    Mẫu labeled cố định vào cụm = lớp của nó; trả nhãn cụm cho XU."""
    from sklearn.cluster import kmeans_plusplus
    XL = F.normalize(torch.as_tensor(XL).float(), dim=-1)
    XU = F.normalize(torch.as_tensor(XU).float(), dim=-1)
    yL = torch.as_tensor(yL).long()
    d = XL.shape[1]
    cent = torch.zeros(K, d)
    for c in range(NL):
        m = yL == c
        if m.any():
            cent[c] = XL[m].mean(0)
    init, _ = kmeans_plusplus(XU.numpy(), n_clusters=K - NL, random_state=seed)
    cent[NL:] = torch.tensor(init, dtype=torch.float32)
    cent = F.normalize(cent, dim=-1)
    assign = None
    for it in range(iters):
        new = (XU @ cent.t()).argmax(1)
        if assign is not None and bool((new == assign).all()):
            break
        assign = new
        S = torch.zeros(K, d)
        Nn = torch.zeros(K)
        S.index_add_(0, yL, XL)
        Nn.index_add_(0, yL, torch.ones(len(yL)))
        S.index_add_(0, assign, XU)
        Nn.index_add_(0, assign, torch.ones(len(assign)))
        upd = Nn > 0
        cent[upd] = F.normalize(S[upd] / Nn[upd].view(-1, 1), dim=-1)
    return assign.numpy()


def _pct(a, b):
    return 100.0 * a / b if b else float('nan')


def _cls_stats_one_slot(X, y, C):
    """Thống kê cho 'part' duy nhất = CLS (để làm baseline điểm toàn cục)."""
    X = F.normalize(torch.as_tensor(X).float(), dim=-1).unsqueeze(1)
    S, N = class_sums(X, torch.as_tensor(y).long(), C)
    return X, S, N


def analyze(a):
    pk = torch.load(a.feats, map_location='cpu', weights_only=False)
    meta = pk['meta']
    sp = pk['splits']
    NL = int(meta['num_labeled_classes'])
    C = int(meta['num_classes'])
    groups = {k: set(v) for k, v in meta['groups'].items()}
    os.makedirs(a.out_dir, exist_ok=True)
    L, U, T = sp['L'], sp['U'], sp['T']
    pkey = a.part_key
    no_parts = 'parts' not in L
    if not no_parts and pkey not in L['parts']:
        raise KeyError(f'part-key {pkey} not in file; available: {list(L["parts"])}')
    yL, yU, yT = L['label'].long(), U['label'].long(), T['label'].long()
    cL, cU = L['cls'].float(), U['cls'].float()
    if no_parts:
        # run không có --use-parts (vd BaCon): chỉ đo được T0.3; dùng CLS làm "1 part"
        print('[analyze] file has no part features (run without --use-parts) -> only T0.3 is meaningful')
        rL, rU, rT = cL.unsqueeze(1), cU.unsqueeze(1), T['cls'].float().unsqueeze(1)
        pkey = 'cls(no parts)'
    else:
        rL = F.normalize(L['parts'][pkey].float(), dim=-1)
        rU = F.normalize(U['parts'][pkey].float(), dim=-1)
        rT = F.normalize(T['parts'][pkey].float(), dim=-1)
    M = rL.shape[1]
    res = {'file': a.feats, 'source': meta.get('source'), 'epoch': meta.get('epoch'),
           'part_key': pkey, 'M': int(M), 'alpha': a.alpha,
           'sizes': {'L': int(len(yL)), 'U': int(len(yU)), 'T': int(len(yT))}}
    lines = [f'# SPARE offline checks — {os.path.basename(a.feats)} (part={pkey}, M={M})', '',
             f'Nguồn: {meta.get("source")} | epoch: {meta.get("epoch")} | L={len(yL)} U={len(yU)} '
             f'T={len(yT)} | alpha={a.alpha}', '']
    nov_U = yU >= NL

    # ---------- khoảng cách anh em (để tách theo độ gần) ----------
    muL = torch.zeros(NL, cL.shape[1])
    for c in range(NL):
        m = yL == c
        if m.any():
            muL[c] = F.normalize(cL[m].mean(0), dim=-1)
    sib_dist = {}
    for u in torch.unique(yU[nov_U]).tolist():
        mu_u = F.normalize(cU[yU == u].mean(0), dim=-1)
        sib_dist[u] = float((1 - muL @ mu_u).min())
    qs = np.quantile(list(sib_dist.values()), [1 / 3, 2 / 3]) if sib_dist else [0, 0]

    def sib_bin(u):
        v = sib_dist.get(int(u))
        if v is None:
            return 'na'
        return 'near' if v <= qs[0] else ('mid' if v <= qs[1] else 'far')

    # ---------- T0.3: bị nuốt ----------
    lines.append('## T0.3 — Hiện tượng bị nuốt')
    t03 = {}
    assign = ss_kmeans(cL, yL, cU, C, NL, seed=a.seed)
    acc_all, acc_old, acc_new = hungarian_acc(yU.numpy(), assign, NL)
    t03['sskm_acc'] = {'all': acc_all, 'old': acc_old, 'new': acc_new}
    sw_km = (assign < NL) & nov_U.numpy()
    t03['sskm_swallow'] = _pct(int(sw_km.sum()), int(nov_U.sum()))
    has_head = 'ce_logits' in U
    if has_head:
        predU = U['ce_logits'].float().argmax(1)
        sw_head = (predU < NL) & nov_U
        t03['head_swallow'] = _pct(int(sw_head.sum()), int(nov_U.sum()))
    rows = []
    for gname in ('u_many', 'u_med', 'u_few'):
        m = np.array([int(t) in groups.get(gname, set()) for t in yU.tolist()])
        r = {'group': gname, 'n': int(m.sum()), 'sskm': _pct(int((sw_km & m).sum()), int(m.sum()))}
        if has_head:
            r['head'] = _pct(int((sw_head.numpy() & m).sum()), int(m.sum()))
        rows.append(r)
    for b in ('near', 'mid', 'far'):
        m = np.array([nov_U[i].item() and sib_bin(yU[i]) == b for i in range(len(yU))])
        r = {'group': f'sibling-{b}', 'n': int(m.sum()), 'sskm': _pct(int((sw_km & m).sum()), int(m.sum()))}
        if has_head:
            r['head'] = _pct(int((sw_head.numpy() & m).sum()), int(m.sum()))
        rows.append(r)
    t03['by_group'] = rows
    res['T0.3'] = t03
    lines.append(f'SS-KMeans trên CLS (kiểu GCD): All {acc_all:.1f} | Old {acc_old:.1f} | New {acc_new:.1f}  '
                 f'(sanity check pipeline)')
    lines.append(f'Tỉ lệ mẫu novel bị nuốt: SS-KMeans {t03["sskm_swallow"]:.1f}%'
                 + (f' | head CE {t03["head_swallow"]:.1f}%' if has_head else ' | (không có logit head: file đóng băng)'))
    lines.append('')
    lines.append('| nhóm | n | SS-KMeans | head |')
    lines.append('|---|---|---|---|')
    for r in rows:
        lines.append(f"| {r['group']} | {r['n']} | {r['sskm']:.1f} | {r.get('head', float('nan')):.1f} |")
    lines.append('')
    lines.append('Cửa đi tiếp: tỉ lệ cao rõ hơn ở Few và ở sibling-near → câu chuyện "bị nuốt" đứng được.')
    lines.append('')

    if no_parts:
        res['note'] = 'no part features: T0.4–T0.7 skipped'
        with open(os.path.join(a.out_dir, 'results.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
        with open(os.path.join(a.out_dir, 'report.md'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\nKhông có feature part (run không bật --use-parts): bỏ qua T0.4–T0.7.\n')
        print('\n'.join(lines))
        return res

    # ---------- thống kê part từ labeled ----------
    S, N = class_sums(rL, yL, C)
    sib_cand = torch.zeros(C, dtype=torch.bool)
    sib_cand[:NL] = True
    own = ownership_from_stats(S, N, n_distinct=N, k0=a.k0, sib_candidates=sib_cand)
    kappa = own['kappa'][:NL]
    nL = own['n'][:NL]
    res['ownership'] = {'kappa_mean': float(kappa[nL > 0].mean()),
                        'kappa_by_n': {}}
    for lo, hi in ((1, 2), (2, 5), (5, 10), (10, 1000)):
        m = (nL >= lo) & (nL < hi)
        if m.any():
            res['ownership']['kappa_by_n'][f'[{lo},{hi})'] = float(kappa[m].mean())

    # ---------- T0.4b: thưa theo part ----------
    lines.append('## T0.4b — Khác biệt giữa lớp novel và lớp known gần nhất có dồn vào 1 slot không')
    Su, Nu = class_sums(rU[nov_U], yU[nov_U], C)
    allS, allN = S + Su, N + Nu
    own_all = ownership_from_stats(allS, allN, n_distinct=allN, k0=a.k0)
    shares_nk, shares_kk = [], []
    mu_all = own_all['mu']
    for u in torch.unique(yU[nov_U]).tolist():
        D2 = ((mu_all[:NL] - mu_all[u].unsqueeze(0)) ** 2).sum(-1)      # (NL, M)
        D2[~own_all['has'][:NL]] = float('inf')
        k = int(D2.sum(1).argmin())
        delta = (D2[k] - own_all['noise'][u] - own_all['noise'][k]).clamp(min=0)
        if float(delta.sum()) > 0:
            shares_nk.append(float(delta.max() / delta.sum()))
    for k in range(NL):
        if not bool(own['sib_ok'][k]):
            continue
        s_ = int(own['sib'][k])
        delta = (((own['mu'][k] - own['mu'][s_]) ** 2).sum(-1) - own['noise'][k] - own['noise'][s_]).clamp(min=0)
        if float(delta.sum()) > 0:
            shares_kk.append(float(delta.max() / delta.sum()))
    t04 = {'novel_vs_known_share_mean': float(np.mean(shares_nk)) if shares_nk else float('nan'),
           'novel_vs_known_frac_ge_0.5': float(np.mean(np.array(shares_nk) >= 0.5)) if shares_nk else float('nan'),
           'known_vs_known_share_mean': float(np.mean(shares_kk)) if shares_kk else float('nan'),
           'uniform_share': 1.0 / M, 'n_pairs': len(shares_nk)}
    res['T0.4b'] = t04
    lines.append(f'Tỉ lệ khoảng cách (đã trừ nhiễu) dồn vào slot lệch nhất: novel↔known gần nhất '
                 f'trung bình {t04["novel_vs_known_share_mean"]:.2f} (đều = {1 / M:.2f}); '
                 f'{100 * t04["novel_vs_known_frac_ge_0.5"]:.0f}% cặp có ≥ 0.5 | known↔anh em '
                 f'{t04["known_vs_known_share_mean"]:.2f} | {t04["n_pairs"]} cặp')
    lines.append('Cửa đi tiếp: trung bình rõ trên mức đều và phần lớn cặp ≥ 0.5 → test theo part có cơ sở.')
    lines.append('')

    # ---------- T0.5: detector ----------
    lines.append('## T0.5 — Detector: bắt mẫu novel đang bị gán vào lớp known')
    if has_head:
        cand_cls = U['ce_logits'].float().argmax(1)
        src = 'head argmax'
    else:
        cand_cls = torch.as_tensor(assign).long()
        src = 'SS-KMeans assignment'
    cand = cand_cls < NL
    ci = torch.where(cand)[0]
    c_cls = cand_cls[ci]
    is_nov = nov_U[ci].numpy()
    tau, null_v, n_null = calibrate_tau(rL, yL, own, alpha=a.alpha, use='max')
    tau_mean, _, _ = calibrate_tau(rL, yL, own, alpha=a.alpha, use='mean')
    sc = part_scores(rU[ci], c_cls, own)
    sc_nb = part_scores(rU[ci], c_cls, own, borrow=False)
    # baseline toàn cục: cùng công thức nhưng 1 "part" = CLS
    XL1, S1, N1 = _cls_stats_one_slot(cL, yL, C)
    own1 = ownership_from_stats(S1, N1, n_distinct=N1, k0=a.k0, sib_candidates=sib_cand)
    tau1, _, _ = calibrate_tau(XL1, yL, own1, alpha=a.alpha, borrow=False)
    XU1 = F.normalize(cU[ci], dim=-1).unsqueeze(1)
    glob = part_scores(XU1, c_cls, own1, borrow=False)['T']
    if has_head:
        pr = torch.softmax(U['ce_logits'].float()[ci] / 0.1, 1)
        top2 = pr.topk(2, 1).values
        margin = -(top2[:, 0] - top2[:, 1])
        margin_name = '-margin(head)'
    else:
        sims = F.normalize(cU[ci], dim=-1) @ muL.t()
        top2 = sims.topk(2, 1).values
        margin = -(top2[:, 0] - top2[:, 1])
        margin_name = '-margin(CLS to known means)'
    scores = {'T_max (SPARE)': sc['T'], 'T_mean': sc['T_mean'], 'T_max no-borrow': sc_nb['T'],
              'global CLS z': glob, margin_name: margin}
    taus = {'T_max (SPARE)': tau, 'T_mean': tau_mean, 'T_max no-borrow': None, 'global CLS z': tau1,
            margin_name: None}
    t05 = {'candidates_from': src, 'n_cand': int(len(ci)), 'n_cand_novel': int(is_nov.sum()),
           'tau': tau, 'n_null': n_null, 'scores': {}}
    kn = ~is_nov
    for name, s in scores.items():
        s = s.float().numpy()
        r = {'auroc': safe_auroc(s, is_nov)}
        # ngưỡng "oracle": FPR 5% trên mẫu known thật trong ứng viên (so sánh công bằng)
        if kn.any() and is_nov.any():
            thr = np.quantile(s[kn], 0.95)
            flag = s > thr
            r['recall_at_fpr5'] = _pct(int((flag & is_nov).sum()), int(is_nov.sum()))
            r['precision_at_fpr5'] = _pct(int((flag & is_nov).sum()), int(flag.sum()))
        if taus[name] is not None and math.isfinite(taus[name]):
            flag = s > taus[name]
            r['tau'] = float(taus[name])
            r['recall_at_tau'] = _pct(int((flag & is_nov).sum()), int(is_nov.sum()))
            r['precision_at_tau'] = _pct(int((flag & is_nov).sum()), int(flag.sum()))
            r['known_fpr_at_tau'] = _pct(int((flag & kn).sum()), int(kn.sum()))
        # recall theo nhóm U và độ gần anh em, ở FPR 5%
        if kn.any() and is_nov.any():
            g_rec = {}
            yy = yU[ci].numpy()
            for gname in ('u_many', 'u_med', 'u_few'):
                m = np.array([int(t) in groups.get(gname, set()) for t in yy])
                g_rec[gname] = _pct(int(((s > thr) & m).sum()), int(m.sum()))
            for b in ('near', 'mid', 'far'):
                m = np.array([is_nov[i] and sib_bin(yy[i]) == b for i in range(len(yy))])
                g_rec[f'sib_{b}'] = _pct(int(((s > thr) & m).sum()), int(m.sum()))
            r['recall_at_fpr5_by'] = g_rec
        t05['scores'][name] = r
    res['T0.5'] = t05
    lines.append(f'Ứng viên = {src} rơi vào lớp known: {len(ci)} mẫu, trong đó {int(is_nov.sum())} '
                 f'là novel thật ({_pct(int(is_nov.sum()), len(ci)):.1f}%). tau(alpha={a.alpha}) = {tau:.3f} '
                 f'từ {n_null} mẫu labeled (LOO).')
    lines.append('')
    lines.append('| điểm | AUROC | recall@FPR5 | prec@FPR5 | recall@tau | prec@tau | FPR known@tau | recall Few / near |')
    lines.append('|---|---|---|---|---|---|---|---|')
    for name, r in t05['scores'].items():
        by = r.get('recall_at_fpr5_by', {})
        lines.append(f"| {name} | {r['auroc']:.3f} | {r.get('recall_at_fpr5', float('nan')):.1f} | "
                     f"{r.get('precision_at_fpr5', float('nan')):.1f} | {r.get('recall_at_tau', float('nan')):.1f} | "
                     f"{r.get('precision_at_tau', float('nan')):.1f} | {r.get('known_fpr_at_tau', float('nan')):.1f} | "
                     f"{by.get('u_few', float('nan')):.1f} / {by.get('sib_near', float('nan')):.1f} |")
    sp_r = t05['scores']['T_max (SPARE)']
    gl_r = t05['scores']['global CLS z']
    gate = (sp_r.get('precision_at_tau', 0) >= 70 and sp_r.get('recall_at_tau', 0) >= 30
            and sp_r['auroc'] > gl_r['auroc'])
    t05['gate_pass'] = bool(gate)
    lines.append('')
    lines.append(f'Cửa đi tiếp (precision ≥ 70%, recall ≥ 30% tại tau, AUROC thắng điểm toàn cục): '
                 f'**{"ĐẠT" if gate else "CHƯA ĐẠT"}**. Lưu ý FPR known@tau so với alpha: chênh lớn = null '
                 f'từ labeled quá chặt (tự xác nhận), cần --spare-tau-inflate.')
    lines.append('')

    # ---------- T0.6: mô phỏng sinh lớp ----------
    lines.append('## T0.6 — Mô phỏng sinh lớp từ mẫu bị phủ quyết')
    veto_m = (sc['T'] > tau)
    vidx = ci[veto_m]
    veto = {'r': rU[vidx], 'parent': c_cls[veto_m], 'm_star': sc['m_star'][veto_m],
            'u': sc['u'][veto_m], 'uq': U['uq'][vidx]}
    groups_v = group_vetoed(veto, rL, yL, {'gamma': a.birth_gamma, 'n_min': a.birth_min, 'persist': 1},
                            own={'mu_tilde': own['mu_tilde'], 'var_tilde': own['var_tilde']}, tau=tau)
    kept = [gp for gp in groups_v if gp['keep']]
    pure, false_birth, covered, covered_few = 0, 0, set(), set()
    for gp in kept:
        gt = yU[vidx[gp['idx']]]
        vals, cnts = torch.unique(gt, return_counts=True)
        maj = int(vals[cnts.argmax()])
        pur = float(cnts.max()) / len(gt)
        gp['gt_majority'], gp['gt_purity'] = maj, pur
        if maj < NL:
            false_birth += 1
        elif pur >= 0.7:
            pure += 1
            covered.add(maj)
            if maj in groups.get('u_few', set()):
                covered_few.add(maj)
    t06 = {'n_vetoed': int(len(vidx)), 'n_groups': len(groups_v), 'n_kept': len(kept),
           'n_pure_novel_groups': pure, 'n_false_births': false_birth,
           'n_novel_classes_covered': len(covered), 'n_ufew_covered': len(covered_few),
           'purity_mean': float(np.mean([gp['gt_purity'] for gp in kept])) if kept else float('nan'),
           'reasons': {}}
    for gp in groups_v:
        t06['reasons'][gp['reason']] = t06['reasons'].get(gp['reason'], 0) + 1
    res['T0.6'] = t06
    lines.append(f"Bị phủ quyết: {t06['n_vetoed']} → {t06['n_groups']} nhóm, giữ {t06['n_kept']} "
                 f"(lý do loại: {t06['reasons']}). Độ thuần trung bình {t06['purity_mean']:.2f}; "
                 f"nhóm novel thuần (≥0.7): {pure}; sinh nhầm (đa số known): {false_birth}; "
                 f"phủ {len(covered)} lớp novel, trong đó {len(covered_few)} lớp U-Few.")
    lines.append('Cửa đi tiếp: độ thuần ≥ 0.7 và số sinh nhầm nhỏ.')
    lines.append('')

    # ---------- T0.7: mượn ----------
    lines.append('## T0.7 — Mượn prototype cho lớp ít mẫu (giả lập đuôi)')
    t07 = _borrow_experiment(rL, yL, rT, yT, NL, a)
    res['T0.7'] = t07
    lines.append('| n mẫu/lớp đuôi giả | riêng | mượn theo part (SPARE) | co về tâm chung (A2) | mượn cả vector (DC) | lớp còn lại (riêng / SPARE) |')
    lines.append('|---|---|---|---|---|---|')
    for n_keep, r in t07.items():
        lines.append(f"| {n_keep} | {r['own']:.1f} | {r['part_borrow']:.1f} | {r['shrink_global']:.1f} | "
                     f"{r['whole_borrow']:.1f} | {r['rest_own']:.1f} / {r['rest_part_borrow']:.1f} |")
    lines.append('Cửa đi tiếp: cột SPARE ≥ cột riêng ở lớp đuôi mà không làm giảm lớp còn lại; '
                 'và ≥ mượn cả vector (đây là ablation "part-wise").')
    lines.append('')
    lines.append(f"Ownership trên labeled: kappa trung bình {res['ownership']['kappa_mean']:.2f}/{M}; "
                 f"theo n_c: {res['ownership']['kappa_by_n']}")

    _plots(res, a.out_dir)
    with open(os.path.join(a.out_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    with open(os.path.join(a.out_dir, 'report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\n[analyze] wrote {a.out_dir}/report.md, results.json')
    return res


def _whole_vector_borrow(S, N, NL, k0):
    """Mượn CẢ vector (kiểu Distribution Calibration): 1 trọng số Z cho mọi slot."""
    C, M, d = S.shape
    # coi M slot nối lại là 1 vector đơn vị (chia sqrt(M))
    S1 = (S.reshape(C, 1, M * d)) / math.sqrt(M)
    sib_cand = torch.zeros(C, dtype=torch.bool)
    sib_cand[:NL] = True
    own1 = ownership_from_stats(S1, N, n_distinct=N, k0=k0, sib_candidates=sib_cand)
    mu_t = own1['mu_tilde'].reshape(C, M, d) * math.sqrt(M)
    return F.normalize(mu_t, dim=-1)


def _borrow_experiment(rL, yL, rT, yT, NL, a):
    C = NL
    keepT = yT < NL
    rTk, yTk = rT[keepT], yT[keepT]
    counts = torch.bincount(yL, minlength=C)
    eligible = [c for c in range(C) if counts[c] >= 8]
    out = {}
    for n_keep in (1, 2, 5):
        acc = {k: [] for k in ('own', 'part_borrow', 'shrink_global', 'whole_borrow',
                               'rest_own', 'rest_part_borrow')}
        for seed in range(a.n_seeds):
            rng = np.random.RandomState(seed)
            tail = set(rng.choice(eligible, size=max(1, len(eligible) // 3), replace=False).tolist()) \
                if eligible else set()
            idx = []
            for c in range(C):
                ii = torch.where(yL == c)[0].numpy()
                if c in tail:
                    ii = rng.choice(ii, size=min(n_keep, len(ii)), replace=False)
                idx.extend(ii.tolist())
            idx = torch.tensor(idx)
            S, N = class_sums(rL[idx], yL[idx], C)
            own = ownership_from_stats(S, N, n_distinct=N, k0=a.k0)
            protos = {
                'own': F.normalize(own['mu'], dim=-1),
                'part_borrow': own['P_tilde'],
            }
            mbar = F.normalize(S.sum(0) / N.sum(), dim=-1)                     # (M, d)
            w = (N / (N + a.k0)).view(-1, 1, 1)
            protos['shrink_global'] = F.normalize(w * own['mu'] + (1 - w) * mbar.unsqueeze(0), dim=-1)
            protos['whole_borrow'] = _whole_vector_borrow(S, N, NL, a.k0)
            tail_t = torch.tensor([int(t) in tail for t in yTk.tolist()])
            for name, P in protos.items():
                score = torch.einsum('bmd,cmd->bc', rTk, P)
                pred = score.argmax(1)
                ok = (pred == yTk).float()
                if tail_t.any():
                    acc[name].append(100 * float(ok[tail_t].mean()))
                if name == 'own' and (~tail_t).any():
                    acc['rest_own'].append(100 * float(ok[~tail_t].mean()))
                if name == 'part_borrow' and (~tail_t).any():
                    acc['rest_part_borrow'].append(100 * float(ok[~tail_t].mean()))
        out[str(n_keep)] = {k: float(np.mean(v)) if v else float('nan') for k, v in acc.items()}
    return out


def _plots(res, out_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        sc = res['T0.5']['scores']
        names = list(sc)
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.bar(range(len(names)), [sc[n]['auroc'] for n in names], color='#4C72B0')
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20, ha='right', fontsize=8)
        ax.set_ylim(0.4, 1.0)
        ax.axhline(0.5, color='grey', lw=0.8, ls='--')
        ax.set_ylabel('AUROC (novel vs known)')
        ax.set_title('T0.5 detector')
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 't05_auroc.png'), dpi=150)
        plt.close(fig)
        rows = res['T0.3']['by_group']
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.bar(range(len(rows)), [r['sskm'] for r in rows], color='#DD8452', label='SS-KMeans')
        if 'head' in rows[0]:
            ax.scatter(range(len(rows)), [r['head'] for r in rows], color='k', zorder=3, label='head')
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r['group'] for r in rows], rotation=20, ha='right', fontsize=8)
        ax.set_ylabel('% novel bị nuốt')
        ax.set_title('T0.3 swallowing')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 't03_swallow.png'), dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f'[plots] skipped: {e}')


# =============================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract-frozen')
    e.add_argument('--dataset-name', default='cub200')
    e.add_argument('--labeled-classes', type=int, default=100)
    e.add_argument('--imb-ratio', type=int, default=10)
    e.add_argument('--backbone', default='dinov2_vitb14')
    e.add_argument('--M', default='3,8', help='số part K-means, vd "3,6,8"')
    e.add_argument('--fit-images', type=int, default=400)
    e.add_argument('--fg-thresh', type=float, default=0.0)
    e.add_argument('--batch-size', type=int, default=64)
    e.add_argument('--num-workers', type=int, default=4)
    e.add_argument('--device', default=None)
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--out', required=True)
    z = sub.add_parser('analyze')
    z.add_argument('--feats', required=True)
    z.add_argument('--part-key', default='slots', help='slots (dump lúc train) | km3 | km8 | grid3 | grid4')
    z.add_argument('--alpha', type=float, default=0.05)
    z.add_argument('--k0', type=float, default=5.0)
    z.add_argument('--birth-gamma', type=float, default=0.5)
    z.add_argument('--birth-min', type=int, default=5)
    z.add_argument('--n-seeds', type=int, default=5)
    z.add_argument('--seed', type=int, default=0)
    z.add_argument('--out-dir', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'extract-frozen':
        cmd_extract_frozen(a)
    else:
        analyze(a)


if __name__ == '__main__':
    main()
