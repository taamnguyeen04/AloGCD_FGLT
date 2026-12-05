"""SPARE: Sibling-aware PArt-wise Residual Evidence.

File này chỉ chứa phần TOÁN (hàm thuần trên tensor) + bộ điều phối một vòng
pseudo-label (spare_known_door). Không có gì ở đây tự chạy trong vòng train;
bacon.py gọi vào qua cờ --pseudo-mode 4 / --spare-birth / --ownership.

Ký hiệu (mọi vector slot r đều đã chuẩn hoá L2, shape (B, M, d)):
    S[c,m]   = tổng r của lớp c ở slot m            (C, M, d)
    N[c]     = số mẫu (có thể là trọng số đã decay) (C,)
    n[c]     = số mẫu THẬT khác nhau (dùng cho nhiễu)
    mu[c,m]  = S / N   (KHÔNG chuẩn hoá — tâm của các vector đơn vị)
    s2[c,m]  = (1 - ||mu||^2) * n/(n-1)   (phương sai tổng quanh tâm, đã sửa lệch;
               đúng cho vector đơn vị)
    s2 co về trung bình chung của slot:  ((n-1)*s2 + k0*s2_bar) / (n-1 + k0)

    anh em s(c)  = lớp có dữ liệu gần nhất (khoảng cách nối mọi slot), s != c
    noise_c      = s2_c / n_c
    g[c,m]       = max(0, ||mu_c,m - mu_s,m||^2 - noise_c - noise_s)
    Z[c,m]       = g / (g + noise_c)            (trọng số "slot này là của riêng c")
    mu_tilde     = Z*mu_c + (1-Z)*mu_s          (prototype đã mượn, chưa chuẩn hoá)
    var_tilde    = s2_c + Z^2*noise_c + (1-Z)^2*(noise_s + g)   (MSE của tâm mượn)
    z_m(x, c)    = ||r_m - mu_tilde_c,m||^2 / var_tilde_c,m   (~1 nếu x thuộc c)
    T(x, c)      = max_m z_m(x, c)

Ngưỡng tau_alpha = quantile (1 - alpha) của T trên mẫu labeled, mỗi mẫu được
chấm với tâm lớp của chính nó đã BỎ mẫu đó ra (leave-one-out, chính xác vì
thống kê là tổng/đếm).
"""

import math

import numpy as np

# Head CE của repo trả cos (feature và trọng số đều chuẩn hoá) -> chia 0.1 như
# sup_logits trong train_dual trước khi softmax, để confidence có nghĩa.
HEAD_TEMP = 0.1
import torch
import torch.nn.functional as F


# =============================================================================
# 1. Thống kê tổng / đếm
# =============================================================================

@torch.no_grad()
def class_sums(r, y, num_classes, weight=None):
    """r: (B, M, d) slot đã chuẩn hoá; y: (B,) nhãn long.
    Trả S (C, M, d), N (C,) cùng device/dtype với r."""
    B, M, d = r.shape
    S = r.new_zeros(num_classes, M, d)
    N = r.new_zeros(num_classes)
    if B == 0:
        return S, N
    y = y.long().to(r.device)
    if weight is None:
        w = torch.ones(B, device=r.device, dtype=r.dtype)
    else:
        w = weight.to(device=r.device, dtype=r.dtype)
    S.index_add_(0, y, r * w.view(-1, 1, 1))
    N.index_add_(0, y, w)
    return S, N


@torch.no_grad()
def ownership_from_stats(S, N, n_distinct=None, k0=5.0, sib_candidates=None):
    """Tính anh em, Z, prototype đã mượn từ (S, N).

    S: (C, M, d), N: (C,), n_distinct: (C,) hoặc None (khi đó dùng N).
    sib_candidates: (C,) bool hoặc None — lớp nào được phép làm anh em
        (mặc định: mọi lớp có dữ liệu).
    Trả dict các tensor (cùng device với S):
        mu, mu_tilde, P_tilde (đã chuẩn hoá), s2, s2_raw, s2_bar, Z, g, dist2,
        sib, sib_ok, n, has, noise, noise_s, var_tilde, kappa
    """
    C, M, d = S.shape
    S = S.float()
    N = N.float()
    has = N > 1e-8
    mu = torch.zeros_like(S)
    if has.any():
        mu[has] = S[has] / N[has].view(-1, 1, 1)
    if n_distinct is None:
        n = N.clone()
    else:
        n = n_distinct.float().to(S.device).clone()
        # lớp có dữ liệu mà chưa được báo số mẫu thật -> dùng N
        miss = has & (n <= 0)
        n[miss] = N[miss]
    n = n.clamp(min=0.0)

    # 1 - ||mu||^2 là phương sai "plug-in", lệch thấp hệ số (n-1)/n -> sửa lại.
    # Lớp chỉ có 1 mẫu: không ước lượng được (trọng số n-1 = 0, dựa hẳn vào s2_bar).
    dof = (n - 1.0).clamp(min=0.0)                                  # (C,)
    s2_plug = (1.0 - (mu ** 2).sum(-1)).clamp(min=0.0)             # (C, M)
    s2_raw = s2_plug * (n / dof.clamp(min=1e-6)).view(-1, 1)
    s2_raw = torch.where((dof > 0).view(-1, 1), s2_raw, torch.zeros_like(s2_raw))

    ok = has & (dof > 0)
    if ok.any():
        w = dof[ok]
        s2_bar = (s2_raw[ok] * w.view(-1, 1)).sum(0) / w.sum()     # (M,)
    else:
        s2_bar = torch.ones(M, device=S.device)
    s2_bar = s2_bar.clamp(min=1e-4)
    s2 = (dof.view(-1, 1) * s2_raw + k0 * s2_bar.view(1, -1)) / (dof.view(-1, 1) + k0)
    s2 = torch.where(has.view(-1, 1), s2, s2_bar.view(1, -1).expand(C, M))
    s2 = s2.clamp(min=1e-4)

    # ---- anh em gần nhất ----
    cand = has.clone()
    if sib_candidates is not None:
        cand = cand & sib_candidates.to(S.device).bool()
    flat = mu.reshape(C, M * d)
    sq = (flat ** 2).sum(1)
    D2 = (sq.view(-1, 1) + sq.view(1, -1) - 2.0 * flat @ flat.t()).clamp(min=0.0)
    valid = cand.view(1, -1).expand(C, C).clone()
    valid.fill_diagonal_(False)
    D2m = D2.masked_fill(~valid, float('inf'))
    best, sib = D2m.min(1)
    sib_ok = torch.isfinite(best) & has

    mu_s = mu[sib]
    n_s = n[sib]
    s2_s = s2[sib]
    noise = s2 / n.clamp(min=1e-6).view(-1, 1)                     # (C, M)
    noise_s = s2_s / n_s.clamp(min=1e-6).view(-1, 1)
    dist2 = ((mu - mu_s) ** 2).sum(-1)                              # (C, M)
    g = (dist2 - noise - noise_s).clamp(min=0.0)
    Z = g / (g + noise).clamp(min=1e-12)
    ones = torch.ones_like(Z)
    Z = torch.where(sib_ok.view(-1, 1), Z, ones)
    Z = torch.where(has.view(-1, 1), Z, ones)

    mu_tilde = Z.unsqueeze(-1) * mu + (1.0 - Z).unsqueeze(-1) * mu_s
    # sai số bình phương trung bình của tâm đã mượn: nhiễu + độ lệch do mượn (g)
    var_tilde = s2 + Z ** 2 * noise + (1.0 - Z) ** 2 * (noise_s + g)
    var_tilde = torch.where(sib_ok.view(-1, 1), var_tilde, s2 + noise)
    P_tilde = F.normalize(mu_tilde, dim=-1)
    kappa = Z.sum(1)
    return {
        'mu': mu, 'mu_tilde': mu_tilde, 'P_tilde': P_tilde,
        's2': s2, 's2_raw': s2_raw, 's2_bar': s2_bar,
        'Z': Z, 'g': g, 'dist2': dist2, 'sib': sib, 'sib_ok': sib_ok,
        'n': n, 'N': N, 'has': has, 'noise': noise, 'noise_s': noise_s,
        'var_tilde': var_tilde, 'kappa': kappa,
    }


# =============================================================================
# 2. Kiểm định theo part
# =============================================================================

@torch.no_grad()
def part_scores(r, cls, own, loo=False, borrow=True):
    """Chấm mẫu x theo lớp ứng viên c.

    r: (B, M, d) slot của mẫu; cls: (B,) lớp ứng viên; own: dict từ
    ownership_from_stats.
    loo=True: mẫu nằm trong thống kê của chính lớp c (mẫu labeled) -> bỏ nó ra
        khỏi tâm lớp trước khi chấm. Chỉ đúng khi thống kê dựng KHÔNG decay
        (mỗi mẫu đếm đúng 1 lần), như trong spare_known_door.
    borrow=False: dùng tâm riêng mu_c (Z = 1) — để ablation "không mượn".
    Trả dict: z (B, M), T (B,) = max_m z, T_mean (B,), m_star (B,),
              u (B, d) hướng lệch đã chuẩn hoá ở slot m*, valid (B,) bool.
    """
    dev = own['mu'].device
    r = r.to(dev).float()
    cls = cls.long().to(dev)
    B, M, d = r.shape
    mu_c = own['mu'][cls]                       # (B, M, d)
    n_c = own['n'][cls].clone()                 # (B,)
    N_c = own['N'][cls].clone()
    valid = own['has'][cls].clone()
    if loo:
        # tâm bỏ mẫu: (N*mu - r) / (N - 1)
        Nm1 = (N_c - 1.0)
        ok = Nm1 >= 1.0 - 1e-6
        mu_c = torch.where(ok.view(-1, 1, 1),
                           (N_c.view(-1, 1, 1) * mu_c - r) / Nm1.clamp(min=1.0).view(-1, 1, 1),
                           mu_c)
        n_c = (n_c - 1.0).clamp(min=1.0)
        valid = valid & ok
    s2_c = own['s2'][cls]                       # (B, M)
    noise_c = s2_c / n_c.clamp(min=1e-6).view(-1, 1)
    if borrow:
        Z = own['Z'][cls]
        sib = own['sib'][cls]
        mu_s = own['mu'][sib]
        noise_s = own['noise_s'][cls]
        sib_ok = own['sib_ok'][cls]
        Z = torch.where(sib_ok.view(-1, 1), Z, torch.ones_like(Z))
        g_c = own['g'][cls]
        mu_t = Z.unsqueeze(-1) * mu_c + (1.0 - Z).unsqueeze(-1) * mu_s
        var = s2_c + Z ** 2 * noise_c + (1.0 - Z) ** 2 * (noise_s + g_c)
        var = torch.where(sib_ok.view(-1, 1), var, s2_c + noise_c)
    else:
        mu_t = mu_c
        var = s2_c + noise_c
    diff = r - mu_t
    dist = (diff ** 2).sum(-1)                  # (B, M)
    z = dist / var.clamp(min=1e-6)
    T, m_star = z.max(1)
    T_mean = z.mean(1)
    u = F.normalize(diff[torch.arange(B, device=dev), m_star], dim=-1)
    return {'z': z, 'T': T, 'T_mean': T_mean, 'm_star': m_star, 'u': u,
            'valid': valid}


@torch.no_grad()
def calibrate_tau(lab_r, lab_y, own, alpha=0.05, use='max', borrow=True):
    """Ngưỡng tau = quantile(1 - alpha) của điểm null trên mẫu labeled (LOO).
    Trả (tau: float, null_scores: tensor 1D, n_valid: int)."""
    sc = part_scores(lab_r, lab_y, own, loo=True, borrow=borrow)
    key = 'T' if use == 'max' else 'T_mean'
    vals = sc[key][sc['valid']]
    if vals.numel() < 5:
        return float('inf'), vals, int(vals.numel())
    tau = float(torch.quantile(vals.float().cpu(), 1.0 - float(alpha)))
    return tau, vals, int(vals.numel())


@torch.no_grad()
def calibrate_tau_holdout(cal_r, cal_y, own, alpha=0.05, use='max', borrow=True):
    """Split-conformal: chấm mẫu GIỮ NGOÀI (không nằm trong thống kê, không được
    train) với tâm lớp của chúng; tau = điểm thứ ceil((n+1)(1-alpha)) theo thứ tự tăng.
    Với mẫu known mới, P(T > tau) <= alpha (nếu mẫu giữ ngoài cùng phân phối).
    Trả (tau, scores, n_valid)."""
    sc = part_scores(cal_r, cal_y, own, loo=False, borrow=borrow)
    key = 'T' if use == 'max' else 'T_mean'
    vals = sc[key][sc['valid']].float().cpu()
    n = int(vals.numel())
    if n == 0:
        return float('inf'), vals, 0
    srt = torch.sort(vals).values
    k = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    tau = float(srt[min(k, n) - 1])
    return tau, vals, n


class LabeledSubset(torch.utils.data.Dataset):
    """Tập con của dataset labeled, vẫn có .targets / .uq_idxs / .transform để
    phần còn lại của repo (sampler, set_args_mmf, count_labeled_per_class) chạy như cũ."""

    def __init__(self, base, indices):
        self.base = base
        self.indices = [int(i) for i in indices]
        self.targets = [int(base.targets[i]) for i in self.indices]
        self.uq_idxs = np.array([int(base.uq_idxs[i]) for i in self.indices])

    @property
    def transform(self):
        return self.base.transform

    @transform.setter
    def transform(self, t):
        self.base.transform = t

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base[self.indices[i]]


def split_labeled_holdout(labelled, per_class=1, min_n=3, seed=0):
    """Giữ ngoài `per_class` mẫu của mỗi lớp có >= min_n mẫu labeled.
    Trả (train_subset, holdout_subset, info). holdout dùng bản sao riêng của
    dataset gốc nên đổi transform của nó không ảnh hưởng tập train."""
    import copy
    targets = getattr(labelled, 'targets', None)
    if targets is None or getattr(labelled, 'uq_idxs', None) is None:
        raise AttributeError(f'{type(labelled).__name__} needs .targets and .uq_idxs for the holdout split')
    rng = np.random.RandomState(int(seed))
    by_c = {}
    for i, t in enumerate(targets):
        by_c.setdefault(int(t), []).append(i)
    hold, keep = [], []
    n_cls = 0
    for c in sorted(by_c):
        idx = by_c[c]
        if len(idx) >= int(min_n):
            pick = set(rng.choice(idx, size=min(int(per_class), len(idx) - 1), replace=False).tolist())
            hold.extend(sorted(pick))
            keep.extend(i for i in idx if i not in pick)
            n_cls += 1
        else:
            keep.extend(idx)
    keep.sort()
    train_sub = LabeledSubset(labelled, keep)
    hold_sub = LabeledSubset(copy.deepcopy(labelled), hold)
    info = {'n_train': len(keep), 'n_holdout': len(hold), 'n_classes': n_cls,
            'min_n': int(min_n), 'per_class': int(per_class)}
    return train_sub, hold_sub, info


def split_members_kmeans(X, idx, k, seed=0):
    """Tách 1 nhóm thành k nhóm con bằng k-means trên vector X (n, d).
    idx: list chỉ số tương ứng với hàng của X. Trả list các list chỉ số."""
    n = len(idx)
    k = int(max(1, min(k, n)))
    if k <= 1:
        return [list(idx)]
    from sklearn.cluster import KMeans
    lab = KMeans(n_clusters=k, n_init=5, random_state=int(seed)).fit(
        F.normalize(torch.as_tensor(X).float(), dim=-1).numpy()).labels_
    out = []
    for j in range(k):
        sub = [idx[i] for i in range(n) if lab[i] == j]
        if sub:
            out.append(sub)
    return out


# =============================================================================
# 3. Gom mẫu bị phủ quyết thành nhóm (cho sinh lớp)
# =============================================================================

def _jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 0.0


@torch.no_grad()
def group_vetoed(veto, lab_r, lab_y, cfg, prev_groups=None, own=None, tau=None):
    """Gom mẫu bị phủ quyết theo (lớp cha, slot lệch m*, hướng lệch u).

    veto: dict tensor CPU — 'r' (V, M, d), 'parent' (V,), 'm_star' (V,),
          'u' (V, d), 'uq' (V,)
    lab_r, lab_y: slot + nhãn của tập labeled gốc (CPU).
    cfg: dict gamma (cos tối thiểu), n_min, persist (số vòng phải tồn tại,
         1 = không cần), persist_jacc.
    prev_groups: list nhóm của vòng trước (để kiểm tra tồn tại).
    own, tau: nếu có, tâm nhóm phải lệch khỏi tâm (đã mượn) của lớp cha ở slot m
        đủ lớn: (||rbar - mu_tilde||^2 - d_grp/k) / var_tilde >= tau - 1.
    Trả list dict, mỗi nhóm có: parent, slot, uqs (set), idx (list chỉ số
    trong veto), size, coherence, d_lab, d_grp, z_center, persistent,
    keep (bool), reason (str).
    """
    gamma = float(cfg.get('gamma', 0.5))
    n_min = int(cfg.get('n_min', 5))
    persist = int(cfg.get('persist', 2))
    pj = float(cfg.get('persist_jacc', 0.5))
    prev_groups = prev_groups or []
    out = []
    if veto['uq'].numel() == 0:
        return out
    parents = veto['parent'].long()
    mstars = veto['m_star'].long()
    keys = sorted(set(zip(parents.tolist(), mstars.tolist())))
    for (c, m) in keys:
        idx_all = torch.where((parents == c) & (mstars == m))[0]
        if idx_all.numel() < n_min:
            continue
        U = F.normalize(veto['u'][idx_all].float(), dim=-1)
        remaining = list(range(idx_all.numel()))
        while len(remaining) >= n_min:
            Ur = U[remaining]
            cos = Ur @ Ur.t()
            seed_local = int(cos.sum(1).argmax())
            center = Ur[seed_local]
            mem = [remaining[j] for j in range(len(remaining))
                   if float(Ur[j] @ center) >= gamma]
            # 1 vòng tinh chỉnh tâm hướng
            if mem:
                center = F.normalize(U[mem].mean(0), dim=-1)
                mem = [remaining[j] for j in range(len(remaining))
                       if float(Ur[j] @ center) >= gamma]
            if len(mem) < n_min:
                break
            remaining = [j for j in remaining if j not in set(mem)]
            gidx = idx_all[mem]
            Um = U[mem]
            k = len(mem)
            coh = float(((Um @ Um.t()).sum() - k) / max(k * (k - 1), 1))
            # tâm nhóm ở slot m và kiểm tra "nằm ngoài đám mây labeled của cha"
            r_m = veto['r'][gidx, m].float()                 # (k, d)
            rbar = r_m.mean(0)
            d_grp = float(((r_m - rbar) ** 2).sum(1).mean())
            lab_mask = (lab_y.long() == c)
            if lab_mask.any():
                lr = lab_r[lab_mask][:, m].float()
                d_lab = float(((lr - rbar) ** 2).sum(1).min())
            else:
                d_lab = float('inf')
            # "độ lớn hiệu ứng" của tâm nhóm ở slot m, cùng thang với z của 1 mẫu trừ 1:
            # mẫu đúng ngưỡng (T = tau) có delta^2/sigma^2 ~ tau - 1.
            z_center = float('nan')
            if own is not None:
                mu_t = own['mu_tilde'][c, m].float().cpu()
                var_t = float(own['var_tilde'][c, m])
                z_center = (float(((rbar - mu_t) ** 2).sum()) - d_grp / k) / max(var_t, 1e-6)
            uqs = set(int(x) for x in veto['uq'][gidx].tolist())
            persistent = True
            if persist >= 2:
                persistent = any(pg['parent'] == c and pg['slot'] == m and
                                 _jaccard(uqs, pg['uqs']) >= pj for pg in prev_groups)
            if coh < gamma:
                keep, reason = False, f'coh<{gamma}'
            elif d_lab <= d_grp:
                keep, reason = False, 'inside-parent-cloud'
            elif tau is not None and own is not None and z_center < tau - 1.0:
                keep, reason = False, 'center-effect<tau-1'
            elif not persistent:
                keep, reason = False, 'not-persistent-yet'
            else:
                keep, reason = True, 'keep'
            out.append({'parent': int(c), 'slot': int(m), 'uqs': uqs,
                        'idx': gidx.tolist(), 'size': int(k),
                        'coherence': coh, 'd_lab': d_lab, 'd_grp': d_grp,
                        'z_center': z_center,
                        'persistent': bool(persistent), 'keep': keep,
                        'reason': reason})
    return out


def pick_free_novel_dims(head_counts, taken, num_labeled, num_classes, n):
    """Chọn n dimension novel còn trống, ưu tiên dim head ít dùng nhất.
    head_counts: (C,) số mẫu D_U có argmax = dim; taken: set dim đã có chủ."""
    free = [k for k in range(num_labeled, num_classes) if k not in taken]
    free.sort(key=lambda k: (int(head_counts[k]), k))
    return free[:n]


# =============================================================================
# 4. Tiện ích đánh giá (chỉ dùng để LOG, cần nhãn thật)
# =============================================================================

def safe_auroc(scores, is_pos):
    """AUROC (điểm cao = dương). Trả nan nếu chỉ có 1 lớp."""
    try:
        from sklearn.metrics import roc_auc_score
        s = np.asarray(scores, dtype=float)
        p = np.asarray(is_pos, dtype=int)
        if p.min() == p.max():
            return float('nan')
        return float(roc_auc_score(p, s))
    except Exception:
        return float('nan')


def _pct(a, b):
    return 100.0 * a / b if b else 0.0


# =============================================================================
# 5. Một vòng cửa known theo SPARE (+ sinh lớp nếu bật)
# =============================================================================

def spare_known_door(student_ce, cl_backbone, part_module, part_bank,
                     lab_eval_loader, unl_eval_loader, used_uq, args, epoch,
                     round_idx, uq2true=None, promoted_labels=None):
    """Một vòng chọn pseudo-label cho lớp known theo SPARE.

    Các bước:
      1. forward tập labeled gốc + D_U (transform test, 1 view)
      2. dựng thống kê tổng/đếm từ labeled gốc (+ mẫu đã promote nếu
         --spare-stats-include-pseudo), tính Z, anh em, prototype đã mượn
      3. tau = quantile null trên labeled (LOO)
      4. ứng viên = mẫu D_U chưa dùng, head argmax = lớp known c, conf >= bar
      5. nhận nếu T(x, c) <= tau, phủ quyết nếu T > tau
      6. chọn theo lớp: lớp ít mẫu trước, trần mỗi lớp + trần tổng
      7. (tuỳ chọn) gom mẫu bị phủ quyết -> sinh lớp con ở dim novel trống

    uq2true chỉ dùng để LOG (precision/recall phủ quyết), không đụng lựa chọn.
    Trả (selected: list dict, newly_used: set, log: dict).
    Mỗi dict mẫu: {'label', 'confidence', 'uq_idx', 'door'} — KHÔNG có 'image'
    (dataset pseudo sẽ đọc lại ảnh gốc theo uq_idx, xem F1 trong bacon.py).
    """
    from model.diagnostics import forward_eval_outputs, class_group_sets

    log = args.logger
    NL = int(args.num_labeled_classes)
    C = int(args.num_classes)
    alpha = float(getattr(args, 'spare_alpha', 0.05))
    inflate = float(getattr(args, 'spare_tau_inflate', 1.0))
    cap = int(getattr(args, 'spare_cap', 30))
    max_total = int(getattr(args, 'spare_max_total', 600))
    k0 = float(getattr(args, 'own_k0', 5.0))
    score_use = getattr(args, 'spare_score', 'max')
    bar = float(getattr(args, '_spare_conf_bar', 0.0))
    used_uq = used_uq if used_uq is not None else set()
    promoted_labels = promoted_labels or {}

    # ---- 1. forward ----
    outL = forward_eval_outputs(lab_eval_loader, args, cl_backbone=cl_backbone,
                                part_module=part_module)
    outU = forward_eval_outputs(unl_eval_loader, args, ce_backbone=student_ce[0],
                                ce_head=student_ce[1], cl_backbone=cl_backbone,
                                part_module=part_module)
    rL, yL = outL['slots'].float(), outL['label'].long()
    rU, uqU = outU['slots'].float(), outU['uq'].long()
    logits = outU['ce_logits'].float()
    # logit của head là cos trong [-1, 1]; nhiệt độ 0.1 giống loss CE khi train
    probs = torch.softmax(logits / HEAD_TEMP, dim=1)
    conf, pred = probs.max(1)
    gtU = None
    if uq2true:
        gtU = torch.tensor([int(uq2true.get(int(u), -1)) for u in uqU.tolist()])

    # ---- 2. thống kê ----
    S, N = class_sums(rL, yL, C)
    if getattr(args, 'spare_stats_include_pseudo', False) and promoted_labels:
        pos = {int(u): i for i, u in enumerate(uqU.tolist())}
        idx, lab = [], []
        for u, l in promoted_labels.items():
            if int(u) in pos:
                idx.append(pos[int(u)])
                lab.append(int(l))
        if idx:
            S2, N2 = class_sums(rU[idx], torch.tensor(lab), C)
            S, N = S + S2, N + N2
    sib_cand = torch.zeros(C, dtype=torch.bool)
    sib_cand[:NL] = True    # anh em chỉ lấy trong lớp known (có nhãn thật)
    own = ownership_from_stats(S, N, n_distinct=N, k0=k0, sib_candidates=sib_cand)

    # ---- 3. tau ----
    tau0, null_vals, n_null = calibrate_tau(rL, yL, own, alpha=alpha, use=score_use)
    tau_loo = tau0
    calib_mode = getattr(args, 'spare_calib', 'loo')
    cal_info = None
    calib_loader = getattr(args, '_calib_loader', None)
    if calib_loader is not None:
        # tập giữ ngoài: luôn đo (để log khoảng cách null labeled vs mẫu mới), chỉ dùng
        # làm ngưỡng khi --spare-calib holdout
        outC = forward_eval_outputs(calib_loader, args, cl_backbone=cl_backbone, part_module=part_module)
        tau_h, cal_vals, n_cal = calibrate_tau_holdout(outC['slots'].float(), outC['label'].long(), own,
                                                      alpha=alpha, use=score_use)
        fpr_loo = _pct(int((cal_vals > tau_loo).sum()), n_cal)
        cal_info = {'n_holdout': n_cal, 'tau_holdout': tau_h, 'tau_loo': tau_loo,
                    'holdout_fpr_at_tau_loo': fpr_loo,
                    'holdout_median': float(cal_vals.median()) if n_cal else float('nan')}
        log.info(f"[SPARE-CALIB-HOLDOUT] n={n_cal} | tau_holdout={tau_h:.3f} vs tau_loo={tau_loo:.3f} "
                 f"(x{tau_h / max(tau_loo, 1e-9):.2f}) | holdout median={cal_info['holdout_median']:.3f} "
                 f"vs labeled null median={float(null_vals.median()) if null_vals.numel() else float('nan'):.3f} "
                 f"| holdout FPR at tau_loo={fpr_loo:.1f}% (alpha={100 * alpha:.0f}%) | using {calib_mode}")
        if calib_mode == 'holdout':
            tau0 = tau_h
    tau = tau0 * inflate

    # ---- 4. ứng viên ----
    used_t = torch.tensor(sorted(used_uq), dtype=torch.long) if used_uq else torch.zeros(0, dtype=torch.long)
    not_used = ~torch.isin(uqU, used_t) if used_t.numel() else torch.ones_like(uqU, dtype=torch.bool)
    cand_mask = not_used & (pred < NL) & (conf >= bar)
    cidx = torch.where(cand_mask)[0]
    sc = part_scores(rU[cidx], pred[cidx], own, loo=False)
    key = 'T' if score_use == 'max' else 'T_mean'
    Tc = sc[key]
    accept = Tc <= tau
    veto_m = ~accept
    if getattr(args, 'oracle_reroute', 'off') == 'veto' and gtU is not None:
        # T0.8': detector HOÀN HẢO (chỉ chẩn đoán): phủ quyết đúng mọi mẫu novel thật,
        # nhận mọi mẫu known thật (nhãn vẫn là dự đoán của head). Không đưa nhãn thật novel vào.
        g_c = gtU[cidx]
        accept = (g_c >= 0) & (g_c < NL)
        veto_m = ~accept
        log.info(f"[ORACLE-VETO] epoch {epoch}: GT veto replaces T-test -> accept {int(accept.sum())} "
                 f"true-known, veto {int(veto_m.sum())} true-novel")

    # ---- 6. chọn theo lớp (lớp ít mẫu trước) ----
    n_lab = own['n']
    selected = []
    per_class_sel = {}
    order_classes = sorted(range(NL), key=lambda c: (float(n_lab[c]), c))
    acc_idx = cidx[accept]
    acc_pred = pred[acc_idx]
    acc_conf = conf[acc_idx]
    for c in order_classes:
        if len(selected) >= max_total:
            break
        m = acc_pred == c
        if not bool(m.any()):
            continue
        ii = acc_idx[m]
        cc = acc_conf[m]
        o = torch.argsort(cc, descending=True)[:cap]
        for j in o.tolist():
            if len(selected) >= max_total:
                break
            gi = int(ii[j])
            selected.append({'label': int(c), 'confidence': float(conf[gi]),
                             'uq_idx': int(uqU[gi]), 'door': 'known_spare'})
            per_class_sel[c] = per_class_sel.get(c, 0) + 1
    newly_used = {s['uq_idx'] for s in selected}

    # ---- log: thống kê phủ quyết ----
    grp = class_group_sets(args)
    rec = {
        'round': int(round_idx), 'epoch': int(epoch), 'alpha': alpha,
        'tau0': float(tau0), 'tau': float(tau), 'n_null': int(n_null),
        'null_mean': float(null_vals.mean()) if null_vals.numel() else float('nan'),
        'null_p50': float(null_vals.median()) if null_vals.numel() else float('nan'),
        'conf_bar': bar, 'n_unlabeled': int(len(uqU)),
        'n_cand': int(len(cidx)), 'n_accept': int(accept.sum()),
        'n_veto': int(veto_m.sum()), 'n_selected': len(selected),
        'n_classes_selected': len(per_class_sel),
        'kappa_mean_known': float(own['kappa'][:NL].mean()),
        'Z_mean_by_group': {}, 'n_by_group_selected': {},
        'calib': calib_mode, 'tau_loo': float(tau_loo), 'calib_holdout': cal_info,
    }
    for gname in ('k_many', 'k_med', 'k_few'):
        cs = [c for c in grp.get(gname, []) if c < NL]
        if cs:
            rec['Z_mean_by_group'][gname] = float(own['Z'][cs].mean())
            rec['n_by_group_selected'][gname] = int(sum(per_class_sel.get(c, 0) for c in cs))
    if gtU is not None and len(cidx) > 0:
        g = gtU[cidx]
        is_nov = (g >= NL)
        is_known = (g >= 0) & (g < NL)
        nv = int(is_nov.sum())
        nk = int(is_known.sum())
        rec['cand_true_novel'] = nv
        rec['cand_true_known'] = nk
        rec['veto_precision'] = _pct(int((veto_m & is_nov).sum()), int(veto_m.sum()))
        rec['veto_recall'] = _pct(int((veto_m & is_nov).sum()), nv)
        rec['known_false_veto_rate'] = _pct(int((veto_m & is_known).sum()), nk)
        rec['accepted_novel_rate'] = _pct(int((accept & is_nov).sum()), int(accept.sum()))
        rec['accepted_wrong_known'] = _pct(int((accept & is_known & (g != pred[cidx])).sum()),
                                           int(accept.sum()))
        sel_uq = torch.tensor([s['uq_idx'] for s in selected], dtype=torch.long)
        if sel_uq.numel():
            gsel = torch.tensor([int(uq2true.get(int(u), -1)) for u in sel_uq.tolist()])
            lsel = torch.tensor([s['label'] for s in selected])
            rec['selected_novel_rate'] = _pct(int((gsel >= NL).sum()), len(selected))
            rec['selected_correct_rate'] = _pct(int((gsel == lsel).sum()), len(selected))
        # AUROC: điểm part (max, mean, không mượn) so với baseline confidence
        sc_nb = part_scores(rU[cidx], pred[cidx], own, loo=False, borrow=False)
        known_or_nov = is_nov | is_known
        y = is_nov[known_or_nov].numpy()
        rec['auroc_T_max'] = safe_auroc(sc['T'][known_or_nov].cpu().numpy(), y)
        rec['auroc_T_mean'] = safe_auroc(sc['T_mean'][known_or_nov].cpu().numpy(), y)
        rec['auroc_T_max_noborrow'] = safe_auroc(sc_nb['T'][known_or_nov].cpu().numpy(), y)
        rec['auroc_neg_conf'] = safe_auroc((-conf[cidx][known_or_nov]).cpu().numpy(), y)
        # recall phủ quyết theo nhóm tần suất của lớp novel thật
        for gname in ('u_many', 'u_med', 'u_few'):
            cs = set(grp.get(gname, []))
            mm = torch.tensor([int(x) in cs for x in g.tolist()], dtype=torch.bool)
            if mm.any():
                rec[f'veto_recall_{gname}'] = _pct(int((veto_m & mm).sum()), int(mm.sum()))

    log.info(f"[SPARE-ROUND {round_idx}] epoch {epoch}: tau={tau:.3f} ({calib_mode}: {tau0:.3f} x{inflate}) "
             f"| null n={n_null} median={rec['null_p50']:.3f} | bar={bar:.4f}")
    log.info(f"[SPARE-ROUND {round_idx}] candidates={rec['n_cand']} accept={rec['n_accept']} "
             f"veto={rec['n_veto']} -> selected {rec['n_selected']} over {rec['n_classes_selected']} classes "
             f"(cap/class={cap}, max_total={max_total})")
    log.info(f"[SPARE-OWN] kappa(known) mean={rec['kappa_mean_known']:.2f}/{own['Z'].shape[1]} | "
             f"Z by group {_fmt_dict(rec['Z_mean_by_group'])} | selected by group "
             f"{rec['n_by_group_selected']}")
    if 'veto_precision' in rec:
        log.info(f"[SPARE-VETO-GT] cand: novel={rec['cand_true_novel']} known={rec['cand_true_known']} | "
                 f"veto precision={rec['veto_precision']:.1f}% recall={rec['veto_recall']:.1f}% | "
                 f"known false-veto={rec['known_false_veto_rate']:.1f}% (target alpha={100 * alpha:.0f}%) | "
                 f"accepted novel={rec['accepted_novel_rate']:.1f}% wrong-known={rec['accepted_wrong_known']:.1f}%")
        log.info(f"[SPARE-VETO-GT] AUROC novel-vs-known: T_max={rec['auroc_T_max']:.3f} "
                 f"T_mean={rec['auroc_T_mean']:.3f} T_max(no-borrow)={rec['auroc_T_max_noborrow']:.3f} "
                 f"| baseline -conf={rec['auroc_neg_conf']:.3f} | recall by U group: "
                 f"many={rec.get('veto_recall_u_many', float('nan')):.1f} "
                 f"med={rec.get('veto_recall_u_med', float('nan')):.1f} "
                 f"few={rec.get('veto_recall_u_few', float('nan')):.1f}")
        if 'selected_novel_rate' in rec:
            log.info(f"[SPARE-VETO-GT] selected: correct={rec['selected_correct_rate']:.1f}% "
                     f"novel-swallowed={rec['selected_novel_rate']:.1f}%")
        gap = rec['known_false_veto_rate'] - 100 * alpha
        if gap > 10:
            log.warning(f"[SPARE-CALIB] false-veto on true-known D_U is {rec['known_false_veto_rate']:.1f}% "
                        f">> alpha (calib={calib_mode}). "
                        + ("Null from trained labeled is too tight (self-confirmation): use "
                           "--calib-holdout-per-class 1 --spare-calib holdout."
                           if calib_mode == 'loo' else
                           "Holdout null still tighter than D_U known: check [SPARE-CALIB-HOLDOUT]."))

    # ---- 7. sinh lớp ----
    born = []
    if getattr(args, 'spare_birth', False):
        vidx = cidx[veto_m]
        veto = {'r': rU[vidx].cpu(), 'parent': pred[vidx].cpu(), 'm_star': sc['m_star'][veto_m].cpu(),
                'u': sc['u'][veto_m].cpu(), 'uq': uqU[vidx].cpu()}
        # không xét mẫu đã dùng ở vòng trước (vidx đã lọc used)
        cfg = {'gamma': float(getattr(args, 'spare_birth_gamma', 0.5)),
               'n_min': int(getattr(args, 'spare_birth_min', 5)),
               'persist': int(getattr(args, 'spare_birth_persist', 2)),
               'persist_jacc': 0.5}
        prev = getattr(args, '_spare_prev_groups', None)
        own_cpu = {'mu_tilde': own['mu_tilde'].cpu(), 'var_tilde': own['var_tilde'].cpu()}
        groups = group_vetoed(veto, rL.cpu(), yL.cpu(), cfg, prev_groups=prev,
                              own=own_cpu, tau=tau)
        args._spare_prev_groups = groups
        head_counts = torch.bincount(pred, minlength=C)
        taken = set(int(k) for k, v in (getattr(args, '_novel_dim_members', {}) or {}).items() if v)
        taken |= set(getattr(args, '_spare_born_dims', {}) or {})
        keep = sorted([gp for gp in groups if gp['keep']], key=lambda gp: -gp['size'])
        max_births = int(getattr(args, 'spare_max_births', 10))
        # Mỗi "unit" = 1 lớp sẽ sinh. Nhóm lớn có thể bị tách (k-means trên CLS) và,
        # với --oracle-reroute purify, bị tách theo nhãn thật (chỉ chẩn đoán).
        split_size = int(getattr(args, 'spare_birth_split_size', 0) or 0)
        purify = getattr(args, 'oracle_reroute', 'off') == 'purify' and gtU is not None
        cU = outU.get('cls')
        units, n_split_groups, n_small_drop = [], 0, 0
        if purify:
            # Gom nhóm HOÀN HẢO trên đúng tập mẫu mà SPARE đã giữ để sinh lớp: mỗi nhãn thật
            # -> 1 lớp (gộp qua mọi nhóm, không chia nhỏ). Mẫu known bị phủ quyết nhầm vẫn
            # thành lớp riêng (detector không được sửa), nên đây chỉ đo phần lời của GOM NHÓM.
            pool = {}
            for gi_, gp in enumerate(keep):
                for j_ in gp['idx']:
                    pool.setdefault(int(gtU[vidx[j_]]), []).append((j_, gi_))
            for t_, lst in sorted(pool.items()):
                if len(lst) < cfg['n_min']:
                    n_small_drop += 1
                    continue
                gsrc = max(set(g_ for _, g_ in lst), key=lambda g_: sum(1 for _, h_ in lst if h_ == g_))
                u_ = {k_: v_ for k_, v_ in keep[gsrc].items() if k_ not in ('idx', 'uqs')}
                u_['idx'] = [j_ for j_, _ in lst]
                u_['size'] = len(lst)
                u_['from_group'] = gsrc
                u_['gt_label'] = int(t_)
                units.append(u_)
        else:
            for gi_, gp in enumerate(keep):
                parts = [list(gp['idx'])]
                if split_size > 0 and gp['size'] > split_size and cU is not None and cU.numel():
                    k_sub = int(math.ceil(gp['size'] / float(split_size)))
                    parts = split_members_kmeans(cU[vidx[gp['idx']]], list(gp['idx']), k_sub,
                                                 seed=int(round_idx) * 101 + gi_)
                    gp['split_sizes'] = [len(p_) for p_ in parts]
                    n_split_groups += 1
                for p_ in parts:
                    if len(p_) >= cfg['n_min']:
                        u_ = {k_: v_ for k_, v_ in gp.items() if k_ not in ('idx', 'uqs')}
                        u_['idx'] = p_
                        u_['size'] = len(p_)
                        u_['from_group'] = gi_
                        units.append(u_)
                    else:
                        n_small_drop += 1
        units = sorted(units, key=lambda u_: -u_['size'])[:max_births]
        if split_size > 0 or purify:
            log.info(f"[SPARE-BIRTH-SPLIT] kept groups={len(keep)} -> "
                     + (f"GT purify (1 class per true label over all kept groups)" if purify else
                        f"split {n_split_groups} large groups (size>{split_size}) by k-means on CLS")
                     + f" -> units={len(units)} (dropped {n_small_drop} sub-groups < n_min={cfg['n_min']}; "
                     f"max births/round={max_births})")
        # oracle purify: lớp thật đã có dim sinh ở vòng trước -> dùng lại dim đó (gom hoàn hảo cả qua các vòng)
        purify_map = getattr(args, '_oracle_purify_dims', None)
        if purify and purify_map is None:
            purify_map = {}
            args._oracle_purify_dims = purify_map
        n_new = sum(1 for u_ in units if not (purify and u_.get('gt_label') in purify_map))
        free_dims = iter(pick_free_novel_dims(head_counts, taken, NL, C, n_new))
        dims = []
        for u_ in units:
            if purify and u_.get('gt_label') in purify_map:
                dims.append(purify_map[u_['gt_label']])
                u_['reused_dim'] = True
            else:
                dims.append(next(free_dims, None))
        born_dims = getattr(args, '_spare_born_dims', None)
        if born_dims is None:
            born_dims = {}
            args._spare_born_dims = born_dims
        n_purity_ok = 0
        for gp, k in zip(units, dims):
            if k is None:
                gp['reason'] = 'no-free-dim'
                continue
            members_v = gp['idx']                     # chỉ số trong veto
            gi = vidx[members_v]
            m_star = gp['slot']
            parent = gp['parent']
            # mẫu đã chọn ở cửa known không được sinh lớp
            uq_list = [int(u) for u in uqU[gi].tolist() if int(u) not in newly_used]
            if len(uq_list) < cfg['n_min']:
                gp['reason'] = 'members-taken'
                continue
            for u in uq_list:
                born.append({'label': int(k), 'confidence': float('nan'), 'uq_idx': u,
                             'door': 'spare_birth'})
            newly_used |= set(uq_list)
            if gp.get('reused_dim') and int(k) in born_dims:
                # purify: thêm mẫu vào lớp đã sinh, không khởi tạo lại thống kê
                born_dims[int(k)]['size'] = int(born_dims[int(k)].get('size', 0)) + len(uq_list)
                gp['dim'] = int(k)
                keep[gp['from_group']].setdefault('dims', []).append(int(k))
                if gtU is not None:
                    gp['gt_majority'], gp['gt_purity'], gp['gt_majority_is_novel'] = \
                        int(gp['gt_label']), 1.0, int(gp['gt_label']) >= NL
                    n_purity_ok += 1
                continue
            if purify:
                purify_map[int(gp['gt_label'])] = int(k)
            born_dims[int(k)] = {'parent': parent, 'slot': m_star, 'epoch': int(epoch),
                                 'born_round': int(round_idx), 'low_z_streak': 0,
                                 'size': len(uq_list)}
            # để cửa novel (k-means) coi dim k là đã có chủ (no-remap guard)
            if getattr(args, '_novel_dim_members', None) is not None:
                args._novel_dim_members[int(k)] = set(uq_list)
            # khởi tạo thống kê bank huấn luyện: thừa hưởng cha trừ slot lệch
            if part_bank is not None and hasattr(part_bank, 'init_child'):
                r_child = rU[gi].to(part_bank.S.device)
                part_bank.init_child(int(k), int(parent), int(m_star), r_child)
            gp['dim'] = int(k)
            keep[gp['from_group']].setdefault('dims', []).append(int(k))
            if gtU is not None:
                gg = gtU[gi]
                vals, cnts = torch.unique(gg, return_counts=True)
                maj = int(vals[cnts.argmax()])
                pur = float(cnts.max()) / len(gg)
                gp['gt_majority'] = maj
                gp['gt_purity'] = pur
                gp['gt_majority_is_novel'] = maj >= NL
                n_purity_ok += int(pur >= 0.7)
        rec['birth'] = {
            'n_groups': len(groups),
            'n_keep': int(sum(1 for gp in groups if gp['keep'])),
            'n_born': int(sum(1 for u_ in units if 'dim' in u_)),
            'n_born_samples': len(born),
            'reasons': _count([gp['reason'] for gp in groups]),
            'split_size': split_size, 'purify': bool(purify),
            'groups': [{k_: (v_ if not isinstance(v_, set) else len(v_)) for k_, v_ in gp.items()
                        if k_ not in ('idx',)} for gp in groups],
            'units': [{k_: v_ for k_, v_ in u_.items() if k_ not in ('idx',)} for u_ in units],
        }
        log.info(f"[SPARE-BIRTH] vetoed={len(vidx)} groups={len(groups)} keep={rec['birth']['n_keep']} "
                 f"born={rec['birth']['n_born']} ({len(born)} samples) | reasons {rec['birth']['reasons']}")
        for gp in groups:
            log.info(f"  group parent={gp['parent']:>3} slot={gp['slot']} n={gp['size']:3d} "
                     f"coh={gp['coherence']:.2f} d_lab={gp['d_lab']:.3f} d_grp={gp['d_grp']:.3f} "
                     f"z_center={gp['z_center']:.2f} "
                     f"persist={gp['persistent']} -> {gp['reason']}"
                     + (f" split={gp['split_sizes']}" if 'split_sizes' in gp else '')
                     + (f" dims={gp['dims']}" if 'dims' in gp else ''))
        for u_ in units:
            if 'dim' not in u_:
                continue
            extra = ''
            if 'gt_purity' in u_:
                extra = (f" | GT majority={u_['gt_majority']} "
                         f"({'novel' if u_['gt_majority_is_novel'] else 'KNOWN'}) purity={u_['gt_purity']:.2f}")
            log.info(f"  born dim={u_['dim']}{' (reused)' if u_.get('reused_dim') else ''} parent={u_['parent']:>3} "
                     f"slot={u_['slot']} n={u_['size']:3d}" + extra)
        if gtU is not None and rec['birth']['n_born']:
            log.info(f"[SPARE-BIRTH-GT] born groups with purity>=0.7: {n_purity_ok}/{rec['birth']['n_born']}")
    return selected + born, newly_used, rec


def _fmt_dict(d):
    return '{' + ', '.join(f'{k}: {v:.2f}' for k, v in d.items()) + '}'


def _count(xs):
    out = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def relabel_dataset_class(dataset, old_label, new_label):
    """Đổi nhãn old_label -> new_label trong dataset lồng nhau (CombinedLabeledDataset / ReloadPseudoDataset)."""
    if dataset is None:
        return 0
    changed = 0
    for attr in ('ds1', 'ds2'):
        sub = getattr(dataset, attr, None)
        if sub is not None:
            changed += relabel_dataset_class(sub, old_label, new_label)
    for sub in getattr(dataset, 'datasets', None) or ():
        changed += relabel_dataset_class(sub, old_label, new_label)
    labels = getattr(dataset, 'labels', None)
    targets = getattr(dataset, 'targets', None)
    if isinstance(labels, list):
        for i, v in enumerate(labels):
            if int(v) == int(old_label):
                labels[i] = int(new_label)
                changed += 1
    if isinstance(targets, list) and targets is not labels:
        for i, v in enumerate(targets):
            if int(v) == int(old_label):
                targets[i] = int(new_label)
                if not isinstance(labels, list):
                    changed += 1
    return changed


@torch.no_grad()
def merge_collapsed_born_dims(part_bank, args, round_idx, train_loader=None,
                              labeled_class_counts=None, pseudo_added_per_class=None):
    """Luật gộp lớp sinh ra: nếu Z_{k, m*} < 0.5 qua 2 vòng liên tiếp thì gộp k về cha."""
    if not getattr(args, 'spare_birth', False) or part_bank is None:
        return []
    if getattr(args, 'oracle_reroute', 'off') == 'purify':
        return []   # thí nghiệm gom nhóm hoàn hảo: không gộp lớp đã sinh
    if getattr(part_bank, 'weight_mode', 'gate') != 'ownership':
        return []
    born_dims = getattr(args, '_spare_born_dims', None)
    if not born_dims:
        return []

    log = getattr(args, 'logger', None)
    promoted = getattr(args, '_promoted_labels', None)
    novel_members = getattr(args, '_novel_dim_members', None)
    lab_ds = getattr(getattr(train_loader, 'dataset', None), 'labelled_dataset', None)
    merged = []

    for k in sorted(list(born_dims)):
        info = born_dims[k]
        if int(info.get('born_round', -1)) >= int(round_idx):
            continue
        if not (0 <= int(k) < part_bank.num_classes):
            continue
        if float(part_bank.own_has[int(k)]) <= 0.5:
            continue
        m_star = int(info.get('slot', 0))
        if not (0 <= m_star < part_bank.num_slots):
            continue

        z_km = float(part_bank.own_Z[int(k), m_star])
        info['last_z'] = z_km
        if z_km < 0.5:
            info['low_z_streak'] = int(info.get('low_z_streak', 0)) + 1
        else:
            info['low_z_streak'] = 0
            continue

        if info['low_z_streak'] < 2:
            continue

        parent = int(info['parent'])
        reassigned = relabel_dataset_class(lab_ds, k, parent)
        if promoted is not None:
            for uq, lbl in list(promoted.items()):
                if int(lbl) == int(k):
                    promoted[uq] = parent
        if labeled_class_counts is not None and k in labeled_class_counts:
            cnt_k = labeled_class_counts.pop(k)
            labeled_class_counts[parent] = labeled_class_counts.get(parent, 0) + cnt_k
        if pseudo_added_per_class is not None and k in pseudo_added_per_class:
            cnt_p = pseudo_added_per_class.pop(k)
            pseudo_added_per_class[parent] = pseudo_added_per_class.get(parent, 0) + cnt_p
        if hasattr(part_bank, 'merge_child'):
            part_bank.merge_child(int(k), parent)
        born_dims.pop(k, None)
        if novel_members is not None:
            novel_members.pop(int(k), None)

        rec = {'dim': int(k), 'parent': parent, 'slot': m_star,
               'z': z_km, 'streak': int(info['low_z_streak']),
               'reassigned': int(reassigned), 'round': int(round_idx)}
        merged.append(rec)
        if log is not None:
            log.info(f"[SPARE-MERGE] round {round_idx}: dim {k} -> parent {parent} "
                     f"(slot {m_star}, Z={z_km:.3f} < 0.5 for {rec['streak']} rounds, "
                     f"reassigned={reassigned})")

    if merged:
        if labeled_class_counts is not None:
            part_bank.set_class_counts(labeled_class_counts)
        part_bank.refresh_ownership()
        hist = getattr(args, '_spare_merged_dims', None)
        if hist is None:
            hist = []
            args._spare_merged_dims = hist
        hist.extend(merged)
    return merged
