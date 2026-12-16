"""Plug-and-Play Pillar 1 (EB-Ward) + Pillar 2 (HierarchicalEBProtoLoss) for GCD hosts.

Self-contained module (drop-in compatible with BaCon, SimGCD, Alo_SelEx) operating
purely on L2-normalized CLS features. All design choices are locked by offline
verifications Verif 1/1b, Verif 2a/2b, and OFF-1..OFF-6:
  - Pillar 1 (EB-Ward): smooth Empirical-Bayes Harmonic Ward with effective size
      n_eff(S) = (kappa * n_bar * n(S)) / (n(S) + kappa * n_bar), kappa=1.5, n_bar=N/C.
  - Pillar 2 (HierarchicalEBProtoLoss):
      (1) Over-complete M = r * C fine sub-prototypes (90-94% purity), multi-view
          consensus + 80%-core gated asymmetric dispersion compaction.
      (2) EB-Ward macro-groups used STRICTLY as a NEUTRAL False-Negative Mask
          (masks sibling sub-prototypes out of InfoNCE denominator; toggleable via
          use_fn_mask for controlled ablation).
      (3) Encroachment-Gated Known-Novel Boundary Repulsion (hinge outside
          encroach_gamma * r_kn from FIXED labeled Known anchors).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans


def _l2_norm_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def _autocast_cuda(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


# =============================================================================
# PILLAR 1: Fast Budget-Free Anchored EB-Ward / CapWard Merge (float32 + row-max)
# =============================================================================
def eb_ward_merge(
    xs: np.ndarray,
    num_classes: int,
    xl: np.ndarray | None = None,
    yl: np.ndarray | None = None,
    fine_labels: np.ndarray | None = None,
    overcluster_ratio: int = 2,
    mode: str = "eb_ward",
    kappa: float = 1.5,
    seed: int = 0,
    n_init_fine: int = 2,
) -> dict[str, np.ndarray]:
    """Over-cluster xs into r * C fine clusters and merge with Known anchors."""
    xs_n = _l2_norm_np(xs)
    N, D = xs_n.shape
    C = int(num_classes)
    if fine_labels is None:
        k_fine = min(N, int(overcluster_ratio) * C)
        raw_fine = KMeans(
            n_clusters=k_fine,
            random_state=int(seed),
            n_init=int(n_init_fine),
        ).fit_predict(xs_n)
    else:
        raw_fine = np.asarray(fine_labels, dtype=np.int64)
    fine = np.unique(raw_fine, return_inverse=True)[1].reshape(-1).astype(np.int64)
    m = int(fine.max()) + 1

    anchored = xl is not None and yl is not None and len(yl) > 0
    a_classes = np.unique(yl) if anchored else np.zeros(0, dtype=np.int64)
    K = len(a_classes)
    n_nodes = m + K
    n_bar = np.float32(N / float(C))

    cnt = np.zeros(n_nodes, dtype=np.float32)
    tot = np.zeros((n_nodes, D), dtype=np.float32)
    np.add.at(cnt, fine, 1.0)
    np.add.at(tot, fine, xs_n)

    fine_counts = cnt[:m].copy()
    fine_centroids = _l2_norm_np(tot[:m].copy())

    if anchored:
        xl_n = _l2_norm_np(xl)
        a_idx = {int(c): m + j for j, c in enumerate(a_classes)}
        lab_node = np.asarray([a_idx[int(c)] for c in yl], dtype=np.int64)
        np.add.at(cnt, lab_node, 1.0)
        np.add.at(tot, lab_node, xl_n)

    def _neff(c_arr: np.ndarray) -> np.ndarray:
        if mode == "eb_ward":
            s = np.float32(kappa) * n_bar
            return s * (c_arr / (c_arr + s))
        if mode == "cap_ward":
            return np.minimum(c_arr, n_bar)
        if mode == "exp_ward":
            return n_bar * (
                np.float32(1.0) - np.exp(-c_arr / np.maximum(n_bar, np.float32(1e-6)))
            )
        if mode == "ward":
            return c_arr
        raise ValueError(f"Unknown merge mode: {mode}")

    is_anchor = np.zeros(n_nodes, dtype=bool)
    is_anchor[m:] = True
    alive = cnt > 0
    allowed = (
        alive[:, None]
        & alive[None, :]
        & ~(is_anchor[:, None] & is_anchor[None, :])
    )
    np.fill_diagonal(allowed, False)

    safe = np.maximum(cnt, np.float32(1.0))
    mean = tot / safe[:, None]
    sq = np.sum(mean * mean, axis=1)
    d2 = np.maximum(
        np.float32(0.0),
        sq[:, None] + sq[None, :] - np.float32(2.0) * (mean @ mean.T),
    )
    neff = _neff(cnt)
    w = (neff[:, None] * neff[None, :]) / np.maximum(
        neff[:, None] + neff[None, :], np.float32(1e-12)
    )
    s_raw = np.where(allowed, -w * d2, np.float32(-np.inf))

    row_argmax = np.argmax(s_raw, axis=1)
    row_max = s_raw[np.arange(n_nodes), row_argmax]

    parent = np.arange(n_nodes, dtype=np.int64)
    groups = int(alive.sum())

    while groups > C:
        a = int(np.argmax(row_max))
        if not np.isfinite(row_max[a]):
            break
        b = int(row_argmax[a])
        if is_anchor[b] or (not is_anchor[a] and cnt[b] > cnt[a]):
            a, b = b, a
        cnt[a] += cnt[b]
        tot[a] += tot[b]
        parent[b] = a
        alive[b] = False
        allowed[b, :] = False
        allowed[:, b] = False
        s_raw[b, :] = -np.inf
        s_raw[:, b] = -np.inf
        row_max[b] = -np.inf
        safe[a] = max(cnt[a], np.float32(1.0))
        mean[a] = tot[a] / safe[a]
        sq[a] = float(mean[a] @ mean[a])
        d2_a = np.maximum(
            np.float32(0.0),
            sq[a] + sq - np.float32(2.0) * (mean @ mean[a]),
        )
        neff[a] = _neff(cnt[a : a + 1])[0]
        w_a = (neff[a] * neff) / np.maximum(neff[a] + neff, np.float32(1e-12))
        rs = np.where(allowed[a, :], -w_a * d2_a, np.float32(-np.inf))
        s_raw[a, :] = rs
        s_raw[:, a] = rs

        row_argmax[a] = int(np.argmax(rs))
        row_max[a] = rs[row_argmax[a]]
        improved = rs > row_max
        row_max[improved] = rs[improved]
        row_argmax[improved] = a
        stale = alive & ((row_argmax == b) | ((row_argmax == a) & (~improved)))
        if stale.any():
            idx_s = np.where(stale)[0]
            ra = np.argmax(s_raw[idx_s], axis=1)
            row_argmax[idx_s] = ra
            row_max[idx_s] = s_raw[idx_s, ra]
        groups -= 1

    def _root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    roots = np.asarray([_root(i) for i in range(n_nodes)], dtype=np.int64)
    r_rows = roots[fine]
    _, pred = np.unique(r_rows, return_inverse=True)
    alive_roots = sorted(int(u) for u in np.unique(roots[alive]))
    r2m = {u: idx for idx, u in enumerate(alive_roots)}
    fine_to_macro = np.asarray([r2m[int(roots[i])] for i in range(m)], dtype=np.int64)
    macro_centroids = _l2_norm_np(np.stack([tot[u] for u in alive_roots], axis=0))

    return {
        "pred": pred.astype(np.int64),
        "fine": fine,
        "fine_to_macro": fine_to_macro,
        "fine_centroids": fine_centroids,
        "fine_counts": fine_counts,
        "fine_in_anchor": is_anchor[roots[:m]],
        "in_anchor": is_anchor[r_rows],
        "macro_centroids": macro_centroids,
    }


# =============================================================================
# PILLAR 2: Hierarchical Over-Complete Sub-Prototypes & EB Geometric Tail Loss
# =============================================================================
class HierarchicalEBProtoLoss(nn.Module):
    """Plug-and-play training regularizer operating on L2-normalized CLS features.

    All computations run in float32 (AMP-safe) and refresh_bank preserves global
    torch/numpy/random RNG states so --paired-rng trajectories remain exact.
    """

    def __init__(
        self,
        num_classes: int,
        overcluster_ratio: int = 2,
        temp: float = 0.1,
        eb_m0: float = 5.0,
        core_quantile: float = 0.2,
        w_subproto: float = 0.25,
        w_repel: float = 0.10,
        encroach_gamma: float = 1.15,
        use_fn_mask: bool = True,
        merge_mode: str = "eb_ward",
        kappa: float = 1.5,
        n_init_fine: int = 2,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.overcluster_ratio = int(overcluster_ratio)
        self.temp = float(temp)
        self.eb_m0 = float(eb_m0)
        self.core_quantile = float(core_quantile)
        self.w_subproto = float(w_subproto)
        self.w_repel = float(w_repel)
        self.encroach_gamma = float(encroach_gamma)
        self.use_fn_mask = bool(use_fn_mask)
        self.merge_mode = str(merge_mode)
        self.kappa = float(kappa)
        self.n_init_fine = int(n_init_fine)

        self._ready = False
        self.register_buffer("sub_protos", torch.empty(0))
        self.register_buffer("same_macro_mask", torch.empty(0))
        self.register_buffer("sub_comp_weight", torch.empty(0))
        self.register_buffer("sub_core_cos_th", torch.empty(0))
        self.register_buffer("sub_is_novel", torch.empty(0))
        self.register_buffer("kn_anchors", torch.empty(0))
        self.register_buffer("kn_radii", torch.empty(0))
        self.register_buffer("sub_near_kn", torch.empty(0))
        self.register_buffer("sub_encroach", torch.empty(0))

    @property
    def is_ready(self) -> bool:
        return self._ready

    @torch.no_grad()
    def refresh_bank(
        self,
        xu: np.ndarray,
        xl: np.ndarray,
        yl: np.ndarray,
        device: torch.device,
        seed: int = 0,
    ) -> dict[str, float]:
        """Refresh sub-prototypes + EB-Ward macro-graph + EB spreads without disturbing global RNG."""
        _py_state = random.getstate()
        _np_state = np.random.get_state()
        _th_state = torch.get_rng_state()
        _cu_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            return self._refresh_bank_impl(xu, xl, yl, device=device, seed=seed)
        finally:
            random.setstate(_py_state)
            np.random.set_state(_np_state)
            torch.set_rng_state(_th_state)
            if _cu_state is not None:
                torch.cuda.set_rng_state_all(_cu_state)

    def _refresh_bank_impl(
        self,
        xu: np.ndarray,
        xl: np.ndarray,
        yl: np.ndarray,
        device: torch.device,
        seed: int = 0,
    ) -> dict[str, float]:
        xu_n = _l2_norm_np(xu)
        xl_n = _l2_norm_np(xl)
        yl = np.asarray(yl, dtype=np.int64)
        a_cls = np.unique(yl)
        K = len(a_cls)
        D = xl_n.shape[1]

        # 1. Fixed Known anchor centroids & Empirical-Bayes shrunk spreads/radii (from D_L ONLY)
        mu_kn = np.zeros((K, D), dtype=np.float32)
        kn_cnt = np.zeros(K, dtype=np.float32)
        kn_sp_raw = np.zeros(K, dtype=np.float32)
        kn_q90_raw = np.zeros(K, dtype=np.float32)
        for j, c in enumerate(a_cls):
            pts = xl_n[yl == c]
            kn_cnt[j] = float(len(pts))
            mu_kn[j] = _l2_norm_np(pts.sum(axis=0, keepdims=True))[0]
            dists = 1.0 - (pts @ mu_kn[j])
            kn_sp_raw[j] = float(np.mean(dists))
            kn_q90_raw[j] = float(np.quantile(dists, 0.90))
        valid_kn = kn_cnt >= 3
        med_kn_sp = (
            float(np.median(kn_sp_raw[valid_kn]))
            if valid_kn.any()
            else float(np.median(kn_sp_raw))
        )
        med_kn_q90 = (
            float(np.median(kn_q90_raw[valid_kn]))
            if valid_kn.any()
            else float(np.median(kn_q90_raw))
        )
        kn_radii = (kn_cnt * kn_q90_raw + self.eb_m0 * med_kn_q90) / (
            kn_cnt + self.eb_m0
        )
        kn_radii = np.maximum(kn_radii, 1.5 * med_kn_sp).astype(np.float32)

        # 2. Over-cluster D_U into M = r*C sub-prototypes & build EB-Ward macro-graph
        res = eb_ward_merge(
            xu_n,
            num_classes=self.num_classes,
            xl=xl_n,
            yl=yl,
            overcluster_ratio=self.overcluster_ratio,
            mode=self.merge_mode,
            kappa=self.kappa,
            seed=seed,
            n_init_fine=self.n_init_fine,
        )
        fine = res["fine"]
        m = len(res["fine_counts"])
        sub_p = res["fine_centroids"]
        sub_cnt = res["fine_counts"]
        f2m = res["fine_to_macro"]
        is_nov = ~res["fine_in_anchor"]

        # 3. Empirical-Bayes Shrinkage of sub-prototype spread & core cosine gate
        raw_sp = np.zeros(m, dtype=np.float32)
        core_th = np.zeros(m, dtype=np.float32)
        for i in range(m):
            sel = fine == i
            if sel.any():
                cos_i = xu_n[sel] @ sub_p[i]
                raw_sp[i] = float(np.mean(1.0 - cos_i))
                core_th[i] = float(np.quantile(cos_i, self.core_quantile))
        nov_valid = is_nov & (sub_cnt >= 3)
        med_nov_sp = (
            float(np.median(raw_sp[nov_valid]))
            if nov_valid.any()
            else med_kn_sp * 1.3
        )
        sigma_hat = (sub_cnt * raw_sp + self.eb_m0 * med_nov_sp) / (
            sub_cnt + self.eb_m0
        )

        excess = np.maximum(0.0, (sigma_hat - med_kn_sp) / max(med_kn_sp, 1e-4))
        comp_w = np.where(
            is_nov,
            np.clip(1.0 + excess, 1.0, 2.5),
            np.clip(0.5 + 0.5 * excess, 0.5, 1.5),
        ).astype(np.float32)

        # 4. Encroachment gate: ONLY repel Novel sub-prototypes inside gamma * kn_radii
        sims_kn = sub_p @ mu_kn.T
        near_kn = np.argmax(sims_kn, axis=1).astype(np.int64)
        dist_kn = 1.0 - sims_kn[np.arange(m), near_kn]
        encroach = is_nov & (dist_kn <= self.encroach_gamma * kn_radii[near_kn])

        # 5. Neutral False-Negative Mask: same EB-Ward macro-group, different sub-prototype
        same_macro = f2m[:, None] == f2m[None, :]
        np.fill_diagonal(same_macro, False)

        self.sub_protos = torch.from_numpy(sub_p).to(device=device, dtype=torch.float32)
        self.same_macro_mask = torch.from_numpy(same_macro).to(device=device, dtype=torch.bool)
        self.sub_comp_weight = torch.from_numpy(comp_w).to(device=device, dtype=torch.float32)
        self.sub_core_cos_th = torch.from_numpy(core_th).to(device=device, dtype=torch.float32)
        self.sub_is_novel = torch.from_numpy(is_nov).to(device=device, dtype=torch.bool)
        self.kn_anchors = torch.from_numpy(mu_kn).to(device=device, dtype=torch.float32)
        self.kn_radii = torch.from_numpy(kn_radii).to(device=device, dtype=torch.float32)
        self.sub_near_kn = torch.from_numpy(near_kn).to(device=device, dtype=torch.long)
        self.sub_encroach = torch.from_numpy(encroach).to(device=device, dtype=torch.bool)
        self._ready = True

        return {
            "n_sub": float(m),
            "n_novel_sub": float(is_nov.sum()),
            "n_encroach_sub": float(encroach.sum()),
            "n_macro_siblings": float(same_macro.sum() // 2),
            "med_kn_sp": med_kn_sp,
            "med_nov_sp": med_nov_sp,
            "spread_ratio": med_nov_sp / max(med_kn_sp, 1e-6),
        }

    def forward(
        self,
        z_v1: torch.Tensor,
        z_v2: torch.Tensor,
        labeled_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute Pillar 2 loss on unlabeled samples (always in float32)."""
        zero = z_v1.float().sum() * 0.0
        if not self._ready:
            return {
                "total": zero,
                "subproto": zero,
                "repel": zero,
                "agree_frac": zero,
                "enc_frac": zero,
            }

        unl = ~labeled_mask.bool()
        if not unl.any():
            return {
                "total": zero,
                "subproto": zero,
                "repel": zero,
                "agree_frac": zero,
                "enc_frac": zero,
            }

        z1 = F.normalize(z_v1[unl].float(), dim=-1)
        z2 = F.normalize(z_v2[unl].float(), dim=-1)

        with torch.no_grad():
            s1 = z1 @ self.sub_protos.T
            s2 = z2 @ self.sub_protos.T
            c1, m1 = s1.max(dim=-1)
            c2, m2 = s2.max(dim=-1)
            mean_c = 0.5 * (c1 + c2)
            # Augmentation-invariant multi-view consensus + top-(1-q) core gate:
            # avoids clean-vs-augmented cosine shift rejecting heavy crops while
            # strictly keeping both views in the same fine sub-prototype.
            same_sub = (m1 == m2) & (mean_c >= 0.3)
            if same_sub.sum() >= 5 and self.core_quantile > 0.0:
                q_th = torch.quantile(mean_c[same_sub], self.core_quantile)
                agree = same_sub & (mean_c >= q_th)
            else:
                agree = same_sub
            agree_frac = agree.float().mean()

        if not agree.any():
            return {
                "total": zero,
                "subproto": zero,
                "repel": zero,
                "agree_frac": agree_frac,
                "enc_frac": zero,
            }

        idx = agree
        target_m = m1[idx]
        w_sample = self.sub_comp_weight[target_m]
        fn_mask = self.same_macro_mask[target_m]

        # 1. Core-Gated Sub-Prototype Compaction (+ optional Neutral Macro FN-Mask)
        loss_sp = zero
        if self.w_subproto > 0.0:
            for z_view in (z1[idx], z2[idx]):
                logits = (z_view @ self.sub_protos.T) / self.temp
                if self.use_fn_mask:
                    logits = logits.masked_fill(fn_mask, -1e4)
                ce = F.cross_entropy(logits, target_m, reduction="none")
                loss_sp = loss_sp + 0.5 * (ce * w_sample).mean()

        # 2. Encroachment-Gated Known-Novel Boundary Repulsion
        enc = self.sub_encroach[target_m]
        enc_frac = enc.float().mean().detach()
        if enc.any() and self.w_repel > 0.0:
            kn_id = self.sub_near_kn[target_m[enc]]
            kn_vec = self.kn_anchors[kn_id]
            margin_cos = (1.0 - self.encroach_gamma * self.kn_radii[kn_id]).clamp(
                0.0, 0.95
            )
            loss_rep = zero
            for z_view in (z1[idx][enc], z2[idx][enc]):
                cos_kn = (z_view * kn_vec).sum(dim=-1)
                loss_rep = loss_rep + 0.5 * F.relu(cos_kn - margin_cos).pow(2).mean()
        else:
            loss_rep = zero

        total = self.w_subproto * loss_sp + self.w_repel * loss_rep
        return {
            "total": total,
            "subproto": loss_sp,
            "repel": loss_rep,
            "agree_frac": agree_frac,
            "enc_frac": enc_frac,
        }


# =============================================================================
# Host Extraction + Final Pillar 1 Evaluation & 10-NN Purity Helpers
# =============================================================================
@torch.no_grad()
def extract_loader_cls_features(
    model: Any,
    loader: Any,
    baseline: Any,
    device: torch.device,
    *,
    use_fp16: bool = False,
) -> dict[str, np.ndarray]:
    """Extract L2-normalized CL (and CE) CLS features from any eval/dist loader."""
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    cl_list: list[np.ndarray] = []
    ce_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    lab_list: list[np.ndarray] = []
    sid_list: list[np.ndarray] = []
    try:
        with _autocast_cuda(use_fp16 and device.type == "cuda"):
            for batch in loader:
                if hasattr(batch, "images") and hasattr(batch, "known_targets"):
                    images = batch.images
                    targets = batch.known_targets
                    sids = getattr(batch, "sample_ids", None)
                    lab = getattr(batch, "labeled_mask", None)
                elif isinstance(batch, (list, tuple)):
                    images, targets = batch[0], batch[1]
                    sids = batch[2] if len(batch) >= 3 else None
                    lab = batch[3] if len(batch) >= 4 else None
                else:
                    raise TypeError(f"Unsupported batch type: {type(batch)}")
                out = baseline.forward_eval(model, images.to(device, non_blocking=True))
                cl_b = out.branches.get("contrastive") or out.branches.get("student")
                ce_b = out.branches.get("classification") or out.branches.get("student")
                if cl_b is None or cl_b.global_features is None:
                    raise RuntimeError("Baseline forward_eval did not expose global_features")
                cl_f = F.normalize(cl_b.global_features.float(), dim=-1).cpu().numpy()
                cl_list.append(cl_f.astype(np.float32))
                if ce_b is not None and ce_b.global_features is not None:
                    ce_f = F.normalize(ce_b.global_features.float(), dim=-1).cpu().numpy()
                    ce_list.append(ce_f.astype(np.float32))
                y_np = targets.detach().cpu().numpy().astype(np.int64) if hasattr(targets, "detach") else np.asarray(targets, dtype=np.int64)
                y_list.append(y_np)
                if lab is not None:
                    lab_np = lab.detach().cpu().numpy().astype(bool) if hasattr(lab, "detach") else np.asarray(lab, dtype=bool)
                else:
                    lab_np = np.ones_like(y_np, dtype=bool)
                lab_list.append(lab_np)
                if sids is not None:
                    sid_np = sids.detach().cpu().numpy().astype(np.int64) if hasattr(sids, "detach") else np.asarray(sids, dtype=np.int64)
                else:
                    sid_np = np.arange(len(y_np), dtype=np.int64)
                sid_list.append(sid_np)
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    res: dict[str, np.ndarray] = {
        "cl": np.concatenate(cl_list, axis=0),
        "y": np.concatenate(y_list, axis=0),
        "labeled": np.concatenate(lab_list, axis=0),
        "sid": np.concatenate(sid_list, axis=0),
    }
    if ce_list:
        res["ce"] = np.concatenate(ce_list, axis=0)
    return res


def knn_purity(
    feats: np.ndarray,
    targets: np.ndarray,
    known_class_count: int,
    k: int = 10,
) -> dict[str, float]:
    """Leave-one-out cosine k-NN purity (%) on All / Old / New."""
    x = _l2_norm_np(feats)
    y = np.asarray(targets, dtype=np.int64)
    n = len(y)
    k_eff = min(int(k), max(1, n - 1))
    # Chunked matmul keeps RAM small even on large datasets
    hits = np.zeros(n, dtype=np.float32)
    chunk = 1024
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        sim = x[start:end] @ x.T
        for i in range(end - start):
            sim[i, start + i] = -np.inf
        topk = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        hits[start:end] = (y[topk] == y[start:end, None]).mean(axis=1)
    kn = y < int(known_class_count)
    return {
        "all": round(float(100.0 * hits.mean()), 2),
        "old": round(float(100.0 * hits[kn].mean()), 2) if kn.any() else 0.0,
        "new": round(float(100.0 * hits[~kn].mean()), 2) if (~kn).any() else 0.0,
    }


def evaluate_eb_ward_final(
    model: Any,
    dataset: Any,
    baseline: Any,
    device: torch.device,
    known_class_count: int,
    class_counts: Any | None,
    *,
    use_fp16: bool = False,
    seeds: tuple[int, ...] = (0, 1, 2),
    overcluster_ratio: int = 2,
    kappa: float = 1.5,
    dump_dir: Path | None = None,
    file_prefix: str = "",
) -> dict[str, Any]:
    """Final Pillar 1 (EB-Ward) evaluation + 10-NN purity on Test & D_U + optional .npz dumps."""
    from prototail_gcd.evaluation.clustering import clustering_metrics

    dist_loader = dataset.evaluation_loaders.get("distribution")
    test_loader = dataset.evaluation_loaders.get("test")
    du_loader = dataset.evaluation_loaders.get("unlabeled_train")
    if dist_loader is None or test_loader is None or du_loader is None:
        return {}

    dist_d = extract_loader_cls_features(model, dist_loader, baseline, device, use_fp16=use_fp16)
    test_d = extract_loader_cls_features(model, test_loader, baseline, device, use_fp16=use_fp16)
    du_d = extract_loader_cls_features(model, du_loader, baseline, device, use_fp16=use_fp16)

    lab = dist_d["labeled"].astype(bool)
    xl = dist_d["cl"][lab]
    yl = dist_d["y"][lab].astype(np.int64)
    num_classes = int(dataset.num_classes)
    counts_arr = np.asarray(class_counts, dtype=np.int64) if class_counts is not None else None

    if dump_dir is not None:
        dump_dir = Path(dump_dir)
        dump_dir.mkdir(parents=True, exist_ok=True)
        pfx = f"{file_prefix}." if file_prefix else ""
        for fname, payload in (
            (f"{pfx}eb_dist.npz", dist_d),
            (f"{pfx}eb_du.npz", du_d),
            (f"{pfx}eb_test.npz", test_d),
        ):
            np.savez_compressed(
                dump_dir / fname,
                cl=payload["cl"].astype(np.float16),
                ce=payload.get("ce", payload["cl"]).astype(np.float16),
                y=payload["y"].astype(np.int64),
                labeled=payload["labeled"].astype(bool),
                sid=payload["sid"].astype(np.int64),
                num_known=np.int64(known_class_count),
                class_counts=counts_arr if counts_arr is not None else np.zeros(num_classes, dtype=np.int64),
            )

    summary: dict[str, Any] = {
        "overcluster_ratio": int(overcluster_ratio),
        "kappa": float(kappa),
        "seeds": list(seeds),
        "splits": {},
    }
    for split_name, payload in (("test", test_d), ("du", du_d)):
        x = payload["cl"]
        y = payload["y"]
        kn = y < int(known_class_count)
        pur10 = knn_purity(x, y, known_class_count, k=10)
        per_seed = []
        leaks = []
        for s in seeds:
            out = eb_ward_merge(
                x,
                num_classes=num_classes,
                xl=xl,
                yl=yl,
                overcluster_ratio=overcluster_ratio,
                mode="eb_ward",
                kappa=kappa,
                seed=int(s),
                n_init_fine=3,
            )
            m = clustering_metrics(
                y,
                out["pred"],
                known_class_count,
                class_counts=counts_arr,
                accuracy_scale=100.0,
                empty_group_value=-1.0,
            )
            per_seed.append(m)
            leaks.append(100.0 * float(out["in_anchor"][~kn].mean()) if (~kn).any() else 0.0)
        keys = ("all_acc", "known_acc", "novel_acc", "h_score", "k_many", "k_med", "k_few", "u_many", "u_med", "u_few")
        agg = {}
        for k_name in keys:
            vals = [float(r[k_name]) for r in per_seed if r.get(k_name) is not None and float(r[k_name]) >= 0]
            if vals:
                agg[k_name] = round(float(np.mean(vals)), 2)
                if k_name in ("all_acc", "known_acc", "novel_acc"):
                    agg[f"{k_name}_std"] = round(float(np.std(vals)), 2)
        agg["leak_pct"] = round(float(np.mean(leaks)), 2)
        agg["knn10_purity"] = pur10
        summary["splits"][split_name] = agg
        print(
            f"[EB-WARD FINAL] {split_name.upper():<4} | "
            f"All={agg['all_acc']:.2f}±{agg.get('all_acc_std', 0.0):.2f} "
            f"Old={agg['known_acc']:.2f} New={agg['novel_acc']:.2f} "
            f"uFew={agg.get('u_few', -1.0):.2f} Leak={agg['leak_pct']:.1f}% | "
            f"10-NN Purity All={pur10['all']:.2f} Old={pur10['old']:.2f} New={pur10['new']:.2f}",
            flush=True,
        )
    return summary
