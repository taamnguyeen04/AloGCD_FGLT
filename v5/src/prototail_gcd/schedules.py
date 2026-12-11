"""Unified schedule registry (s1..s6), prototype sync, 2-tier Unbalanced OT, and rich stdout/JSONL auditing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score


@dataclass(frozen=True)
class ScheduleSpec:
    name: str
    short_id: str
    description: str
    proto_known_init_ep0: bool
    proto_known_refresh_epoch: int | None
    proto_known_early_momentum: float
    proto_known_momentum: float
    proto_novel_mode: str  # "none", "d2_only", "joint_ot"
    d1_mode: str  # "off", "late_guarded", "interleaved_guarded", "early_standard"
    d1_epochs: tuple[int, ...]
    d1_min_confidence: float
    d1_labeled_ratio_cap: float
    d2_mode: str  # "off", "relaxed"
    d2_epochs: tuple[int, ...]
    inline_pseudo_mode: str  # "legacy", "after_d2_novel_only", "joint_ot"
    ot_start_epoch: int
    ot_prior_interval: int
    stop_promote_epoch: int


SCHEDULES: dict[str, ScheduleSpec] = {
    "s1_d2_proto": ScheduleSpec(
        name="s1_d2_proto",
        short_id="s1",
        description="#1: Proto known (ep 1) -> D2 (ep 21..101) -> Proto novel (from D2 only) -> Inline novel-CE (after D2), NO D1",
        proto_known_init_ep0=True,
        proto_known_refresh_epoch=10,
        proto_known_early_momentum=0.90,
        proto_known_momentum=0.99,
        proto_novel_mode="d2_only",
        d1_mode="off",
        d1_epochs=(),
        d1_min_confidence=0.85,
        d1_labeled_ratio_cap=0.8,
        d2_mode="relaxed",
        d2_epochs=(20, 30, 40, 50, 60, 70, 80, 90, 100),
        inline_pseudo_mode="after_d2_novel_only",
        ot_start_epoch=9999,
        ot_prior_interval=5,
        stop_promote_epoch=100,
    ),
    "s2_d2_proto_d1": ScheduleSpec(
        name="s2_d2_proto_d1",
        short_id="s2",
        description="#2: Proto known -> D2 (ep 21..101) -> Proto novel (D2) -> Guarded D1 late (ep 51..101)",
        proto_known_init_ep0=True,
        proto_known_refresh_epoch=10,
        proto_known_early_momentum=0.90,
        proto_known_momentum=0.99,
        proto_novel_mode="d2_only",
        d1_mode="late_guarded",
        d1_epochs=(50, 60, 70, 80, 90, 100),
        d1_min_confidence=0.85,
        d1_labeled_ratio_cap=0.8,
        d2_mode="relaxed",
        d2_epochs=(20, 30, 40, 50, 60, 70, 80, 90, 100),
        inline_pseudo_mode="after_d2_novel_only",
        ot_start_epoch=9999,
        ot_prior_interval=5,
        stop_promote_epoch=100,
    ),
    "s3_em_alt": ScheduleSpec(
        name="s3_em_alt",
        short_id="s3",
        description="#3: Interleaved EM: [D2 (21,31..101) -> Proto novel -> Guarded D1 (26,36..96)]",
        proto_known_init_ep0=True,
        proto_known_refresh_epoch=10,
        proto_known_early_momentum=0.90,
        proto_known_momentum=0.99,
        proto_novel_mode="d2_only",
        d1_mode="interleaved_guarded",
        d1_epochs=(25, 35, 45, 55, 65, 75, 85, 95),
        d1_min_confidence=0.85,
        d1_labeled_ratio_cap=0.8,
        d2_mode="relaxed",
        d2_epochs=(20, 30, 40, 50, 60, 70, 80, 90, 100),
        inline_pseudo_mode="after_d2_novel_only",
        ot_start_epoch=9999,
        ot_prior_interval=5,
        stop_promote_epoch=100,
    ),
    "s4_d1_first": ScheduleSpec(
        name="s4_d1_first",
        short_id="s4",
        description="#4: Proto known -> Early D1 (ep 21..101) -> Late D2 (ep 41..101) -> Proto novel (from D2)",
        proto_known_init_ep0=True,
        proto_known_refresh_epoch=10,
        proto_known_early_momentum=0.90,
        proto_known_momentum=0.99,
        proto_novel_mode="d2_only",
        d1_mode="early_standard",
        d1_epochs=(20, 30, 40, 50, 60, 70, 80, 90, 100),
        d1_min_confidence=0.0,
        d1_labeled_ratio_cap=10.0,
        d2_mode="relaxed",
        d2_epochs=(40, 50, 60, 70, 80, 90, 100),
        inline_pseudo_mode="after_d2_novel_only",
        ot_start_epoch=9999,
        ot_prior_interval=5,
        stop_promote_epoch=100,
    ),
    "s5_d2_no_proto": ScheduleSpec(
        name="s5_d2_no_proto",
        short_id="s5",
        description="#5: Proto known (ep 1) -> D2 (ep 21..101) -> Inline novel-CE (after D2), NO Proto novel, NO D1",
        proto_known_init_ep0=True,
        proto_known_refresh_epoch=10,
        proto_known_early_momentum=0.90,
        proto_known_momentum=0.99,
        proto_novel_mode="none",
        d1_mode="off",
        d1_epochs=(),
        d1_min_confidence=0.85,
        d1_labeled_ratio_cap=0.8,
        d2_mode="relaxed",
        d2_epochs=(20, 30, 40, 50, 60, 70, 80, 90, 100),
        inline_pseudo_mode="after_d2_novel_only",
        ot_start_epoch=9999,
        ot_prior_interval=5,
        stop_promote_epoch=100,
    ),
    "s6_joint_ot": ScheduleSpec(
        name="s6_joint_ot",
        short_id="s6",
        description="#6: Joint 2-Tier Unbalanced Sinkhorn OT (ideal.md §14.3): Proto known + Joint OT soft Q (ep 11+) + Soft-OT Proto novel, NO D1/D2",
        proto_known_init_ep0=True,
        proto_known_refresh_epoch=10,
        proto_known_early_momentum=0.90,
        proto_known_momentum=0.99,
        proto_novel_mode="joint_ot",
        d1_mode="off",
        d1_epochs=(),
        d1_min_confidence=0.0,
        d1_labeled_ratio_cap=0.0,
        d2_mode="off",
        d2_epochs=(),
        inline_pseudo_mode="joint_ot",
        ot_start_epoch=10,
        ot_prior_interval=5,
        stop_promote_epoch=200,
    ),
}

SCHEDULE_ALIASES: dict[str, str] = {
    "none": "none",
    "legacy": "none",
    "s1": "s1_d2_proto",
    "1": "s1_d2_proto",
    "s1_d2_proto": "s1_d2_proto",
    "s2": "s2_d2_proto_d1",
    "2": "s2_d2_proto_d1",
    "s2_d2_proto_d1": "s2_d2_proto_d1",
    "s3": "s3_em_alt",
    "3": "s3_em_alt",
    "s3_em_alt": "s3_em_alt",
    "s4": "s4_d1_first",
    "4": "s4_d1_first",
    "s4_d1_first": "s4_d1_first",
    "s5": "s5_d2_no_proto",
    "5": "s5_d2_no_proto",
    "s5_d2_no_proto": "s5_d2_no_proto",
    "s6": "s6_joint_ot",
    "6": "s6_joint_ot",
    "s6_joint_ot": "s6_joint_ot",
}


def resolve_schedule(name: str | None) -> ScheduleSpec | None:
    if not name:
        return None
    key = SCHEDULE_ALIASES.get(name.strip().lower().replace("-", "_"))
    if key is None:
        raise ValueError(f"Unknown --schedule {name!r}. Valid: {sorted(SCHEDULES)}")
    if key == "none":
        return None
    return SCHEDULES[key]


def _unpack_dist_batch(batch: Any) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    if hasattr(batch, "known_targets"):
        images = batch.images if hasattr(batch, "images") else batch.views[0]
        targets = batch.known_targets.detach().cpu().numpy().astype(np.int64).reshape(-1)
        labeled = batch.labeled_mask.detach().cpu().numpy().astype(bool).reshape(-1)
        sids = batch.sample_ids.detach().cpu().numpy().astype(np.int64).reshape(-1)
    else:
        images = batch[0]
        targets = np.asarray(batch[1].detach().cpu().numpy() if torch.is_tensor(batch[1]) else batch[1], dtype=np.int64).reshape(-1)
        sids = np.asarray(batch[2].detach().cpu().numpy() if torch.is_tensor(batch[2]) else batch[2], dtype=np.int64).reshape(-1)
        labeled = np.asarray(batch[3].detach().cpu().numpy() if torch.is_tensor(batch[3]) else batch[3], dtype=bool).reshape(-1)
    if np.any(targets[~labeled] != -1):
        raise RuntimeError("Unlabeled GT leak in distribution loader")
    return images, targets, labeled, sids


@torch.no_grad()
def init_known_prototypes(
    model: Any,
    adapter: Any,
    method: Any,
    loader: Any,
    device: torch.device,
    n_known: int,
    *,
    tag: str = "ep0_init",
) -> int:
    """Seed known prototype rows [0..n_known-1] from mean part embeddings of originally labeled samples."""
    was_training = model.training
    model.eval()
    bank = method._components().prototypes
    sums = torch.zeros((n_known, bank.prototypes.shape[1], bank.prototypes.shape[2]), dtype=torch.float32, device=device)
    counts = torch.zeros(n_known, dtype=torch.long, device=device)
    try:
        for batch in loader:
            images, targets, labeled, _ = _unpack_dist_batch(batch)
            if not np.any(labeled):
                continue
            lab_idx = np.flatnonzero(labeled)
            lab_y = targets[lab_idx]
            if np.any((lab_y < 0) | (lab_y >= n_known)):
                raise ValueError("Labeled target out of [0, n_known) range")
            out = adapter.forward_eval(model, images[lab_idx].to(device, non_blocking=True))
            parts = method.augment_output(out).auxiliary["prototail"]["parts"].float()
            y_t = torch.as_tensor(lab_y, dtype=torch.long, device=device)
            for c in torch.unique(y_t):
                ci = int(c.item())
                m = y_t == c
                sums[ci] += parts[m].sum(dim=0)
                counts[ci] += int(m.sum().item())
    finally:
        model.train(was_training)

    seeded = 0
    for c in range(n_known):
        if counts[c] > 0:
            centroid = sums[c] / float(counts[c].item())
            bank.prototypes[c].copy_(F.normalize(centroid, dim=-1).to(bank.prototypes.dtype))
            seeded += 1
    print(f"[PROTO KNOWN {tag}] seeded {seeded}/{n_known} known rows from {int(counts.sum().item())} labeled samples", flush=True)
    return seeded


@torch.no_grad()
def sync_novel_prototypes_from_store(
    model: Any,
    adapter: Any,
    method: Any,
    loader: Any,
    device: torch.device,
    promotion_store: Any,
    n_known: int,
    n_classes: int,
    *,
    epoch_display: int,
) -> tuple[int, dict[int, int]]:
    """Seed/refresh novel prototype rows strictly from D2-promoted novel samples in promotion_store."""
    state = promotion_store.export_state()
    novel_map = {int(sid): int(cls) for sid, cls in state.items() if int(cls) >= n_known}
    if not novel_map:
        print(f"[PROTO NOVEL SYNC] ep={epoch_display} | 0 D2 novel samples in store; skipping sync", flush=True)
        return 0, {}
    was_training = model.training
    model.eval()
    bank = method._components().prototypes
    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    try:
        for batch in loader:
            images, _targets, _labeled, sids = _unpack_dist_batch(batch)
            hit_pos = [i for i, sid in enumerate(sids.tolist()) if sid in novel_map]
            if not hit_pos:
                continue
            out = adapter.forward_eval(model, images[hit_pos].to(device, non_blocking=True))
            parts = method.augment_output(out).auxiliary["prototail"]["parts"].float()
            for local_i, orig_i in enumerate(hit_pos):
                cls = novel_map[int(sids[orig_i])]
                if cls not in sums:
                    sums[cls] = torch.zeros_like(parts[local_i])
                    counts[cls] = 0
                sums[cls] += parts[local_i]
                counts[cls] += 1
    finally:
        model.train(was_training)

    for cls, total_vec in sums.items():
        if n_known <= cls < n_classes and counts[cls] > 0:
            centroid = total_vec / float(counts[cls])
            bank.prototypes[cls].copy_(F.normalize(centroid, dim=-1).to(bank.prototypes.dtype))
    seeded = len(sums)
    print(
        f"[PROTO NOVEL SYNC] ep={epoch_display} | synced {seeded}/{n_classes - n_known} novel rows "
        f"from {sum(counts.values())} D2-promoted samples",
        flush=True,
    )
    return seeded, counts


class JointOTAssigner:
    """Two-tier Unbalanced Sinkhorn OT assigner (ideal.md §14.2-14.3) for schedule s6_joint_ot."""

    def __init__(
        self,
        n_known: int,
        n_classes: int,
        *,
        queue_size: int = 2048,
        eps: float = 0.05,
        tau: float = 0.5,
        sinkhorn_iters: int = 10,
        prior_ema: float = 0.7,
        novel_marginal_ema: float = 0.95,
        dirichlet_alpha: float = 0.5,
        device: torch.device | None = None,
    ) -> None:
        self.n_known = int(n_known)
        self.n_classes = int(n_classes)
        self.n_novel = self.n_classes - self.n_known
        self.queue_size = int(queue_size)
        self.eps = float(eps)
        self.tau = float(tau)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.prior_ema = float(prior_ema)
        self.novel_marginal_ema = float(novel_marginal_ema)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.device = device or torch.device("cpu")

        # Initial neutral priors: 50% known mass split uniformly, 50% novel mass
        self.pi_known = torch.full((self.n_known,), 0.5 / self.n_known, dtype=torch.float32, device=self.device)
        self.pi_novel = 0.5
        self.r_novel = torch.full((self.n_novel,), 1.0 / self.n_novel, dtype=torch.float32, device=self.device)
        self.prob_queue: torch.Tensor | None = None
        self.last_pi_source = "init"

    @torch.no_grad()
    def update_priors(
        self,
        model: Any,
        adapter: Any,
        loader: Any,
        device: torch.device,
        *,
        epoch_display: int,
    ) -> dict[str, float]:
        """Estimate (pi_known, pi_novel) using labeled vs unlabeled cosine known-ness (BBE-style, no KMeans, no unlabeled GT)."""
        self.device = device
        was_training = model.training
        model.eval()
        feats_list: list[torch.Tensor] = []
        probs_list: list[torch.Tensor] = []
        targets_list: list[np.ndarray] = []
        labeled_list: list[np.ndarray] = []
        try:
            for batch in loader:
                images, targets, labeled, _ = _unpack_dist_batch(batch)
                out = adapter.forward_eval(model, images.to(device, non_blocking=True))
                cls_b = out.branches.get("classification", out.branches.get("student"))
                feat_b = out.branches.get("contrastive", cls_b)
                feats_list.append(F.normalize(feat_b.global_features.float(), dim=-1).cpu())
                probs_list.append((cls_b.logits.float() / 0.1).softmax(dim=-1).cpu())
                targets_list.append(targets)
                labeled_list.append(labeled)
        finally:
            model.train(was_training)

        feats = torch.cat(feats_list, dim=0)
        probs = torch.cat(probs_list, dim=0)
        targets = np.concatenate(targets_list)
        labeled = np.concatenate(labeled_list)
        unlabeled = ~labeled

        # Known class prototypes on normalized global features from labeled samples only
        centroids = torch.zeros((self.n_known, feats.shape[1]), dtype=torch.float32)
        valid_c = torch.zeros(self.n_known, dtype=torch.bool)
        for c in range(self.n_known):
            m = labeled & (targets == c)
            if np.any(m):
                centroids[c] = F.normalize(feats[m].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
                valid_c[c] = True

        # Max cosine similarity to known centroids as known-ness score (no leakage)
        sim_l = (feats[labeled] @ centroids.T)[:, valid_c].max(dim=1).values.numpy()
        sim_u = (feats[unlabeled] @ centroids.T)[:, valid_c].max(dim=1).values.numpy()

        # Best Bin Estimation (Garg et al., NeurIPS 2021) for mixture proportion pi_known in unlabeled pool:
        # At high-score tail threshold t, P(s_u >= t) / P(s_l >= t) upper-bounds pi_known.
        quantiles = np.linspace(0.50, 0.95, 19)
        ratios: list[float] = []
        n_l = max(len(sim_l), 1)
        n_u = max(len(sim_u), 1)
        for q in quantiles:
            thr = float(np.quantile(sim_l, q))
            p_l = float(np.mean(sim_l >= thr))
            p_u = float(np.mean(sim_u >= thr))
            if p_l >= 0.05:
                # Upper confidence adjustment following BBE (conservative)
                ratio = (p_u + 1.0 / np.sqrt(n_u)) / max(p_l, 1e-6)
                ratios.append(ratio)
        est_pi_known_total = float(np.clip(min(ratios) if ratios else 0.5, 0.15, 0.85))
        est_pi_novel = 1.0 - est_pi_known_total

        # Split est_pi_known_total across known classes using top known-ness unlabeled samples' known probabilities
        top_k = max(1, int(round(est_pi_known_total * len(sim_u))))
        top_u_idx = np.argsort(-sim_u)[:top_k]
        u_probs_known = probs[unlabeled][top_u_idx, :self.n_known]
        u_probs_known = u_probs_known / u_probs_known.sum(dim=1, keepdim=True).clamp_min(1e-8)
        raw_known_mass = u_probs_known.sum(dim=0) + 0.5  # gentle Dirichlet smoothing
        raw_known_dist = (raw_known_mass / raw_known_mass.sum()).to(device)
        new_pi_known = raw_known_dist * est_pi_known_total

        if self.last_pi_source == "init":
            self.pi_known = new_pi_known
            self.pi_novel = est_pi_novel
        else:
            ema = self.prior_ema
            self.pi_known = ema * self.pi_known.to(device) + (1.0 - ema) * new_pi_known
            self.pi_novel = ema * self.pi_novel + (1.0 - ema) * est_pi_novel
            total = float(self.pi_known.sum().item()) + self.pi_novel
            self.pi_known = self.pi_known / max(total, 1e-8)
            self.pi_novel = self.pi_novel / max(total, 1e-8)
        self.last_pi_source = f"bbe_ep{epoch_display}"

        info = {
            "pi_known_total": float(self.pi_known.sum().item()),
            "pi_novel": float(self.pi_novel),
            "pi_known_min": float(self.pi_known.min().item()),
            "pi_known_max": float(self.pi_known.max().item()),
        }
        print(
            f"[OT PRIOR] ep={epoch_display} | pi_known={info['pi_known_total']:.3f} "
            f"pi_novel={info['pi_novel']:.3f} | known_min/max={info['pi_known_min']:.4f}/{info['pi_known_max']:.4f}",
            flush=True,
        )
        return info

    @torch.no_grad()
    def assign(self, probs_batch: torch.Tensor) -> torch.Tensor:
        """Solve 2-tier Unbalanced Sinkhorn OT on [batch; queue] and return normalized soft target Q for batch."""
        device = probs_batch.device
        p_cur = probs_batch.detach().float().clamp_min(1e-7)
        p_cur = p_cur / p_cur.sum(dim=-1, keepdim=True)
        bsz = p_cur.shape[0]

        if self.prob_queue is not None and self.prob_queue.shape[0] > 0:
            p_all = torch.cat((p_cur, self.prob_queue.to(device)), dim=0)
        else:
            p_all = p_cur
        n = p_all.shape[0]

        # --- Tier 1: Known columns (0..K-1) vs Novel super-column (K) ---
        p_known = p_all[:, :self.n_known]
        p_nov_sum = p_all[:, self.n_known:].sum(dim=1, keepdim=True).clamp_min(1e-7)
        p_t1 = torch.cat((p_known, p_nov_sum), dim=1)  # [N, K+1]

        log_k = torch.log(p_t1.clamp_min(1e-7)) / self.eps
        log_a = torch.full((n,), -float(np.log(n)), dtype=torch.float32, device=device)
        col_target = torch.cat(
            (
                self.pi_known.to(device),
                torch.tensor([self.pi_novel], dtype=torch.float32, device=device),
            )
        ).clamp_min(1e-7)
        col_target = col_target / col_target.sum()
        log_b = torch.log(col_target)

        u = torch.zeros(n, dtype=torch.float32, device=device)
        v = torch.zeros(self.n_known + 1, dtype=torch.float32, device=device)
        rho = self.tau / (self.tau + self.eps)
        for _ in range(self.sinkhorn_iters):
            u = log_a - torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
            v = rho * (log_b - torch.logsumexp(log_k + u.unsqueeze(1), dim=0))

        log_q1 = log_k + u.unsqueeze(1) + v.unsqueeze(0)
        q1 = torch.exp(log_q1 - torch.logsumexp(log_q1, dim=1, keepdim=True))  # row-normalized [N, K+1]

        # --- Tier 2: Distribute novel super-column mass across (C - K) novel classes ---
        q_nov_mass = q1[:, self.n_known]  # [N]
        p_nov = p_all[:, self.n_known:].clamp_min(1e-7)
        p_nov = p_nov / p_nov.sum(dim=1, keepdim=True)

        log_k2 = torch.log(p_nov) / self.eps
        row_w = q_nov_mass.clamp_min(1e-7)
        row_w = row_w / row_w.sum()
        log_a2 = torch.log(row_w)
        r_n = self.r_novel.to(device).clamp_min(1e-7)
        r_n = r_n / r_n.sum()
        log_b2 = torch.log(r_n)

        u2 = torch.zeros(n, dtype=torch.float32, device=device)
        v2 = torch.zeros(self.n_novel, dtype=torch.float32, device=device)
        rho2 = 0.85  # soft marginal on novel classes so true long-tail survives
        for _ in range(self.sinkhorn_iters):
            u2 = log_a2 - torch.logsumexp(log_k2 + v2.unsqueeze(0), dim=1)
            v2 = rho2 * (log_b2 - torch.logsumexp(log_k2 + u2.unsqueeze(1), dim=0))

        log_q2 = log_k2 + u2.unsqueeze(1) + v2.unsqueeze(0)
        q2_cond = torch.exp(log_q2 - torch.logsumexp(log_q2, dim=1, keepdim=True))  # [N, C-K]

        # Update learnable novel marginal r_novel (Dirichlet-smoothed EMA)
        nov_col_mass = (q2_cond * q_nov_mass.unsqueeze(1)).sum(dim=0)
        if float(nov_col_mass.sum().item()) > 1e-6:
            alpha = self.dirichlet_alpha / float(self.n_novel)
            emp_r = (nov_col_mass + alpha) / (nov_col_mass.sum() + self.dirichlet_alpha)
            self.r_novel = self.novel_marginal_ema * self.r_novel.to(device) + (1.0 - self.novel_marginal_ema) * emp_r
            self.r_novel = self.r_novel / self.r_novel.sum().clamp_min(1e-8)

        # Combine into full [B, C] normalized soft posterior for current batch
        q_full = torch.cat((q1[:bsz, :self.n_known], q2_cond[:bsz] * q_nov_mass[:bsz].unsqueeze(1)), dim=1)
        q_full = q_full / q_full.sum(dim=1, keepdim=True).clamp_min(1e-8)

        # Update rolling FIFO queue
        if self.prob_queue is None:
            self.prob_queue = p_cur.detach().clone()
        else:
            self.prob_queue = torch.cat((p_cur.detach(), self.prob_queue.to(device)), dim=0)[:self.queue_size]
        return q_full


def _shot_buckets(counts: np.ndarray, n_known: int) -> dict[str, set[int]]:
    """Match exact Many/Med/Few split from clustering.py."""
    class_ids = np.arange(len(counts))
    out: dict[str, set[int]] = {}
    for prefix, ids in (("k", class_ids[class_ids < n_known]), ("u", class_ids[class_ids >= n_known])):
        if len(ids) == 0:
            out[f"{prefix}_many"] = out[f"{prefix}_med"] = out[f"{prefix}_few"] = set()
            continue
        sorted_c = np.sort(counts[ids])[::-1]
        many_t = sorted_c[1] if n_known == 5 else sorted_c[len(ids) // 3]
        few_t = sorted_c[2] if n_known == 5 else sorted_c[(2 * len(ids)) // 3]
        c_sub = counts[ids]
        out[f"{prefix}_many"] = set(int(x) for x in ids[c_sub > many_t])
        out[f"{prefix}_med"] = set(int(x) for x in ids[(c_sub <= many_t) & (c_sub >= few_t)])
        out[f"{prefix}_few"] = set(int(x) for x in ids[c_sub < few_t])
    return out


class ScheduleAuditor:
    """Read-only retrospective auditor printing concise diagnostic lines and writing schedule_audit.jsonl."""

    def __init__(
        self,
        *,
        output_dir: Path,
        experiment_name: str,
        schedule_name: str,
        dataset: Any,
        model: Any,
        n_known: int,
        n_classes: int,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.experiment_name = experiment_name
        self.schedule_name = schedule_name
        self.n_known = int(n_known)
        self.n_classes = int(n_classes)
        self.audit_path = self.output_dir / f"{experiment_name}.schedule_audit.jsonl"
        self.start_wall = time.monotonic()

        dist_ds = dataset.evaluation_loaders["distribution"].dataset
        try:
            from prototail_gcd.dataset_truth import training_truth

            self.train_truth = training_truth(dist_ds)
            self.disabled = False
        except AttributeError as exc:
            # Datasets whose adapter exposes no truth array (some wrappers)
            # still train; only the retrospective audit is unavailable.
            print(f"[schedule auditor] disabled: {exc}", flush=True)
            self.train_truth = np.zeros(0, dtype=np.int64)
            self.disabled = True
        self.orig_labeled = np.zeros(len(self.train_truth), dtype=bool)
        if not self.disabled:
            self.orig_labeled[dist_ds.labeled_indices] = True
        # Prefer the split's own class counts. Deriving them from the raw train
        # truth is wrong when the adapter's dataset spans more images than the
        # protocol keeps (CUB: 5994 train images, 1915 in the LT split), which
        # made every class look equally frequent and collapsed Many/Med/Few.
        bundle_counts = getattr(dataset, "class_counts", None)
        if bundle_counts is not None and len(bundle_counts) >= self.n_classes:
            self.train_counts = np.asarray(bundle_counts, dtype=np.int64).copy()
        else:
            valid_truth = self.train_truth[self.train_truth >= 0]
            self.train_counts = np.bincount(valid_truth, minlength=self.n_classes)
        self.buckets = _shot_buckets(self.train_counts, self.n_known)
        self.init_prototypes = (
            model.prototail.prototypes.prototypes.detach().float().cpu().clone()
            if hasattr(model, "prototail")
            else None
        )
        self.prev_promo: dict[int, int] = {}
        self.prev_unl_preds: np.ndarray | None = None
        self.test_history: list[dict[str, Any]] = []
        self.unl_history: list[dict[str, Any]] = []
        self.d1_totals = {"added": 0, "correct": 0, "true_novel": 0}
        self.d2_totals = {"added": 0, "true_known": 0, "weighted_purity_num": 0.0}
        self.last_leak: dict[str, Any] = {}
        self.last_bank: dict[str, Any] = {}
        self.last_ot: dict[str, Any] = {}
        self._inline_buf: list[dict[str, Any]] = []

    def _emit(self, kind: str, epoch_display: int, payload: dict[str, Any]) -> None:
        if getattr(self, "disabled", False):
            return
        rec = {"kind": kind, "epoch": epoch_display, "schedule": self.schedule_name, **payload}
        with self.audit_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, sort_keys=True) + "\n")

    def log_selector(self, epoch_display: int, sel_event: dict[str, Any], promotion_store: Any) -> None:
        if getattr(self, "disabled", False):
            return
        state = promotion_store.export_state()
        new_pairs = [(int(sid), int(cls)) for sid, cls in state.items() if int(sid) not in self.prev_promo]
        for sid, cls in new_pairs:
            self.prev_promo[sid] = cls

        if "known" in sel_event:
            kn_pairs = [(sid, cls) for sid, cls in new_pairs if cls < self.n_known]
            added = len(kn_pairs)
            correct = sum(1 for sid, cls in kn_pairs if int(self.train_truth[sid]) == cls)
            true_nov = sum(1 for sid, _ in kn_pairs if int(self.train_truth[sid]) >= self.n_known)
            self.d1_totals["added"] += added
            self.d1_totals["correct"] += correct
            self.d1_totals["true_novel"] += true_nov
            total_kn = sum(1 for c in state.values() if c < self.n_known)
            purity = (100.0 * correct / added) if added else 100.0
            leak = (100.0 * true_nov / added) if added else 0.0
            k_info = sel_event.get("known", {})
            cid = k_info.get("class_id", -1)
            bin_lbl = "Many" if cid in self.buckets["k_many"] else ("Med" if cid in self.buckets["k_med"] else ("Few" if cid in self.buckets["k_few"] else "N/A"))
            print(
                f"[AUDIT D1] ep={epoch_display:3d} | cls={cid}({bin_lbl}) added={added} total_d1={total_kn} | "
                f"purity={purity:5.1f}% leak_nov->kn={leak:4.1f}% | "
                f"guard_rej(nov={k_info.get('rejected_novel_guard', 0)},conf={k_info.get('rejected_conf', 0)}) reason={k_info.get('reason', 'ok')}",
                flush=True,
            )
            self._emit("audit_d1", epoch_display, {
                "class_id": cid, "bin": bin_lbl, "added": added, "total_d1": total_kn,
                "correct": correct, "true_novel": true_nov, "purity_pct": round(purity, 2),
                "leak_nov_to_kn_pct": round(leak, 2), "event": k_info,
            })

        if "novel" in sel_event:
            nv_pairs = [(sid, cls) for sid, cls in new_pairs if cls >= self.n_known]
            added = len(nv_pairs)
            true_kn = sum(1 for sid, _ in nv_pairs if int(self.train_truth[sid]) < self.n_known)
            by_target: dict[int, list[int]] = {}
            for sid, cls in nv_pairs:
                by_target.setdefault(cls, []).append(int(self.train_truth[sid]))
            purity_num = 0.0
            for truths in by_target.values():
                if truths:
                    vals, cnts = np.unique(truths, return_counts=True)
                    purity_num += float(cnts.max())
            avg_pur = (100.0 * purity_num / added) if added else 0.0
            self.d2_totals["added"] += added
            self.d2_totals["true_known"] += true_kn
            self.d2_totals["weighted_purity_num"] += purity_num
            # Coverage across ALL promoted novel samples so far
            all_nv = [sid for sid, cls in state.items() if cls >= self.n_known]
            covered_true_nov = {int(self.train_truth[sid]) for sid in all_nv if int(self.train_truth[sid]) >= self.n_known}
            covered_few = len(covered_true_nov & self.buckets["u_few"])
            n_info = sel_event.get("novel", {})
            leak_kn = (100.0 * true_kn / added) if added else 0.0
            print(
                f"[AUDIT D2] ep={epoch_display:3d} | clusters={n_info.get('clusters', 0)} added={added} total_d2={len(all_nv)} | "
                f"purity={avg_pur:5.1f}% leak_kn->nov={leak_kn:4.1f}% | "
                f"true_nov_cov={len(covered_true_nov)}/{self.n_classes - self.n_known} "
                f"(NovFew={covered_few}/{len(self.buckets['u_few'])}) reason={n_info.get('reason', 'ok')}",
                flush=True,
            )
            self._emit("audit_d2", epoch_display, {
                "clusters": n_info.get("clusters", 0), "added": added, "total_d2": len(all_nv),
                "true_known": true_kn, "purity_pct": round(avg_pur, 2), "leak_kn_to_nov_pct": round(leak_kn, 2),
                "covered_true_novel": len(covered_true_nov), "covered_novel_few": covered_few,
                "reason": n_info.get("reason", "ok"),
            })

    def record_inline_batch(
        self,
        sample_ids: torch.Tensor,
        pred_v0: torch.Tensor,
        valid_v0: torch.Tensor,
        *,
        is_ot: bool = False,
        ot_nov_mass: float | None = None,
    ) -> None:
        sids = sample_ids.detach().cpu().numpy().astype(np.int64)
        preds = pred_v0.detach().cpu().numpy().astype(np.int64)
        valid = valid_v0.detach().cpu().numpy().astype(bool)
        if len(sids) == 0:
            return
        truths = self.train_truth[sids]
        self._inline_buf.append({
            "n": int(len(sids)),
            "valid": int(valid.sum()),
            "kn_valid": int((valid & (truths < self.n_known)).sum()),
            "kn_correct": int((valid & (truths < self.n_known) & (preds == truths)).sum()),
            "nov_valid": int((valid & (truths >= self.n_known)).sum()),
            "nov_as_kn": int((valid & (truths >= self.n_known) & (preds < self.n_known)).sum()),
            "nov_cols": set(int(c) for c in np.unique(preds[valid & (preds >= self.n_known)])),
            "is_ot": is_ot,
            "ot_nov_mass": ot_nov_mass,
        })

    def flush_inline_epoch(self, epoch_display: int, ot_assigner: JointOTAssigner | None = None) -> None:
        if getattr(self, "disabled", False) or not self._inline_buf:
            return
        n = sum(x["n"] for x in self._inline_buf)
        val = sum(x["valid"] for x in self._inline_buf)
        kn_v = sum(x["kn_valid"] for x in self._inline_buf)
        kn_c = sum(x["kn_correct"] for x in self._inline_buf)
        nov_v = sum(x["nov_valid"] for x in self._inline_buf)
        nov_kn = sum(x["nov_as_kn"] for x in self._inline_buf)
        cols: set[int] = set()
        for x in self._inline_buf:
            cols |= x["nov_cols"]
        is_ot = self._inline_buf[0]["is_ot"]
        self._inline_buf.clear()
        if epoch_display % 5 != 0 and epoch_display not in (1, 11, 21, 31, 51, 101):
            return
        valid_pct = 100.0 * val / max(n, 1)
        kn_acc = 100.0 * kn_c / max(kn_v, 1)
        nov_leak = 100.0 * nov_kn / max(nov_v, 1)
        if is_ot and ot_assigner is not None:
            unl_truth = self.train_truth[~self.orig_labeled]
            true_pi_kn = np.bincount(unl_truth[unl_truth < self.n_known], minlength=self.n_known).astype(np.float64) / max(len(unl_truth), 1)
            true_pi_nov = float(np.mean(unl_truth >= self.n_known))
            est_kn = ot_assigner.pi_known.detach().cpu().numpy()
            pi_l1 = float(np.abs(est_kn - true_pi_kn).sum() + abs(ot_assigner.pi_novel - true_pi_nov))
            self.last_ot = {"pi_l1_err": round(pi_l1, 4), "nov_pred_as_kn_pct": round(nov_leak, 2), "nov_cols": len(cols)}
            print(
                f"[AUDIT OT] ep={epoch_display:3d} | kn_acc={kn_acc:5.1f}% nov_as_kn={nov_leak:5.1f}% | "
                f"nov_cols={len(cols)}/{self.n_classes - self.n_known} | pi_L1_err={pi_l1:.3f} (est_nov={ot_assigner.pi_novel:.2f} vs true={true_pi_nov:.2f})",
                flush=True,
            )
            self._emit("audit_ot", epoch_display, {"kn_acc_pct": round(kn_acc, 2), **self.last_ot})
        else:
            print(
                f"[AUDIT INLINE] ep={epoch_display:3d} | valid={valid_pct:5.1f}% | kn_acc={kn_acc:5.1f}% "
                f"nov_as_kn={nov_leak:5.1f}% | nov_cols={len(cols)}/{self.n_classes - self.n_known}",
                flush=True,
            )
            self._emit("audit_inline", epoch_display, {
                "valid_pct": round(valid_pct, 2), "kn_acc_pct": round(kn_acc, 2),
                "nov_pred_as_kn_pct": round(nov_leak, 2), "nov_cols": len(cols),
            })

    @torch.no_grad()
    def log_eval(
        self,
        epoch_display: int,
        *,
        test_metrics: dict[str, Any],
        unl_metrics: dict[str, Any],
        unl_preds: np.ndarray | None,
        leak_stats: dict[str, Any] | None,
    ) -> None:
        if getattr(self, "disabled", False):
            return
        self.test_history.append({"epoch": epoch_display, **test_metrics})
        self.unl_history.append({"epoch": epoch_display, **unl_metrics})
        ari_churn = None
        if unl_preds is not None:
            if self.prev_unl_preds is not None and len(self.prev_unl_preds) == len(unl_preds):
                ari_churn = float(adjusted_rand_score(self.prev_unl_preds, unl_preds))
            self.prev_unl_preds = np.asarray(unl_preds, dtype=np.int64).copy()

        c_all = float(test_metrics.get("all_acc", 0.0))
        c_old = float(test_metrics.get("known_acc", 0.0))
        c_new = float(test_metrics.get("novel_acc", 0.0))
        c_nf = float(test_metrics.get("u_few", 0.0) or 0.0)
        g_all = test_metrics.get("global_kmeans_all_acc")
        g_new = test_metrics.get("global_kmeans_novel_acc")
        g_nf = test_metrics.get("global_kmeans_u_few")
        p_all = test_metrics.get("part_kmeans_all_acc")
        p_new = test_metrics.get("part_kmeans_novel_acc")
        if g_all is not None:
            d_all = c_all - float(g_all)
            d_new = c_new - float(g_new or 0.0)
            d_nf = c_nf - float(g_nf or 0.0)
            part_str = f"PartOnly(All/New)={float(p_all):.2f}/{float(p_new or 0.0):.2f} | " if p_all is not None else ""
            ari_str = f" | UnlARI(t,t-1)={ari_churn:.3f}" if ari_churn is not None else ""
            print(
                f"[EVAL DECOMP] ep={epoch_display:3d} | Concat(All/Old/New/NovFew)={c_all:.2f}/{c_old:.2f}/{c_new:.2f}/{c_nf:.2f} | "
                f"GlobalOnly={float(g_all):.2f}/{float(test_metrics.get('global_kmeans_known_acc', 0.0)):.2f}/{float(g_new or 0.0):.2f}/{float(g_nf or 0.0):.2f} | "
                f"{part_str}Δ(Concat-Global)={d_all:+.2f} All / {d_new:+.2f} New / {d_nf:+.2f} NovFew{ari_str}",
                flush=True,
            )
            self._emit("eval_decomp", epoch_display, {
                "concat_all": round(c_all, 2), "concat_new": round(c_new, 2), "concat_nov_few": round(c_nf, 2),
                "global_all": round(float(g_all), 2), "global_new": round(float(g_new or 0.0), 2),
                "part_all": round(float(p_all), 2) if p_all is not None else None,
                "delta_all": round(d_all, 2), "delta_new": round(d_new, 2), "delta_nov_few": round(d_nf, 2),
                "unl_ari_stability": round(ari_churn, 4) if ari_churn is not None else None,
            })

        if leak_stats:
            self.last_leak = leak_stats
            print(
                f"[AUDIT LEAK] ep={epoch_display:3d} | Nov->Kn: global={leak_stats['nov_to_kn_global_pct']:.1f}% "
                f"part={leak_stats['nov_to_kn_part_pct']:.1f}% fused={leak_stats['nov_to_kn_fused_pct']:.1f}% "
                f"(NovFew_g={leak_stats['nov_few_to_kn_global_pct']:.1f}%) | "
                f"Kn->Nov_g={leak_stats['kn_to_nov_global_pct']:.1f}% | "
                f"ActiveNovCols(g/p)={leak_stats['active_nov_global']}/{leak_stats['active_nov_part']}",
                flush=True,
            )
            self._emit("audit_leak", epoch_display, leak_stats)

    @torch.no_grad()
    def log_bank(self, epoch_display: int, model: Any) -> None:
        if getattr(self, "disabled", False):
            return
        if not hasattr(model, "prototail") or self.init_prototypes is None:
            return
        bank = model.prototail.prototypes
        p = bank.prototypes.detach().float().cpu()
        same = (p == self.init_prototypes).all(dim=(1, 2)).numpy()
        active = ~same
        kn_act = int(active[:self.n_known].sum())
        nv_act = int(active[self.n_known:].sum())
        nv_many = sum(1 for c in self.buckets["u_many"] if active[c])
        nv_med = sum(1 for c in self.buckets["u_med"] if active[c])
        nv_few = sum(1 for c in self.buckets["u_few"] if active[c])
        # Mean off-diagonal cosine between active novel class mean-prototypes (collapse check)
        p_mean = F.normalize(p.mean(dim=1), dim=-1)
        act_nov_idx = [c for c in range(self.n_known, self.n_classes) if active[c]]
        if len(act_nov_idx) >= 2:
            sub = p_mean[act_nov_idx]
            gram = sub @ sub.T
            off = gram[~torch.eye(len(act_nov_idx), dtype=torch.bool)]
            inter_cos = float(off.mean().item())
        else:
            inter_cos = 0.0
        gates = bank.gates().detach().float().cpu().mean(dim=-1).numpy()
        g_head = float(np.mean([gates[c] for c in self.buckets["k_many"]])) if self.buckets["k_many"] else 0.0
        g_tail = float(np.mean([gates[c] for c in self.buckets["k_few"]])) if self.buckets["k_few"] else 0.0
        self.last_bank = {
            "kn_active": kn_act, "nv_active": nv_act,
            "nv_many_active": nv_many, "nv_med_active": nv_med, "nv_few_active": nv_few,
            "nv_few_total": len(self.buckets["u_few"]),
            "inter_nov_cos": round(inter_cos, 3),
            "gate_head": round(g_head, 3), "gate_tail": round(g_tail, 3),
        }
        print(
            f"[AUDIT BANK] ep={epoch_display:3d} | active: Kn={kn_act}/{self.n_known} "
            f"Nov={nv_act}/{self.n_classes - self.n_known} "
            f"(Many={nv_many}/{len(self.buckets['u_many'])} Med={nv_med}/{len(self.buckets['u_med'])} "
            f"Few={nv_few}/{len(self.buckets['u_few'])}) | "
            f"inter_nov_cos={inter_cos:.3f} | gate(Head/Tail)={g_head:.3f}/{g_tail:.3f}",
            flush=True,
        )
        self._emit("audit_bank", epoch_display, self.last_bank)

    def log_timing(self, epoch_display: int, t_train: float, t_sel: float, t_eval: float) -> None:
        elapsed = time.monotonic() - self.start_wall
        print(
            f"[TIMING] ep={epoch_display:3d} | train={t_train:.1f}s sel={t_sel:.1f}s eval={t_eval:.1f}s | elapsed={elapsed/60.0:.1f}m",
            flush=True,
        )

    def build_summary_extra(self) -> dict[str, Any]:
        if getattr(self, "disabled", False):
            return {"schedule": self.schedule_name, "audit": "disabled"}
        ep50 = [r for r in self.test_history if r["epoch"] >= 50]
        mean_50 = {}
        if ep50:
            for k in ("all_acc", "known_acc", "novel_acc", "k_few", "u_few", "global_kmeans_all_acc"):
                vals = [float(r[k]) for r in ep50 if r.get(k) is not None and float(r[k]) >= 0]
                if vals:
                    mean_50[k] = round(float(np.mean(vals)), 2)
        unl_best = max((float(r.get("all_acc", 0.0)) for r in self.unl_history), default=0.0)
        unl_last = float(self.unl_history[-1].get("all_acc", 0.0)) if self.unl_history else 0.0
        d1_pur = (100.0 * self.d1_totals["correct"] / self.d1_totals["added"]) if self.d1_totals["added"] else None
        d2_pur = (100.0 * self.d2_totals["weighted_purity_num"] / self.d2_totals["added"]) if self.d2_totals["added"] else None
        extra = {
            "schedule": self.schedule_name,
            "mean_test_ep50_plus": mean_50,
            "transductive_drop_unl": round(unl_best - unl_last, 2),
            "d1_cumulative": {**self.d1_totals, "purity_pct": round(d1_pur, 2) if d1_pur is not None else None},
            "d2_cumulative": {
                "added": self.d2_totals["added"],
                "true_known": self.d2_totals["true_known"],
                "purity_pct": round(d2_pur, 2) if d2_pur is not None else None,
            },
            "final_leak": self.last_leak,
            "final_bank": self.last_bank,
            "final_ot": self.last_ot,
            "total_wall_minutes": round((time.monotonic() - self.start_wall) / 60.0, 2),
        }
        print(f"=== SCHEDULE FINAL SUMMARY ({self.schedule_name}) ===", flush=True)
        print(json.dumps(extra, sort_keys=True), flush=True)
        return extra
