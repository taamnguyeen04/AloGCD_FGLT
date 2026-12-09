"""V3 root fixes for ProtoTail (prototail_nguyen_v3_part_fix).

Implements:
- V3 experiment modes:
    * e1_bacon:                BaCon + GlobalEMATeacher (pure baseline, no parts)
    * e1_proto:                Current Proto+Tail + GlobalEMATeacher (honest E1 check)
    * e2_part_fix:             Proto+Tail + Teacher + Fix 1 (part unlabeled self-distill,
                               SS-KMeans init + head novel sync, continuous novel-only EMA)
                               + Fix 4 (fixed support-derived Matryoshka slot gates, no D1)
    * e3_part_cluster_pseudo:  E2 + Fix 2 (per-sample multi-restart SS-KMeans consensus
                               novel pseudo-labeling, Hungarian ID-aligned across rounds,
                               inline head-argmax pseudo-CE disabled, no D1)
- GPU/PyTorch Semi-Supervised Spherical K-Means (zero novel GT leakage)
- Refreshable ClusterPseudoStore compatible with TrainingEngine
- Low-variance multi-restart K-Means evaluation helper
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from prototail_gcd.schedules import _shot_buckets, _unpack_dist_batch


@dataclass(frozen=True)
class V3Spec:
    name: str
    short_id: str
    description: str
    enable_prototail: bool
    use_part_unlabeled_distill: bool
    ss_kmeans_init_epoch: int | None
    ss_kmeans_refresh_epoch: int | None
    sync_head_novel_on_init: bool
    continuous_novel_proto_ema: bool
    novel_proto_ema_threshold: float
    fixed_capacity_gates: bool
    inline_pseudo_mode: str  # "legacy" | "off"
    cluster_pseudo_enabled: bool
    cluster_pseudo_epochs: tuple[int, ...]  # 0-indexed epochs
    consensus_restarts: int
    consensus_threshold: float
    eval_kmeans_restarts: int


V3_MODES: dict[str, V3Spec] = {
    "e1_bacon": V3Spec(
        name="e1_bacon",
        short_id="e1-bacon",
        description="E1a: Pure BaCon + GlobalEMATeacher (no ProtoTail parts, no pseudo)",
        enable_prototail=False,
        use_part_unlabeled_distill=False,
        ss_kmeans_init_epoch=None,
        ss_kmeans_refresh_epoch=None,
        sync_head_novel_on_init=False,
        continuous_novel_proto_ema=False,
        novel_proto_ema_threshold=0.7,
        fixed_capacity_gates=False,
        inline_pseudo_mode="off",
        cluster_pseudo_enabled=False,
        cluster_pseudo_epochs=(),
        consensus_restarts=10,
        consensus_threshold=0.8,
        eval_kmeans_restarts=5,
    ),
    "e1_proto": V3Spec(
        name="e1_proto",
        short_id="e1-proto",
        description="E1b: Current Proto+Tail + GlobalEMATeacher (baseline part branch, no pseudo)",
        enable_prototail=True,
        use_part_unlabeled_distill=False,
        ss_kmeans_init_epoch=None,
        ss_kmeans_refresh_epoch=None,
        sync_head_novel_on_init=False,
        continuous_novel_proto_ema=False,
        novel_proto_ema_threshold=0.7,
        fixed_capacity_gates=False,
        inline_pseudo_mode="off",
        cluster_pseudo_enabled=False,
        cluster_pseudo_epochs=(),
        consensus_restarts=10,
        consensus_threshold=0.8,
        eval_kmeans_restarts=5,
    ),
    "e2_part_fix": V3Spec(
        name="e2_part_fix",
        short_id="e2-part",
        description="E2: Proto+Tail + Teacher + Fix 1 (2-view part self-distill + SS-KMeans init + novel-only EMA) + Fix 4 (fixed capacity gates)",
        enable_prototail=True,
        use_part_unlabeled_distill=True,
        ss_kmeans_init_epoch=0,
        ss_kmeans_refresh_epoch=10,
        sync_head_novel_on_init=True,
        continuous_novel_proto_ema=True,
        novel_proto_ema_threshold=0.5,
        fixed_capacity_gates=True,
        inline_pseudo_mode="off",
        cluster_pseudo_enabled=False,
        cluster_pseudo_epochs=(),
        consensus_restarts=10,
        consensus_threshold=0.8,
        eval_kmeans_restarts=5,
    ),
    "e3_part_cluster_pseudo": V3Spec(
        name="e3_part_cluster_pseudo",
        short_id="e3-pseudo",
        description="E3: E2 + Fix 2 (per-sample SS-KMeans multi-restart consensus novel pseudo-labels, no D1, no inline head-argmax)",
        enable_prototail=True,
        use_part_unlabeled_distill=True,
        ss_kmeans_init_epoch=0,
        ss_kmeans_refresh_epoch=None,
        sync_head_novel_on_init=True,
        continuous_novel_proto_ema=True,
        novel_proto_ema_threshold=0.5,
        fixed_capacity_gates=True,
        inline_pseudo_mode="off",
        cluster_pseudo_enabled=True,
        cluster_pseudo_epochs=(9, 19, 29, 39, 49, 59),  # display ep 10, 20, 30, 40, 50, 60
        consensus_restarts=10,
        consensus_threshold=0.8,
        eval_kmeans_restarts=5,
    ),
}

V3_ALIASES: dict[str, str] = {
    "none": "none",
    "e1_bacon": "e1_bacon",
    "e1-bacon": "e1_bacon",
    "e1a": "e1_bacon",
    "bacon": "e1_bacon",
    "e1_proto": "e1_proto",
    "e1-proto": "e1_proto",
    "e1b": "e1_proto",
    "e2": "e2_part_fix",
    "e2_part_fix": "e2_part_fix",
    "e2-part-fix": "e2_part_fix",
    "e2-part": "e2_part_fix",
    "e3": "e3_part_cluster_pseudo",
    "e3_part_cluster_pseudo": "e3_part_cluster_pseudo",
    "e3-part-cluster-pseudo": "e3_part_cluster_pseudo",
    "e3-pseudo": "e3_part_cluster_pseudo",
}


def resolve_v3_mode(name: str | None) -> V3Spec | None:
    if not name:
        return None
    key = V3_ALIASES.get(name.strip().lower())
    if key is None:
        raise ValueError(f"Unknown --v3-mode {name!r}. Valid: {sorted(V3_MODES)}")
    if key == "none":
        return None
    return V3_MODES[key]


class ClusterPseudoStore:
    """Refreshable pseudo-label store compatible with TrainingEngine's PromotionStore API.

    Unlike PromotionStore (which permanently locks early labels), ClusterPseudoStore
    replaces its table each round after Hungarian-aligning novel cluster IDs to persistent
    reference centroids, so early-epoch errors are corrected while class IDs stay stable.
    """

    def __init__(self, num_classes: int, num_known_classes: int) -> None:
        self.num_classes = int(num_classes)
        self.num_known_classes = int(num_known_classes)
        self._table: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._table)

    def lookup(self, sample_ids: Any) -> dict[int, int]:
        out: dict[int, int] = {}
        for sid in sample_ids:
            key = int(sid)
            if key in self._table:
                out[key] = self._table[key]
        return out

    def export_state(self) -> dict[int, int]:
        return dict(self._table)

    def replace_all(self, pairs: list[tuple[int, int]]) -> int:
        new_table: dict[int, int] = {}
        for sid, cls in pairs:
            c = int(cls)
            if not (self.num_known_classes <= c < self.num_classes):
                raise ValueError(
                    f"ClusterPseudoStore only accepts novel class IDs in "
                    f"[{self.num_known_classes}, {self.num_classes}), got {c}"
                )
            new_table[int(sid)] = c
        self._table = new_table
        return len(self._table)


@torch.no_grad()
def _ss_kmeans_single_restart(
    features: torch.Tensor,
    known_targets: torch.Tensor,
    labeled_mask: torch.Tensor,
    *,
    n_known: int,
    n_classes: int,
    seed: int,
    max_iter: int = 50,
    tol: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Run one independent restart (n_init=1) of Semi-Supervised Spherical K-Means.

    - Known centroids [0..n_known-1] are initialized from labeled samples and
      labeled samples stay hard-pinned to their GT known class at every iteration.
    - Novel centroids [n_known..n_classes-1] are seeded by k-means++ on unlabeled
      features conditioned on the known centroids (pushing seeds away from known modes).
    - Zero unlabeled ground truth is ever accessed.
    """
    device = features.device
    feats = F.normalize(features.float(), dim=-1)
    n, d = feats.shape
    n_novel = n_classes - n_known
    if n_novel <= 0:
        raise ValueError("SS-KMeans requires at least 1 novel class")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    centroids = torch.zeros((n_classes, d), dtype=torch.float32, device=device)
    known_valid = torch.zeros(n_known, dtype=torch.bool, device=device)
    for c in range(n_known):
        m = labeled_mask & (known_targets == c)
        if torch.any(m):
            centroids[c] = F.normalize(feats[m].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            known_valid[c] = True

    unlabeled_idx = torch.nonzero(~labeled_mask, as_tuple=False).flatten()
    if unlabeled_idx.numel() < n_novel:
        raise ValueError(
            f"Need at least {n_novel} unlabeled samples for SS-KMeans, got {unlabeled_idx.numel()}"
        )
    u_feats = feats[unlabeled_idx]

    # Seed any missing known class (defensive) from random unlabeled point
    for c in range(n_known):
        if not known_valid[c]:
            pick = int(torch.randint(0, u_feats.shape[0], (1,), generator=gen).item())
            centroids[c] = u_feats[pick]

    # k-means++ seeding for novel centroids on unlabeled pool conditioned on known centroids
    # Cosine distance proxy: d^2 = 2 * (1 - cos_sim), clamped >= 0
    best_sim = (u_feats @ centroids[:n_known].T).max(dim=1).values
    min_dist_sq = (2.0 * (1.0 - best_sim)).clamp_min(0.0)
    chosen_u: set[int] = set()
    for offset in range(n_novel):
        probs_cpu = min_dist_sq.detach().cpu().double()
        total_p = float(probs_cpu.sum().item())
        if total_p <= 1e-12 or not np.isfinite(total_p):
            idx_u = int(torch.randint(0, u_feats.shape[0], (1,), generator=gen).item())
        else:
            probs_cpu = probs_cpu / total_p
            idx_u = int(torch.multinomial(probs_cpu, 1, generator=gen).item())
        if idx_u in chosen_u:
            # Fallback to argmax distance point not yet chosen
            order = torch.argsort(min_dist_sq, descending=True).tolist()
            for cand in order:
                if cand not in chosen_u:
                    idx_u = cand
                    break
        chosen_u.add(idx_u)
        c_vec = u_feats[idx_u]
        centroids[n_known + offset] = c_vec
        sim_new = u_feats @ c_vec
        dist_new = (2.0 * (1.0 - sim_new)).clamp_min(0.0)
        min_dist_sq = torch.minimum(min_dist_sq, dist_new)

    assignments = torch.empty(n, dtype=torch.long, device=device)
    assignments[labeled_mask] = known_targets[labeled_mask]

    prev_centroids = centroids.clone()
    for _ in range(max_iter):
        # Assign unlabeled points to nearest of ALL C centroids; labeled stay pinned
        u_sims = u_feats @ centroids.T
        u_assign = u_sims.argmax(dim=1)
        assignments[unlabeled_idx] = u_assign

        # Vectorized centroid recomputation via index_add_
        new_sums = torch.zeros_like(centroids)
        new_sums.index_add_(0, assignments, feats)
        counts = torch.bincount(assignments, minlength=n_classes)

        # Re-seed any empty novel cluster to worst-covered unlabeled point
        empty_novel = torch.nonzero(counts[n_known:] == 0, as_tuple=False).flatten() + n_known
        if empty_novel.numel() > 0:
            cur_max_sim = u_sims.max(dim=1).values
            worst_order = torch.argsort(cur_max_sim, descending=False)
            for k_i, c_empty in enumerate(empty_novel.tolist()):
                pick_u = worst_order[min(k_i, worst_order.numel() - 1)]
                new_sums[c_empty] = u_feats[pick_u]
                counts[c_empty] = 1

        nonzero = counts > 0
        updated = centroids.clone()
        updated[nonzero] = F.normalize(new_sums[nonzero], dim=-1)
        shift = float((updated - prev_centroids).norm(dim=-1).max().item())
        centroids = updated
        prev_centroids = updated.clone()
        if shift < tol:
            break

    # Final assignment and spherical inertia (sum of 1 - cos_sim)
    u_sims = u_feats @ centroids.T
    u_max, u_assign = u_sims.max(dim=1)
    assignments[unlabeled_idx] = u_assign
    l_sims = (feats[labeled_mask] * centroids[assignments[labeled_mask]]).sum(dim=-1)
    inertia = float((1.0 - u_max).sum().item() + (1.0 - l_sims).sum().item())
    return assignments, centroids, inertia


@torch.no_grad()
def run_ss_kmeans(
    features: torch.Tensor,
    known_targets: torch.Tensor,
    labeled_mask: torch.Tensor,
    *,
    n_known: int,
    n_classes: int,
    seed: int = 0,
    n_init: int = 5,
    max_iter: int = 50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run n_init restarts of SS-KMeans and return the lowest-inertia (assignments, centroids)."""
    best_assign = None
    best_centroids = None
    best_inertia = float("inf")
    for r in range(max(1, int(n_init))):
        assign, cents, inertia = _ss_kmeans_single_restart(
            features,
            known_targets,
            labeled_mask,
            n_known=n_known,
            n_classes=n_classes,
            seed=seed + r * 997,
            max_iter=max_iter,
        )
        if inertia < best_inertia:
            best_inertia = inertia
            best_assign = assign
            best_centroids = cents
    assert best_assign is not None and best_centroids is not None
    return best_assign, best_centroids


def _hungarian_novel_perm_from_cooccurrence(
    cluster_assign: np.ndarray,
    ref_assign: np.ndarray,
    n_known: int,
    n_classes: int,
) -> np.ndarray:
    """Return permutation `perm` of length n_novel where old_novel_offset `i` maps to `perm[i]`."""
    n_novel = n_classes - n_known
    mask = (cluster_assign >= n_known) & (ref_assign >= n_known)
    cooc = np.zeros((n_novel, n_novel), dtype=np.int64)
    if np.any(mask):
        np.add.at(cooc, (cluster_assign[mask] - n_known, ref_assign[mask] - n_known), 1)
    rows, cols = linear_sum_assignment(-cooc)
    perm = np.arange(n_novel, dtype=np.int64)
    perm[rows] = cols
    return perm


def _hungarian_novel_perm_from_centroids(
    new_novel_centroids: torch.Tensor,
    ref_novel_centroids: torch.Tensor,
) -> np.ndarray:
    """Match new_novel_centroids [N_nov, D] to ref_novel_centroids [N_nov, D] via cosine similarity."""
    sim = (
        F.normalize(new_novel_centroids.float(), dim=-1)
        @ F.normalize(ref_novel_centroids.float(), dim=-1).T
    ).detach().cpu().numpy()
    rows, cols = linear_sum_assignment(-sim)
    perm = np.arange(sim.shape[0], dtype=np.int64)
    perm[rows] = cols
    return perm


def _apply_novel_permutation(
    assignments: torch.Tensor,
    centroids: torch.Tensor,
    perm: np.ndarray,
    n_known: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remap novel cluster ID `n_known + i` -> `n_known + perm[i]`."""
    n_classes = centroids.shape[0]
    full_map = torch.arange(n_classes, dtype=torch.long, device=assignments.device)
    full_map[n_known:] = torch.as_tensor(perm, dtype=torch.long, device=assignments.device) + n_known
    remapped_assign = full_map[assignments]

    remapped_centroids = centroids.clone()
    for old_off, new_off in enumerate(perm.tolist()):
        remapped_centroids[n_known + new_off] = centroids[n_known + old_off]
    return remapped_assign, remapped_centroids


@torch.no_grad()
def _collect_distribution_features(
    model: Any,
    adapter: Any,
    method: Any,
    loader: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Collect (cl_feats, ce_feats, parts, logits, targets, labeled, sample_ids) with zero unlabeled GT."""
    was_training = model.training
    model.eval()
    cl_list: list[torch.Tensor] = []
    ce_list: list[torch.Tensor] = []
    part_list: list[torch.Tensor] = []
    logit_list: list[torch.Tensor] = []
    target_list: list[np.ndarray] = []
    labeled_list: list[np.ndarray] = []
    sid_list: list[np.ndarray] = []
    try:
        for batch in loader:
            images, targets, labeled, sids = _unpack_dist_batch(batch)
            out = adapter.forward_eval(model, images.to(device, non_blocking=True))
            if method is not None:
                out = method.augment_output(out)
                parts = out.auxiliary["prototail"]["parts"].float().cpu()
                part_list.append(parts)
            cls_b = out.branches.get("classification", out.branches.get("student"))
            feat_b = out.branches.get("contrastive", cls_b)
            cl_list.append(F.normalize(feat_b.global_features.float(), dim=-1).cpu())
            ce_list.append(F.normalize(cls_b.global_features.float(), dim=-1).cpu())
            logit_list.append(cls_b.logits.float().cpu())
            target_list.append(targets)
            labeled_list.append(labeled)
            sid_list.append(sids)
    finally:
        model.train(was_training)

    return {
        "cl_feats": torch.cat(cl_list, dim=0),
        "ce_feats": torch.cat(ce_list, dim=0),
        "parts": torch.cat(part_list, dim=0) if part_list else None,
        "logits": torch.cat(logit_list, dim=0),
        "targets": np.concatenate(target_list).astype(np.int64),
        "labeled": np.concatenate(labeled_list).astype(bool),
        "sample_ids": np.concatenate(sid_list).astype(np.int64),
    }


@torch.no_grad()
def _sync_classification_head_novel_rows(
    model: Any,
    ce_feats: torch.Tensor,
    assignments: torch.Tensor,
    labeled_mask: torch.Tensor,
    n_known: int,
    n_classes: int,
    teacher: Any | None = None,
) -> int:
    """Initialize novel rows [n_known..n_classes-1] of classification_head from ce_features cluster means.

    Handles nn.utils.weight_norm properly by writing to weight_v + resetting weight_g=1
    and syncing teacher.head immediately so student & teacher start aligned.
    """
    head = getattr(model, "classification_head", None)
    if head is None:
        return 0
    last_layer = getattr(head, "last_layer", None)
    if last_layer is None:
        return 0
    target_param = getattr(last_layer, "weight_v", None)
    if target_param is None:
        target_param = last_layer.weight
    dev = target_param.device
    dtype = target_param.dtype
    unlabeled = ~labeled_mask
    synced = 0
    for c in range(n_known, n_classes):
        m = unlabeled & (assignments == c)
        if torch.any(m):
            centroid = F.normalize(ce_feats[m].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            target_param.data[c].copy_(centroid.to(device=dev, dtype=dtype))
            if hasattr(last_layer, "weight_g"):
                last_layer.weight_g.data[c].fill_(1.0)
            synced += 1
    # Force weight_norm recomputation if weight_v exists
    if hasattr(last_layer, "weight_v") and hasattr(last_layer, "weight_g"):
        with torch.no_grad():
            dummy = torch.zeros((1, target_param.shape[1]), device=dev, dtype=dtype)
            _ = head(dummy)
    if teacher is not None and hasattr(teacher, "head"):
        teacher.head.load_state_dict(head.state_dict())
    return synced


@torch.no_grad()
def ss_kmeans_init_prototypes(
    model: Any,
    adapter: Any,
    method: Any,
    loader: Any,
    device: torch.device,
    *,
    n_known: int,
    n_classes: int,
    seed: int = 0,
    sync_head_novel: bool = False,
    align_to_head: bool = False,
    ref_novel_centroids: torch.Tensor | None = None,
    teacher: Any | None = None,
    tag: str = "ep1_ss_kmeans_init",
) -> torch.Tensor:
    """Initialize/refresh ALL prototype rows [0..n_classes-1] using SS-KMeans on global features.

    - Known rows [0..n_known-1]: mean part embeddings of originally labeled samples.
    - Novel rows [n_known..n_classes-1]: mean part embeddings of SS-KMeans novel clusters.
    - When `sync_head_novel=True` (ep 0): initializes classification_head novel rows from
      mean ce_features of each novel cluster and syncs teacher.head.
    - When `align_to_head=True` (ep 10 refresh): aligns novel clusters to classification_head
      novel columns via Hungarian on co-occurrence (or ref_novel_centroids if provided).
    - Returns persistent novel cl-centroids [n_novel, D] for cross-round alignment.
    """
    snap = _collect_distribution_features(model, adapter, method, loader, device)
    cl_feats = snap["cl_feats"].to(device)
    ce_feats = snap["ce_feats"].to(device)
    parts = snap["parts"].to(device)
    targets = torch.as_tensor(snap["targets"], dtype=torch.long, device=device)
    labeled = torch.as_tensor(snap["labeled"], dtype=torch.bool, device=device)
    unlabeled = ~labeled

    assignments, centroids = run_ss_kmeans(
        cl_feats,
        targets,
        labeled,
        n_known=n_known,
        n_classes=n_classes,
        seed=seed,
        n_init=5,
        max_iter=50,
    )

    align_note = "direct"
    if align_to_head:
        head_preds = snap["logits"].argmax(dim=-1).numpy()
        assign_np = assignments.detach().cpu().numpy()
        # Check whether head uses novel columns; fallback to ref_novel_centroids if sparse
        nov_hits = int(np.sum((assign_np >= n_known) & (head_preds >= n_known)))
        if nov_hits >= (n_classes - n_known):
            perm = _hungarian_novel_perm_from_cooccurrence(
                assign_np, head_preds, n_known, n_classes
            )
            assignments, centroids = _apply_novel_permutation(assignments, centroids, perm, n_known)
            align_note = "hungarian_head_cooc"
        elif ref_novel_centroids is not None:
            perm = _hungarian_novel_perm_from_centroids(centroids[n_known:], ref_novel_centroids.to(device))
            assignments, centroids = _apply_novel_permutation(assignments, centroids, perm, n_known)
            align_note = "hungarian_ref_centroid"
    elif ref_novel_centroids is not None:
        perm = _hungarian_novel_perm_from_centroids(centroids[n_known:], ref_novel_centroids.to(device))
        assignments, centroids = _apply_novel_permutation(assignments, centroids, perm, n_known)
        align_note = "hungarian_ref_centroid"

    bank = method._components().prototypes
    seeded_kn = 0
    for c in range(n_known):
        m = labeled & (targets == c)
        if torch.any(m):
            centroid = parts[m].mean(dim=0)
            bank.prototypes[c].copy_(F.normalize(centroid, dim=-1).to(bank.prototypes.dtype))
            seeded_kn += 1

    seeded_nov = 0
    nov_sizes: list[int] = []
    for c in range(n_known, n_classes):
        m = unlabeled & (assignments == c)
        cnt = int(m.sum().item())
        nov_sizes.append(cnt)
        if cnt > 0:
            centroid = parts[m].mean(dim=0)
            bank.prototypes[c].copy_(F.normalize(centroid, dim=-1).to(bank.prototypes.dtype))
            seeded_nov += 1

    synced_head = 0
    if sync_head_novel:
        synced_head = _sync_classification_head_novel_rows(
            model, ce_feats, assignments, labeled, n_known, n_classes, teacher=teacher
        )

    min_sz = min(nov_sizes) if nov_sizes else 0
    max_sz = max(nov_sizes) if nov_sizes else 0
    print(
        f"[SS-KMEANS PROTO {tag}] align={align_note} | seeded Kn={seeded_kn}/{n_known} "
        f"Nov={seeded_nov}/{n_classes - n_known} (cluster_size min/max={min_sz}/{max_sz}) | "
        f"head_novel_synced={synced_head}",
        flush=True,
    )
    return centroids[n_known:].detach().cpu().clone()


@torch.no_grad()
def run_consensus_cluster_pseudo_round(
    model: Any,
    adapter: Any,
    method: Any,
    loader: Any,
    device: torch.device,
    cluster_store: ClusterPseudoStore,
    *,
    n_known: int,
    n_classes: int,
    epoch_display: int,
    seed: int,
    n_restarts: int = 10,
    consensus_threshold: float = 0.8,
    ref_novel_centroids: torch.Tensor | None = None,
    train_truth: np.ndarray | None = None,
    buckets: dict[str, set[int]] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Fix 2: Per-sample multi-restart SS-KMeans consensus novel pseudo-labeling.

    1. Runs `n_restarts` independent SS-KMeans runs (n_init=1 each) on global cl_features.
    2. Aligns restart 0's novel clusters to `ref_novel_centroids` via Hungarian (stable IDs across rounds).
    3. Aligns restarts 1..R-1 to restart 0 via Hungarian on unlabeled co-occurrence.
    4. For every unlabeled sample, computes consensus_label = mode and consensus_conf = agreement_frac.
    5. Selects samples with consensus_label >= n_known (NO D1!) and consensus_conf >= consensus_threshold.
    6. Refreshes ClusterPseudoStore and syncs novel prototype rows [n_known..n_classes-1].
    """
    snap = _collect_distribution_features(model, adapter, method, loader, device)
    cl_feats = snap["cl_feats"].to(device)
    parts = snap["parts"].to(device) if snap["parts"] is not None else None
    targets = torch.as_tensor(snap["targets"], dtype=torch.long, device=device)
    labeled = torch.as_tensor(snap["labeled"], dtype=torch.bool, device=device)
    unlabeled_np = ~snap["labeled"]
    sids_np = snap["sample_ids"]
    n_restarts = max(2, int(n_restarts))

    # Run R independent restarts (n_init=1 each!)
    all_assign_np: list[np.ndarray] = []
    ref_assign_0: np.ndarray | None = None
    ref_cents_0: torch.Tensor | None = None

    for r in range(n_restarts):
        r_seed = int(seed) * 1009 + int(epoch_display) * 37 + r * 13
        assign_r, cents_r, _ = _ss_kmeans_single_restart(
            cl_feats,
            targets,
            labeled,
            n_known=n_known,
            n_classes=n_classes,
            seed=r_seed,
            max_iter=50,
        )
        if r == 0:
            if ref_novel_centroids is not None:
                perm0 = _hungarian_novel_perm_from_centroids(
                    cents_r[n_known:], ref_novel_centroids.to(device)
                )
                assign_r, cents_r = _apply_novel_permutation(assign_r, cents_r, perm0, n_known)
            else:
                head_preds = snap["logits"].argmax(dim=-1).numpy()
                assign_tmp = assign_r.detach().cpu().numpy()
                if int(np.sum((assign_tmp >= n_known) & (head_preds >= n_known))) >= (n_classes - n_known):
                    perm0 = _hungarian_novel_perm_from_cooccurrence(
                        assign_tmp, head_preds, n_known, n_classes
                    )
                    assign_r, cents_r = _apply_novel_permutation(assign_r, cents_r, perm0, n_known)
            ref_assign_0 = assign_r.detach().cpu().numpy()
            ref_cents_0 = cents_r.detach().clone()
            all_assign_np.append(ref_assign_0)
        else:
            assert ref_assign_0 is not None
            assign_np = assign_r.detach().cpu().numpy()
            perm_r = _hungarian_novel_perm_from_cooccurrence(
                assign_np, ref_assign_0, n_known, n_classes
            )
            # Remap novel labels only
            remapped = assign_np.copy()
            nov_m = assign_np >= n_known
            remapped[nov_m] = perm_r[assign_np[nov_m] - n_known] + n_known
            all_assign_np.append(remapped)

    assert ref_cents_0 is not None and ref_assign_0 is not None
    # Votes matrix: [R, N]
    votes = np.stack(all_assign_np, axis=0)
    u_indices = np.flatnonzero(unlabeled_np)
    u_votes = votes[:, u_indices]  # [R, N_u]

    # Per-sample mode and consensus agreement across R restarts
    n_u = len(u_indices)
    counts_mat = np.zeros((n_u, n_classes), dtype=np.int32)
    row_idx = np.arange(n_u)
    for r in range(n_restarts):
        np.add.at(counts_mat, (row_idx, u_votes[r]), 1)
    cons_label = counts_mat.argmax(axis=1)
    cons_conf = counts_mat[row_idx, cons_label] / float(n_restarts)

    # Single rule: novel consensus label >= n_known AND consensus_conf >= threshold (NO D1!)
    keep_u = (cons_label >= n_known) & (cons_conf >= float(consensus_threshold) - 1e-9)
    kept_positions = u_indices[keep_u]
    kept_labels = cons_label[keep_u]
    kept_confs = cons_conf[keep_u]

    pairs = [(int(sids_np[pos]), int(lbl)) for pos, lbl in zip(kept_positions.tolist(), kept_labels.tolist())]
    n_selected = cluster_store.replace_all(pairs)

    # Compute updated persistent novel centroids on cl_feats (from consensus samples, fallback to ref_cents_0)
    new_ref_novel = ref_cents_0[n_known:].clone()
    cons_full = torch.full((len(sids_np),), -1, dtype=torch.long, device=device)
    if len(kept_positions) > 0:
        cons_full[torch.as_tensor(kept_positions, dtype=torch.long, device=device)] = torch.as_tensor(
            kept_labels, dtype=torch.long, device=device
        )
    bank = method._components().prototypes if method is not None else None
    synced_from_cons = 0
    for c in range(n_known, n_classes):
        m_cons = cons_full == c
        if torch.any(m_cons):
            new_ref_novel[c - n_known] = F.normalize(cl_feats[m_cons].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            if bank is not None and parts is not None:
                bank.prototypes[c].copy_(F.normalize(parts[m_cons].mean(dim=0), dim=-1).to(bank.prototypes.dtype))
            synced_from_cons += 1
        elif bank is not None and parts is not None:
            m_ref = torch.as_tensor(ref_assign_0 == c, dtype=torch.bool, device=device) & (~labeled)
            if torch.any(m_ref):
                bank.prototypes[c].copy_(F.normalize(parts[m_ref].mean(dim=0), dim=-1).to(bank.prototypes.dtype))

    # Read-only retrospective audit (never influences selection)
    summary: dict[str, Any] = {
        "epoch": epoch_display,
        "selected": n_selected,
        "unlabeled_total": int(n_u),
        "active_novel_clusters": synced_from_cons,
        "mean_conf": round(float(kept_confs.mean()), 3) if len(kept_confs) else 0.0,
    }
    if train_truth is not None and len(kept_positions) > 0:
        kept_sids = sids_np[kept_positions]
        truths = train_truth[kept_sids]
        true_kn = int(np.sum(truths < n_known))
        leak_kn_pct = 100.0 * true_kn / max(n_selected, 1)
        by_cls: dict[int, list[int]] = {}
        for lbl, tr in zip(kept_labels.tolist(), truths.tolist()):
            by_cls.setdefault(lbl, []).append(tr)
        pur_num = 0.0
        for tr_list in by_cls.values():
            _, cnts = np.unique(tr_list, return_counts=True)
            pur_num += float(cnts.max())
        purity_pct = 100.0 * pur_num / max(n_selected, 1)
        covered_nov = {int(t) for t in truths.tolist() if int(t) >= n_known}
        u_few = buckets["u_few"] if buckets is not None else set()
        cov_few = len(covered_nov & u_few)
        # Specifically audit purity of clusters whose majority GT is in NovFew (checks tail-merging!)
        few_pur_num = 0.0
        few_den = 0
        for tr_list in by_cls.values():
            vals, cnts = np.unique(tr_list, return_counts=True)
            maj = int(vals[int(np.argmax(cnts))])
            if maj in u_few:
                few_pur_num += float(cnts.max())
                few_den += len(tr_list)
        few_purity_pct = (100.0 * few_pur_num / few_den) if few_den > 0 else 0.0
        summary.update({
            "purity_pct": round(purity_pct, 2),
            "nov_few_purity_pct": round(few_purity_pct, 2),
            "leak_kn_to_nov_pct": round(leak_kn_pct, 2),
            "covered_true_novel": len(covered_nov),
            "covered_novel_few": cov_few,
        })
        print(
            f"[AUDIT CONSENSUS] ep={epoch_display:3d} | R={n_restarts} thr={consensus_threshold:.2f} | "
            f"selected={n_selected}/{n_u} ({100.0 * n_selected / max(n_u, 1):.1f}%) clusters={synced_from_cons}/{n_classes - n_known} | "
            f"purity={purity_pct:5.1f}% (NovFew_pur={few_purity_pct:5.1f}%) leak_kn->nov={leak_kn_pct:4.1f}% | "
            f"true_nov_cov={len(covered_nov)}/{n_classes - n_known} (NovFew={cov_few}/{len(u_few)}) | "
            f"mean_conf={summary['mean_conf']:.3f}",
            flush=True,
        )
    else:
        print(
            f"[AUDIT CONSENSUS] ep={epoch_display:3d} | R={n_restarts} thr={consensus_threshold:.2f} | "
            f"selected={n_selected}/{n_u} clusters={synced_from_cons}/{n_classes - n_known}",
            flush=True,
        )
    return new_ref_novel.detach().cpu().clone(), summary
