"""Paper D1/D2 persistent selection, without any novel ground-truth labels.

Known rounds: one most reliable known category; top 80%, max 500.
Novel rounds: two seeded KMeans partitions, stability, silhouette, agreement,
minimum size, DBI deterioration guard and no-remap; max 200/cluster.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from prototail_gcd.diagnostics import audit
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_samples
from sklearn.metrics.pairwise import pairwise_distances_argmin


@dataclass(frozen=True)
class Snapshot:
    sample_ids: np.ndarray
    features: np.ndarray
    probs: np.ndarray
    known_targets: np.ndarray
    originally_labeled: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.sample_ids)
        if not (len(self.features) == len(self.probs) == len(self.known_targets) == len(self.originally_labeled) == n):
            raise ValueError("Snapshot arrays have inconsistent lengths")
        if len(set(self.sample_ids.tolist())) != n:
            raise ValueError("Stable sample_ids must be unique")
        if np.any(self.known_targets[~self.originally_labeled] != -1):
            raise RuntimeError("Novel/unlabeled GT cannot enter paper selection")


class PaperDualSelector:
    """Explicit schedule; 20 known rounds and 6 novel rounds at most.

    Known round epochs in the manuscript are not specified; the default here
    (30..190 every 10 epochs) is an implementation choice, not paper provenance.
    """
    def __init__(
        self,
        n_known: int,
        n_classes: int,
        *,
        known_epochs: tuple[int, ...] = tuple(range(30, 200, 10)),
        novel_epochs: tuple[int, ...] = (50, 60, 70, 80, 90, 100),
        seed: int = 0,
        class_temperature: float = 0.1,
        allow_small_novel_clusters: bool = False,
        allow_custom_schedule: bool = False,
        guarded_d1: bool = False,
        d1_min_confidence: float = 0.85,
        d1_labeled_ratio_cap: float = 0.8,
    ) -> None:
        if not (0 < n_known < n_classes):
            raise ValueError("Selector requires both known and novel classes")
        if not allow_custom_schedule:
            if len(set(known_epochs)) != len(known_epochs) or len(known_epochs) > 20:
                raise ValueError("Known selection permits at most 20 distinct rounds")
            if len(set(novel_epochs)) != len(novel_epochs) or len(novel_epochs) > 6:
                raise ValueError("Novel selection permits at most 6 distinct rounds")
            if any(epoch < 50 or epoch > 100 for epoch in novel_epochs):
                raise ValueError("Paper novel selection occurs only at epochs 50..100")
        self.n_known = n_known
        self.n_classes = n_classes
        self.known_epochs = frozenset(known_epochs)
        self.novel_epochs = frozenset(novel_epochs)
        self.seed = seed
        self.class_temperature = class_temperature
        self.allow_small_novel_clusters = bool(allow_small_novel_clusters)
        self.guarded_d1 = bool(guarded_d1)
        self.d1_min_confidence = float(d1_min_confidence)
        self.d1_labeled_ratio_cap = float(d1_labeled_ratio_cap)
        self.previous_accepted_dbi: float | None = None
        self.executed_known: set[int] = set()
        self.executed_novel: set[int] = set()

    def scheduled(self, epoch: int) -> bool:
        return epoch in self.known_epochs or epoch in self.novel_epochs

    @torch.no_grad()
    def collect(self, model: Any, adapter: Any, loader: Any, device: torch.device) -> Snapshot:
        was_training = model.training
        model.eval()
        sid: list[np.ndarray] = []
        feat: list[np.ndarray] = []
        prob: list[np.ndarray] = []
        known: list[np.ndarray] = []
        labeled: list[np.ndarray] = []
        try:
            for batch in loader:
                # Original labels of unlabeled samples are deliberately unavailable.
                if hasattr(batch, "known_targets"):
                    raw_targets = batch.known_targets.detach().cpu().numpy()
                    raw_mask = batch.labeled_mask.detach().cpu().numpy().astype(bool)
                    batch_images = batch.images if hasattr(batch, "images") else batch.views[0]
                    batch_ids = batch.sample_ids.detach().cpu().numpy()
                else:
                    # Tuple loader: (images, targets, sample_ids, is_labeled)
                    batch_images = batch[0]
                    raw_targets = batch[1].detach().cpu().numpy() if isinstance(batch[1], torch.Tensor) else np.asarray(batch[1])
                    batch_ids = batch[2].detach().cpu().numpy() if isinstance(batch[2], torch.Tensor) else np.asarray(batch[2])
                    raw_mask = batch[3].detach().cpu().numpy().astype(bool) if isinstance(batch[3], torch.Tensor) else np.asarray(batch[3], dtype=bool)

                if np.any(raw_targets[~raw_mask] != -1):
                    raise RuntimeError("Unlabeled GT leak in distribution loader")
                output = adapter.forward_eval(model, batch_images.to(device))
                if "classification" in output.branches:
                    cls_branch = output.branches["classification"]
                    feature_branch = output.branches.get("contrastive", cls_branch)
                else:
                    cls_branch = output.branches["student"]
                    feature_branch = cls_branch
                if cls_branch.logits is None or feature_branch.global_features is None:
                    raise RuntimeError("Selector requires logits and CLS features")
                logits = cls_branch.logits.float() / self.class_temperature
                feat.append(torch.nn.functional.normalize(
                    feature_branch.global_features.float(), dim=-1
                ).cpu().numpy())
                prob.append(logits.softmax(-1).cpu().numpy())
                known.append(raw_targets)
                labeled.append(raw_mask)
                sid.append(batch_ids)
        finally:
            model.train(was_training)
        return Snapshot(
            np.concatenate(sid).astype(np.int64),
            np.concatenate(feat).astype(np.float32),
            np.concatenate(prob).astype(np.float32),
            np.concatenate(known).astype(np.int64),
            np.concatenate(labeled).astype(bool),
        )

    def select_known(self, snap: Snapshot, store: Any) -> dict[str, Any]:
        promoted = store.export_state()
        # D1 class reliability MUST use original known GT only, not its own
        # accepted pseudo targets; the latter can make an unreliable class
        # appear 100% accurate (feedback loop especially in LT20).
        targets = snap.known_targets
        pool = snap.originally_labeled
        preds = snap.probs.argmax(axis=1)
        accuracies = np.full(self.n_known, -1.0, dtype=np.float32)
        for c in range(self.n_known):
            which = pool & (targets == c)
            if np.any(which):
                n = int(which.sum())
                correct = int((preds[which] == c).sum())
                accuracies[c] = float((correct + 1) / (n + 2))
        if np.all(accuracies < 0):
            return {"accepted": 0, "reason": "no_original_supervised_known_classes"}
        # Do not reaccept original labeled or previously promoted IDs.
        already_used = np.isin(snap.sample_ids, np.asarray(list(promoted), dtype=np.int64))
        eligible = (~pool) & (~already_used)
        # Anti-over-promotion guards (2025-11 cars runs: single head classes
        # absorbed 117-252 samples per round and the store grew past the
        # entire unlabeled-known pool, silently converting novel samples to
        # known targets and collapsing novel acc by ~11 points):
        #   - each known class is promoted in at most ONE round;
        #   - at most max_per_class samples per round.
        exhausted = getattr(self, "_promoted_classes", None)
        if exhausted is None:
            exhausted = self._promoted_classes = set()
        max_per_class = int(getattr(self, "max_known_per_class", 100))
        total_unlabeled = int((~pool).sum())
        store_cap = max(1, int(0.3 * total_unlabeled))
        store_room = store_cap - len(promoted)
        # Build known & promoted-novel feature centroids for guarded D1 (s2/s3)
        known_centroids: dict[int, np.ndarray] = {}
        novel_centroids_list: list[np.ndarray] = []
        if self.guarded_d1:
            for c_id in range(self.n_known):
                m_l = pool & (targets == c_id)
                if np.any(m_l):
                    v = snap.features[m_l].mean(axis=0)
                    known_centroids[c_id] = v / max(float(np.linalg.norm(v)), 1e-8)
            sid_to_pos = {int(s): i for i, s in enumerate(snap.sample_ids.tolist())}
            nov_by_cls: dict[int, list[int]] = {}
            for s_id, p_cls in promoted.items():
                if int(p_cls) >= self.n_known and int(s_id) in sid_to_pos:
                    nov_by_cls.setdefault(int(p_cls), []).append(sid_to_pos[int(s_id)])
            for pos_list in nov_by_cls.values():
                if pos_list:
                    v = snap.features[pos_list].mean(axis=0)
                    novel_centroids_list.append(v / max(float(np.linalg.norm(v)), 1e-8))
        novel_centroids = np.stack(novel_centroids_list, axis=0) if novel_centroids_list else None

        for c in np.argsort(-accuracies, kind="stable"):
            if accuracies[c] < 0 or int(c) in exhausted:
                continue
            candidate_indices = np.flatnonzero(eligible & (preds == c))
            if not len(candidate_indices):
                continue
            rej_nov_guard = 0
            rej_conf = 0
            class_cap = max_per_class
            if self.guarded_d1:
                # 1. Confidence threshold
                conf_c = snap.probs[candidate_indices, c]
                keep_conf = conf_c >= self.d1_min_confidence
                rej_conf = int((~keep_conf).sum())
                candidate_indices = candidate_indices[keep_conf]
                # 2. Novel proximity / probability-margin guard
                if len(candidate_indices) > 0:
                    nov_prob_sum = snap.probs[candidate_indices, self.n_known:].sum(axis=1)
                    keep_guard = nov_prob_sum < 0.25 * snap.probs[candidate_indices, c]
                    if novel_centroids is not None and int(c) in known_centroids:
                        f_cand = snap.features[candidate_indices]
                        sim_k = f_cand @ known_centroids[int(c)]
                        sim_n = (f_cand @ novel_centroids.T).max(axis=1)
                        keep_guard &= sim_k > (sim_n + 0.03)
                    rej_nov_guard = int((~keep_guard).sum())
                    candidate_indices = candidate_indices[keep_guard]
                # 3. Per-class cap proportional to original labeled count of class c (prevents LT tail flooding)
                n_labeled_c = int((pool & (targets == c)).sum())
                class_cap = min(max_per_class, max(1, int(round(self.d1_labeled_ratio_cap * n_labeled_c))))
                if not len(candidate_indices):
                    self._promoted_classes.add(int(c))
                    continue
            n_keep = min(class_cap, int(np.ceil(0.8 * len(candidate_indices))))
            sorted_indices = candidate_indices[
                np.argsort(-snap.probs[candidate_indices, c], kind="stable")
            ][:n_keep][:max(0, store_room)]
            if not len(sorted_indices):
                return {"accepted": 0, "reason": "store_cap_reached", "store_cap": store_cap}
            pairs = [(int(snap.sample_ids[i]), int(c)) for i in sorted_indices]
            accepted = store.add_accepted(pairs)
            if accepted:
                self._promoted_classes.add(int(c))
            return {
                "accepted": accepted,
                "class_id": int(c),
                "supervised_accuracy": float(accuracies[c]),
                "rejected_novel_guard": rej_nov_guard,
                "rejected_conf": rej_conf,
                "class_cap": class_cap,
            }
        return {"accepted": 0, "reason": "no_eligible_known_predictions"}

    def _partition(self, features: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(features)
        if n <= self.n_classes:
            raise ValueError("Need more samples than classes for paper clustering")
        rng = np.random.default_rng(seed)
        fit_ids = rng.choice(n, min(n, 15000), replace=False)
        estimator = KMeans(n_clusters=self.n_classes, n_init=10, random_state=seed)
        estimator.fit(features[fit_ids])
        labels = pairwise_distances_argmin(features, estimator.cluster_centers_)
        return labels.astype(np.int64), estimator.cluster_centers_

    def select_novel(self, snap: Snapshot, store: Any, epoch: int) -> dict[str, Any]:
        # There must not be any reference to targets on unlabeled samples.
        ids, features, probs = snap.sample_ids, snap.features, snap.probs
        # Paper: FIT on unlabeled samples only, then assign labeled known
        # examples to the learned centroids for known-cluster alignment.
        unlabeled = ~snap.originally_labeled
        if int(unlabeled.sum()) <= self.n_classes:
            return {"accepted": 0, "reason": "insufficient_unlabeled_samples"}
        labels_a_u, centers_a = self._partition(features[unlabeled], self.seed + epoch * 2)
        labels_b_u, centers_b = self._partition(features[unlabeled], self.seed + epoch * 2 + 1)
        labels_a = pairwise_distances_argmin(features, centers_a).astype(np.int64)
        labels_b = pairwise_distances_argmin(features, centers_b).astype(np.int64)
        k = self.n_classes
        size_a = np.bincount(labels_a_u, minlength=k)
        size_b = np.bincount(labels_b_u, minlength=k)
        cross = np.zeros((k, k), dtype=np.int64)
        np.add.at(cross, (labels_a_u, labels_b_u), 1)
        union = size_a[:, None] + size_b[None, :] - cross
        jaccard = np.divide(cross, union, out=np.zeros_like(cross, dtype=np.float64), where=union > 0)
        stability = np.max(jaccard, axis=1)
        # Match known category labels to clusters using labeled training samples only.
        contingency = np.zeros((k, self.n_known), dtype=np.int64)
        labeled = snap.originally_labeled
        if not np.any(labeled):
            raise ValueError("Known-cluster alignment requires labeled known data")
        if np.any((snap.known_targets[labeled] < 0) | (snap.known_targets[labeled] >= self.n_known)):
            raise RuntimeError("Invalid label found in known supervised pool")
        np.add.at(contingency, (labels_a[labeled], snap.known_targets[labeled]), 1)
        known_cluster_rows, known_cols = linear_sum_assignment(-contingency)
        if len(known_cols) != self.n_known:
            raise RuntimeError("Known-cluster matching incomplete")
        known_clusters = set(int(x) for x in known_cluster_rows)
        # Silhouette is defined on a random subset; fail closed when undefined.
        subset_rng = np.random.default_rng(self.seed + 7 + epoch)
        unlabeled_ids = np.flatnonzero(unlabeled)
        sub = subset_rng.choice(unlabeled_ids, min(len(unlabeled_ids), 2000), replace=False)
        sub_clusters = labels_a[sub]
        uniq = len(np.unique(sub_clusters))
        if uniq < 2 or uniq >= len(sub):
            return {"accepted": 0, "reason": "undefined_silhouette"}
        sil_values = silhouette_samples(features[sub], sub_clusters)
        sil_means = np.full(k, -np.inf, dtype=np.float64)
        for c in np.unique(sub_clusters):
            sil_means[c] = float(sil_values[sub_clusters == c].mean())
        median_silhouette = float(np.median(sil_means[np.isfinite(sil_means)]))
        if len(np.unique(labels_a_u)) < 2:
            return {"accepted": 0, "reason": "undefined_dbi"}
        dbi = float(davies_bouldin_score(features[unlabeled], labels_a_u))
        audit("d2_clusters", ids, unlabeled, labels_a, probs, known_clusters, stability, sil_means, dbi, self.previous_accepted_dbi)
        if (not self.allow_small_novel_clusters and self.previous_accepted_dbi is not None
                and dbi > 1.05 * self.previous_accepted_dbi):
            return {"accepted": 0, "reason": "dbi_deteriorated", "dbi": dbi}
        accepted_total, accepted_clusters = 0, 0
        predictions = probs.argmax(axis=1)
        existing = store.export_state()
        # Per-condition diagnostics: D2 rejected every cluster in 12/12 rounds
        # across the 2026-11-12 cars wave with zero visibility into WHICH gate
        # blocked promotion. Track the strongest rejection reason per condition.
        diag = {
            "sizes_lt_10": 0,
            "low_stability": 0,
            "low_silhouette": 0,
            "no_novel_pred": 0,
            "low_agreement": 0,
            "low_overlap": 0,
            "all_in_store": 0,
            "max_stability": 0.0,
            "max_agreement": 0.0,
            "max_sil_ratio": 0.0,
            "novel_candidate_clusters": 0,
        }
        # Size gate scales with average cluster size: KMeans k=196 on
        # ~2081 unlabeled samples gives ~10.6 samples/cluster, so a hard
        # threshold of 10 structurally rejected 48-61 of 98 novel
        # clusters every round. Scale with half the mean instead.
        size_threshold = 5.0 if self.allow_small_novel_clusters else max(5.0, 0.5 * max(float(size_a.mean()), 1e-6))
        for cluster in range(k):
            if cluster in known_clusters:
                continue
            if size_a[cluster] < size_threshold:
                diag["sizes_lt_10"] += 1
                continue
            if stability[cluster] < 0.6:
                diag["low_stability"] += 1
                diag["max_stability"] = max(diag["max_stability"], float(stability[cluster]))
                continue
            diag["max_stability"] = max(diag["max_stability"], float(stability[cluster]))
            if sil_means[cluster] < median_silhouette:
                diag["low_silhouette"] += 1
                if median_silhouette > 0:
                    diag["max_sil_ratio"] = max(
                        diag["max_sil_ratio"], float(sil_means[cluster] / median_silhouette)
                    )
                continue
            members = np.flatnonzero((labels_a == cluster) & unlabeled)
            member_predictions = predictions[members]
            novel_preds = member_predictions[member_predictions >= self.n_known]
            if len(novel_preds) == 0:
                diag["no_novel_pred"] += 1
                continue
            diag["novel_candidate_clusters"] += 1
            majority_count = np.bincount(novel_preds, minlength=k)
            novel_id = int(np.argmax(majority_count))
            agreement = float(majority_count[novel_id] / len(members))
            diag["max_agreement"] = max(diag["max_agreement"], agreement)
            if agreement < 0.7:
                diag["low_agreement"] += 1
                continue
            prior_ids = {int(sample_id) for sample_id, old_class in existing.items() if old_class == novel_id}
            if prior_ids:
                member_ids = {int(ids[idx]) for idx in members}
                overlap = len(prior_ids & member_ids) / len(prior_ids | member_ids)
                if overlap < 0.3:
                    diag["low_overlap"] += 1
                    continue
            remaining = np.asarray([i for i in members if int(ids[i]) not in existing], dtype=np.int64)
            if len(remaining) == 0:
                diag["all_in_store"] += 1
                continue
            # Rank by probability assigned to the accepted majority output.
            best = remaining[np.argsort(-probs[remaining, novel_id], kind="stable")][:200]
            pairs = [(int(ids[i]), novel_id) for i in best]
            accepted_now = store.add_accepted(pairs)
            if accepted_now:
                accepted_clusters += 1
                accepted_total += accepted_now
                existing.update(dict(pairs))
        diag["accepted"] = accepted_total
        print(
            f"[D2 DIAG] epoch={epoch} novel_candidates={diag['novel_candidate_clusters']} "
            f"accepted={accepted_total} | blocks: size<10={diag['sizes_lt_10']} "
            f"stability={diag['low_stability']} silhouette={diag['low_silhouette']} "
            f"agreement={diag['low_agreement']} overlap={diag['low_overlap']} "
            f"all_in_store={diag['all_in_store']} | "
            f"max_stability={diag['max_stability']:.2f} max_agreement={diag['max_agreement']:.2f} "
            f"max_sil_ratio={diag['max_sil_ratio']:.2f} dbi={dbi:.3f}",
            flush=True,
        )
        if accepted_total:
            self.previous_accepted_dbi = dbi
        return {"accepted": accepted_total, "clusters": accepted_clusters, "dbi": dbi}

    def run(self, epoch: int, model: Any, adapter: Any, loader: Any, device: torch.device, store: Any) -> dict[str, Any]:
        if not self.scheduled(epoch):
            return {}
        snap = self.collect(model, adapter, loader, device)
        event: dict[str, Any] = {"epoch": epoch, "store_before": len(store.export_state())}
        if epoch in self.known_epochs and epoch not in self.executed_known:
            event["known"] = self.select_known(snap, store)
            self.executed_known.add(epoch)
        if epoch in self.novel_epochs and epoch not in self.executed_novel:
            event["novel"] = self.select_novel(snap, store, epoch)
            self.executed_novel.add(epoch)
        event["store_after"] = len(store.export_state())
        return event
