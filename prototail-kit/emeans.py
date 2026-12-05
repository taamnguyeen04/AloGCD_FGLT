"""PyTorch GPU/CPU e-means clustering (drop-in replacement for sklearn KMeans).

Implements the core e-means algorithm (Meta FAIR, arXiv:2611.09501):
  - Mini-batch Exponential Moving Average (EMA) over running sums S and counts N:
        S <- (1 - alpha_t) * S + alpha_t * s_batch
        N <- (1 - alpha_t) * N + alpha_t * n_batch
        centroids = S / N
  - Cosine step-size decay from alpha_0 to 0.1 * alpha_0.
  - Automatic scaling-law batch_size and alpha_0 from (n, k, n_epochs).
  - Dead-cluster revival by splitting large donor clusters proportionally to size.
  - Exact full-dataset finalization pass (1 Lloyd pass) for clean centroids/labels.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def _nearest_chunked(
    x: torch.Tensor,
    centroids: torch.Tensor,
    centroid_sq: torch.Tensor | None = None,
    chunk_k: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (labels, min_sq_dist) without materializing O(B * K * D) tensors."""
    if centroid_sq is None:
        centroid_sq = (centroids * centroids).sum(dim=1)  # (K,)
    x_sq = (x * x).sum(dim=1)  # (B,)
    k = centroids.shape[0]
    if k <= chunk_k:
        # dist^2 = ||x||^2 + ||c||^2 - 2 x c^T
        scores = 2.0 * (x @ centroids.t()) - centroid_sq.unsqueeze(0)
        best_score, labels = scores.max(dim=1)
        min_dist = (x_sq - best_score).clamp_min_(0.0)
        return labels, min_dist

    best_score = torch.full((x.shape[0],), -float("inf"), device=x.device, dtype=x.dtype)
    labels = torch.zeros((x.shape[0],), device=x.device, dtype=torch.long)
    for start in range(0, k, chunk_k):
        end = min(start + chunk_k, k)
        sub_c = centroids[start:end]
        sub_sq = centroid_sq[start:end]
        scores = 2.0 * (x @ sub_c.t()) - sub_sq.unsqueeze(0)
        sub_best, sub_idx = scores.max(dim=1)
        better = sub_best > best_score
        best_score = torch.where(better, sub_best, best_score)
        labels = torch.where(better, sub_idx + start, labels)
    min_dist = (x_sq - best_score).clamp_min_(0.0)
    return labels, min_dist


def _init_centroids(
    x: torch.Tensor,
    k: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Fast k-means++ for moderate k; uniform sampling without replacement for very large k."""
    n, d = x.shape
    if k >= n:
        idx = torch.arange(n, device=x.device)
        if k > n:
            extra = torch.randint(0, n, (k - n,), generator=gen, device=x.device)
            idx = torch.cat([idx, extra])
        return x[idx].clone()

    # For very large k (e.g. iNat 8142), k-means++ is O(n*k); random init + revival is much faster.
    if k > 512 or n * k > 25_000_000:
        perm = torch.randperm(n, generator=gen, device=x.device)[:k]
        return x[perm].clone()

    # Subsample candidates for fast k-means++ when n is large
    pool = x
    if n > 16384:
        pool_idx = torch.randperm(n, generator=gen, device=x.device)[:16384]
        pool = x[pool_idx]
    m = pool.shape[0]
    pool_sq = (pool * pool).sum(dim=1)

    # Greedy k-means++ (matching sklearn's n_local_trials = 2 + int(log(k)))
    n_local_trials = 2 + int(math.log(max(k, 2)))
    centroids = torch.empty((k, d), device=x.device, dtype=x.dtype)
    first = int(torch.randint(0, m, (1,), generator=gen, device=x.device).item())
    centroids[0] = pool[first]
    min_dist = (pool_sq + pool_sq[first] - 2.0 * (pool @ centroids[0])).clamp_min_(0.0)

    for j in range(1, k):
        total = min_dist.sum()
        if not torch.isfinite(total) or total <= 1e-12:
            pick = int(torch.randint(0, m, (1,), generator=gen, device=x.device).item())
            c_new = pool[pick]
            dist_new = (pool_sq + pool_sq[pick] - 2.0 * (pool @ c_new)).clamp_min_(0.0)
            min_dist = torch.minimum(min_dist, dist_new)
            centroids[j] = c_new
            continue
        probs = min_dist / total
        cand_ids = torch.multinomial(probs, n_local_trials, replacement=True, generator=gen)
        cands = pool[cand_ids]  # (T, D)
        cand_sq = pool_sq[cand_ids]  # (T,)
        # (T, M) squared distances from each candidate to pool
        cand_dists = (pool_sq.unsqueeze(0) + cand_sq.unsqueeze(1) - 2.0 * (cands @ pool.t())).clamp_min_(0.0)
        new_min = torch.minimum(min_dist.unsqueeze(0), cand_dists)
        potentials = new_min.sum(dim=1)
        best_trial = int(potentials.argmin().item())
        centroids[j] = cands[best_trial]
        min_dist = new_min[best_trial]
    return centroids


class EMeans:
    """Drop-in sklearn-compatible PyTorch GPU/CPU e-means clusterer."""

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        n_init: int | str = 3,
        max_iter: int = 300,
        n_epochs: int = 5,
        batch_size: int | None = None,
        alpha_init: float | None = None,
        random_state: int | None = 0,
        device: str | torch.device | None = None,
        **_ignored: Any,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.n_init = 3 if n_init == "auto" else max(1, min(int(n_init), 5))
        self.max_iter = int(max_iter)
        self.n_epochs = max(2, int(n_epochs))
        self.batch_size = batch_size
        self.alpha_init = alpha_init
        self.random_state = 0 if random_state is None else int(random_state)
        self.device = device
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = float("inf")

    def _resolve_device(self) -> torch.device:
        if self.device is not None:
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _auto_hyperparams(self, n: int, k: int) -> tuple[int, float, int]:
        """Compute (batch_size, alpha_0, n_epochs) via empirical scaling rules."""
        n_epochs = self.n_epochs
        if self.batch_size is not None:
            bs = max(1, min(int(self.batch_size), n))
        else:
            # Target ~10-25 mini-batches per epoch, enough points per batch to cover clusters.
            raw = max(256, min(4096, max(k * 4, n // 16)))
            # Round to nearest power of 2 for GPU matmul efficiency
            pow2 = 1 << int(round(math.log2(max(raw, 1))))
            bs = max(1, min(pow2, n))
            if bs == n and n > 512:
                bs = max(256, n // 4)

        steps_per_epoch = max(1, math.ceil(n / bs))
        total_steps = steps_per_epoch * n_epochs
        if self.alpha_init is not None:
            alpha_0 = float(self.alpha_init)
        else:
            # Scale alpha_0 so EMA window spans ~2-4x effective passes early, decaying 10x via cosine.
            alpha_0 = min(0.5, max(0.05, 3.0 / max(steps_per_epoch, 1)))
            if total_steps <= 4:
                alpha_0 = 0.5
        return bs, alpha_0, n_epochs

    @torch.no_grad()
    def _fit_single(
        self,
        x: torch.Tensor,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        n, d = x.shape
        k = self.n_clusters
        dev = x.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)

        bs, alpha_0, n_epochs = self._auto_hyperparams(n, k)
        alpha_min = 0.1 * alpha_0

        centroids = _init_centroids(x, k, gen)
        running_sum = centroids.clone()
        running_count = torch.ones((k,), device=dev, dtype=x.dtype)

        steps_per_epoch = max(1, math.ceil(n / bs))
        total_steps = steps_per_epoch * n_epochs
        step = 0
        eps = 1e-8
        data_std = float(x.std().clamp_min(1e-4).item())

        for ep in range(n_epochs):
            perm = torch.randperm(n, generator=gen, device=dev)
            epoch_counts = torch.zeros((k,), device=dev, dtype=torch.long)

            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                xb = x[idx]
                c_sq = (centroids * centroids).sum(dim=1)
                lbl, _ = _nearest_chunked(xb, centroids, c_sq)

                # Batch sums and counts
                batch_counts = torch.bincount(lbl, minlength=k).to(x.dtype)
                epoch_counts += batch_counts.long()
                batch_sums = torch.zeros((k, d), device=dev, dtype=x.dtype)
                batch_sums.index_add_(0, lbl, xb)

                # Cosine decay step size
                progress = step / max(total_steps - 1, 1)
                alpha = alpha_min + 0.5 * (alpha_0 - alpha_min) * (1.0 + math.cos(math.pi * progress))
                step += 1

                # EMA update (S <- (1-a)S + a*s, N <- (1-a)N + a*n)
                running_sum.mul_(1.0 - alpha).add_(batch_sums, alpha=alpha)
                running_count.mul_(1.0 - alpha).add_(batch_counts, alpha=alpha)

                active = running_count > eps
                if active.any():
                    centroids[active] = running_sum[active] / running_count[active].unsqueeze(1)

            # Dead-cluster revival (split large donor clusters proportionally to size)
            if ep < n_epochs - 1:
                dead = torch.nonzero(epoch_counts == 0, as_tuple=False).squeeze(-1)
                if dead.numel() > 0:
                    donor_weights = (epoch_counts - 1).clamp_min(0).to(torch.float32)
                    if donor_weights.sum() > 0:
                        donors = torch.multinomial(
                            donor_weights,
                            dead.numel(),
                            replacement=True,
                            generator=gen,
                        )
                        jitter = torch.randn((dead.numel(), d), generator=gen, device=dev, dtype=x.dtype) * (
                            1e-3 * data_std
                        )
                        donor_centers = centroids[donors]
                        centroids[dead] = donor_centers + jitter
                        # Halve donor mass across donor and revived slot
                        half_n = (running_count[donors] * 0.5).clamp_min(1e-3)
                        running_count[dead] = half_n
                        running_sum[dead] = centroids[dead] * half_n.unsqueeze(1)
                        # Note: if same donor picked multiple times, scale safely
                        uniq_donors = torch.unique(donors)
                        running_count[uniq_donors] *= 0.5
                        running_sum[uniq_donors] = centroids[uniq_donors] * running_count[uniq_donors].unsqueeze(1)

        # Last-epoch exact finalization (fast batched Lloyd passes until convergence)
        assign_bs = max(bs, 4096)
        prev_labels: torch.Tensor | None = None
        labels = torch.empty((n,), device=dev, dtype=torch.long)
        inertia = float("inf")
        max_final = min(20, max(5, self.max_iter // 15))
        for _ in range(max_final):
            c_sq = (centroids * centroids).sum(dim=1)
            new_sums = torch.zeros((k, d), device=dev, dtype=x.dtype)
            new_counts = torch.zeros((k,), device=dev, dtype=x.dtype)
            cur_inertia = 0.0
            for start in range(0, n, assign_bs):
                end = min(start + assign_bs, n)
                xb = x[start:end]
                lbl, dist = _nearest_chunked(xb, centroids, c_sq)
                labels[start:end] = lbl
                cur_inertia += float(dist.sum().item())
                new_counts += torch.bincount(lbl, minlength=k).to(x.dtype)
                new_sums.index_add_(0, lbl, xb)
            inertia = cur_inertia
            active = new_counts > 0
            if active.any():
                centroids[active] = new_sums[active] / new_counts[active].unsqueeze(1)
            if prev_labels is not None and torch.equal(labels, prev_labels):
                break
            prev_labels = labels.clone()

        # Recompute final labels/inertia against finalized centroids
        c_sq = (centroids * centroids).sum(dim=1)
        inertia = 0.0
        for start in range(0, n, assign_bs):
            end = min(start + assign_bs, n)
            lbl, dist = _nearest_chunked(x[start:end], centroids, c_sq)
            labels[start:end] = lbl
            inertia += float(dist.sum().item())

        return centroids, labels, inertia

    @torch.no_grad()
    def fit(self, X: Any) -> "EMeans":
        dev = self._resolve_device()
        x_np = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        if x_np.ndim != 2:
            raise ValueError(f"Expected 2D array for EMeans, got shape {x_np.shape}")
        if self.n_clusters <= 0 or x_np.shape[0] < self.n_clusters:
            raise ValueError(
                f"Need n_samples >= n_clusters > 0, got n={x_np.shape[0]}, k={self.n_clusters}"
            )

        x = torch.from_numpy(x_np).to(dev)
        best_inertia = float("inf")
        best_centroids: torch.Tensor | None = None
        best_labels: torch.Tensor | None = None

        for r in range(self.n_init):
            c, lbl, inertia = self._fit_single(x, seed=self.random_state + r * 1009)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centroids = c
                best_labels = lbl

        assert best_centroids is not None and best_labels is not None
        self.cluster_centers_ = best_centroids.detach().cpu().numpy().astype(np.float32)
        self.labels_ = best_labels.detach().cpu().numpy().astype(np.int64)
        self.inertia_ = best_inertia
        return self

    @torch.no_grad()
    def predict(self, X: Any) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("EMeans must be fitted before calling predict()")
        dev = self._resolve_device()
        x_np = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        c = torch.from_numpy(self.cluster_centers_).to(dev)
        c_sq = (c * c).sum(dim=1)
        n = x_np.shape[0]
        out = np.empty((n,), dtype=np.int64)
        chunk = 8192
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            xb = torch.from_numpy(x_np[start:end]).to(dev)
            lbl, _ = _nearest_chunked(xb, c, c_sq)
            out[start:end] = lbl.cpu().numpy()
        return out

    def fit_predict(self, X: Any) -> np.ndarray:
        self.fit(X)
        assert self.labels_ is not None
        return self.labels_
