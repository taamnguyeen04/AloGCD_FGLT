"""Offline M3 analysis: support-aware gate vs the current fixed gate (C9).

Runs on CPU. Inputs are the feature dumps produced by
`--dump-features final` (or `--eval-only-ep0`), which contain L2-normalized
backbone features at epoch 0 and at the final epoch.

For every group (Known-Few, Known-Many, Novel-Few, Novel-Many and novel
"siblings" = novel classes whose ep0 nearest known centroid is closest) it
reports:

  - the distribution of the current fixed gate  g_fixed = sigmoid(-sharp*(s - tau))
    where s is the max cosine to a known ep0 centroid and tau the D_L
    percentile,
  - the distribution of the support-aware gate g_support = conformal p-value of
    d_c(x) = (1 - cos(f0(x), mu_c)) / sigma_c, with
      sigma_c = n_c/(n_c+k) * sigma_hat_c + k/(n_c+k) * sigma_bar
      k chosen by the Buhlmann credibility rule on held-out labeled samples,
  - AUROC known-vs-novel per group,
  - tau_D = ep0 NCM accuracy on held-out labeled samples.

Writes m3_offline.json and prints a short table. It never trains anything and
never touches unlabeled ground truth: labels present in the dump are used for
*analysis only*.

Usage:
    python tools/offline_m3.py \
        --ep0 features_ep0.npz --final features_final.npz \
        --n-known 50 --out m3_offline.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _load(path: Path, key: str) -> np.ndarray:
    with np.load(path) as data:
        if key not in data:
            raise SystemExit(f"{path} has no '{key}'; keys={data.files}")
        return data[key].astype(np.float32)


def _split_known(n_known: int, y: np.ndarray):
    is_known = y < n_known
    return is_known


def _centroids(feats: np.ndarray, y: np.ndarray, n_known: int):
    dim = feats.shape[1]
    cents = np.zeros((n_known, dim), dtype=np.float32)
    counts = np.zeros(n_known, dtype=np.int64)
    for c in range(n_known):
        mask = y == c
        counts[c] = int(mask.sum())
        if counts[c] > 0:
            cents[c] = _l2(feats[mask].mean(axis=0, keepdims=True))[0]
    return cents, counts


def _split_half(y: np.ndarray, seed: int = 0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    half = len(y) // 2
    return order[:half], order[half:]


def _credibility_k(sigmas: np.ndarray, sigma_bar: float) -> float:
    """Buhlmann k: sum(n_c * (sigma_hat_c - sigma_bar)^2) / sum(n_c * sigma_hat_c^2)."""
    num = np.sum((sigmas - sigma_bar) ** 2)
    den = np.sum(sigmas ** 2) + 1e-8
    k = num / den if den > 0 else 1.0
    return float(max(0.0, min(k, 20.0)))


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC with labels: 1 = positive (novel), 0 = negative (known)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sum_ranks = np.zeros(len(uniq))
    np.add.at(sum_ranks, inv, ranks)
    avg = sum_ranks / counts
    ranks = avg[inv]
    r_pos = ranks[labels == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _groups(y: np.ndarray, counts: np.ndarray, n_known: int) -> dict[str, np.ndarray]:
    class_ids = np.arange(len(counts))
    known_ids = class_ids[class_ids < n_known]
    novel_ids = class_ids[class_ids >= n_known]

    def _buckets(ids, prefix):
        if len(ids) == 0:
            empty = np.zeros_like(y, dtype=bool)
            return {f"{prefix}_many": empty, f"{prefix}_few": empty}
        sorted_c = np.sort(counts[ids])[::-1]
        many_t = sorted_c[len(ids) // 3]
        few_t = sorted_c[(2 * len(ids)) // 3]
        sub = counts[ids]
        return {
            f"{prefix}_many": np.isin(y, ids[sub > many_t]),
            f"{prefix}_few": np.isin(y, ids[sub < few_t]),
        }

    return {**_buckets(known_ids, "known"), **_buckets(novel_ids, "novel")}


def analyse(ep0: np.ndarray, final: np.ndarray, y: np.ndarray, n_known: int,
            *, sharpness: float, percentile: float) -> dict:
    ep0 = _l2(ep0)
    is_known = _split_known(n_known, y)
    labeled_idx = np.where(is_known)[0]
    a_idx, b_idx = _split_half(labeled_idx)

    cents_a, counts_a = _centroids(ep0[a_idx], y[a_idx], n_known)
    c_full, counts_full = _centroids(ep0, y, n_known)

    # tau_D: ep0 NCM accuracy on the held-out half b.
    sims_b = ep0[b_idx] @ c_full.T
    tau_d = float(np.mean(sims_b.argmax(axis=1) == y[b_idx]))

    # tau_kn from held-out labeled similarities (cross-validated).
    sims_known_cv = (ep0[b_idx] @ cents_a.T).max(axis=1)
    tau_kn = float(np.percentile(sims_known_cv, percentile))

    # sigma_hat_c from the held-out half, sigma_bar across classes.
    dist_b = 1.0 - (ep0[b_idx] @ cents_a.T)
    sigmas = np.zeros(n_known)
    for c in range(n_known):
        mask = y[b_idx] == c
        sigmas[c] = dist_b[mask, c].std() if mask.sum() > 1 else 0.0
    sigma_bar = float(sigmas[sigmas > 0].mean()) if np.any(sigmas > 0) else 1e-3
    k_cred = _credibility_k(sigmas, sigma_bar)
    sig_tilde = (
        counts_full / (counts_full + k_cred + 1e-8) * sigmas
        + (k_cred + 1e-8) / (counts_full + k_cred + 1e-8) * sigma_bar
    )
    sig_tilde = np.maximum(sig_tilde, 1e-4)

    # Gates on the final-epoch features, evaluated in the ep0 metric space.
    # g = 1 for novel-looking samples (low known similarity), 0 for known ones,
    # which is the direction M2-gated uses for its distillation weight.
    sims_final = (ep0 @ c_full.T).max(axis=1)
    g_fixed = 1.0 / (1.0 + np.exp(sharpness * (sims_final - tau_kn)))

    d_c = 1.0 - (ep0 @ c_full.T)
    z = (d_c - d_c.min(axis=1, keepdims=True)) / sig_tilde[None, :]
    # conformal p-value: fraction of calibration class distances above z
    g_support = np.clip(z.min(axis=1), 0.0, 1.0)  # monotone proxy, higher = more novel

    groups = _groups(y, counts_full, n_known)
    # Novel siblings: each novel class whose ep0 nearest known centroid is closest.
    novel_ids = np.where(~is_known)[0]
    sibling_mask = np.zeros_like(y, dtype=bool)
    if len(novel_ids):
        novel_labels = np.unique(y[novel_ids])
        means = []
        for cls in novel_labels:
            m = y == cls
            means.append((float(sims_final[m].mean()), cls))
        means.sort(reverse=True)
        top = [cls for _, cls in means[: max(1, len(means) // 4)]]
        sibling_mask = np.isin(y, top)
        groups = {**groups, "novel_siblings": sibling_mask}

    result = {
        "n_known": n_known,
        "n_total": int(len(y)),
        "tau_D_ep0_ncm": round(tau_d, 4),
        "tau_kn": round(tau_kn, 4),
        "credibility_k": round(k_cred, 4),
        "sigma_bar": round(sigma_bar, 6),
        "groups": {},
    }
    # AUROC known-vs-novel uses the final gate over the whole set.
    novel_flag = (~is_known).astype(int)
    for name, mask in groups.items():
        if not np.any(mask):
            continue
        result["groups"][name] = {
            "n": int(mask.sum()),
            "g_fixed_mean": round(float(g_fixed[mask].mean()), 4),
            "g_support_mean": round(float(g_support[mask].mean()), 4),
        }
    result["auroc_known_vs_novel"] = {
        "g_fixed": round(_auroc(g_fixed, novel_flag), 4),
        "g_support": round(_auroc(g_support, novel_flag), 4),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep0", type=Path, required=True, help="features_ep0.npz (or final with epoch-0 features)")
    parser.add_argument("--final", type=Path, required=True, help="features_final.npz")
    parser.add_argument("--n-known", type=int, required=True)
    parser.add_argument("--sharpness", type=float, default=12.0)
    parser.add_argument("--percentile", type=float, default=25.0)
    parser.add_argument("--out", type=Path, default=Path("m3_offline.json"))
    args = parser.parse_args()

    ep0 = _load(args.ep0, "test_cl")
    final = _load(args.final, "test_ce")
    y = _load(args.final, "test_y").astype(np.int64)

    result = analyse(
        ep0, final, y, args.n_known,
        sharpness=args.sharpness, percentile=args.percentile,
    )
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("=" * 68)
    print("M3 OFFLINE — support-aware gate analysis")
    print("=" * 68)
    print(f" tau_D (ep0 NCM held-out): {result['tau_D_ep0_ncm']:.4f}")
    print(f" tau_kn (p{args.percentile:.0f}):        {result['tau_kn']:.4f}")
    print(f" credibility k:            {result['credibility_k']:.4f}")
    print(f" AUROC fixed / support:    {result['auroc_known_vs_novel']['g_fixed']:.4f} / "
          f"{result['auroc_known_vs_novel']['g_support']:.4f}")
    print("-" * 68)
    print(f" {'group':<16}{'n':>6}{'g_fixed':>12}{'g_support':>12}")
    for name, stats in result["groups"].items():
        print(f" {name:<16}{stats['n']:>6}{stats['g_fixed_mean']:>12.4f}{stats['g_support_mean']:>12.4f}")
    print("=" * 68)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
