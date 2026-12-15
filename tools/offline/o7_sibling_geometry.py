"""O7 (CPU): anatomy of the FRAGILE Novel classes and their Known siblings.

O1/O6 showed that most of the run-to-run spread of Novel accuracy comes from a
few tail Novel classes that sit next to their ep0-nearest Known class and are
merged into it in some runs but not in others. O7 asks WHY, on the features
o0_extract already wrote (no GPU, no checkpoint):

  A. Fragility  - per-class K-means accuracy in every run (same K-means as O1:
                  sklearn, the same seeds and n_init, joint Hungarian), range
                  across runs, the fragile set (range >= --fragile-range).
  B. Pair geometry, for every Novel class n and its ep0-nearest Known class k:
                  d        = 1 - cos(centroid_n, centroid_k)
                  spread_c = 1 - mean cos(x, centroid_c)          (c = n, k)
                  sep      = d / (spread_n + spread_k)
                  ov_nk    = share of n's images nearer to centroid_k than to
                             their own centroid (ov_kn the other way)
                  knn_c    = 10-NN label purity of class c (local separability)
  C. Within-class test: across the runs, when the SAME class is merged vs
     separated, which of d / spread_n / spread_k moved? Pooled Spearman of
     run-to-run deviations (class mean removed), with a permutation p-value.
  D. Between-class test: which classes are fragile (ep0 distance, train count).
  E. K-means budget: with k = #classes, every merged pair (two classes whose
     largest cluster is the same) frees a centroid that lands on part of some
     other class (an "orphan" cluster). Who merges, who gets split, and are the
     split classes the diffuse ones?
  F. Part / concat vs CLS on the fragile pairs (runs that have part features).

Ground truth is used for diagnosis only.

Example:
  python tools/offline/o7_sibling_geometry.py --runs K_dlogit=D:/pt_v7/eval9/feats/K_dlogit_test.npz ... ^
      --ep0 D:/pt_v7/eval9/feats/ep0_test.npz --out D:/pt_v7/eval9/o7/test
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from o1_leak_anatomy import _features, class_means
from pt_offline_common import hungarian_map, load_npz


# ------------------------------------------------------------------ geometry
def spreads(x: np.ndarray, y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    s = np.full(mu.shape[0], np.nan)
    for c in range(mu.shape[0]):
        sel = y == c
        if sel.any():
            s[c] = 1.0 - float(np.mean(x[sel] @ mu[c]))
    return s


def knn_purity(x: np.ndarray, y: np.ndarray, num_classes: int, k: int = 10, chunk: int = 1024) -> np.ndarray:
    """Per class: mean share of each image's k nearest neighbours (cosine, self excluded) with the same label."""
    xf = np.ascontiguousarray(x, dtype=np.float32)
    per_sample = np.empty(len(y), dtype=np.float64)
    for i in range(0, len(y), chunk):
        sims = xf[i:i + chunk] @ xf.T
        rows = np.arange(sims.shape[0])
        sims[rows, i + rows] = -np.inf
        idx = np.argpartition(-sims, k, axis=1)[:, :k]
        per_sample[i:i + chunk] = np.mean(y[idx] == y[i:i + chunk, None], axis=1)
    out = np.full(num_classes, np.nan)
    for c in range(num_classes):
        if (y == c).any():
            out[c] = float(per_sample[y == c].mean())
    return out


def pair_geometry(x: np.ndarray, y: np.ndarray, mu: np.ndarray, spread: np.ndarray, n: int, k: int) -> dict:
    d = 1.0 - float(mu[n] @ mu[k])
    xn, xk = x[y == n], x[y == k]
    ov_nk = float(np.mean(xn @ mu[k] > xn @ mu[n])) if len(xn) else np.nan
    ov_kn = float(np.mean(xk @ mu[n] > xk @ mu[k])) if len(xk) else np.nan
    return {"d": d, "spread_n": float(spread[n]), "spread_k": float(spread[k]),
            "sep": d / max(float(spread[n] + spread[k]), 1e-12), "ov_nk": ov_nk, "ov_kn": ov_kn}


# ------------------------------------------------------------------- K-means
def kmeans_labels(x: np.ndarray, num_classes: int, seed: int, n_init: int) -> np.ndarray:
    from prototail_gcd.utils.kmeans_backend import fit_predict_kmeans

    return fit_predict_kmeans(np.ascontiguousarray(x, dtype=np.float32), num_classes, seed=seed,
                              backend="sklearn_cpu", n_init=n_init, max_iter=300)


def per_class_acc(y: np.ndarray, pred: np.ndarray, num_classes: int) -> np.ndarray:
    mapping = hungarian_map(y, pred)
    mapped = np.asarray([mapping.get(int(c), -1) for c in pred])
    return np.asarray([100.0 * np.mean(mapped[y == c] == c) if (y == c).any() else np.nan for c in range(num_classes)])


def budget_events(y: np.ndarray, pred: np.ndarray, num_classes: int) -> tuple[list[tuple[int, ...]], list[tuple[int, float]]]:
    """Merged groups (classes whose largest cluster is the same) and orphan clusters (largest cluster of no
    class) with the class that dominates them and the share of that class they hold."""
    n_clu = int(pred.max()) + 1
    conf = np.zeros((n_clu, num_classes), dtype=np.int64)
    np.add.at(conf, (pred, y), 1)
    present = conf.sum(axis=0) > 0
    home = np.where(present, conf.argmax(axis=0), -1)
    merged = []
    for j in range(n_clu):
        cls = tuple(int(c) for c in np.flatnonzero(home == j))
        if len(cls) >= 2:
            merged.append(cls)
    orphans = []
    for j in range(n_clu):
        if conf[j].sum() > 0 and not (home == j).any():
            m = int(conf[j].argmax())
            orphans.append((m, float(conf[j, m] / max(conf[:, m].sum(), 1))))
    return merged, orphans


# ------------------------------------------------------------------ statistics
def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(spearmanr(a[ok], b[ok]).correlation)


def within_class(acc: np.ndarray, metric: np.ndarray, classes: list[int], n_perm: int = 1000,
                 seed: int = 0) -> tuple[float, float, int]:
    """acc, metric: [runs, classes]. Pooled Spearman of deviations from each class's own mean across runs,
    p-value by permuting the runs within each class."""
    a = acc[:, classes] - np.nanmean(acc[:, classes], axis=0, keepdims=True)
    m = metric[:, classes] - np.nanmean(metric[:, classes], axis=0, keepdims=True)
    rho = spearman(a.ravel(), m.ravel())
    if not np.isfinite(rho):
        return rho, float("nan"), int(np.isfinite(a).sum())
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        mp = np.stack([rng.permutation(m[:, j]) for j in range(m.shape[1])], axis=1)
        hits += abs(spearman(a.ravel(), mp.ravel())) >= abs(rho)
    return rho, (hits + 1) / (n_perm + 1), int(np.isfinite(a).sum())


def _fmt(v, nd=3) -> str:
    return "nan" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


# ---------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="tag=path.npz (same split for all)")
    parser.add_argument("--ep0", type=Path, required=True, help="pretrained npz of the same split (defines siblings)")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--fragile-range", type=float, default=30.0)
    parser.add_argument("--knn", type=int, default=10)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    e0 = load_npz(args.ep0)
    y = e0["y"].astype(np.int64)
    num_known = int(e0["num_known"])
    counts = e0["class_counts"].astype(np.int64)
    C = counts.size
    novel = list(range(num_known, C))
    runs = {}
    for item in args.runs:
        tag, path = item.split("=", 1)
        d = load_npz(Path(path))
        if not np.array_equal(d["sid"], e0["sid"]) or not np.array_equal(d["y"], y):
            raise SystemExit(f"{tag}: not the same images/order as ep0")
        runs[tag] = d
    tags = list(runs)

    # siblings at ep0
    mu0 = class_means(e0["cl"], y, C)
    sims0 = mu0[num_known:] @ mu0[:num_known].T
    sib = {n: int(np.argmax(sims0[n - num_known])) for n in novel}
    sp0 = spreads(e0["cl"], y, mu0)
    geo0 = {n: pair_geometry(e0["cl"], y, mu0, sp0, n, sib[n]) for n in novel}
    knn0 = knn_purity(e0["cl"], y, C, args.knn)

    # per run: K-means accuracy + budget events, geometry in cl / part / concat
    acc = np.full((len(tags), C), np.nan)
    geo = {f: np.full((len(tags), C, 6), np.nan) for f in ("cl", "part", "concat")}
    knn = np.full((len(tags), C), np.nan)
    merges, orphans = [], []
    for r, tag in enumerate(tags):
        d = runs[tag]
        x = d["cl"]
        accs = []
        for s in seeds:
            pred = kmeans_labels(x, C, s, args.n_init)
            accs.append(per_class_acc(y, pred, C))
            mg, orph = budget_events(y, pred, C)
            merges += [(tag, s, g) for g in mg]
            orphans += [(tag, s, m, frac) for m, frac in orph]
        acc[r] = np.mean(accs, axis=0)
        knn[r] = knn_purity(x, y, C, args.knn)
        for f in ("cl", "part", "concat"):
            if f == "part":
                if "part_pooled" not in d:
                    continue
                xf = d["part_pooled"]
            else:
                if f == "concat" and "part_pooled" not in d:
                    continue
                xf = _features(d, f)
            mu = class_means(xf, y, C)
            spr = spreads(xf, y, mu)
            for n in novel:
                g = pair_geometry(xf, y, mu, spr, n, sib[n])
                geo[f][r, n] = [g["d"], g["spread_n"], g["spread_k"], g["sep"], g["ov_nk"], g["ov_kn"]]
        print(f"[{tag}] Novel acc {np.nanmean(acc[r, novel]):.2f}  merged groups/seed "
              f"{sum(1 for t, _, _ in merges if t == tag) / len(seeds):.1f}", flush=True)

    keys = ["d", "spread_n", "spread_k", "sep", "ov_nk", "ov_kn"]
    rng_acc = np.nanmax(acc, axis=0) - np.nanmin(acc, axis=0)
    fragile = [n for n in novel if rng_acc[n] >= args.fragile_range]
    stable = [n for n in novel if n not in fragile]

    # ---- pairs.csv
    with (args.out / "pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "novel", "sibling", "train_n", "train_k", "fragile", "acc_n", "acc_k", "knn_n", "knn_k"]
                   + [f"{f}_{k}" for f in ("cl", "part", "concat") for k in keys])
        for n in novel:
            k = sib[n]
            w.writerow(["ep0", n, k, counts[n], counts[k], int(n in fragile), "", "", _fmt(knn0[n]), _fmt(knn0[k])]
                       + [_fmt(geo0[n][kk], 4) for kk in keys] + [""] * 12)
            for r, tag in enumerate(tags):
                w.writerow([tag, n, k, counts[n], counts[k], int(n in fragile), _fmt(acc[r, n], 2), _fmt(acc[r, k], 2),
                            _fmt(knn[r, n]), _fmt(knn[r, k])]
                           + [_fmt(geo[f][r, n, i], 4) for f in ("cl", "part", "concat") for i in range(6)])

    # ---- C. within-class
    def metric(f, i):
        return geo[f][:, :, i]
    wc = {}
    for name, cls in (("fragile", fragile), ("all_novel", novel)):
        if not cls:
            continue
        wc[name] = {}
        for i, kname in enumerate(keys):
            rho, p, nobs = within_class(acc, metric("cl", i), cls, args.n_perm)
            wc[name][kname] = {"rho": round(rho, 3), "p": round(p, 4), "n": nobs}
        rho, p, nobs = within_class(acc, knn, cls, args.n_perm)
        wc[name]["knn_n"] = {"rho": round(rho, 3), "p": round(p, 4), "n": nobs}
        sib_knn = np.stack([knn[:, sib[n]] if n in sib else np.full(len(tags), np.nan) for n in range(C)], axis=1)
        rho, p, nobs = within_class(acc, sib_knn, cls, args.n_perm)
        wc[name]["knn_k"] = {"rho": round(rho, 3), "p": round(p, 4), "n": nobs}

    per_class = {}
    for n in fragile:
        per_class[n] = {kname: round(spearman(acc[:, n], geo["cl"][:, n, i]), 2) for i, kname in enumerate(keys)}
        per_class[n]["knn_n"] = round(spearman(acc[:, n], knn[:, n]), 2)

    # ---- D. between-class
    mean_acc = np.nanmean(acc, axis=0)
    between = {}
    feats0 = {"ep0_d": [geo0[n]["d"] for n in novel], "ep0_sep": [geo0[n]["sep"] for n in novel],
              "ep0_ov_nk": [geo0[n]["ov_nk"] for n in novel], "log_train_n": list(np.log(counts[novel])),
              "log_train_k": [np.log(counts[sib[n]]) for n in novel], "ep0_knn_n": list(knn0[novel])}
    for fname, vals in feats0.items():
        v = np.asarray(vals, dtype=float)
        between[fname] = {"vs_mean_acc": round(spearman(v, mean_acc[novel]), 3),
                          "vs_range": round(spearman(v, rng_acc[novel]), 3)}

    # ---- ep0 -> final changes
    change = {}
    for name, cls in (("fragile", fragile), ("stable", stable)):
        if not cls:
            continue
        change[name] = {}
        for i, kname in enumerate(keys):
            base = np.asarray([geo0[n][kname] for n in cls])
            fin = geo["cl"][:, cls, i]
            change[name][kname] = {"ep0": round(float(np.median(base)), 4), "final": round(float(np.nanmedian(fin)), 4)}

    # ---- E. K-means budget
    n_rs = len(tags) * len(seeds)
    pair_counter = Counter()
    kinds = Counter()
    for _, _, g in merges:
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                i, j = sorted((g[a], g[b]))
                pair_counter[(i, j)] += 1
                ki, kj = i < num_known, j < num_known
                if ki and kj:
                    kinds["Known-Known"] += 1
                elif not ki and not kj:
                    kinds["Novel-Novel"] += 1
                else:
                    nn_, kk_ = (j, i) if ki else (i, j)
                    kinds["Novel-Known (ep0 sibling)" if sib.get(nn_) == kk_ else "Novel-Known (other)"] += 1
    orphan_counter = Counter(m for _, _, m, _ in orphans)
    # spread percentile of orphan classes, per run, in cl space
    spr_cache = {}
    pct = []
    for tag, _, m, _ in orphans:
        if tag not in spr_cache:
            x = runs[tag]["cl"]
            spr_cache[tag] = spreads(x, y, class_means(x, y, C))
        spr = spr_cache[tag]
        pct.append(float(np.mean(spr[np.isfinite(spr)] <= spr[m])))
    orphan_top_quartile = float(np.mean(np.asarray(pct) >= 0.75)) if pct else float("nan")
    with (args.out / "merges.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class_a", "class_b", "times", "share_of_run_seeds", "a_known", "b_known", "is_ep0_sibling_pair"])
        for (i, j), cnt in pair_counter.most_common():
            sibling = (j >= num_known and i < num_known and sib.get(j) == i)
            w.writerow([i, j, cnt, round(cnt / n_rs, 3), int(i < num_known), int(j < num_known), int(sibling)])
    with (args.out / "orphans.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "known", "train_count", "times", "share_of_run_seeds"])
        for m, cnt in orphan_counter.most_common():
            w.writerow([m, int(m < num_known), counts[m], cnt, round(cnt / n_rs, 3)])

    # ---- F. part / concat vs CLS on fragile pairs
    part_cmp = {}
    for f in ("part", "concat"):
        have = [r for r in range(len(tags)) if np.isfinite(geo[f][r, novel, 4]).any()]
        if not have or not fragile:
            continue
        rows = []
        for r in have:
            ov_cl = np.nanmedian(geo["cl"][r, fragile, 4])
            ov_f = np.nanmedian(geo[f][r, fragile, 4])
            sep_cl = np.nanmedian(geo["cl"][r, fragile, 3])
            sep_f = np.nanmedian(geo[f][r, fragile, 3])
            rows.append({"run": tags[r], "ov_nk_cl": round(float(ov_cl), 3), f"ov_nk_{f}": round(float(ov_f), 3),
                         "sep_cl": round(float(sep_cl), 3), f"sep_{f}": round(float(sep_f), 3)})
        better = sum(1 for row in rows if row[f"ov_nk_{f}"] <= row["ov_nk_cl"] - 0.05)
        part_cmp[f] = {"runs": rows, "runs_where_better_by_0.05": better, "n_runs": len(rows)}

    # ---- verdicts (thresholds are choices, written into the report)
    verdict = []
    wf = wc.get("fragile", {})
    drivers = {k: wf[k]["rho"] for k in ("d", "spread_n", "spread_k") if k in wf and np.isfinite(wf[k]["rho"])}
    if drivers:
        # higher acc should go with larger d, smaller spreads -> compare signed strength
        strength = {"d": drivers.get("d", 0.0), "spread_n": -drivers.get("spread_n", 0.0),
                    "spread_k": -drivers.get("spread_k", 0.0)}
        best = max(strength, key=strength.get)
        others = sorted((v for k, v in strength.items() if k != best), reverse=True)
        if strength[best] >= 0.3 and (not others or strength[best] - others[0] >= 0.1):
            label = {"d": "the two centroids come closer (centroid distance)",
                     "spread_n": "the tail Novel cluster becomes diffuse",
                     "spread_k": "the Known sibling cluster becomes wide"}[best]
            verdict.append(f"Merge driver (within-class, fragile): {label} (rho {strength[best]:+.2f}, sign-aligned).")
        else:
            verdict.append("Merge driver: no single geometry term dominates within class "
                           f"(sign-aligned rho: {', '.join(f'{k} {v:+.2f}' for k, v in strength.items())}).")
    if fragile:
        merged_knn = []
        for n in fragile:
            low = acc[:, n] <= np.nanmedian(acc[:, n])
            merged_knn.append(np.nanmedian(knn[low, n]))
        mk = float(np.nanmedian(merged_knn))
        if mk >= 0.8:
            verdict.append(f"In the runs where fragile classes do worse, their 10-NN purity stays {mk:.2f}: the features "
                           "still separate them locally; the loss happens in K-means' global partition (centroid budget).")
        else:
            verdict.append(f"In the runs where fragile classes do worse, their 10-NN purity is {mk:.2f}: the classes "
                           "really overlap in feature space.")
    if np.isfinite(orphan_top_quartile):
        verdict.append(f"Orphan clusters land on classes in the top spread quartile {100 * orphan_top_quartile:.0f}% of "
                       f"the time (25% expected by chance).")
    for f, pc in part_cmp.items():
        verdict.append(f"{f} vs CLS on fragile pairs: overlap lower by >= 0.05 in {pc['runs_where_better_by_0.05']}/"
                       f"{pc['n_runs']} runs.")

    report = {"runs": tags, "seeds": seeds, "fragile": fragile, "siblings": {str(n): sib[n] for n in novel},
              "range": {str(n): round(float(rng_acc[n]), 1) for n in novel},
              "within_class": wc, "per_fragile_class": {str(n): v for n, v in per_class.items()},
              "between_class": between, "ep0_to_final": change,
              "merge_kinds_per_run_seed": {k: round(v / n_rs, 2) for k, v in kinds.items()},
              "orphans_per_run_seed": round(len(orphans) / n_rs, 2),
              "orphan_top_spread_quartile_share": round(orphan_top_quartile, 3) if np.isfinite(orphan_top_quartile) else None,
              "part_vs_cls": part_cmp, "verdict": verdict}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- summary.md
    L = [f"# O7 fragile Novel classes and their Known siblings ({len(tags)} runs, K-means seeds {seeds})", ""]
    L += ["## Verdict", ""] + [f"- {v}" for v in verdict] + [""]
    L += [f"## A. Fragile Novel classes (accuracy range across runs >= {args.fragile_range:g} pp): {len(fragile)}/{len(novel)}", "",
          "| novel | train | sibling (ep0) | sibling train | mean acc | min | max | ep0 d | ep0 ov_nk | mean d | mean spread_n | mean spread_k |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in sorted(fragile, key=lambda c: -rng_acc[c]):
        L.append(f"| {n} | {counts[n]} | {sib[n]} | {counts[sib[n]]} | {np.nanmean(acc[:, n]):.1f} | {np.nanmin(acc[:, n]):.1f} | "
                 f"{np.nanmax(acc[:, n]):.1f} | {geo0[n]['d']:.3f} | {geo0[n]['ov_nk']:.2f} | {np.nanmean(geo['cl'][:, n, 0]):.3f} | "
                 f"{np.nanmean(geo['cl'][:, n, 1]):.3f} | {np.nanmean(geo['cl'][:, n, 2]):.3f} |")
    L += ["", "## C. Within class: what moves when the same class does worse (CLS features)", "",
          "Spearman between a class's accuracy and the metric, after removing each class's mean across runs "
          "(pooled over classes; p by permuting runs within class). Higher accuracy should go with larger d / sep, "
          "smaller spreads / overlaps, higher kNN purity.", "",
          "| classes | metric | rho | p | n |", "|---|---|---|---|---|"]
    for name, res in wc.items():
        for kname, v in res.items():
            L.append(f"| {name} | {kname} | {v['rho']:+.3f} | {v['p']:.4f} | {v['n']} |")
    if per_class:
        L += ["", f"Per fragile class (Spearman over the {len(tags)} runs, noisy):", "",
              "| novel | d | spread_n | spread_k | sep | ov_nk | ov_kn | knn_n |", "|---|---|---|---|---|---|---|---|"]
        for n, v in per_class.items():
            L.append(f"| {n} | " + " | ".join(f"{v[k]:+.2f}" if np.isfinite(v[k]) else "nan"
                                             for k in keys + ["knn_n"]) + " |")
    L += ["", "## D. Between classes: which classes are fragile", "",
          "| ep0 / count feature | rho with mean acc | rho with range |", "|---|---|---|"]
    for fname, v in between.items():
        L.append(f"| {fname} | {v['vs_mean_acc']:+.3f} | {v['vs_range']:+.3f} |")
    L += ["", "## ep0 -> final (median over pairs and runs, CLS)", "", "| classes | metric | ep0 | final |", "|---|---|---|---|"]
    for name, res in change.items():
        for kname, v in res.items():
            L.append(f"| {name} | {kname} | {v['ep0']} | {v['final']} |")
    L += ["", "## E. K-means centroid budget (k = number of classes)", "",
          f"- merged class groups per run x seed, by kind: {report['merge_kinds_per_run_seed']}",
          f"- orphan clusters per run x seed: {report['orphans_per_run_seed']}; landing on a top-quartile-spread class: "
          f"{_fmt(orphan_top_quartile * 100 if np.isfinite(orphan_top_quartile) else float('nan'), 0)}% (chance 25%)",
          "- most frequent merged pairs: " + ", ".join(
              f"{i}+{j} ({c / n_rs:.0%}{', sib' if (j >= num_known and i < num_known and sib.get(j) == i) else ''})"
              for (i, j), c in pair_counter.most_common(12)),
          "- classes most often split by an orphan cluster: " + ", ".join(
              f"{m} ({'K' if m < num_known else 'N'}, n={counts[m]}, {c / n_rs:.0%})" for m, c in orphan_counter.most_common(12))]
    if part_cmp:
        L += ["", "## F. Part / concat vs CLS on the fragile pairs (median over fragile classes)", ""]
        for f, pc in part_cmp.items():
            L += [f"| run | ov_nk CLS | ov_nk {f} | sep CLS | sep {f} |", "|---|---|---|---|---|"]
            for row in pc["runs"]:
                L.append(f"| {row['run']} | {row['ov_nk_cl']} | {row[f'ov_nk_{f}']} | {row['sep_cl']} | {row[f'sep_{f}']} |")
            L.append("")
    (args.out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(verdict), flush=True)


if __name__ == "__main__":
    main()
