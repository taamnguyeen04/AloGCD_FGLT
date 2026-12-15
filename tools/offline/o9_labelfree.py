"""O9 (CPU): do LABEL-FREE prototypes keep the leverage that O8 found with ground truth?

O8 compacted classes with their TRUE centroids and found large K-means gains
(compacting Novel classes, diffuse classes, pushing fragile Novel classes away
from their Known sibling). A training signal never sees Novel labels, so the
question that decides the design is: which label-free source of "where should
this sample be pulled" keeps how much of that gain, at the same dose?

Centres are built on the TRAIN features of the same run ('dist' npz: every train
image, labeled flag known) and applied to the evaluation split (test, or D_U):

  oracle_all_<lam>     GT class centroid of the evaluation split, every class (reference)
  oracle_novel_<lam>   the same, Novel classes only (reference = O8 compact_novel_all)
  oracle_repel_<beta>  GT: fragile Novel class pushed away from its ep0 Known sibling (reference)
  km_<lam>             nearest K-means centroid, k = #classes                 (plain pseudo-prototypes)
  sskm_<lam>           semi-supervised K-means, labeled images clamped to their class (E2/E3 style)
  km2x_<lam>, km3x_    K-means with k = 2x / 3x #classes                        (fine prototypes)
  knn_<lam>            mean of the 10 nearest train neighbours                   (local, no clustering)
  km2x_level           only km2x clusters wider than the median LABELED Known class are compacted,
                       down to that level                                      ("tail-aware" = spread-aware)
  knn_level            the same per sample, with the 10-NN mean as centre
  repel_<beta>         samples of km2x clusters with < 10% labeled images ("Novel-like") whose
                       centroid is close to a labeled-Known prototype are pushed away from it

Then K-means exactly as O1/O7/O8 (sklearn, k = #classes, n_init 10, joint
Hungarian) and deltas vs the unedited features. "Retention" = delta of a
label-free edit / delta of the GT reference at the same dose. Ground truth is
used for the references and the scoring only.

Example:
  python tools/offline/o9_labelfree.py --runs S_host_s0 S_host_s1 K_late21 --feats D:/pt_v7/eval9/feats ^
      --split test --o7-summary D:/pt_v7/eval9/o7/test/summary.json --out D:/pt_v7/eval9/o9/test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from o1_leak_anatomy import class_means
from o7_sibling_geometry import budget_events, kmeans_labels, per_class_acc, spreads
from o8_counterfactual import achieved, compact, repel
from pt_offline_common import load_npz


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def pull(x: np.ndarray, centers: np.ndarray, lam) -> np.ndarray:
    """x_i <- normalize(c_i + lam_i (x_i - c_i)); lam scalar or per-sample."""
    lam = np.asarray(lam, dtype=np.float64)
    if lam.ndim == 1:
        lam = lam[:, None]
    return _norm(centers + lam * (x - centers))


def centroids_from_labels(x: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    c = np.zeros((k, x.shape[1]))
    for j in range(k):
        sel = labels == j
        if sel.any():
            c[j] = x[sel].mean(axis=0)
    return _norm(c)


def kmeans_centroids(x: np.ndarray, k: int, seed: int = 0, n_init: int = 3) -> np.ndarray:
    lab = kmeans_labels(x, k, seed, n_init)
    return centroids_from_labels(x, lab, k)


def ss_kmeans(x: np.ndarray, y: np.ndarray, labeled: np.ndarray, num_known: int, k: int,
              iters: int = 20, seed: int = 0) -> np.ndarray:
    """Labeled images fixed to their class; Known centroids start at labeled means, the rest by k-means++ on
    the unlabeled images. Returns normalised centroids."""
    rng = np.random.default_rng(seed)
    cent = np.zeros((k, x.shape[1]))
    for c in range(num_known):
        sel = labeled & (y == c)
        cent[c] = x[sel].mean(axis=0) if sel.any() else x[rng.integers(len(x))]
    unl = np.flatnonzero(~labeled)
    pool = x[unl]
    d2 = np.min(2 - 2 * pool @ _norm(cent[:num_known]).T, axis=1).clip(1e-12)
    for c in range(num_known, k):
        i = rng.choice(len(pool), p=d2 / d2.sum())
        cent[c] = pool[i]
        d2 = np.minimum(d2, (2 - 2 * pool @ pool[i]).clip(1e-12))
    cent = _norm(cent)
    assign = np.empty(len(x), dtype=np.int64)
    assign[labeled] = y[labeled]
    for _ in range(iters):
        assign[unl] = np.argmax(x[unl] @ cent.T, axis=1)
        cent = centroids_from_labels(x, assign, k)
    return cent


def knn_means(target: np.ndarray, train: np.ndarray, k: int = 10, chunk: int = 1024,
              self_thresh: float = 0.9999) -> np.ndarray:
    """Normalised mean of each target sample's k nearest train neighbours (cosine); a train image identical to
    the target (the same image when the target split is inside train) is excluded."""
    tr = np.ascontiguousarray(train, dtype=np.float32)
    out = np.empty_like(target)
    for i in range(0, len(target), chunk):
        sims = target[i:i + chunk].astype(np.float32) @ tr.T
        sims[sims >= self_thresh] = -np.inf
        idx = np.argpartition(-sims, k, axis=1)[:, :k]
        out[i:i + chunk] = tr[idx].mean(axis=1)
    return _norm(out)


def spread_of(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return 1.0 - np.sum(x * centers, axis=1)


def build(train: dict, target: dict, fragile: list[int], siblings: dict[int, int], lams: list[float],
          betas: list[float], seed: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    xt, yt = train["cl"].astype(np.float64), train["y"].astype(np.int64)
    lab = train["labeled"].astype(bool) if "labeled" in train else np.zeros(len(yt), dtype=bool)
    x, y = target["cl"].astype(np.float64), target["y"].astype(np.int64)
    num_known = int(target["num_known"])
    C = int(target["class_counts"].size)
    novel = list(range(num_known, C))
    edits, purity = {"base": x}, {}

    # ---- GT references (same machinery as O8)
    mu = class_means(x, y, C)
    for lam in lams:
        edits[f"oracle_all_{lam:g}"] = compact(x, y, mu, {c: lam for c in range(C)})
        edits[f"oracle_novel_{lam:g}"] = compact(x, y, mu, {c: lam for c in novel})
    pairs = {n: siblings[n] for n in fragile if n in siblings}
    for beta in betas:
        edits[f"oracle_repel_{beta:g}"] = repel(x, y, mu, pairs, beta)

    # ---- label-free centres (built on train)
    known_proto = centroids_from_labels(xt[lab], yt[lab], num_known) if lab.any() else None
    if known_proto is not None:
        ref_level = float(np.median([spread_of(xt[lab & (yt == c)], known_proto[c][None, :]).mean()
                                     for c in range(num_known) if (lab & (yt == c)).any()]))
    else:
        ref_level = float("nan")
    cents = {"km": kmeans_centroids(xt, C, seed), "km2x": kmeans_centroids(xt, 2 * C, seed),
             "km3x": kmeans_centroids(xt, 3 * C, seed)}
    if lab.any():
        cents["sskm"] = ss_kmeans(xt, yt, lab, num_known, C, seed=seed)
    assign = {name: np.argmax(x @ c.T, axis=1) for name, c in cents.items()}
    for name, c in cents.items():
        a = assign[name]
        maj = sum(np.bincount(y[a == j]).max() for j in np.unique(a))
        purity[name] = round(float(maj / len(y)), 4)
        for lam in (lams if name in ("km", "sskm", "km2x") else lams[:1]):
            edits[f"{name}_{lam:g}"] = pull(x, c[a], lam)
    m = knn_means(x, xt)
    for lam in lams:
        edits[f"knn_{lam:g}"] = pull(x, m, lam)

    # ---- spread-aware ("tail-aware") levels, reference = median labeled-Known spread on train
    if np.isfinite(ref_level):
        a_tr = np.argmax(xt @ cents["km2x"].T, axis=1)
        s_clu = np.array([spread_of(xt[a_tr == j], cents["km2x"][j][None, :]).mean() if (a_tr == j).any() else 0.0
                          for j in range(cents["km2x"].shape[0])])
        lam_c = np.where(s_clu > ref_level, np.sqrt(ref_level / np.maximum(s_clu, 1e-12)), 1.0)
        a = assign["km2x"]
        edits["km2x_level"] = pull(x, cents["km2x"][a], lam_c[a])
        s_pt = spread_of(x, m)
        lam_pt = np.where(s_pt > ref_level, np.sqrt(ref_level / np.maximum(s_pt, 1e-12)), 1.0)
        edits["knn_level"] = pull(x, m, lam_pt)

        # ---- label-free repel: Novel-like km2x clusters close to a labeled-Known prototype
        a_tr = np.argmax(xt @ cents["km2x"].T, axis=1)
        frac_lab = np.array([lab[a_tr == j].mean() if (a_tr == j).any() else 1.0 for j in range(cents["km2x"].shape[0])])
        novel_like = np.flatnonzero(frac_lab < 0.10)
        if novel_like.size:
            sims = cents["km2x"][novel_like] @ known_proto.T
            nearest = np.argmax(sims, axis=1)
            closeness = sims[np.arange(len(novel_like)), nearest]
            close = closeness >= np.quantile(closeness, 0.6)
            direction = np.zeros_like(cents["km2x"])
            for j, kk, ok in zip(novel_like, nearest, close):
                if ok:
                    direction[j] = cents["km2x"][j] - known_proto[kk]
            for beta in betas:
                edits[f"repel_{beta:g}"] = _norm(x + beta * direction[a])
    info = {"center_purity": purity, "known_level_spread": round(ref_level, 4)}
    return edits, info


def reference_for(edit: str) -> str | None:
    if edit.startswith(("oracle_", "base")):
        return None
    if edit.startswith("repel_"):
        return "oracle_repel_" + edit.split("_")[-1]
    if edit.endswith("_level"):
        return "oracle_all_0.8"
    return "oracle_all_" + edit.split("_")[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="run tags; needs <tag>_dist.npz and <tag>_<split>.npz")
    parser.add_argument("--feats", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--o7-summary", type=Path, required=True)
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--lams", default="0.8,0.6")
    parser.add_argument("--betas", default="0.25,0.5")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lams = [float(v) for v in args.lams.split(",") if v.strip()]
    betas = [float(v) for v in args.betas.split(",") if v.strip()]
    o7 = json.loads(args.o7_summary.read_text(encoding="utf-8"))
    fragile = [int(c) for c in o7["fragile"]]
    siblings = {int(n): int(k) for n, k in o7["siblings"].items()}

    rows, infos = [], {}
    for tag in args.runs:
        tr_path, tg_path = args.feats / f"{tag}_dist.npz", args.feats / f"{tag}_{args.split}.npz"
        if not (tr_path.exists() and tg_path.exists()):
            print(f"[{tag}] skipped: needs {tr_path.name} and {tg_path.name}", flush=True)
            continue
        train, target = load_npz(tr_path), load_npz(tg_path)
        edits, info = build(train, target, fragile, siblings, lams, betas, seed=0)
        infos[tag] = info
        x0, y = target["cl"].astype(np.float64), target["y"].astype(np.int64)
        num_known, C = int(target["num_known"]), int(target["class_counts"].size)
        novel = list(range(num_known, C))
        for name, xe in edits.items():
            geo = achieved(x0, xe, y, C, num_known, fragile, siblings) if name != "base" else {}
            for s in seeds:
                pred = kmeans_labels(xe, C, s, args.n_init)
                acc = per_class_acc(y, pred, C)
                cnt = np.bincount(y, minlength=C)
                tot = float(np.nansum(acc * cnt) / cnt.sum())
                old = float(np.nansum(acc[:num_known] * cnt[:num_known]) / cnt[:num_known].sum())
                new = float(np.nansum(acc[num_known:] * cnt[num_known:]) / cnt[num_known:].sum())
                _, orph = budget_events(y, pred, C)
                rows.append({"run": tag, "edit": name, "seed": s, "all": round(tot, 2), "old": round(old, 2),
                             "new": round(new, 2), "fragile_acc": round(float(np.nanmean(acc[fragile])), 2) if fragile else "",
                             "orphans": len(orph), **{k: round(v, 3) for k, v in geo.items()}})
            last = [r for r in rows if r["run"] == tag and r["edit"] == name]
            print(f"[{tag}] {name:20s} All {np.mean([r['all'] for r in last]):.2f}  Old {np.mean([r['old'] for r in last]):.2f}  "
                  f"New {np.mean([r['new'] for r in last]):.2f}", flush=True)

    keys = ["run", "edit", "seed", "all", "old", "new", "fragile_acc", "orphans",
            "spread_ratio_novel", "spread_ratio_known", "sibling_d_ratio_fragile"]
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    runs = list(dict.fromkeys(r["run"] for r in rows))
    edits = list(dict.fromkeys(r["edit"] for r in rows))

    def mean_of(run, edit, key):
        v = [r[key] for r in rows if r["run"] == run and r["edit"] == edit and r.get(key, "") != ""]
        return float(np.mean(v)) if v else float("nan")

    table = {}
    for e in edits:
        if e == "base":
            continue
        t = {}
        for key in ("all", "old", "new", "fragile_acc", "orphans"):
            d = [mean_of(r, e, key) - mean_of(r, "base", key) for r in runs]
            t[key] = {"mean": round(float(np.mean(d)), 2), "min": round(float(np.min(d)), 2), "max": round(float(np.max(d)), 2)}
        for key in ("spread_ratio_novel", "spread_ratio_known", "sibling_d_ratio_fragile"):
            t[key] = round(float(np.nanmean([mean_of(r, e, key) for r in runs])), 3)
        table[e] = t
    for e, t in table.items():
        ref = reference_for(e)
        if ref and ref in table and table[ref]["all"]["mean"] >= 0.5:  # a ratio to a near-zero gain means nothing
            t["reference"] = ref
            t["retention"] = round(t["all"]["mean"] / table[ref]["all"]["mean"], 2)

    verdict = []
    good = [e for e, t in table.items() if not e.startswith("oracle_") and t["all"]["mean"] >= 1.0
            and t["all"]["min"] >= 0.0 and t.get("retention", 0) >= 0.5]
    if good:
        verdict.append("Label-free edits with >= +1.0 All, never negative, keeping >= 50% of the GT gain: "
                       + ", ".join(f"{e} ({table[e]['all']['mean']:+.2f}, retention {table[e]['retention']:.0%})"
                                   for e in sorted(good, key=lambda e: -table[e]["all"]["mean"])))
    else:
        verdict.append("No label-free edit gives >= +1.0 All with >= 50% of the GT gain on this split.")
    for a, b in (("km_0.8", "knn_0.8"), ("km_0.8", "km2x_0.8"), ("sskm_0.8", "km_0.8")):
        if a in table and b in table:
            verdict.append(f"{a} {table[a]['all']['mean']:+.2f} vs {b} {table[b]['all']['mean']:+.2f} All")

    report = {"split": args.split, "runs": runs, "seeds": seeds, "deltas_vs_base": table, "verdict": verdict, "info": infos}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    order = sorted(table, key=lambda e: (not e.startswith("oracle_"), -table[e]["all"]["mean"]))
    L = [f"# O9 label-free prototypes vs ground truth ({args.split}; {len(runs)} runs x seeds {seeds})", "",
         "## Verdict", ""] + [f"- {v}" for v in verdict] + ["",
         "## Deltas vs unedited features (mean over runs [min, max]); retention = delta / delta of the GT reference", "",
         "| edit | dAll | dOld | dNew | d fragile acc | d orphans | retention (ref) | spread Novel | spread Known | sibling d |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for e in order:
        t = table[e]
        ret = f"{t['retention']:.0%} ({t['reference']})" if "retention" in t else "-"
        L.append(f"| {e} | {t['all']['mean']:+.2f} [{t['all']['min']:+.2f}, {t['all']['max']:+.2f}] | {t['old']['mean']:+.2f} | "
                 f"{t['new']['mean']:+.2f} | {t['fragile_acc']['mean']:+.2f} | {t['orphans']['mean']:+.1f} | {ret} | "
                 f"{t['spread_ratio_novel']} | {t['spread_ratio_known']} | {t['sibling_d_ratio_fragile']} |")
    L += ["", "## Centre quality on this split (share of images whose centre's majority class is their own)", "",
          "| run | km | sskm | km2x | km3x | median labeled-Known spread (train) |", "|---|---|---|---|---|---|"]
    for r, info in infos.items():
        p = info["center_purity"]
        L.append(f"| {r} | {p.get('km', '-')} | {p.get('sskm', '-')} | {p.get('km2x', '-')} | {p.get('km3x', '-')} | "
                 f"{info['known_level_spread']} |")
    L += ["", "Base (unedited), mean over seeds:", "", "| run | All | Old | New | fragile acc | orphans |", "|---|---|---|---|---|---|"]
    for r in runs:
        L.append(f"| {r} | {mean_of(r, 'base', 'all'):.2f} | {mean_of(r, 'base', 'old'):.2f} | {mean_of(r, 'base', 'new'):.2f} | "
                 f"{mean_of(r, 'base', 'fragile_acc'):.2f} | {mean_of(r, 'base', 'orphans'):.1f} |")
    (args.out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(verdict), flush=True)


if __name__ == "__main__":
    main()
