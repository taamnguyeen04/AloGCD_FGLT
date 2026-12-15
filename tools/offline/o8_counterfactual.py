"""O8 (CPU): counterfactual edits of the feature geometry - which change would K-means reward?

O7 found that the fragile Novel classes are linearly separable from their Known
sibling (pair AUROC ~0.99) and that K-means loses them through its centroid
budget, while the only geometry term that tracks their accuracy within class
is the Novel class's own spread. Before writing a training objective, O8 asks
the cheap question: if the representation changed in a given way, how much
would the K-means score change?

Each edit moves the existing features (ground truth used, diagnosis only):

  compact_<set>_<lam>   x <- normalize(mu_c + lam * (x - mu_c)) for every class c in <set>
                        sets: novel_all, known_all, fragile (from O7), novel_tail
                        (Novel with train count <= Novel median), diffuse (top
                        quartile spread in that run, Known or Novel)
  novel_to_known_level  every Novel class wider than the median Known class is
                        compacted to that median spread (the supervision gap)
  repel_fragile_<beta>  x <- normalize(x + beta * (mu_n - mu_k)) for fragile n,
                        k = its ep0 Known sibling (centroid distance up)

then K-means exactly as O1/O7 (sklearn, k = #classes, n_init 10, the given
seeds, joint Hungarian) and reports All / Old / New, the fragile classes'
accuracy and the number of orphan clusters, as deltas against the unedited
features. An edit is not a method: it only says where the metric has leverage.

Example:
  python tools/offline/o8_counterfactual.py --runs S_host_s0=D:/pt_v7/eval9/feats/S_host_s0_test.npz ... ^
      --o7-summary D:/pt_v7/eval9/o7/test/summary.json --out D:/pt_v7/eval9/o8/test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from o1_leak_anatomy import class_means
from o7_sibling_geometry import budget_events, kmeans_labels, per_class_acc, spreads
from pt_offline_common import load_npz


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def compact(x: np.ndarray, y: np.ndarray, mu: np.ndarray, lam_by_class: dict[int, float]) -> np.ndarray:
    out = x.copy()
    for c, lam in lam_by_class.items():
        sel = y == c
        if sel.any():
            out[sel] = _norm(mu[c][None, :] + lam * (x[sel] - mu[c][None, :]))
    return out


def repel(x: np.ndarray, y: np.ndarray, mu: np.ndarray, pairs: dict[int, int], beta: float) -> np.ndarray:
    out = x.copy()
    for n, k in pairs.items():
        sel = y == n
        if sel.any():
            out[sel] = _norm(x[sel] + beta * (mu[n] - mu[k])[None, :])
    return out


def build_edits(x: np.ndarray, y: np.ndarray, counts: np.ndarray, num_known: int, fragile: list[int],
                siblings: dict[int, int], lams: list[float], betas: list[float]) -> dict[str, np.ndarray]:
    C = counts.size
    mu = class_means(x, y, C)
    spr = spreads(x, y, mu)
    novel = list(range(num_known, C))
    known = list(range(num_known))
    tail_cut = np.median(counts[novel])
    q75 = np.nanquantile(spr, 0.75)
    sets = {
        "novel_all": novel,
        "known_all": known,
        "fragile": [c for c in fragile if c < C],
        "novel_tail": [c for c in novel if counts[c] <= tail_cut],
        "diffuse": [c for c in range(C) if np.isfinite(spr[c]) and spr[c] >= q75],
    }
    edits = {"base": x}
    for name, cls in sets.items():
        for lam in lams:
            edits[f"compact_{name}_{lam:g}"] = compact(x, y, mu, {c: lam for c in cls})
    target = float(np.nanmedian(spr[known]))
    lam_lvl = {c: float(np.sqrt(target / spr[c])) for c in novel if np.isfinite(spr[c]) and spr[c] > target}
    edits["novel_to_known_level"] = compact(x, y, mu, lam_lvl)
    pairs = {n: siblings[n] for n in fragile if n in siblings}
    for beta in betas:
        edits[f"repel_fragile_{beta:g}"] = repel(x, y, mu, pairs, beta)
    return edits


def achieved(x0: np.ndarray, x1: np.ndarray, y: np.ndarray, C: int, num_known: int, fragile: list[int],
             siblings: dict[int, int]) -> dict[str, float]:
    """How much the edit actually changed the geometry (ratios edited / base, medians)."""
    mu0, mu1 = class_means(x0, y, C), class_means(x1, y, C)
    s0, s1 = spreads(x0, y, mu0), spreads(x1, y, mu1)
    nov = np.arange(num_known, C)
    out = {"spread_ratio_novel": float(np.nanmedian(s1[nov] / s0[nov])),
           "spread_ratio_known": float(np.nanmedian(s1[:num_known] / s0[:num_known]))}
    if fragile:
        d0 = np.asarray([1 - mu0[n] @ mu0[siblings[n]] for n in fragile])
        d1 = np.asarray([1 - mu1[n] @ mu1[siblings[n]] for n in fragile])
        out["sibling_d_ratio_fragile"] = float(np.median(d1 / np.maximum(d0, 1e-12)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="tag=path.npz")
    parser.add_argument("--o7-summary", type=Path, required=True, help="o7 summary.json of the same split")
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

    rows = []
    for item in args.runs:
        tag, path = item.split("=", 1)
        d = load_npz(Path(path))
        x = d["cl"].astype(np.float64)
        y = d["y"].astype(np.int64)
        num_known = int(d["num_known"])
        counts = d["class_counts"].astype(np.int64)
        C = counts.size
        novel = list(range(num_known, C))
        edits = build_edits(x, y, counts, num_known, fragile, siblings, lams, betas)
        for name, xe in edits.items():
            geo = achieved(x, xe, y, C, num_known, fragile, siblings) if name != "base" else {}
            for s in seeds:
                pred = kmeans_labels(xe, C, s, args.n_init)
                acc = per_class_acc(y, pred, C)
                kn = y < num_known
                mapped_all = float(np.nansum([acc[c] * np.sum(y == c) for c in range(C)]) / len(y))
                old = float(np.nansum([acc[c] * np.sum(y == c) for c in range(num_known)]) / kn.sum())
                new = float(np.nansum([acc[c] * np.sum(y == c) for c in novel]) / (~kn).sum())
                _, orph = budget_events(y, pred, C)
                rows.append({"run": tag, "edit": name, "seed": s, "all": round(mapped_all, 2), "old": round(old, 2),
                             "new": round(new, 2), "fragile_acc": round(float(np.nanmean(acc[fragile])), 2) if fragile else "",
                             "orphans": len(orph), **{k: round(v, 3) for k, v in geo.items()}})
            last = [r for r in rows if r["run"] == tag and r["edit"] == name]
            print(f"[{tag}] {name:28s} All {np.mean([r['all'] for r in last]):.2f}  New {np.mean([r['new'] for r in last]):.2f}  "
                  f"orphans {np.mean([r['orphans'] for r in last]):.1f}", flush=True)

    keys = ["run", "edit", "seed", "all", "old", "new", "fragile_acc", "orphans",
            "spread_ratio_novel", "spread_ratio_known", "sibling_d_ratio_fragile"]
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

    # deltas vs base, per run (mean over seeds), then mean and min/max over runs
    runs = list(dict.fromkeys(r["run"] for r in rows))
    edits = list(dict.fromkeys(r["edit"] for r in rows))

    def mean_of(run, edit, key):
        v = [r[key] for r in rows if r["run"] == run and r["edit"] == edit and r.get(key, "") != ""]
        return float(np.mean(v)) if v else float("nan")

    table = {}
    for e in edits:
        if e == "base":
            continue
        entry = {}
        for key in ("all", "old", "new", "fragile_acc", "orphans"):
            deltas = [mean_of(r, e, key) - mean_of(r, "base", key) for r in runs]
            entry[key] = {"mean": round(float(np.mean(deltas)), 2), "min": round(float(np.min(deltas)), 2),
                          "max": round(float(np.max(deltas)), 2)}
        for key in ("spread_ratio_novel", "spread_ratio_known", "sibling_d_ratio_fragile"):
            entry[key] = round(float(np.nanmean([mean_of(r, e, key) for r in runs])), 3)
        table[e] = entry

    ranked = sorted(table, key=lambda e: -table[e]["all"]["mean"])
    verdict = []
    pay = [e for e in ranked if table[e]["all"]["mean"] >= 1.0 and table[e]["all"]["min"] >= 0.0]
    if pay:
        verdict.append("Edits worth >= +1.0 All on average and never negative: "
                       + ", ".join(f"{e} ({table[e]['all']['mean']:+.2f})" for e in pay))
    else:
        verdict.append("No edit gives >= +1.0 All on average without hurting some run.")
    for a, b in (("compact_novel_all_0.8", "compact_known_all_0.8"), ("compact_fragile_0.8", "repel_fragile_0.5")):
        if a in table and b in table:
            verdict.append(f"{a} {table[a]['all']['mean']:+.2f} vs {b} {table[b]['all']['mean']:+.2f} All")

    report = {"runs": runs, "seeds": seeds, "fragile": fragile, "deltas_vs_base": table, "ranked": ranked, "verdict": verdict}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    L = [f"# O8 counterfactual geometry edits ({len(runs)} runs x seeds {seeds}; deltas vs unedited features)", "",
         "## Verdict", ""] + [f"- {v}" for v in verdict] + ["",
         "## Deltas (mean over runs [min, max]); achieved geometry as edited / base (medians)", "",
         "| edit | dAll | dOld | dNew | d fragile acc | d orphans | spread Novel | spread Known | sibling d (fragile) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for e in ranked:
        t = table[e]
        L.append(f"| {e} | {t['all']['mean']:+.2f} [{t['all']['min']:+.2f}, {t['all']['max']:+.2f}] | {t['old']['mean']:+.2f} | "
                 f"{t['new']['mean']:+.2f} | {t['fragile_acc']['mean']:+.2f} | {t['orphans']['mean']:+.1f} | "
                 f"{t['spread_ratio_novel']} | {t['spread_ratio_known']} | {t['sibling_d_ratio_fragile']} |")
    L += ["", "Base (unedited), mean over seeds:", "", "| run | All | Old | New | fragile acc | orphans |", "|---|---|---|---|---|---|"]
    for r in runs:
        L.append(f"| {r} | {mean_of(r, 'base', 'all'):.2f} | {mean_of(r, 'base', 'old'):.2f} | {mean_of(r, 'base', 'new'):.2f} | "
                 f"{mean_of(r, 'base', 'fragile_acc'):.2f} | {mean_of(r, 'base', 'orphans'):.1f} |")
    (args.out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(verdict), flush=True)


if __name__ == "__main__":
    main()
