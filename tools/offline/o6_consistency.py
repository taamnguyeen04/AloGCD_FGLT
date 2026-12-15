"""O6 (CPU): is the per-class damage the SAME across runs, seeds and machines?

Reads the per_class_delta_<tag>.csv files written by o1_leak_anatomy.py (one
per run, each relative to the ref of its own o1 group) and reports, over the
Novel classes:
  * Pearson / Spearman correlation of the per-class deltas between every two
    effects (e.g. Kaggle dpatch-vs-dlogit and server dpatch-vs-host);
  * Jaccard overlap of the "damaged" sets (delta <= --damage pp);
  * classes damaged in at least --min-hits effects (the recurring victims);
  * correlation of each delta vector with the class's train count (tail-ness).

High correlation between two machines / seeds = the mechanism acts on the same
classes (structural), low = the damage lands on random classes (chaotic).

Example:
  python tools/offline/o6_consistency.py --effects K_head_dpatch=D:/pt_v7/eval/o1/K_s0_cl/per_class_delta_K_dpatch.csv ^
      S_head_dpatch=D:/pt_v7/eval/o1/S_s0_cl/per_class_delta_S_dpatch_s0old.csv --num-known 50 --out D:/pt_v7/eval/o6
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def load_delta(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    order = np.argsort(data["class"])
    return data["delta"][order], data["train_count"][order]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--effects", nargs="+", required=True, help="name=per_class_delta_<tag>.csv")
    parser.add_argument("--num-known", type=int, required=True)
    parser.add_argument("--damage", type=float, default=-10.0)
    parser.add_argument("--min-hits", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    deltas, counts = {}, None
    for item in args.effects:
        name, path = item.split("=", 1)
        d, c = load_delta(Path(path))
        deltas[name] = d[args.num_known:]
        counts = c[args.num_known:] if counts is None else counts
    names = list(deltas)
    novel_ids = np.arange(args.num_known, args.num_known + counts.size)
    damaged = {n: set(novel_ids[deltas[n] <= args.damage].tolist()) for n in names}

    lines = [f"# O6 consistency of per-class Novel damage (damaged = delta <= {args.damage:g} pp)", "",
             "| effect | mean Novel delta | damaged classes | corr(delta, train count) |", "|---|---|---|---|"]
    report = {"effects": {}, "pairs": {}}
    for n in names:
        r = float(np.corrcoef(deltas[n], counts)[0, 1])
        report["effects"][n] = {"mean_delta": float(deltas[n].mean()), "n_damaged": len(damaged[n]), "corr_train_count": r}
        lines.append(f"| {n} | {deltas[n].mean():+.2f} | {len(damaged[n])} | {r:+.2f} |")
    lines += ["", "| effect A | effect B | Pearson | Spearman | Jaccard(damaged) |", "|---|---|---|---|---|"]
    for a, b in combinations(names, 2):
        p = float(np.corrcoef(deltas[a], deltas[b])[0, 1])
        s = spearman(deltas[a], deltas[b])
        union = damaged[a] | damaged[b]
        j = len(damaged[a] & damaged[b]) / len(union) if union else float("nan")
        report["pairs"][f"{a}|{b}"] = {"pearson": p, "spearman": s, "jaccard": j}
        lines.append(f"| {a} | {b} | {p:+.2f} | {s:+.2f} | {j:.2f} |")
    hits = {c: sum(c in damaged[n] for n in names) for c in novel_ids.tolist()}
    recurring = sorted([c for c, h in hits.items() if h >= args.min_hits], key=lambda c: -hits[c])
    report["recurring"] = {str(c): hits[c] for c in recurring}
    lines += ["", f"Novel classes damaged in >= {args.min_hits} effects: "
              + (", ".join(f"{c} ({hits[c]}x, n={int(counts[c - args.num_known])})" for c in recurring) or "none")]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
