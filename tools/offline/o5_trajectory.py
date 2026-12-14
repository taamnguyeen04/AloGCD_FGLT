"""O5 (CPU): follow the damage through the v7 snapshots (needs the 8-v7-diag runs).

For each run and each snapshot epoch (features from o0_extract on the
snapshot), compute: K-means All/Old/New, the parametric-head leaks and dead
Novel columns, and for every Novel class whether it is ABSORBED (>= 50 % of
its images mapped to Known classes). Then:

  onset      - first epoch at which the plugin run absorbs a class the host
               does not;
  lock-in    - of the classes absorbed by the plugin run at --lock-epoch (but
               not by the host), the share still absorbed at the last epoch.

High lock-in (> 0.7) with onset <= 10 means: the damage is decided in the
first unfrozen epochs and nothing later repairs it - fix the early phase.
Low lock-in means the damage is continuous - fix the steady-state loss.

Example (after o0_extract on every snapshot, tags host_ep005 ... p0_ep100):
  python tools/offline/o5_trajectory.py --feats D:/pt_v7/feats --split test --runs host p0 xce ^
      --epochs 5,6,7,10,20,50,100 --ref host --out D:/pt_v7/o5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from o1_leak_anatomy import head_leak, per_class_kmeans
from pt_offline_common import acc_split, load_npz


def absorbed_classes(y, mapped_all, num_known, num_classes, threshold=50.0) -> set[int]:
    out = set()
    for c in range(num_known, num_classes):
        sel = y == c
        if sel.any() and 100.0 * np.mean([np.mean(m[sel] < num_known) for m in mapped_all]) >= threshold:
            out.add(c)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feats", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--epochs", default="5,6,7,10,20,50,100")
    parser.add_argument("--lock-epoch", type=int, default=10)
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    epochs = [int(e) for e in args.epochs.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    table, absorbed = {}, {}
    for run in args.runs:
        for ep in epochs:
            path = args.feats / f"{run}_ep{ep:03d}_{args.split}.npz"
            if not path.exists():
                print(f"[skip] {path} missing", flush=True)
                continue
            d = load_npz(path)
            y, num_known = d["y"].astype(np.int64), int(d["num_known"])
            k = int(d["class_counts"].size)
            _acc_c, mapped_all = per_class_kmeans(d["cl"], y, k, seeds, 10)
            km = [acc_split(y, m, num_known) for m in mapped_all]
            table[(run, ep)] = {"km_all": round(float(np.mean([s["all"] for s in km])), 2),
                                "km_new": round(float(np.mean([s["new"] for s in km])), 2),
                                **head_leak(d["logits"], y, num_known)}
            absorbed[(run, ep)] = absorbed_classes(y, mapped_all, num_known, k)
            table[(run, ep)]["n_absorbed"] = len(absorbed[(run, ep)])
            print(f"[{run} ep{ep}] {table[(run, ep)]}", flush=True)

    lines = ["# O5 trajectory", "", "| run | epoch | KM All | KM New | head Nov->Kn % | dead novel cols | absorbed Novel classes |",
             "|---|---|---|---|---|---|---|"]
    for (run, ep), row in sorted(table.items()):
        lines.append(f"| {run} | {ep} | {row['km_all']} | {row['km_new']} | {row['nov_to_kn_pct']:.1f} | "
                     f"{row['dead_novel_cols']} | {row['n_absorbed']} |")
    verdict = {}
    last = max(epochs)
    for run in args.runs:
        if run == args.ref:
            continue
        extra = {ep: absorbed.get((run, ep), set()) - absorbed.get((args.ref, ep), set()) for ep in epochs}
        onset = next((ep for ep in epochs if extra.get(ep)), None)
        base = extra.get(args.lock_epoch, set())
        still = base & absorbed.get((run, last), set())
        verdict[run] = {"onset_epoch": onset, "extra_absorbed_at_lock_epoch": sorted(base),
                        "lock_in_share": round(len(still) / len(base), 3) if base else None}
        lines.append(f"\n- **{run} vs {args.ref}**: first extra-absorbed epoch = {onset}; "
                     f"extra absorbed at ep{args.lock_epoch} = {len(base)}; still absorbed at ep{last} = {len(still)} "
                     f"(lock-in {verdict[run]['lock_in_share']})")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
