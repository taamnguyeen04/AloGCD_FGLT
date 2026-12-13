"""Compare finished runs by their window means (KM-5, eval epochs >= 50).

Reads Kaggle logs (the `.log` you download) and prints, per run:
validity (was the Prototype module really attached?), paired-RNG / read-only
flags, and the window means of Concat (main) and Global K-means.

    python tools/v6_compare.py logs/*.log
    python tools/v6_compare.py logs/*.log --ref pt_m2_pr_in100_s0_v6 --csv v6.csv

A run whose banner says proto=p0 but whose module was not attached is marked
INVALID and must not be used as a Prototype result.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

WINDOW_FROM = 50
KEYS = {
    "all": "km_multi_all_mean",
    "old": "km_multi_old_mean",
    "new": "km_multi_new_mean",
    "k_few": "km_multi_k_few_mean",
    "u_few": "km_multi_u_few_mean",
    "g_all": "global_kmeans_km_multi_all_mean",
    "g_old": "global_kmeans_km_multi_old_mean",
    "g_new": "global_kmeans_km_multi_new_mean",
}


def _mean(values):
    values = [v for v in values if v is not None and v >= 0]
    return round(sum(values) / len(values), 2) if values else None


def parse_log(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    info = {"file": path.name, "run": None, "proto": "off", "parts": None,
            "applied": False, "paired_rng": False, "read_only": False,
            "finished": False, "n_window": 0}
    records = []
    for line in lines:
        if "--run-name" in line and info["run"] is None:
            m = re.search(r"--run-name (\S+)", line)
            if m:
                info["run"] = m.group(1)
        if line.startswith("Composition:"):
            m = re.search(r"proto=(\S+)", line)
            if m:
                info["proto"] = m.group(1)
        if "ProtoTail Parts:" in line:
            info["parts"] = "ACTIVE" if "ACTIVE" in line else "DISABLED"
        if line.startswith("[PAIRED RNG] ON") or "RNG restored after ProtoTail attach" in line:
            info["paired_rng"] = True
        if "READ_ONLY=ON" in line:
            info["read_only"] = True
        if "Training finished successfully" in line:
            info["finished"] = True
        if line.startswith('{"baseline"'):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("method", {}).get("applied"):
                info["applied"] = True
            if "test" in rec:
                records.append(rec)
    window = [r for r in records if int(r["epoch"]) >= WINDOW_FROM]
    info["n_window"] = len(window)
    for short, key in KEYS.items():
        info[short] = _mean([r["test"].get(key) for r in window])
    info["du_all"] = _mean([r.get("unlabeled_train", {}).get("km_multi_all_mean") for r in window])
    if info["proto"] != "off" and not info["applied"]:
        info["status"] = "INVALID (proto requested, module not attached)"
    elif not info["finished"]:
        info["status"] = "PARTIAL (no completion line)"
    else:
        info["status"] = "ok"
    if info["g_all"] is None and not info["applied"]:
        # Host runs (and P0 runs whose module never attached): the main
        # K-means already uses the global features.
        for a, b in (("g_all", "all"), ("g_old", "old"), ("g_new", "new")):
            info[a] = info[b]
    info["concat_minus_global"] = (
        round(info["all"] - info["g_all"], 2)
        if info["all"] is not None and info["g_all"] is not None else None
    )
    info["run"] = info["run"] or path.stem
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--ref", default=None, help="run name to subtract (the host)")
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    rows = [parse_log(p) for p in args.logs]
    ref = next((r for r in rows if r["run"] == args.ref), None) if args.ref else None
    cols = ["run", "status", "proto", "read_only", "paired_rng", "n_window",
            "all", "old", "new", "k_few", "u_few", "g_all", "g_old", "g_new",
            "concat_minus_global", "du_all"]
    if ref is not None:
        for r in rows:
            for k in ("all", "old", "new", "k_few", "u_few", "g_all"):
                r[f"d_{k}"] = (
                    round(r[k] - ref[k], 2)
                    if r.get(k) is not None and ref.get(k) is not None else None
                )
        cols += [f"d_{k}" for k in ("all", "old", "new", "k_few", "u_few", "g_all")]

    widths = {c: max(len(c), *(len(str(r.get(c))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c)).ljust(widths[c]) for c in cols))
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
