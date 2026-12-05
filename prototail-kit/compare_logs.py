"""Compare ProtoTail schedule runs side-by-side from Kaggle .log or .summary.json files.

Usage:
    python prototail-kit/compare_logs.py log/*.log
    python prototail-kit/compare_logs.py outputs/*.summary.json --csv comparison.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from typing import Any


def _parse_summary_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    sa = data.get("schedule_audit", {}) or {}
    ft = data.get("final_test_metrics", {}) or {}
    bt = data.get("best_test_metrics", {}) or {}
    m50 = sa.get("mean_test_ep50_plus", {}) or {}
    leak = sa.get("final_leak", {}) or {}
    bank = sa.get("final_bank", {}) or {}
    d1 = sa.get("d1_cumulative", {}) or {}
    d2 = sa.get("d2_cumulative", {}) or {}
    g_all = ft.get("global_kmeans_all_acc")
    c_all = ft.get("all_acc")
    return {
        "file": path.name,
        "schedule": sa.get("schedule") or data.get("ablation_config", "?"),
        "run_name": data.get("experiment_name", path.stem),
        "last_ep": data.get("total_epochs", ""),
        "last_all": ft.get("all_acc"),
        "last_old": ft.get("known_acc"),
        "last_new": ft.get("novel_acc"),
        "last_k_few": ft.get("k_few"),
        "last_u_few": ft.get("u_few"),
        "best_all": bt.get("all_acc"),
        "best_ep": data.get("best_test_epoch"),
        "mean50_all": m50.get("all_acc"),
        "global_only_all": g_all,
        "delta_part_all": round(float(c_all) - float(g_all), 2) if (c_all is not None and g_all is not None) else None,
        "nov_to_kn_g_pct": leak.get("nov_to_kn_global_pct"),
        "nov_to_kn_f_pct": leak.get("nov_to_kn_fused_pct"),
        "d1_added": d1.get("added"),
        "d1_purity_pct": d1.get("purity_pct"),
        "d2_added": d2.get("added"),
        "d2_purity_pct": d2.get("purity_pct"),
        "bank_nov_active": bank.get("nv_active"),
        "bank_nov_few": f"{bank.get('nv_few_active')}/{bank.get('nv_few_total')}" if bank.get("nv_few_total") is not None else "",
        "unl_drop": sa.get("transductive_drop_unl"),
        "wall_min": sa.get("total_wall_minutes"),
    }


def _parse_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    row: dict[str, Any] = {
        "file": path.name,
        "schedule": "legacy",
        "run_name": path.stem,
        "last_ep": None,
        "last_all": None,
        "last_old": None,
        "last_new": None,
        "last_k_few": None,
        "last_u_few": None,
        "best_all": None,
        "best_ep": None,
        "mean50_all": None,
        "global_only_all": None,
        "delta_part_all": None,
        "nov_to_kn_g_pct": None,
        "nov_to_kn_f_pct": None,
        "d1_added": None,
        "d1_purity_pct": None,
        "d2_added": None,
        "d2_purity_pct": None,
        "bank_nov_active": None,
        "bank_nov_few": "",
        "unl_drop": None,
        "wall_min": None,
    }
    m = re.search(r"\[SCHEDULE ACTIVE\]\s+(\S+):", text)
    if m:
        row["schedule"] = m.group(1)
    m = re.search(r"Run Name:\s+(\S+)", text)
    if m:
        row["run_name"] = m.group(1)

    eval_alls_50: list[float] = []
    for line in text.splitlines():
        if line.startswith('{"baseline":'):
            try:
                rec = json.loads(line)
            except Exception:
                continue
            tm = rec.get("test")
            if isinstance(tm, dict):
                ep = int(rec.get("epoch", 0))
                all_v = float(tm.get("all_acc", 0.0))
                row["last_ep"] = ep
                row["last_all"] = round(all_v, 2)
                row["last_old"] = round(float(tm.get("known_acc", 0.0)), 2)
                row["last_new"] = round(float(tm.get("novel_acc", 0.0)), 2)
                row["last_k_few"] = round(float(tm.get("k_few", 0.0) or 0.0), 2)
                row["last_u_few"] = round(float(tm.get("u_few", 0.0) or 0.0), 2)
                if tm.get("global_kmeans_all_acc") is not None:
                    g_all = float(tm["global_kmeans_all_acc"])
                    row["global_only_all"] = round(g_all, 2)
                    row["delta_part_all"] = round(all_v - g_all, 2)
                if row["best_all"] is None or all_v > row["best_all"]:
                    row["best_all"] = round(all_v, 2)
                    row["best_ep"] = ep
                if ep >= 50:
                    eval_alls_50.append(all_v)
        elif line.startswith('{"d1_cumulative":'):
            try:
                sa = json.loads(line)
                row["schedule"] = sa.get("schedule", row["schedule"])
                leak = sa.get("final_leak", {}) or {}
                bank = sa.get("final_bank", {}) or {}
                d1 = sa.get("d1_cumulative", {}) or {}
                d2 = sa.get("d2_cumulative", {}) or {}
                row["nov_to_kn_g_pct"] = leak.get("nov_to_kn_global_pct")
                row["nov_to_kn_f_pct"] = leak.get("nov_to_kn_fused_pct")
                row["d1_added"] = d1.get("added")
                row["d1_purity_pct"] = d1.get("purity_pct")
                row["d2_added"] = d2.get("added")
                row["d2_purity_pct"] = d2.get("purity_pct")
                row["bank_nov_active"] = bank.get("nv_active")
                if bank.get("nv_few_total") is not None:
                    row["bank_nov_few"] = f"{bank.get('nv_few_active')}/{bank.get('nv_few_total')}"
                row["unl_drop"] = sa.get("transductive_drop_unl")
                row["wall_min"] = sa.get("total_wall_minutes")
            except Exception:
                pass
    if eval_alls_50:
        row["mean50_all"] = round(sum(eval_alls_50) / len(eval_alls_50), 2)
    return row


def _fmt(v: Any) -> str:
    if v is None or v == "":
        return "-"
    return str(v)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help=".log or .summary.json files")
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output path")
    args = parser.parse_args()

    rows = []
    for p in args.inputs:
        if not p.is_file():
            continue
        if p.name.endswith(".summary.json"):
            rows.append(_parse_summary_json(p))
        else:
            rows.append(_parse_log(p))
    if not rows:
        raise SystemExit("No readable log or summary.json files found.")

    cols = [
        ("schedule", "Schedule"),
        ("last_ep", "Ep"),
        ("last_all", "All"),
        ("last_old", "Old"),
        ("last_new", "New"),
        ("last_u_few", "NovFew"),
        ("best_all", "BestAll"),
        ("best_ep", "BestEp"),
        ("mean50_all", "Mean50+"),
        ("global_only_all", "GlobOnly"),
        ("delta_part_all", "dPart"),
        ("nov_to_kn_g_pct", "Nov>Kn%"),
        ("d1_purity_pct", "D1Pur%"),
        ("d2_purity_pct", "D2Pur%"),
        ("bank_nov_few", "BankFew"),
        ("unl_drop", "UnlDrop"),
        ("wall_min", "Min"),
    ]
    print("| " + " | ".join(lbl for _, lbl in cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        print("| " + " | ".join(_fmt(r.get(k)) for k, _ in cols) + " |")

    if args.csv:
        fieldnames = list(rows[0].keys())
        with args.csv.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved CSV: {args.csv}")


if __name__ == "__main__":
    main()
