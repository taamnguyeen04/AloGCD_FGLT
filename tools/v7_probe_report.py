"""Summarise the v7 [GRAD PROBE JSON] and [FREQ DETAIL] lines of one or more logs.

  python tools/v7_probe_report.py host=logs/m2-snap.log p0=logs/m2-p0-snap.log xce=logs/m2-xce.log --out results/v7_probe

Writes probe_long.csv (run, epoch, term, group, norm, cos_total) and prints,
per run and epoch, the gradient norm that each loss term sends into block 11
of the contrastive (cl_block) and classification (ce_block) branch, plus the
plugin's / xce's share of the total. The unfreeze shock is the jump between
ep5 (block frozen; the probe still measures the 'virtual' gradient) and ep6.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def parse(path: Path) -> tuple[list[dict], list[str]]:
    probes, freq = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[GRAD PROBE JSON] "):
            probes.append(json.loads(line[len("[GRAD PROBE JSON] "):]))
        elif line.startswith("[FREQ DETAIL]"):
            freq.append(line)
    return probes, freq


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", help="tag=path.log")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    md = ["# v7 gradient probe", ""]
    for item in args.logs:
        tag, path = item.split("=", 1)
        probes, freq = parse(Path(path))
        md += [f"## {tag}", "", "| epoch | term | cl_block norm | cos | ce_block norm | cos | ce_head norm |", "|---|---|---|---|---|---|---|"]
        for rec in probes:
            ep = rec["epoch"]
            for term, entry in rec["terms"].items():
                for group, cell in entry.items():
                    if group == "loss" or cell is None:
                        continue
                    rows.append({"run": tag, "epoch": ep, "term": term, "group": group,
                                 "norm": cell.get("norm"), "cos_total": cell.get("cos_total")})

                def cell(g, key):
                    c = entry.get(g)
                    if not c or c.get(key) is None:
                        return "-"
                    return f"{c[key]:.3e}" if key == "norm" else f"{c[key]:+.2f}"

                md.append(f"| {ep} | {term} | {cell('cl_block', 'norm')} | {cell('cl_block', 'cos_total')} | "
                          f"{cell('ce_block', 'norm')} | {cell('ce_block', 'cos_total')} | {cell('ce_head', 'norm')} |")
        if freq:
            md += ["", "Prior lines:", ""] + [f"    {line}" for line in freq[:3] + (["    ..."] if len(freq) > 4 else []) + freq[-1:]]
        md.append("")
    with (args.out / "probe_long.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["run", "epoch", "term", "group", "norm", "cos_total"])
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "probe_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
