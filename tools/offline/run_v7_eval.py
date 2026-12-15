"""One driver for the whole v7 offline evaluation (O0-O10 + result bundle).

  python tools/offline/run_v7_eval.py --manifest tools/offline/manifest_v7.json --dry-run
  python tools/offline/run_v7_eval.py --manifest tools/offline/manifest_v7.json
  python tools/offline/run_v7_eval.py --manifest tools/offline/manifest_v7.json --steps o4
  python tools/offline/run_v7_eval.py --manifest tools/offline/manifest_v7.json --steps bundle

Every step is idempotent: finished outputs are skipped (use --force to redo).
A failed command is logged and the driver continues with whatever does not
depend on it; status_<steps>.json lists what ran, what was skipped and why
(one file per invocation, so a GPU step and a CPU step can run side by side in
two terminals). Each
command's full output goes to <out_root>/logs/.

The bundle step zips every summary (md/json/csv) - no features, caches or
checkpoints - into <out_root>/v7_eval_bundle.zip: that one file is what to send
back for analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STEPS = ("check", "o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7", "o8", "o9", "o10", "bundle")


class Driver:
    def __init__(self, manifest: dict, *, dry_run: bool, force: bool, attention: bool, o0_scope: str = "all",
                 label: str = "all") -> None:
        self.m = manifest
        self.label = label
        self.o0_scope = o0_scope
        self.dry = dry_run
        self.force = force
        self.attention = attention
        self.out = Path(manifest["out_root"])
        self.feats = self.out / "feats"
        self.logs = self.out / "logs"
        self.status: dict[str, Any] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}, "missing_files": []}
        if not self.dry:
            self.feats.mkdir(parents=True, exist_ok=True)
            self.logs.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ helpers
    def path(self, run: str, epoch: int | None = None) -> Path | None:
        """Existing file for a run's final state (first existing candidate) or one snapshot."""
        spec = self.m["runs"][run]
        base = Path(self.m["ckpt_dirs"][spec["dir"]])
        if epoch is None:
            names = spec["final"] if isinstance(spec["final"], list) else [spec["final"]]
        else:
            if "snap_pattern" not in spec or epoch not in spec.get("snap_epochs", []):
                return None
            names = [spec["snap_pattern"].format(epoch=epoch)]
        for name in names:
            if (base / name).exists():
                return base / name
        if self.dry:
            return base / names[0]
        label = " | ".join(str(base / n) for n in names) + ("  (optional)" if spec.get("optional") else "")
        if label not in self.status["missing_files"]:
            self.status["missing_files"].append(label)
        return None

    def needed_snapshots(self) -> set[tuple[str, int]]:
        """Snapshots whose test features some later step reads (O5 groups, O3 sets)."""
        need = set()
        for g in self.m.get("o5_groups", []):
            need |= {(r, int(e)) for r in g["runs"] for e in g["epochs"]}
        for item in self.m.get("o3_sets", []):
            need |= {(t, int(e)) for t, e in item["items"] if e != "final"}
        return need

    def common(self) -> list[str]:
        return ["--data-root", str(self.m["data_root"]), "--splits-root", str(self.m["splits_root"]),
                "--device", str(self.m.get("device", "cuda")),
                "--eval-batch-size", str(self.m.get("eval_batch_size", 64)),
                "--num-workers", str(self.m.get("num_workers", 0))]

    def run(self, step: str, name: str, cmd: list[str], env_src: str | None = None) -> bool:
        record = self.status["steps"].setdefault(step, {})
        printable = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        if self.dry:
            print(f"[dry-run] {step}/{name}: {printable}")
            record[name] = "dry-run"
            return True
        env = dict(os.environ)
        src = env_src or self.m.get("pt_src")
        if src:
            env["PT_SRC"] = str(src)
        log = self.logs / f"{step}_{name}.log"
        t0 = time.time()
        print(f"[{step}] {name} ...", flush=True)
        with log.open("w", encoding="utf-8") as fh:
            fh.write(printable + "\n\n")
            fh.flush()
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(HERE.parents[1]))
        ok = proc.returncode == 0
        record[name] = {"ok": ok, "seconds": round(time.time() - t0, 1), "log": str(log)}
        if not ok:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
            print(f"[{step}] {name} FAILED (exit {proc.returncode}); last lines of {log}:\n  " + "\n  ".join(tail), flush=True)
        self.save_status()
        return ok

    def skip(self, step: str, name: str, why: str) -> None:
        self.status["steps"].setdefault(step, {})[name] = f"skipped: {why}"
        print(f"[{step}] {name} skipped: {why}", flush=True)

    def save_status(self) -> None:
        if not self.dry:
            (self.out / f"status_{self.label}.json").write_text(json.dumps(self.status, indent=2), encoding="utf-8")

    def npz(self, tag: str, split: str) -> Path:
        return self.feats / f"{tag}_{split}.npz"

    def have(self, tag: str, split: str) -> bool:
        return self.dry or self.npz(tag, split).exists()

    def py(self, script: str) -> list[str]:
        return [sys.executable, str(HERE / script)]

    # ------------------------------------------------------------ check
    def check(self) -> None:
        """Inventory: which files exist and which epoch each final checkpoint holds."""
        import torch

        rows = []
        for tag, spec in self.m["runs"].items():
            p = self.path(tag)
            row = {"run": tag, "file": str(p) if p else "MISSING", "epoch": "", "size_mb": "",
                   "snapshots": ",".join(str(e) for e in spec.get("snap_epochs", []) if self.path(tag, e)),
                   "optional": bool(spec.get("optional"))}
            if p is not None and not self.dry:
                row["size_mb"] = round(p.stat().st_size / 1e6, 1)
                try:
                    try:
                        ck = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
                    except Exception:
                        ck = torch.load(p, map_location="cpu", weights_only=False)
                    row["epoch"] = ck.get("epoch", "?")
                    del ck
                except Exception as exc:  # noqa: BLE001 - report, keep going
                    row["epoch"] = f"unreadable: {exc.__class__.__name__}"
            rows.append(row)
            flag = ""
            if row["file"] == "MISSING":
                flag = "  <- optional, ignored" if row["optional"] else "  <- MISSING"
            elif row["epoch"] not in ("", 100):
                flag = f"  <- epoch {row['epoch']} (not 100)"
            print(f"[check] {tag:16s} epoch={row['epoch']!s:5s} snaps=[{row['snapshots']}] {row['file']}{flag}", flush=True)
        self.status["inventory"] = rows
        if not self.dry:
            import csv
            with (self.out / "inventory.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        self.save_status()

    # --------------------------------------------------------------- O0
    def o0(self) -> None:
        splits = self.m.get("o0_splits", ["test", "du", "dist"])
        for tag, spec in self.m["runs"].items():
            final = self.path(tag)
            if final is None:
                self.skip("o0", tag, "final checkpoint missing")
                continue
            if self.o0_scope == "snapshots":
                pass
            elif not self.force and all(self.npz(tag, s).exists() for s in splits):
                self.skip("o0", tag, "done")
            else:
                self.run("o0", tag, self.py("o0_extract.py") + ["--ckpt", str(final), "--tag", tag, "--splits", ",".join(splits),
                                                                 "--out", str(self.feats)] + self.common(), spec.get("pt_src"))
            need = self.needed_snapshots()
            for ep in ([] if self.o0_scope == "finals" else spec.get("snap_epochs", [])):
                if not self.m.get("o0_all_snapshots", False) and (tag, int(ep)) not in need:
                    continue
                stag = f"{tag}_ep{ep:03d}"
                if not self.force and self.npz(stag, "test").exists():
                    continue
                snap = self.path(tag, ep)
                if snap is None:
                    self.skip("o0", stag, "snapshot missing")
                    continue
                if final is not None and snap.resolve() == final.resolve() and self.npz(tag, "test").exists():
                    if not self.dry:
                        shutil.copyfile(self.npz(tag, "test"), self.npz(stag, "test"))
                    continue
                self.run("o0", stag, self.py("o0_extract.py") + ["--ckpt", str(snap), "--tag", stag, "--splits", "test",
                                                                  "--out", str(self.feats)] + self.common(), spec.get("pt_src"))
        cfg = self.path(self.m["config_from"])
        if self.o0_scope == "snapshots":
            return
        if cfg is None:
            self.skip("o0", "ep0", "config_from checkpoint missing")
        elif not self.force and all(self.npz("ep0", s).exists() for s in splits):
            self.skip("o0", "ep0", "done")
        else:
            self.run("o0", "ep0", self.py("o0_extract.py") + ["--pretrained", "--config-from", str(cfg), "--tag", "ep0",
                                                               "--splits", ",".join(splits), "--out", str(self.feats)] + self.common())

    # --------------------------------------------------------------- O1
    def o1(self) -> None:
        for group in self.m.get("o1_groups", []):
            for split in group.get("splits", ["test"]):
                for feat in group.get("features", ["cl", "concat"]):
                    name = f"{group['name']}_{feat}_{split}"
                    out = self.out / "o1" / name
                    if not self.force and (out / "summary.json").exists():
                        self.skip("o1", name, "done")
                        continue
                    runs = [r for r in group["runs"] if self.have(r, split)]
                    if group["ref"] not in runs:
                        self.skip("o1", name, f"ref {group['ref']} has no {split} features")
                        continue
                    if len(runs) < 2:
                        self.skip("o1", name, "fewer than two runs available")
                        continue
                    cmd = self.py("o1_leak_anatomy.py") + ["--runs"] + [f"{r}={self.npz(r, split)}" for r in runs] + [
                        "--ref", group["ref"], "--features", feat, "--seeds", self.m.get("o1_seeds", "0,1,2"),
                        "--out", str(out)]
                    if self.have("ep0", split):
                        cmd += ["--ep0", str(self.npz("ep0", split))]
                    self.run("o1", name, cmd)

    # --------------------------------------------------------------- O2
    def o2(self) -> None:
        out = self.out / "o2"
        if not self.force and (out / "summary.json").exists():
            self.skip("o2", "all", "done")
            return
        runs = [r for r in self.m.get("o2_runs", []) if self.have(r, "dist")]
        if not runs:
            self.skip("o2", "all", "no dist features")
            return
        self.run("o2", "all", self.py("o2_prior_audit.py") + ["--runs"] + [f"{r}={self.npz(r, 'dist')}" for r in runs]
                 + ["--out", str(out)])

    # --------------------------------------------------------------- O3
    def o3(self) -> None:
        for item in self.m.get("o3_sets", []):
            out = self.out / "o3" / item["name"]
            if not self.force and (out / "o3_report.json").exists():
                self.skip("o3", item["name"], "done")
                continue
            ckpts = []
            for tag, ep in item["items"]:
                p = self.path(tag) if ep == "final" else self.path(tag, int(ep))
                if p is not None:
                    ckpts.append(f"{tag if ep == 'final' else f'{tag}_ep{int(ep):03d}'}={p}")
            if not ckpts:
                self.skip("o3", item["name"], "no checkpoints")
                continue
            cmd = self.py("o3_block11_anatomy.py") + ["--ckpts"] + ckpts + [
                "--num-known", str(self.m.get("num_known", 50)), "--npz-dir", str(self.feats), "--split", "test",
                "--out", str(out)] + self.common()
            if self.attention:
                cmd += ["--attention", "--n-images", "512"]
            self.run("o3", item["name"], cmd)

    # --------------------------------------------------------------- O4
    def o4(self) -> None:
        cfg = self.path(self.m["config_from"])
        for source in self.m.get("o4_sources", []):
            base = self.out / "o4" / source
            cache, results = base / "cache", base / "results"
            if source == "pretrained":
                if cfg is None:
                    self.skip("o4", source, "config_from missing")
                    continue
                src_args = ["--source", "pretrained", "--config-from", str(cfg)]
            else:
                p = self.path(source)
                if p is None:
                    self.skip("o4", source, "checkpoint missing")
                    continue
                src_args = ["--source", str(p)]
            if self.force or not (cache / "meta.json").exists():
                ok = self.run("o4", f"{source}_cache", self.py("o4_part_ceiling.py") + ["cache"] + src_args
                              + ["--out", str(cache)] + self.common(),
                              self.m["runs"].get(source, {}).get("pt_src"))
                if not ok:
                    continue
            if not self.force and (results / "rows.json").exists():
                self.skip("o4", f"{source}_run", "done")
                continue
            self.run("o4", f"{source}_run", self.py("o4_part_ceiling.py") + [
                "run", "--cache", str(cache), "--out", str(results), "--device", str(self.m.get("device", "cuda"))]
                + (["--in-ram"] if self.m.get("o4_in_ram", True) else []))

    # --------------------------------------------------------------- O5
    def o5(self) -> None:
        for group in self.m.get("o5_groups", []):
            out = self.out / "o5" / group["name"]
            if not self.force and (out / "verdict.json").exists():
                self.skip("o5", group["name"], "done")
                continue
            epochs = group["epochs"]
            runs = [r for r in group["runs"] if all(self.have(f"{r}_ep{e:03d}", "test") for e in epochs)]
            if group["ref"] not in runs or len(runs) < 2:
                self.skip("o5", group["name"], "snapshots missing for the ref or all runs")
                continue
            self.run("o5", group["name"], self.py("o5_trajectory.py") + [
                "--feats", str(self.feats), "--split", "test", "--runs"] + runs + [
                "--ref", group["ref"], "--epochs", ",".join(str(e) for e in epochs),
                "--lock-epoch", str(group.get("lock_epoch", 10)), "--out", str(out)])

    # --------------------------------------------------------------- O6
    def o6(self) -> None:
        num_known = self.m.get("num_known", 50)
        for item in self.m.get("o6_sets", []):
            out = self.out / "o6" / item["name"]
            if not self.force and (out / "summary.json").exists():
                self.skip("o6", item["name"], "done")
                continue
            effects = []
            for name, group, tag in item["effects"]:
                csv = self.out / "o1" / f"{group}_cl_test" / f"per_class_delta_{tag}.csv"
                if self.dry or csv.exists():
                    effects.append(f"{name}={csv}")
            if len(effects) < 2:
                self.skip("o6", item["name"], "fewer than two effects available (run o1 first)")
                continue
            self.run("o6", item["name"], self.py("o6_consistency.py") + ["--effects"] + effects
                     + ["--num-known", str(num_known), "--out", str(out)])

    # --------------------------------------------------------------- O7
    def o7(self) -> None:
        cfg = self.m.get("o7")
        if not cfg:
            self.skip("o7", "all", "no 'o7' block in the manifest")
            return
        for split in cfg.get("splits", ["test"]):
            out = self.out / "o7" / split
            if not self.force and (out / "summary.json").exists():
                self.skip("o7", split, "done")
                continue
            if not self.have("ep0", split):
                self.skip("o7", split, f"ep0 has no {split} features")
                continue
            runs = [r for r in cfg["runs"] if self.have(r, split)]
            if len(runs) < 3:
                self.skip("o7", split, "fewer than three runs with features")
                continue
            self.run("o7", split, self.py("o7_sibling_geometry.py") + ["--runs"] + [f"{r}={self.npz(r, split)}" for r in runs]
                     + ["--ep0", str(self.npz("ep0", split)), "--seeds", str(cfg.get("km_seeds", "0,1,2")),
                        "--fragile-range", str(cfg.get("fragile_range", 30)), "--out", str(out)])

    # --------------------------------------------------------------- O8
    def o8(self) -> None:
        cfg = self.m.get("o8")
        if not cfg:
            self.skip("o8", "all", "no 'o8' block in the manifest")
            return
        for split in cfg.get("splits", ["test"]):
            out = self.out / "o8" / split
            if not self.force and (out / "summary.json").exists():
                self.skip("o8", split, "done")
                continue
            o7 = self.out / "o7" / split / "summary.json"
            if not (self.dry or o7.exists()):
                self.skip("o8", split, "run o7 first (needs its fragile list)")
                continue
            runs = [r for r in cfg["runs"] if self.have(r, split)]
            if not runs:
                self.skip("o8", split, "no run with features")
                continue
            self.run("o8", split, self.py("o8_counterfactual.py") + ["--runs"] + [f"{r}={self.npz(r, split)}" for r in runs]
                     + ["--o7-summary", str(o7), "--seeds", str(cfg.get("km_seeds", "0,1")), "--out", str(out)])

    # --------------------------------------------------------------- O9
    def o9(self) -> None:
        cfg = self.m.get("o9")
        if not cfg:
            self.skip("o9", "all", "no 'o9' block in the manifest")
            return
        for split in cfg.get("splits", ["test"]):
            out = self.out / "o9" / split
            if not self.force and (out / "summary.json").exists():
                self.skip("o9", split, "done")
                continue
            o7 = self.out / "o7" / split / "summary.json"
            if not (self.dry or o7.exists()):
                self.skip("o9", split, "run o7 first (needs its fragile list)")
                continue
            runs = [r for r in cfg["runs"] if self.have(r, split) and self.have(r, "dist")]
            if not runs:
                self.skip("o9", split, "no run with both dist and split features")
                continue
            self.run("o9", split, self.py("o9_labelfree.py") + ["--runs", *runs, "--feats", str(self.feats), "--split", split,
                                                               "--o7-summary", str(o7), "--seeds", str(cfg.get("km_seeds", "0,1")),
                                                               "--out", str(out)])

    # -------------------------------------------------------------- O10
    def o10(self) -> None:
        cfg = self.m.get("o10")
        if not cfg:
            base = self.m.get("o9")
            if not base:
                self.skip("o10", "all", "no 'o10' (or 'o9') block in the manifest")
                return
            cfg = {"runs": base["runs"], "splits": base.get("splits", ["test"])}
            print("[o10] no 'o10' block in the manifest: using the o9 runs and splits")
        for split in cfg.get("splits", ["test"]):
            out = self.out / "o10" / split
            if not self.force and (out / "summary.json").exists():
                self.skip("o10", split, "done")
                continue
            runs = [r for r in cfg["runs"] if self.have(r, split)]
            if not runs:
                self.skip("o10", split, "no run with features for this split")
                continue
            cmd = self.py("o10_tail_merge.py") + ["--runs", *runs, "--feats", str(self.feats), "--split", split,
                                                  "--seeds", str(cfg.get("seeds", "0,1")),
                                                  "--ratios", str(cfg.get("ratios", "2,3,5")), "--out", str(out)]
            o7 = self.out / "o7" / split / "summary.json"
            if self.dry or o7.exists():
                cmd += ["--o7-summary", str(o7)]
            self.run("o10", split, cmd)

    # ------------------------------------------------------------ bundle
    def bundle(self) -> None:
        target = self.out / "v7_eval_bundle.zip"
        if self.dry:
            print(f"[dry-run] bundle -> {target}")
            return
        keep = (".md", ".json", ".csv", ".log")
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(self.out.rglob("*")):
                if not p.is_file() or p == target or p.suffix not in keep:
                    continue
                rel = p.relative_to(self.out)
                if rel.parts[0] == "feats" or "cache" in rel.parts:
                    continue
                zf.write(p, rel.as_posix())
        print(f"[bundle] wrote {target} ({target.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--steps", default="all", help="comma list of " + ",".join(STEPS) + " or 'all'")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--o3-attention", action="store_true", help="also measure block-11 attention (GPU)")
    parser.add_argument("--o0-scope", choices=("all", "finals", "snapshots"), default="all",
                        help="o0 only: final checkpoints (+ep0), only the snapshots later steps need, or both")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    steps = STEPS if args.steps == "all" else tuple(s.strip() for s in args.steps.split(","))
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise SystemExit(f"unknown steps: {unknown}")
    label = "-".join(steps) + ("" if args.o0_scope == "all" or "o0" not in steps else f"_{args.o0_scope}")
    drv = Driver(manifest, dry_run=args.dry_run, force=args.force, attention=args.o3_attention, o0_scope=args.o0_scope,
                 label=label)
    for step in steps:
        getattr(drv, step)()
    drv.status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    drv.save_status()
    if drv.status["missing_files"]:
        print("\nMissing checkpoint files (their steps were skipped):\n  " + "\n  ".join(drv.status["missing_files"]))


if __name__ == "__main__":
    main()
