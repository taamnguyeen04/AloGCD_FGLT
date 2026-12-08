"""Unified Kaggle launcher for V4 Step-1 Anti-Collapse Suite + V3 root fixes + Schedules #1-#6.

V4 Step-1 Experiments (default: 100 epochs, eval_interval=10, 5-restart KMeans eval, Teacher ON, TF32 OFF):

    python prototail-kit/kaggle_push.py --exp m1-lpft  --seed 0
    python prototail-kit/kaggle_push.py --exp m2-full  --seed 0
    python prototail-kit/kaggle_push.py --exp m2-gated --seed 0
    python prototail-kit/kaggle_push.py --exp b-bia    --seed 0

V3 Root-Fix Experiments (e1-bacon | e1-proto | e2-part | e3-pseudo), Schedules #1-#6, and legacy --config modes remain supported.
"""

from __future__ import annotations

import argparse
import ast
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

KIT = Path(__file__).resolve().parent
KIT_LF_FILES = (
    "speedup.patch",
    "schedules_audit.patch",
    "v3_part_fix.patch",
    "v4_step1_collapse.patch",
    "diagnostics.patch",
    "prepare.py",
    "manifest.json",
    "prototype-tail.original.py",
    "full-tail.original.py",
)
SPEEDUP_PATCH_FILE = "speedup.patch"
SPEEDUP_PATCH_SHA256 = "4b39c1a664c16b0d7971b8cbcd2ac183664a878aa0366a7bf419b950ec33eec7"
SCHEDULES_PATCH_FILE = "schedules_audit.patch"
SCHEDULES_PATCH_SHA256 = "18982edaaf2cf480c95b778c81abf7419ed110ef4fb780f478b168a2537c6391"
V3_PATCH_FILE = "v3_part_fix.patch"
V3_PATCH_SHA256 = "bdd9e4340afbb4b6531a4432da37fee18f1c0b9bec56738d4640c1fc19b01bb5"
V4_PATCH_FILE = "v4_step1_collapse.patch"
V4_PATCH_SHA256 = "c5328dea592467693feb3ad0bf387787457c6aa2580eeeff4efa3915da17c48c"
EXPECTED_DIAG_BUNDLE_SHA256 = "3a039869306600f51e8a3a54169e1d2d60980f951bec2210b512f211515b017a"

LF_NORMALIZE_TARGETS = (
    "kaggle_train.py",
    "src/prototail_gcd/baselines/bacon/adapter.py",
    "src/prototail_gcd/baselines/bacon/model.py",
    "src/prototail_gcd/data/imagenet100.py",
    "src/prototail_gcd/methods/prototail.py",
    "src/prototail_gcd/models/dino_backbone.py",
    "src/prototail_gcd/pseudo/paper_selector.py",
    "src/prototail_gcd/train.py",
    "src/prototail_gcd/training/engine.py",
    "src/prototail_gcd/training/momentum_teacher.py",
)

V3_EXP_SPECS: dict[str, tuple[str, str, str, list[str]]] = {
    "e1_bacon": (
        "e1-bacon",
        "prototype-tail",
        "E1a: Pure BaCon + GlobalEMATeacher (no ProtoTail parts, no pseudo)",
        ["--v3-mode", "e1_bacon", "--use-momentum-teacher"],
    ),
    "e1_proto": (
        "e1-proto",
        "prototype-tail",
        "E1b: Current Proto+Tail + GlobalEMATeacher (baseline part branch, no pseudo)",
        ["--v3-mode", "e1_proto", "--use-parts", "--gate-warm-start-from-support", "--use-momentum-teacher"],
    ),
    "e2_part_fix": (
        "e2-part",
        "prototype-tail",
        "E2: Proto+Tail + Teacher + Fix 1 (2-view part self-distill + SS-KMeans init + continuous novel EMA) + Fix 4 (fixed capacity gates)",
        ["--v3-mode", "e2_part_fix", "--use-parts", "--use-momentum-teacher"],
    ),
    "e3_part_cluster_pseudo": (
        "e3-pseudo",
        "full-tail",
        "E3: E2 + Fix 2 (per-sample SS-KMeans multi-restart consensus novel pseudo-labels, no D1, no inline head-argmax)",
        ["--v3-mode", "e3_part_cluster_pseudo", "--use-parts", "--use-momentum-teacher"],
    ),
}

V3_EXP_ALIASES: dict[str, str] = {
    "e1_bacon": "e1_bacon",
    "e1-bacon": "e1_bacon",
    "e1a": "e1_bacon",
    "bacon": "e1_bacon",
    "e1_proto": "e1_proto",
    "e1-proto": "e1_proto",
    "e1b": "e1_proto",
    "e2": "e2_part_fix",
    "e2_part": "e2_part_fix",
    "e2-part": "e2_part_fix",
    "e2_part_fix": "e2_part_fix",
    "e2-part-fix": "e2_part_fix",
    "e3": "e3_part_cluster_pseudo",
    "e3_pseudo": "e3_part_cluster_pseudo",
    "e3-pseudo": "e3_part_cluster_pseudo",
    "e3_part_cluster_pseudo": "e3_part_cluster_pseudo",
    "e3-part-cluster-pseudo": "e3_part_cluster_pseudo",
}

V4_EXP_SPECS: dict[str, tuple[str, str, str, list[str]]] = {
    "m1_lpft": (
        "m1-lpft",
        "prototype-tail",
        "M1: BaCon + Teacher + LP-FT (5-ep Block 11 freeze, backbone_lr_scale=0.2, 3-ep ramp)",
        ["--v4-mode", "m1_lpft", "--use-momentum-teacher", "--disable-tf32", "--rank-audit"],
    ),
    "m2_full": (
        "m2-full",
        "prototype-tail",
        "M2-full: M1 (LP-FT) + uniform full-space feature distillation to ep0 DINOv2 (no gate)",
        ["--v4-mode", "m2_full", "--use-momentum-teacher", "--disable-tf32", "--rank-audit"],
    ),
    "m2_gated": (
        "m2-gated",
        "prototype-tail",
        "M2-gated: M1 (LP-FT) + Known-distance-gated feature distillation to ep0 DINOv2 (zero-oracle D_L gate)",
        ["--v4-mode", "m2_gated", "--use-momentum-teacher", "--disable-tf32", "--rank-audit"],
    ),
    "b_bia": (
        "b-bia",
        "prototype-tail",
        "BIA Baseline (ICLR 2026): BaCon + Teacher + nuclear-norm Bures-Isotropy Alignment loss",
        ["--v4-mode", "b_bia", "--use-momentum-teacher", "--disable-tf32", "--rank-audit"],
    ),
}

V4_EXP_ALIASES: dict[str, str] = {
    "m1": "m1_lpft",
    "m1_lpft": "m1_lpft",
    "m1-lpft": "m1_lpft",
    "lpft": "m1_lpft",
    "lp-ft": "m1_lpft",
    "m2_full": "m2_full",
    "m2-full": "m2_full",
    "m2full": "m2_full",
    "m2_gated": "m2_gated",
    "m2-gated": "m2_gated",
    "m2gated": "m2_gated",
    "m2": "m2_gated",
    "b_bia": "b_bia",
    "b-bia": "b_bia",
    "bia": "b_bia",
    "bacon_bia": "b_bia",
    "bacon-bia": "b_bia",
}

SCHEDULE_SPECS = {
    "s1_d2_proto": ("s1", "#1: Proto known -> D2 -> Proto novel (NO D1)"),
    "s2_d2_proto_d1": ("s2", "#2: Proto known -> D2 -> Proto novel -> Guarded D1 late"),
    "s3_em_alt": ("s3", "#3: Interleaved EM: D2 -> Proto novel -> Guarded D1"),
    "s4_d1_first": ("s4", "#4: Proto known -> Early D1 -> Late D2 -> Proto novel"),
    "s5_d2_no_proto": ("s5", "#5: Proto known -> D2 (NO Proto novel, NO D1)"),
    "s6_joint_ot": ("s6", "#6: Joint 2-Tier Unbalanced Sinkhorn OT (ideal.md §14.3)"),
}

SCHEDULE_ALIASES = {
    "none": None,
    "legacy": None,
    "s1": "s1_d2_proto",
    "1": "s1_d2_proto",
    "s1_d2_proto": "s1_d2_proto",
    "s2": "s2_d2_proto_d1",
    "2": "s2_d2_proto_d1",
    "s2_d2_proto_d1": "s2_d2_proto_d1",
    "s3": "s3_em_alt",
    "3": "s3_em_alt",
    "s3_em_alt": "s3_em_alt",
    "s4": "s4_d1_first",
    "4": "s4_d1_first",
    "s4_d1_first": "s4_d1_first",
    "s5": "s5_d2_no_proto",
    "5": "s5_d2_no_proto",
    "s5_d2_no_proto": "s5_d2_no_proto",
    "s6": "s6_joint_ot",
    "6": "s6_joint_ot",
    "s6_joint_ot": "s6_joint_ot",
}


def _ensure_kit_lf() -> None:
    for name in KIT_LF_FILES:
        path = KIT / name
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if b"\r\n" in raw:
            path.write_bytes(raw.replace(b"\r\n", b"\n"))


_ensure_kit_lf()
MANIFEST = json.loads((KIT / "manifest.json").read_text(encoding="utf-8"))
BUNDLE_RE = re.compile(r'(BUNDLE_B64 = """)([A-Za-z0-9+/=\s]+)(""")')
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
DATASET_SOURCES = ["nguyntrnminhtm/gcd-data", "minhtmnguyntrn/imagenet100-cmc"]

CONFIG_SPECS: dict[str, tuple[str, str, list[str], bool]] = {
    "prototype_tailaware": (
        "prototype-tail",
        "bacon_imagenet100_Prototype_Tailaware_imb20",
        ["--use-parts", "--gate-warm-start-from-support"],
        True,
    ),
    "full": (
        "full-tail",
        "bacon_imagenet100_Full_imb20",
        ["--use-parts", "--enable-pseudo-labeling", "--enable-novel-pseudo", "--gate-warm-start-from-support"],
        True,
    ),
    "full_no_teacher": (
        "full-no-teacher",
        "bacon_imagenet100_Full_no_Teacher_imb20",
        ["--use-parts", "--enable-pseudo-labeling", "--enable-novel-pseudo", "--gate-warm-start-from-support"],
        True,
    ),
    "prototype": (
        "prototype",
        "bacon_imagenet100_Prototype_imb20",
        ["--use-parts", "--ablate-adaptive-capacity"],
        True,
    ),
    "pseudo": (
        "pseudo",
        "bacon_imagenet100_Pseudo_imb20",
        ["--enable-pseudo-labeling", "--enable-novel-pseudo"],
        False,
    ),
    "base": (
        "base",
        "bacon_imagenet100_Base_imb20",
        [],
        False,
    ),
}

CONFIG_ALIASES = {
    "prototype_tailaware": "prototype_tailaware",
    "prototype-tail": "prototype_tailaware",
    "prototype+tail": "prototype_tailaware",
    "task18": "prototype_tailaware",
    "full": "full",
    "full-tail": "full",
    "full+tail": "full",
    "task20": "full",
    "full_no_teacher": "full_no_teacher",
    "full-no-teacher": "full_no_teacher",
    "prototype": "prototype",
    "pseudo": "pseudo",
    "base": "base",
}


def detect_kaggle_username(cli_override: str | None = None) -> str:
    if cli_override:
        return cli_override.strip().lower()
    for env_var in ("KAGGLE_USERNAME", "KAGGLE_USER_NAME", "KAGGLE_USER"):
        value = os.environ.get(env_var)
        if value:
            return value.strip().lower()
    try:
        import kaggle
        cfg = getattr(kaggle.api, "config_values", {}) or {}
        username = cfg.get("username")
        if username:
            return str(username).strip().lower()
    except Exception:
        pass
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        try:
            data = json.loads(kaggle_json.read_text(encoding="utf-8"))
            if data.get("username"):
                return str(data["username"]).strip().lower()
        except Exception:
            pass
    raise SystemExit(
        "Could not detect active Kaggle username. Sign in via Kaggle CLI/app or pass --kaggle-user <username>."
    )


def _extract_bundle_b64(runner_text: str) -> str:
    tree = ast.parse(runner_text)
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "BUNDLE_B64"
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise RuntimeError("Expected BUNDLE_B64 assignment in runner script")


def _rewrite_runner_flags(
    runner_text: str,
    run_name: str,
    extra_flags: list[str],
    *,
    epochs: int | None = None,
    eval_interval: int | None = None,
) -> str:
    updated, count_name = re.subn(
        r'"--run-name", "[^"]+"',
        f'"--run-name", {json.dumps(run_name)}',
        runner_text,
        count=1,
    )
    updated, count_flags = re.subn(
        r"extra_flags = \[[^\n]*\]",
        f"extra_flags = {repr(extra_flags)}",
        updated,
        count=1,
    )
    if count_name != 1 or count_flags != 1:
        raise RuntimeError("Failed to update run_name or extra_flags in runner template")
    if epochs is not None:
        updated, count_ep = re.subn(
            r'"--epochs", "[^"]+"',
            f'"--epochs", "{int(epochs)}"',
            updated,
            count=1,
        )
        if count_ep != 1:
            raise RuntimeError("Failed to update --epochs in runner template")
    if eval_interval is not None:
        updated, count_ei = re.subn(
            r'"--eval-interval", "[^"]+"',
            f'"--eval-interval", "{int(eval_interval)}"',
            updated,
            count=1,
        )
        if count_ei != 1:
            raise RuntimeError("Failed to update --eval-interval in runner template")
    compile(updated, "run_script.py", "exec")
    return updated


def _inject_no_teacher(runner_text: str) -> str:
    match = BUNDLE_RE.search(runner_text)
    if match is None:
        raise RuntimeError("Expected BUNDLE_B64 in runner script")
    raw_zip = base64.b64decode(match.group(2))
    packed = io.BytesIO()
    patched = False
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zin, zipfile.ZipFile(packed, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "kaggle_train.py":
                text = data.decode("utf-8")
                target = 'env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}'
                if target not in text:
                    raise RuntimeError("Could not locate env setup in kaggle_train.py")
                newline = "\r\n" if "\r\n" in text else "\n"
                text = text.replace(target, f'cmd.append("--no-use-momentum-teacher"){newline}    {target}', 1)
                compile(text, "kaggle_train.py", "exec")
                data = text.encode("utf-8")
                patched = True
            zout.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    if not patched:
        raise RuntimeError("kaggle_train.py not found in bundle")
    encoded = base64.b64encode(packed.getvalue()).decode("ascii")
    updated = runner_text[:match.start(2)] + encoded + runner_text[match.end(2):]
    compile(updated, "run_script.py", "exec")
    return updated


def _inject_patches(
    runner_text: str,
    *,
    include_speedup: bool,
    include_schedules: bool,
    include_v3: bool,
    include_v4: bool = False,
) -> tuple[str, str | None, str | None, str | None, str | None]:
    anchor = "# 2. Execute training"
    if runner_text.count(anchor) != 1:
        raise RuntimeError("Expected single '# 2. Execute training' anchor")
    lines = [
        "from pathlib import Path",
        "for _rel in " + repr(LF_NORMALIZE_TARGETS) + ":",
        "    _p = Path(target_dir) / _rel",
        "    if _p.is_file():",
        "        _p.write_bytes(_p.read_bytes().replace(b'\\r\\n', b'\\n'))",
    ]
    sp_sha: str | None = None
    sc_sha: str | None = None
    v3_sha: str | None = None
    v4_sha: str | None = None
    if include_speedup:
        sp_diff = (KIT / SPEEDUP_PATCH_FILE).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
        sp_sha = hashlib.sha256(sp_diff.encode("utf-8")).hexdigest()
        if sp_sha != SPEEDUP_PATCH_SHA256:
            raise SystemExit(f"Speedup patch SHA256 mismatch: {sp_sha} != {SPEEDUP_PATCH_SHA256}")
        lines.extend([
            "speedup_patch = Path(target_dir) / '.speedup.patch'",
            "speedup_patch.write_bytes(" + repr(sp_diff) + ".encode('utf-8'))",
            "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '-C2', '--check', str(speedup_patch)], cwd=target_dir, check=True)",
            "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '-C2', str(speedup_patch)], cwd=target_dir, check=True)",
        ])
    if include_schedules:
        if not include_speedup:
            raise SystemExit("schedules_audit.patch requires speedup.patch to be enabled.")
        sc_diff = (KIT / SCHEDULES_PATCH_FILE).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
        sc_sha = hashlib.sha256(sc_diff.encode("utf-8")).hexdigest()
        if sc_sha != SCHEDULES_PATCH_SHA256:
            raise SystemExit(f"Schedules patch SHA256 mismatch: {sc_sha} != {SCHEDULES_PATCH_SHA256}")
        lines.extend([
            "sched_patch = Path(target_dir) / '.schedules_audit.patch'",
            "sched_patch.write_bytes(" + repr(sc_diff) + ".encode('utf-8'))",
            "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '--check', str(sched_patch)], cwd=target_dir, check=True)",
            "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', str(sched_patch)], cwd=target_dir, check=True)",
        ])
    if include_v3:
        if not (include_speedup and include_schedules):
            raise SystemExit("v3_part_fix.patch requires speedup.patch and schedules_audit.patch.")
        v3_diff = (KIT / V3_PATCH_FILE).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
        v3_sha = hashlib.sha256(v3_diff.encode("utf-8")).hexdigest()
        if v3_sha != V3_PATCH_SHA256:
            raise SystemExit(f"V3 patch SHA256 mismatch: {v3_sha} != {V3_PATCH_SHA256}")
        lines.extend([
            "v3_patch = Path(target_dir) / '.v3_part_fix.patch'",
            "v3_patch.write_bytes(" + repr(v3_diff) + ".encode('utf-8'))",
            "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '--check', str(v3_patch)], cwd=target_dir, check=True)",
            "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', str(v3_patch)], cwd=target_dir, check=True)",
        ])
    if include_v4:
        if not (include_speedup and include_schedules and include_v3):
            raise SystemExit("v4_step1_collapse.patch requires speedup, schedules_audit, and v3_part_fix patches.")
        v4_diff = (KIT / V4_PATCH_FILE).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
        v4_sha = hashlib.sha256(v4_diff.encode("utf-8")).hexdigest()
        if v4_sha != V4_PATCH_SHA256:
            raise SystemExit(f"V4 patch SHA256 mismatch: {v4_sha} != {V4_PATCH_SHA256}")
        lines.extend([
            "v4_patch = Path(target_dir) / '.v4_step1_collapse.patch'",
            "v4_patch.write_bytes(" + repr(v4_diff) + ".encode('utf-8'))",
            "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '--check', str(v4_patch)], cwd=target_dir, check=True)",
            "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', str(v4_patch)], cwd=target_dir, check=True)",
        ])
    inject = "\n".join(lines) + "\n"
    updated = runner_text.replace(anchor, inject + "\n" + anchor, 1)
    compile(updated, "run_script.py", "exec")
    return updated, sp_sha, sc_sha, v3_sha, v4_sha


def _verify_runner(
    runner_text: str,
    *,
    include_speedup: bool,
    include_schedules: bool,
    include_v3: bool,
    include_v4: bool = False,
) -> None:
    raw_zip = base64.b64decode(_extract_bundle_b64(runner_text))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            zf.extractall(work)
        for rel in LF_NORMALIZE_TARGETS:
            p = work / rel
            if p.is_file():
                p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
        if include_speedup:
            sp = work / ".speedup.patch"
            sp.write_bytes((KIT / SPEEDUP_PATCH_FILE).read_bytes().replace(b"\r\n", b"\n"))
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-C2", "--check", str(sp)], cwd=work, check=True)
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-C2", str(sp)], cwd=work, check=True)
        if include_schedules:
            sc = work / ".schedules_audit.patch"
            sc.write_bytes((KIT / SCHEDULES_PATCH_FILE).read_bytes().replace(b"\r\n", b"\n"))
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--check", str(sc)], cwd=work, check=True)
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(sc)], cwd=work, check=True)
        if include_v3:
            v3 = work / ".v3_part_fix.patch"
            v3.write_bytes((KIT / V3_PATCH_FILE).read_bytes().replace(b"\r\n", b"\n"))
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--check", str(v3)], cwd=work, check=True)
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(v3)], cwd=work, check=True)
        if include_v4:
            v4 = work / ".v4_step1_collapse.patch"
            v4.write_bytes((KIT / V4_PATCH_FILE).read_bytes().replace(b"\r\n", b"\n"))
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--check", str(v4)], cwd=work, check=True)
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(v4)], cwd=work, check=True)
        subprocess.run([sys.executable, "-m", "compileall", "-q", "src/prototail_gcd", "kaggle_train.py"], cwd=work, check=True)
        if include_schedules:
            assert (work / "src/prototail_gcd/schedules.py").is_file()
        if include_v3:
            assert (work / "src/prototail_gcd/v3_fixes.py").is_file()
        if include_v4:
            assert (work / "src/prototail_gcd/v4_step1.py").is_file()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exp",
        "--v3-mode",
        "--v4-mode",
        dest="exp",
        default=None,
        help="Experiment: m1-lpft | m2-full | m2-gated | b-bia | e1-bacon | e1-proto | e2-part | e3-pseudo",
    )
    parser.add_argument(
        "--schedule",
        default="none",
        help="V2 Schedule #1-#6: s1|s2|s3|s4|s5|s6 (or none)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Legacy --config mode when neither --exp nor --schedule is set",
    )
    parser.add_argument("--seed", type=int, default=0, help="Training random seed (default: 0)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs (default: 100 for --exp, 200 otherwise)")
    parser.add_argument("--eval-interval", type=int, default=None, help="Override eval interval (default: 10 for --exp, 5 otherwise)")
    parser.add_argument("--eval-kmeans-restarts", type=int, default=None, help="Number of KMeans seeds to average per eval (default: 5 for --exp)")
    parser.add_argument("--detach-part-backbone", action="store_true", help="Detach patch_tokens before LatentPartModule (for E2/E3 ablation)")
    parser.add_argument("--consensus-restarts", type=int, default=None, help="Override E3 SS-KMeans consensus restarts (default: 10)")
    parser.add_argument("--consensus-threshold", type=float, default=None, help="Override E3 per-sample consensus threshold (default: 0.8)")
    # V4 Step-1 optional hyperparameter overrides
    parser.add_argument("--head-warmup-epochs", type=int, default=None, help="V4 LP-FT epochs freezing Block 11 (default: 5 for M1/M2)")
    parser.add_argument("--backbone-lr-scale", type=float, default=None, help="V4 LP-FT backbone LR scale after warmup (default: 0.2)")
    parser.add_argument("--backbone-ramp-epochs", type=int, default=None, help="V4 LP-FT linear ramp epochs (default: 3)")
    parser.add_argument("--ep0-distill-weight", type=float, default=None, help="V4 ep0 feature distillation weight (default: 1.0 full / 1.5 gated)")
    parser.add_argument("--ep0-distill-weight-cl", type=float, default=None, help="V4 optional separate ep0 distill weight for contrastive (cl) branch")
    parser.add_argument("--gate-sharpness", type=float, default=None, help="V4 M2-gated sigmoid sharpness (default: 12.0)")
    parser.add_argument("--gate-percentile", type=float, default=None, help="V4 M2-gated D_L percentile for tau_kn (default: 25.0)")
    parser.add_argument("--use-orth-proj", action="store_true", help="V4 M2 ablation: project ep0 distill onto P_orth(Q_0)")
    parser.add_argument("--bia-weight", type=float, default=None, help="V4 BIA nuclear-norm loss weight (default: 1.0)")
    parser.add_argument("--disable-tf32", action=argparse.BooleanOptionalAction, default=None, help="Disable TF32 for T4 <-> A6000 parity (auto-ON for V4)")
    parser.add_argument("--rank-audit", action=argparse.BooleanOptionalAction, default=None, help="Enable [AUDIT RANK] logging at ep 1,2,5,6 and eval intervals")
    parser.add_argument("--baseline", default="bacon", choices=["bacon"])
    parser.add_argument("--dataset-name", default="imagenet100", choices=["imagenet100", "imagenet-100", "imagenet"])
    parser.add_argument("--imb-ratio", type=int, default=20, choices=[20])
    parser.add_argument("--kaggle-user", default=None, help="Override detected Kaggle username")
    parser.add_argument("--tag", default=None, help="Slug suffix (default: UTC YYYYMMDD-HHMMSS)")
    parser.add_argument("--out", type=Path, default=None, help="Output build directory")
    parser.add_argument("--online", action="store_true", help="Pull wrapper from Kaggle before falling back to local snapshot")
    parser.add_argument("--no-teacher", action="store_true", help="Disable GlobalEMATeacher")
    parser.add_argument("--no-speedup", action="store_true", help="Disable speedup.patch (legacy only)")
    parser.add_argument("--private", action="store_true", help="Keep Kaggle notebook private instead of public")
    parser.add_argument("--dry-run", action="store_true", help="Build and verify files without pushing")
    args = parser.parse_args()

    v3_key: str | None = None
    v4_key: str | None = None
    if args.exp:
        raw_exp = args.exp.strip().lower()
        v4_key = V4_EXP_ALIASES.get(raw_exp)
        if v4_key is None:
            v3_key = V3_EXP_ALIASES.get(raw_exp)
        if v4_key is None and v3_key is None:
            raise SystemExit(
                f"Unsupported --exp {args.exp!r}. Use m1-lpft | m2-full | m2-gated | b-bia | e1-bacon | e1-proto | e2-part | e3-pseudo."
            )
        if args.schedule and args.schedule.strip().lower() not in ("none", "legacy"):
            raise SystemExit("Cannot combine --exp with --schedule.")

    sched_key_raw = args.schedule.strip().lower().replace("-", "_")
    if sched_key_raw not in SCHEDULE_ALIASES:
        raise SystemExit(f"Unsupported --schedule {args.schedule!r}.")
    schedule_name = SCHEDULE_ALIASES[sched_key_raw]

    disable_teacher = bool(args.no_teacher)
    use_speedup = not args.no_speedup
    use_v4_patch = (
        (v4_key is not None)
        or (args.rank_audit is not None)
        or (args.disable_tf32 is not None)
    )
    use_v3_patch = (v3_key is not None) or use_v4_patch
    use_schedules_patch = (schedule_name is not None) or use_v3_patch

    if v4_key is not None:
        short_id, prepare_mode, desc, base_flags = V4_EXP_SPECS[v4_key]
        epochs = int(args.epochs) if args.epochs is not None else 100
        eval_interval = int(args.eval_interval) if args.eval_interval is not None else 10
        extra_flags = list(base_flags)
        if disable_teacher:
            extra_flags = [f for f in extra_flags if f != "--use-momentum-teacher"]
            extra_flags.append("--no-use-momentum-teacher")
        if args.disable_tf32 is False:
            extra_flags = [f for f in extra_flags if f != "--disable-tf32"]
            extra_flags.append("--no-disable-tf32")
        if args.rank_audit is False:
            extra_flags = [f for f in extra_flags if f != "--rank-audit"]
            extra_flags.append("--no-rank-audit")
        extra_flags.extend(["--seed", str(args.seed)])
        if args.eval_kmeans_restarts is not None:
            extra_flags.extend(["--eval-kmeans-restarts", str(args.eval_kmeans_restarts)])
        if args.head_warmup_epochs is not None:
            extra_flags.extend(["--head-warmup-epochs", str(args.head_warmup_epochs)])
        if args.backbone_lr_scale is not None:
            extra_flags.extend(["--backbone-lr-scale", str(args.backbone_lr_scale)])
        if args.backbone_ramp_epochs is not None:
            extra_flags.extend(["--backbone-ramp-epochs", str(args.backbone_ramp_epochs)])
        if args.ep0_distill_weight is not None:
            extra_flags.extend(["--ep0-distill-weight", str(args.ep0_distill_weight)])
        if args.ep0_distill_weight_cl is not None:
            extra_flags.extend(["--ep0-distill-weight-cl", str(args.ep0_distill_weight_cl)])
        if args.gate_sharpness is not None:
            extra_flags.extend(["--gate-sharpness", str(args.gate_sharpness)])
        if args.gate_percentile is not None:
            extra_flags.extend(["--gate-percentile", str(args.gate_percentile)])
        if args.use_orth_proj:
            extra_flags.append("--use-orth-proj")
        if args.bia_weight is not None:
            extra_flags.extend(["--bia-weight", str(args.bia_weight)])
        suffix_run = f"_s{args.seed}" + ("_orth" if args.use_orth_proj else "") + ("_nt" if disable_teacher else "")
        run_name = f"bacon_imagenet100_{v4_key}_imb20_ep{epochs}{suffix_run}"
        slug_base = f"pt-{short_id}-s{args.seed}" + ("-orth" if args.use_orth_proj else "") + ("-nt" if disable_teacher else "")
        out_leaf = f"{v4_key}-s{args.seed}" + ("-orth" if args.use_orth_proj else "") + ("-nt" if disable_teacher else "")
        mode_label = f"v4:{v4_key} — {desc}"
    elif v3_key is not None:
        short_id, prepare_mode, desc, base_flags = V3_EXP_SPECS[v3_key]
        epochs = int(args.epochs) if args.epochs is not None else 100
        eval_interval = int(args.eval_interval) if args.eval_interval is not None else 10
        extra_flags = list(base_flags)
        if disable_teacher:
            extra_flags = [f for f in extra_flags if f != "--use-momentum-teacher"]
            extra_flags.append("--no-use-momentum-teacher")
        if args.disable_tf32 is True:
            extra_flags.append("--disable-tf32")
        elif args.disable_tf32 is False:
            extra_flags.append("--no-disable-tf32")
        if args.rank_audit is True:
            extra_flags.append("--rank-audit")
        elif args.rank_audit is False:
            extra_flags.append("--no-rank-audit")
        extra_flags.extend(["--seed", str(args.seed)])
        if args.detach_part_backbone:
            extra_flags.append("--detach-part-backbone")
        if args.eval_kmeans_restarts is not None:
            extra_flags.extend(["--eval-kmeans-restarts", str(args.eval_kmeans_restarts)])
        if args.consensus_restarts is not None:
            extra_flags.extend(["--consensus-restarts", str(args.consensus_restarts)])
        if args.consensus_threshold is not None:
            extra_flags.extend(["--consensus-threshold", str(args.consensus_threshold)])
        suffix_run = f"_s{args.seed}" + ("_det" if args.detach_part_backbone else "") + ("_nt" if disable_teacher else "")
        run_name = f"bacon_imagenet100_{v3_key}_imb20_ep{epochs}{suffix_run}"
        slug_base = f"pt-{short_id}-s{args.seed}" + ("-det" if args.detach_part_backbone else "") + ("-nt" if disable_teacher else "")
        out_leaf = f"{v3_key}-s{args.seed}" + ("-det" if args.detach_part_backbone else "") + ("-nt" if disable_teacher else "")
        mode_label = f"v3:{v3_key} — {desc}"
    else:
        epochs = args.epochs
        eval_interval = args.eval_interval
        cfg_str = args.config or ("Full" if schedule_name is not None else None)
        if not cfg_str:
            raise SystemExit("Pass --exp m1-lpft|m2-full|m2-gated|b-bia|e1-bacon|e1-proto|e2-part|e3-pseudo OR --schedule s1..s6 OR --config ...")
        alias_key = cfg_str.strip().lower().replace(" ", "")
        spec_key = CONFIG_ALIASES.get(alias_key)
        if spec_key is None:
            raise SystemExit(f"Unsupported --config {cfg_str!r}.")
        if args.no_teacher and spec_key == "full":
            spec_key = "full_no_teacher"
        disable_teacher = args.no_teacher or spec_key == "full_no_teacher"
        mode, run_name, extra_flags, use_diagnostics_patch = CONFIG_SPECS[spec_key]
        if not use_diagnostics_patch:
            raise SystemExit("Requires diagnostics-patched base (Full / Prototype_Tailaware).")
        extra_flags = list(extra_flags)
        if args.seed != 0:
            extra_flags.extend(["--seed", str(args.seed)])
        if schedule_name is not None:
            short_id, sched_desc = SCHEDULE_SPECS[schedule_name]
            run_name = f"bacon_imagenet100_{schedule_name}_imb20" + ("_noteacher" if disable_teacher else "")
            extra_flags.extend(["--schedule", schedule_name])
            slug_base = f"pt-{short_id}" + ("-nt" if disable_teacher else "")
            out_leaf = schedule_name + ("-nt" if disable_teacher else "")
            mode_label = f"schedule:{schedule_name} — {sched_desc}"
        else:
            slug_base = f"pt-diag-{mode}"
            out_leaf = mode
            mode_label = f"legacy:{mode}"
        prepare_mode = "full-tail" if mode in ("full-tail", "full-no-teacher") else "prototype-tail"

    owner = detect_kaggle_username(args.kaggle_user)
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = f"{slug_base}-{tag}"
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug) or len(slug) > 50:
        raise SystemExit(f"Invalid slug {slug!r} (len={len(slug)}): lowercase letters/digits/dashes, max 50 chars. Pass a shorter --tag.")

    out_dir = args.out or (KIT / "runs" / tag / out_leaf)
    if out_dir.exists():
        raise SystemExit(f"Output directory already exists: {out_dir}")

    print(f"[Active Kaggle Account] {owner}")
    print(f"[Mode]                  {mode_label}")
    print(f"[Run Name]              {run_name}")
    print(f"[Seed / Epochs / Eval]  seed={args.seed} | epochs={epochs or 200} | eval_interval={eval_interval or 5}")
    print(f"[Clustering]            sklearn_cpu (original KMeans{', 5-restart mean±std' if use_v3_patch else ''})")
    print(f"[Teacher]               {'DISABLED' if disable_teacher else 'ACTIVE (GlobalEMATeacher m0=0.996)'}")
    print(f"[Patches]               speedup={use_speedup} schedules={use_schedules_patch} v3_fix={use_v3_patch} v4_step1={use_v4_patch}")

    cmd = [
        sys.executable, str(KIT / "prepare.py"), prepare_mode,
        "--owner", owner, "--tag", tag, "--out", str(out_dir),
    ]
    if not args.online:
        cmd.append("--offline")
    subprocess.run(cmd, cwd=KIT, check=True)

    kernel_dir = out_dir / "kernel"
    runner_path = kernel_dir / "run_script.py"
    updated_runner = _rewrite_runner_flags(
        runner_path.read_text(encoding="utf-8"),
        run_name,
        extra_flags,
        epochs=epochs,
        eval_interval=eval_interval,
    )
    if disable_teacher and not use_v3_patch:
        updated_runner = _inject_no_teacher(updated_runner)
    if use_speedup or use_schedules_patch or use_v3_patch or use_v4_patch:
        updated_runner, sp_sha, sc_sha, v3_sha, v4_sha = _inject_patches(
            updated_runner,
            include_speedup=use_speedup,
            include_schedules=use_schedules_patch,
            include_v3=use_v3_patch,
            include_v4=use_v4_patch,
        )
        _verify_runner(
            updated_runner,
            include_speedup=use_speedup,
            include_schedules=use_schedules_patch,
            include_v3=use_v3_patch,
            include_v4=use_v4_patch,
        )
        if sp_sha:
            print("Speedup Patch SHA256:  ", sp_sha)
        if sc_sha:
            print("Schedules Patch SHA256:", sc_sha)
        if v3_sha:
            print("V3 PartFix Patch SHA256:", v3_sha)
        if v4_sha:
            print("V4 Step1 Patch SHA256:  ", v4_sha)
    runner_path.write_bytes(updated_runner.encode("utf-8"))
    print("Patched Runner SHA256: ", hashlib.sha256(updated_runner.encode("utf-8")).hexdigest())

    meta_path = kernel_dir / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("id_no", None)
    meta["id"] = f"{owner}/{slug}"
    meta["title"] = slug
    meta["is_private"] = bool(args.private)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print("Final Destination:     ", meta["id"])
    print("Push Directory:        ", kernel_dir)
    print(f"[Visibility]            {'private' if args.private else 'public'} (is_private={bool(args.private)})")

    if args.dry_run:
        print(f'[Dry Run] Ready to push: kaggle kernels push -p "{kernel_dir}"')
        return

    subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], check=True)
    subprocess.run(["kaggle", "kernels", "status", f"{owner}/{slug}"], check=True)


if __name__ == "__main__":
    main()
