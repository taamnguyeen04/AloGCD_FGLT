"""Unified Kaggle launcher for ProtoTail Schedules #1-#6 (prototail_nguyen_v2_schedules).

Runs all 6 experimental schedules from a SINGLE branch on top of the verified
diagnostic bundle + math-equivalent speedup.patch + rich stdout/JSONL auditing:

    python prototail-kit/kaggle_push.py --schedule s1   # #1: Proto known -> D2 -> Proto novel (no D1)
    python prototail-kit/kaggle_push.py --schedule s5   # #5: Proto known -> D2 (no Proto novel, no D1)
    python prototail-kit/kaggle_push.py --schedule s2   # #2: #1 + Guarded D1 late
    python prototail-kit/kaggle_push.py --schedule s3   # #3: Interleaved EM (D2 -> Proto novel -> Guarded D1)
    python prototail-kit/kaggle_push.py --schedule s4   # #4: Early D1 -> Late D2 -> Proto novel
    python prototail-kit/kaggle_push.py --schedule s6   # #6: Joint 2-Tier Unbalanced Sinkhorn OT (ideal.md)

Legacy modes without --schedule also remain supported via --config.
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
    "diagnostics.patch",
    "prepare.py",
    "manifest.json",
    "prototype-tail.original.py",
    "full-tail.original.py",
)
SPEEDUP_PATCH_FILE = "speedup.patch"
SPEEDUP_PATCH_SHA256 = '4b39c1a664c16b0d7971b8cbcd2ac183664a878aa0366a7bf419b950ec33eec7'
SCHEDULES_PATCH_FILE = "schedules_audit.patch"
SCHEDULES_PATCH_SHA256 = '18982edaaf2cf480c95b778c81abf7419ed110ef4fb780f478b168a2537c6391'
EXPECTED_DIAG_BUNDLE_SHA256 = "3a039869306600f51e8a3a54169e1d2d60980f951bec2210b512f211515b017a"

LF_NORMALIZE_TARGETS = (
    "kaggle_train.py",
    "src/prototail_gcd/baselines/bacon/adapter.py",
    "src/prototail_gcd/baselines/bacon/model.py",
    "src/prototail_gcd/models/dino_backbone.py",
    "src/prototail_gcd/training/engine.py",
    "src/prototail_gcd/training/momentum_teacher.py",
)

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


def _rewrite_runner_flags(runner_text: str, run_name: str, extra_flags: list[str]) -> str:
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


def _inject_patches(runner_text: str, *, include_speedup: bool, include_schedules: bool) -> tuple[str, str | None, str | None]:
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
    inject = "\n".join(lines) + "\n"
    updated = runner_text.replace(anchor, inject + "\n" + anchor, 1)
    compile(updated, "run_script.py", "exec")
    return updated, sp_sha, sc_sha


def _verify_runner(runner_text: str, *, include_speedup: bool, include_schedules: bool) -> None:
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
        subprocess.run([sys.executable, "-m", "compileall", "-q", "src/prototail_gcd", "kaggle_train.py"], cwd=work, check=True)
        if include_schedules:
            assert (work / "src/prototail_gcd/schedules.py").is_file()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schedule",
        default="none",
        help="Schedule #1-#6: s1|s2|s3|s4|s5|s6 (or s1_d2_proto..s6_joint_ot, or none for legacy --config)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Defaults to Full when --schedule is set; otherwise Prototype_Tailaware, Full, Full_no_Teacher, Prototype, Pseudo, Base",
    )
    parser.add_argument("--baseline", default="bacon", choices=["bacon"])
    parser.add_argument("--dataset-name", default="imagenet100", choices=["imagenet100", "imagenet-100", "imagenet"])
    parser.add_argument("--imb-ratio", type=int, default=20, choices=[20])
    parser.add_argument("--kaggle-user", default=None, help="Override detected Kaggle username")
    parser.add_argument("--tag", default=None, help="Slug suffix (default: UTC YYYYMMDD-HHMMSS; e.g. --tag v1)")
    parser.add_argument("--out", type=Path, default=None, help="Output build directory")
    parser.add_argument("--online", action="store_true", help="Pull wrapper from Kaggle before falling back to local snapshot")
    parser.add_argument("--no-teacher", action="store_true", help="Disable GlobalEMATeacher (passes --no-use-momentum-teacher)")
    parser.add_argument("--no-speedup", action="store_true", help="Disable speedup.patch (only allowed when --schedule none)")
    parser.add_argument("--private", action="store_true", help="Keep Kaggle notebook private instead of public")
    parser.add_argument("--dry-run", action="store_true", help="Build and verify files without pushing")
    args = parser.parse_args()

    sched_key_raw = args.schedule.strip().lower().replace("-", "_")
    if sched_key_raw not in SCHEDULE_ALIASES:
        raise SystemExit(f"Unsupported --schedule {args.schedule!r}. Use s1..s6 (or s1_d2_proto..s6_joint_ot, or none).")
    schedule_name = SCHEDULE_ALIASES[sched_key_raw]

    cfg_str = args.config or ("Full" if schedule_name is not None else None)
    if not cfg_str:
        raise SystemExit("Pass --schedule s1..s6 OR --config Prototype_Tailaware|Full|Full_no_Teacher|Prototype|Pseudo|Base.")
    alias_key = cfg_str.strip().lower().replace(" ", "")
    spec_key = CONFIG_ALIASES.get(alias_key)
    if spec_key is None:
        raise SystemExit(f"Unsupported --config {cfg_str!r}.")
    if args.no_teacher and spec_key == "full":
        spec_key = "full_no_teacher"
    disable_teacher = args.no_teacher or spec_key == "full_no_teacher"
    use_speedup = not args.no_speedup
    use_schedules_patch = schedule_name is not None

    mode, run_name, extra_flags, use_diagnostics_patch = CONFIG_SPECS[spec_key]
    extra_flags = list(extra_flags)
    if schedule_name is not None:
        short_id, sched_desc = SCHEDULE_SPECS[schedule_name]
        run_name = f"bacon_imagenet100_{schedule_name}_imb20" + ("_noteacher" if disable_teacher else "")
        extra_flags.extend(["--schedule", schedule_name])
        slug_base = f"pt-{short_id}" + ("-nt" if disable_teacher else "")
        out_leaf = schedule_name + ("-nt" if disable_teacher else "")
    else:
        sched_desc = "legacy (no --schedule)"
        slug_base = f"pt-diag-{mode}"
        out_leaf = mode

    owner = detect_kaggle_username(args.kaggle_user)
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = f"{slug_base}-{tag}"
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug) or len(slug) > 50:
        raise SystemExit("Invalid tag: use lowercase letters/digits and single dashes, up to 50 characters in total slug.")

    out_dir = args.out or (KIT / "runs" / tag / out_leaf)
    if out_dir.exists():
        raise SystemExit(f"Output directory already exists: {out_dir}")

    print(f"[Active Kaggle Account] {owner}")
    print(f"[Schedule]              {schedule_name or 'none'} — {sched_desc}")
    print(f"[Run Name]              {run_name}")
    print(f"[Clustering]            sklearn_cpu (original KMeans)")
    print(f"[Teacher]               {'DISABLED (--no-use-momentum-teacher)' if disable_teacher else 'config default'}")
    print(f"[Speedup Patch]         {'ENABLED' if use_speedup else 'DISABLED'}")

    if not use_diagnostics_patch:
        raise SystemExit("Schedules v2 branch requires diagnostics-patched base (Full / Prototype_Tailaware).")

    prepare_mode = "full-tail" if mode in ("full-tail", "full-no-teacher") else "prototype-tail"
    cmd = [
        sys.executable, str(KIT / "prepare.py"), prepare_mode,
        "--owner", owner, "--tag", tag, "--out", str(out_dir),
    ]
    if not args.online:
        cmd.append("--offline")
    subprocess.run(cmd, cwd=KIT, check=True)

    kernel_dir = out_dir / "kernel"
    runner_path = kernel_dir / "run_script.py"
    updated_runner = _rewrite_runner_flags(runner_path.read_text(encoding="utf-8"), run_name, extra_flags)
    if disable_teacher:
        updated_runner = _inject_no_teacher(updated_runner)
    if use_speedup or use_schedules_patch:
        updated_runner, sp_sha, sc_sha = _inject_patches(
            updated_runner, include_speedup=use_speedup, include_schedules=use_schedules_patch
        )
        _verify_runner(updated_runner, include_speedup=use_speedup, include_schedules=use_schedules_patch)
        if sp_sha:
            print("Speedup Patch SHA256:  ", sp_sha)
        if sc_sha:
            print("Schedules Patch SHA256:", sc_sha)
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
