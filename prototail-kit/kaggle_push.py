"""One-command Kaggle launcher for RUN 01: Prototype + Tail / bank moi / D2 tat.

Branch arm specification (from Temp.docx):
- Bank clustering replay at end of warmup (epoch 31); D1/D2/inline/teacher OFF; paper_selector.py unchanged.
- Speedups (math-equivalent): share 11 frozen ViT blocks across CE/CL/Teacher, skip EMA on frozen blocks, skip 65536-dim contrastive_head in eval/selector/bank.
- Clustering: original sklearn KMeans (--kmeans-backend sklearn_cpu, no e-means).
- Base bundle SHA256: 3a039869306600f51e8a3a54169e1d2d60980f951bec2210b512f211515b017a
- Arm patch file:     prototail-kit/arm.patch (SHA256: 5a92da61c62bbd2a8af13f99e31069ede799b085039d617a5da65d8563271deb)
- Speedup patch file: prototail-kit/speedup.patch (SHA256: 4b39c1a664c16b0d7971b8cbcd2ac183664a878aa0366a7bf419b950ec33eec7)
- Run name:           bacon_imagenet100_Prototype_Tailaware_imb20_bank
- Default Kaggle slug: <account>/pt-imb20-proto-bank-v1-<UTC_TIMESTAMP> (or --tag v1)

Usage:
    python prototail-kit/kaggle_push.py --baseline bacon --dataset-name imagenet100 --imb-ratio 20 --config Prototype_Tailaware
    python prototail-kit/kaggle_push.py --baseline bacon --dataset-name imagenet100 --imb-ratio 20 --config Prototype_Tailaware --tag v1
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
    "arm.patch",
    "speedup.patch",
    "diagnostics.patch",
    "prepare.py",
    "manifest.json",
    "prototype-tail.original.py",
    "full-tail.original.py",
)

EXPECTED_DIAG_BUNDLE_SHA256 = "3a039869306600f51e8a3a54169e1d2d60980f951bec2210b512f211515b017a"
SPEEDUP_PATCH_FILE = "speedup.patch"
SPEEDUP_PATCH_SHA256 = '4b39c1a664c16b0d7971b8cbcd2ac183664a878aa0366a7bf419b950ec33eec7'
SPEEDUP_CRLF_TARGETS = (
    "src/prototail_gcd/baselines/bacon/model.py",
    "src/prototail_gcd/models/dino_backbone.py",
    "src/prototail_gcd/training/momentum_teacher.py",
)

ARM_SPEC = {
    "id": 'run01',
    "title": 'RUN 01: Prototype + Tail / bank moi / D2 tat',
    "source_doc": 'Temp.docx',
    "config_key": 'prototype_tailaware',
    "default_config": 'Prototype_Tailaware',
    "prepare_mode": 'prototype-tail',
    "old_run_name": 'bacon_imagenet100_Prototype_Tailaware_imb20',
    "new_run_name": 'bacon_imagenet100_Prototype_Tailaware_imb20_bank',
    "slug_prefix": 'pt-imb20-proto-bank',
    "patch_file": "arm.patch",
    "patch_sha256": '5a92da61c62bbd2a8af13f99e31069ede799b085039d617a5da65d8563271deb',
    "unchanged_files": ('src/prototail_gcd/pseudo/paper_selector.py',),
    "expected_new_files": ('src/prototail_gcd/methods/bank_partition.py', 'src/prototail_gcd/methods/bank_runtime.py'),
    "expected_absent_files": (),
}


def _ensure_kit_lf() -> None:
    """Keep kit files in LF so Windows CRLF conversion never breaks SHA256 or git apply."""
    for name in KIT_LF_FILES:
        path = KIT / name
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if b"\r\n" in raw:
            path.write_bytes(raw.replace(b"\r\n", b"\n"))


_ensure_kit_lf()
MANIFEST = json.loads((KIT / "manifest.json").read_text(encoding="utf-8"))

CONFIG_ALIASES = {
    "prototype_tailaware": "prototype_tailaware",
    "prototype-tail": "prototype_tailaware",
    "prototype+tail": "prototype_tailaware",
    "task18": "prototype_tailaware",
    "full": "full",
    "full-tail": "full",
    "full+tail": "full",
    "task20": "full",
    'prototype_tailaware_bank': 'prototype_tailaware',
    'prototype-tail-bank': 'prototype_tailaware',
    'proto-bank': 'prototype_tailaware',
    'run01': 'prototype_tailaware',
}


def detect_kaggle_username(cli_override: str | None = None) -> str:
    """Return the active Kaggle username without exposing tokens."""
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


def _inject_patches(runner_text: str) -> tuple[str, str, str]:
    """Embed arm.patch + speedup.patch right after bundle extraction and update --run-name."""
    patch_path = KIT / ARM_SPEC["patch_file"]
    arm_diff = patch_path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    arm_sha = hashlib.sha256(arm_diff.encode("utf-8")).hexdigest()
    if arm_sha != ARM_SPEC["patch_sha256"]:
        raise SystemExit(
            f"Arm patch SHA256 mismatch: got {arm_sha}, expected {ARM_SPEC['patch_sha256']}"
        )

    speedup_path = KIT / SPEEDUP_PATCH_FILE
    speedup_diff = speedup_path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    speedup_sha = hashlib.sha256(speedup_diff.encode("utf-8")).hexdigest()
    if speedup_sha != SPEEDUP_PATCH_SHA256:
        raise SystemExit(
            f"Speedup patch SHA256 mismatch: got {speedup_sha}, expected {SPEEDUP_PATCH_SHA256}"
        )

    encoded = _extract_bundle_b64(runner_text)
    bundle_sha = hashlib.sha256(base64.b64decode(encoded)).hexdigest()
    if bundle_sha != EXPECTED_DIAG_BUNDLE_SHA256:
        raise SystemExit(
            f"Source bundle SHA256 mismatch: got {bundle_sha}, expected {EXPECTED_DIAG_BUNDLE_SHA256}"
        )

    anchor = "# 2. Execute training"
    old_quoted = json.dumps(ARM_SPEC["old_run_name"])
    new_quoted = json.dumps(ARM_SPEC["new_run_name"])
    if runner_text.count(anchor) != 1 or runner_text.count(old_quoted) != 1:
        raise SystemExit("Base runner anchor or --run-name mismatch; verify prepare.py output.")

    inject = (
        "from pathlib import Path\n"
        "arm_patch = Path(target_dir) / '.this_arm.patch'\n"
        "arm_patch.write_bytes(" + repr(arm_diff) + ".encode('utf-8'))\n"
        "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '--check', str(arm_patch)], cwd=target_dir, check=True)\n"
        "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', str(arm_patch)], cwd=target_dir, check=True)\n"
        "for _rel in " + repr(SPEEDUP_CRLF_TARGETS) + ":\n"
        "    _p = Path(target_dir) / _rel\n"
        "    _p.write_bytes(_p.read_bytes().replace(b'\\r\\n', b'\\n'))\n"
        "speedup_patch = Path(target_dir) / '.speedup.patch'\n"
        "speedup_patch.write_bytes(" + repr(speedup_diff) + ".encode('utf-8'))\n"
        "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '--check', str(speedup_patch)], cwd=target_dir, check=True)\n"
        "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', str(speedup_patch)], cwd=target_dir, check=True)\n"
    )
    updated = runner_text.replace(anchor, inject + "\n" + anchor, 1).replace(old_quoted, new_quoted, 1)
    compile(updated, "run_script.py", "exec")
    return updated, arm_sha, speedup_sha


def _verify_arm_runner(runner_text: str) -> None:
    """Verify bundle hash, strict core.autocrlf=false git apply for both patches, compileall, and invariants."""
    encoded = _extract_bundle_b64(runner_text)
    raw_zip = base64.b64decode(encoded)
    if hashlib.sha256(raw_zip).hexdigest() != EXPECTED_DIAG_BUNDLE_SHA256:
        raise SystemExit("Patched runner altered BUNDLE_B64 unexpectedly.")
    if json.dumps(ARM_SPEC["new_run_name"]) not in runner_text:
        raise SystemExit(f"Expected --run-name {ARM_SPEC['new_run_name']!r} missing in runner.")
    if "--no-use-momentum-teacher" in runner_text:
        raise SystemExit("Unexpected --no-use-momentum-teacher flag in arm runner.")

    arm_bytes = (KIT / ARM_SPEC["patch_file"]).read_bytes().replace(b"\r\n", b"\n")
    speedup_bytes = (KIT / SPEEDUP_PATCH_FILE).read_bytes().replace(b"\r\n", b"\n")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            zf.extractall(work)
        arm_patch = work / ".this_arm.patch"
        arm_patch.write_bytes(arm_bytes)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--check", str(arm_patch)], cwd=work, check=True)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(arm_patch)], cwd=work, check=True)
        for rel in SPEEDUP_CRLF_TARGETS:
            p = work / rel
            p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
        speedup_patch = work / ".speedup.patch"
        speedup_patch.write_bytes(speedup_bytes)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--check", str(speedup_patch)], cwd=work, check=True)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(speedup_patch)], cwd=work, check=True)
        subprocess.run(
            [sys.executable, "-m", "compileall", "-q", "src/prototail_gcd"],
            cwd=work,
            check=True,
        )
        for rel in ARM_SPEC["unchanged_files"]:
            actual = hashlib.sha256((work / rel).read_bytes()).hexdigest()
            expected = MANIFEST["patched_files"][rel]
            if actual != expected:
                raise SystemExit(f"Expected {rel} to stay untouched, got SHA256 {actual}")
        for rel in ARM_SPEC["expected_new_files"]:
            if not (work / rel).is_file():
                raise SystemExit(f"Expected file missing after patch: {rel}")
        for rel in ARM_SPEC["expected_absent_files"]:
            if (work / rel).exists():
                raise SystemExit(f"Unexpected file present after patch: {rel}")
        # Confirm speedup hooks landed cleanly
        assert "forward_frozen_tokens" in (work / "src/prototail_gcd/baselines/bacon/model.py").read_text(encoding="utf-8")
        assert "include_projection=False" in (work / "src/prototail_gcd/baselines/bacon/adapter.py").read_text(encoding="utf-8")
        assert "shared_frozen_tokens" in (work / "src/prototail_gcd/training/engine.py").read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=ARM_SPEC["default_config"],
        help=f"Arm config (default for this branch: {ARM_SPEC['default_config']})",
    )
    parser.add_argument("--baseline", default="bacon", choices=["bacon"])
    parser.add_argument(
        "--dataset-name",
        default="imagenet100",
        choices=["imagenet100", "imagenet-100", "imagenet"],
    )
    parser.add_argument("--imb-ratio", type=int, default=20, choices=[20])
    parser.add_argument("--kaggle-user", default=None, help="Override detected Kaggle username")
    parser.add_argument(
        "--tag",
        default=None,
        help="Slug suffix (default: v1-YYYYMMDD-HHMMSS; pass --tag v1 for exact bare v1 slug)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output build directory")
    parser.add_argument("--online", action="store_true", help="Pull wrapper from Kaggle before falling back to local snapshot")
    parser.add_argument("--private", action="store_true", help="Keep Kaggle notebook private instead of public")
    parser.add_argument("--dry-run", action="store_true", help="Build and verify files without pushing")
    args = parser.parse_args()

    alias_key = args.config.strip().lower().replace(" ", "")
    spec_key = CONFIG_ALIASES.get(alias_key)
    if spec_key != ARM_SPEC["config_key"]:
        raise SystemExit(
            f"This branch is pinned to {ARM_SPEC['title']} (use --config {ARM_SPEC['default_config']}). "
            f"Got --config {args.config!r}."
        )

    owner = detect_kaggle_username(args.kaggle_user)
    tag = args.tag or ("v1-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    slug = f"{ARM_SPEC['slug_prefix']}-{tag}"
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug) or len(slug) > 50:
        raise SystemExit("Invalid tag: use lowercase letters/digits and single dashes, up to 50 characters in total slug.")

    out_dir = args.out or (KIT / "runs" / tag / ARM_SPEC["id"])
    if out_dir.exists():
        raise SystemExit(f"Output directory already exists: {out_dir}")

    print(f"[Active Kaggle Account] {owner}")
    print(f"[Arm Spec]              {ARM_SPEC['title']} ({ARM_SPEC['source_doc']})")
    print(f"[Run Name]              {ARM_SPEC['new_run_name']}")
    print("[Clustering]            sklearn_cpu (original KMeans, no e-means)")
    print("[Speedup Patch]         shared frozen ViT trunk (CE/CL/Teacher) + skip eval contrastive_head")

    prepare_mode = ARM_SPEC["prepare_mode"]
    cmd = [
        sys.executable,
        str(KIT / "prepare.py"),
        prepare_mode,
        "--owner",
        owner,
        "--tag",
        tag,
        "--out",
        str(out_dir),
    ]
    if not args.online:
        cmd.append("--offline")
    subprocess.run(cmd, cwd=KIT, check=True)

    kernel_dir = out_dir / "kernel"
    runner_path = kernel_dir / "run_script.py"
    updated_runner, arm_sha, speedup_sha = _inject_patches(runner_path.read_text(encoding="utf-8"))
    runner_path.write_bytes(updated_runner.encode("utf-8"))
    _verify_arm_runner(updated_runner)

    meta_path = kernel_dir / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("id_no", None)
    meta["id"] = f"{owner}/{slug}"
    meta["title"] = slug
    meta["is_private"] = bool(args.private)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print("Base Bundle SHA256:    ", EXPECTED_DIAG_BUNDLE_SHA256)
    print("Arm Patch SHA256:      ", arm_sha)
    print("Speedup Patch SHA256:  ", speedup_sha)
    print("Patched Runner SHA256: ", hashlib.sha256(updated_runner.encode("utf-8")).hexdigest())
    print("Pre-push Verification:  PASSED (strict Linux git apply, compileall, invariants)")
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
