"""Recover the exact v4 source bundle that produced the M2-cl005 run.

The v3/v4 code that produced the M1/M2 ImageNet-100 numbers is not in git.
It exists only inside the Kaggle runner `run_script.py`, as a base64 ZIP
(`BUNDLE_B64`) plus four inline patches applied in a fixed order. This tool
reproduces `v5/` byte-for-byte from that runner and verifies the result, so the
imported tree can be audited instead of silently trusting a copy.

Usage:
    python tools/recover_v4_source.py --runner <path/to/run_script.py> --out v5
    python tools/recover_v4_source.py --runner ... --out v5 --check
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED_BUNDLE_SHA256 = "3a039869306600f51e8a3a54169e1d2d60980f951bec2210b512f211515b017a"

# (output name, sha256 of the patch text as embedded in the runner)
PATCH_ORDER = (
    ("speedup.patch", "4b39c1a664c16b0d7971b8cbcd2ac183664a878aa0366a7bf419b950ec33eec7"),
    ("schedules_audit.patch", "18982edaaf2cf480c95b778c81abf7419ed110ef4fb780f478b168a2537c6391"),
    ("v3_part_fix.patch", "bdd9e4340afbb4b6531a4432da37fee18f1c0b9bec56738d4640c1fc19b01bb5"),
    ("v4_step1_collapse.patch", "c5328dea592467693feb3ad0bf387787457c6aa2580eeeff4efa3915da17c48c"),
)

# Files the runner normalises from CRLF to LF before applying any patch.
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


def _load_runner(runner_path: Path) -> tuple[str, list[str]]:
    source = runner_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    bundle_b64: str | None = None
    patches: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "BUNDLE_B64" for t in node.targets
        ):
            bundle_b64 = ast.literal_eval(node.value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "write_bytes"
            and node.args
        ):
            arg = node.args[0]
            text = None
            if (
                isinstance(arg, ast.Call)
                and isinstance(arg.func, ast.Attribute)
                and arg.func.attr == "encode"
                and isinstance(arg.func.value, ast.Constant)
                and isinstance(arg.func.value.value, str)
                and arg.func.value.value.startswith("diff --git")
            ):
                text = arg.func.value.value
            if text is not None:
                patches.append((node.lineno, text))
    if bundle_b64 is None:
        raise SystemExit("BUNDLE_B64 not found in runner")
    patches.sort(key=lambda item: item[0])
    return bundle_b64, [text for _, text in patches]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def recover(runner_path: Path, out_dir: Path) -> dict[str, str]:
    bundle_b64, patches = _load_runner(runner_path)
    if len(patches) != len(PATCH_ORDER):
        raise SystemExit(f"Expected {len(PATCH_ORDER)} inline patches, found {len(patches)}")
    for (name, expected), text in zip(PATCH_ORDER, patches):
        actual = _sha(text.encode("utf-8"))
        if actual != expected:
            raise SystemExit(f"{name} SHA256 mismatch: {actual} != {expected}")

    bundle = base64.b64decode(bundle_b64.encode("ascii"))
    bundle_sha = _sha(bundle)
    if bundle_sha != EXPECTED_BUNDLE_SHA256:
        raise SystemExit(f"Bundle SHA256 mismatch: {bundle_sha} != {EXPECTED_BUNDLE_SHA256}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        archive.extractall(out_dir)

    for rel in LF_NORMALIZE_TARGETS:
        path = out_dir / rel
        if path.is_file():
            path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))

    for (name, _), text in zip(PATCH_ORDER, patches):
        patch_path = out_dir / name
        patch_path.write_bytes(text.encode("utf-8"))
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "apply", "--check", patch_path.name],
            cwd=out_dir,
            check=True,
        )
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "apply", patch_path.name],
            cwd=out_dir,
            check=True,
        )
        patch_path.unlink()

    for path in out_dir.rglob("*.py"):
        compile(path.read_bytes(), str(path), "exec")

    return {
        "bundle_sha256": bundle_sha,
        **{name: _sha(text.encode("utf-8")) for (name, _), text in zip(PATCH_ORDER, patches)},
    }


def verify_tree(out_dir: Path) -> None:
    required = (
        "src/prototail_gcd/train.py",
        "src/prototail_gcd/v3_fixes.py",
        "src/prototail_gcd/v4_step1.py",
        "src/prototail_gcd/schedules.py",
        "kaggle_train.py",
    )
    missing = [name for name in required if not (out_dir / name).is_file()]
    if missing:
        raise SystemExit(f"Recovered tree is missing: {missing}")
    marker = "v4_mode"
    if marker not in (out_dir / "src/prototail_gcd/train.py").read_text(encoding="utf-8"):
        raise SystemExit("Recovered train.py does not look like the v4 source")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("v5"))
    parser.add_argument("--check", action="store_true", help="Recover to a temp tree and compare")
    args = parser.parse_args()

    if args.check:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            fresh = Path(tmp) / "fresh"
            recover(args.runner, fresh)
            verify_tree(fresh)
            existing = {
                p.relative_to(args.out).as_posix(): _sha(p.read_bytes())
                for p in args.out.rglob("*")
                if p.is_file()
            }
            rebuilt = {
                p.relative_to(fresh).as_posix(): _sha(p.read_bytes())
                for p in fresh.rglob("*")
                if p.is_file()
            }
            if existing != rebuilt:
                diff = sorted(set(existing) ^ set(rebuilt)) or sorted(
                    k for k in existing if existing[k] != rebuilt.get(k)
                )
                raise SystemExit(f"Tree mismatch vs {args.out}: {diff[:10]}")
        print("OK: recovered tree matches", args.out)
        return

    digests = recover(args.runner, args.out)
    verify_tree(args.out)
    for name, digest in digests.items():
        print(f"{name}: {digest}")


if __name__ == "__main__":
    main()
