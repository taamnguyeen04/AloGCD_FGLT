"""One-command launcher for the verified ProtoTail diagnostic Kaggle kit.

Supports the 2 diagnostic runners from NCD_GCD.docx (Prototype_Tailaware, Full)
plus 3 ablation runners built from the exact same verified historical trainer
(Base, Pseudo, Prototype). Auto-detects the active Kaggle account so you can
switch accounts in your app/CLI and push one run at a time:

    python kaggle_push.py --baseline bacon --dataset-name imagenet100 --imb-ratio 20 --config Prototype_Tailaware
    python kaggle_push.py --baseline bacon --dataset-name imagenet100 --imb-ratio 20 --config Full
    python kaggle_push.py --baseline bacon --dataset-name imagenet100 --imb-ratio 20 --config Prototype
    python kaggle_push.py --baseline bacon --dataset-name imagenet100 --imb-ratio 20 --config Pseudo
    python kaggle_push.py --baseline bacon --dataset-name imagenet100 --imb-ratio 20 --config Base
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
    "diagnostics.patch",
    "prepare.py",
    "manifest.json",
    "prototype-tail.original.py",
    "full-tail.original.py",
)
SPEEDUP_PATCH_FILE = "speedup.patch"
SPEEDUP_PATCH_SHA256 = "4b39c1a664c16b0d7971b8cbcd2ac183664a878aa0366a7bf419b950ec33eec7"
SPEEDUP_LF_TARGETS = (
    "src/prototail_gcd/baselines/bacon/adapter.py",
    "src/prototail_gcd/baselines/bacon/model.py",
    "src/prototail_gcd/models/dino_backbone.py",
    "src/prototail_gcd/training/engine.py",
    "src/prototail_gcd/training/momentum_teacher.py",
)


def _ensure_kit_lf() -> None:
    """Keep kit files in LF so Windows CRLF conversion never breaks SHA256 or git apply."""
    for name in KIT_LF_FILES:
        path = KIT / name
        raw = path.read_bytes()
        if b"\r\n" in raw:
            path.write_bytes(raw.replace(b"\r\n", b"\n"))


_ensure_kit_lf()
MANIFEST = json.loads((KIT / "manifest.json").read_text(encoding="utf-8"))
BUNDLE_RE = re.compile(r'(BUNDLE_B64 = """)([A-Za-z0-9+/=\s]+)(""")')
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
DATASET_SOURCES = ["nguyntrnminhtm/gcd-data", "minhtmnguyntrn/imagenet100-cmc"]

# (canonical_mode, run_name, extra_flags, use_diagnostics_patch)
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
    "prototype_tailaware_no_teacher": "prototype_tailaware",
    "prototype-tail-no-teacher": "prototype_tailaware",
    "task18": "prototype_tailaware",
    "full": "full",
    "full-tail": "full",
    "full+tail": "full",
    "task20": "full",
    "full_no_teacher": "full_no_teacher",
    "full-no-teacher": "full_no_teacher",
    "prototype": "prototype",
    "prototype-only": "prototype",
    "prototype_only": "prototype",
    "pseudo": "pseudo",
    "pseudo-only": "pseudo",
    "pseudo_only": "pseudo",
    "base": "base",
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
    """Disable GlobalEMATeacher in train.py by forwarding --no-use-momentum-teacher from kaggle_train.py."""
    match = BUNDLE_RE.search(runner_text)
    if match is None:
        raise RuntimeError("Expected BUNDLE_B64 in runner script")
    raw_zip = base64.b64decode(match.group(2))
    packed = io.BytesIO()
    patched_kaggle_train = False
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zin, zipfile.ZipFile(packed, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "kaggle_train.py":
                text = data.decode("utf-8")
                target = 'env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}'
                if target not in text:
                    raise RuntimeError("Could not locate train.py env setup in kaggle_train.py")
                newline = "\r\n" if "\r\n" in text else "\n"
                text = text.replace(
                    target,
                    f'cmd.append("--no-use-momentum-teacher"){newline}    {target}',
                    1,
                )
                compile(text, "kaggle_train.py", "exec")
                data = text.encode("utf-8")
                patched_kaggle_train = True
            zout.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    if not patched_kaggle_train:
        raise RuntimeError("kaggle_train.py not found in bundle")
    encoded = base64.b64encode(packed.getvalue()).decode("ascii")
    updated = runner_text[:match.start(2)] + encoded + runner_text[match.end(2):]
    compile(updated, "run_script.py", "exec")
    return updated


def _inject_emeans(runner_text: str) -> str:
    """Replace sklearn KMeans inside the bundled trainer with PyTorch GPU/CPU e-means."""
    emeans_path = KIT / "emeans.py"
    if not emeans_path.is_file():
        raise RuntimeError(f"Missing e-means implementation: {emeans_path}")
    emeans_bytes = emeans_path.read_bytes().replace(b"\r\n", b"\n")
    compile(emeans_bytes, "src/prototail_gcd/utils/emeans.py", "exec")

    match = BUNDLE_RE.search(runner_text)
    if match is None:
        raise RuntimeError("Expected BUNDLE_B64 in runner script")
    raw_zip = base64.b64decode(match.group(2))
    packed = io.BytesIO()
    patched_backend = False
    patched_selector = False
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zin, zipfile.ZipFile(packed, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "src/prototail_gcd/utils/kmeans_backend.py":
                text = data.decode("utf-8")
                if "from sklearn.cluster import KMeans" not in text:
                    raise RuntimeError("Expected sklearn KMeans import in kmeans_backend.py")
                text = text.replace(
                    "from sklearn.cluster import KMeans",
                    "from prototail_gcd.utils.emeans import EMeans as KMeans",
                    1,
                )
                text = text.replace(
                    'f"[KMEANS_PROFILE] backend={backend}{gpu_info} n={x.shape[0]} "',
                    'f"[EMEANS_PROFILE] backend=emeans({backend}){gpu_info} n={x.shape[0]} "',
                    1,
                )
                compile(text, info.filename, "exec")
                data = text.encode("utf-8")
                patched_backend = True
            elif info.filename == "src/prototail_gcd/pseudo/paper_selector.py":
                text = data.decode("utf-8")
                if "from sklearn.cluster import KMeans" not in text:
                    raise RuntimeError("Expected sklearn KMeans import in paper_selector.py")
                text = text.replace(
                    "from sklearn.cluster import KMeans",
                    "from prototail_gcd.utils.emeans import EMeans as KMeans",
                    1,
                )
                compile(text, info.filename, "exec")
                data = text.encode("utf-8")
                patched_selector = True
            zout.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        zout.writestr(
            zipfile.ZipInfo("src/prototail_gcd/utils/emeans.py"),
            emeans_bytes,
            compress_type=zipfile.ZIP_DEFLATED,
        )
    if not (patched_backend and patched_selector):
        raise RuntimeError("Failed to patch kmeans_backend.py or paper_selector.py for e-means")
    encoded = base64.b64encode(packed.getvalue()).decode("ascii")
    updated = runner_text[:match.start(2)] + encoded + runner_text[match.end(2):]
    compile(updated, "run_script.py", "exec")
    return updated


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


def _inject_speedup(runner_text: str) -> tuple[str, str]:
    """Embed math-equivalent speedup.patch right after bundle extraction."""
    patch_path = KIT / SPEEDUP_PATCH_FILE
    diff = patch_path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    patch_sha = hashlib.sha256(diff.encode("utf-8")).hexdigest()
    if patch_sha != SPEEDUP_PATCH_SHA256:
        raise SystemExit(
            f"Speedup patch SHA256 mismatch: got {patch_sha}, expected {SPEEDUP_PATCH_SHA256}"
        )
    anchor = "# 2. Execute training"
    if runner_text.count(anchor) != 1:
        raise RuntimeError("Expected exactly one '# 2. Execute training' anchor in runner")
    inject = (
        "from pathlib import Path\n"
        "for _rel in " + repr(SPEEDUP_LF_TARGETS) + ":\n"
        "    _p = Path(target_dir) / _rel\n"
        "    _p.write_bytes(_p.read_bytes().replace(b'\\r\\n', b'\\n'))\n"
        "speedup_patch = Path(target_dir) / '.speedup.patch'\n"
        "speedup_patch.write_bytes(" + repr(diff) + ".encode('utf-8'))\n"
        "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '-C2', '--check', str(speedup_patch)], cwd=target_dir, check=True)\n"
        "subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '-C2', str(speedup_patch)], cwd=target_dir, check=True)\n"
    )
    updated = runner_text.replace(anchor, inject + "\n" + anchor, 1)
    compile(updated, "run_script.py", "exec")
    return updated, patch_sha


def _verify_speedup_runner(runner_text: str) -> None:
    """Verify speedup.patch applies cleanly under strict core.autocrlf=false and compiles."""
    raw_zip = base64.b64decode(_extract_bundle_b64(runner_text))
    patch_bytes = (KIT / SPEEDUP_PATCH_FILE).read_bytes().replace(b"\r\n", b"\n")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            zf.extractall(work)
        for rel in SPEEDUP_LF_TARGETS:
            p = work / rel
            p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
        sp = work / ".speedup.patch"
        sp.write_bytes(patch_bytes)
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "apply", "-C2", "--check", str(sp)],
            cwd=work,
            check=True,
        )
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "apply", "-C2", str(sp)],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "compileall", "-q", "src/prototail_gcd"],
            cwd=work,
            check=True,
        )
        assert "forward_frozen_tokens" in (work / "src/prototail_gcd/baselines/bacon/model.py").read_text(encoding="utf-8")
        assert "include_projection=False" in (work / "src/prototail_gcd/baselines/bacon/adapter.py").read_text(encoding="utf-8")
        assert "shared_frozen_tokens" in (work / "src/prototail_gcd/training/engine.py").read_text(encoding="utf-8")


def _build_unpatched_historical_kernel(
    *,
    owner: str,
    slug: str,
    out_dir: Path,
    run_name: str,
    extra_flags: list[str],
    is_private: bool,
) -> Path:
    wrapper_path = KIT / "prototype-tail.original.py"
    source = wrapper_path.read_text(encoding="utf-8")
    expected_wrapper = MANIFEST["modes"]["prototype-tail"]["wrapper_sha256"]
    if hashlib.sha256(source.encode()).hexdigest() != expected_wrapper:
        raise SystemExit("Archived wrapper SHA256 mismatch")
    match = BUNDLE_RE.search(source)
    if match is None:
        raise SystemExit("Expected source bundle in prototype-tail.original.py")
    bundle = base64.b64decode(match.group(2))
    bundle_sha = hashlib.sha256(bundle).hexdigest()
    if bundle_sha != MANIFEST["base_zip_sha256"]:
        raise SystemExit("Embedded training ZIP SHA256 mismatch")

    runner = _rewrite_runner_flags(source, run_name, extra_flags)
    kernel_dir = out_dir / "kernel"
    kernel_dir.mkdir(parents=True, exist_ok=False)
    (kernel_dir / "run_script.py").write_bytes(runner.encode("utf-8"))
    metadata = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "run_script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": is_private,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "docker_image": DOCKER_IMAGE,
        "dataset_sources": DATASET_SOURCES,
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print("Source: verified historical bundle (unpatched, no ProtoTail hooks needed)")
    print("Original bundle SHA256:", bundle_sha)
    print("Runner SHA256:", hashlib.sha256(runner.encode("utf-8")).hexdigest())
    print("Destination:", metadata["id"])
    print("Push directory:", kernel_dir)
    return kernel_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        help="Prototype_Tailaware, Full, Prototype, Pseudo, or Base",
    )
    parser.add_argument("--baseline", default="bacon", choices=["bacon"])
    parser.add_argument(
        "--dataset-name",
        default="imagenet100",
        choices=["imagenet100", "imagenet-100", "imagenet"],
    )
    parser.add_argument("--imb-ratio", type=int, default=20, choices=[20])
    parser.add_argument("--kaggle-user", default=None, help="Override detected Kaggle username")
    parser.add_argument("--tag", default=None, help="Unique run tag (default: UTC YYYYMMDD-HHMMSS)")
    parser.add_argument("--out", type=Path, default=None, help="Output build directory")
    parser.add_argument("--online", action="store_true", help="Pull wrapper from Kaggle before falling back to local snapshot")
    parser.add_argument("--no-teacher", action="store_true", help="Disable GlobalEMATeacher (passes --no-use-momentum-teacher)")
    parser.add_argument(
        "--clustering",
        choices=["sklearn", "emeans"],
        default="sklearn",
        help="Clustering backend: sklearn (original CPU KMeans, default) or emeans (PyTorch GPU e-means)",
    )
    parser.add_argument(
        "--no-speedup",
        action="store_true",
        help="Disable math-equivalent speedup.patch (enabled by default)",
    )
    parser.add_argument("--private", action="store_true", help="Keep Kaggle notebook private instead of public")
    parser.add_argument("--dry-run", action="store_true", help="Build and verify files without pushing")
    args = parser.parse_args()

    alias_key = args.config.strip().lower().replace(" ", "")
    spec_key = CONFIG_ALIASES.get(alias_key)
    if spec_key is None:
        raise SystemExit(
            f"Unsupported --config {args.config!r}. Use Prototype_Tailaware, Full, Full_no_Teacher, Prototype, Pseudo, or Base."
        )
    if args.no_teacher and spec_key == "full":
        spec_key = "full_no_teacher"
    disable_teacher = args.no_teacher or spec_key == "full_no_teacher" or "no_teacher" in alias_key or "no-teacher" in alias_key
    use_emeans = args.clustering == "emeans"
    use_speedup = not args.no_speedup

    mode, run_name, extra_flags, use_diagnostics_patch = CONFIG_SPECS[spec_key]
    if use_emeans:
        run_name = run_name + "_emeans"
    owner = detect_kaggle_username(args.kaggle_user)
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or (KIT / "runs" / tag / (f"{mode}-emeans" if use_emeans else mode))
    if out_dir.exists():
        raise SystemExit(f"Output directory already exists: {out_dir}")

    prefix = "pt-em" if use_emeans else "pt-diag"
    slug = f"{prefix}-{mode}-{tag}"
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug) or len(slug) > 50:
        raise SystemExit("Invalid tag: use lowercase letters/digits and single dashes, up to 50 characters in total slug.")

    print(f"[Active Kaggle Account] {owner}")
    print(f"[Run Config]            {mode} (--config {args.config})")
    print(f"[Clustering]            {args.clustering}")
    print(f"[Teacher]               {'DISABLED (--no-use-momentum-teacher)' if disable_teacher else 'config default'}")
    print(f"[Speedup Patch]         {'ENABLED (shared frozen ViT trunk + skip eval contrastive_head)' if use_speedup else 'DISABLED'}")

    if use_diagnostics_patch:
        prepare_mode = "full-tail" if mode in ("full-tail", "full-no-teacher") else "prototype-tail"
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
        if mode != prepare_mode or disable_teacher or use_emeans or use_speedup:
            runner_path = kernel_dir / "run_script.py"
            updated_runner = _rewrite_runner_flags(
                runner_path.read_text(encoding="utf-8"), run_name, extra_flags
            )
            if disable_teacher:
                updated_runner = _inject_no_teacher(updated_runner)
            if use_emeans:
                updated_runner = _inject_emeans(updated_runner)
            if use_speedup:
                updated_runner, sp_sha = _inject_speedup(updated_runner)
                _verify_speedup_runner(updated_runner)
                print("Speedup Patch SHA256:", sp_sha)
            runner_path.write_bytes(updated_runner.encode("utf-8"))
            print("Patched Runner SHA256:", hashlib.sha256(updated_runner.encode("utf-8")).hexdigest())
        meta_path = kernel_dir / "kernel-metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["id"] = f"{owner}/{slug}"
        meta["title"] = slug
        meta["is_private"] = bool(args.private)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    else:
        kernel_dir = _build_unpatched_historical_kernel(
            owner=owner,
            slug=slug,
            out_dir=out_dir,
            run_name=run_name,
            extra_flags=extra_flags,
            is_private=bool(args.private),
        )
        if disable_teacher or use_emeans or use_speedup:
            runner_path = kernel_dir / "run_script.py"
            updated_runner = runner_path.read_text(encoding="utf-8")
            if disable_teacher:
                updated_runner = _inject_no_teacher(updated_runner)
            if use_emeans:
                updated_runner = _inject_emeans(updated_runner)
            if use_speedup:
                updated_runner, sp_sha = _inject_speedup(updated_runner)
                _verify_speedup_runner(updated_runner)
                print("Speedup Patch SHA256:", sp_sha)
            runner_path.write_bytes(updated_runner.encode("utf-8"))
            print("Patched Runner SHA256:", hashlib.sha256(updated_runner.encode("utf-8")).hexdigest())

    print(f"[Visibility]            {'private' if args.private else 'public'} (is_private={bool(args.private)})")

    if args.dry_run:
        print(f"[Dry Run] Ready to push: kaggle kernels push -p \"{kernel_dir}\"")
        return

    subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], check=True)
    subprocess.run(["kaggle", "kernels", "status", f"{owner}/{slug}"], check=True)


if __name__ == "__main__":
    main()
