"""Generate Kaggle notebooks for the IJCAI wave-1 matrix (C10).

Each notebook is a self-contained Kaggle *script* kernel: it carries the whole
v5 source tree as a base64 ZIP (`BUNDLE_B64`), unpacks it into the working
directory, then shells out to `kaggle_train.py` with that run's flags. Nothing
is downloaded from git at run time, so the kernel is reproducible and works
with Internet off (given the dataset is attached).

Usage:
    # Build every wave-1 notebook (does not push):
    python tools/kaggle_wave1.py --owner <kaggle-user> --out build/wave1

    # Build then push one:
    python tools/kaggle_wave1.py --owner <kaggle-user> --out build/wave1 --push

    # List the matrix without writing anything:
    python tools/kaggle_wave1.py --list

The generated kernel-metadata.json pins the same docker image and dataset
sources as the historical cl005 kernel.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
V5 = REPO / "v5"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
)
DATASET_SOURCES = ["nguyntrnminhtm/gcd-data", "minhtmnguyntrn/imagenet100-cmc"]

# Every run pays the same eval cost; the common block mirrors the spec's
# "Common ImageNet-100-LT arguments".
IN100_COMMON = [
    "--baseline", "bacon",
    "--dataset-slug", "minhtmnguyntrn/imagenet100-cmc",
    "--dataset-name", "imagenet100",
    "--imb-ratio", "20",
    "--epochs", "100",
    "--eval-interval", "10",
    "--batch-size", "128",
    "--kmeans-backend", "sklearn_cpu",
    "--disable-tf32",
    "--rank-audit",
    "--eval-du-km5-from", "50",
    "--dump-features", "final",
]

CUB_COMMON = [
    "--baseline", "bacon",
    "--dataset-name", "cub",
    "--imb-ratio", "20",
    "--epochs", "100",
    "--eval-interval", "10",
    "--batch-size", "128",
    "--kmeans-backend", "sklearn_cpu",
    "--disable-tf32",
    "--rank-audit",
    "--eval-du-km5-from", "50",
    "--dump-features", "final",
]

# (slug, description, dataset, recipe flags). Seeds are expanded below.
WAVE1 = [
    # --- ImageNet-100-LT (docx B / D are explicit rows here) ---
    ("ijcai-w1-in100-m1-p0-s0", "docx B: M1 + P0", "in100",
     ["--recipe", "m1", "--proto", "p0"]),
    ("ijcai-w1-in100-r1-p0-ta-ca-s0", "docx D: R1 + P0 + TA + CA", "in100",
     ["--recipe", "d"]),
    ("ijcai-w1-in100-m2-p0-ta-ca-s0", "M2 + P0 + TA + CA", "in100",
     ["--recipe", "m2", "--proto", "p0", "--proto-ta", "--proto-ca"]),
    ("ijcai-w1-in100-hw-s0", "head-warmup alias", "in100",
     ["--recipe", "hw"]),
    ("ijcai-w1-in100-r1-p0-ta-s0", "docx C (optional): R1 + P0 + TA", "in100",
     ["--recipe", "c"]),
    # --- CUB-LT ladder ---
    ("ijcai-w1-cub-r1", "base ladder r1", "cub", ["--recipe", "r1"]),
    ("ijcai-w1-cub-r2", "base ladder r2", "cub", ["--recipe", "r2"]),
    ("ijcai-w1-cub-hw", "base ladder hw", "cub", ["--recipe", "hw"]),
    ("ijcai-w1-cub-m1", "base ladder m1", "cub", ["--recipe", "m1"]),
    ("ijcai-w1-cub-m2", "base ladder m2", "cub", ["--recipe", "m2"]),
    ("ijcai-w1-cub-r1-p0", "R1 + P0", "cub", ["--recipe", "r1", "--proto", "p0"]),
    ("ijcai-w1-cub-r1-p0-ta-ca", "R1 + P0 + TA + CA (docx D)", "cub", ["--recipe", "d"]),
    ("ijcai-w1-cub-m1-p0", "M1 + P0 (docx B)", "cub",
     ["--recipe", "m1", "--proto", "p0"]),
    ("ijcai-w1-cub-m2-p0", "M2 + P0", "cub", ["--recipe", "m2", "--proto", "p0"]),
    ("ijcai-w1-cub-m2-p0-ta-ca", "M2 + P0 + TA + CA", "cub",
     ["--recipe", "m2", "--proto", "p0", "--proto-ta", "--proto-ca"]),
    ("ijcai-w1-cub-ep0", "epoch-0 frozen reference", "cub", ["--eval-only-ep0"]),
]

# ImageNet runs additionally get seed variants 1 and 2 for M2.
IN100_EXTRA_SEEDS = [
    ("ijcai-w1-in100-m2-s1", "M2 seed 1", "in100", ["--recipe", "m2"], 1),
    ("ijcai-w1-in100-m2-s2", "M2 seed 2", "in100", ["--recipe", "m2"], 2),
]

BUNDLE_FILES = ("kaggle_train.py", "configs", "splits", "src")


def _add_to_archive(archive: zipfile.ZipFile, path: Path, rel: str) -> None:
    """Add a file with a fixed timestamp so the bundle hash is reproducible.

    Without this, the ZIP stores each file's mtime and the bundle SHA256
    changes on every checkout even when the code is identical — which defeats
    the point of printing the digest in the kernel log.
    """
    info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, path.read_bytes())


def _bundle_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in BUNDLE_FILES:
            path = V5 / name
            if not path.exists():
                raise SystemExit(f"missing bundle input: {path}")
            if path.is_file():
                _add_to_archive(archive, path, name)
                continue
            for child in sorted(path.rglob("*")):
                if child.is_file() and "__pycache__" not in child.parts:
                    _add_to_archive(
                        archive, child, child.relative_to(V5).as_posix()
                    )
    return buffer.getvalue()


def _runner(bundle_b64: str, run_name: str, cmd_flags: list[str], epochs: str, eval_interval: str) -> str:
    flags_repr = repr(cmd_flags)
    return f'''# Self-contained IJCAI wave-1 runner (generated by tools/kaggle_wave1.py)
import base64, io, os, subprocess, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8") if hasattr(sys.stdout, "reconfigure") else None

RUN_NAME = {json.dumps(run_name)}
BUNDLE_B64 = """{bundle_b64}"""

target_dir = Path.cwd()
print(f"[Bootstrap] unpacking v5 source into {{target_dir}}")
with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64))) as archive:
    archive.extractall(target_dir)
print("[Bootstrap] bundle sha256:", __import__("hashlib").sha256(base64.b64decode(BUNDLE_B64)).hexdigest())

# Normalise line endings before anything runs (Windows-authored files).
for rel in {list(("kaggle_train.py", "src/prototail_gcd/train.py", "src/prototail_gcd/methods/prototail.py"))!r}:
    path = target_dir / rel
    if path.is_file():
        path.write_bytes(path.read_bytes().replace(b"\\r\\n", b"\\n"))

cmd = [
    sys.executable, str(target_dir / "kaggle_train.py"),
    "--run-name", RUN_NAME,
    "--epochs", {json.dumps(epochs)},
    "--eval-interval", {json.dumps(eval_interval)},
] + {flags_repr}

print("[Runner] launch:", " ".join(cmd), flush=True)
env = dict(os.environ, PYTHONPATH=str(target_dir / "src"))
result = subprocess.run(cmd, env=env)
print("[Runner] exit code:", result.returncode, flush=True)
sys.exit(result.returncode)
'''


def _write_kernel(out_dir: Path, owner: str, slug: str, runner: str, private: bool) -> Path:
    kernel = out_dir / slug
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "run_script.py").write_text(runner, encoding="utf-8")
    metadata = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "run_script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": private,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "docker_image": DOCKER_IMAGE,
        "dataset_sources": DATASET_SOURCES,
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kernel / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return kernel


def _slug_ok(slug: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug)) and len(slug) <= 50


def expand_matrix():
    rows = []
    for slug, desc, dataset, flags in WAVE1:
        rows.append((slug, desc, dataset, flags, 0))
    for slug, desc, dataset, flags, seed in IN100_EXTRA_SEEDS:
        rows.append((slug, desc, dataset, flags, seed))
    return rows


# ---------------------------------------------------------------------------
# `--exp` mode: same CLI shape as the old prototail-kit/kaggle_push.py, so an
# existing launcher can call this script instead. Every exp maps onto a
# --recipe (plus --proto where the exp includes Prototype) so the kernel runs
# the v5 code, not the frozen v4 bundle.
# ---------------------------------------------------------------------------
EXP_SPECS: dict[str, tuple[list[str], str]] = {
    # (extra flags, one-line description)
    "r1": (["--recipe", "r1"], "R1: BaCon, no global EMA teacher"),
    "r2": (["--recipe", "r2"], "R2: R1 + global EMA teacher"),
    "hw": (["--recipe", "hw"], "HW: R2 + head warmup, backbone LR scale 1.0"),
    "m1": (["--recipe", "m1"], "M1: R2 + LP-FT (backbone LR scale 0.2)"),
    "m2": (["--recipe", "m2"], "M2: M1 + gated ep0 distillation (cl005 config)"),
    "p0": (["--recipe", "r1", "--proto", "p0"], "R1 + original Prototype (P0)"),
    "m1-p0": (["--recipe", "m1", "--proto", "p0"], "docx B: M1 + P0"),
    "m2-p0": (["--recipe", "m2", "--proto", "p0"], "M2 + P0"),
    "c": (["--recipe", "c"], "docx C: R1 + P0 + Temporal Assignment"),
    "d": (["--recipe", "d"], "docx D: R1 + P0 + TA + Controlled Adaptation"),
    "m2-p0-ta-ca": (
        ["--recipe", "m2", "--proto", "p0", "--proto-ta", "--proto-ca"],
        "M2 + P0 + TA + CA",
    ),
    "ep0": (["--eval-only-ep0"], "Epoch-0 frozen reference (no training)"),
}

EXP_ALIASES = {
    "e1-bacon": "r1",
    "e1_bacon": "r1",
    "bacon": "r1",
    "e1-bacon-nt": "r1",
    "m1-lpft": "m1",
    "m1_lpft": "m1",
    "lpft": "m1",
    "m2-full": "m2",
    "m2-gated": "m2",
    "m2_gated": "m2",
    "prototype": "p0",
    "proto": "p0",
    "docx-b": "m1-p0",
    "docx-c": "c",
    "docx-d": "d",
}


def _resolve_exp(raw: str) -> str:
    key = raw.strip().lower()
    key = EXP_ALIASES.get(key, key)
    if key not in EXP_SPECS:
        raise SystemExit(
            f"Unsupported --exp {raw!r}. Choose one of: {', '.join(sorted(EXP_SPECS))}"
        )
    return key


def build_exp(args) -> Path:
    key = _resolve_exp(args.exp)
    flags, desc = EXP_SPECS[key]
    dataset = args.dataset
    common = IN100_COMMON if dataset == "in100" else CUB_COMMON
    run_flags = list(common) + ["--seed", str(args.seed)] + list(flags)

    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = f"pt-{key}-{dataset}-s{args.seed}-{tag}"
    if not _slug_ok(slug):
        raise SystemExit(
            f"invalid slug {slug!r} (lowercase/digits/dashes, max 50 chars); use a shorter --tag"
        )

    bundle = _bundle_bytes()
    bundle_sha = hashlib.sha256(bundle).hexdigest()
    bundle_b64 = base64.b64encode(bundle).decode("ascii")
    runner = _runner(bundle_b64, slug.replace("-", "_"), run_flags, str(args.epochs), "10")
    compile(runner, f"{slug}/run_script.py", "exec")

    out_dir = args.out or Path("build") / slug
    kernel = _write_kernel(out_dir, args.owner, slug, runner, args.private)

    print(f"[Exp]         {key} — {desc}")
    print(f"[Dataset]     {dataset} (imb_ratio=20, epochs={args.epochs}, eval_interval=10)")
    print(f"[Seed]        {args.seed}")
    print(f"[Bundle]      {bundle_sha}")
    print(f"[Run flags]   {' '.join(run_flags)}")
    print(f"[Destination] {args.owner}/{slug}")
    print(f"[Directory]   {kernel}")
    return kernel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", help="Kaggle username (required unless --list)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--private", action="store_true", help="Keep kernels private")
    parser.add_argument("--push", action="store_true", help="Run `kaggle kernels push` for each kernel")
    parser.add_argument("--only", action="append", default=None, help="Restrict to these slugs (repeatable)")
    parser.add_argument("--list", action="store_true", help="Print the matrix and exit")
    # --- exp mode (compatible with prototail-kit/kaggle_push.py) ---
    parser.add_argument("--exp", default=None, help="Single experiment: " + " | ".join(sorted(EXP_SPECS)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default=None, help="Slug suffix (default: UTC timestamp)")
    parser.add_argument("--dataset", choices=["in100", "cub"], default="in100")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    if args.exp:
        if not args.owner:
            raise SystemExit("--owner is required")
        kernel = build_exp(args)
        if args.push:
            subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel)], check=True)
            subprocess.run(["kaggle", "kernels", "status", f"{args.owner}/{kernel.name}"], check=True)
        else:
            print("\nDry build only. Push with:")
            print(f"  kaggle kernels push -p {kernel}")
        return

    args.out = args.out or Path("build/wave1")
    rows = expand_matrix()
    if args.only:
        wanted = set(args.only)
        rows = [row for row in rows if row[0] in wanted]
        missing = wanted - {row[0] for row in rows}
        if missing:
            raise SystemExit(f"unknown slugs: {sorted(missing)}")

    if args.list:
        print(f"{'slug':<34}{'dataset':<9}{'seed':<5}description")
        for slug, desc, dataset, _flags, seed in rows:
            print(f"{slug:<34}{dataset:<9}{seed:<5}{desc}")
        return

    if not args.owner:
        raise SystemExit("--owner is required to build kernels")

    bundle = _bundle_bytes()
    bundle_sha = hashlib.sha256(bundle).hexdigest()
    bundle_b64 = base64.b64encode(bundle).decode("ascii")
    print(f"[Bundle] {len(bundle)} bytes, sha256={bundle_sha}")

    args.out.mkdir(parents=True, exist_ok=True)
    built = []
    for slug, desc, dataset, flags, seed in rows:
        if not _slug_ok(slug):
            raise SystemExit(f"invalid slug {slug!r}")
        common = IN100_COMMON if dataset == "in100" else CUB_COMMON
        run_flags = list(common) + ["--seed", str(seed)] + list(flags)
        run_name = slug.replace("-", "_")
        epochs = "100"
        eval_interval = "10"
        runner = _runner(bundle_b64, run_name, run_flags, epochs, eval_interval)
        compile(runner, f"{slug}/run_script.py", "exec")
        kernel = _write_kernel(args.out, args.owner, slug, runner, args.private)
        built.append(kernel)
        print(f"[Built] {kernel.relative_to(args.out.parent.parent) if args.out.parent.parent in kernel.parents else kernel}")

    if args.push:
        for kernel in built:
            print(f"[Push] {kernel.name}")
            subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel)], check=True)

    print(f"\nDone. {len(built)} kernel(s) under {args.out}")
    if not args.push:
        print("Push one with:  kaggle kernels push -p <kernel dir>")
        print("Check status:   kaggle kernels status <owner>/<slug>")


if __name__ == "__main__":
    main()
