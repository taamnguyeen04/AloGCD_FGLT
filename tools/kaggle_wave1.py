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
import os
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

# Per-dataset launch block. --epochs/--eval-interval/--imb-ratio/--seed are
# added by the builder, so they must not appear here.
IN100_COMMON = [
    "--baseline", "bacon",
    "--dataset-name", "imagenet100",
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
    "--batch-size", "128",
    "--kmeans-backend", "sklearn_cpu",
    "--disable-tf32",
    "--rank-audit",
    "--eval-du-km5-from", "50",
    "--dump-features", "final",
]

# CIFAR-100 downloads itself (torchvision CIFAR100(download=True)), so no extra
# Kaggle dataset is needed. NOTE: this pipeline uses DINOv2 ViT-B/14 for every
# dataset, so CIFAR numbers are internally comparable only, not to the ResNet
# tables in the BaCon/SimGCD papers.
CIFAR100_COMMON = [
    "--baseline", "bacon",
    "--dataset-name", "cifar100",
    "--batch-size", "256",
    "--kmeans-backend", "sklearn_cpu",
    "--disable-tf32",
    "--rank-audit",
    "--eval-du-km5-from", "50",
    "--dump-features", "final",
]

# Herbarium 19 is NOT inside gcd-data. parkjohnychae/herbarium-2019 provides the
# 683-class layout the adapter expects (train/train/<class>/<img>.jpg and
# small-train/small-train/<class>/<img>.jpg), so it is attached automatically.
HERBARIUM_COMMON = [
    "--baseline", "bacon",
    "--dataset-name", "herbarium19",
    "--batch-size", "128",
    "--kmeans-backend", "sklearn_cpu",
    "--disable-tf32",
    "--rank-audit",
    "--eval-du-km5-from", "50",
    "--dump-features", "final",
]

CARS_COMMON = [
    "--baseline", "bacon",
    "--dataset-name", "cars",
    "--batch-size", "128",
    "--kmeans-backend", "sklearn_cpu",
    "--disable-tf32",
    "--rank-audit",
    "--eval-du-km5-from", "50",
    "--dump-features", "final",
]

AIRCRAFT_COMMON = [
    "--baseline", "bacon",
    "--dataset-name", "aircraft",
    "--batch-size", "128",
    "--kmeans-backend", "sklearn_cpu",
    "--disable-tf32",
    "--rank-audit",
    "--eval-du-km5-from", "50",
    "--dump-features", "final",
]

DATASET_COMMON = {
    "in100": IN100_COMMON,
    "cub": CUB_COMMON,
    "cars": CARS_COMMON,
    "aircraft": AIRCRAFT_COMMON,
    "cifar100": CIFAR100_COMMON,
    "herbarium19": HERBARIUM_COMMON,
}
DATASET_SLUG = {
    "in100": "minhtmnguyntrn/imagenet100-cmc",
    "cub": "nguyntrnminhtm/gcd-data",
    "cars": "nguyntrnminhtm/gcd-data",
    "aircraft": "nguyntrnminhtm/gcd-data",
    "cifar100": "nguyntrnminhtm/gcd-data",
    "herbarium19": "parkjohnychae/herbarium-2019",
}
# Extra Kaggle dataset sources a dataset needs on top of DATASET_SOURCES.
DATASET_EXTRA_SOURCES = {
    "herbarium19": ["parkjohnychae/herbarium-2019"],
}
DATASET_SPLIT_PREFIX = {
    "cub": ("cub200_",),
    "cars": ("cars196_",),
    "aircraft": ("aircraft_",),
    "cifar100": ("cifar100_",),
    "herbarium19": ("herbarium19_",),
}
DEFAULT_EPOCHS = {"in100": 100, "cub": 100, "cars": 100, "aircraft": 100, "cifar100": 200, "herbarium19": 200}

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
# Split dirs per dataset are ~30 KB each and are NOT in the Kaggle gcd-data
# image, so a kernel must carry them or train.py dies on a missing
# <dataset>/l_k_uq_idxs.pt. Only the requested dataset's prefix is bundled
# (the whole data_uq_idxs is 5 MB of unrelated datasets).
SPLIT_SOURCE_ROOT = REPO / "data_uq_idxs"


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


def _bundle_bytes(include_cub_splits: bool = False, include_splits_for=None) -> bytes:
    wanted = set(include_splits_for or ())
    if include_cub_splits:
        wanted.add("cub")
    prefixes = tuple(p for d in wanted for p in DATASET_SPLIT_PREFIX.get(d, ()))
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
        if prefixes:
            if not SPLIT_SOURCE_ROOT.is_dir():
                raise SystemExit(
                    f"kernels for {sorted(wanted)} need {SPLIT_SOURCE_ROOT} (split dirs) but it is missing"
                )
            for child in sorted(SPLIT_SOURCE_ROOT.rglob("*")):
                rel = child.relative_to(REPO)
                if (
                    child.is_file()
                    and len(rel.parts) >= 3
                    and rel.parts[0] == "data_uq_idxs"
                    and rel.parts[1].startswith(prefixes)
                ):
                    _add_to_archive(archive, child, rel.as_posix())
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


def _write_kernel(out_dir: Path, owner: str, slug: str, runner: str, private: bool,
                  extra_datasets: list[str] | None = None) -> Path:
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
        "dataset_sources": list(DATASET_SOURCES) + list(extra_datasets or []),
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kernel / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return kernel


def _slug_ok(slug: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug)) and len(slug) <= 50


def detect_kaggle_username(cli_override: str | None = None) -> str:
    """Same resolution order as prototail-kit/kaggle_push.py."""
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
        "Could not detect the Kaggle username. Sign in with the Kaggle CLI "
        "(or create ~/.kaggle/kaggle.json), or pass --owner <username>."
    )


# ---------------------------------------------------------------------------
# Waves ("đợt"): each entry is (exp, dataset, seed, tag-suffix). Ordered so a
# wave can be evaluated before the next one is launched, following the spec's
# gates: docx A-E first (does Prototype transfer the insights at all?), then
# the ImageNet matrix (gate G2/G3), then CUB + SimGCD only if G2 passes.
# ---------------------------------------------------------------------------
BATCHES: dict[str, dict[str, object]] = {
    "0-prep": {
        "title": "Wave 0 - prep: ep0 frozen reference (pipeline sanity + offline M3 anchor)",
        "runs": [
            ("ep0", "in100", 0, "ep0"),
            ("ep0", "cub", 0, "ep0"),
        ],
        "gate": "All runs finish; features_ep0.npz is produced for both datasets.",
    },
    "1-docx": {
        "title": "Wave 1 - docx A-E (5 original notebooks): does Prototype transfer EMA/LP-FT insights?",
        "runs": [
            ("r2-p0", "in100", 0, "doca"),
            ("m1-p0", "in100", 0, "docb"),
            ("c", "in100", 0, "docc"),
            ("d", "in100", 0, "docd"),
            ("m1", "in100", 0, "doce200"),
        ],
        "overrides": {"doce200": {"epochs": 200}},
        "gate": "A vs #2 (84.48), B vs #3 (87.20), C vs #1 (82.42), D vs C, D vs B, E vs #3.",
    },
    "2-in100": {
        "title": "Wave 2 - spec wave-1 on ImageNet-100-LT (gates G2/G3): do P0/TA/CA hold up?",
        "runs": [
            ("m1-p0", "in100", 0, "w1"),
            ("r1-p0-ta-ca", "in100", 0, "w1"),
            ("m2-p0-ta-ca", "in100", 0, "w1"),
            ("hw", "in100", 0, "w1"),
            ("r1-p0-ta", "in100", 0, "w1"),
            ("m2", "in100", 1, "w1"),
            ("m2", "in100", 2, "w1"),
        ],
        "gate": "Primary = window_means.test.km_multi_all_mean. If P0+TA+CA does not beat the same-recipe baseline, stop before Wave 3.",
    },
    "3-cub": {
        "title": "Wave 3 - spec wave-1 on CUB-LT (only if G2 passes)",
        "runs": [
            ("r1", "cub", 0, "w1"),
            ("r2", "cub", 0, "w1"),
            ("hw", "cub", 0, "w1"),
            ("m1", "cub", 0, "w1"),
            ("m2", "cub", 0, "w1"),
            ("p0", "cub", 0, "w1"),
            ("r1-p0-ta-ca", "cub", 0, "w1"),
            ("m1-p0", "cub", 0, "w1"),
            ("m2-p0-ta-ca", "cub", 0, "w1"),
        ],
        "gate": "Same window-mean criterion. SimGCD is a separate smoke run afterwards.",
    },
    # ------------------------------------------------------------------
    # Flush runs for a tight deadline with spare quota. Everything here is a
    # cell that is still missing; do not add configs already measured
    # (m1-p0 s0, r2-p0 s0, r1-p0-ta s0, r1-p0-ta-ca s0 are done).
    # ------------------------------------------------------------------
    "4-flush-in100": {
        "title": "Flush A - ImageNet-100-LT: 3 seeds on the two deciding recipes, plus the missing ladder cells",
        "runs": [
            # decisive: does P0 add anything on the strongest recipe?
            ("m2", "in100", 0, "f0"),
            ("m2-p0", "in100", 0, "f0"),
            ("m2", "in100", 1, "f1"),
            ("m2-p0", "in100", 1, "f1"),
            ("m2", "in100", 2, "f2"),
            ("m2-p0", "in100", 2, "f2"),
            # ladder cells with no result yet
            ("r1", "in100", 0, "fl"),
            ("r2", "in100", 0, "fl"),
            ("hw", "in100", 0, "fl"),
            ("m1", "in100", 0, "fl"),
            ("p0", "in100", 0, "fl"),
            # TA vs CA isolation on the best base
            ("m2-p0-ta", "in100", 0, "fl"),
            ("m2-p0-ta-ca", "in100", 0, "fl"),
        ],
        "gate": "Compare m2-p0 vs m2 per seed; m2-p0-ta vs m2-p0-ta-ca isolates CA.",
    },
    "5-flush-cub": {
        "title": "Flush B - CUB-LT ladder + P0/TA/CA (LEGACY split until cub_osr_splits.pkl exists)",
        "runs": [
            ("r1", "cub", 0, "fl"),
            ("r2", "cub", 0, "fl"),
            ("hw", "cub", 0, "fl"),
            ("m1", "cub", 0, "fl"),
            ("m2", "cub", 0, "fl"),
            ("p0", "cub", 0, "fl"),
            ("m1-p0", "cub", 0, "fl"),
            ("r1-p0-ta-ca", "cub", 0, "fl"),
            ("m2-p0-ta-ca", "cub", 0, "fl"),
        ],
        "gate": "Internally comparable only; tag results legacy until the SSB split exists.",
    },
    # ------------------------------------------------------------------
    # v6 (13/12): every v5 run of hw/m1/m2 + --proto had the plugin
    # DISABLED. These are the first valid Prototype runs on M1/M2, paired
    # with their host so the difference is not batch-order noise.
    # ------------------------------------------------------------------
    "6-v6-decide": {
        "title": "v6 Decide - ImageNet-100-LT seed 0: does P0 help a stable host, and does it harm the backbone?",
        "runs": [
            ("m2-pr", "in100", 0, "v6"),
            ("m2-p0-pr", "in100", 0, "v6"),
            ("m2-p0-ro-pr", "in100", 0, "v6"),
            ("m1-pr", "in100", 0, "v6"),
            ("m1-p0-pr", "in100", 0, "v6"),
        ],
        "gate": (
            "Window means (ep50-100, KM-5). m2-p0-pr vs m2-pr: Concat All, Global All, "
            "K-Few, U-Few. m2-p0-ro-pr Global vs m2-pr Global says whether harm is via gradient."
        ),
    },
    # ------------------------------------------------------------------
    # v7 (14/12): find WHY P0 hurts Novel. One run per hypothesis, all
    # paired with the host (same seed, --paired-rng).
    # ------------------------------------------------------------------
    "8-v7-diag": {
        "title": "v7 Diag - ImageNet-100-LT seed 0: attribution of P0's harm (2x2 paths + timing)",
        "runs": [
            ("m2-xce-pr", "in100", 0, "v7"),
            ("m2-p0-dlogit-pr", "in100", 0, "v7"),
            ("m2-p0-dpatch-pr", "in100", 0, "v7"),
            ("m2-p0-late-pr", "in100", 0, "v7"),
            ("m2-p0-snap-pr", "in100", 0, "v7"),
        ],
        "gate": (
            "Reference = v6 m2-pr / m2-p0-pr / m2-p0-ro-pr (same seed, paired RNG). m2-p0-snap-pr gives the P0 "
            "gradient probe (real gradient ratio fused CE vs BaCon sup CE) and the same-seed noise. "
            "Decision table: ProtoTail_v7 md section 5."
        ),
    },
    "9-v7-followup": {
        "title": "v7 Follow-up - only the rows the 8-v7-diag table points to",
        "runs": [
            ("m2-p0-early-pr", "in100", 0, "v7"),
            ("m2-snap-pr", "in100", 0, "v7"),
            ("m2-osprior-pr", "in100", 0, "v7"),
            ("m2-oprior-pr", "in100", 0, "v7"),
        ],
        "gate": "early-only = sufficiency of the early phase; priors only after O2 offline says the prior is worth a run.",
    },
    "7-v6-seeds": {
        "title": "v6 Seeds - only if 6-v6-decide shows a variant >= host + 0.5 pp",
        "runs": [
            ("m2-pr", "in100", 1, "v6"),
            ("m2-p0-pr", "in100", 1, "v6"),
            ("m2-pr", "in100", 2, "v6"),
            ("m2-p0-pr", "in100", 2, "v6"),
        ],
        "gate": "Replace m2-p0-pr by the winning variant (e.g. m2-p0-ro-pr) before launching.",
    },
}

# `r1-p0-ta` is spelled out rather than aliased because the docx C row uses it.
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
    "r2-p0": (["--recipe", "r2", "--proto", "p0"], "docx A: R2 (EMA teacher) + P0"),
    "m1-p0": (["--recipe", "m1", "--proto", "p0"], "docx B: M1 + P0"),
    "m2-p0": (["--recipe", "m2", "--proto", "p0"], "M2 + P0"),
    "c": (["--recipe", "c"], "docx C: R1 + P0 + Temporal Assignment"),
    "r1-p0-ta": (
        ["--recipe", "r1", "--proto", "p0", "--proto-ta"],
        "docx C: R1 + P0 + Temporal Assignment (no CA)",
    ),
    "d": (["--recipe", "d"], "docx D: R1 + P0 + TA + Controlled Adaptation"),
    "r1-p0-ta-ca": (["--recipe", "d"], "docx D: R1 + P0 + TA + CA"),
    "m2-p0-ta-ca": (
        ["--recipe", "m2", "--proto", "p0", "--proto-ta", "--proto-ca"],
        "M2 + P0 + TA + CA",
    ),
    "m2-p0-ta": (
        ["--recipe", "m2", "--proto", "p0", "--proto-ta"],
        "M2 + P0 + TA (no CA)",
    ),
    "m2-p0-tail": (
        ["--recipe", "m2", "--proto", "p0", "--proto-tail"],
        "M2 + P0 + tail-aware capacity (L_cap on)",
    ),
    "r1-p0-tail": (
        ["--recipe", "r1", "--proto", "p0", "--proto-tail"],
        "R1 + P0 + tail-aware capacity (L_cap on)",
    ),
    "ep0": (["--eval-only-ep0"], "Epoch-0 frozen reference (no training)"),
    # --- v6: paired-RNG runs (host and plugin draw the same batches) ---
    "m1-pr": (["--recipe", "m1", "--paired-rng"], "v6 host: M1, paired RNG"),
    "m1-p0-pr": (
        ["--recipe", "m1", "--proto", "p0", "--paired-rng"],
        "v6: M1 + P0 (activation fixed), paired RNG",
    ),
    "m1-p0-ro-pr": (
        ["--recipe", "m1", "--proto", "p0", "--proto-read-only", "--paired-rng"],
        "v6 diagnostic: M1 + P0 read-only (no plugin gradient into backbone/head)",
    ),
    "m2-pr": (["--recipe", "m2", "--paired-rng"], "v6 host: M2, paired RNG"),
    "m2-p0-pr": (
        ["--recipe", "m2", "--proto", "p0", "--paired-rng"],
        "v6: M2 + P0 (activation fixed), paired RNG",
    ),
    "m2-p0-ro-pr": (
        ["--recipe", "m2", "--proto", "p0", "--proto-read-only", "--paired-rng"],
        "v6 diagnostic: M2 + P0 read-only (no plugin gradient into backbone/head)",
    ),
    "m2-p0-tail-pr": (
        ["--recipe", "m2", "--proto", "p0", "--proto-tail", "--paired-rng"],
        "v6: M2 + P0 + tail-aware capacity, paired RNG",
    ),
    "m2-p0-ro-tail-pr": (
        ["--recipe", "m2", "--proto", "p0", "--proto-read-only", "--proto-tail", "--paired-rng"],
        "v6: M2 + P0 read-only + tail-aware capacity, paired RNG",
    ),
    # --- v7 (14/12): root-cause diagnostics. Snapshots feed tools/offline/*.
    "m2-snap-pr": (
        ["--recipe", "m2", "--paired-rng", "--save-epochs", "5,6,7,10,20,50,100",
         "--grad-probe-epochs", "1,3,5,6,7,8,10,12,15,20,30,50,80,100"],
        "v7: M2 host re-run (= m2-pr) + snapshots + gradient probe; also the same-seed noise check",
    ),
    "m2-p0-snap-pr": (
        ["--recipe", "m2", "--proto", "p0", "--paired-rng", "--save-epochs", "5,6,7,10,20,50,100",
         "--grad-probe-epochs", "1,3,5,6,7,8,10,12,15,20,30,50,80,100"],
        "v7: M2 + P0 re-run (= m2-p0-pr) + snapshots + gradient probe",
    ),
    "m2-xce-pr": (
        ["--recipe", "m2", "--paired-rng", "--extra-ce-weight", "1.0", "--save-epochs", "5,6,7,10,20,50,100",
         "--grad-probe-epochs", "1,3,5,6,7,8,10,12,15,20,30,50,80,100"],
        "v7 H1: host + P0's fused CE WITHOUT the part term (is the harm just extra Known CE?)",
    ),
    "m2-p0-dlogit-pr": (
        ["--recipe", "m2", "--proto", "p0", "--proto-detach-logits", "--paired-rng",
         "--save-epochs", "5,6,7,10,20,50,100", "--grad-probe-epochs", "1,3,5,6,7,8,10,12,15,20,30,50,80,100"],
        "v7 H2: P0 with detached global logits (only the patch-token path reaches the host)",
    ),
    "m2-oprior-pr": (
        ["--recipe", "m2", "--paired-rng", "--prior-mode", "oracle", "--save-epochs", "10,100",
         "--grad-probe-epochs", "1,6,10,50,100"],
        "v7 H3 DIAGNOSTIC: host with the true DATASET class counts as prior (never a paper number)",
    ),
    "m2-osprior-pr": (
        ["--recipe", "m2", "--paired-rng", "--prior-mode", "oracle_sampling", "--save-epochs", "10,100",
         "--grad-probe-epochs", "1,6,10,50,100"],
        "v7 H3 DIAGNOSTIC: host with the true BATCH composition (50/50 sampler) as prior",
    ),
    "m2-p0-dpatch-pr": (
        ["--recipe", "m2", "--proto", "p0", "--proto-detach-patch", "--paired-rng",
         "--save-epochs", "5,6,7,10,20,50,100", "--grad-probe-epochs", "1,3,5,6,7,8,10,12,15,20,30,50,80,100"],
        "v7: P0 with detached patch tokens (only the global-logit path reaches the host)",
    ),
    "m2-p0-late-pr": (
        ["--recipe", "m2", "--proto", "p0", "--proto-loss-start-epoch", "21", "--paired-rng",
         "--save-epochs", "5,6,10,20,21,25,50,100", "--grad-probe-epochs", "1,5,6,10,20,21,22,25,30,50,100"],
        "v7: P0 loss OFF until ep20 (plugin joins after the unfreeze transient)",
    ),
    "m2-p0-early-pr": (
        ["--recipe", "m2", "--proto", "p0", "--proto-loss-end-epoch", "10", "--paired-rng",
         "--save-epochs", "5,6,7,10,20,50,100", "--grad-probe-epochs", "1,5,6,7,10,11,20,50,100"],
        "v7: P0 loss ON only ep1-10, then zero (pure lock-in test: read Global KM)",
    ),
    # --- EB-Ward Pillar 2 controlled ablation (paired-RNG vs m2-pr / m1-pr) ---
    "m2-eb-comp-pr": (
        ["--recipe", "m2", "--paired-rng", "--enable-eb-plugin", "--no-eb-fn-mask",
         "--eb-start-epoch", "20", "--eb-refresh-freq", "10",
         "--eb-w-subproto", "0.35", "--eb-w-repel", "0.0", "--eb-eval-final"],
        "Pillar 2a on M2: Core-Gated Sub-Prototype Compaction ONLY (no FN-mask, no repulsion)",
    ),
    "m2-eb-cmask-pr": (
        ["--recipe", "m2", "--paired-rng", "--enable-eb-plugin", "--eb-fn-mask",
         "--eb-start-epoch", "20", "--eb-refresh-freq", "10",
         "--eb-w-subproto", "0.35", "--eb-w-repel", "0.0", "--eb-eval-final"],
        "Pillar 2b on M2: Compaction + EB-Ward Neutral Macro False-Negative Mask (no repulsion)",
    ),
    "m2-eb-full-pr": (
        ["--recipe", "m2", "--paired-rng", "--enable-eb-plugin", "--eb-fn-mask",
         "--eb-start-epoch", "20", "--eb-refresh-freq", "10",
         "--eb-w-subproto", "0.35", "--eb-w-repel", "1.0", "--eb-encroach-gamma", "1.15", "--eb-eval-final"],
        "Pillar 2 Full on M2: Compaction + Neutral Macro FN-Mask + Encroachment-Gated Repulsion",
    ),
    "m1-eb-comp-pr": (
        ["--recipe", "m1", "--paired-rng", "--enable-eb-plugin", "--no-eb-fn-mask",
         "--eb-start-epoch", "20", "--eb-refresh-freq", "10",
         "--eb-w-subproto", "0.35", "--eb-w-repel", "0.0", "--eb-eval-final"],
        "Pillar 2a on M1: Core-Gated Sub-Prototype Compaction ONLY",
    ),
    "m1-eb-cmask-pr": (
        ["--recipe", "m1", "--paired-rng", "--enable-eb-plugin", "--eb-fn-mask",
         "--eb-start-epoch", "20", "--eb-refresh-freq", "10",
         "--eb-w-subproto", "0.35", "--eb-w-repel", "0.0", "--eb-eval-final"],
        "Pillar 2b on M1: Compaction + Neutral Macro FN-Mask",
    ),
    "m1-eb-full-pr": (
        ["--recipe", "m1", "--paired-rng", "--enable-eb-plugin", "--eb-fn-mask",
         "--eb-start-epoch", "20", "--eb-refresh-freq", "10",
         "--eb-w-subproto", "0.35", "--eb-w-repel", "1.0", "--eb-encroach-gamma", "1.15", "--eb-eval-final"],
        "Pillar 2 Full on M1: Compaction + Neutral Macro FN-Mask + Encroachment-Gated Repulsion",
    ),
    # --- Pillar 2 v2 (Projection-Space EB-FNM + D_U-only EB-Prior, paired-RNG) ---
    "m2-ebv2-fnm-pr": (
        ["--recipe", "m2", "--paired-rng", "--enable-eb-v2", "--eb-v2-fnm", "--no-eb-v2-prior",
         "--eb-v2-mode", "cap_ward", "--eb-v2-fnm-start", "5", "--eb-v2-refresh-freq", "5", "--eb-eval-final"],
        "Pillar 2 v2 on M2: Projection-Space EB-FNM ONLY (zero z_cls hard-CE, paired RNG)",
    ),
    "m2-ebv2-full-pr": (
        ["--recipe", "m2", "--paired-rng", "--enable-eb-v2", "--eb-v2-fnm", "--eb-v2-prior",
         "--eb-v2-mode", "cap_ward", "--eb-v2-prior-power", "0.75",
         "--eb-v2-fnm-start", "5", "--eb-v2-refresh-freq", "5", "--eb-eval-final"],
        "Pillar 2 v2 Full on M2: Projection-Space EB-FNM + D_U-only EB-Prior (paired RNG)",
    ),
    "m1-ebv2-fnm-pr": (
        ["--recipe", "m1", "--paired-rng", "--enable-eb-v2", "--eb-v2-fnm", "--no-eb-v2-prior",
         "--eb-v2-mode", "cap_ward", "--eb-v2-fnm-start", "5", "--eb-v2-refresh-freq", "5", "--eb-eval-final"],
        "Pillar 2 v2 on M1: Projection-Space EB-FNM ONLY (paired RNG)",
    ),
    "m1-ebv2-full-pr": (
        ["--recipe", "m1", "--paired-rng", "--enable-eb-v2", "--eb-v2-fnm", "--eb-v2-prior",
         "--eb-v2-mode", "cap_ward", "--eb-v2-prior-power", "0.75",
         "--eb-v2-fnm-start", "5", "--eb-v2-refresh-freq", "5", "--eb-eval-final"],
        "Pillar 2 v2 Full on M1: Projection-Space EB-FNM + D_U-only EB-Prior (paired RNG)",
    ),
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


def _build_one(
    *,
    owner: str,
    exp_key: str,
    dataset: str,
    seed: int,
    tag: str,
    epochs: int,
    out_dir: Path,
    private: bool,
    bundle_b64: str,
    bundle_sha: str,
    split_tag: str | None = None,
    imb_ratio: int = 20,
    extra_datasets: list[str] | None = None,
) -> Path:
    key = _resolve_exp(exp_key)
    flags, desc = EXP_SPECS[key]
    if dataset not in DATASET_COMMON:
        raise SystemExit(f"unsupported dataset {dataset!r}; choose from {sorted(DATASET_COMMON)}")
    sources = list(extra_datasets or [])
    for slug in DATASET_EXTRA_SOURCES.get(dataset, []):
        if slug not in sources:
            sources.append(slug)
    extra_datasets = sources
    common = DATASET_COMMON[dataset]
    run_flags = list(common)
    run_flags.extend(["--dataset-slug", DATASET_SLUG[dataset]])
    if split_tag:
        run_flags.extend(["--split-tag", split_tag])
    run_flags.extend(["--imb-ratio", str(imb_ratio)])
    run_flags.extend(["--seed", str(seed)])
    run_flags.extend(flags)
    imb_suffix = f"-i{imb_ratio}" if dataset in ("cub", "cars", "aircraft", "cifar100", "herbarium19") else ""
    st_suffix = f"-{split_tag}" if split_tag else ""
    slug = f"pt-{key}-{dataset}{st_suffix}-s{seed}{imb_suffix}-{tag}"
    if not _slug_ok(slug):
        raise SystemExit(
            f"invalid slug {slug!r} (lowercase/digits/dashes, max 50 chars); use a shorter --tag"
        )
    runner = _runner(bundle_b64, slug.replace("-", "_"), run_flags, str(epochs), "10")
    compile(runner, f"{slug}/run_script.py", "exec")
    kernel = _write_kernel(out_dir, owner, slug, runner, private, extra_datasets)
    print(f"[Exp]         {key} — {desc}")
    print(f"[Dataset]     {dataset} (epochs={epochs}, seed={seed}, imb={imb_ratio})")
    print(f"[Bundle]      {bundle_sha}")
    print(f"[Destination] {owner}/{slug}")
    return kernel


def _run_kaggle(kernel_dir: Path, *, owner: str, slug: str) -> None:
    """Push one kernel, then report its status.

    The push is fatal on failure (that is the point of the command); the status
    query is informational only, because a freshly pushed kernel often has no
    status yet and that must not fail the whole run.
    """
    try:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], check=True)
    except FileNotFoundError:
        raise SystemExit(
            "`kaggle` CLI not found on PATH. Install it (pip install kaggle) and "
            "create ~/.kaggle/kaggle.json, or re-run with --dry-run to only build."
        )
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"kaggle kernels push failed (exit {exc.returncode}).") from None
    try:
        subprocess.run(["kaggle", "kernels", "status", f"{owner}/{slug}"], check=False)
    except FileNotFoundError:
        pass


def build_exp(args, bundle: bytes) -> Path:
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    # --out is the ROOT directory; _write_kernel appends the slug, so the push
    # directory is <root>/<slug> and is never nested twice.
    root = args.out or Path("build")
    return _build_one(
        owner=args.owner,
        exp_key=args.exp,
        dataset=args.dataset,
        seed=args.seed,
        tag=tag,
        epochs=args.epochs,
        out_dir=root,
        private=args.private,
        bundle_b64=base64.b64encode(bundle).decode("ascii"),
        bundle_sha=hashlib.sha256(bundle).hexdigest(),
        split_tag=getattr(args, "split_tag", None),
        imb_ratio=int(getattr(args, "imb_ratio", 20) or 20),
        extra_datasets=getattr(args, "extra_dataset", None),
    )


def print_commands(batch_name: str, owner: str | None) -> None:
    """Print copy-paste commands for one wave, without needing a Kaggle login."""
    batch = BATCHES[batch_name]
    print(f"\n# {batch['title']}")
    print(f"# Gate: {batch['gate']}")
    if owner:
        print(f"# Account: {owner}")
    else:
        print("# Account: auto-detected from ~/.kaggle/kaggle.json at push time")
    print("# Run from .worktrees/ijcai-v5\n")
    overrides = batch.get("overrides", {}) or {}
    for exp_key, dataset, seed, tag in batch["runs"]:
        extra = overrides.get(tag, {})
        epochs = extra.get("epochs", 100)
        extra_flag = f" --epochs {epochs}" if epochs != 100 else ""
        print(
            f"python tools/kaggle_wave1.py --exp {exp_key} --dataset {dataset} "
            f"--seed {seed} --tag {tag}{extra_flag}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", help="Kaggle username (default: auto-detect from ~/.kaggle/kaggle.json)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--private", action="store_true", help="Keep kernels private")
    parser.add_argument("--push", action="store_true",
                        help="Deprecated: pushing is the default; kept for compatibility")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build the kernel(s) but do NOT push (same as kaggle_push.py --dry-run)")
    parser.add_argument("--only", action="append", default=None, help="Restrict to these slugs (repeatable)")
    parser.add_argument("--list", action="store_true", help="Print the matrix and exit")
    # --- exp mode (compatible with prototail-kit/kaggle_push.py) ---
    parser.add_argument("--exp", default=None, help="Single experiment: " + " | ".join(sorted(EXP_SPECS)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default=None, help="Slug suffix (default: UTC timestamp)")
    parser.add_argument("--dataset", choices=sorted(DATASET_COMMON), default="in100")
    parser.add_argument("--imb-ratio", type=int, default=20,
                        help="Imbalance ratio (CIFAR-100 supports 10/20/50/100)")
    parser.add_argument("--extra-dataset", action="append", default=None,
                        help="Extra Kaggle dataset source, e.g. user/herbarium19 (repeatable)")
    parser.add_argument("--split-tag", default=None,
                        help="Split protocol tag, e.g. ssb for the CUB-LT SSB split")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Epochs (default: 100 for in100/cub, 200 for cifar100/herbarium19)")
    # --- waves ---
    parser.add_argument("--batch", choices=sorted(BATCHES), default=None,
                        help="Build every kernel of one wave")
    parser.add_argument("--print-commands", action="store_true",
                        help="With --batch: print the commands instead of building")
    parser.add_argument("--list-batches", action="store_true", help="Show the wave plan and exit")
    args = parser.parse_args()

    if args.list_batches:
        for name, batch in BATCHES.items():
            print(f"\n{name}: {batch['title']}")
            print(f"  gate: {batch['gate']}")
            for exp_key, dataset, seed, tag in batch["runs"]:
                print(f"    - {exp_key} ({dataset}, seed {seed}, tag {tag})")
        return

    if args.print_commands:
        names = [args.batch] if args.batch else sorted(BATCHES)
        for name in names:
            print_commands(name, args.owner)
        return

    if args.batch:
        owner = detect_kaggle_username(args.owner)
        batch = BATCHES[args.batch]
        needs = {dataset for _e, dataset, _s, _t in batch["runs"]}
        bundle = _bundle_bytes(include_splits_for=needs)
        bundle_b64 = base64.b64encode(bundle).decode("ascii")
        bundle_sha = hashlib.sha256(bundle).hexdigest()
        overrides = batch.get("overrides", {}) or {}
        out_root = args.out or Path("build")
        kernels = []
        print(f"[Batch] {args.batch}: {batch['title']}")
        for exp_key, dataset, seed, tag in batch["runs"]:
            epochs = overrides.get(tag, {}).get("epochs", DEFAULT_EPOCHS.get(dataset, 100))
            kernels.append(
                _build_one(
                    owner=owner, exp_key=exp_key, dataset=dataset, seed=seed,
                    tag=tag, epochs=epochs, out_dir=out_root,
                    private=args.private, bundle_b64=bundle_b64, bundle_sha=bundle_sha,
                    split_tag=getattr(args, "split_tag", None),
                    imb_ratio=int(args.imb_ratio),
                )
            )
        should_push = not args.dry_run
        if should_push:
            for kernel in kernels:
                print(f"[Push] {kernel.name}")
                _run_kaggle(kernel, owner=owner, slug=kernel.name)
            print(f"\n{len(kernels)} kernel(s) pushed.")
        else:
            print(f"\n[DRY RUN] {len(kernels)} kernel(s) built, nothing pushed. Push with:")
            for kernel in kernels:
                print(f"  kaggle kernels push -p {kernel}")
        return

    if args.exp:
        owner = detect_kaggle_username(args.owner)
        args.owner = owner
        if args.epochs is None:
            args.epochs = DEFAULT_EPOCHS.get(args.dataset, 100)
        bundle = _bundle_bytes(include_splits_for={args.dataset})
        kernel = build_exp(args, bundle)
        if not args.dry_run:
            print(f"\n[Push] kaggle kernels push -p {kernel}")
            _run_kaggle(kernel, owner=owner, slug=kernel.name)
        else:
            print("\n[DRY RUN] built only. Push with:")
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

    # Full matrix spans both datasets, so it needs the CUB splits too.
    bundle = _bundle_bytes(include_splits_for={"in100", "cub"})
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

    if not args.dry_run:
        for kernel in built:
            print(f"[Push] {kernel.name}")
            _run_kaggle(kernel, owner=args.owner, slug=kernel.name)
        print(f"\nDone. {len(built)} kernel(s) pushed from {args.out}")
    else:
        print(f"\n[DRY RUN] {len(built)} kernel(s) built under {args.out}")
        print("Push one with:  kaggle kernels push -p <kernel dir>")
        print("Check status:   kaggle kernels status <owner>/<slug>")


if __name__ == "__main__":
    main()
