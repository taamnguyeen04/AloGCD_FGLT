"""Kaggle training runner for ProtoTail (SimGCD & BaCon baselines) on 1x NVIDIA T4.

Optimized for Kaggle Notebooks and Scripts:
- Automatically loads dataset from: https://www.kaggle.com/datasets/nguyntrnminhtm/gcd-data
  (Works whether mounted at /kaggle/input/gcd-data or auto-downloaded via kagglehub).
- Automatically unpacks any archives (.tgz, .tar.gz, .zip) if present.
- Discovers CUB-200 data and precomputed long-tail splits directly from gcd-data.
- Uses 1x NVIDIA T4 GPU (default: 'cuda:0' or 'cuda').
- Enables FP16 Automatic Mixed Precision (AMP) by default (~3x speedup, 50% less VRAM).
- Sets eval_interval=5 by default (saves ~2 hours of KMeans clustering overhead, epoch 200 always evaluated).
- Sets num_workers=2 by default (ideal for Kaggle's 2-4 vCPUs).
- Saves checkpoints and metrics persistently to /kaggle/working/outputs/.

Usage in Kaggle Notebook cells:
--------------------------------
# 1. Train BaCon Baseline (1x T4, ~3 hours for 200 epochs):
!python kaggle_train.py --baseline bacon --epochs 200

# 2. Train BaCon + ProtoTail (1x T4, ~3.2 hours for 200 epochs):
!python kaggle_train.py --baseline bacon --enable-prototail --epochs 200

# 3. Train SimGCD Baseline (1x T4, ~2.5 hours for 200 epochs):
!python kaggle_train.py --baseline simgcd --epochs 200
"""

import argparse
import os
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime
from pathlib import Path


def _setup_kmeans_backend(requested_backend: str) -> str:
    """Ensure requested KMeans backend is functional on Kaggle GPU.
    
    If faiss_gpu is requested, attempts to install faiss-gpu-cu12 or faiss-gpu if missing.
    If unavailable, falls back to sklearn_cpu to guarantee zero-crash execution.
    """
    if requested_backend != "faiss_gpu":
        return requested_backend

    try:
        import faiss
        if hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0:
            print(f"[Kaggle Setup] faiss-gpu is ready ({faiss.get_num_gpus()} GPU(s) active).")
            return "faiss_gpu"
    except Exception:
        pass

    print("[Kaggle Setup] faiss-gpu not found. Installing faiss-gpu for accelerated clustering...")
    for pkg in ("faiss-gpu-cu12", "faiss-gpu"):
        try:
            res = subprocess.run(
                [sys.executable, "-m", "pip", "install", pkg, "-q"],
                check=False,
            )
            if res.returncode == 0:
                import faiss
                if hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0:
                    print(f"[Kaggle Setup] Successfully installed {pkg} with GPU support!")
                    return "faiss_gpu"
        except Exception as exc:
            print(f"[Kaggle Setup] Attempt {pkg} failed: {exc}")

    print("[Kaggle Setup] Warning: faiss-gpu could not be installed. Falling back to sklearn_cpu to guarantee completion.")
    return "sklearn_cpu"


def _extract_archive_if_needed(archive_path: Path, target_dir: Path) -> Path:
    """Extract .tar.gz, .tgz, or .zip archive to target_dir if not already extracted."""
    target_dir.mkdir(parents=True, exist_ok=True)
    marker = target_dir / f".extracted_{archive_path.stem}"
    if marker.is_file():
        return target_dir

    print(f"[Dataset] Extracting archive: {archive_path.name} -> {target_dir}...")
    if archive_path.suffix in (".tgz", ".gz") or archive_path.name.endswith(".tar.gz"):
        with tarfile.open(archive_path, "r:*") as tar:
            tar.extractall(path=target_dir)
    elif archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            zip_ref.extractall(target_dir)

    marker.touch()
    return target_dir


HERB_MIN_CLASS_DIRS = 341


def _prepare_gcd_dataset(
    dataset_slug: str = "nguyntrnminhtm/gcd-data",
    repo_root: Path = Path("."),
    dataset_name: str = "cub",
    imb_ratio: int = 20,
    split_tag: str | None = None,
) -> tuple[str, str]:
    """
    Locate or download dataset from https://www.kaggle.com/datasets/nguyntrnminhtm/gcd-data.
    Discovers data_root and splits_root automatically based on dataset_name.
    Returns (data_root, splits_root).
    """
    norm = dataset_name.lower().strip()
    search_dirs: list[Path] = []

    # 1. Check mounted dataset directories in Kaggle
    for m in [Path("/kaggle/input/gcd-data"), Path("/kaggle/input")]:
        if m.is_dir() and m not in search_dirs:
            search_dirs.append(m)

    # 2. Local fallback directories
    for d in [Path("D:/data"), repo_root / "data", Path("./data"), Path("../data")]:
        if d.is_dir() and d not in search_dirs:
            search_dirs.append(d)

    cand_names = {
        "cub": ["cub", "CUB_200_2011", "cub200"],
        "cars": ["car", "cars", "stanford_cars", "scars"],
        "car": ["car", "cars", "stanford_cars", "scars"],
        "aircraft": ["aircraft", "fgvc_aircraft", "fgvc-aircraft-2013b"],
        "air": ["aircraft", "fgvc_aircraft", "fgvc-aircraft-2013b"],
        "herbarium": [
            "Herbarium 19",
            "herbarium",
            "herbarium19",
            "herb19",
            "herbarium-2019",
            "herbarium_2019",
        ],
        "herbarium19": [
            "Herbarium 19",
            "herbarium",
            "herbarium19",
            "herb19",
            "herbarium-2019",
            "herbarium_2019",
        ],
        "inat2018": ["iNaturalist 2018", "inat2018", "inat", "inaturalist"],
        "inat": ["iNaturalist 2018", "inat2018", "inat", "inaturalist"],
        "inaturalist": ["iNaturalist 2018", "inat2018", "inat", "inaturalist"],
        "cifar100": ["cifar100", "cifar-100-python", "cifar-100", "cifar100-gcd"],
        "cifar10": ["cifar10", "cifar-10-batches-py", "cifar-10"],
        "imagenet100": ["imagenet100", "imagenet100-cmc", "imagenet-100", "imagenet"],
        "imagenet-100": ["imagenet100", "imagenet100-cmc", "imagenet-100", "imagenet"],
        "imagenet": ["imagenet100", "imagenet100-cmc", "imagenet-100", "imagenet"],
    }.get(norm, [norm])

    if norm in ("imagenet100", "imagenet-100", "imagenet") and dataset_slug == "nguyntrnminhtm/gcd-data":
        dataset_slug = "minhtmnguyntrn/imagenet100-cmc"

    def _resolve_from_dirs(dirs: list[Path]) -> Path | None:
        for sdir in dirs:
            if not sdir.is_dir():
                continue
            for name in cand_names:
                if (sdir / name).is_dir():
                    return sdir / name
            for child in sdir.iterdir():
                if child.is_dir():
                    for name in cand_names:
                        if child.name.lower() == name.lower():
                            return child
                        if (child / name).is_dir():
                            return child / name
        return None

    found_dir = _resolve_from_dirs(search_dirs)

    # 3. If not found locally, download via kagglehub (standard in Kaggle)
    if found_dir is None:
        try:
            import kagglehub
        except ImportError:
            try:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "kagglehub", "-q"],
                    check=False,
                )
                import kagglehub
            except Exception:
                kagglehub = None

        if kagglehub is not None:
            try:
                print(f"[Dataset] Fetching '{dataset_slug}' via kagglehub...")
                download_path = Path(kagglehub.dataset_download(dataset_slug))
                print(f"[Dataset] Dataset ready at: {download_path}")
                search_dirs.insert(0, download_path)
                found_dir = _resolve_from_dirs([download_path])
            except Exception as exc:
                print(f"[Dataset] kagglehub notice: {exc}")

    # 4. Check for any compressed archives that need unpacking
    extract_base = (
        Path("/kaggle/working/data")
        if Path("/kaggle/working").is_dir()
        else repo_root / "data"
    )
    if found_dir is None:
        for sdir in list(search_dirs):
            if not sdir.is_dir():
                continue
            for ext in ("*.tgz", "*.tar.gz", "*.zip"):
                for archive_path in sdir.glob(ext):
                    extracted_dir = _extract_archive_if_needed(archive_path, extract_base)
                    search_dirs.insert(0, extracted_dir)
                    found_dir = _resolve_from_dirs([extracted_dir])
                    if found_dir:
                        break
                if found_dir:
                    break

    # 4a. Herbarium 19 ships inside gcd-data, but its folder is not always named
    # one of cand_names (the legacy BaCon launcher located it purely by
    # structure: a directory holding 683 class subdirs). Mirror that fallback.
    if found_dir is None and norm in ("herbarium", "herbarium19", "herb19"):
        for sdir in search_dirs:
            if not sdir.is_dir():
                continue
            best = None
            try:
                candidates = sorted(sdir.rglob("*"))
            except Exception:
                continue
            for child in candidates:
                if not child.is_dir():
                    continue
                try:
                    class_dirs = sum(1 for c in child.iterdir() if c.is_dir())
                except Exception:
                    continue
                if class_dirs < HERB_MIN_CLASS_DIRS:
                    continue
                try:
                    rel = child.relative_to(sdir)
                except ValueError:
                    continue
                under_herb = any("herb" in part.lower() for part in rel.parts[:-1])
                if (
                    under_herb
                    or child.name.lower().startswith("herb")
                    or (child / "small-train").is_dir()
                ):
                    best = child
                    break
            if best is not None:
                found_dir = best
                break

    # 4b. Auto-unify ImageNet-100 parts (e.g. train_part01..05, val_part01..05)
    if norm in ("imagenet100", "imagenet-100", "imagenet"):
        unified_dir = (
            Path("/kaggle/working/data/imagenet100")
            if Path("/kaggle/working").is_dir()
            else extract_base / "imagenet100"
        )
        unified_train = unified_dir / "train"
        unified_val = unified_dir / "val"
        parts_found = 0
        for sdir in search_dirs:
            if not sdir.is_dir():
                continue
            candidates_to_check = [sdir]
            try:
                candidates_to_check.extend([c for c in sdir.iterdir() if c.is_dir()])
            except Exception:
                pass
            for cand in candidates_to_check:
                for sub, target_sub in (("train", unified_train), ("val", unified_val)):
                    sub_path = cand / sub
                    if sub_path.is_dir():
                        for syn_dir in sub_path.iterdir():
                            if syn_dir.is_dir():
                                target_sub.mkdir(parents=True, exist_ok=True)
                                dst = target_sub / syn_dir.name
                                if not dst.exists():
                                    try:
                                        os.symlink(syn_dir, dst, target_is_directory=True)
                                        parts_found += 1
                                    except Exception:
                                        try:
                                            shutil.copytree(syn_dir, dst)
                                            parts_found += 1
                                        except Exception:
                                            pass
        if parts_found > 0 or (unified_train.is_dir() and any(unified_train.iterdir())):
            print(f"[Dataset] Unified ImageNet-100 ready at: {unified_dir}")
            found_dir = unified_dir

    # 5. Resolve data_root
    if found_dir is not None:
        data_root = str(found_dir)
    elif Path("/kaggle/input/gcd-data").is_dir():
        data_root = str(Path("/kaggle/input/gcd-data") / norm)
    else:
        data_root = f"./data/{norm}"

    # 6. Resolve splits_root
    _st = str(split_tag or "").strip()
    _tp = f"{_st}_" if _st else ""
    if norm in ("cub", "cub200"):
        pattern = f"cub200_{_tp}k100_imb{imb_ratio}"
    elif norm in ("cars", "stanford_cars", "scars", "car"):
        pattern = f"cars196_{_tp}k98_imb{imb_ratio}"
    elif norm in ("aircraft", "fgvc_aircraft", "air"):
        _k_air = 50 if _st.lower() == "ssb" else 80
        pattern = f"aircraft_{_tp}k{_k_air}_imb{imb_ratio}"
    elif norm in ("herbarium", "herbarium19", "herb19"):
        pattern = f"herbarium19_k341_imb{imb_ratio}"
    elif norm in ("inat", "inat2018", "inaturalist", "inaturalist2018"):
        pattern = "inat2018_k4071_natural" if str(imb_ratio).lower() == "natural" else f"inat2018_k4071_imb{imb_ratio}"
    elif norm in ("cifar100", "cifar-100"):
        pattern = f"cifar100_k80_imb{imb_ratio}"
    elif norm in ("cifar10", "cifar-10"):
        pattern = f"cifar10_k5_imb{imb_ratio}"
    elif norm in ("imagenet100", "imagenet-100", "imagenet"):
        pattern = "imagenet100"
    else:
        pattern = f"*_imb{imb_ratio}"

    if norm in ("imagenet100", "imagenet-100", "imagenet"):
        if (repo_root / "splits/imagenet100").is_dir():
            splits_root = str(repo_root / "splits/imagenet100")
        elif (repo_root / "splits").is_dir():
            splits_root = str(repo_root / "splits")
        else:
            splits_root = str(repo_root / "data_uq_idxs")
    else:
        splits_root = str(repo_root / "data_uq_idxs")
        if (repo_root.parent / "data_uq_idxs" / pattern).is_dir():
            splits_root = str(repo_root.parent / "data_uq_idxs")
        elif (repo_root / "data_uq_idxs" / pattern).is_dir():
            splits_root = str(repo_root / "data_uq_idxs")
        elif split_tag and (repo_root / "splits" / norm / pattern).is_dir():
            splits_root = str(repo_root / "splits" / norm)
        elif split_tag and (repo_root / "splits" / pattern).is_dir():
            splits_root = str(repo_root / "splits")
        else:
            for sdir in search_dirs:
                if not sdir.is_dir():
                    continue
                found = False
                for match in sdir.rglob(pattern):
                    if match.is_dir():
                        splits_root = str(match.parent)
                        found = True
                        break
                if not found:
                    # Some dataset layouts rename the directory or nest it
                    # differently; the split is identified by its files, so
                    # locate l_k_uq_idxs.pt under a parent named `pattern`.
                    for pt in sdir.rglob("l_k_uq_idxs.pt"):
                        if pt.parent.name == pattern:
                            splits_root = str(pt.parent.parent)
                            found = True
                            break
                if found:
                    break

    return data_root, splits_root


def _get_kaggle_account(cli_override: str | None = None) -> str:
    """Detect active Kaggle account/username from CLI, kaggle API, environment, or kaggle.json."""
    if cli_override:
        return cli_override
    for env_var in ("KAGGLE_USERNAME", "KAGGLE_USER_NAME", "KAGGLE_USER"):
        val = os.environ.get(env_var)
        if val:
            return val
    try:
        import kaggle
        cfg = getattr(kaggle.api, "config_values", {}) or {}
        username = cfg.get("username")
        if username:
            return str(username)
    except Exception:
        pass
    try:
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        if kaggle_json.is_file():
            import json as _json
            with open(kaggle_json, "r", encoding="utf-8") as f:
                data = _json.load(f)
                if "username" in data and data["username"]:
                    return str(data["username"])
    except Exception:
        pass
    if Path("/kaggle").is_dir():
        return "kaggle_notebook_active"
    return "unknown (local)"

def main() -> None:
    parser = argparse.ArgumentParser(
        description="ProtoTail Kaggle 1x T4 Training Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default="bacon",
        choices=["simgcd", "bacon"],
        help="GCD baseline model to train ('simgcd' or 'bacon')",
    )
    parser.add_argument(
        "--enable-prototail",
        action="store_true",
        help="Enable ProtoTail method plugin on top of the baseline",
    )
    parser.add_argument(
        "--dataset-slug",
        type=str,
        default="nguyntrnminhtm/gcd-data",
        help="Kaggle dataset slug (https://www.kaggle.com/datasets/<dataset-slug>)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to custom experiment YAML config (default: configs/experiment_<baseline>.yaml)",
    )
    parser.add_argument(
        "--epochs", type=int, default=200, help="Total number of epochs to train"
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Training batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=None, help="Override base learning rate"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=5,
        help="Evaluation epoch interval (every N epochs). Saves ~2h of KMeans clustering.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="Dataloader worker processes (2 is optimal for Kaggle vCPUs)",
    )
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use FP16 Automatic Mixed Precision (AMP) (~3x faster on T4, saves 50%% VRAM)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to train on ('cuda:0', 'cuda', or 'cpu')",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override root path containing CUB-200-2011",
    )
    parser.add_argument(
        "--splits-root",
        type=str,
        default=None,
        help="Override directory containing long-tail split folders",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save checkpoints and metrics (default: /kaggle/working/outputs or ./outputs)",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Custom experiment name tag",
    )
    parser.add_argument("--dataset-name", "--dataset_name", dest="dataset_name", type=str, default="cub", help="Dataset name: cub, cars, aircraft")
    parser.add_argument("--imb-ratio", "--imb_ratio", dest="imb_ratio", type=int, default=10, help="Imbalance ratio: 10, 20, 50, 100")
    parser.add_argument(
        "--split-tag",
        "--split_tag",
        dest="split_tag",
        type=str,
        default=None,
        help="Split protocol tag, e.g. 'ssb' -> cub200_ssb_k100_imb{IR} (default: legacy cub200_k100_imb{IR})",
    )
    parser.add_argument(
        "--simgcd-eval-head",
        "--simgcd_eval_head",
        dest="simgcd_eval_head",
        type=str,
        choices=["kmeans", "parametric"],
        default="kmeans",
        help="Evaluation head for SimGCD baseline: 'kmeans' (matches ProtoTail/BaCon track) or 'parametric' (logits argmax)",
    )
    parser.add_argument("--use-parts", "--use_parts", dest="use_parts", action="store_true", default=False, help="Enable ProtoTail parts")
    parser.add_argument("--ablate-adaptive-capacity", "--ablate_adaptive_capacity", dest="ablate_adaptive_capacity", action="store_true", default=False, help="Ablate adaptive capacity")
    parser.add_argument("--enable-pseudo-labeling", "--enable_pseudo_labeling", dest="enable_pseudo_labeling", action="store_true", default=False, help="Enable pseudo labeling")
    parser.add_argument("--enable-novel-pseudo", "--enable_novel_pseudo", dest="enable_novel_pseudo", action="store_true", default=False, help="Enable novel pseudo labeling")
    parser.add_argument(
        "--kmeans-backend",
        choices=["sklearn_cpu", "faiss_gpu"],
        default="sklearn_cpu",
        help="KMeans backend for clustering eval and distribution estimation",
    )
    parser.add_argument("--kmeans-n-init", type=int, default=10)
    parser.add_argument("--kmeans-max-iter", type=int, default=300)
    parser.add_argument(
        "--eval-feature-mode",
        choices=["original_parts_concat", "legacy_concat", "balanced_concat"],
        default=None,
        help="Evaluation feature concatenation mode (default: train.py's "
        "original_parts_concat; legacy_concat matches old Kaggle runs)",
    )
    parser.add_argument(
        "--gate-warm-start-from-support",
        action="store_true",
        default=False,
        help="Init gates from estimated training supports at epoch 0",
    )
    parser.add_argument(
        "--known-frequency-mapping",
        choices=["direct_hungarian", "bacon_rank"],
        default="direct_hungarian",
        help="Known frequency mapping mode",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        default=None,
        help="Unified experiment schedule (s1_d2_proto..s6_joint_ot)",
    )
    parser.add_argument(
        "--v3-mode",
        type=str,
        default=None,
        help="V3 root-fix mode: e1_bacon | e1_proto | e2_part_fix | e3_part_cluster_pseudo",
    )
    parser.add_argument(
        "--detach-part-backbone",
        action="store_true",
        default=False,
        help="Detach patch_tokens before LatentPartModule",
    )
    parser.add_argument(
        "--eval-kmeans-restarts",
        type=int,
        default=None,
        help="Number of KMeans seeds to average per eval",
    )
    parser.add_argument(
        "--consensus-restarts",
        type=int,
        default=None,
        help="Number of independent SS-KMeans restarts for E3 consensus",
    )
    parser.add_argument(
        "--consensus-threshold",
        type=float,
        default=None,
        help="Per-sample consensus threshold for E3 (default 0.8)",
    )
    parser.add_argument("--v4-mode", type=str, default=None, help="V4 Step-1 mode: m1_lpft | m2_full | m2_gated | b_bia")
    parser.add_argument("--head-warmup-epochs", type=int, default=None, help="LP-FT warmup epochs freezing Block 11")
    parser.add_argument("--backbone-lr-scale", type=float, default=None, help="Backbone LR multiplier after LP-FT warmup")
    parser.add_argument("--backbone-ramp-epochs", type=int, default=None, help="Linear ramp epochs when unfreezing Block 11")
    parser.add_argument("--ep0-distill-weight", type=float, default=None, help="Weight for ep0 feature distillation")
    parser.add_argument("--ep0-distill-weight-cl", type=float, default=None, help="Optional separate ep0 distill weight for contrastive (cl) branch")
    parser.add_argument("--gate-sharpness", type=float, default=None, help="Sigmoid sharpness for M2-gated gate")
    parser.add_argument("--gate-percentile", type=float, default=None, help="D_L percentile for M2-gated tau_kn")
    parser.add_argument("--use-orth-proj", action="store_true", default=False, help="Project ep0 distillation onto P_orth(Q_0)")
    parser.add_argument("--bia-weight", type=float, default=None, help="Weight for BIA nuclear-norm loss")
    parser.add_argument("--disable-tf32", action=argparse.BooleanOptionalAction, default=None, help="Disable TF32 for T4 <-> A6000 parity")
    parser.add_argument("--rank-audit", action=argparse.BooleanOptionalAction, default=None, help="Enable real-time EffRank / E_in_KnSpan audit")
    parser.add_argument("--eval-du-km5-from", type=int, default=None, help="Run 5-restart KMeans on D_U at every eval from this epoch")
    parser.add_argument("--summary-window-from", type=int, default=None, help="Lower bound epoch of the summary.json window mean")
    parser.add_argument("--dump-features", choices=["off", "final"], default=None, help="Dump L2-normalized cl/ce features at the final epoch")
    parser.add_argument("--eval-only-ep0", action="store_true", default=False, help="Build the model, skip training, evaluate once at epoch 0")
    parser.add_argument("--proto", choices=["off", "p0"], default="off", help="Prototype plugin: p0 = original Prototype only")
    parser.add_argument("--recipe", choices=["auto", "r1", "r2", "hw", "m1", "m2", "c", "d"], default="auto", help="Named recipe from the spec")
    parser.add_argument("--proto-tail", action="store_true", default=False, help="Add tail-aware capacity regularization (L_cap) to --proto p0")
    parser.add_argument("--proto-ta", action="store_true", default=False, help="Enable Temporal Assignment Memory for the Prototype bank")
    parser.add_argument("--proto-ta-rho", type=float, default=None, help="Temporal Assignment Memory momentum (default: 0.8)")
    parser.add_argument("--proto-ca", action="store_true", default=False, help="Enable Controlled Prototype Adaptation")
    parser.add_argument("--proto-ca-warmup", type=int, default=None, help="CA: epochs with s(t)=0 (default: 5)")
    parser.add_argument("--proto-ca-ramp", type=int, default=None, help="CA: ramp epochs (default: 3)")
    parser.add_argument("--proto-ca-scale", type=float, default=None, help="CA: steady-state gradient scale (default: 0.2)")
    parser.add_argument("--proto-read-only", action="store_true", default=False, help="Diagnostic: no Prototype gradient into backbone/global head")
    parser.add_argument("--paired-rng", action="store_true", default=False, help="Restore RNG after attach + reseed every epoch (paired host/plugin runs)")
    # v7 diagnostics (forwarded verbatim to train.py)
    parser.add_argument("--proto-detach-logits", action="store_true", default=False)
    parser.add_argument("--proto-detach-patch", action="store_true", default=False)
    parser.add_argument("--proto-loss-start-epoch", type=int, default=None)
    parser.add_argument("--proto-loss-end-epoch", type=int, default=None)
    parser.add_argument("--extra-ce-weight", type=float, default=None)
    parser.add_argument("--prior-mode", choices=("estimated", "oracle", "oracle_sampling"), default=None)
    parser.add_argument("--save-epochs", type=str, default=None)
    parser.add_argument("--grad-probe-epochs", type=str, default=None)
    # Pillar 1 + Pillar 2 (EB-Ward + HierarchicalEBProtoLoss)
    parser.add_argument("--enable-eb-plugin", action="store_true", default=False)
    parser.add_argument("--eb-start-epoch", type=int, default=None)
    parser.add_argument("--eb-refresh-freq", type=int, default=None)
    parser.add_argument("--eb-overcluster-ratio", type=int, default=None)
    parser.add_argument("--eb-kappa", type=float, default=None)
    parser.add_argument("--eb-temp", type=float, default=None)
    parser.add_argument("--eb-w-subproto", type=float, default=None)
    parser.add_argument("--eb-w-repel", type=float, default=None)
    parser.add_argument("--eb-encroach-gamma", type=float, default=None)
    parser.add_argument("--eb-fn-mask", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--eb-eval-final", action=argparse.BooleanOptionalAction, default=None)
    # Pillar 2 v2 (Projection-Space EB-FNM + D_U-only EB-Prior)
    parser.add_argument("--enable-eb-v2", action="store_true", default=False)
    parser.add_argument("--eb-v2-fnm", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--eb-v2-prior", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--eb-v2-mode", type=str, default=None)
    parser.add_argument("--eb-v2-prior-power", type=float, default=None)
    parser.add_argument("--eb-v2-fnm-start", type=int, default=None)
    parser.add_argument("--eb-v2-refresh-freq", type=int, default=None)
    parser.add_argument(
        "--use-momentum-teacher",
        "--use_momentum_teacher",
        dest="use_momentum_teacher",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable/disable GlobalEMATeacher",
    )
    parser.add_argument("--kaggle-user", "--kaggle_user", dest="kaggle_user", type=str, default=None, help="Kaggle username/account name override")
    parser.add_argument(
        "--dinov2-repo",
        "--dinov2_repo",
        dest="dinov2_repo",
        type=str,
        default=None,
        help="Local dir containing the dinov2 hub repo (hubconf.py) for offline loading; sets PROTOTAIL_DINO_REPO",
    )
    parser.add_argument(
        "--dinov2-weights",
        "--dinov2_weights",
        dest="dinov2_weights",
        type=str,
        default=None,
        help="Path to dinov2_vitb14_pretrain.pth for offline loading; sets PROTOTAIL_DINO_WEIGHTS",
    )
    args, unknown_args = parser.parse_known_args()
    if args.use_parts:
        args.enable_prototail = True

    repo_root = Path(__file__).resolve().parent
    sys.path.insert(0, str(repo_root / "src"))

    # Config path
    if args.config:
        config_path = Path(args.config)
    else:
        config_path = repo_root / f"configs/experiment_{args.baseline}.yaml"

    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Auto-resolve dataset from Kaggle gcd-data only when paths are not given
    if args.data_root and args.splits_root:
        data_root = args.data_root
        splits_root = args.splits_root
    else:
        auto_data_root, auto_splits_root = _prepare_gcd_dataset(
            dataset_slug=args.dataset_slug,
            repo_root=repo_root,
            dataset_name=args.dataset_name,
            imb_ratio=args.imb_ratio,
            split_tag=args.split_tag,
        )
        data_root = args.data_root or auto_data_root
        splits_root = args.splits_root or auto_splits_root

    # Output directory (with graceful Windows fallback if /kaggle path passed)
    if args.output_dir:
        if str(args.output_dir).startswith("/kaggle") and not Path("/kaggle").is_dir():
            output_dir = repo_root / "outputs"
        else:
            output_dir = Path(args.output_dir)
    elif Path("/kaggle/working").is_dir():
        output_dir = Path("/kaggle/working/outputs")
    else:
        output_dir = repo_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Experiment run name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    method_tag = "prototail" if args.enable_prototail else "baseline"
    run_name = args.run_name or f"{args.baseline}-{method_tag}-t4-{timestamp}"

    kaggle_account = _get_kaggle_account(args.kaggle_user)

    # Determine explicit ablation configuration name
    if not args.use_parts and not args.enable_pseudo_labeling:
        detected_config = "Base"
    elif not args.use_parts and args.enable_pseudo_labeling:
        detected_config = "Pseudo"
    elif args.use_parts and args.ablate_adaptive_capacity and not args.enable_pseudo_labeling:
        detected_config = "Prototype"
    elif args.use_parts and not args.ablate_adaptive_capacity and not args.enable_pseudo_labeling:
        detected_config = "Prototype_Tailaware"
    elif args.use_parts and args.ablate_adaptive_capacity and args.enable_pseudo_labeling:
        detected_config = "Full_wo_Tail"
    elif args.use_parts and not args.ablate_adaptive_capacity and args.enable_pseudo_labeling:
        detected_config = "Full"
    else:
        detected_config = "Custom"

    print("=" * 65)
    print("        PROTOTAIL KAGGLE 1x T4 TRAINING RUNNER")
    active_kmeans_backend = _setup_kmeans_backend(args.kmeans_backend)

    print("=" * 65)
    print(f"Kaggle Account:   {kaggle_account}")
    print(f"Ablation Setting: {detected_config}")
    print(f"Kaggle Dataset:   https://www.kaggle.com/datasets/{args.dataset_slug}")
    print(f"Model Baseline:   {args.baseline.upper()}")
    print(f"Method Plugin:    {'ProtoTail (Enabled)' if args.enable_prototail else 'Pure Baseline'}")
    is_tailaware = args.use_parts and not args.ablate_adaptive_capacity
    tail_str = 'ACTIVE (0.05, warm_start=ON)' if is_tailaware else 'DISABLED (0.0)'
    print(f"Tail-aware Reg:   {tail_str}")
    print(f"KMeans Backend:   {active_kmeans_backend} (standard paper protocol)")
    print(f"Pseudo-labeling:  {'ACTIVE (D1+D2)' if (args.enable_pseudo_labeling and args.enable_novel_pseudo) else ('ACTIVE (D1)' if args.enable_pseudo_labeling else 'DISABLED')}")
    print(f"Device:           {args.device} (1x T4 GPU)")
    print(f"Epochs:           {args.epochs}")
    print(f"Batch Size:       {args.batch_size}")
    print(f"Mixed Precision:  {'FP16 (Enabled, Tensor Cores Active)' if args.fp16 else 'FP32'}")
    print(f"Eval Interval:    Every {args.eval_interval} epochs (plus final epoch {args.epochs})")
    print(f"Num Workers:      {args.num_workers}")
    print(f"Run Name:         {run_name}")
    print(f"Data Root:        {data_root}")
    print(f"Splits Root:      {splits_root}")
    print(f"Output Directory: {output_dir}")
    print("=" * 65)
    # Build execution command for train.py
    train_script = repo_root / "src/prototail_gcd/train.py"
    cmd = [
        sys.executable,
        str(train_script),
        "--config",
        str(config_path),
        "--run-name",
        run_name,
        "--dataset-name",
        args.dataset_name,
        "--data-root",
        data_root,
        "--splits-root",
        splits_root,
        "--output-dir",
        str(output_dir),
        "--device",
        args.device,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--eval-interval",
        str(args.eval_interval),
        "--kmeans-backend",
        active_kmeans_backend,
        "--kmeans-n-init",
        str(args.kmeans_n_init),
        "--kmeans-max-iter",
        str(args.kmeans_max_iter),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
    ]

    if args.enable_prototail:
        cmd.append("--enable-prototail")
    if args.imb_ratio is not None:
        cmd.extend(["--imb-ratio", str(args.imb_ratio)])
    if getattr(args, "split_tag", None):
        cmd.extend(["--split-tag", str(args.split_tag)])
    if getattr(args, "simgcd_eval_head", None):
        cmd.extend(["--simgcd-eval-head", str(args.simgcd_eval_head)])
    if getattr(args, "use_parts", False):
        cmd.append("--use-parts")
    if getattr(args, "ablate_adaptive_capacity", False):
        cmd.append("--ablate-adaptive-capacity")
    if getattr(args, "enable_pseudo_labeling", False):
        cmd.append("--enable-pseudo-labeling")
    if getattr(args, "enable_novel_pseudo", False):
        cmd.append("--enable-novel-pseudo")
    if getattr(args, "eval_feature_mode", None):
        cmd.extend(["--eval-feature-mode", str(args.eval_feature_mode)])
    is_tailaware = getattr(args, "use_parts", False) and not getattr(args, "ablate_adaptive_capacity", False)
    if getattr(args, "gate_warm_start_from_support", False) or is_tailaware:
        cmd.append("--gate-warm-start-from-support")
    if getattr(args, "known_frequency_mapping", None):
        cmd.extend(["--known-frequency-mapping", str(args.known_frequency_mapping)])
    if getattr(args, "schedule", None):
        cmd.extend(["--schedule", str(args.schedule)])
    if getattr(args, "v3_mode", None):
        cmd.extend(["--v3-mode", str(args.v3_mode)])
    if getattr(args, "detach_part_backbone", False):
        cmd.append("--detach-part-backbone")
    if getattr(args, "eval_kmeans_restarts", None) is not None:
        cmd.extend(["--eval-kmeans-restarts", str(args.eval_kmeans_restarts)])
    if getattr(args, "consensus_restarts", None) is not None:
        cmd.extend(["--consensus-restarts", str(args.consensus_restarts)])
    if getattr(args, "consensus_threshold", None) is not None:
        cmd.extend(["--consensus-threshold", str(args.consensus_threshold)])
    if getattr(args, "v4_mode", None):
        cmd.extend(["--v4-mode", str(args.v4_mode)])
    if getattr(args, "head_warmup_epochs", None) is not None:
        cmd.extend(["--head-warmup-epochs", str(args.head_warmup_epochs)])
    if getattr(args, "backbone_lr_scale", None) is not None:
        cmd.extend(["--backbone-lr-scale", str(args.backbone_lr_scale)])
    if getattr(args, "backbone_ramp_epochs", None) is not None:
        cmd.extend(["--backbone-ramp-epochs", str(args.backbone_ramp_epochs)])
    if getattr(args, "ep0_distill_weight", None) is not None:
        cmd.extend(["--ep0-distill-weight", str(args.ep0_distill_weight)])
    if getattr(args, "ep0_distill_weight_cl", None) is not None:
        cmd.extend(["--ep0-distill-weight-cl", str(args.ep0_distill_weight_cl)])
    if getattr(args, "gate_sharpness", None) is not None:
        cmd.extend(["--gate-sharpness", str(args.gate_sharpness)])
    if getattr(args, "gate_percentile", None) is not None:
        cmd.extend(["--gate-percentile", str(args.gate_percentile)])
    if getattr(args, "use_orth_proj", False):
        cmd.append("--use-orth-proj")
    if getattr(args, "bia_weight", None) is not None:
        cmd.extend(["--bia-weight", str(args.bia_weight)])
    if getattr(args, "disable_tf32", None) is True:
        cmd.append("--disable-tf32")
    elif getattr(args, "disable_tf32", None) is False:
        cmd.append("--no-disable-tf32")
    if getattr(args, "rank_audit", None) is True:
        cmd.append("--rank-audit")
    elif getattr(args, "rank_audit", None) is False:
        cmd.append("--no-rank-audit")
    if getattr(args, "eval_du_km5_from", None) is not None:
        cmd.extend(["--eval-du-km5-from", str(args.eval_du_km5_from)])
    if getattr(args, "summary_window_from", None) is not None:
        cmd.extend(["--summary-window-from", str(args.summary_window_from)])
    if getattr(args, "dump_features", None):
        cmd.extend(["--dump-features", str(args.dump_features)])
    if getattr(args, "eval_only_ep0", False):
        cmd.append("--eval-only-ep0")
    if getattr(args, "proto", "off") and args.proto != "off":
        cmd.extend(["--proto", str(args.proto)])
    if getattr(args, "recipe", "auto") and args.recipe != "auto":
        cmd.extend(["--recipe", str(args.recipe)])
    if getattr(args, "proto_tail", False):
        cmd.append("--proto-tail")
    if getattr(args, "proto_ta", False):
        cmd.append("--proto-ta")
    if getattr(args, "proto_ta_rho", None) is not None:
        cmd.extend(["--proto-ta-rho", str(args.proto_ta_rho)])
    if getattr(args, "proto_ca", False):
        cmd.append("--proto-ca")
    if getattr(args, "proto_ca_warmup", None) is not None:
        cmd.extend(["--proto-ca-warmup", str(args.proto_ca_warmup)])
    if getattr(args, "proto_ca_ramp", None) is not None:
        cmd.extend(["--proto-ca-ramp", str(args.proto_ca_ramp)])
    if getattr(args, "proto_ca_scale", None) is not None:
        cmd.extend(["--proto-ca-scale", str(args.proto_ca_scale)])
    if getattr(args, "proto_read_only", False):
        cmd.append("--proto-read-only")
    if getattr(args, "paired_rng", False):
        cmd.append("--paired-rng")
    if getattr(args, "proto_detach_logits", False):
        cmd.append("--proto-detach-logits")
    if getattr(args, "proto_detach_patch", False):
        cmd.append("--proto-detach-patch")
    for flag, attr in (
        ("--proto-loss-start-epoch", "proto_loss_start_epoch"),
        ("--proto-loss-end-epoch", "proto_loss_end_epoch"),
        ("--extra-ce-weight", "extra_ce_weight"),
        ("--prior-mode", "prior_mode"),
        ("--save-epochs", "save_epochs"),
        ("--grad-probe-epochs", "grad_probe_epochs"),
        ("--eb-start-epoch", "eb_start_epoch"),
        ("--eb-refresh-freq", "eb_refresh_freq"),
        ("--eb-overcluster-ratio", "eb_overcluster_ratio"),
        ("--eb-kappa", "eb_kappa"),
        ("--eb-temp", "eb_temp"),
        ("--eb-w-subproto", "eb_w_subproto"),
        ("--eb-w-repel", "eb_w_repel"),
        ("--eb-encroach-gamma", "eb_encroach_gamma"),
        ("--eb-v2-mode", "eb_v2_mode"),
        ("--eb-v2-prior-power", "eb_v2_prior_power"),
        ("--eb-v2-fnm-start", "eb_v2_fnm_start"),
        ("--eb-v2-refresh-freq", "eb_v2_refresh_freq"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            cmd.extend([flag, str(value)])
    if getattr(args, "enable_eb_plugin", False):
        cmd.append("--enable-eb-plugin")
    if getattr(args, "enable_eb_v2", False):
        cmd.append("--enable-eb-v2")
    if getattr(args, "eb_v2_fnm", None) is True:
        cmd.append("--eb-v2-fnm")
    elif getattr(args, "eb_v2_fnm", None) is False:
        cmd.append("--no-eb-v2-fnm")
    if getattr(args, "eb_v2_prior", None) is True:
        cmd.append("--eb-v2-prior")
    elif getattr(args, "eb_v2_prior", None) is False:
        cmd.append("--no-eb-v2-prior")
    if getattr(args, "eb_fn_mask", None) is True:
        cmd.append("--eb-fn-mask")
    elif getattr(args, "eb_fn_mask", None) is False:
        cmd.append("--no-eb-fn-mask")
    if getattr(args, "eb_eval_final", None) is True:
        cmd.append("--eb-eval-final")
    elif getattr(args, "eb_eval_final", None) is False:
        cmd.append("--no-eb-eval-final")
    if getattr(args, "use_momentum_teacher", None) is True:
        cmd.append("--use-momentum-teacher")
    elif getattr(args, "use_momentum_teacher", None) is False:
        cmd.append("--no-use-momentum-teacher")
    if args.lr is not None:
        cmd.extend(["--lr", str(args.lr)])
    if args.fp16:
        cmd.append("--fp16")
    else:
        cmd.append("--no-fp16")

    # Pre-flight: verify an offline DINO backbone is available when Internet is off.
    if Path("/kaggle").is_dir():
        try:
            from prototail_gcd.models.dino_backbone import (
                locate_offline_assets,
                probe_internet,
            )

            offline_repo, offline_weights = locate_offline_assets("dinov2_vitb14")
            if offline_repo is None and not probe_internet():
                print("=" * 65)
                print("[Kaggle Setup] WARNING: Internet is OFF and no offline DINO")
                print("backbone assets were found under /kaggle/input.")
                print("Training will fail at model build. Fix (pick one):")
                print("  1. Notebook Settings -> Internet -> ON, or")
                print("  2. Create + attach the offline dataset:")
                print("       python scripts/prepare_dinov2_offline.py --output dinov2_offline")
                print("     upload `dinov2_offline` as a Kaggle dataset, then attach it.")
                print("  3. Pass --dinov2-repo / --dinov2-weights explicitly.")
                print("=" * 65)
                sys.stdout.flush()
        except Exception:
            pass

    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
    if args.dinov2_repo:
        env["PROTOTAIL_DINO_REPO"] = str(args.dinov2_repo)
    if args.dinov2_weights:
        env["PROTOTAIL_DINO_WEIGHTS"] = str(args.dinov2_weights)

    print(f"\n[Starting training]: {' '.join(cmd)}\n")
    sys.stdout.flush()

    process = subprocess.run(cmd, env=env)
    if process.returncode != 0:
        print(f"\n[Error] Training failed with return code {process.returncode}")
        sys.exit(process.returncode)

    print("\n" + "=" * 65)
    print("Training finished successfully!")
    print(f"Artifacts and metrics saved to: {output_dir}")
    summary_file = output_dir / f"{run_name}.summary.json"
    if summary_file.is_file():
        print(f"Training summary saved to:   {summary_file}")
    print("=" * 65)


if __name__ == "__main__":
    main()
