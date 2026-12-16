"""Run v5/v6 experiments directly on a Linux GPU server with Kaggle-T4 parity.

Reuses EXP_SPECS, DATASET_COMMON, and DEFAULT_EPOCHS from tools/kaggle_wave1.py
so every experiment runs the exact same flags (--disable-tf32, --paired-rng,
--eval-du-km5-from 50, --dump-features final, etc.) as its Kaggle counterpart.

Example (nrc-a6000, 3x RTX A6000):
    python tools/server_run.py --gpu 0 --exp m2-p0-dlogit-pr --dataset in100 --seed 0 --tag v6
    python tools/server_run.py --gpu 1 --exp m2-p0-late-pr   --dataset in100 --seed 0 --tag v6
    python tools/server_run.py --gpu 2 --exp m2-p0-dpatch-pr --dataset in100 --seed 0 --tag v6
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
V5 = REPO / "v5"
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from kaggle_wave1 import (  # noqa: E402
    DATASET_COMMON,
    DEFAULT_EPOCHS,
    EXP_SPECS,
    _resolve_exp,
    _slug_ok,
)

SERVER_BASE = Path("/media/RAID5Array/backup_home/tindd4/Alo_SimGCD")
SERVER_DATA_DEFAULTS: dict[str, tuple[Path, ...]] = {
    "in100": (SERVER_BASE / "imagenet100", SERVER_BASE / "data" / "imagenet100"),
    "cifar100": (SERVER_BASE / "cifar100", SERVER_BASE / "data" / "cifar100"),
    "cub": (SERVER_BASE / "data" / "cub", SERVER_BASE / "cub", SERVER_BASE / "data"),
    "cars": (SERVER_BASE / "data" / "cars", SERVER_BASE / "cars", SERVER_BASE / "data" / "stanford_cars"),
    "aircraft": (
        SERVER_BASE / "data" / "fgvc-aircraft-2013b",
        SERVER_BASE / "fgvc-aircraft-2013b",
        SERVER_BASE / "data" / "aircraft",
        SERVER_BASE / "aircraft",
    ),
    "herbarium19": (
        SERVER_BASE / "herbarium19",
        SERVER_BASE / "data" / "herbarium19",
        SERVER_BASE / "herbarium_19",
        SERVER_BASE / "data" / "herbarium_19",
    ),
}


def _auto_data_root(dataset: str) -> Path | None:
    for cand in SERVER_DATA_DEFAULTS.get(dataset, ()):
        if dataset == "cub":
            if (cand / "CUB_200_2011" / "images.txt").is_file() or (cand / "images.txt").is_file():
                return cand
        elif cand.is_dir():
            return cand
    return None


def _split_dir_name(dataset: str, imb_ratio: int, split_tag: str | None) -> str | None:
    st = str(split_tag or "").strip()
    tp = f"{st}_" if st else ""
    if dataset == "cub":
        return f"cub200_{tp}k100_imb{imb_ratio}"
    if dataset == "cars":
        return f"cars196_{tp}k98_imb{imb_ratio}"
    if dataset == "aircraft":
        k_air = 50 if st.lower() == "ssb" else 80
        return f"aircraft_{tp}k{k_air}_imb{imb_ratio}"
    if dataset == "cifar100":
        return f"cifar100_k80_imb{imb_ratio}"
    if dataset == "herbarium19":
        return f"herbarium19_k341_imb{imb_ratio}"
    return None


def build_command(args: argparse.Namespace) -> tuple[str, list[str], Path]:
    key = _resolve_exp(args.exp)
    exp_flags, _desc = EXP_SPECS[key]
    dataset = args.dataset
    epochs = args.epochs if args.epochs is not None else DEFAULT_EPOCHS.get(dataset, 100)
    imb_ratio = int(args.imb_ratio)
    tag_suffix = f"-{args.split_tag}" if args.split_tag else ""
    imb_suffix = f"-i{imb_ratio}" if dataset in ("cub", "cars", "aircraft", "cifar100", "herbarium19") else ""
    slug = f"pt-{key}-{dataset}{tag_suffix}{imb_suffix}-s{args.seed}-{args.tag}"
    if not _slug_ok(slug):
        raise SystemExit(f"invalid slug {slug!r}; use a shorter --tag")
    run_name = slug.replace("-", "_")

    if args.data_root:
        data_root = Path(args.data_root)
    else:
        detected = _auto_data_root(dataset)
        if detected is not None:
            data_root = detected
        else:
            raise SystemExit(
                f"Could not auto-detect --data-root for {dataset!r}. Pass --data-root explicitly."
            )

    if args.splits_root:
        splits_root = Path(args.splits_root)
    elif dataset == "in100":
        splits_root = V5 / "splits"
    else:
        pat = _split_dir_name(dataset, imb_ratio, args.split_tag)
        if pat and (REPO / "data_uq_idxs" / pat).is_dir():
            splits_root = REPO / "data_uq_idxs"
        elif pat and (V5 / "splits" / dataset / pat).is_dir():
            splits_root = V5 / "splits" / dataset
        elif pat and (V5 / "splits" / pat).is_dir():
            splits_root = V5 / "splits"
        else:
            splits_root = REPO / "data_uq_idxs"

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif SERVER_BASE.is_dir():
        output_dir = SERVER_BASE / "v6_outputs"
    else:
        output_dir = REPO / "outputs"

    cmd = [
        sys.executable,
        str(V5 / "kaggle_train.py"),
        "--run-name", run_name,
        "--epochs", str(epochs),
        "--eval-interval", str(args.eval_interval),
        "--num-workers", str(args.num_workers),
        "--data-root", str(data_root),
        "--splits-root", str(splits_root),
        "--output-dir", str(output_dir),
    ]
    cmd.extend(DATASET_COMMON[dataset])
    if args.split_tag:
        cmd.extend(["--split-tag", str(args.split_tag)])
    cmd.extend(["--imb-ratio", str(imb_ratio)])
    cmd.extend(["--seed", str(args.seed)])
    cmd.extend(exp_flags)
    return slug, cmd, output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True, help="Experiment key (same as tools/kaggle_wave1.py)")
    parser.add_argument("--dataset", choices=sorted(DATASET_COMMON), default="in100")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="v6")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--imb-ratio", type=int, default=20)
    parser.add_argument("--split-tag", default=None)
    parser.add_argument("--num-workers", type=int, default=2,
                        help="DataLoader workers (default: 2 to match Kaggle T4 paired-RNG parity)")
    parser.add_argument("--gpu", type=str, default=None, help="CUDA_VISIBLE_DEVICES value (e.g. 0, 1, 2)")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--splits-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument("--no-tee", action="store_true", help="Do not write a separate log file in --log-dir")
    parser.add_argument("--dry-run", action="store_true", help="Print the command and exit")
    args = parser.parse_args()

    slug, cmd, output_dir = build_command(args)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(V5 / "src")
    env["PYTHONUNBUFFERED"] = "1"
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.log_dir:
        log_dir = Path(args.log_dir)
    elif SERVER_BASE.is_dir():
        log_dir = SERVER_BASE / "v6_logs"
    else:
        log_dir = REPO / "logs"

    log_path = log_dir / f"{slug}.log"
    gpu_info = f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}" if "CUDA_VISIBLE_DEVICES" in env else "CUDA_VISIBLE_DEVICES=<default>"
    print(f"[ServerRun] slug={slug} | {gpu_info}", flush=True)
    print(f"[ServerRun] output_dir={output_dir}", flush=True)
    if not args.no_tee:
        print(f"[ServerRun] log_file={log_path}", flush=True)
    print("[Runner] launch:", " ".join(cmd), flush=True)

    if args.dry_run:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.no_tee:
        res = subprocess.run(cmd, env=env)
        print("[Runner] exit code:", res.returncode, flush=True)
        sys.exit(res.returncode)

    log_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", buffering=1) as log_handle:
        log_handle.write(f"[Runner] launch: {' '.join(cmd)}\n")
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_handle.write(line)
        rc = proc.wait()
        footer = f"[Runner] exit code: {rc}\n"
        sys.stdout.write(footer)
        log_handle.write(footer)
    sys.exit(rc)


if __name__ == "__main__":
    main()
