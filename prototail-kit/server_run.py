"""Standalone Linux / A6000 GPU server runner for V4 Step-1 & V3 experiments.

Uses the EXACT same verified source bundle and SHA256-checked patches as
``kaggle_push.py`` (diagnostics + speedup + schedules_audit + v3_part_fix +
v4_step1_collapse), guaranteeing 100% code and numerical parity between
Kaggle T4 and Linux A6000 runs (batch_size=128, fp16=True, allow_tf32=False,
sklearn_cpu n_init=10 max_iter=300, 5-restart KMeans eval, Teacher ON).

Examples (on A6000 server):
    python prototail-kit/server_run.py --exp m1-lpft  --gpu 0 --seed 0 \\
        --data-root /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/imagenet100
    python prototail-kit/server_run.py --exp m2-full  --gpu 1 --seed 0 \\
        --data-root /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/imagenet100
    python prototail-kit/server_run.py --exp m2-gated --gpu 0 --seed 0 \\
        --data-root /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/imagenet100
    python prototail-kit/server_run.py --exp b-bia    --gpu 1 --seed 0 \\
        --data-root /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/imagenet100
    python prototail-kit/server_run.py --exp e1-bacon --gpu 0 --seed 0 \\
        --data-root /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/imagenet100
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT))

import kaggle_push as kp  # noqa: E402

MANIFEST = kp.MANIFEST
DIAG_EXISTING = {
    "src/prototail_gcd/" + name
    for name in (
        "baselines/bacon/adapter.py",
        "methods/prototail.py",
        "pseudo/paper_selector.py",
        "train.py",
        "training/engine.py",
    )
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _combined_patch_fingerprint() -> str:
    h = hashlib.sha256()
    h.update(MANIFEST["base_zip_sha256"].encode("ascii"))
    for name in (
        "diagnostics.patch",
        kp.SPEEDUP_PATCH_FILE,
        kp.SCHEDULES_PATCH_FILE,
        kp.V3_PATCH_FILE,
        kp.V4_PATCH_FILE,
    ):
        raw = (KIT / name).read_bytes().replace(b"\r\n", b"\n")
        h.update(raw)
    return h.hexdigest()[:12]


def _verify_and_apply_patch(
    work: Path,
    patch_filename: str,
    expected_sha256: str | None = None,
    *,
    extra_apply_args: tuple[str, ...] = (),
) -> str:
    raw = (KIT / patch_filename).read_bytes().replace(b"\r\n", b"\n")
    digest = _sha256_bytes(raw)
    if expected_sha256 is not None and digest != expected_sha256:
        raise SystemExit(
            f"Patch SHA256 mismatch for {patch_filename}: {digest} != {expected_sha256}"
        )
    dst = work / f".{patch_filename}"
    dst.write_bytes(raw)
    base_cmd = ["git", "-c", "core.autocrlf=false", "apply", *extra_apply_args]
    subprocess.run([*base_cmd, "--check", str(dst)], cwd=work, check=True)
    subprocess.run([*base_cmd, str(dst)], cwd=work, check=True)
    dst.unlink(missing_ok=True)
    return digest


def prepare_server_workspace(work_root: Path, *, force_rebuild: bool = False) -> Path:
    """Unpack and verify the exact Kaggle-identical V4 patched codebase atomically."""
    fp = _combined_patch_fingerprint()
    target = (work_root / f"v4_bundle_{fp}").resolve()
    marker = target / ".READY_V4"

    if marker.is_file() and not force_rebuild:
        return target

    work_root.mkdir(parents=True, exist_ok=True)
    stage_parent = work_root.resolve()
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".staging_{fp}_", dir=str(stage_parent)))

    try:
        mode = MANIFEST["modes"]["prototype-tail"]
        wrapper_path = KIT / "prototype-tail.original.py"
        wrapper_text = wrapper_path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
        if _sha256_bytes(wrapper_text.encode("utf-8")) != mode["wrapper_sha256"]:
            raise SystemExit("Archived prototype-tail.original.py SHA256 mismatch.")

        raw_zip = base64.b64decode(kp._extract_bundle_b64(wrapper_text))
        if _sha256_bytes(raw_zip) != MANIFEST["base_zip_sha256"]:
            raise SystemExit("Embedded base ZIP SHA256 mismatch.")

        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            for name in zf.namelist():
                out_path = tmp_dir / name
                out_path.parent.mkdir(parents=True, exist_ok=True)
                data = zf.read(name)
                if name in DIAG_EXISTING or name in kp.LF_NORMALIZE_TARGETS:
                    data = data.replace(b"\r\n", b"\n")
                out_path.write_bytes(data)

        subprocess.run(["git", "init", "--quiet"], cwd=tmp_dir, check=True)
        _verify_and_apply_patch(
            tmp_dir,
            "diagnostics.patch",
            extra_apply_args=("--whitespace=nowarn",),
        )
        # Re-normalize LF before incremental patches
        for rel in kp.LF_NORMALIZE_TARGETS:
            p = tmp_dir / rel
            if p.is_file():
                p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))

        _verify_and_apply_patch(
            tmp_dir,
            kp.SPEEDUP_PATCH_FILE,
            kp.SPEEDUP_PATCH_SHA256,
            extra_apply_args=("-C2",),
        )
        _verify_and_apply_patch(
            tmp_dir,
            kp.SCHEDULES_PATCH_FILE,
            kp.SCHEDULES_PATCH_SHA256,
        )
        _verify_and_apply_patch(
            tmp_dir,
            kp.V3_PATCH_FILE,
            kp.V3_PATCH_SHA256,
        )
        _verify_and_apply_patch(
            tmp_dir,
            kp.V4_PATCH_FILE,
            kp.V4_PATCH_SHA256,
        )

        # Clean .git metadata so workspace is lightweight and static
        shutil.rmtree(tmp_dir / ".git", ignore_errors=True)

        subprocess.run(
            [sys.executable, "-m", "compileall", "-q", "src/prototail_gcd", "kaggle_train.py"],
            cwd=tmp_dir,
            check=True,
        )
        assert (tmp_dir / "src/prototail_gcd/v4_step1.py").is_file()
        (tmp_dir / ".READY_V4").write_text(
            json.dumps(
                {
                    "fingerprint": fp,
                    "speedup_sha256": kp.SPEEDUP_PATCH_SHA256,
                    "schedules_sha256": kp.SCHEDULES_PATCH_SHA256,
                    "v3_sha256": kp.V3_PATCH_SHA256,
                    "v4_sha256": kp.V4_PATCH_SHA256,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        if force_rebuild and target.exists():
            shutil.rmtree(target, ignore_errors=True)
        try:
            tmp_dir.rename(target)
        except OSError:
            # Another parallel server_run process may have finished unpacking first
            if marker.is_file():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                raise
        return target
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _resolve_splits_root(
    dataset_name: str,
    data_root: Path,
    work_dir: Path,
    cli_splits_root: str | None,
    imb_ratio: int,
) -> Path:
    if cli_splits_root:
        return Path(cli_splits_root).expanduser().resolve()
    ds = dataset_name.strip().lower()
    if ds in ("imagenet100", "imagenet-100", "imagenet"):
        bundled = work_dir / "splits" / "imagenet100"
        if bundled.is_dir():
            return bundled
        return data_root
    if ds in ("cifar100", "cifar-100"):
        candidates = [
            data_root,
            data_root / "splits",
            data_root.parent / "data_uq_idxs_bacon",
            data_root.parent / "splits",
            data_root.parent,
        ]
        for cand in candidates:
            if not cand.is_dir():
                continue
            if list(cand.glob(f"cifar100_*_imb{imb_ratio}")):
                return cand
        raise SystemExit(
            f"Could not auto-locate cifar100_*_imb{imb_ratio} split directory near {data_root}.\n"
            f"Pass --splits-root <path-containing-cifar100_k80_imb{imb_ratio}> explicitly."
        )
    return data_root


def _default_data_root(dataset_name: str) -> str | None:
    ds = dataset_name.strip().lower()
    if ds in ("imagenet100", "imagenet-100", "imagenet"):
        cand = Path("/media/RAID5Array/backup_home/tindd4/Alo_SimGCD/imagenet100")
        if cand.is_dir():
            return str(cand)
    elif ds in ("cifar100", "cifar-100"):
        cand = Path("/media/RAID5Array/backup_home/tindd4/Alo_SimGCD/cifar100")
        if cand.is_dir():
            return str(cand)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exp",
        required=True,
        help="Experiment: m1-lpft | m2-full | m2-gated | b-bia | e1-bacon | e1-proto | e2-part | e3-pseudo",
    )
    parser.add_argument(
        "--dataset-name",
        default="imagenet100",
        choices=["imagenet100", "cifar100"],
        help="Dataset name (default: imagenet100)",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Dataset root directory (auto-detects /media/RAID5Array/.../Alo_SimGCD/<dataset> if present)",
    )
    parser.add_argument(
        "--splits-root",
        default=None,
        help="Splits directory (auto-uses bundled splits/imagenet100 for imagenet100)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for checkpoints/metrics/logs (default: prototail-kit/server_outputs)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=KIT / "server_work",
        help="Cache directory for verified patched bundle (default: prototail-kit/server_work)",
    )
    parser.add_argument("--rebuild-work", action="store_true", help="Force re-unpacking the patched bundle")
    parser.add_argument("--gpu", type=str, default=None, help="GPU index for CUDA_VISIBLE_DEVICES (e.g. 0 or 1)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch device inside visible GPUs (default: cuda:0)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument("--epochs", type=int, default=100, help="Total training epochs (default: 100)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (keep 128 for T4 parity!)")
    parser.add_argument("--lr", type=float, default=None, help="Optional base LR override (default: 0.1 from yaml)")
    parser.add_argument("--imb-ratio", type=int, default=None, help="Imbalance ratio (default: 20 for imagenet100, 10 for cifar100)")
    parser.add_argument("--eval-interval", type=int, default=10, help="Eval interval in epochs (default: 10)")
    parser.add_argument("--eval-kmeans-restarts", type=int, default=5, help="KMeans restarts per eval (default: 5)")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (default: 4)")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="FP16 AMP (default: True, matches T4)")
    parser.add_argument("--disable-tf32", action=argparse.BooleanOptionalAction, default=True, help="Disable Ampere TF32 for T4 parity (default: True)")
    parser.add_argument("--rank-audit", action=argparse.BooleanOptionalAction, default=True, help="Log [AUDIT RANK] at ep 1,2,5,6 and eval intervals (default: True)")
    parser.add_argument("--no-teacher", action="store_true", help="Disable GlobalEMATeacher")
    # V4 Step-1 optional hyperparameter overrides
    parser.add_argument("--head-warmup-epochs", type=int, default=None)
    parser.add_argument("--backbone-lr-scale", type=float, default=None)
    parser.add_argument("--backbone-ramp-epochs", type=int, default=None)
    parser.add_argument("--ep0-distill-weight", type=float, default=None)
    parser.add_argument("--ep0-distill-weight-cl", type=float, default=None)
    parser.add_argument("--gate-sharpness", type=float, default=None)
    parser.add_argument("--gate-percentile", type=float, default=None)
    parser.add_argument("--use-orth-proj", action="store_true")
    parser.add_argument("--bia-weight", type=float, default=None)
    # Optional offline DINOv2 overrides
    parser.add_argument("--dinov2-repo", type=str, default=None, help="Optional local dinov2 repo path (PROTOTAIL_DINO_REPO)")
    parser.add_argument("--dinov2-weights", type=str, default=None, help="Optional local dinov2_vitb14_pretrain.pth (PROTOTAIL_DINO_WEIGHTS)")
    parser.add_argument("--run-name", type=str, default=None, help="Custom run name override")
    parser.add_argument("--tag", type=str, default=None, help="Optional suffix tag appended to run_name")
    parser.add_argument("--dry-run", action="store_true", help="Prepare & verify bundle and print exact train.py command without running")
    args = parser.parse_args()

    raw_exp = args.exp.strip().lower()
    v4_key = kp.V4_EXP_ALIASES.get(raw_exp)
    v3_key = kp.V3_EXP_ALIASES.get(raw_exp) if v4_key is None else None
    if v4_key is None and v3_key is None:
        raise SystemExit(
            f"Unsupported --exp {args.exp!r}. Use m1-lpft | m2-full | m2-gated | b-bia | e1-bacon | e1-proto | e2-part | e3-pseudo."
        )

    data_root_str = args.data_root or _default_data_root(args.dataset_name)
    if not data_root_str:
        raise SystemExit(
            f"Please provide --data-root for dataset {args.dataset_name!r}."
        )
    data_root = Path(data_root_str).expanduser().resolve()
    if not data_root.is_dir() and not args.dry_run:
        raise SystemExit(f"Data root does not exist: {data_root}")

    imb_ratio = (
        int(args.imb_ratio)
        if args.imb_ratio is not None
        else (20 if args.dataset_name == "imagenet100" else 10)
    )

    work_dir = prepare_server_workspace(args.work_dir, force_rebuild=args.rebuild_work)
    splits_root = _resolve_splits_root(
        args.dataset_name,
        data_root,
        work_dir,
        args.splits_root,
        imb_ratio,
    )

    exp_key = v4_key or v3_key
    assert exp_key is not None
    if v4_key is not None:
        _, _, desc, base_flags = kp.V4_EXP_SPECS[v4_key]
        # Strip flags we control explicitly below
        exp_flags = [
            f
            for f in base_flags
            if f not in ("--use-momentum-teacher", "--disable-tf32", "--rank-audit")
        ]
    else:
        _, _, desc, base_flags = kp.V3_EXP_SPECS[v3_key]
        exp_flags = [f for f in base_flags if f != "--use-momentum-teacher"]

    suffix = f"_s{args.seed}" + ("_orth" if args.use_orth_proj else "") + ("_nt" if args.no_teacher else "")
    if args.tag:
        suffix += f"_{args.tag}"
    run_name = args.run_name or f"bacon_{args.dataset_name}_{exp_key}_imb{imb_ratio}_ep{args.epochs}{suffix}"

    output_root = (args.output_dir or (KIT / "server_outputs")).expanduser().resolve()
    run_out_dir = output_root / run_name

    config_path = work_dir / "configs" / "experiment_bacon.yaml"
    train_script = work_dir / "src" / "prototail_gcd" / "train.py"

    cmd: list[str] = [
        sys.executable,
        "-u",
        str(train_script),
        "--config",
        str(config_path),
        "--run-name",
        run_name,
        "--dataset-name",
        args.dataset_name,
        "--data-root",
        str(data_root),
        "--splits-root",
        str(splits_root),
        "--imb-ratio",
        str(imb_ratio),
        "--output-dir",
        str(run_out_dir),
        "--device",
        args.device,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--eval-interval",
        str(args.eval_interval),
        "--eval-kmeans-restarts",
        str(args.eval_kmeans_restarts),
        "--kmeans-backend",
        "sklearn_cpu",
        "--kmeans-n-init",
        "10",
        "--kmeans-max-iter",
        "300",
        "--known-frequency-mapping",
        "direct_hungarian",
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
        "--fp16" if args.fp16 else "--no-fp16",
        "--disable-tf32" if args.disable_tf32 else "--no-disable-tf32",
        "--rank-audit" if args.rank_audit else "--no-rank-audit",
        "--no-use-momentum-teacher" if args.no_teacher else "--use-momentum-teacher",
        *exp_flags,
    ]

    if args.lr is not None:
        cmd.extend(["--lr", str(args.lr)])
    if args.head_warmup_epochs is not None:
        cmd.extend(["--head-warmup-epochs", str(args.head_warmup_epochs)])
    if args.backbone_lr_scale is not None:
        cmd.extend(["--backbone-lr-scale", str(args.backbone_lr_scale)])
    if args.backbone_ramp_epochs is not None:
        cmd.extend(["--backbone-ramp-epochs", str(args.backbone_ramp_epochs)])
    if args.ep0_distill_weight is not None:
        cmd.extend(["--ep0-distill-weight", str(args.ep0_distill_weight)])
    if args.ep0_distill_weight_cl is not None:
        cmd.extend(["--ep0-distill-weight-cl", str(args.ep0_distill_weight_cl)])
    if args.gate_sharpness is not None:
        cmd.extend(["--gate-sharpness", str(args.gate_sharpness)])
    if args.gate_percentile is not None:
        cmd.extend(["--gate-percentile", str(args.gate_percentile)])
    if args.use_orth_proj:
        cmd.append("--use-orth-proj")
    if args.bia_weight is not None:
        cmd.extend(["--bia-weight", str(args.bia_weight)])

    env = dict(os.environ)
    env["PYTHONPATH"] = str(work_dir / "src")
    env["PYTHONUNBUFFERED"] = "1"
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.dinov2_repo:
        env["PROTOTAIL_DINO_REPO"] = str(Path(args.dinov2_repo).expanduser().resolve())
    if args.dinov2_weights:
        env["PROTOTAIL_DINO_WEIGHTS"] = str(Path(args.dinov2_weights).expanduser().resolve())

    print("=" * 72)
    print("  PROTOTAIL V4 STEP-1 — A6000 / LINUX SERVER RUNNER (T4-PARITY MODE)")
    print("=" * 72)
    print(f"  Experiment   : {exp_key} — {desc}")
    print(f"  Run Name     : {run_name}")
    print(f"  Dataset      : {args.dataset_name} (imb_ratio={imb_ratio})")
    print(f"  Data Root    : {data_root}")
    print(f"  Splits Root  : {splits_root}")
    print(f"  Run Out Dir  : {run_out_dir}")
    print(f"  Patched Code : {work_dir}")
    print(f"  GPU / Device : CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '(default)')} | {args.device}")
    print(f"  Parity Flags : bs={args.batch_size} fp16={args.fp16} disable_tf32={args.disable_tf32} kmeans=sklearn_cpu(n_init=10, restarts={args.eval_kmeans_restarts})")
    print(f"  Teacher      : {'DISABLED' if args.no_teacher else 'ACTIVE (GlobalEMATeacher)'} | Rank Audit: {args.rank_audit}")
    print("=" * 72, flush=True)

    if args.dry_run:
        print("[Dry Run] Command:")
        print("  " + " ".join(cmd))
        return

    run_out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = run_out_dir / f"server_run_{ts}.log"
    print(f"[Log File]     {log_path}\n", flush=True)

    proc = subprocess.Popen(
        cmd,
        cwd=str(work_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    with log_path.open("w", encoding="utf-8") as log_f:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_f.write(line)
            log_f.flush()
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"Training failed with exit code {rc}. See log: {log_path}")
    print(f"\n[DONE] Finished cleanly. Outputs & log in: {run_out_dir}")


if __name__ == "__main__":
    main()
