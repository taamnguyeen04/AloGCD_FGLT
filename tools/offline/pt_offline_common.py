"""Shared loader / extractor for the v7 offline analyses (RTX 4050, 6 GB).

Loads a training checkpoint the same way the repo builds the model (so the
weights land in exactly the modules that trained them), then dumps per-image
arrays to .npz. Every analysis script (o1..o5) works from those .npz files, so
the GPU part runs once per checkpoint.

Two checkpoint formats are accepted:
  * full v6 checkpoints  (<run>.pt, <run>.best.pt, model_last.pt): the whole
    model state dict; loaded strictly.
  * v7 snapshots         (<run>.snap_epXXX.pt, "snapshot": True): only the
    weights that differ from pretrained DINOv2 (fine-tuned blocks, heads,
    plugin). The trunk is rebuilt from the pretrained weights and every key
    that is missing from the snapshot must be a frozen-trunk key, or loading
    stops.

Source code: the package is imported from PT_SRC (env) or, by default, from
this repository's v5/src. Point PT_SRC at the bundle that produced the
checkpoint when the code has changed since (as in slot_eval_local.py).
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_DEFAULT_SRC = Path(__file__).resolve().parents[2] / "v5" / "src"
SRC = Path(os.environ.get("PT_SRC", str(_DEFAULT_SRC)))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SPLIT_TO_LOADER = {"test": "test", "du": "unlabeled_train", "dist": "distribution"}


@dataclass
class LoadedRun:
    tag: str
    path: Path | None
    cfg: dict
    epoch: int | None
    model: torch.nn.Module
    baseline: Any
    method: Any | None
    dataset: Any
    num_known: int
    estimated_frequencies: np.ndarray | None
    is_snapshot: bool


def _override_data(cfg: dict, data_root: Path, splits_root: Path, eval_batch_size: int, num_workers: int) -> dict:
    cfg["data"]["root"] = str(data_root)
    cfg["data"]["splits_root"] = str(splits_root)
    cfg["data"]["eval_batch_size"] = int(eval_batch_size)
    cfg["optimization"]["num_workers"] = int(num_workers)
    # the distribution loader uses the TRAINING batch size; keep it small on 6 GB
    cfg["optimization"]["batch_size"] = int(eval_batch_size)
    return cfg


def load_run(
    ckpt_path: Path | None,
    *,
    tag: str,
    data_root: Path,
    splits_root: Path,
    device: torch.device,
    eval_batch_size: int = 64,
    num_workers: int = 0,
    config_from: Path | None = None,
    dataset: Any = None,
) -> LoadedRun:
    """ckpt_path=None builds the PRETRAINED reference (ep0) from config_from's config."""
    from prototail_gcd.baselines.registry import build_baseline
    from prototail_gcd.data import get_dataset_adapter
    from prototail_gcd.methods.prototail import ProtoTailPlugin
    from prototail_gcd.models.dino_backbone import backbone_spec
    from prototail_gcd.v7_diag import is_trunk_key

    if ckpt_path is None:
        if config_from is None:
            raise ValueError("the pretrained reference needs --config-from <any checkpoint of the same setup>")
        ckpt = torch.load(config_from, map_location="cpu", weights_only=False)
        state = None
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model" not in ckpt:
            raise RuntimeError(f"{ckpt_path}: no 'model' key")
        state = ckpt["model"]
    cfg = _override_data(ckpt["config"], data_root, splits_root, eval_batch_size, num_workers)
    if dataset is None:
        dataset = get_dataset_adapter(cfg["data"]["name"]).build(cfg)
    baseline = build_baseline(cfg["baseline"]["name"])
    model = baseline.build_model(cfg["model"], cfg["baseline"]["resolved"], dataset.num_classes)

    method = None
    has_plugin_keys = state is not None and any(k.startswith("prototail.") for k in state)
    if has_plugin_keys:
        method_cfg = dict(cfg.get("method", {}).get("config", {}))
        method = ProtoTailPlugin()
        method.attach(model, method_cfg, dataset.num_classes,
                      backbone_spec(str(cfg["model"]["backbone"]))["feature_dim"])

    is_snapshot = bool(ckpt.get("snapshot", False)) if state is not None else False
    if state is not None:
        missing, unexpected = model.load_state_dict(state, strict=False)
        ft = int(getattr(model, "finetune_from_block", 11))
        allowed_missing = {"prototail.prototypes.initialized"}
        bad_missing = [k for k in missing if k not in allowed_missing and not (is_snapshot and is_trunk_key(k, ft))]
        if unexpected or bad_missing:
            raise RuntimeError(
                f"{tag}: load failed: missing={bad_missing[:6]} unexpected={list(unexpected)[:6]} "
                "(wrong PT_SRC bundle or wrong config?)"
            )
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    freq = ckpt.get("estimated_frequencies") if state is not None else None
    return LoadedRun(
        tag=tag,
        path=ckpt_path,
        cfg=cfg,
        epoch=(ckpt.get("epoch") if state is not None else 0),
        model=model,
        baseline=baseline,
        method=method,
        dataset=dataset,
        num_known=len(dataset.known_class_ids),
        estimated_frequencies=(np.asarray(torch.as_tensor(freq).float()) if freq is not None else None),
        is_snapshot=is_snapshot,
    )


def _unpack(batch: Any) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    """Returns images, targets, sample_ids, labeled for every loader the repo uses."""
    if hasattr(batch, "images"):
        images = batch.images
        targets = batch.known_targets
        sids = getattr(batch, "sample_ids", None)
        labeled = getattr(batch, "labeled_mask", None)
    else:
        images, targets = batch[0], batch[1]
        sids = batch[2] if len(batch) > 2 else None
        labeled = batch[3] if len(batch) > 3 else None
    targets = np.asarray(torch.as_tensor(targets)).reshape(-1)
    n = targets.shape[0]
    sids = np.asarray(torch.as_tensor(sids)).reshape(-1) if sids is not None else np.arange(n)
    labeled = (np.asarray(torch.as_tensor(labeled)).reshape(-1).astype(bool) if labeled is not None
               else np.zeros(n, dtype=bool))
    return images, targets, sids, labeled


@torch.no_grad()
def extract(run: LoadedRun, split: str, *, device: torch.device, max_batches: int | None = None,
            fp16: bool = True) -> dict[str, np.ndarray]:
    loader = run.dataset.evaluation_loaders[SPLIT_TO_LOADER[split]]
    store: dict[str, list[np.ndarray]] = {k: [] for k in ("cl", "ce", "logits", "part_pooled", "part_scores",
                                                          "y", "sid", "labeled")}
    t0 = time.time()
    use_amp = fp16 and device.type == "cuda"
    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        images, targets, sids, labeled = _unpack(batch)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = run.baseline.forward_eval(run.model, images.to(device, non_blocking=True))
            cl_b = out.branches.get("contrastive") or out.branches.get("student")
            ce_b = out.branches.get("classification") or out.branches.get("student")
            store["cl"].append(F.normalize(cl_b.global_features.float(), dim=-1).cpu().numpy())
            store["ce"].append(F.normalize(ce_b.global_features.float(), dim=-1).cpu().numpy())
            store["logits"].append(ce_b.logits.float().cpu().numpy())
            if run.method is not None:
                aug = run.method.augment_output(out)
                aux = aug.auxiliary["prototail"]
                diag = run.method.diagnostic_features(aug)
                if "part_kmeans" in diag:
                    store["part_pooled"].append(diag["part_kmeans"].float().cpu().numpy())
                store["part_scores"].append(aux["part_scores"].float().cpu().numpy())
        store["y"].append(targets.astype(np.int64))
        store["sid"].append(sids.astype(np.int64))
        store["labeled"].append(labeled)
        if (b_idx + 1) % 20 == 0:
            print(f"  [{run.tag}/{split}] {b_idx + 1} batches, {time.time() - t0:.0f}s", flush=True)
    arrays = {k: np.concatenate(v) for k, v in store.items() if v}
    arrays["num_known"] = np.array(run.num_known)
    arrays["epoch"] = np.array(-1 if run.epoch is None else int(run.epoch))
    if run.estimated_frequencies is not None:
        arrays["estimated_frequencies"] = run.estimated_frequencies
    counts = getattr(run.dataset, "class_counts", None)
    if counts is not None:
        arrays["class_counts"] = np.asarray(counts, dtype=np.int64)
    return arrays


def save_npz(path: Path, arrays: dict[str, np.ndarray], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays, meta=np.array(json.dumps(meta)))
    print(f"[saved] {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


def load_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    if "meta" in out:
        out["meta"] = json.loads(str(out["meta"]))
    return out


# ------------------------------------------------------------- clustering
def hungarian_map(y: np.ndarray, pred: np.ndarray) -> dict[int, int]:
    """Cluster id -> class id, the same joint Hungarian as the repo's clustering_metrics."""
    from scipy.optimize import linear_sum_assignment

    dim = int(max(y.max(), pred.max()) + 1)
    conf = np.zeros((dim, dim), dtype=np.int64)
    np.add.at(conf, (pred, y), 1)
    rows, cols = linear_sum_assignment(conf.max() - conf)
    return dict(zip(rows.tolist(), cols.tolist()))


def kmeans_mapped(features: np.ndarray, y: np.ndarray, k: int, *, seed: int, n_init: int = 10) -> np.ndarray:
    """K-means (repo backend, sklearn on CPU) then Hungarian: returns the mapped class of every sample."""
    from prototail_gcd.utils.kmeans_backend import fit_predict_kmeans

    pred = fit_predict_kmeans(np.ascontiguousarray(features, dtype=np.float32), k, seed=seed,
                              backend="sklearn_cpu", n_init=n_init, max_iter=300)
    mapping = hungarian_map(y, pred)
    return np.asarray([mapping.get(int(c), -1) for c in pred], dtype=np.int64)


def acc_split(y: np.ndarray, mapped: np.ndarray, num_known: int) -> dict[str, float]:
    kn = y < num_known
    return {
        "all": 100.0 * float(np.mean(mapped == y)),
        "old": 100.0 * float(np.mean(mapped[kn] == y[kn])) if kn.any() else float("nan"),
        "new": 100.0 * float(np.mean(mapped[~kn] == y[~kn])) if (~kn).any() else float("nan"),
    }


def add_common_args(parser) -> None:
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--splits-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
