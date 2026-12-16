"""Train a configured GCD baseline and record epoch metrics."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping

# Ensure src is in sys.path when executed directly as a script
if __package__ is None or __package__ == "":
    src_dir = Path(__file__).resolve().parents[1]
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

import numpy as np
import torch
import yaml
from sklearn.cluster import KMeans
from prototail_gcd.utils.kmeans_backend import (
    fit_predict_kmeans,
    require_kmeans_backend,
)

from prototail_gcd.diagnostics import audit
from prototail_gcd.baselines.registry import build_baseline
from prototail_gcd.data.cub import CUBLongTailAdapter
from prototail_gcd.evaluation.clustering import clustering_metrics
from prototail_gcd.methods.prototail import ProtoTailPlugin
from prototail_gcd.models.dino_backbone import backbone_spec
from prototail_gcd.training.engine import TrainingEngine


def load_experiment(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Experiment config must be a YAML mapping")

    baseline_config = config.get("baseline")
    if not isinstance(baseline_config, dict):
        raise ValueError("Missing baseline configuration")
    baseline_name = baseline_config.get("name")
    if not isinstance(baseline_name, str):
        raise ValueError("baseline.name must be a string")
    baseline_configs = baseline_config.get("configs")
    if not isinstance(baseline_configs, dict):
        raise ValueError("Missing baseline.configs mapping")
    try:
        baseline_config["resolved"] = baseline_configs[baseline_name]
    except KeyError as error:
        raise ValueError(
            f"Missing baseline.configs.{baseline_name} configuration"
        ) from error

    data_config = config.get("data")
    if not isinstance(data_config, dict):
        raise ValueError("Missing data configuration")
    valid_names = ("cub", "cub200", "cars", "stanford_cars", "scars", "aircraft", "fgvc_aircraft", "herbarium", "herbarium19", "herb19", "inat", "inat2018", "cifar100", "cifar-100", "cifar10", "cifar-10")
    if data_config.get("name") not in valid_names:
        data_config["name"] = "cub"
    return config




def autocast_cuda(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)

def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


_WINDOW_METRICS = (
    "km_multi_all_mean",
    "km_multi_old_mean",
    "km_multi_new_mean",
    "km_multi_k_many_mean",
    "km_multi_k_med_mean",
    "km_multi_k_few_mean",
    "km_multi_u_many_mean",
    "km_multi_u_med_mean",
    "km_multi_u_few_mean",
    "global_kmeans_km_multi_all_mean",
    "global_kmeans_km_multi_old_mean",
    "global_kmeans_km_multi_new_mean",
)


def _window_means(
    records: list[dict[str, Any]],
    window_from: int,
) -> tuple[dict[str, dict[str, float]], list[int]]:
    """Mean of each KM-5 metric over evaluation epochs >= window_from.

    Records below the window are dropped so the mean never mixes a full KM-5
    epoch with a single-restart one. Metrics absent at every epoch in the
    window are omitted rather than reported as 0.
    """
    kept = [r for r in records if int(r["epoch"]) >= int(window_from)]
    epochs = sorted(int(r["epoch"]) for r in kept)
    out: dict[str, dict[str, float]] = {"test": {}, "du": {}}
    for split_key, record_key in (("test", "test"), ("du", "unlabeled_train")):
        for metric in _WINDOW_METRICS:
            values = [
                float(r[record_key][metric])
                for r in kept
                if record_key in r
                and r[record_key].get(metric) is not None
                and float(r[record_key][metric]) >= 0
            ]
            if values:
                out[split_key][metric] = round(float(np.mean(values)), 2)
                out[split_key][f"{metric}_n"] = len(values)
    return out, epochs


def _format_eval_line(label: str, m: dict[str, Any]) -> str:
    if not m:
        return f"  {label:<18} (No evaluation record)"
    all_v = m.get("all_acc", 0.0)
    k_v = m.get("known_acc", 0.0)
    n_v = m.get("novel_acc", 0.0)
    h_v = m.get("h_score", 0.0)
    line = f"  {label:<18} All: {all_v:6.2f}% | Known: {k_v:6.2f}% | Novel: {n_v:6.2f}% | H-Score: {h_v:6.2f}%"
    if "k_many" in m and m["k_many"] is not None and m["k_many"] >= 0:
        line += (
            f"\n    Shot Breakdown:   Known [Many: {m.get('k_many', 0.0):.2f}, Med: {m.get('k_med', 0.0):.2f}, Few: {m.get('k_few', 0.0):.2f}]"
            f"\n                      Novel [Many: {m.get('u_many', 0.0):.2f}, Med: {m.get('u_med', 0.0):.2f}, Few: {m.get('u_few', 0.0):.2f}]"
        )
    return line


def _dump_features(path: Path, extras: dict[str, Any]) -> bool:
    """Write features_final.npz (cl/ce features, labels, sample ids).

    Labels are included for offline analysis only. Nothing in training or in
    any reported number reads them.
    """
    required = ("cl_features", "ce_features", "targets", "sample_ids")
    if not all(key in extras for key in required):
        return False
    np.savez_compressed(
        path,
        test_cl=extras["cl_features"].astype(np.float32),
        test_ce=extras["ce_features"].astype(np.float32),
        test_y=extras["targets"].astype(np.int64),
        test_sample_ids=extras["sample_ids"].astype(np.int64),
        test_predicted_ids=extras["predicted_ids"].astype(np.int64),
    )
    return True


def evaluate(
    model: Any,
    loader: Any,
    adapter: Any,
    device: torch.device,
    known_class_count: int,
    num_classes: int,
    random_state: int,
    method: Any | None = None,
    class_counts: tuple[int, ...] | None = None,
    accuracy_scale: float = 1.0,
    empty_metric_value: float | None = None,
    use_fp16: bool = False,
    kmeans_backend: str = "sklearn_cpu",
    kmeans_n_init: int = 10,
    kmeans_max_iter: int = 300,
    audit_split: str = "",
    run_diagnostic_kmeans: bool = True,
    return_extras: dict[str, Any] | None = None,
    eval_kmeans_restarts: int = 1,
    eval_restart_n_init: int | None = None,
    collect_features: bool = False,
) -> dict[str, float | None]:
    if kmeans_backend == "faiss_gpu" and device.type == "cpu":
        kmeans_backend = "sklearn_cpu" 
    if hasattr(model, "eval"):
        model.eval()
    target_batches: list[np.ndarray] = []
    class_id_batches: list[np.ndarray] = []
    feature_batches: list[np.ndarray] = []
    cl_feature_batches: list[np.ndarray] = []
    ce_feature_batches: list[np.ndarray] = []
    sample_id_batches: list[np.ndarray] = []
    is_known_batches: list[np.ndarray] = []
    diagnostic_batches: dict[str, list[np.ndarray]] = {}
    diagnostic_feature_batches: dict[str, list[np.ndarray]] = {}
    part_argmax_batches: list[np.ndarray] = []
    prediction_kind: str | None = None

    with torch.no_grad(), autocast_cuda(use_fp16 and device.type == "cuda"):
        for batch in loader:
            if hasattr(batch, "images") and hasattr(batch, "known_targets"):
                images = batch.images
                targets = batch.known_targets
                _sample_ids = getattr(batch, "sample_ids", None)
                _is_labeled = getattr(batch, "labeled_mask", None)
            elif isinstance(batch, (list, tuple)):
                if len(batch) >= 4:
                    images, targets, _sample_ids, _is_labeled = batch[:4]
                elif len(batch) == 3:
                    images, targets, _sample_ids = batch
                    _is_labeled = torch.ones_like(targets, dtype=torch.bool)
                elif len(batch) == 2:
                    images, targets = batch
                    _sample_ids = torch.arange(len(targets))
                    _is_labeled = torch.ones_like(targets, dtype=torch.bool)
                else:
                    raise ValueError(f"Batch has unexpected length: {len(batch)}")
            else:
                raise TypeError(f"Cannot unpack batch of type {type(batch)}")
            output = adapter.forward_eval(
                model,
                images.to(device, non_blocking=True),
            )
            if collect_features:
                aux = output.auxiliary
                if aux.get("dump_cl") is not None:
                    cl_feature_batches.append(_as_numpy(aux["dump_cl"]))
                    ce_feature_batches.append(_as_numpy(aux["dump_ce"]))
                    sample_id_batches.append(_as_numpy(aux["dump_sample_ids"]))
                else:
                    cl_b = output.branches.get("contrastive") or output.branches.get("student")
                    ce_b = output.branches.get("classification") or output.branches.get("student")
                    if cl_b is not None and cl_b.global_features is not None:
                        cl_feature_batches.append(
                            _as_numpy(torch.nn.functional.normalize(cl_b.global_features.float(), dim=-1))
                        )
                    if ce_b is not None and ce_b.global_features is not None:
                        ce_feature_batches.append(
                            _as_numpy(torch.nn.functional.normalize(ce_b.global_features.float(), dim=-1))
                        )
                    ids = _sample_ids
                    sample_id_batches.append(
                        _as_numpy(ids) if ids is not None else np.arange(len(targets))
                    )
            if method is not None:
                output = method.augment_output(output)
                predictions = method.predict(output)
                if audit_split:
                    audit("eval_batch", _sample_ids, targets, output, method)
                for name, values in method.evaluation_diagnostics(
                    output
                ).items():
                    diagnostic_batches.setdefault(name, []).append(
                        _as_numpy(values)
                    )
                pt_aux = output.auxiliary.get("prototail")
                if isinstance(pt_aux, Mapping) and "part_scores" in pt_aux:
                    part_argmax_batches.append(_as_numpy(pt_aux["part_scores"].argmax(dim=-1)))
                if run_diagnostic_kmeans and hasattr(method, "diagnostic_features"):
                    for name, values in method.diagnostic_features(
                        output
                    ).items():
                        diagnostic_feature_batches.setdefault(
                            name, []
                        ).append(_as_numpy(values))
            else:
                predictions = adapter.predict(output)
                if hasattr(adapter, "evaluation_diagnostics"):
                    for name, values in adapter.evaluation_diagnostics(
                        output
                    ).items():
                        diagnostic_batches.setdefault(name, []).append(
                            _as_numpy(values)
                        )
                cls_b = output.branches.get("classification") or output.branches.get("student")
                if cls_b is not None and cls_b.logits is not None:
                    cur = diagnostic_batches.setdefault("global", [])
                    if len(cur) == len(target_batches):
                        cur.append(_as_numpy(cls_b.logits.argmax(dim=-1)))
            target_batches.append(_as_numpy(targets))

            if predictions.class_ids is not None:
                if prediction_kind not in (None, "class_ids"):
                    raise ValueError(
                        "Baseline changed prediction type during evaluation"
                    )
                prediction_kind = "class_ids"
                class_id_batches.append(_as_numpy(predictions.class_ids))
            elif predictions.features is not None:
                if prediction_kind not in (None, "features"):
                    raise ValueError(
                        "Baseline changed prediction type during evaluation"
                    )
                prediction_kind = "features"
                feature_batches.append(_as_numpy(predictions.features))
            else:
                raise ValueError(
                    "Baseline prediction must return class IDs or features"
                )

    if not target_batches:
        raise ValueError("Evaluation loader produced no batches")
    targets = np.concatenate(target_batches).reshape(-1)
    if prediction_kind == "class_ids":
        predicted_ids = np.concatenate(class_id_batches).reshape(-1)
    elif prediction_kind == "features":
        features = np.concatenate(feature_batches)
        if features.ndim != 2:
            raise ValueError("Clustering features must be a 2-D array")
        predicted_ids = fit_predict_kmeans(
            features,
            num_classes,
            seed=random_state,
            backend=kmeans_backend,
            n_init=kmeans_n_init,
            max_iter=kmeans_max_iter,
        )
    else:
        raise ValueError("Evaluation loader produced no predictions")

    metrics = clustering_metrics(
        targets=targets,
        predictions=predicted_ids,
        known_class_count=known_class_count,
        class_counts=class_counts,
        accuracy_scale=accuracy_scale,
        empty_group_value=empty_metric_value,
    )
    n_restarts = max(1, int(eval_kmeans_restarts))
    restart_n_init = int(eval_restart_n_init) if eval_restart_n_init is not None else int(kmeans_n_init)
    if prediction_kind == "features" and n_restarts > 1:
        restart_metrics = [metrics]
        for r_idx in range(1, n_restarts):
            r_ids = fit_predict_kmeans(
                features,
                num_classes,
                seed=int(random_state) + r_idx,
                backend=kmeans_backend,
                n_init=restart_n_init,
                max_iter=kmeans_max_iter,
            )
            restart_metrics.append(
                clustering_metrics(
                    targets=targets,
                    predictions=r_ids,
                    known_class_count=known_class_count,
                    class_counts=class_counts,
                    accuracy_scale=accuracy_scale,
                    empty_group_value=empty_metric_value,
                )
            )
        metrics["km_multi_restarts"] = float(n_restarts)
        for mk, out_k in (
            ("all_acc", "all"),
            ("known_acc", "old"),
            ("novel_acc", "new"),
            ("k_many", "k_many"),
            ("k_med", "k_med"),
            ("k_few", "k_few"),
            ("u_many", "u_many"),
            ("u_med", "u_med"),
            ("u_few", "u_few"),
        ):
            vals = [float(rm[mk]) for rm in restart_metrics if rm.get(mk) is not None and float(rm[mk]) >= 0]
            if vals:
                metrics[f"km_multi_{out_k}_mean"] = round(float(np.mean(vals)), 2)
                metrics[f"km_multi_{out_k}_std"] = round(float(np.std(vals)), 2)
    if audit_split and prediction_kind == "features":
        audit("eval_end", audit_split, features, predicted_ids, metrics)
    if return_extras is not None:
        return_extras["predicted_ids"] = predicted_ids
        return_extras["targets"] = targets
        if collect_features and cl_feature_batches and ce_feature_batches:
            return_extras["cl_features"] = np.concatenate(cl_feature_batches, axis=0)
            return_extras["ce_features"] = np.concatenate(ce_feature_batches, axis=0)
            return_extras["sample_ids"] = np.concatenate(sample_id_batches, axis=0).reshape(-1)
        if "global" in diagnostic_batches:
            g_pred = np.concatenate(diagnostic_batches["global"])
            has_part = ("fused" in diagnostic_batches) and bool(part_argmax_batches)
            f_pred = np.concatenate(diagnostic_batches["fused"]) if has_part else g_pred
            p_pred = np.concatenate(part_argmax_batches) if has_part else None
            nov_m = targets >= known_class_count
            kn_m = ~nov_m
            nov_few_m = np.zeros_like(nov_m)
            if class_counts is not None:
                from prototail_gcd.schedules import _shot_buckets
                bks = _shot_buckets(np.asarray(class_counts, dtype=np.int64), known_class_count)
                nov_few_m = np.isin(targets, list(bks["u_few"]))
            return_extras["leak_stats"] = {
                "nov_to_kn_global_pct": round(100.0 * float(np.mean(g_pred[nov_m] < known_class_count)), 2) if nov_m.any() else 0.0,
                "nov_to_kn_part_pct": round(100.0 * float(np.mean(p_pred[nov_m] < known_class_count)), 2) if (p_pred is not None and nov_m.any()) else -1.0,
                "nov_to_kn_fused_pct": round(100.0 * float(np.mean(f_pred[nov_m] < known_class_count)), 2) if (has_part and nov_m.any()) else -1.0,
                "nov_few_to_kn_global_pct": round(100.0 * float(np.mean(g_pred[nov_few_m] < known_class_count)), 2) if nov_few_m.any() else 0.0,
                "kn_to_nov_global_pct": round(100.0 * float(np.mean(g_pred[kn_m] >= known_class_count)), 2) if kn_m.any() else 0.0,
                "active_nov_global": int(len(np.unique(g_pred[g_pred >= known_class_count]))),
                "active_nov_part": int(len(np.unique(p_pred[p_pred >= known_class_count]))) if p_pred is not None else 0,
            }
    for name, batches in diagnostic_batches.items():
        diagnostic_predictions = np.concatenate(batches)
        diagnostic_metrics = clustering_metrics(
            targets=targets,
            predictions=diagnostic_predictions,
            known_class_count=known_class_count,
            class_counts=class_counts,
            accuracy_scale=accuracy_scale,
            empty_group_value=empty_metric_value,
        )
        metrics.update(
            {
                f"{name}_{metric_name}": value
                for metric_name, value in diagnostic_metrics.items()
            }
        )
    for name, batches in diagnostic_feature_batches.items():
        diagnostic_features = np.concatenate(batches)
        if diagnostic_features.ndim != 2:
            raise ValueError(f"Diagnostic features must be 2-D: {name}")
        diagnostic_ids = fit_predict_kmeans(
            diagnostic_features,
            num_classes,
            seed=random_state,
            backend=kmeans_backend,
            n_init=kmeans_n_init,
            max_iter=kmeans_max_iter,
        )
        diagnostic_metrics = clustering_metrics(
            targets=targets,
            predictions=diagnostic_ids,
            known_class_count=known_class_count,
            class_counts=class_counts,
            accuracy_scale=accuracy_scale,
            empty_group_value=empty_metric_value,
        )
        metrics.update(
            {
                f"{name}_{metric_name}": value
                for metric_name, value in diagnostic_metrics.items()
            }
        )
        if n_restarts > 1:
            diag_restarts = [diagnostic_metrics]
            for r_idx in range(1, n_restarts):
                r_ids = fit_predict_kmeans(
                    diagnostic_features,
                    num_classes,
                    seed=int(random_state) + r_idx,
                    backend=kmeans_backend,
                    n_init=restart_n_init,
                    max_iter=kmeans_max_iter,
                )
                diag_restarts.append(
                    clustering_metrics(
                        targets=targets,
                        predictions=r_ids,
                        known_class_count=known_class_count,
                        class_counts=class_counts,
                        accuracy_scale=accuracy_scale,
                        empty_group_value=empty_metric_value,
                    )
                )
            for mk, out_k in (("all_acc", "all"), ("known_acc", "old"), ("novel_acc", "new"), ("u_few", "u_few")):
                vals = [float(rm[mk]) for rm in diag_restarts if rm.get(mk) is not None and float(rm[mk]) >= 0]
                if vals:
                    metrics[f"{name}_km_multi_{out_k}_mean"] = round(float(np.mean(vals)), 2)
                    metrics[f"{name}_km_multi_{out_k}_std"] = round(float(np.std(vals)), 2)
    return metrics


def _build_optimizers(
    model: Any,
    baseline: Any,
    baseline_config: Mapping[str, Any],
    optimization: Mapping[str, Any],
    method: Any | None = None,
    method_config: Mapping[str, Any] | None = None,
) -> dict[str, torch.optim.Optimizer]:
    optimizers = {
        name: torch.optim.SGD(
            parameter_groups,
            lr=float(optimization["learning_rate"]),
            momentum=float(optimization["momentum"]),
            weight_decay=float(optimization["weight_decay"]),
        )
        for name, parameter_groups in baseline.optimizer_groups(
            model,
            baseline_config,
        ).items()
    }
    if method is not None:
        method_groups = method.optimizer_groups(model)
        if not method_groups:
            raise ValueError("Enabled method returned no optimizer groups")
        method_config = method_config or {}
        for group_name, parameter_groups in method_groups.items():
            learning_rate = float(
                method_config.get(
                    "gate_learning_rate"
                    if group_name == "gate"
                    else "learning_rate",
                    0.01 if group_name == "gate" else 0.05,
                )
            )
            optimizers[f"{method.name}_{group_name}"] = torch.optim.SGD(
                parameter_groups,
                lr=learning_rate,
                momentum=float(optimization["momentum"]),
                weight_decay=float(optimization["weight_decay"]),
            )
    return optimizers


def apply_recipe(arguments: argparse.Namespace) -> dict[str, Any]:
    """Expand a named recipe into the underlying flags, in place.

    Returns a small dict describing what was applied, for the banner. Recipe
    names follow the spec's notation:

      r1 = BaCon, no momentum teacher
      r2 = r1 + global EMA teacher
      hw = r2 + head warmup with backbone LR scale 1.0
      m1 = r2 + LP-FT (backbone LR scale 0.2)
      m2 = m1 + gated ep0 distillation (the frozen cl005 config)
      c  = r1 + P0 + Temporal Assignment
      d  = c + Controlled Prototype Adaptation

    Explicit flags always win over a recipe default.
    """
    recipe = str(getattr(arguments, "recipe", "auto") or "auto").lower()
    if recipe == "auto":
        return {}

    def _set(name: str, value: Any) -> None:
        if getattr(arguments, name, None) in (None, False):
            setattr(arguments, name, value)

    if recipe in ("r1", "r2", "hw", "m1", "m2"):
        if recipe == "r1":
            _set("use_momentum_teacher", False)
        else:
            _set("use_momentum_teacher", True)
        if recipe == "hw":
            _set("v4_mode", "m1_lpft")
            _set("backbone_lr_scale", 1.0)
        elif recipe == "m1":
            _set("v4_mode", "m1_lpft")
            _set("backbone_lr_scale", 0.2)
        elif recipe == "m2":
            _set("v4_mode", "m2_gated")
            _set("backbone_lr_scale", 1.0)
            _set("ep0_distill_weight", 1.5)
            _set("ep0_distill_weight_cl", 0.05)
        return {"recipe": recipe}

    if recipe in ("c", "d"):
        _set("use_momentum_teacher", False)
        # `proto` and `recipe` both default to a non-None sentinel, so a recipe
        # is allowed to move them off that default.
        if str(getattr(arguments, "proto", "off") or "off").lower() == "off":
            arguments.proto = "p0"
        _set("proto_ta", True)
        if recipe == "d":
            _set("proto_ca", True)
        return {"recipe": recipe}

    raise ValueError(f"Unknown recipe {recipe!r}")


def resolve_method_activation(
    *,
    v4_active: bool,
    v3_spec: Any,
    proto_on: bool,
    use_parts: bool,
    enable_prototail_flag: bool,
    yaml_enabled: Any,
) -> tuple[bool, Any]:
    """Return (use_parts, method.enabled) for one run.

    v6 fix: with a v4 recipe (hw / m1 / m2) and ``--proto p0`` the old code
    left ``method.enabled`` at the YAML default (false), so the banner said
    ``proto=p0`` while ``ProtoTail Parts: DISABLED``. A v4 recipe now attaches
    the plugin exactly when ``--proto p0`` asks for it.
    """
    if v4_active:
        if proto_on:
            return True, True
        return False, False
    if v3_spec is not None:
        flag = bool(v3_spec.enable_prototail)
        return flag, flag
    if enable_prototail_flag or use_parts:
        return use_parts, True
    return use_parts, yaml_enabled


def main(allowed_baseline: str | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--splits-root", type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-name")
    parser.add_argument(
        "--enable-prototail",
        action="store_true",
        help="Enable ProtoTail even if method.enabled is false in the YAML",
    )
    parser.add_argument("--output-dir", type=Path, help="Override output directory")
    parser.add_argument("--epochs", type=int, help="Override epoch count")
    parser.add_argument("--batch-size", type=int, help="Override batch size")
    parser.add_argument("--lr", type=float, help="Override base learning rate")
    parser.add_argument("--seed", type=int, help="Override random seed")
    parser.add_argument("--eval-interval", type=int, help="Override evaluation epoch interval")
    parser.add_argument("--num-workers", type=int, help="Override dataloader num_workers")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="Enable/disable FP16 AMP")
    parser.add_argument("--imb-ratio", "--imb_ratio", dest="imb_ratio", type=int, help="Override imbalance ratio")
    parser.add_argument(
        "--split-tag",
        "--split_tag",
        dest="split_tag",
        type=str,
        default=None,
        help="Split protocol tag read from data.protocol.split_tag (e.g. 'ssb' for CUB-LT)",
    )
    parser.add_argument("--save-freq", "--save_freq", dest="save_freq", type=int, default=5, help="Frequency (epochs) to save model_last.pt (default: 5)")
    parser.add_argument("--dataset-name", "--dataset_name", dest="dataset_name", choices=["cub", "cub200", "cars", "car", "scars", "aircraft", "air", "fgvc_aircraft", "herbarium", "herbarium19", "herb19", "inat", "inat2018", "inaturalist", "inaturalist2018", "cifar100", "cifar-100", "cifar_100", "imagenet100", "imagenet-100", "imagenet_100"], default=None, help="Dataset name: cub, cars, aircraft, herbarium19, inat2018, cifar100, imagenet100")
    parser.add_argument(
        "--simgcd-eval-head",
        choices=["kmeans", "parametric"],
        default="kmeans",
        help="Evaluation head for SimGCD baseline: 'kmeans' (matches ProtoTail/BaCon track) or 'parametric' (logits argmax)",
    )
    parser.add_argument("--use-parts", "--use_parts", dest="use_parts", action="store_true", default=False, help="Enable ProtoTail parts")
    parser.add_argument("--ablate-adaptive-capacity", "--ablate_adaptive_capacity", dest="ablate_adaptive_capacity", action="store_true", default=False, help="Ablate adaptive capacity")
    parser.add_argument("--enable-pseudo-labeling", "--enable_pseudo_labeling", dest="enable_pseudo_labeling", action="store_true", default=False, help="Enable pseudo labeling")
    parser.add_argument("--enable-novel-pseudo", "--enable_novel_pseudo", dest="enable_novel_pseudo", action="store_true", default=False, help="Enable novel pseudo labeling")
    parser.add_argument("--pseudo-warmup-epochs", "--pseudo_warmup_epochs", dest="pseudo_warmup_epochs", type=int, default=None, help="Override pseudo labeling warmup epochs")
    parser.add_argument("--pseudo-confidence", "--pseudo_confidence", dest="pseudo_confidence", type=float, default=None, help="Override pseudo confidence threshold")
    parser.add_argument(
        "--kmeans-backend",
        choices=["sklearn_cpu", "faiss_gpu"],
        default="sklearn_cpu",
        help="KMeans backend for clustering eval and distribution estimation",
    )
    parser.add_argument(
        "--use-momentum-teacher",
        "--use_momentum_teacher",
        dest="use_momentum_teacher",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable GlobalEMATeacher with momentum 0.996",
    )
    parser.add_argument("--kmeans-n-init", type=int, default=10)
    parser.add_argument("--kmeans-max-iter", type=int, default=300)
    parser.add_argument(
        "--eval-feature-mode",
        choices=["original_parts_concat", "legacy_concat", "balanced_concat"],
        default="original_parts_concat",
        help="Feature mode for ProtoTail evaluation",
    )
    parser.add_argument(
        "--gate-warm-start-from-support",
        action="store_true",
        default=False,
        help="Init gates from estimated training supports at epoch 0",
    )
    parser.add_argument(
        "--no-gate-warm-start",
        action="store_true",
        default=False,
        help="Explicitly disable gate warm-start even in tail-aware configurations",
    )
    parser.add_argument(
        "--selector-end-epoch",
        type=int,
        default=None,
        help="Last epoch allowed to run D1/D2 promotion rounds (default 120)",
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
        help="Detach patch_tokens before LatentPartModule so part loss does not perturb contrastive_backbone",
    )
    parser.add_argument(
        "--eval-kmeans-restarts",
        type=int,
        default=None,
        help="Number of KMeans seeds to average per eval (default: 5 in v3 modes, 1 otherwise)",
    )
    parser.add_argument(
        "--consensus-restarts",
        type=int,
        default=None,
        help="Override number of independent SS-KMeans restarts for E3 consensus pseudo-labeling",
    )
    parser.add_argument(
        "--consensus-threshold",
        type=float,
        default=None,
        help="Override per-sample consensus agreement threshold for E3 (default 0.8)",
    )
    parser.add_argument(
        "--v4-mode",
        type=str,
        default=None,
        help="V4 Step-1 mode: m1_lpft | m2_full | m2_gated | b_bia",
    )
    parser.add_argument("--head-warmup-epochs", type=int, default=None, help="LP-FT warmup epochs freezing Block 11")
    parser.add_argument("--backbone-lr-scale", type=float, default=None, help="Backbone LR multiplier after LP-FT warmup")
    parser.add_argument("--backbone-ramp-epochs", type=int, default=None, help="Linear ramp epochs when unfreezing Block 11")
    parser.add_argument("--ep0-distill-weight", type=float, default=None, help="Weight for ep0 feature distillation (M2-full / M2-gated)")
    parser.add_argument("--ep0-distill-weight-cl", type=float, default=None, help="Optional separate ep0 distill weight for contrastive (cl) branch (defaults to --ep0-distill-weight)")
    parser.add_argument("--gate-sharpness", type=float, default=None, help="Sigmoid sharpness for M2-gated Known-distance gate")
    parser.add_argument("--gate-percentile", type=float, default=None, help="D_L cross-validated percentile for M2-gated tau_kn")
    parser.add_argument("--use-orth-proj", action="store_true", default=False, help="Project ep0 distillation onto P_orth(Q_0) (ablation)")
    parser.add_argument("--bia-weight", type=float, default=None, help="Weight for BIA nuclear-norm loss (ICLR 2026)")
    parser.add_argument(
        "--disable-tf32",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Disable Ampere TF32 matmul/cudnn so A6000 matches T4 numerics (auto-ON in v4 modes)",
    )
    parser.add_argument(
        "--rank-audit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Log real-time EffRank and E_in_KnSpan(Kn/Nov) at ep 1,2,5 and eval intervals (auto-ON in v4/v3 modes)",
    )
    parser.add_argument(
        "--recipe",
        choices=["auto", "r1", "r2", "hw", "m1", "m2", "c", "d"],
        default="auto",
        help=(
            "Named recipe from the spec. r1=BaCon(no teacher), r2=+teacher, hw=r2+head warmup "
            "bb_lr_scale=1.0, m1=r2+LP-FT(0.2), m2=M1+gated ep0 distill, c=r1+P0+TA, d=r1+P0+TA+CA"
        ),
    )
    parser.add_argument(
        "--proto",
        choices=["off", "p0"],
        default="off",
        help="Prototype plugin: 'p0' ports the original Prototype only (no L_cap, no D1/D2, no PromotionStore)",
    )
    parser.add_argument(
        "--proto-tail",
        action="store_true",
        default=False,
        help="Add tail-aware capacity regularization (L_cap) on top of --proto p0",
    )
    parser.add_argument(
        "--proto-ta",
        action="store_true",
        default=False,
        help="Enable Temporal Assignment Memory for the Prototype bank update",
    )
    parser.add_argument(
        "--proto-ta-rho",
        type=float,
        default=0.8,
        help="Momentum of the Temporal Assignment Memory (default: 0.8)",
    )
    parser.add_argument(
        "--proto-ca",
        action="store_true",
        default=False,
        help="Enable Controlled Prototype Adaptation (scale only the Prototype-induced backbone gradient)",
    )
    parser.add_argument("--proto-ca-warmup", type=int, default=5, help="CA: epochs with s(t)=0 (default: 5)")
    parser.add_argument("--proto-ca-ramp", type=int, default=3, help="CA: linear ramp epochs (default: 3)")
    parser.add_argument("--proto-ca-scale", type=float, default=0.2, help="CA: steady-state gradient scale (default: 0.2)")
    parser.add_argument(
        "--proto-read-only",
        action="store_true",
        default=False,
        help=(
            "Diagnostic: the Prototype branch trains on detached patch tokens and "
            "detached global logits, so no plugin gradient reaches the backbone "
            "or the classification head (requires --proto p0)"
        ),
    )
    parser.add_argument(
        "--paired-rng",
        action="store_true",
        default=False,
        help=(
            "Restore the RNG after attaching the plugin and reseed at the start "
            "of every epoch, so a host run and a plugin run draw the same batches"
        ),
    )
    # ---- v7 diagnostics (all OFF by default; see prototail_gcd/v7_diag.py)
    parser.add_argument("--proto-detach-logits", action="store_true", default=False,
                        help="v7 dlogit: fused CE sees detached global logits (no plugin CE into the head / CE branch)")
    parser.add_argument("--proto-detach-patch", action="store_true", default=False,
                        help="v7 dpatch: part module trains on detached patch tokens (no plugin gradient into the CL branch)")
    parser.add_argument("--proto-loss-start-epoch", type=int, default=None,
                        help="v7: plugin loss is zero BEFORE this epoch (1-based, as printed in logs)")
    parser.add_argument("--proto-loss-end-epoch", type=int, default=None,
                        help="v7: plugin loss is zero AFTER this epoch (1-based, inclusive last ON epoch)")
    parser.add_argument("--extra-ce-weight", type=float, default=0.0,
                        help="v7 xce control: add W * CE(view-1 global logits / 0.1) on ORIGINAL labeled samples (no plugin)")
    parser.add_argument("--prior-mode", choices=("estimated", "oracle", "oracle_sampling"), default="estimated",
                        help="v7: BaCon distribution prior. 'oracle' = true DATASET counts; 'oracle_sampling' = true BATCH composition under the 50/50 sampler (both DIAGNOSTIC only)")
    parser.add_argument("--save-epochs", type=str, default=None,
                        help="v7: comma list / ranges of 1-based epochs to save a small snapshot (non-trunk weights)")
    parser.add_argument("--grad-probe-epochs", type=str, default=None,
                        help="v7: comma list / ranges of 1-based epochs to log per-loss-term gradient anatomy")
    parser.add_argument(
        "--eval-du-km5-from",
        type=int,
        default=None,
        help="Run the 5-restart K-means on D_U at every evaluation from this epoch on (default: 50)",
    )
    parser.add_argument(
        "--summary-window-from",
        type=int,
        default=50,
        help="Lower bound of the evaluation-epoch window used for summary.json means (default: 50)",
    )
    parser.add_argument(
        "--dump-features",
        choices=["off", "final"],
        default="off",
        help="Save L2-normalized cl/ce features + labels at the final epoch (features_final.npz)",
    )
    parser.add_argument(
        "--eval-only-ep0",
        action="store_true",
        default=False,
        help="Build the model, skip training, evaluate once at epoch 0 (frozen backbone), write summary.json",
    )
    # ---- Pillar 1 + Pillar 2 (EB-Ward + HierarchicalEBProtoLoss)
    parser.add_argument("--enable-eb-plugin", action="store_true", default=False,
                        help="Enable Pillar 2 HierarchicalEBProtoLoss on CLS features")
    parser.add_argument("--eb-start-epoch", type=int, default=20,
                        help="0-based epoch index to start Pillar 2 refresh & loss (default: 20 -> ep 21)")
    parser.add_argument("--eb-refresh-freq", type=int, default=10,
                        help="Epochs between EB-Ward sub-prototype bank refreshes (default: 10)")
    parser.add_argument("--eb-overcluster-ratio", type=int, default=2,
                        help="Fine over-clustering multiplier r (M = r * C, default: 2)")
    parser.add_argument("--eb-kappa", type=float, default=1.5,
                        help="Smooth Empirical-Bayes Harmonic Ward scale kappa (default: 1.5)")
    parser.add_argument("--eb-temp", type=float, default=0.1,
                        help="Temperature for fine sub-prototype contrastive loss (default: 0.1)")
    parser.add_argument("--eb-w-subproto", type=float, default=0.35,
                        help="Weight for Core-Gated Sub-Prototype Compaction loss (default: 0.35)")
    parser.add_argument("--eb-w-repel", type=float, default=1.0,
                        help="Weight for Encroachment-Gated Known-Novel Repulsion loss (default: 1.0)")
    parser.add_argument("--eb-encroach-gamma", type=float, default=1.15,
                        help="Encroachment radius multiplier gamma * r_kn (default: 1.15)")
    parser.add_argument("--eb-fn-mask", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable EB-Ward Neutral Macro-Group False-Negative Masking (default: True)")
    parser.add_argument("--eb-eval-final", action=argparse.BooleanOptionalAction, default=None,
                        help="Run final Pillar 1 EB-Ward + 10-NN purity evaluation and dump .npz features")
    # ---- Pillar 2 v2 (Projection-Space EB-FNM + D_U-only EB-Prior)
    parser.add_argument("--enable-eb-v2", action="store_true", default=False,
                        help="Enable Pillar 2 v2 (Projection-Space EB-FNM and/or D_U-only EB-Prior)")
    parser.add_argument("--eb-v2-fnm", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable neutral EB-Ward False-Negative Masking in contrastive_head InfoNCE")
    parser.add_argument("--eb-v2-prior", action=argparse.BooleanOptionalAction, default=False,
                        help="Replace BaCon distribution_regularizer with D_U-only EB-Prior")
    parser.add_argument("--eb-v2-mode", choices=("cap_ward", "eb_ward", "ward"), default="cap_ward")
    parser.add_argument("--eb-v2-prior-power", type=float, default=0.75)
    parser.add_argument("--eb-v2-fnm-start", type=int, default=5,
                        help="0-based epoch index to start EB-FNM (default: 5 -> ep 6, after head warmup)")
    parser.add_argument("--eb-v2-refresh-freq", type=int, default=5,
                        help="Epochs between Pillar 2 v2 Semantic EB-Ward refreshes (default: 5)")
    arguments, _ = parser.parse_known_args()
    recipe_info = apply_recipe(arguments)

    config = load_experiment(arguments.config)
    if arguments.run_name:
        config["experiment"]["name"] = arguments.run_name
    baseline_name = config["baseline"]["name"]
    if allowed_baseline is not None and baseline_name != allowed_baseline:
        raise ValueError(
            f"This command supports baseline: {allowed_baseline}"
        )
    if arguments.data_root is not None:
        config["data"]["root"] = str(arguments.data_root)
    if arguments.splits_root is not None:
        config["data"]["splits_root"] = str(arguments.splits_root)
    if arguments.output_dir is not None:
        config["experiment"]["output_dir"] = str(arguments.output_dir)
    if arguments.seed is not None:
        config["experiment"]["seed"] = arguments.seed
    if arguments.epochs is not None:
        config["optimization"]["epochs"] = arguments.epochs
    if arguments.batch_size is not None:
        config["optimization"]["batch_size"] = arguments.batch_size
    if arguments.lr is not None:
        config["optimization"]["learning_rate"] = arguments.lr
    if arguments.num_workers is not None:
        config["optimization"]["num_workers"] = arguments.num_workers

    if arguments.imb_ratio is not None and "protocol" in config.get("data", {}):
        config["data"]["protocol"]["imbalance_ratio"] = arguments.imb_ratio
    if getattr(arguments, "split_tag", None):
        config["data"].setdefault("protocol", {})["split_tag"] = str(arguments.split_tag)

    from prototail_gcd.v3_fixes import (
        ClusterPseudoStore,
        resolve_v3_mode,
        run_consensus_cluster_pseudo_round,
        ss_kmeans_init_prototypes,
    )
    from prototail_gcd.v4_step1 import (
        LPFTController,
        PretrainedBlock11Anchor,
        compute_rank_and_subspace_audit,
        resolve_v4_mode,
    )
    v3_spec = resolve_v3_mode(getattr(arguments, "v3_mode", None))
    v4_spec = resolve_v4_mode(getattr(arguments, "v4_mode", None))
    if sum(x is not None for x in (v3_spec, v4_spec, getattr(arguments, "schedule", None))) > 1:
        raise ValueError("Cannot combine --v4-mode, --v3-mode, and --schedule simultaneously")

    use_parts = bool(arguments.use_parts)
    ablate_capacity = bool(arguments.ablate_adaptive_capacity)
    enable_pseudo = bool(arguments.enable_pseudo_labeling)
    enable_novel = bool(arguments.enable_novel_pseudo)
    proto_mode = str(getattr(arguments, "proto", "off") or "off").lower()
    proto_tail = bool(getattr(arguments, "proto_tail", False))
    if proto_mode not in ("off", "p0"):
        raise ValueError(f"Unsupported --proto {proto_mode!r}")
    proto_on = proto_mode == "p0"
    if proto_on:
        # Prototype composes with every v4 recipe (off / m1_lpft / m2_gated /
        # m2_full / b_bia). It never turns on D1/D2 or promoted-sample
        # supervision; those stay off unless the run is a +Tail ablation.
        use_parts = True
        ablate_capacity = not proto_tail
        enable_pseudo = False
        enable_novel = False

    method_config = config.get("method", {})
    if not isinstance(method_config, dict):
        raise ValueError("method configuration must be a mapping")
    if v4_spec is not None or v3_spec is not None:
        # --v4-mode only controls the BaCon recipe (LP-FT, ep0 distillation, BIA).
        # The Prototype plugin is orthogonal and can be layered on top.
        enable_pseudo = False
        enable_novel = False
    use_parts, method_config["enabled"] = resolve_method_activation(
        v4_active=v4_spec is not None,
        v3_spec=v3_spec,
        proto_on=proto_on,
        use_parts=use_parts,
        enable_prototail_flag=bool(arguments.enable_prototail),
        yaml_enabled=method_config.get("enabled", False),
    )
    method_enabled = method_config.get("enabled", False)
    if not isinstance(method_enabled, bool):
        raise ValueError("method.enabled must be a YAML boolean")
    if proto_on and method_enabled is not True:
        # Never again run a "P0" job whose plugin is silently not attached.
        raise RuntimeError(
            "--proto p0 was requested but the ProtoTail module would not be "
            "attached (method.enabled is false). Refusing to run."
        )
    proto_read_only = bool(getattr(arguments, "proto_read_only", False))
    paired_rng = bool(getattr(arguments, "paired_rng", False))
    if proto_read_only and not proto_on:
        raise ValueError("--proto-read-only requires --proto p0")
    if proto_read_only and bool(getattr(arguments, "proto_ca", False)):
        raise ValueError("--proto-read-only and --proto-ca cannot be combined")
    method_settings = method_config.get("config", {})
    if not isinstance(method_settings, dict):
        raise ValueError("method.config must be a mapping")
    from prototail_gcd.v7_diag import parse_epoch_list

    v7_detach_logits = bool(getattr(arguments, "proto_detach_logits", False))
    v7_detach_patch = bool(getattr(arguments, "proto_detach_patch", False))
    v7_loss_start = getattr(arguments, "proto_loss_start_epoch", None)
    v7_loss_end = getattr(arguments, "proto_loss_end_epoch", None)
    v7_extra_ce = float(getattr(arguments, "extra_ce_weight", 0.0) or 0.0)
    v7_prior_mode = str(getattr(arguments, "prior_mode", "estimated") or "estimated")
    v7_save_epochs = parse_epoch_list(getattr(arguments, "save_epochs", None))
    v7_probe_epochs = parse_epoch_list(getattr(arguments, "grad_probe_epochs", None))
    if (v7_detach_logits or v7_detach_patch or v7_loss_start is not None or v7_loss_end is not None) and not proto_on:
        raise ValueError("--proto-detach-logits/--proto-detach-patch/--proto-loss-*-epoch require --proto p0")
    if (v7_detach_logits or v7_detach_patch) and proto_read_only:
        raise ValueError("--proto-read-only already detaches both paths; do not combine with --proto-detach-*")
    if v7_extra_ce < 0.0:
        raise ValueError("--extra-ce-weight must be >= 0")
    if v7_extra_ce > 0.0 and proto_on:
        raise ValueError("--extra-ce-weight is the NO-plugin control for P0; do not combine with --proto p0")
    if v7_loss_start is not None and int(v7_loss_start) < 1:
        raise ValueError("--proto-loss-start-epoch is 1-based")
    if v7_loss_end is not None and int(v7_loss_end) < 1:
        raise ValueError("--proto-loss-end-epoch is 1-based")
    if v7_detach_logits:
        method_settings["proto_detach_logits"] = True
    if v7_detach_patch:
        method_settings["proto_detach_patch"] = True
    if v7_loss_start is not None:
        method_settings["proto_loss_start_epoch"] = int(v7_loss_start) - 1  # epoch index, inclusive
    if v7_loss_end is not None:
        method_settings["proto_loss_end_epoch"] = int(v7_loss_end)  # epoch index, exclusive
    if proto_mode == "p0":
        # Paper Section 3.3/3.5 + Appendix B values. Recorded explicitly so a
        # P0 run cannot silently inherit a different YAML value.
        method_settings.update(
            {
                "num_slots": 3,
                "attention_temperature": 0.07,
                "prototype_momentum": 0.99,
                "prototype_warmup_epochs": 30,
                "novel_prototype_end_epoch": 60,
                "pseudo_confidence": 0.7,
                "learning_rate": 0.05,
                "gate_learning_rate": 0.01,
                "part_loss_weight": 1.0,
                "part_weight": 0.5,
                "temperature": 0.1,
                "gate_bound_weight": 0.05,
                "capacity_regularization_weight": 0.05 if proto_tail else 0.0,
            }
        )
    if bool(getattr(arguments, "proto_ta", False)):
        # --proto-ta is meaningless without a prototype bank to stabilize.
        if str(getattr(arguments, "proto", "off")) != "p0":
            raise ValueError("--proto-ta requires --proto p0")
        method_settings["proto_ta"] = True
        method_settings["proto_ta_rho"] = float(arguments.proto_ta_rho)
    if bool(getattr(arguments, "proto_ca", False)):
        if str(getattr(arguments, "proto", "off")) != "p0":
            raise ValueError("--proto-ca requires --proto p0")
        method_settings["proto_ca"] = True
        method_settings["proto_ca_warmup"] = int(arguments.proto_ca_warmup)
        method_settings["proto_ca_ramp"] = int(arguments.proto_ca_ramp)
        method_settings["proto_ca_scale"] = float(arguments.proto_ca_scale)
    if proto_read_only:
        method_settings["proto_read_only"] = True
    if v3_spec is not None:
        method_settings["fixed_capacity_gates"] = bool(v3_spec.fixed_capacity_gates)
        method_settings["detach_part_backbone"] = bool(getattr(arguments, "detach_part_backbone", False))
        if v3_spec.fixed_capacity_gates:
            method_settings["capacity_regularization_weight"] = 0.0
            method_settings["gate_regularization_weight"] = 0.0
    if ablate_capacity:
        method_settings["capacity_regularization_weight"] = 0.0
    elif use_parts and not ablate_capacity and not (v3_spec is not None and v3_spec.fixed_capacity_gates):
        if float(method_settings.get("capacity_regularization_weight", 0.0)) == 0.0:
            method_settings["capacity_regularization_weight"] = 0.05
    if enable_pseudo:
        method_settings["enable_pseudo_labeling"] = True
    if enable_novel:
        method_settings["enable_novel_pseudo"] = True
    if arguments.pseudo_warmup_epochs is not None:
        method_settings["pseudo_warmup_epochs"] = arguments.pseudo_warmup_epochs
    if arguments.pseudo_confidence is not None:
        method_settings["pseudo_confidence"] = arguments.pseudo_confidence
    method = None
    if method_enabled:
        method_name = method_config.get("name")
        if method_name != "prototail":
            raise ValueError(
                f"Unknown method {method_name!r}; available methods: prototail"
            )

    seed = int(config["experiment"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    disable_tf32 = (
        bool(arguments.disable_tf32)
        if getattr(arguments, "disable_tf32", None) is not None
        else (v4_spec is not None)
    )
    if disable_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print("[NUMERICS] TF32 disabled (allow_tf32=False) for T4 <-> A6000 parity", flush=True)
    device = torch.device(
        arguments.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    dataset_name = arguments.dataset_name or config["data"].get("name", "cub")
    config["data"]["name"] = dataset_name
    if "protocol" not in config["data"]:
        config["data"]["protocol"] = {}

    if dataset_name in ("cub", "cub200"):
        config["data"]["protocol"]["known_class_count"] = 100
    elif dataset_name in ("cars", "stanford_cars", "scars", "car"):
        config["data"]["protocol"]["known_class_count"] = 98
    elif dataset_name in ("aircraft", "fgvc_aircraft", "air"):
        _st = str(config["data"]["protocol"].get("split_tag", "") or "").strip().lower()
        config["data"]["protocol"]["known_class_count"] = 50 if _st == "ssb" else 80
    elif dataset_name in ("herbarium19", "herb19", "herbarium"):
        config["data"]["protocol"]["known_class_count"] = 341
    elif dataset_name in ("inat2018", "inat", "inaturalist", "inaturalist2018"):
        config["data"]["protocol"]["known_class_count"] = 4071
    elif dataset_name in ("cifar100", "cifar-100", "cifar_100"):
        config["data"]["protocol"]["known_class_count"] = 80
    elif dataset_name in ("cifar10", "cifar-10", "cifar_10"):
        config["data"]["protocol"]["known_class_count"] = 5
    elif dataset_name in ("imagenet100", "imagenet-100", "imagenet"):
        config["data"]["protocol"]["known_class_count"] = 50

    if arguments.imb_ratio is not None:
        config["data"]["protocol"]["imbalance_ratio"] = int(arguments.imb_ratio)
    else:
        config["data"]["protocol"].setdefault("imbalance_ratio", 20)

    from prototail_gcd.data import get_dataset_adapter
    dataset = get_dataset_adapter(dataset_name).build(config)

    baseline = build_baseline(baseline_name)
    if baseline_name == "simgcd" and hasattr(baseline, "eval_head"):
        baseline.eval_head = str(arguments.simgcd_eval_head or "kmeans")
    baseline_config = config["baseline"]["resolved"]
    if enable_pseudo:
        baseline_config["enable_pseudo_labeling"] = True
    if enable_novel:
        baseline_config["enable_novel_pseudo"] = True
    if arguments.pseudo_warmup_epochs is not None:
        baseline_config["pseudo_warmup_epochs"] = arguments.pseudo_warmup_epochs
    if arguments.pseudo_confidence is not None:
        baseline_config["pseudo_confidence"] = arguments.pseudo_confidence

    v4_head_warm = 0
    v4_bb_lr_scale = 1.0
    v4_bb_ramp = 1
    v4_distill_w = 0.0
    v4_distill_w_cl = 0.0
    v4_gate_sharp = 12.0
    v4_gate_pct = 25.0
    v4_use_orth = False
    v4_bia_w = 0.0
    if v4_spec is not None:
        v4_head_warm = int(arguments.head_warmup_epochs) if arguments.head_warmup_epochs is not None else int(v4_spec.head_warmup_epochs)
        v4_bb_lr_scale = float(arguments.backbone_lr_scale) if arguments.backbone_lr_scale is not None else float(v4_spec.backbone_lr_scale)
        v4_bb_ramp = int(arguments.backbone_ramp_epochs) if arguments.backbone_ramp_epochs is not None else int(v4_spec.backbone_ramp_epochs)
        v4_distill_w = float(arguments.ep0_distill_weight) if arguments.ep0_distill_weight is not None else float(v4_spec.ep0_distill_weight)
        v4_distill_w_cl = float(arguments.ep0_distill_weight_cl) if arguments.ep0_distill_weight_cl is not None else v4_distill_w
        v4_gate_sharp = float(arguments.gate_sharpness) if arguments.gate_sharpness is not None else float(v4_spec.gate_sharpness)
        v4_gate_pct = float(arguments.gate_percentile) if arguments.gate_percentile is not None else float(v4_spec.gate_percentile)
        v4_use_orth = bool(arguments.use_orth_proj or v4_spec.use_orth_proj)
        v4_bia_w = float(arguments.bia_weight) if arguments.bia_weight is not None else float(v4_spec.bia_weight)
        if v4_head_warm > 0 or abs(v4_bb_lr_scale - 1.0) > 1e-6:
            baseline_config["v4_split_backbone_head"] = True

    model = baseline.build_model(
        config["model"],
        baseline_config,
        dataset.num_classes,
    )
    if method_enabled:
        missing_capabilities = (
            ProtoTailPlugin.required_capabilities - baseline.capabilities
        )
        if missing_capabilities:
            missing = ", ".join(sorted(missing_capabilities))
            raise ValueError(
                f"Baseline {baseline_name!r} lacks ProtoTail capabilities: "
                f"{missing}"
            )
        if paired_rng:
            # Plugin parameter init (orthogonal queries/bank) draws from the
            # global RNG; restore it so the run samples like its host.
            _rng_cpu = torch.get_rng_state()
            _rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            _rng_np = np.random.get_state()
        method = ProtoTailPlugin()
        method.attach(
            model,
            method_settings,
            dataset.num_classes,
            backbone_spec(str(config["model"]["backbone"]))["feature_dim"],
        )
        if paired_rng:
            torch.set_rng_state(_rng_cpu)
            if _rng_cuda is not None:
                torch.cuda.set_rng_state_all(_rng_cuda)
            np.random.set_state(_rng_np)
            print("[PAIRED RNG] RNG restored after ProtoTail attach", flush=True)
    model = model.to(device)
    rank_audit_enabled = (
        bool(arguments.rank_audit)
        if getattr(arguments, "rank_audit", None) is not None
        else (v4_spec is not None or v3_spec is not None)
    )
    v4_ep0_anchor = None
    needs_ep0_anchor = (
        (baseline_name == "bacon" and rank_audit_enabled)
        or (v4_spec is not None and v4_spec.ep0_distill_mode in ("full", "gated"))
    )
    if needs_ep0_anchor:
        anchor_backbone = getattr(
            model,
            "classification_backbone",
            getattr(model, "contrastive_backbone", getattr(model, "backbone", None)),
        )
        v4_ep0_anchor = PretrainedBlock11Anchor(
            anchor_backbone,
            finetune_from_block=int(model.finetune_from_block),
        ).to(device)
        if v4_spec is not None and (v4_spec.ep0_distill_mode == "gated" or v4_use_orth):
            dist_loader_init = dataset.evaluation_loaders.get("distribution")
            if dist_loader_init is None:
                raise RuntimeError("m2_gated requires distribution_loader to calibrate D_L gate")
            v4_ep0_anchor.calibrate_from_labeled(
                model,
                dist_loader_init,
                device,
                n_known=len(dataset.known_class_ids),
                gate_percentile=v4_gate_pct,
                use_fp16=bool(arguments.fp16 and device.type == "cuda"),
            )
    optimization = config["optimization"]
    optimizers = _build_optimizers(
        model,
        baseline,
        baseline_config,
        optimization,
        method=method,
        method_config=method_settings,
    )
    epoch_count = int(optimization["epochs"])
    schedulers = {
        name: torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epoch_count,
            eta_min=(
                float(
                    method_settings.get(
                        "gate_learning_rate"
                        if name == "prototail_gate"
                        else "learning_rate",
                        0.01 if name == "prototail_gate" else 0.05,
                    )
                    if name.startswith("prototail_")
                    else optimization["learning_rate"]
                )
                * float(optimization["scheduler_min_lr_ratio"])
            ),
        )
        for name, optimizer in optimizers.items()
    }
    context = dict(
        baseline.create_training_context(
            baseline_config,
            num_views=int(optimization["num_views"]),
            total_epochs=epoch_count,
        )
    )
    if "distribution_estimator" in baseline.capabilities or "distribution" in dataset.evaluation_loaders:
        context["distribution_loader"] = dataset.evaluation_loaders.get("distribution")
    context["num_classes"] = dataset.num_classes
    context["num_known_classes"] = len(dataset.known_class_ids)
    if hasattr(dataset, "class_counts") and dataset.class_counts is not None:
        context["class_counts"] = dataset.class_counts
        context["class_frequencies"] = torch.as_tensor(
            dataset.class_counts, dtype=torch.float32, device=device
        )
    context["total_epochs"] = epoch_count
    context["use_logit_adjust"] = bool(
        baseline_config.get("use_logit_adjust", False)
    )
    context["enable_pseudo_labeling"] = bool(
        baseline_config.get("enable_pseudo_labeling", False)
    )
    context["enable_novel_pseudo"] = bool(
        baseline_config.get("enable_novel_pseudo", False)
    )
    # --paired-rng: TrainingEngine reseeds from this value at the start of
    # every epoch, so a host run and a plugin run draw the same batches.
    context["paired_rng_seed"] = int(seed) if paired_rng else None
    # v7 diagnostics
    context["extra_ce_weight"] = v7_extra_ce
    context["prior_mode"] = v7_prior_mode
    context["grad_probe_epochs"] = v7_probe_epochs
    context["kmeans_backend"] = arguments.kmeans_backend
    context["kmeans_n_init"] = arguments.kmeans_n_init
    context["kmeans_max_iter"] = arguments.kmeans_max_iter
    context["known_frequency_mapping"] = arguments.known_frequency_mapping

    enable_eb_plugin = bool(getattr(arguments, "enable_eb_plugin", False))
    eb_start_epoch = int(getattr(arguments, "eb_start_epoch", 20))
    eb_refresh_freq = max(1, int(getattr(arguments, "eb_refresh_freq", 10)))
    eb_overcluster_ratio = int(getattr(arguments, "eb_overcluster_ratio", 2))
    eb_kappa = float(getattr(arguments, "eb_kappa", 1.5))
    eb_temp = float(getattr(arguments, "eb_temp", 0.1))
    eb_w_subproto = float(getattr(arguments, "eb_w_subproto", 0.35))
    eb_w_repel = float(getattr(arguments, "eb_w_repel", 1.0))
    eb_encroach_gamma = float(getattr(arguments, "eb_encroach_gamma", 1.15))
    eb_fn_mask = bool(getattr(arguments, "eb_fn_mask", True))
    enable_eb_v2 = bool(getattr(arguments, "enable_eb_v2", False))
    eb_v2_fnm = bool(getattr(arguments, "eb_v2_fnm", True))
    eb_v2_prior = bool(getattr(arguments, "eb_v2_prior", False))
    eb_v2_mode = str(getattr(arguments, "eb_v2_mode", "cap_ward"))
    eb_v2_prior_power = float(getattr(arguments, "eb_v2_prior_power", 0.75))
    eb_v2_fnm_start = int(getattr(arguments, "eb_v2_fnm_start", 5))
    eb_v2_refresh_freq = max(1, int(getattr(arguments, "eb_v2_refresh_freq", 5)))
    eb_eval_final_arg = getattr(arguments, "eb_eval_final", None)
    eb_eval_final = bool(eb_eval_final_arg) if eb_eval_final_arg is not None else (enable_eb_plugin or enable_eb_v2)
    eb_plugin = None
    if enable_eb_v2:
        context["eb_v2_use_fnm"] = eb_v2_fnm
        context["eb_v2_use_prior"] = eb_v2_prior
        context["eb_v2_prior_power"] = eb_v2_prior_power
        context["eb_v2_fnm_start"] = eb_v2_fnm_start
        print("=" * 68)
        print(
            f"[EB-WARD PILLAR 2 v2 ACTIVE] mode={eb_v2_mode} | "
            f"fnm={'ON' if eb_v2_fnm else 'OFF'} (start_ep={eb_v2_fnm_start + 1}) | "
            f"du_prior={'ON' if eb_v2_prior else 'OFF'} (power={eb_v2_prior_power:.2f}) | "
            f"refresh_every={eb_v2_refresh_freq}"
        )
        print("=" * 68, flush=True)
    if enable_eb_plugin:
        from prototail_gcd.methods.ebward import HierarchicalEBProtoLoss

        eb_plugin = HierarchicalEBProtoLoss(
            num_classes=dataset.num_classes,
            overcluster_ratio=eb_overcluster_ratio,
            temp=eb_temp,
            w_subproto=eb_w_subproto,
            w_repel=eb_w_repel,
            encroach_gamma=eb_encroach_gamma,
            use_fn_mask=eb_fn_mask,
            merge_mode="eb_ward",
            kappa=eb_kappa,
            n_init_fine=2,
        ).to(device)
        context["eb_plugin"] = eb_plugin
        context["eb_start_epoch"] = eb_start_epoch
        print("=" * 68)
        print(
            f"[EB-WARD PILLAR 2 ACTIVE] start_ep={eb_start_epoch + 1} refresh_every={eb_refresh_freq} "
            f"| r={eb_overcluster_ratio} kappa={eb_kappa:.2f} temp={eb_temp:.2f}"
        )
        print(
            f"  w_subproto={eb_w_subproto:.2f} | fn_mask={eb_fn_mask} | "
            f"w_repel={eb_w_repel:.2f} (encroach_gamma={eb_encroach_gamma:.2f})"
        )
        print("=" * 68, flush=True)
    if v3_spec is not None:
        context["v3_spec"] = v3_spec
        context["baseline_student_temp"] = float(baseline_config.get("student_temp", 0.1))
        context["baseline_supervised_weight"] = float(baseline_config.get("supervised_weight", 0.35))
        context["baseline_distribution_loss_weight"] = float(baseline_config.get("distribution_loss_weight", 1.0))
        context["baseline_distribution_power"] = float(baseline_config.get("distribution_power", 1.1))
    if v4_spec is not None:
        context["v4_spec"] = v4_spec
        context["v4_head_warmup_epochs"] = v4_head_warm
        context["v4_backbone_lr_scale"] = v4_bb_lr_scale
        context["v4_backbone_ramp_epochs"] = v4_bb_ramp
        context["v4_ep0_distill_weight"] = v4_distill_w
        context["v4_ep0_distill_weight_cl"] = v4_distill_w_cl
        context["v4_gate_sharpness"] = v4_gate_sharp
        context["v4_gate_percentile"] = v4_gate_pct
        context["v4_use_orth_proj"] = v4_use_orth
        context["v4_bia_weight"] = v4_bia_w
        if v4_ep0_anchor is not None:
            context["v4_ep0_anchor"] = v4_ep0_anchor
        if v4_head_warm > 0 or abs(v4_bb_lr_scale - 1.0) > 1e-6:
            context["v4_lpft_controller"] = LPFTController(
                optimizers,
                head_warmup_epochs=v4_head_warm,
                backbone_lr_scale=v4_bb_lr_scale,
                backbone_ramp_epochs=v4_bb_ramp,
                total_epochs=epoch_count,
                min_lr_ratio=float(optimization["scheduler_min_lr_ratio"]),
            )
    # Auto-enable gate warm-start for tail-aware configurations (Prototype_Tailaware, Full)
    is_tailaware = method_enabled and not ablate_capacity and not (v3_spec is not None and v3_spec.fixed_capacity_gates)
    auto_warm_start = is_tailaware and not getattr(arguments, "no_gate_warm_start", False)
    context["gate_warm_start_from_support"] = bool(
        (arguments.gate_warm_start_from_support or auto_warm_start)
        and not (v3_spec is not None and v3_spec.fixed_capacity_gates)
    )
    if arguments.eval_feature_mode is not None:
        method_settings["eval_feature_mode"] = arguments.eval_feature_mode

    # Determine explicit ablation configuration name
    if not method_enabled and not enable_pseudo:
        detected_config = "Base"
    elif not method_enabled and enable_pseudo:
        detected_config = "Pseudo"
    elif method_enabled and ablate_capacity and not enable_pseudo:
        detected_config = "Prototype"
    elif method_enabled and not ablate_capacity and not enable_pseudo:
        detected_config = "Prototype_Tailaware"
    elif method_enabled and ablate_capacity and enable_pseudo:
        detected_config = "Full_wo_Tail"
    elif method_enabled and not ablate_capacity and enable_pseudo:
        detected_config = "Full"
    else:
        detected_config = "Custom"

    # Teacher init must precede the banner below ([7] line reads `teacher`).
    known_class_count_teacher = len(dataset.known_class_ids)
    # GlobalEMATeacher (m0=0.996) destroys the SimGCD backbone: SimGCD shares
    # one backbone for representation and logits, so a teacher that barely
    # moves during the first epochs (2768 samples / batch 128 ≈ 21 steps per
    # epoch) anchors the DistillLoss to a near-random target — gk All dropped
    # 57.8→~44 across every Full run with the teacher on. BaCon survives
    # because it keeps a separate classification_backbone. Default: OFF for
    # simgcd, ON for bacon. Explicit --use-momentum-teacher/--no-... wins.
    teacher_default = baseline_name != "simgcd"
    use_teacher = (
        arguments.use_momentum_teacher is True
        or (
            arguments.use_momentum_teacher is None
            and bool(
                baseline_config.get("use_momentum_teacher", False)
                or ((v3_spec is not None or v4_spec is not None) and teacher_default)
                or (detected_config.startswith("Full") and teacher_default)
            )
        )
    )
    teacher = None
    if use_teacher:
        from prototail_gcd.training.momentum_teacher import GlobalEMATeacher
        if baseline_name == "simgcd":
            teacher = GlobalEMATeacher(model.backbone, model.projector, m0=0.996).to(device)
        elif baseline_name == "bacon":
            teacher = GlobalEMATeacher(model.classification_backbone, model.classification_head, m0=0.996).to(device)
        print(f"[TEACHER] GlobalEMATeacher initialized (m0=0.996, device={device})", flush=True)

    print("\n" + "=" * 68)
    print("           PROTOTAIL GCD TRAINING CONFIGURATION")
    print("=" * 68)
    print(f"Run Name:                 {config['experiment']['name']}")
    print(f"Ablation Setting:         {detected_config}")
    print(f"Baseline Architecture:    {baseline_name.upper()}")
    if recipe_info.get("recipe"):
        print(f"Recipe:                   {recipe_info['recipe']}")
    print(
        f"Composition:              "
        f"v4_mode={v4_spec.name if v4_spec is not None else 'off'} | "
        f"proto={proto_mode} | proto_tail={'on' if proto_tail else 'off'} | "
        f"TA={'on' if method_settings.get('proto_ta') else 'off'} | "
        f"CA={'on' if method_settings.get('proto_ca') else 'off'} | "
        f"teacher={'on' if use_teacher else 'off'}"
    )
    print(f"Dataset / Split:          {dataset_name} (imb_ratio={config['data']['protocol'].get('imbalance_ratio', 'N/A')}, known={len(dataset.known_class_ids)}, total={dataset.num_classes})")
    print(f"Total Epochs / Workers:   {epoch_count} epochs / {optimization.get('num_workers', 2)} workers")
    print(f"Ablation Component Verification:")
    print(f"  [1] Baseline Objectives:  ACTIVE")
    print(f"  [2] ProtoTail Parts:      {'ACTIVE (attached)' if method_enabled else 'DISABLED'}")
    tail_status = 'ACTIVE (capacity_weight=0.05, warm_start=ON)' if (method_enabled and not ablate_capacity and context['gate_warm_start_from_support']) else ('ACTIVE (capacity_weight=0.05, warm_start=OFF)' if (method_enabled and not ablate_capacity) else 'DISABLED (weight=0.0)')
    print(f"  [3] Adaptive Tail-aware:  {tail_status}")
    print(f"  [4] Evaluation KMeans:    {arguments.kmeans_backend.upper()} (n_init={arguments.kmeans_n_init}, max_iter={arguments.kmeans_max_iter})")
    print(f"  [5] Pseudo-Labeling (D1): {'ACTIVE (known classes)' if enable_pseudo else 'DISABLED'}")
    print(f"  [6] Pseudo-Labeling (D2): {'ACTIVE (novel classes)' if (enable_pseudo and enable_novel) else 'DISABLED'}")
    print(f"  [7] Momentum Teacher:     {'ACTIVE (m0=0.996)' if teacher is not None else 'DISABLED'}")
    if proto_mode == "p0":
        print("=" * 68)
        print(
            f"[PROTO MODE] p0: original Prototype only | L_cap={'ON' if proto_tail else 'OFF'} | "
            f"D1/D2=OFF | PromotionStore=OFF | promoted-sample supervision=OFF"
        )
        print(
            f"  slots={method_settings['num_slots']} tau_attn={method_settings['attention_temperature']} "
            f"proto_m0={method_settings['prototype_momentum']} proto_start=ep{method_settings['prototype_warmup_epochs']} "
            f"novel_window=ep{method_settings['prototype_warmup_epochs']}-{method_settings['novel_prototype_end_epoch']} "
            f"conf={method_settings['pseudo_confidence']} slot_lr={method_settings['learning_rate']} "
            f"gate_lr={method_settings['gate_learning_rate']} fused_w={method_settings['part_loss_weight']} "
            f"part_w={method_settings['part_weight']} temp={method_settings['temperature']} "
            f"gate_reg={method_settings['gate_bound_weight']} "
            f"TA={'ON rho=%s' % method_settings.get('proto_ta_rho') if method_settings.get('proto_ta') else 'OFF'} "
            f"CA={'ON s=%s warmup=%s ramp=%s' % (method_settings.get('proto_ca_scale'), method_settings.get('proto_ca_warmup'), method_settings.get('proto_ca_ramp')) if method_settings.get('proto_ca') else 'OFF'} "
            f"READ_ONLY={'ON (no plugin gradient into backbone/global head)' if method_settings.get('proto_read_only') else 'OFF'}"
        )
    print(f"[PAIRED RNG] {'ON (reseed every epoch, seed=%d)' % seed if paired_rng else 'OFF'}")
    print(
        "[V7 DIAG] "
        f"dlogit={'ON' if v7_detach_logits else 'OFF'} dpatch={'ON' if v7_detach_patch else 'OFF'} "
        f"loss_window=[{v7_loss_start if v7_loss_start is not None else 1}, "
        f"{v7_loss_end if v7_loss_end is not None else 'end'}] "
        f"extra_ce={v7_extra_ce:g} prior={v7_prior_mode} "
        f"snapshots={list(v7_save_epochs) or 'OFF'} grad_probe={list(v7_probe_epochs) or 'OFF'}",
        flush=True,
    )
    print("=" * 68 + "\n")

    from prototail_gcd.pseudo import PromotionStore, PaperDualSelector
    # Paper D1/D2 selection applies only to method-enabled configurations
    # (Full / Full_wo_Tail). The standalone "Pseudo" ablation keeps the
    # original inline pseudo-CE unchanged so the comparison stays clean.
    promotion_store = PromotionStore(dataset.num_classes, known_class_count_teacher)
    # Late-run promotions degrade accuracy (2026-11-12 wave: bacon peaked
    # ep15-55 then lost 2.7-5.0 pts; late D1 promotions inject noisy labels
    # too close to the final eval to be consolidated). Default schedule ends
    # promotions at epoch 120; the tail epochs train on what was accepted.
    from prototail_gcd.schedules import (
        JointOTAssigner,
        ScheduleAuditor,
        init_known_prototypes,
        resolve_schedule,
        sync_novel_prototypes_from_store,
    )
    schedule_spec = resolve_schedule(getattr(arguments, "schedule", None))
    ot_assigner = None
    cluster_store = None
    selector_end_epoch = int(arguments.selector_end_epoch) if arguments.selector_end_epoch is not None else 120
    if v4_spec is not None:
        selector = None
        print("=" * 68)
        print(f"[V4 STEP-1 MODE ACTIVE] {v4_spec.name}: {v4_spec.description}")
        print(
            f"  LP-FT: head_warmup={v4_head_warm} ep | bb_lr_scale={v4_bb_lr_scale} | ramp={v4_bb_ramp} ep"
        )
        print(
            f"  ep0_distill: mode={v4_spec.ep0_distill_mode} w_ce={v4_distill_w} w_cl={v4_distill_w_cl} orth={v4_use_orth} "
            f"(sharp={v4_gate_sharp}, p={v4_gate_pct}) | BIA w={v4_bia_w}"
        )
        print("=" * 68, flush=True)
    elif v3_spec is not None:
        selector = None
        cons_restarts = (
            int(arguments.consensus_restarts)
            if arguments.consensus_restarts is not None
            else int(v3_spec.consensus_restarts)
        )
        cons_threshold = (
            float(arguments.consensus_threshold)
            if arguments.consensus_threshold is not None
            else float(v3_spec.consensus_threshold)
        )
        if v3_spec.cluster_pseudo_enabled:
            cluster_store = ClusterPseudoStore(dataset.num_classes, known_class_count_teacher)
            context["promotion_store"] = cluster_store
        print("=" * 68)
        print(f"[V3 MODE ACTIVE] {v3_spec.name}: {v3_spec.description}")
        print(
            f"  parts={v3_spec.enable_prototail} | part_unlab_distill={v3_spec.use_part_unlabeled_distill} | "
            f"ss_kmeans_init={v3_spec.ss_kmeans_init_epoch} refresh={v3_spec.ss_kmeans_refresh_epoch} | "
            f"fixed_gates={v3_spec.fixed_capacity_gates} | detach_bb={bool(getattr(arguments, 'detach_part_backbone', False))}"
        )
        print(
            f"  cluster_pseudo={v3_spec.cluster_pseudo_enabled} epochs={tuple(e + 1 for e in v3_spec.cluster_pseudo_epochs)} "
            f"(R={cons_restarts}, thr={cons_threshold:.2f}) | inline_pseudo={v3_spec.inline_pseudo_mode}"
        )
        print("=" * 68, flush=True)
    elif schedule_spec is not None:
        context["schedule_spec"] = schedule_spec
        print("=" * 68)
        print(f"[SCHEDULE ACTIVE] {schedule_spec.name}: {schedule_spec.description}")
        print(
            f"  proto_known_ep0={schedule_spec.proto_known_init_ep0} (refresh_ep={schedule_spec.proto_known_refresh_epoch}) | "
            f"proto_novel={schedule_spec.proto_novel_mode} | inline={schedule_spec.inline_pseudo_mode}"
        )
        print(
            f"  D1={schedule_spec.d1_mode} epochs={tuple(e + 1 for e in schedule_spec.d1_epochs)} | "
            f"D2={schedule_spec.d2_mode} epochs={tuple(e + 1 for e in schedule_spec.d2_epochs)}"
        )
        print("=" * 68, flush=True)
        if schedule_spec.inline_pseudo_mode == "joint_ot":
            ot_assigner = JointOTAssigner(
                n_known=known_class_count_teacher,
                n_classes=dataset.num_classes,
                device=device,
            )
            context["ot_assigner"] = ot_assigner
            selector = None
        else:
            selector = PaperDualSelector(
                n_known=known_class_count_teacher,
                n_classes=dataset.num_classes,
                seed=seed,
                known_epochs=schedule_spec.d1_epochs,
                novel_epochs=schedule_spec.d2_epochs,
                allow_small_novel_clusters=(schedule_spec.d2_mode == "relaxed"),
                allow_custom_schedule=True,
                guarded_d1=schedule_spec.d1_mode in ("late_guarded", "interleaved_guarded"),
                d1_min_confidence=schedule_spec.d1_min_confidence,
                d1_labeled_ratio_cap=schedule_spec.d1_labeled_ratio_cap,
            )
            context["promotion_store"] = promotion_store
    else:
        selector = PaperDualSelector(
            n_known=known_class_count_teacher,
            n_classes=dataset.num_classes,
            seed=seed,
            known_epochs=tuple(e for e in range(30, 200, 10) if e <= selector_end_epoch),
        )
        if not method_enabled or proto_mode == "p0":
            # --proto p0 is a self-contained plugin: no D1/D2 promotion and no
            # PromotionStore, so nothing writes pseudo-labels into the batch.
            selector = None
        else:
            context["promotion_store"] = promotion_store

    engine = TrainingEngine(
        model=model,
        baseline=baseline,
        optimizers=optimizers,
        baseline_config=baseline_config,
        method=method,
        method_config=method_settings,
        context=context,
        schedulers=schedulers,
        use_fp16=bool(arguments.fp16 and device.type == "cuda"),
        teacher=teacher,
    )

    output_directory = Path(config["experiment"]["output_dir"])
    output_directory.mkdir(parents=True, exist_ok=True)
    experiment_name = str(config["experiment"]["name"])
    checkpoint_path = output_directory / f"{experiment_name}.pt"
    best_checkpoint_path = output_directory / f"{experiment_name}.best.pt"
    best_unl_checkpoint_path = output_directory / f"{experiment_name}.best_unl.pt"
    metrics_path = output_directory / f"{experiment_name}.metrics.jsonl"
    config_path = output_directory / f"{experiment_name}.config.yaml"
    with config_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)

    best_test_acc = -1.0
    best_test_epoch = -1
    best_test_metrics: dict[str, Any] = {}
    best_unl_acc = -1.0
    best_unl_epoch = -1
    best_unl_metrics: dict[str, Any] = {}
    final_test_metrics: dict[str, Any] = {}
    final_unl_metrics: dict[str, Any] = {}
    known_class_count = len(dataset.known_class_ids)
    eval_interval = (
        arguments.eval_interval
        if arguments.eval_interval is not None
        else int(config["evaluation"]["interval"])
    )
    metric_class_counts = dataset.class_counts
    accuracy_scale = 100.0
    empty_metric_val = -1.0
    use_fp16_flag = bool(arguments.fp16 and device.type == "cuda")
    schedule_auditor = None
    if (method is not None or v3_spec is not None or v4_spec is not None) and "distribution" in dataset.evaluation_loaders:
        schedule_auditor = ScheduleAuditor(
            output_dir=output_directory,
            experiment_name=experiment_name,
            schedule_name=(
                v4_spec.name
                if v4_spec is not None
                else (
                    v3_spec.name
                    if v3_spec is not None
                    else (schedule_spec.name if schedule_spec is not None else "legacy")
                )
            ),
            dataset=dataset,
            model=model,
            n_known=known_class_count,
            n_classes=dataset.num_classes,
        )
        engine.context["schedule_auditor"] = schedule_auditor

    eval_kmeans_restarts = (
        int(arguments.eval_kmeans_restarts)
        if getattr(arguments, "eval_kmeans_restarts", None) is not None
        else (
            int(v4_spec.eval_kmeans_restarts)
            if v4_spec is not None
            else (
                int(v3_spec.eval_kmeans_restarts)
                if v3_spec is not None
                # Spec ground rule 4: KM-5 is the primary estimator everywhere.
                # Recipes that do not set a --v4/--v3 mode (r1, r2, c, d) used
                # to fall back to a single KMeans, which silently produced a
                # summary.json with no window_means at all.
                else 5
            )
        )
    )
    v3_ref_novel_centroids: torch.Tensor | None = None
    v3_consensus_history: list[dict[str, Any]] = []
    eval_du_km5_from = arguments.eval_du_km5_from
    dump_features = str(arguments.dump_features or "off") == "final"
    # Window bookkeeping for summary.json: every evaluation record at
    # epoch >= window_from, plus the final epoch regardless of interval.
    window_from = int(arguments.summary_window_from)
    window_records: list[dict[str, Any]] = []
    final_extras: dict[str, Any] = {}

    audit("setup", output_directory, experiment_name, dataset, model, config, arguments, optimizers, teacher)

    if bool(getattr(arguments, "eval_only_ep0", False)):
        # Frozen-backbone reference point. Used by offline M3 analysis and by
        # the CUB-LT / ImageNet-100-LT ep0 rows; no training, no checkpoint
        # selection, no reported "best" number.
        ep0_extras: dict[str, Any] = {}
        ep0_test = evaluate(
            model,
            dataset.evaluation_loaders["test"],
            baseline,
            device,
            known_class_count,
            dataset.num_classes,
            0,
            method=method,
            class_counts=metric_class_counts,
            accuracy_scale=accuracy_scale,
            empty_metric_value=empty_metric_val,
            use_fp16=use_fp16_flag,
            kmeans_backend=arguments.kmeans_backend,
            kmeans_n_init=arguments.kmeans_n_init,
            kmeans_max_iter=arguments.kmeans_max_iter,
            audit_split="test",
            run_diagnostic_kmeans=True,
            return_extras=ep0_extras,
            eval_kmeans_restarts=eval_kmeans_restarts,
            eval_restart_n_init=arguments.kmeans_n_init,
            collect_features=True,
        )
        ep0_unl = evaluate(
            model,
            dataset.evaluation_loaders["unlabeled_train"],
            baseline,
            device,
            known_class_count,
            dataset.num_classes,
            0,
            method=method,
            class_counts=metric_class_counts,
            accuracy_scale=accuracy_scale,
            empty_metric_value=empty_metric_val,
            use_fp16=use_fp16_flag,
            kmeans_backend=arguments.kmeans_backend,
            kmeans_n_init=arguments.kmeans_n_init,
            kmeans_max_iter=arguments.kmeans_max_iter,
            audit_split="unlabeled",
            run_diagnostic_kmeans=False,
            eval_kmeans_restarts=eval_kmeans_restarts,
            eval_restart_n_init=arguments.kmeans_n_init,
        )
        features_written = _dump_features(output_directory / "features_ep0.npz", ep0_extras)
        summary = {
            "experiment_name": experiment_name,
            "baseline": baseline_name,
            "dataset_name": dataset_name,
            "imbalance_ratio": config["data"]["protocol"].get("imbalance_ratio"),
            "evaluation": "epoch0_frozen_backbone",
            "total_epochs": 0,
            "test_epoch0_metrics": ep0_test,
            "du_epoch0_metrics": ep0_unl,
            "features_ep0": "features_ep0.npz" if features_written else None,
            "primary_metric": "epoch0_only",
        }
        with summary_path.open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, sort_keys=True)
        print("\n" + "=" * 78)
        print("                     EPOCH-0 EVALUATION (frozen backbone)")
        print("=" * 78)
        print(_format_eval_line("Disjoint Test:", ep0_test))
        print(_format_eval_line("Unlabeled Train:", ep0_unl))
        print(f"Summary JSON:      {summary_path.name}")
        print("=" * 78 + "\n", flush=True)
        return

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for epoch in range(epoch_count):
            audit("begin", epoch)
            t_sel = 0.0
            dist_loader = dataset.evaluation_loaders.get("distribution")
            if v3_spec is not None and method is not None and dist_loader is not None:
                if v3_spec.ss_kmeans_init_epoch is not None and epoch == int(v3_spec.ss_kmeans_init_epoch):
                    t0_s = time.monotonic()
                    v3_ref_novel_centroids = ss_kmeans_init_prototypes(
                        model,
                        baseline,
                        method,
                        dist_loader,
                        device,
                        n_known=known_class_count,
                        n_classes=dataset.num_classes,
                        seed=seed,
                        sync_head_novel=v3_spec.sync_head_novel_on_init,
                        align_to_head=False,
                        teacher=teacher,
                        tag=f"ep{epoch + 1}_init",
                    )
                    t_sel += time.monotonic() - t0_s
                elif v3_spec.ss_kmeans_refresh_epoch is not None and epoch == int(v3_spec.ss_kmeans_refresh_epoch):
                    t0_s = time.monotonic()
                    v3_ref_novel_centroids = ss_kmeans_init_prototypes(
                        model,
                        baseline,
                        method,
                        dist_loader,
                        device,
                        n_known=known_class_count,
                        n_classes=dataset.num_classes,
                        seed=seed + epoch + 1,
                        sync_head_novel=False,
                        align_to_head=True,
                        ref_novel_centroids=v3_ref_novel_centroids,
                        teacher=None,
                        tag=f"ep{epoch + 1}_refresh",
                    )
                    t_sel += time.monotonic() - t0_s
                if (
                    v3_spec.cluster_pseudo_enabled
                    and cluster_store is not None
                    and epoch in v3_spec.cluster_pseudo_epochs
                ):
                    t0_s = time.monotonic()
                    cons_restarts = (
                        int(arguments.consensus_restarts)
                        if arguments.consensus_restarts is not None
                        else int(v3_spec.consensus_restarts)
                    )
                    cons_threshold = (
                        float(arguments.consensus_threshold)
                        if arguments.consensus_threshold is not None
                        else float(v3_spec.consensus_threshold)
                    )
                    v3_ref_novel_centroids, cons_summary = run_consensus_cluster_pseudo_round(
                        model,
                        baseline,
                        method,
                        dist_loader,
                        device,
                        cluster_store,
                        n_known=known_class_count,
                        n_classes=dataset.num_classes,
                        epoch_display=epoch + 1,
                        seed=seed,
                        n_restarts=cons_restarts,
                        consensus_threshold=cons_threshold,
                        ref_novel_centroids=v3_ref_novel_centroids,
                        train_truth=schedule_auditor.train_truth if schedule_auditor is not None else None,
                        buckets=schedule_auditor.buckets if schedule_auditor is not None else None,
                    )
                    v3_consensus_history.append(cons_summary)
                    if schedule_auditor is not None:
                        schedule_auditor._emit("audit_consensus", epoch + 1, cons_summary)
                    t_sel += time.monotonic() - t0_s
            if schedule_spec is not None and method is not None and dist_loader is not None:
                if epoch == 0 and schedule_spec.proto_known_init_ep0:
                    init_known_prototypes(model, baseline, method, dist_loader, device, known_class_count, tag="ep1_init")
                elif schedule_spec.proto_known_refresh_epoch is not None and epoch == schedule_spec.proto_known_refresh_epoch:
                    init_known_prototypes(model, baseline, method, dist_loader, device, known_class_count, tag=f"ep{epoch+1}_refresh")
            if ot_assigner is not None and dist_loader is not None:
                if epoch >= schedule_spec.ot_start_epoch and (
                    epoch == schedule_spec.ot_start_epoch or epoch % schedule_spec.ot_prior_interval == 0
                ):
                    t0_s = time.monotonic()
                    ot_assigner.update_priors(model, baseline, dist_loader, device, epoch_display=epoch + 1)
                    t_sel += time.monotonic() - t0_s
            if enable_pseudo and selector is not None and selector.scheduled(epoch):
                if dist_loader is not None:
                    t0_s = time.monotonic()
                    sel_event = selector.run(epoch, model, baseline, dist_loader, device, promotion_store)
                    audit("selector", sel_event, promotion_store)
                    print(f"[D1/D2 SELECTOR] Epoch {epoch + 1}: Promoted total={len(promotion_store)} | Details: {sel_event}", flush=True)
                    if schedule_auditor is not None:
                        schedule_auditor.log_selector(epoch + 1, sel_event, promotion_store)
                    if (
                        schedule_spec is not None
                        and schedule_spec.proto_novel_mode == "d2_only"
                        and method is not None
                        and "novel" in sel_event
                    ):
                        sync_novel_prototypes_from_store(
                            model, baseline, method, dist_loader, device, promotion_store,
                            known_class_count, dataset.num_classes, epoch_display=epoch + 1,
                        )
                    t_sel += time.monotonic() - t0_s
            if (
                eb_plugin is not None
                and dist_loader is not None
                and epoch >= eb_start_epoch
                and (epoch == eb_start_epoch or (epoch - eb_start_epoch) % eb_refresh_freq == 0)
            ):
                from prototail_gcd.methods.ebward import extract_loader_cls_features

                t0_eb = time.monotonic()
                eb_feats = extract_loader_cls_features(
                    model, dist_loader, baseline, device, use_fp16=use_fp16_flag
                )
                eb_lab = eb_feats["labeled"].astype(bool)
                eb_stats = eb_plugin.refresh_bank(
                    eb_feats["cl"][~eb_lab],
                    eb_feats["cl"][eb_lab],
                    eb_feats["y"][eb_lab],
                    device=device,
                    seed=int(seed) + int(epoch),
                )
                t_sel += time.monotonic() - t0_eb
                print(
                    f"[EB-BANK REFRESH] ep={epoch + 1:3d} ({time.monotonic() - t0_eb:.2f}s) | "
                    f"sub={int(eb_stats['n_sub'])} nov={int(eb_stats['n_novel_sub'])} "
                    f"encroach={int(eb_stats['n_encroach_sub'])} sib_pairs={int(eb_stats['n_macro_siblings'])} | "
                    f"med_sp(K/N)={eb_stats['med_kn_sp']:.3f}/{eb_stats['med_nov_sp']:.3f}",
                    flush=True,
                )
            if (
                enable_eb_v2
                and dist_loader is not None
                and (
                    epoch == 0
                    or epoch == eb_v2_fnm_start
                    or (epoch % eb_v2_refresh_freq == 0)
                )
            ):
                from prototail_gcd.methods.ebward import refresh_eb_v2_state

                t0_eb2 = time.monotonic()
                eb2_state = refresh_eb_v2_state(
                    model,
                    dist_loader,
                    baseline,
                    device,
                    num_classes=dataset.num_classes,
                    num_known=known_class_count,
                    epoch=epoch,
                    seed=seed,
                    mode=eb_v2_mode,
                    kappa=eb_kappa,
                    overcluster_ratio=eb_overcluster_ratio,
                    use_fp16=use_fp16_flag,
                    student_temp=float(baseline_config.get("student_temp", 0.1)),
                )
                engine.context["eb_v2_sid_to_cid"] = eb2_state["sid_to_cid"]
                engine.context["eb_v2_du_freqs"] = eb2_state["du_freqs"]
                t_sel += time.monotonic() - t0_eb2
                al = eb2_state["aligned_np"]
                kn_c, nv_c = al[:known_class_count], al[known_class_count:]
                print(
                    f"[EB-V2 REFRESH] ep={epoch + 1:3d} ({time.monotonic() - t0_eb2:.2f}s) | "
                    f"mode={eb_v2_mode} | D_U Kn={kn_c.sum():.0f} Nv={nv_c.sum():.0f} | "
                    f"Kn min/med/max={kn_c.min():.0f}/{np.median(kn_c):.0f}/{kn_c.max():.0f} | "
                    f"Nv min/med/max={nv_c.min():.0f}/{np.median(nv_c):.0f}/{nv_c.max():.0f}",
                    flush=True,
                )
            t0_tr = time.monotonic()
            train_metrics = engine.train_epoch(dataset.train_loader, epoch)
            t_train = time.monotonic() - t0_tr
            audit("train_end", model, engine.context, method, train_metrics)
            if schedule_auditor is not None:
                schedule_auditor.flush_inline_epoch(epoch + 1, ot_assigner=ot_assigner)
                if (epoch + 1) in (1, 11, 21, 31, 51, 61, 101) or (epoch + 1) % 10 == 0 or (epoch + 1 == epoch_count):
                    schedule_auditor.log_bank(epoch + 1, model)
            record: dict[str, Any] = {
                "baseline": baseline_name,
                "method": {
                    "name": method_config.get("name"),
                    "enabled": method_enabled,
                    "applied": method is not None,
                },
                "epoch": epoch + 1,
                "train": train_metrics,
            }
            is_last_epoch = (epoch + 1 == epoch_count)
            t_eval = 0.0
            if (epoch + 1) % eval_interval == 0 or is_last_epoch:
                t0_ev = time.monotonic()
                unl_extras: dict[str, Any] = {}
                test_extras: dict[str, Any] = {}
                is_milestone = is_last_epoch or ((epoch + 1) == 50)
                # D_U: KM-5 only at milestones by default; --eval-du-km5-from
                # promotes every evaluation from that epoch to the full KM-5
                # protocol so the window mean uses one estimator everywhere.
                du_full_protocol = (
                    eval_du_km5_from is not None
                    and (epoch + 1) >= int(eval_du_km5_from)
                )
                unl_restarts = (
                    eval_kmeans_restarts
                    if (eval_kmeans_restarts > 1 and (is_milestone or du_full_protocol))
                    else 1
                )
                test_restarts = eval_kmeans_restarts
                restart_n_init = arguments.kmeans_n_init if is_milestone else min(2, arguments.kmeans_n_init)
                record["unlabeled_train"] = evaluate(
                    model,
                    dataset.evaluation_loaders["unlabeled_train"],
                    baseline,
                    device,
                    known_class_count,
                    dataset.num_classes,
                    0,
                    method=method,
                    class_counts=metric_class_counts,
                    accuracy_scale=accuracy_scale,
                    empty_metric_value=empty_metric_val,
                    use_fp16=use_fp16_flag,
                    kmeans_backend=arguments.kmeans_backend,
                    kmeans_n_init=arguments.kmeans_n_init,
                    kmeans_max_iter=arguments.kmeans_max_iter,
                    audit_split="unlabeled",
                    run_diagnostic_kmeans=False,
                    return_extras=unl_extras,
                    eval_kmeans_restarts=unl_restarts,
                    eval_restart_n_init=restart_n_init,
                )
                record["test"] = evaluate(
                    model,
                    dataset.evaluation_loaders["test"],
                    baseline,
                    device,
                    known_class_count,
                    dataset.num_classes,
                    0,
                    method=method,
                    class_counts=metric_class_counts,
                    accuracy_scale=accuracy_scale,
                    empty_metric_value=empty_metric_val,
                    use_fp16=use_fp16_flag,
                    kmeans_backend=arguments.kmeans_backend,
                    kmeans_n_init=arguments.kmeans_n_init,
                    kmeans_max_iter=arguments.kmeans_max_iter,
                    audit_split="test",
                    run_diagnostic_kmeans=True,
                    return_extras=test_extras,
                    eval_kmeans_restarts=test_restarts,
                    eval_restart_n_init=restart_n_init,
                    collect_features=(dump_features and is_last_epoch),
                )
                t_eval = time.monotonic() - t0_ev
                if (epoch + 1) >= window_from or is_last_epoch:
                    window_records.append(
                        {
                            "epoch": epoch + 1,
                            "test": dict(record["test"]),
                            "unlabeled_train": dict(record["unlabeled_train"]),
                        }
                    )
                if dump_features and is_last_epoch:
                    final_extras = dict(test_extras)
                if schedule_auditor is not None:
                    schedule_auditor.log_eval(
                        epoch + 1,
                        test_metrics=record["test"],
                        unl_metrics=record["unlabeled_train"],
                        unl_preds=unl_extras.get("predicted_ids"),
                        leak_stats=test_extras.get("leak_stats"),
                    )
                    if test_restarts > 1 and "km_multi_all_mean" in record["test"]:
                        tm = record["test"]
                        g_part = ""
                        if "global_kmeans_km_multi_all_mean" in tm:
                            d_all = float(tm["km_multi_all_mean"]) - float(tm["global_kmeans_km_multi_all_mean"])
                            d_new = float(tm["km_multi_new_mean"]) - float(tm["global_kmeans_km_multi_new_mean"])
                            g_part = (
                                f" | GlobalKM-{test_restarts}={tm['global_kmeans_km_multi_all_mean']:.2f}±{tm['global_kmeans_km_multi_all_std']:.2f} "
                                f"(New={tm['global_kmeans_km_multi_new_mean']:.2f}) | Δ(C-G)={d_all:+.2f} All / {d_new:+.2f} New"
                            )
                        u_part = ""
                        if unl_restarts > 1 and "km_multi_all_mean" in record["unlabeled_train"]:
                            um = record["unlabeled_train"]
                            u_part = f" | UnlKM-{unl_restarts}={um['km_multi_all_mean']:.2f}±{um['km_multi_all_std']:.2f} (O={um['km_multi_old_mean']:.2f}/N={um['km_multi_new_mean']:.2f})"
                        print(
                            f"[EVAL KMEANS-{test_restarts}] ep={epoch + 1:3d} | "
                            f"Test All={tm['km_multi_all_mean']:.2f}±{tm['km_multi_all_std']:.2f} "
                            f"Old={tm['km_multi_old_mean']:.2f} New={tm['km_multi_new_mean']:.2f}±{tm['km_multi_new_std']:.2f} "
                            f"uFew={tm.get('km_multi_u_few_mean', 0.0):.2f}{g_part}{u_part}",
                            flush=True,
                        )
                    schedule_auditor.log_timing(epoch + 1, t_train, t_sel, t_eval)
            if (
                rank_audit_enabled
                and baseline_name == "bacon"
                and dist_loader is not None
                and "test" in dataset.evaluation_loaders
                and ((epoch + 1) in (1, 2, 5, 6) or (epoch + 1) % eval_interval == 0 or is_last_epoch)
            ):
                ra = compute_rank_and_subspace_audit(
                    model,
                    dataset.evaluation_loaders["test"],
                    dist_loader,
                    device,
                    n_known=known_class_count,
                    ep0_anchor=v4_ep0_anchor,
                    use_fp16=use_fp16_flag,
                )
                record["rank_audit"] = ra
                print(
                    f"[AUDIT RANK] ep={epoch + 1:3d} | "
                    f"cl: EffRank={ra['cl_eff_rank']:5.1f} top10={ra['cl_top10_pct']:4.1f}% "
                    f"E_KnSpan(K/N)={ra['cl_e_kn_pct']:4.1f}%/{ra['cl_e_nov_pct']:4.1f}% cos0={ra['cl_cos_ep0']:.3f} | "
                    f"ce: EffRank={ra['ce_eff_rank']:5.1f} E_KnSpan(K/N)={ra['ce_e_kn_pct']:4.1f}%/{ra['ce_e_nov_pct']:4.1f}% cos0={ra['ce_cos_ep0']:.3f}",
                    flush=True,
                )
            serialized_record = json.dumps(record, sort_keys=True, allow_nan=False)
            print(serialized_record, flush=True)
            metrics_file.write(serialized_record + "\n")
            metrics_file.flush()
            if "unlabeled_train" in record:
                ut = record["unlabeled_train"]
                all_u = ut.get("all_acc", 0.0)
                print(f"[UNLABELED-TRAIN EVAL] Epoch {epoch + 1}: All {all_u:.2f} | Known {ut.get('known_acc', 0.0):.2f} | Novel {ut.get('novel_acc', 0.0):.2f} | H-Score {ut.get('h_score', 0.0):.2f}", flush=True)
                if "k_many" in ut and ut["k_many"] is not None and ut["k_many"] >= 0:
                    print(f"  Shot Breakdown (Train): Known [Many: {ut.get('k_many', 0.0):.2f}, Med: {ut.get('k_med', 0.0):.2f}, Few: {ut.get('k_few', 0.0):.2f}] | Novel [Many: {ut.get('u_many', 0.0):.2f}, Med: {ut.get('u_med', 0.0):.2f}, Few: {ut.get('u_few', 0.0):.2f}]", flush=True)

                if all_u > best_unl_acc:
                    best_unl_acc = all_u
                    best_unl_epoch = epoch + 1
                    best_unl_metrics = dict(ut)
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "epoch": epoch + 1,
                            "best_unlabeled_metrics": ut,
                            "config": config,
                        },
                        best_unl_checkpoint_path,
                    )
                    print(f"  [*] New best Unlabeled-Train All Acc: {best_unl_acc:.2f}% -> saved to {best_unl_checkpoint_path.name}", flush=True)

            if "test" in record:
                test_m = record["test"]
                all_a = test_m.get("all_acc", 0.0)
                known_a = test_m.get("known_acc", 0.0)
                novel_a = test_m.get("novel_acc", 0.0)
                h_sc = test_m.get("h_score", 0.0)
                print(f"[DISJOINT-TEST EVAL] Epoch {epoch + 1}: All {all_a:.2f} | Known {known_a:.2f} | Novel {novel_a:.2f} | H-Score {h_sc:.2f}", flush=True)
                if "k_many" in test_m and test_m["k_many"] is not None and test_m["k_many"] >= 0:
                    print(f"  Shot Breakdown (Test):  Known [Many: {test_m.get('k_many', 0.0):.2f}, Med: {test_m.get('k_med', 0.0):.2f}, Few: {test_m.get('k_few', 0.0):.2f}] | Novel [Many: {test_m.get('u_many', 0.0):.2f}, Med: {test_m.get('u_med', 0.0):.2f}, Few: {test_m.get('u_few', 0.0):.2f}]", flush=True)
                if "fused_all_acc" in test_m and "global_all_acc" in test_m:
                    f_acc = test_m["fused_all_acc"]
                    g_acc = test_m["global_all_acc"]
                    print(f"  [ProtoTail Diagnostics] Fused: {f_acc:.2f} | Global: {g_acc:.2f} | Part Boost: {(f_acc - g_acc):+.2f}", flush=True)
                if "global_kmeans_all_acc" in test_m:
                    gk_acc = test_m["global_kmeans_all_acc"]
                    main_acc = test_m.get("all_acc", 0.0)
                    print(f"  [ProtoTail KMeans Split] Main(concat): {main_acc:.2f} | Global-only: {gk_acc:.2f} | Part Contribution: {(main_acc - gk_acc):+.2f}", flush=True)
                elif "parametric_all_acc" in test_m:
                    p_acc = test_m["parametric_all_acc"]
                    p_old = test_m.get("parametric_known_acc", 0.0)
                    p_new = test_m.get("parametric_novel_acc", 0.0)
                    print(f"  [SimGCD Diagnostics] Parametric Head: All {p_acc:.2f} | Known {p_old:.2f} | Novel {p_new:.2f}", flush=True)

                if all_a > best_test_acc:
                    best_test_acc = all_a
                    best_test_epoch = epoch + 1
                    best_test_metrics = dict(test_m)
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "epoch": epoch + 1,
                            "best_test_metrics": test_m,
                            "config": config,
                        },
                        best_checkpoint_path,
                    )
                    print(f"  [*] New best test All Acc: {best_test_acc:.2f}% -> saved to {best_checkpoint_path.name}", flush=True)

            if is_last_epoch:
                if "test" in record:
                    final_test_metrics = dict(record["test"])
                if "unlabeled_train" in record:
                    final_unl_metrics = dict(record["unlabeled_train"])
            if method is not None and ((epoch + 1) % 10 == 0 or is_last_epoch):
                try:
                    with torch.no_grad():
                        bank = method._components().prototypes
                        gates = bank.gates()
                        mean_g = float(gates.mean().item())
                        max_g = float(gates.max().item())
                        frac_o = float((gates > 0.5).float().mean().item())
                        active_s = float(gates.sum(dim=-1).mean().item())
                        k_slots = float(gates[:known_class_count].sum(dim=-1).mean().item()) if known_class_count > 0 else 0.0
                        u_slots = float(gates[known_class_count:].sum(dim=-1).mean().item()) if gates.shape[0] > known_class_count else 0.0
                        freq = engine.context.get("estimated_frequencies")
                        mae_str = ""
                        if freq is not None:
                            f_t = torch.as_tensor(freq, dtype=gates.dtype, device=gates.device)
                            desired = bank.target_capacities(f_t)
                            c_mae = float((gates.sum(dim=-1) - desired).abs().mean().item())
                            mae_str = f" capacity_mae={c_mae:.4f} (vs estimated_frequencies, same source as dist_gate)"
                        print(f"[PROTOTYPE CAMERA] Epoch {epoch + 1}: Gate mean={mean_g:.3f} max={max_g:.3f} frac_open(>0.5)={frac_o:.1%} active_slots_per_class~={active_s:.2f}{mae_str}", flush=True)
                        print(f"  Active Slots/Class: Known ~ {k_slots:.2f} | Novel ~ {u_slots:.2f}", flush=True)
                except Exception:
                    pass
            ckpt_dict = {
                "model": model.state_dict(),
                "optimizers": {
                    name: optimizer.state_dict()
                    for name, optimizer in optimizers.items()
                },
                "schedulers": {
                    name: scheduler.state_dict()
                    for name, scheduler in schedulers.items()
                },
                "epoch": epoch + 1,
                "config": config,
            }
            torch.save(ckpt_dict, checkpoint_path)

            if (epoch + 1) in v7_save_epochs:
                from prototail_gcd.v7_diag import snapshot_state_dict, teacher_snapshot

                snap_path = output_directory / f"{experiment_name}.snap_ep{epoch + 1:03d}.pt"
                torch.save(
                    {
                        "snapshot": True,
                        "model": snapshot_state_dict(model),
                        "epoch": epoch + 1,
                        "config": config,
                        "estimated_frequencies": (
                            torch.as_tensor(engine.context["estimated_frequencies"]).detach().cpu()
                            if engine.context.get("estimated_frequencies") is not None
                            else None
                        ),
                        "teacher": teacher_snapshot(teacher, int(getattr(model, "finetune_from_block", 11))),
                    },
                    snap_path,
                )
                print(f"  [*] v7 snapshot saved to {snap_path.name}", flush=True)
            save_freq = int(arguments.save_freq) if getattr(arguments, "save_freq", None) else 5
            if (epoch + 1) % save_freq == 0 or (epoch + 1) == epoch_count:
                last_checkpoint_path = output_directory / "model_last.pt"
                torch.save(ckpt_dict, last_checkpoint_path)
                print(f"  [*] Last checkpoint saved to {last_checkpoint_path.name} (epoch {epoch + 1}/{epoch_count})", flush=True)

    summary_path = output_directory / f"{experiment_name}.summary.json"
    window_means, window_epochs = _window_means(window_records, window_from)
    features_path = output_directory / "features_final.npz"
    features_written = False
    if dump_features and final_extras:
        features_written = _dump_features(features_path, final_extras)
        if features_written:
            print(f"[FEATURES] Wrote {features_path.name} (test cl/ce features + labels)", flush=True)
    summary_data = {
        "experiment_name": experiment_name,
        "baseline": baseline_name,
        "ablation_config": detected_config,
        "dataset_name": dataset_name,
        "imbalance_ratio": config["data"]["protocol"].get("imbalance_ratio"),
        "total_epochs": epoch_count,
        # Primary metric (fixed before launch): mean over evaluation epochs
        # >= window_from, on test and D_U, for every KM-5 metric that exists.
        "primary_metric": "km5_window_mean_epochs_ge_%d" % window_from,
        "window_from_epoch": window_from,
        "window_eval_epochs": window_epochs,
        "window_means": window_means,
        "v7": {
            "proto_detach_logits": v7_detach_logits,
            "proto_detach_patch": v7_detach_patch,
            "proto_loss_start_epoch": v7_loss_start,
            "proto_loss_end_epoch": v7_loss_end,
            "extra_ce_weight": v7_extra_ce,
            "prior_mode": v7_prior_mode,
            "save_epochs": list(v7_save_epochs),
            "grad_probe_epochs": list(v7_probe_epochs),
        },
        "features_final": str(features_path.name) if features_written else None,
        # Secondary only: never used to pick a reported number.
        "best_epoch_secondary": {
            "best_unlabeled_epoch": best_unl_epoch,
            "best_test_epoch": best_test_epoch,
            "best_unlabeled_train_metrics": best_unl_metrics,
            "best_test_metrics": best_test_metrics,
        },
        "final_test_metrics": final_test_metrics,
        "final_unlabeled_train_metrics": final_unl_metrics,
        "checkpoint_final": str(checkpoint_path.name),
        "checkpoint_best_unlabeled": str(best_unl_checkpoint_path.name),
        "checkpoint_best_test": str(best_checkpoint_path.name),
    }
    summary_data["proto_mode"] = proto_mode
    summary_data["method_applied"] = method is not None
    summary_data["proto_read_only"] = bool(proto_read_only)
    summary_data["paired_rng"] = bool(paired_rng)
    if schedule_auditor is not None:
        summary_data["schedule_audit"] = schedule_auditor.build_summary_extra()
    if v4_spec is not None:
        summary_data["v4_mode"] = v4_spec.name
        summary_data["v4_config"] = {
            "head_warmup_epochs": v4_head_warm,
            "backbone_lr_scale": v4_bb_lr_scale,
            "backbone_ramp_epochs": v4_bb_ramp,
            "ep0_distill_mode": v4_spec.ep0_distill_mode,
            "ep0_distill_weight": v4_distill_w,
            "ep0_distill_weight_cl": v4_distill_w_cl,
            "gate_sharpness": v4_gate_sharp,
            "gate_percentile": v4_gate_pct,
            "use_orth_proj": v4_use_orth,
            "bia_weight": v4_bia_w,
            "disable_tf32": disable_tf32,
            "tau_kn": round(float(v4_ep0_anchor.tau_kn), 4)
            if (v4_ep0_anchor is not None and v4_ep0_anchor.calibrated)
            else None,
        }
    elif v3_spec is not None:
        summary_data["v3_mode"] = v3_spec.name
        summary_data["v3_consensus_history"] = v3_consensus_history
    eb_ward_final_summary: dict[str, Any] = {}
    if eb_eval_final:
        from prototail_gcd.methods.ebward import evaluate_eb_ward_final

        print("\n[EB-WARD FINAL] Running Pillar 1 EB-Ward + 10-NN purity on Test & D_U...", flush=True)
        eb_ward_final_summary = evaluate_eb_ward_final(
            model,
            dataset,
            baseline,
            device,
            known_class_count,
            metric_class_counts,
            use_fp16=use_fp16_flag,
            seeds=(0, 1, 2),
            overcluster_ratio=eb_overcluster_ratio,
            kappa=eb_kappa,
            dump_dir=(output_directory if dump_features else None),
            file_prefix=experiment_name,
        )
    summary_data["eb_plugin_enabled"] = enable_eb_plugin
    summary_data["eb_v2_enabled"] = enable_eb_v2
    if enable_eb_v2:
        summary_data["eb_v2_config"] = {
            "fnm": eb_v2_fnm,
            "prior": eb_v2_prior,
            "mode": eb_v2_mode,
            "prior_power": eb_v2_prior_power,
            "fnm_start": eb_v2_fnm_start,
            "refresh_freq": eb_v2_refresh_freq,
        }
    if enable_eb_plugin:
        summary_data["eb_plugin_config"] = {
            "start_epoch": eb_start_epoch,
            "refresh_freq": eb_refresh_freq,
            "overcluster_ratio": eb_overcluster_ratio,
            "kappa": eb_kappa,
            "temp": eb_temp,
            "w_subproto": eb_w_subproto,
            "w_repel": eb_w_repel,
            "encroach_gamma": eb_encroach_gamma,
            "use_fn_mask": eb_fn_mask,
        }
    if eb_ward_final_summary:
        summary_data["eb_ward_final"] = eb_ward_final_summary
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary_data, stream, indent=2, sort_keys=True)

    print("\n" + "=" * 78)
    print("                      PROTOTAIL TRAINING SUMMARY")
    print("=" * 78)
    print(f"Run Name:          {experiment_name}")
    print(f"Ablation Setting:  {detected_config}")
    print(f"Dataset / Split:   {dataset_name} (imb_ratio={config['data']['protocol'].get('imbalance_ratio', 'N/A')})")
    print(f"Total Epochs:      {epoch_count}")
    print("-" * 78)
    print(f"[FINAL MODEL - PAPER PROTOCOL] (Epoch {epoch_count}):")
    print(_format_eval_line("Disjoint Test:", final_test_metrics))
    if final_unl_metrics:
        print(_format_eval_line("Unlabeled Train:", final_unl_metrics))
    print(f"  Checkpoint File:   {checkpoint_path.name}")
    print("-" * 78)
    print(f"[BEST UNLABELED-TRAIN MODEL]   (Achieved at Epoch {best_unl_epoch}):")
    print(_format_eval_line("Unlabeled Train:", best_unl_metrics))
    print(f"  Checkpoint File:   {best_unl_checkpoint_path.name}")
    print("-" * 78)
    print(f"[BEST DISJOINT-TEST MODEL]     (Achieved at Epoch {best_test_epoch}):")
    print(_format_eval_line("Disjoint Test:", best_test_metrics))
    print(f"  Checkpoint File:   {best_checkpoint_path.name}")
    print("-" * 78)
    print(f"Summary JSON:      {summary_path.name}")
    print("=" * 78 + "\n", flush=True)


if __name__ == "__main__":
    main()
