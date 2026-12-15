"""v7 diagnostics: extra-CE dosage test, oracle prior, snapshots, gradient probe.

Everything here is OFF unless a v7 CLI flag turns it on. None of it changes a
default run: a run without the flags is bit-identical to v6.

- extra_labeled_ce:    the "xce" control. Same loss as ProtoTail's fused CE
                       with the part term removed (view-1 logits, ORIGINAL
                       labeled samples, temperature 0.1). Added to the host
                       objective it answers: is P0's harm just "more Known CE
                       through the shared classification head"?
- oracle_prior:        true class counts in BaCon's own convention (Known by
                       class id, Novel sorted descending). Diagnostic upper
                       bound for the distribution prior; never a paper number.
- prior_summary:       one log line that actually shows the Novel part of the
                       prior (the old "[FREQ ESTIMATE] head/tail" line only ever
                       showed labeled Known counts).
- snapshot_state_dict: weights that differ from the pretrained DINOv2 trunk
                       (fine-tuned blocks, heads, plugin) - small enough to keep
                       one per epoch for the offline 4050 analysis.
- run_grad_probe:      per-loss-term gradient norms on the fine-tuned block of
                       each branch and on each head, and the cosine of every
                       term with the total. Runs on one batch, restores RNG,
                       touches no .grad and no optimizer state.
"""

from __future__ import annotations

import math
import random
from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from prototail_gcd.models.dino_backbone import parse_block_index


# --------------------------------------------------------------- parsing
def parse_epoch_list(raw: str | None) -> tuple[int, ...]:
    """'5,6,7,10-12' -> (5, 6, 7, 10, 11, 12). 1-based epochs, as the logs print."""
    if raw is None:
        return ()
    text = str(raw).strip()
    if not text:
        return ()
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            lo_i, hi_i = int(lo), int(hi)
            if hi_i < lo_i:
                raise ValueError(f"bad epoch range {part!r}")
            out.update(range(lo_i, hi_i + 1))
        else:
            out.add(int(part))
    if any(e < 1 for e in out):
        raise ValueError("epochs are 1-based (the logs print ep=1 for the first epoch)")
    return tuple(sorted(out))


# ------------------------------------------------------------ extra CE
def classifier_logits(output: Any) -> torch.Tensor | None:
    branches = getattr(output, "branches", {})
    branch = branches.get("classification") or branches.get("student")
    return None if branch is None else branch.logits


def extra_labeled_ce(output: Any, batch: Any, *, temperature: float = 0.1) -> torch.Tensor | None:
    """ProtoTail fused CE minus the part term: CE(view-1 logits / T) on ORIGINAL labels."""
    logits = classifier_logits(output)
    if logits is None:
        return None
    batch_size = int(batch.sample_ids.numel())
    mask_source = (
        batch.original_labeled_mask
        if getattr(batch, "original_labeled_mask", None) is not None
        else batch.labeled_mask
    )
    labeled = torch.as_tensor(mask_source, device=logits.device).bool()
    if not bool(labeled.any()):
        return logits.sum() * 0.0
    targets = torch.as_tensor(batch.known_targets, device=logits.device).long()
    first_view = logits[:batch_size]
    return F.cross_entropy(first_view[labeled] / float(temperature), targets[labeled])


# --------------------------------------------------------------- priors
def oracle_prior(class_counts: Sequence[int], num_known: int, *, device: Any = None) -> torch.Tensor:
    """True per-class train counts in BaCon's convention.

    Known columns are tied to class ids by the supervised CE, so they get their
    own true count. Novel columns are free, and the estimator places Novel mass
    sorted largest-first on ids K..C-1; the oracle keeps that convention.
    """
    counts = np.asarray(class_counts, dtype=np.float64).reshape(-1)
    if counts.size <= num_known:
        raise ValueError("class_counts must cover the novel classes")
    known = counts[:num_known]
    novel = np.sort(counts[num_known:])[::-1]
    out = np.concatenate([known, novel]).clip(min=1.0)
    return torch.as_tensor(out, dtype=torch.float32, device=device)


def sampling_prior(
    targets,
    labeled,
    num_classes: int,
    num_known: int,
    *,
    power: float = 1.1,
    device: Any = None,
    class_counts: Sequence[int] | None = None,
) -> torch.Tensor:
    """Expected per-class share of a TRAINING BATCH under the 50/50 sampler
    (labeled weight 1, unlabeled weight |D_L|/|D_U|), returned so that
    BaCon's target f**power is exactly that batch composition.

    Differs from oracle_prior (dataset counts): the sampler over-represents
    labeled Known images, so the batch is ~67% Known on ImageNet-100-LT while
    the dataset is ~52% Known. DIAGNOSTIC ONLY (uses unlabeled ground truth).

    When ``targets`` comes from ``distribution_loader``, unlabeled entries are
    masked to ``UNKNOWN_TARGET`` (-1). Passing ``class_counts`` (total train
    counts per class) recovers ``n_u = class_counts - n_l`` exactly.
    """
    y = np.asarray(targets).reshape(-1).astype(np.int64)
    lab = np.asarray(labeled).reshape(-1).astype(bool)
    if np.any(y[lab] < 0):
        raise ValueError("labeled targets must be non-negative class IDs")
    n_l = np.bincount(y[lab], minlength=num_classes)[:num_classes].astype(np.float64)
    y_u = y[~lab]
    if np.any(y_u < 0):
        if class_counts is None:
            raise ValueError(
                "sampling_prior requires class_counts when unlabeled targets are masked (< 0)"
            )
        total = np.asarray(class_counts, dtype=np.float64).reshape(-1)
        if total.size < num_classes:
            raise ValueError("class_counts must cover all num_classes")
        total = total[:num_classes]
        if np.any(total < n_l):
            raise ValueError("class_counts cannot be smaller than labeled counts")
        n_u = total - n_l
    else:
        n_u = np.bincount(y_u, minlength=num_classes)[:num_classes].astype(np.float64)
    comp = 0.5 * n_l / max(1.0, n_l.sum()) + 0.5 * n_u / max(1.0, n_u.sum())
    freq = np.power(np.clip(comp, 1e-12, None), 1.0 / float(power)) * float(y.size)
    known = freq[:num_known]
    novel = np.sort(freq[num_known:])[::-1]
    return torch.as_tensor(np.concatenate([known, novel]).clip(min=1e-6), dtype=torch.float32, device=device)


def prior_summary(frequencies: torch.Tensor, num_known: int, power: float = 1.1) -> str:
    f = torch.as_tensor(frequencies, dtype=torch.float64).detach().cpu().clamp_min(1e-12)
    known, novel = f[:num_known], f[num_known:]
    target = f.pow(power)
    target = target / target.sum()
    kn_share = float(target[:num_known].sum()) * 100.0
    nov_sorted = torch.sort(novel, descending=True).values
    ratio_nov = float(nov_sorted[0] / nov_sorted[-1]) if nov_sorted.numel() else float("nan")
    ratio_kn = float(known.max() / known.min()) if known.numel() else float("nan")
    return (
        f"known: min/med/max={float(known.min()):.0f}/{float(known.median()):.0f}/{float(known.max()):.0f} "
        f"(ratio {ratio_kn:.1f}) | novel: min/med/max={float(novel.min()):.0f}/"
        f"{float(novel.median()):.0f}/{float(novel.max()):.0f} (ratio {ratio_nov:.2f}) | "
        f"prior target share (f^{power:g}): Known {kn_share:.1f}% / Novel {100.0 - kn_share:.1f}%"
    )


# ------------------------------------------------------------ snapshots
_TRUNK_TOKENS = ("patch_embed", "pos_embed", "cls_token", "mask_token", "register_tokens")


def _is_backbone_key(key: str) -> bool:
    return key.split(".", 1)[0] in {"classification_backbone", "contrastive_backbone", "backbone"}


def is_trunk_key(key: str, finetune_from_block: int) -> bool:
    """True for pretrained-DINOv2 weights that training never changes."""
    if not _is_backbone_key(key):
        return False
    inner = key.split(".", 1)[1] if "." in key else key
    if inner.startswith("blocks."):
        index = parse_block_index(inner)
        return index is None or index < int(finetune_from_block)
    if inner.startswith(_TRUNK_TOKENS):
        return True
    # final LayerNorm is frozen by set_finetune_blocks (no "block" in its name)
    return inner.startswith("norm.")


def snapshot_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    ft = int(getattr(model, "finetune_from_block", 0))
    return {
        key: value.detach().to("cpu").clone()
        for key, value in model.state_dict().items()
        if not is_trunk_key(key, ft)
    }


def teacher_snapshot(teacher: Any, finetune_from_block: int) -> dict[str, Any] | None:
    """Fine-tuned part of a GlobalEMATeacher (its trunk equals the student's)."""
    if teacher is None or not hasattr(teacher, "state_dict"):
        return None
    state = teacher.state_dict()
    backbone = state.get("backbone", {}) if isinstance(state, Mapping) else {}
    kept = {}
    for key, value in backbone.items():
        index = parse_block_index(key) if key.startswith("blocks.") else None
        if index is not None and index >= int(finetune_from_block):
            kept[key] = value.detach().cpu().clone()
    head = state.get("head", {}) if isinstance(state, Mapping) else {}
    return {
        "backbone_finetuned": kept,
        "head": {k: v.detach().cpu().clone() for k, v in head.items()},
        "steps": int(state.get("steps", 0)) if isinstance(state, Mapping) else 0,
    }


# --------------------------------------------------------------- probe
def finetuned_params(backbone: torch.nn.Module, finetune_from_block: int) -> list[torch.nn.Parameter]:
    params = []
    for name, p in backbone.named_parameters():
        index = parse_block_index(name)
        if index is not None and index >= int(finetune_from_block):
            params.append(p)
    return params


def probe_groups(model: torch.nn.Module) -> dict[str, list[torch.nn.Parameter]]:
    ft = int(getattr(model, "finetune_from_block", 0))
    groups: dict[str, list[torch.nn.Parameter]] = {}
    for label, attr in (("ce_block", "classification_backbone"), ("cl_block", "contrastive_backbone"),
                        ("block", "backbone")):
        module = getattr(model, attr, None)
        if isinstance(module, torch.nn.Module):
            ps = finetuned_params(module, ft)
            if ps:
                groups[label] = ps
    for label, attr in (("ce_head", "classification_head"), ("cl_head", "contrastive_head"),
                        ("head", "projector"), ("plugin", "prototail")):
        module = getattr(model, attr, None)
        if isinstance(module, torch.nn.Module):
            ps = [p for p in module.parameters() if p.is_floating_point()]
            if ps:
                groups[label] = ps
    return groups


@contextmanager
def preserved_rng() -> Iterator[None]:
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    np_state = np.random.get_state()
    py_state = random.getstate()
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        np.random.set_state(np_state)
        random.setstate(py_state)


def baseline_term_weights(baseline_config: Mapping[str, Any], context: Mapping[str, Any], epoch: int) -> dict[str, float]:
    """Weight of each raw BaCon term inside the total (see BaConAdapter.compute_losses)."""
    sw = float(baseline_config.get("supervised_weight", 0.35))
    dlw = float(baseline_config.get("distribution_loss_weight", 1.0))
    warm = int(baseline_config.get("contrastive_warmup_epochs", 0))
    after_warm = epoch >= warm
    weights = {
        "classification": sw,
        "distillation": 1.0 - sw,
        "distribution": (1.0 - sw) * dlw,
        "contrastive": 1.0 - sw,
        "supervised_contrastive": 0.5 * sw if after_warm else sw,
        "soft_contrastive": 0.5 * sw if after_warm else 0.0,
        "ep0_distill_ce": float(context.get("v4_ep0_distill_weight", 0.0) or 0.0),
        "ep0_distill_cl": float(context.get("v4_ep0_distill_weight_cl", 0.0) or 0.0),
        "extra_ce": float(context.get("extra_ce_weight", 0.0) or 0.0),
    }
    return weights


def _flat_grads(term: torch.Tensor, params: list[torch.nn.Parameter], scale: float) -> list[torch.Tensor | None]:
    return list(torch.autograd.grad(term * scale, params, retain_graph=True, allow_unused=True))


def run_grad_probe(engine: Any, batch: Any, epoch: int, *, scale: float = 4096.0) -> dict[str, Any]:
    """Per-term gradient anatomy on one batch. Pure measurement: no step, no .grad."""
    model = engine.model
    groups = probe_groups(model)
    params: list[torch.nn.Parameter] = []
    slices: dict[str, slice] = {}
    for label, ps in groups.items():
        start = len(params)
        params.extend(ps)
        slices[label] = slice(start, len(params))
    saved_flags = [p.requires_grad for p in params]
    was_training = model.training
    record: dict[str, Any] = {"epoch": int(epoch) + 1, "terms": {}}
    try:
        with preserved_rng():
            for p in params:
                p.requires_grad_(True)
            device = next(model.parameters()).device
            probe_batch = batch.to(device)
            model.train()
            output, losses, total, _ctx, method_total = engine._forward_losses(probe_batch, epoch, probe=True)
            weights = baseline_term_weights(engine.baseline_config, engine.context, epoch)
            terms: dict[str, torch.Tensor] = {}
            for key, weight in weights.items():
                value = losses.get(key)
                if isinstance(value, torch.Tensor) and value.ndim == 0 and value.requires_grad and weight != 0.0:
                    terms[key] = value * weight
            if isinstance(method_total, torch.Tensor) and method_total.requires_grad:
                terms["plugin_total"] = method_total
            terms["TOTAL"] = total
            grads = {name: _flat_grads(t.float(), params, scale) for name, t in terms.items()}
            total_g = grads["TOTAL"]
            for name, g in grads.items():
                entry: dict[str, Any] = {"loss": float(terms[name].detach().float().item())}
                for label, sl in slices.items():
                    vec = [x.float().reshape(-1) / scale for x in g[sl] if x is not None]
                    tot = [x.float().reshape(-1) / scale for x in total_g[sl] if x is not None]
                    if not vec:
                        entry[label] = None
                        continue
                    v = torch.cat(vec)
                    norm = float(v.norm().item())
                    cos = None
                    if tot and name != "TOTAL":
                        t = torch.cat(tot)
                        denom = float(v.norm().item() * t.norm().item())
                        cos = float((v @ t).item() / denom) if denom > 0 else None
                    entry[label] = {"norm": norm if math.isfinite(norm) else None, "cos_total": cos}
                record["terms"][name] = entry
    finally:
        for p, flag in zip(params, saved_flags):
            p.requires_grad_(flag)
        model.train(was_training)
    return record


def format_probe(record: Mapping[str, Any], groups: Sequence[str] = ("cl_block", "ce_block", "ce_head")) -> list[str]:
    lines = []
    ep = record.get("epoch")
    for name, entry in record.get("terms", {}).items():
        cells = []
        for label in groups:
            cell = entry.get(label)
            if cell is None or cell.get("norm") is None:
                cells.append(f"{label}=  -  ")
                continue
            cos = cell.get("cos_total")
            cos_s = f"{cos:+.2f}" if cos is not None else "  - "
            cells.append(f"{label}={cell['norm']:.3e}(cos{cos_s})")
        lines.append(f"[GRAD PROBE] ep={ep:3d} | {name:22s} | " + " | ".join(cells))
    return lines
