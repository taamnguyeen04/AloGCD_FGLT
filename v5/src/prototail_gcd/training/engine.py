"""Small training engine that delegates method semantics to adapters."""

from typing import Any, Callable, Iterable, Mapping

import random

import numpy as np
import torch

from prototail_gcd.diagnostics import audit
from prototail_gcd.contracts import TrainingBatch


def reseed_epoch(seed: int, epoch: int) -> int:
    """Reseed torch / numpy / random from (seed, epoch); return the seed used."""
    value = (int(seed) * 100003 + int(epoch)) % (2**31 - 1)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    np.random.seed(value)
    random.seed(value)
    return value


def make_grad_scaler(enabled: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_cuda(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)

class TrainingEngine:
    def __init__(
        self,
        *,
        model: Any,
        baseline: Any,
        optimizers: Mapping[str, Any],
        baseline_config: Mapping[str, Any],
        method: Any | None = None,
        method_config: Mapping[str, Any] | None = None,
        context: Mapping[str, Any] | None = None,
        schedulers: Mapping[str, Any] | None = None,
        use_fp16: bool = False,
        teacher: Any | None = None,
    ) -> None:
        if not optimizers:
            raise ValueError("at least one optimizer is required")
        self.model = model
        self.baseline = baseline
        self.optimizers = dict(optimizers)
        self.baseline_config = baseline_config
        self.method = method
        self.method_config = dict(method_config or {})
        self.context = dict(context or {})
        self.schedulers = dict(schedulers or {})
        self.use_fp16 = use_fp16
        self.teacher = teacher if teacher is not None else self.context.get("teacher")
        self.scaler = make_grad_scaler(enabled=use_fp16)
        if set(self.schedulers) - set(self.optimizers):
            raise ValueError("each scheduler must match a named optimizer")
        self._validate_disjoint_optimizers()

    def _validate_disjoint_optimizers(self) -> None:
        seen_parameter_ids: set[int] = set()
        shared_method_parameter_ids = (
            {
                id(parameter)
                for parameter in self.method.shared_parameters()
            }
            if self.method is not None
            else set()
        )
        for optimizer_name, optimizer in self.optimizers.items():
            current_ids = {
                id(parameter)
                for group in optimizer.param_groups
                for parameter in group["params"]
            }
            overlap = seen_parameter_ids & current_ids
            is_method_part_optimizer = (
                self.method is not None
                and optimizer_name == f"{self.method.name}_part"
            )
            if overlap and not (
                is_method_part_optimizer
                and overlap <= shared_method_parameter_ids
            ):
                raise ValueError(
                    f"optimizer {optimizer_name!r} shares parameters with "
                    "another optimizer"
                )
            seen_parameter_ids.update(current_ids)

    def _forward_losses(
        self,
        batch: TrainingBatch,
        epoch: int,
        *,
        probe: bool = False,
    ) -> tuple[Any, dict[str, Any], torch.Tensor, dict[str, Any], Any]:
        """Forward + every loss of one batch (no backward). Shared by
        train_batch and the v7 gradient probe (probe=True skips audits)."""
        device = next(self.model.parameters()).device
        step_context = {**self.context, "epoch": epoch}
        shared_frozen_tokens: torch.Tensor | None = None
        v4_ep0_anchor = self.context.get("v4_ep0_anchor")
        v4_spec = self.context.get("v4_spec")
        need_ep0_feats = (
            v4_ep0_anchor is not None
            and v4_spec is not None
            and v4_spec.ep0_distill_mode in ("full", "gated")
        )
        if self.teacher is not None or need_ep0_feats:
            with torch.no_grad(), autocast_cuda(enabled=self.use_fp16 and device.type == "cuda"):
                images = torch.cat(tuple(batch.views), dim=0)
                ft_block = int(getattr(self.model, "finetune_from_block", 0))
                if hasattr(self.model, "forward_frozen_tokens"):
                    shared_frozen_tokens = self.model.forward_frozen_tokens(images)

                if self.teacher is not None:
                    if shared_frozen_tokens is not None:
                        from prototail_gcd.models.dino_backbone import forward_from_tokens

                        def forward_features(bb: Any, _imgs: torch.Tensor) -> torch.Tensor:
                            feats, _ = forward_from_tokens(
                                bb,
                                shared_frozen_tokens,
                                finetune_from_block=ft_block,
                            )
                            return feats
                    else:
                        def forward_features(bb: Any, imgs: torch.Tensor) -> torch.Tensor:
                            if hasattr(bb, "prepare_tokens") or hasattr(bb, "prepare_tokens_with_masks"):
                                from prototail_gcd.models.dino_backbone import forward_global_and_patches
                                feats, _ = forward_global_and_patches(bb, imgs, finetune_from_block=ft_block)
                                return feats
                            return bb(imgs)

                    step_context["teacher_logits"] = self.teacher.forward(
                        images, forward_features=forward_features
                    )

                if need_ep0_feats:
                    if shared_frozen_tokens is not None:
                        step_context["ep0_features"] = v4_ep0_anchor.forward_from_tokens(
                            shared_frozen_tokens
                        )
                    else:
                        # SimGCD: one shared backbone with no frozen-trunk split
                        # helper, so run the expected frozen ep0 path directly.
                        ep0_backbone = getattr(self.model, "backbone", None)
                        if ep0_backbone is not None:
                            from prototail_gcd.models.dino_backbone import forward_frozen_trunk
                            ft = forward_frozen_trunk(
                                ep0_backbone,
                                images,
                                finetune_from_block=v4_ep0_anchor.finetune_from_block,
                            )
                            step_context["ep0_features"] = v4_ep0_anchor.forward_from_tokens(ft)

        with autocast_cuda(enabled=self.use_fp16 and device.type == "cuda"):
            if shared_frozen_tokens is not None:
                output = self.baseline.forward(
                    self.model,
                    batch,
                    frozen_tokens=shared_frozen_tokens,
                )
            else:
                output = self.baseline.forward(self.model, batch)
            if self.method is not None:
                output = self.method.augment_output(output, step_context)
                if not probe:
                    audit("visit", batch, output, step_context)
            losses = self.baseline.compute_losses(
                output,
                batch,
                step_context,
                self.baseline_config,
            )
            total_loss = losses.get("total")
            if not isinstance(total_loss, torch.Tensor) or total_loss.ndim != 0:
                raise TypeError(
                    "baseline losses must contain a scalar tensor named 'total'"
                )
            # v7 diagnostic "xce": ProtoTail's fused CE without the part term.
            xce_weight = float(self.context.get("extra_ce_weight") or 0.0)
            if xce_weight > 0.0:
                from prototail_gcd.v7_diag import extra_labeled_ce

                xce = extra_labeled_ce(
                    output,
                    batch,
                    temperature=float(self.context.get("extra_ce_temperature", 0.1)),
                )
                if xce is not None:
                    total_loss = total_loss + xce_weight * xce
                    losses = {**losses, "extra_ce": xce, "total": total_loss}
            method_total = None
            if self.method is not None:
                method_losses = self.method.compute_losses(
                    output,
                    batch,
                    step_context,
                )
                method_total = method_losses.get("total")
                if (
                    not isinstance(method_total, torch.Tensor)
                    or method_total.ndim != 0
                ):
                    raise TypeError(
                        "method losses must contain a scalar tensor named 'total'"
                    )
                losses = {
                    **losses,
                    **{
                        (
                            name
                            if name
                            in {
                                "aux_fused",
                                "fused_ce",
                                "gate",
                                "gate_max",
                                "dist_gate",
                                "spatial",
                            }
                            else f"{self.method.name}_{name}"
                        ): value
                        for name, value in method_losses.items()
                        if name != "total"
                    },
                    "total": total_loss + method_total,
                }
                if "loss_ce" in losses:
                    losses["loss_ce"] = losses["loss_ce"] + method_total
                total_loss = losses["total"]

        # Pillar 2 (HierarchicalEBProtoLoss): always computed in float32 outside
        # autocast for AMP safety; operates purely on L2-normalized CLS features.
        eb_plugin = self.context.get("eb_plugin")
        if eb_plugin is not None and getattr(eb_plugin, "is_ready", False):
            eb_start = int(self.context.get("eb_start_epoch", 20))
            if int(epoch) >= eb_start:
                eb_branch = (
                    output.branches.get("contrastive")
                    or output.branches.get("student")
                )
                if eb_branch is not None and eb_branch.global_features is not None:
                    num_views = int(self.context.get("num_views", 2))
                    z_views = eb_branch.global_features.chunk(num_views)
                    if len(z_views) >= 2:
                        eb_mask = (
                            batch.original_labeled_mask
                            if batch.original_labeled_mask is not None
                            else batch.labeled_mask
                        )
                        with autocast_cuda(enabled=False):
                            eb_out = eb_plugin(z_views[0], z_views[1], eb_mask)
                        eb_total = eb_out["total"]
                        total_loss = total_loss.float() + eb_total
                        losses = {
                            **losses,
                            "eb_total": eb_total,
                            "eb_subproto": eb_out["subproto"],
                            "eb_repel": eb_out["repel"],
                            "eb_agree_frac": eb_out["agree_frac"],
                            "eb_enc_frac": eb_out["enc_frac"],
                            "total": total_loss,
                        }
                        if "loss_cl" in losses:
                            losses["loss_cl"] = losses["loss_cl"].float() + eb_total

        return output, losses, total_loss, step_context, method_total

    def _run_grad_probe(self, batch: TrainingBatch, epoch: int) -> None:
        import json

        from prototail_gcd.v7_diag import format_probe, run_grad_probe

        bn_state = {
            name: buf.detach().clone()
            for name, buf in self.model.named_buffers()
            if name.endswith(("running_mean", "running_var", "num_batches_tracked"))
        }
        try:
            record = run_grad_probe(self, batch, epoch)
            for line in format_probe(record):
                print(line, flush=True)
            print("[GRAD PROBE JSON] " + json.dumps(record, allow_nan=False, default=str), flush=True)
            self.context.setdefault("grad_probe_records", []).append(record)
        except Exception as exc:  # a probe must never kill a training run
            print(f"[GRAD PROBE] ep={int(epoch) + 1} failed: {exc!r}", flush=True)
        finally:
            if bn_state:
                with torch.no_grad():
                    for name, buf in self.model.named_buffers():
                        if name in bn_state:
                            buf.copy_(bn_state[name])

    def train_batch(
        self,
        batch: TrainingBatch,
        epoch: int,
    ) -> dict[str, float]:
        device = next(self.model.parameters()).device
        # Persistent D1/D2 promotion store: accepted pseudo-labels become
        # supervised targets; an accepted sample is never relabeled.
        store = self.context.get("promotion_store")
        if store is not None and len(store) > 0:
            sids = batch.sample_ids.cpu().numpy().tolist()
            promoted_lookup = store.lookup(sids)
            if promoted_lookup:
                new_targets = batch.known_targets.clone()
                new_mask = batch.labeled_mask.clone()
                orig_mask = (
                    batch.original_labeled_mask.clone()
                    if batch.original_labeled_mask is not None
                    else batch.labeled_mask.clone()
                )
                for idx, sid in enumerate(sids):
                    if not orig_mask[idx] and sid in promoted_lookup:
                        new_targets[idx] = promoted_lookup[sid]
                        new_mask[idx] = True
                batch = TrainingBatch(
                    views=batch.views,
                    known_targets=new_targets,
                    labeled_mask=new_mask,
                    sample_ids=batch.sample_ids,
                    original_labeled_mask=orig_mask,
                )

        batch = batch.to(device)
        self.model.train()
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)

        output, losses, total_loss, step_context, _method_total = self._forward_losses(batch, epoch)

        if self.use_fp16 and device.type == "cuda":
            self.scaler.scale(total_loss).backward()
            audit("gradients", self.model, self.scaler)
            for optimizer in self.optimizers.values():
                self.scaler.step(optimizer)
            self.scaler.update()
        else:
            total_loss.backward()
            audit("gradients", self.model, None)
            for optimizer in self.optimizers.values():
                optimizer.step()
        if self.teacher is not None:
            total_epochs = int(self.context.get("total_epochs", 200))
            if hasattr(self.model, "backbone") and hasattr(self.model, "projector"):
                self.teacher.update(
                    self.model.backbone,
                    self.model.projector,
                    epoch=epoch,
                    total_epochs=total_epochs,
                )
            elif hasattr(self.model, "classification_backbone") and hasattr(self.model, "classification_head"):
                self.teacher.update(
                    self.model.classification_backbone,
                    self.model.classification_head,
                    epoch=epoch,
                    total_epochs=total_epochs,
                )
        after_step = getattr(self.baseline, "after_optimizer_step", None)
        if after_step is not None:
            after_step(
                self.model,
                batch,
                output,
                epoch,
                self.context,
                self.baseline_config,
            )
        if self.method is not None:
            self.method.after_optimizer_step(output, batch, step_context)
        metrics = {
            name: float(value.detach().item())
            for name, value in losses.items()
            if isinstance(value, torch.Tensor) and value.ndim == 0
        }
        metrics["loss"] = float(total_loss.detach().item())
        return metrics

    def train_epoch(
        self,
        batches: Iterable[TrainingBatch],
        epoch: int,
    ) -> dict[str, float]:
        before_epoch = getattr(self.baseline, "before_epoch", None)
        if before_epoch is not None:
            updates = before_epoch(
                self.model,
                epoch,
                self.context,
                self.baseline_config,
            )
            if updates:
                self.context.update(updates)
        lpft_ctrl = self.context.get("v4_lpft_controller")
        if lpft_ctrl is not None:
            lr_info = lpft_ctrl.apply_epoch(epoch)
            if epoch == 0 or epoch in (
                lpft_ctrl.head_warmup_epochs - 1,
                lpft_ctrl.head_warmup_epochs,
                lpft_ctrl.head_warmup_epochs + lpft_ctrl.backbone_ramp_epochs - 1,
            ):
                print(
                    f"[LP-FT] Epoch {epoch + 1:3d}: head_lr={lr_info['head_lr']:.5f} "
                    f"backbone_lr={lr_info['backbone_lr']:.5f} "
                    f"({'FROZEN' if lr_info['bb_frozen'] > 0.5 else 'ACTIVE'})",
                    flush=True,
                )
        totals: dict[str, float] = {}
        batch_count = 0
        paired_seed = self.context.get("paired_rng_seed")
        if paired_seed is not None:
            # --paired-rng: same sampler draws and worker seeds as the host
            # run, whatever else consumed the RNG before this epoch.
            reseed_epoch(int(paired_seed), int(epoch))
        probe_epochs = tuple(self.context.get("grad_probe_epochs") or ())
        probe_pending = (int(epoch) + 1) in probe_epochs
        for batch in batches:
            if probe_pending:
                # v7: gradient anatomy on the first batch of this epoch. Pure
                # measurement (RNG, BN buffers and .grad are left untouched).
                probe_pending = False
                self._run_grad_probe(batch, epoch)
            batch_losses = self.train_batch(batch, epoch)
            for name, value in batch_losses.items():
                totals[name] = totals.get(name, 0.0) + value
            batch_count += 1

        if batch_count == 0:
            raise ValueError("training loader produced no batches")
        after_epoch = getattr(self.baseline, "after_epoch", None)
        if after_epoch is not None:
            updates = after_epoch(
                self.model,
                epoch,
                self.context,
                self.baseline_config,
            )
            if updates:
                self.context.update(updates)
        if lpft_ctrl is None:
            for scheduler in self.schedulers.values():
                scheduler.step()
        return {
            name: value / batch_count
            for name, value in totals.items()
        }
