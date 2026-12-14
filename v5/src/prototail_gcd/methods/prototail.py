"""ProtoTail parts, class-conditioned prototypes, and training objectives."""

import math
from typing import Any, Mapping, Sequence

from prototail_gcd.diagnostics import audit
import torch
import torch.nn as nn
import torch.nn.functional as F

from prototail_gcd.contracts import (
    BranchOutput,
    ModelOutput,
    PredictionOutput,
    TrainingBatch,
)
from prototail_gcd.models.dino_backbone import parse_block_index


def scale_grad(x: torch.Tensor, s: float) -> torch.Tensor:
    """Scale the gradient flowing through x by s, leaving the value untouched.

    Used by Controlled Prototype Adaptation (--proto-ca) so Prototype losses
    can only send s * dL/dtheta into shared backbones.
    """
    return x.detach() + float(s) * (x - x.detach())


def proto_backbone_scale(
    epoch: int,
    *,
    warmup: int,
    ramp: int,
    scale: float,
) -> float:
    """s(t): 0 during the first `warmup` epochs, linear ramp, then `scale`.

    `epoch` is 1-based to match the spec's "epochs 1-5" wording.
    """
    if epoch <= warmup:
        return 0.0
    if epoch <= warmup + ramp:
        return float(scale) * float(epoch - warmup) / float(max(ramp, 1))
    return float(scale)


class LatentPartModule(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_slots: int,
        temperature: float,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.queries = nn.Parameter(torch.empty(num_slots, feature_dim))
        nn.init.orthogonal_(self.queries)
        self.temperature = temperature

    def forward(
        self,
        patch_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if patch_tokens.ndim != 3:
            raise ValueError("ProtoTail patch tokens must have shape (B, N, D)")
        feature_dim = patch_tokens.shape[-1]
        attention_logits = torch.einsum(
            "md,bnd->bmn",
            self.queries,
            patch_tokens,
        ) / (math.sqrt(feature_dim) * self.temperature)
        attention = F.softmax(attention_logits, dim=-1)
        parts = torch.einsum("bmn,bnd->bmd", attention, patch_tokens)
        return F.normalize(parts, dim=-1), attention


class PartPrototypeBank(nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_slots: int,
        feature_dim: int,
        *,
        top_k_slots: int | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_slots = num_slots
        self.top_k_slots = int(top_k_slots) if top_k_slots else 0
        prototypes = torch.empty(num_classes * num_slots, feature_dim)
        nn.init.orthogonal_(prototypes)
        self.register_buffer(
            "prototypes",
            prototypes.view(num_classes, num_slots, feature_dim),
        )
        self.gate_logits = nn.Parameter(torch.zeros(num_classes, num_slots))
        nn.init.constant_(self.gate_logits, -1.0)
        self.register_buffer(
            "fixed_gates",
            torch.ones(num_classes, num_slots, dtype=torch.float32),
        )
        self.use_fixed_gates: bool = False

    def gates(self) -> torch.Tensor:
        if self.use_fixed_gates:
            return self.fixed_gates
        return torch.sigmoid(self.gate_logits)

    @torch.no_grad()
    def set_fixed_gates_from_frequencies(self, frequencies: torch.Tensor) -> torch.Tensor:
        """Fix 4: deterministic Matryoshka slot weights from target_capacities(frequencies).

        For target capacity t_c in [1, num_slots], slot m gets clip(t_c - m, 0, 1):
        slot 0 is open for all classes (shared universal part for tail classes),
        slots 1..M-1 open progressively for medium/head classes. Sum equals t_c exactly.
        """
        target = self.target_capacities(frequencies.to(self.fixed_gates.device).float())
        slots = torch.arange(
            self.num_slots,
            device=self.fixed_gates.device,
            dtype=target.dtype,
        ).unsqueeze(0)
        weights = (target.unsqueeze(-1) - slots).clamp(0.0, 1.0)
        self.fixed_gates.copy_(weights.to(self.fixed_gates.dtype))
        self.use_fixed_gates = True
        return target

    def target_capacities(self, frequencies: torch.Tensor) -> torch.Tensor:
        """Paper Appendix B: log-min-max support -> [1, num_slots]."""
        if frequencies.ndim != 1 or frequencies.numel() != self.num_classes:
            raise ValueError("frequencies must have one value per class")
        low, high = frequencies.min(), frequencies.max()
        if high <= low:
            return torch.full_like(frequencies, float(self.num_slots))
        log_frequencies = torch.log(frequencies + 1e-8)
        log_low = torch.log(low + 1e-8)
        log_high = torch.log(high + 1e-8)
        targets = 1.0 + (
            float(self.num_slots - 1)
            * (log_frequencies - log_low)
            / (log_high - log_low + 1e-8)
        )
        return targets.clamp(1.0, float(self.num_slots))

    @torch.no_grad()
    def warm_start_from_estimated_support(self, frequencies: torch.Tensor) -> None:
        """Approximate the target gate mass at init."""
        target = self.target_capacities(frequencies.to(self.gate_logits.device))
        per_slot = (target / self.num_slots).clamp(0.02, 0.98)
        # Uniform logits across slots (old expand_as) are symmetric: the
        # capacity-MSE gradient through gates.sum is identical for every
        # slot, nothing breaks the tie, and the top-k mask picks an
        # arbitrary-but-fixed slot set forever. Per-SLOT jitter gives CE
        # gradients a direction to break the symmetry.
        noise = 0.15 * torch.rand_like(self.gate_logits) - 0.075
        logits = torch.logit(per_slot.clamp(0.02, 0.98)).unsqueeze(-1)
        self.gate_logits.copy_((logits + noise).clamp(-3.89, 3.89))

    def forward(
        self,
        parts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized_prototypes = F.normalize(self.prototypes, dim=-1)
        gates = self.gates()
        similarities = torch.einsum(
            "bmd,cmd->bcm",
            parts,
            normalized_prototypes,
        )
        if self.use_fixed_gates:
            g = gates.to(dtype=similarities.dtype)
            scores = (similarities * g.unsqueeze(0)).sum(dim=-1)
            scores = scores / (g.sum(dim=-1).unsqueeze(0) + 1e-6)
            return scores, similarities, g
        # Top-k hard gate selection with a straight-through estimator.
        # Soft multiply-then-divide (scores = sum(sim*g) / sum(g)) is invariant
        # to a uniform gate rescale, so every slot's gradient was identical and
        # gates froze (camera: gate mean 0.562->0.572 over 190 epochs, max
        # 0.980 constant). Hard selection makes the CLOSED slots' gradient
        # exactly zero and the OPEN slots' gradient the true score gradient,
        # which breaks the symmetry and lets capacity targets actually move
        # gates. Backward uses the soft gates (straight-through); forward uses
        # the binary top-k mask.
        hard_mask = self._topk_mask(gates)
        effective = hard_mask + (gates - gates.detach())
        scores = (similarities * effective.unsqueeze(0)).sum(dim=-1)
        scores = scores / (hard_mask.float().sum(dim=-1).unsqueeze(0) + 1e-6)
        return scores, similarities, gates

    def _topk_mask(self, gates: torch.Tensor) -> torch.Tensor:
        """Per-class top-k mask with k = round(target capacity).

        A fixed k (old behaviour) makes target capacities of 1 and
        num_slots unrepresentable — the capacity MSE has a permanent floor
        and its gradient pulls gates toward an unreachable compromise. k
        derived per class from the current gate mass keeps every target
        representable while retaining the hard-selection gradient benefit.
        """
        gate_mass = gates.sum(dim=-1)
        k = gate_mass.round().clamp(1.0, float(self.num_slots)).long()
        # Threshold: a slot is open when its gate mass ranks in the class's
        # top-k. Sort gates per class descending and keep the k-th value.
        sorted_gates, _ = gates.sort(dim=-1, descending=True)
        # k-th largest gate per class (index k-1)
        threshold = sorted_gates.gather(
            1, (k - 1).clamp(min=0, max=self.num_slots - 1).unsqueeze(-1)
        )
        return (gates >= threshold).float()

    @torch.no_grad()
    def update_known(
        self,
        parts: torch.Tensor,
        labels: torch.Tensor,
        momentum: float,
    ) -> None:
        for class_id in torch.unique(labels):
            mask = labels == class_id
            centroid = parts[mask].mean(dim=0)
            class_index = int(class_id.item())
            self.prototypes[class_index] = F.normalize(
                momentum * self.prototypes[class_index]
                + (1.0 - momentum) * centroid,
                dim=-1,
            )
            audit("wrote", 0, class_index)

    @torch.no_grad()
    def update_novel(
        self,
        parts: torch.Tensor,
        labels: torch.Tensor,
        confidence: torch.Tensor,
        *,
        threshold: float,
        momentum: float,
    ) -> None:
        for class_id in torch.unique(labels):
            mask = (labels == class_id) & (confidence > threshold)
            if not torch.any(mask):
                continue
            weights = confidence[mask, None, None]
            centroid = (parts[mask] * weights).sum(dim=0)
            centroid = centroid / weights.sum(dim=0).clamp_min(1e-6)
            class_index = int(class_id.item())
            self.prototypes[class_index] = F.normalize(
                momentum * self.prototypes[class_index]
                + (1.0 - momentum) * centroid,
                dim=-1,
            )
            audit("wrote", 1, class_index)


class ProtoTailComponents(nn.Module):
    def __init__(
        self,
        num_classes: int,
        feature_dim: int,
        config: Mapping[str, Any],
    ) -> None:
        super().__init__()
        slots = int(config["num_slots"])
        self.parts = LatentPartModule(
            feature_dim,
            slots,
            float(config.get("attention_temperature", 0.07)),
        )
        self.prototypes = PartPrototypeBank(
            num_classes,
            slots,
            feature_dim,
            top_k_slots=(
                int(config["top_k_slots"])
                if "top_k_slots" in config
                else None
            ),
        )


class ProtoTailPlugin:
    name = "prototail"
    required_capabilities = frozenset(
        {"global_features", "patch_tokens", "parametric_logits"}
    )

    def __init__(self) -> None:
        self.config: Mapping[str, Any] = {}
        self.components: ProtoTailComponents | None = None
        self._shared_parameters: tuple[nn.Parameter, ...] = ()
        # Temporal Assignment Memory (--proto-ta): detached soft assignments
        # indexed by stable dataset sample id, uq index space.
        self.assignment_memory: torch.Tensor | None = None
        self.memory_initialized: torch.Tensor | None = None
        self._ta_diag: dict[str, float] = {}
        # Controlled Prototype Adaptation (--proto-ca) handles.
        self._model: Any = None
        self._classification_head: Any = None
        self._last_proto_scale: float = 1.0

    def attach(
        self,
        model: Any,
        config: Mapping[str, Any],
        num_classes: int,
        feature_dim: int,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("ProtoTail can only attach to a torch module")
        if "prototail" in model._modules:
            raise ValueError("Model already has a ProtoTail module attached")
        self.config = config
        self.components = ProtoTailComponents(
            num_classes,
            feature_dim,
            config,
        )
        model.add_module("prototail", self.components)
        # CA needs the classification head to rebuild the fused-CE path with a
        # scaled feature gradient, so it can keep the head's own gradient
        # unscaled.
        self._model = model
        self._classification_head = getattr(model, "classification_head", None)

    def _components(self) -> ProtoTailComponents:
        if self.components is None:
            raise RuntimeError("ProtoTail must be attached before use")
        return self.components

    @staticmethod
    def _branches(
        output: ModelOutput,
    ) -> tuple[BranchOutput, BranchOutput]:
        if "student" in output.branches:
            classifier = output.branches["student"]
        elif "classification" in output.branches:
            classifier = output.branches["classification"]
        else:
            raise ValueError("ProtoTail requires a parametric class branch")
        patch_branch = output.branches.get("contrastive", classifier)
        if classifier.logits is None:
            raise ValueError("ProtoTail requires baseline class logits")
        if patch_branch.patch_tokens is None:
            raise ValueError("ProtoTail requires exposed patch tokens")
        return classifier, patch_branch

    def _proto_scale(self, context: Mapping[str, Any] | None) -> float:
        """Current CA scale s(t). 1.0 when CA is off."""
        if not bool(self.config.get("proto_ca", False)):
            return 1.0
        epoch = int((context or {}).get("epoch", 0)) + 1  # spec is 1-based
        return proto_backbone_scale(
            epoch,
            warmup=int(self.config.get("proto_ca_warmup", 5)),
            ramp=int(self.config.get("proto_ca_ramp", 3)),
            scale=float(self.config.get("proto_ca_scale", 0.2)),
        )

    def augment_output(
        self,
        output: ModelOutput,
        context: Mapping[str, Any] | None = None,
    ) -> ModelOutput:
        classifier, patch_branch = self._branches(output)
        if classifier.logits is None or patch_branch.patch_tokens is None:
            raise ValueError("ProtoTail received incomplete baseline outputs")
        patch_tokens = patch_branch.patch_tokens
        if (
            bool(self.config.get("detach_part_backbone", False))
            or bool(self.config.get("proto_read_only", False))
            or bool(self.config.get("proto_detach_patch", False))
        ):
            # v7 "dpatch": the part module still trains, but no plugin
            # gradient reaches the contrastive backbone through patch tokens.
            patch_tokens = patch_tokens.detach()
        # CA path 1: patch-token path into the contrastive backbone. The native
        # contrastive losses keep using the unscaled tokens; only the Prototype
        # branch sees the scaled gradient.
        if bool(self.config.get("proto_ca", False)):
            s = self._proto_scale(context)
            self._last_proto_scale = s
            patch_tokens = scale_grad(patch_tokens, s)
        parts, attention = self._components().parts(patch_tokens)
        part_scores, _similarities, gates = self._components().prototypes(parts)
        auxiliary = dict(output.auxiliary)
        auxiliary["prototail"] = {
            "parts": parts,
            "attention": attention,
            "part_scores": part_scores,
            "gates": gates,
            "global_logits": classifier.logits,
            "global_features": patch_branch.global_features,
            "classification_features": classifier.global_features,
            "proto_scale": self._last_proto_scale,
        }
        return ModelOutput(branches=output.branches, auxiliary=auxiliary)

    def compute_losses(
        self,
        output: ModelOutput,
        batch: TrainingBatch,
        context: Mapping[str, Any],
    ) -> Mapping[str, torch.Tensor]:
        values = output.auxiliary.get("prototail")
        if not isinstance(values, Mapping):
            raise RuntimeError("ProtoTail output was not augmented")
        logits = values["global_logits"]
        part_scores = values["part_scores"]
        if not isinstance(logits, torch.Tensor) or not isinstance(
            part_scores, torch.Tensor
        ):
            raise TypeError("ProtoTail logits and part scores must be tensors")

        batch_size = int(batch.sample_ids.numel())
        if logits.shape[0] % batch_size:
            raise ValueError("ProtoTail output does not match the view count")
        labels = torch.as_tensor(
            batch.known_targets,
            device=logits.device,
        ).long()
        # D1-promoted samples are pseudo-labels, not ground truth: part
        # classification must only be supervised on the ORIGINAL labeled
        # split, otherwise promoted noise flows into the part CE.
        labeled = torch.as_tensor(
            batch.original_labeled_mask
            if batch.original_labeled_mask is not None
            else batch.labeled_mask,
            device=logits.device,
        ).bool()
        if labels.numel() != batch_size or labeled.numel() != batch_size:
            raise ValueError("ProtoTail labels/mask do not match batch size")

        is_simgcd = "student" in output.branches
        has_labeled = bool(torch.any(labeled))
        losses: dict[str, torch.Tensor] = {}
        v3_spec = context.get("v3_spec")
        epoch = int(context["epoch"])

        if v3_spec is not None and v3_spec.use_part_unlabeled_distill:
            # Fix 1 (root fix): train part_scores across ALL views with BaCon's exact
            # classification objective (0 new hyperparameters):
            #   (1 - sup_w) * (DistillLoss(part_scores, part_scores.detach())
            #                  + dist_w * distribution_regularizer(part_scores, freq))
            #   + sup_w * CE(part_scores_sup / student_temp, labels_sup)
            # No global_logits shortcut and no 45%-New head teacher poisoning.
            from prototail_gcd.baselines.bacon.losses import distribution_regularizer

            view_count = logits.shape[0] // batch_size
            student_temp = float(
                context.get("baseline_student_temp", self.config.get("temperature", 0.1))
            )
            sup_weight = float(context.get("baseline_supervised_weight", 0.35))
            dist_weight = float(context.get("baseline_distribution_loss_weight", 1.0))
            dist_power = float(context.get("baseline_distribution_power", 1.1))

            # In E3 (cluster_pseudo_enabled, NO D1), batch.labeled_mask holds original known GT
            # plus high-consensus novel clusters; in E2 it equals original_labeled_mask.
            sup_mask_1v = (
                torch.as_tensor(batch.labeled_mask, device=logits.device).bool()
                if v3_spec.cluster_pseudo_enabled
                else labeled
            )
            repeated_sup_mask = sup_mask_1v.repeat(view_count)
            if bool(torch.any(repeated_sup_mask)):
                part_sup_logits = part_scores[repeated_sup_mask] / student_temp
                if bool(
                    self.config.get(
                        "use_logit_adjust",
                        context.get("use_logit_adjust", False),
                    )
                ):
                    adjustment = context.get("logit_adjustment")
                    if adjustment is not None:
                        part_sup_logits = part_sup_logits - torch.as_tensor(
                            adjustment,
                            device=logits.device,
                            dtype=logits.dtype,
                        )
                part_sup_ce = F.cross_entropy(
                    part_sup_logits,
                    labels.repeat(view_count)[repeated_sup_mask],
                )
            else:
                part_sup_ce = part_scores.sum() * 0.0

            criterion = context.get("cluster_criterion")
            if criterion is not None and view_count >= 2:
                part_distill = criterion(
                    part_scores,
                    part_scores.detach(),
                    epoch,
                )
            else:
                part_distill = part_scores.sum() * 0.0

            frequencies = context.get("estimated_frequencies")
            if frequencies is None:
                frequencies = context.get("class_frequencies")
            if frequencies is not None:
                freq_t = torch.as_tensor(
                    frequencies,
                    device=part_scores.device,
                    dtype=part_scores.dtype,
                )
                part_dist_reg = distribution_regularizer(
                    part_scores,
                    freq_t,
                    temperature=student_temp,
                    power=dist_power,
                )
            else:
                part_dist_reg = part_scores.sum() * 0.0

            losses["part_sup_ce"] = part_sup_ce
            losses["part_distill"] = part_distill
            losses["part_dist_reg"] = part_dist_reg
            losses["part_classification"] = (
                (1.0 - sup_weight) * (part_distill + dist_weight * part_dist_reg)
                + sup_weight * part_sup_ce
            )
        else:
            # CA path 2: the fused CE reaches the classification backbone
            # through global_logits. Rebuild those logits from a scaled copy of
            # the classification features so the backbone gradient is scaled
            # while the classification head's own gradient stays unscaled.
            ca_logits = logits
            if bool(self.config.get("proto_ca", False)) and self._classification_head is not None:
                ce_features = values.get("classification_features")
                if torch.is_tensor(ce_features) and ce_features.shape[0] == logits.shape[0]:
                    s = float(values.get("proto_scale", self._last_proto_scale))
                    ca_logits = self._classification_head(scale_grad(ce_features, s))
            if bool(self.config.get("proto_read_only", False)) or bool(
                self.config.get("proto_detach_logits", False)
            ):
                # Read-only diagnostic / v7 "dlogit": the fused CE must not
                # move the global classification head or the classification
                # backbone (patch path untouched unless dpatch/read-only).
                ca_logits = logits.detach()
            if is_simgcd:
                view_count = logits.shape[0] // batch_size
                fused_logits = (
                    ca_logits
                    + float(self.config.get("part_weight", 0.5)) * part_scores
                )
                repeated_mask = labeled.repeat(view_count)
                supervised_logits = fused_logits[repeated_mask]
                supervised_labels = labels.repeat(view_count)[repeated_mask]
            else:
                fused_logits = (
                    ca_logits[:batch_size]
                    + float(self.config.get("part_weight", 0.5))
                    * part_scores[:batch_size]
                )
                supervised_logits = fused_logits[labeled]
                supervised_labels = labels[labeled]

            if has_labeled:
                scaled_fused = supervised_logits / float(
                    self.config.get("temperature", 0.1)
                )
                if bool(
                    self.config.get(
                        "use_logit_adjust",
                        context.get("use_logit_adjust", False),
                    )
                ):
                    adjustment = context.get("logit_adjustment")
                    if adjustment is None:
                        raise RuntimeError(
                            "ProtoTail logit adjustment is enabled but "
                            "logit_adjustment is missing"
                        )
                    scaled_fused = scaled_fused - torch.as_tensor(
                        adjustment,
                        device=logits.device,
                        dtype=logits.dtype,
                    )
                losses["part_classification"] = F.cross_entropy(
                    scaled_fused,
                    supervised_labels,
                )
            else:
                losses["part_classification"] = logits.sum() * 0.0

        gates = values["gates"]
        use_fixed_gates = bool(v3_spec is not None and v3_spec.fixed_capacity_gates)
        gate_regularization = logits.sum() * 0.0
        if (not use_fixed_gates) and (is_simgcd or has_labeled):
            gate_regularization = F.relu(
                1.0 - gates.sum(dim=-1)
            ).mean() * float(self.config.get("gate_bound_weight", 0.05))
        losses["gate_regularization"] = gate_regularization

        capacity_weight = (
            0.0
            if use_fixed_gates
            else float(self.config.get("capacity_regularization_weight", 0.0))
        )
        capacity_loss = logits.sum() * 0.0
        if (not use_fixed_gates) and capacity_weight > 0 and (is_simgcd or has_labeled):
            frequencies = context.get("estimated_frequencies")
            if frequencies is None:
                frequencies = context.get("class_frequencies")
            if frequencies is None:
                raise RuntimeError(
                    "ProtoTail capacity regularization requires "
                    "estimated_frequencies"
                )
            frequencies = torch.as_tensor(
                frequencies,
                device=logits.device,
                dtype=logits.dtype,
            )
            target_capacity = self._components().prototypes.target_capacities(
                frequencies
            )
            capacity_mode = str(self.config.get("capacity_target_mode", "frequency"))
            if capacity_mode == "uniform":
                target_capacity = target_capacity.mean().expand_as(target_capacity)
            elif capacity_mode != "frequency":
                raise ValueError(f"Unsupported capacity_target_mode: {capacity_mode}")
            capacity_loss = F.mse_loss(
                gates.sum(dim=-1),
                target_capacity,
            )
            losses["capacity_regularization"] = capacity_loss

        attention = values["attention"]
        if not isinstance(attention, torch.Tensor):
            raise TypeError("ProtoTail attention maps must be a tensor")
        spatial_weight = float(self.config.get("spatial_loss_weight", 0.0))
        spatial_loss = attention.sum() * 0.0
        if (
            bool(self.config.get("use_spatial_loss", False))
            and spatial_weight > 0
            and epoch >= int(self.config.get("spatial_loss_start_epoch", 50))
        ):
            batch_views, slots, _patch_count = attention.shape
            if slots > 1:
                overlap = torch.einsum(
                    "bmn,bkn->bmk",
                    attention,
                    attention,
                )
                off_diagonal = 1.0 - torch.eye(
                    slots,
                    device=attention.device,
                    dtype=attention.dtype,
                )
                overlap_loss = (
                    overlap * off_diagonal.unsqueeze(0)
                ).sum() / (batch_views * slots * (slots - 1))
            else:
                overlap_loss = attention.sum() * 0.0
            entropy = -(
                attention * torch.log(attention + 1e-8)
            ).sum(dim=-1).mean()
            spatial_loss = overlap_loss + float(
                self.config.get("spatial_entropy_weight", 0.1)
            ) * entropy
            losses["spatial"] = spatial_loss

        losses["total"] = (
            float(self.config.get("part_loss_weight", 1.0))
            * losses["part_classification"]
            + float(self.config.get("gate_regularization_weight", 0.05))
            * losses["gate_regularization"]
            + capacity_weight
            * capacity_loss
            + spatial_weight * spatial_loss
        )
        # v7 loss window ("late" / "early-only"): outside [start, end) the
        # plugin sends exactly zero gradient anywhere. The graph is kept
        # (x 0.0) so every plugin optimizer still records grads under AMP.
        window_start = self.config.get("proto_loss_start_epoch")
        window_end = self.config.get("proto_loss_end_epoch")
        outside = (window_start is not None and epoch < int(window_start)) or (
            window_end is not None and epoch >= int(window_end)
        )
        if outside:
            losses["total"] = losses["total"] * 0.0
        losses["window_on"] = logits.new_tensor(0.0 if outside else 1.0)
        if is_simgcd:
            losses["aux_fused"] = losses["part_classification"]
            losses["gate"] = losses["gate_regularization"]
            if capacity_weight > 0:
                losses["dist_gate"] = capacity_loss
        else:
            losses["fused_ce"] = losses["part_classification"]
            losses["gate_max"] = gates.max(dim=-1).values.mean()
            if capacity_weight > 0:
                losses["dist_gate"] = capacity_loss
        return losses

    def optimizer_groups(
        self,
        model: Any,
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        components = self._components()
        backbone = getattr(model, "contrastive_backbone", None)
        if backbone is None:
            backbone = getattr(model, "backbone", None)
        if backbone is None:
            raise ValueError("ProtoTail model does not expose its backbone")
        finetune_from_block = int(
            getattr(model, "finetune_from_block", 11)
        )
        # Do NOT put backbone parameters in a second optimizer. The baseline
        # optimizer already steps every block >= finetune_from_block; adding
        # the same Parameter objects here gave them two independent SGD
        # momentum buffers and two updates per batch (lr + shared lr summed,
        # weight decay doubled, part_classification pulling the backbone
        # directly). Part-only parameters belong here; backbone fine-tuning
        # stays solely in the baseline optimizer.
        self._shared_parameters = ()
        part_groups: list[Mapping[str, Any]] = [
            {
                "params": list(components.parts.parameters()),
                "lr": float(self.config.get("learning_rate", 0.05)),
            }
        ]
        if self._shared_parameters:
            part_groups.append(
                {
                    "params": list(self._shared_parameters),
                    "lr": float(
                        self.config.get("shared_backbone_learning_rate", 0.01)
                    ),
                }
            )
        if bool(self.config.get("fixed_capacity_gates", False)):
            components.prototypes.gate_logits.requires_grad_(False)
            return {"part": part_groups}
        return {
            "part": part_groups,
            "gate": [
                {
                    "params": [components.prototypes.gate_logits],
                    "lr": float(
                        self.config.get("gate_learning_rate", 0.01)
                    ),
                    "weight_decay": 0.0,
                }
            ],
        }

    def shared_parameters(self) -> Sequence[nn.Parameter]:
        return self._shared_parameters

    @torch.no_grad()
    def after_optimizer_step(
        self,
        output: ModelOutput,
        batch: TrainingBatch,
        context: Mapping[str, Any],
    ) -> None:
        values = output.auxiliary.get("prototail")
        if not isinstance(values, Mapping):
            raise RuntimeError("ProtoTail output was not augmented")
        epoch = int(context["epoch"])
        total_epochs = int(context.get("total_epochs", epoch + 1))
        schedule_spec = context.get("schedule_spec")
        batch_size = int(batch.sample_ids.numel())
        parts = values["parts"][:batch_size].detach()
        logits = values["global_logits"][:batch_size].detach()
        labels = torch.as_tensor(batch.known_targets, device=parts.device).long()
        labeled = torch.as_tensor(
            batch.original_labeled_mask
            if batch.original_labeled_mask is not None
            else batch.labeled_mask,
            device=parts.device,
        ).bool()
        # Temporal Assignment Memory updates from epoch 1, BEFORE any bank
        # window opens, so assignments are already stable when the first
        # update_novel runs at epoch 30. Nothing below this line in the plain
        # (non-schedule, non-v3) path may return before the memory is updated.
        ta_stable: torch.Tensor | None = None
        if self._ta_enabled():
            full_logits_ta = values["global_logits"]
            if torch.is_tensor(full_logits_ta) and full_logits_ta.shape[0] % batch_size == 0:
                num_views_ta = full_logits_ta.shape[0] // batch_size
            else:
                num_views_ta = 1
            is_simgcd_ta = "student" in output.branches
            prob_logits = full_logits_ta
            if not is_simgcd_ta:
                full_parts_ta = values["parts"]
                if torch.is_tensor(full_parts_ta):
                    prob_logits = full_logits_ta + float(
                        self.config.get("part_weight", 0.5)
                    ) * self._components().prototypes(full_parts_ta)[0]
            probabilities_full = (
                prob_logits / float(self.config.get("temperature", 0.1))
            ).softmax(dim=-1)
            ta_stable = self._update_assignment_memory(
                batch,
                probabilities_full,
                num_views=num_views_ta,
                num_classes=full_logits_ta.shape[-1],
            )
        bank = self._components().prototypes
        known_class_count = int(context["num_known_classes"])
        v3_spec = context.get("v3_spec")

        if v3_spec is not None and v3_spec.continuous_novel_proto_ema:
            # Fix 1: continuous prototype EMA (ep 0..end, no ep 60 cutoff).
            # Known rows [0..K-1] update strictly from original labeled samples.
            # Novel rows [K..C-1] update strictly for pred >= K (NEVER overwrite known rows),
            # driven by part_scores softmax (plus consensus novel store in E3).
            base_mom = float(self.config.get("prototype_momentum", 0.99))
            kn_mom = 0.90 if epoch < 10 else base_mom
            if torch.any(labeled):
                bank.update_known(parts[labeled], labels[labeled], kn_mom)

            unlabeled = ~labeled
            if not torch.any(unlabeled):
                return
            if v3_spec.cluster_pseudo_enabled:
                eff_mask = torch.as_tensor(batch.labeled_mask, device=parts.device).bool()
                cons_nov = unlabeled & eff_mask & (labels >= known_class_count)
                if torch.any(cons_nov):
                    conf_ones = torch.ones(
                        int(cons_nov.sum().item()),
                        device=parts.device,
                        dtype=parts.dtype,
                    )
                    bank.update_novel(
                        parts[cons_nov],
                        labels[cons_nov],
                        conf_ones,
                        threshold=0.5,
                        momentum=base_mom,
                    )
                # Remaining unlabeled samples still use part_scores novel-only EMA
                rem_unlabeled = unlabeled & (~cons_nov)
            else:
                rem_unlabeled = unlabeled

            if torch.any(rem_unlabeled):
                temp = float(
                    context.get("baseline_student_temp", self.config.get("temperature", 0.1))
                )
                part_scores_v0 = values["part_scores"][:batch_size].detach()
                probs_p = (part_scores_v0[rem_unlabeled] / temp).softmax(dim=-1)
                conf_p, pred_p = probs_p.max(dim=-1)
                thr = float(v3_spec.novel_proto_ema_threshold)
                nov_sel = (pred_p >= known_class_count) & (conf_p >= thr)
                if torch.any(nov_sel):
                    bank.update_novel(
                        parts[rem_unlabeled][nov_sel],
                        pred_p[nov_sel],
                        conf_p[nov_sel],
                        threshold=thr - 1e-6,
                        momentum=base_mom,
                    )
            return

        if schedule_spec is not None:
            # Schedule-managed Prototype Known: active from epoch 0 with faster early EMA
            kn_mom = (
                float(schedule_spec.proto_known_early_momentum)
                if epoch < 10
                else float(schedule_spec.proto_known_momentum)
            )
            if torch.any(labeled):
                bank.update_known(parts[labeled], labels[labeled], kn_mom)

            mode = schedule_spec.proto_novel_mode
            if mode == "none":
                return
            unlabeled = ~labeled
            if not torch.any(unlabeled):
                return
            nv_mom = float(schedule_spec.proto_known_momentum)
            if mode == "d2_only":
                # Update novel prototype rows strictly from D2-promoted novel samples (no argmax+bank, no ep60 cutoff)
                eff_mask = torch.as_tensor(batch.labeled_mask, device=parts.device).bool()
                d2_mask = unlabeled & eff_mask & (labels >= known_class_count)
                if torch.any(d2_mask):
                    conf_ones = torch.ones(int(d2_mask.sum().item()), device=parts.device, dtype=parts.dtype)
                    bank.update_novel(
                        parts[d2_mask],
                        labels[d2_mask],
                        conf_ones,
                        threshold=0.5,
                        momentum=nv_mom,
                    )
                return
            if mode == "joint_ot":
                ot_q = context.get("last_ot_q_v0")
                if ot_q is not None and ot_q.shape[0] == int(unlabeled.sum().item()):
                    conf_q, pred_q = ot_q.max(dim=-1)
                    nov_sel = (pred_q >= known_class_count) & (conf_q >= 0.5)
                    if torch.any(nov_sel):
                        bank.update_novel(
                            parts[unlabeled][nov_sel],
                            pred_q[nov_sel],
                            conf_q[nov_sel],
                            threshold=0.49,
                            momentum=nv_mom,
                        )
                return
            return

        prototype_start = min(
            int(self.config.get("prototype_warmup_epochs", 30)),
            total_epochs - 1,
        )
        if epoch < prototype_start:
            return
        is_simgcd = "student" in output.branches
        known_end_epoch = self.config.get("known_prototype_end_epoch")
        if known_end_epoch is not None and epoch > int(known_end_epoch):
            return
        momentum = float(self.config.get("prototype_momentum", 0.99))

        if torch.any(labeled):
            bank.update_known(parts[labeled], labels[labeled], momentum)

        unlabeled = ~labeled
        if not torch.any(unlabeled):
            return
        class_count = logits.shape[-1]
        if not 0 <= known_class_count <= class_count:
            raise ValueError("Invalid known class count for ProtoTail")
        if epoch > int(self.config.get("novel_prototype_end_epoch", 60)):
            return
        # Full-view logits/parts: values hold every augmented view stacked, and
        # Temporal Assignment has to average over views before it updates the
        # per-image memory. Without --proto-ta only the first view is used,
        # exactly as before.
        full_logits = values["global_logits"]
        full_parts = values["parts"]
        if torch.is_tensor(full_logits) and full_logits.shape[0] % batch_size == 0:
            num_views = full_logits.shape[0] // batch_size
        else:
            num_views = 1
        if is_simgcd:
            full_prob_logits = full_logits
        else:
            bank_scores_full = bank(full_parts.detach())[0] if torch.is_tensor(full_parts) else bank(parts)[0]
            full_prob_logits = (
                full_logits
                + float(self.config.get("part_weight", 0.5)) * bank_scores_full
            )
        probabilities_full = (
            full_prob_logits / float(self.config.get("temperature", 0.1))
        ).softmax(dim=-1)
        if ta_stable is not None:
            # Temporal Assignment Memory: only the update_novel call reads the
            # stabilized assignment. BaCon losses and the native training
            # targets never see it.
            confidence, pseudo_labels = ta_stable.max(dim=-1)
        else:
            confidence, pseudo_labels = probabilities_full[:batch_size].max(dim=-1)
        if torch.any(unlabeled):
            audit("bank_route", batch, unlabeled, logits, confidence, pseudo_labels, float(self.config.get("pseudo_confidence", 0.7)))
            bank.update_novel(
                parts[unlabeled],
                pseudo_labels[unlabeled],
                confidence[unlabeled],
                threshold=float(self.config.get("pseudo_confidence", 0.7)),
                momentum=momentum,
            )

    def _ta_enabled(self) -> bool:
        return bool(self.config.get("proto_ta", False))

    def _assignment_memory_init(
        self,
        num_samples: int,
        num_classes: int,
        device: torch.device,
    ) -> None:
        if self.assignment_memory is None or self.assignment_memory.shape[0] < num_samples:
            self.assignment_memory = torch.zeros(
                (num_samples, num_classes), dtype=torch.float32, device=device
            )
            self.memory_initialized = torch.zeros(
                num_samples, dtype=torch.bool, device=device
            )

    @torch.no_grad()
    def _update_assignment_memory(
        self,
        batch: TrainingBatch,
        probabilities_full: torch.Tensor,
        *,
        num_views: int,
        num_classes: int,
    ) -> torch.Tensor:
        """Update the detached assignment memory and return the stabilized rows.

        - All views of a sample are averaged before the update; the historical
          v4 code only used the first view.
        - Duplicate sample ids inside a batch are scatter-averaged so each
          unique id is updated once per step.
        - q̄ <- rho*q̄ + (1-rho)*q for initialized ids, q̄ <- q otherwise.
        Returns a [batch_size, C] tensor of stabilized probabilities aligned to
        the first-view rows, so callers can `max(-1)` as before.
        """
        device = probabilities_full.device
        batch_size = int(batch.sample_ids.numel())
        sample_ids = batch.sample_ids.to(device).long().reshape(-1)
        rho = float(self.config.get("proto_ta_rho", 0.8))
        max_id = int(sample_ids.max().item()) + 1 if sample_ids.numel() else 1
        self._assignment_memory_init(max_id, num_classes, device)
        memory = self.assignment_memory
        initialized = self.memory_initialized

        # Average over views: probabilities_full is [num_views * B, C].
        view_probs = probabilities_full.reshape(num_views, batch_size, num_classes)
        per_image = view_probs.mean(dim=0)  # [B, C]

        uniq, inverse = torch.unique(sample_ids, return_inverse=True)
        summed = torch.zeros((uniq.numel(), num_classes), dtype=torch.float32, device=device)
        summed.index_add_(0, inverse, per_image.float())
        counts = torch.zeros(uniq.numel(), dtype=torch.float32, device=device)
        counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=torch.float32))
        averaged = summed / counts.clamp_min(1.0).unsqueeze(-1)

        was_initialized = initialized[uniq].clone()
        blended = torch.where(
            was_initialized.unsqueeze(-1),
            rho * memory[uniq] + (1.0 - rho) * averaged,
            averaged,
        )
        memory[uniq] = blended
        initialized[uniq] = True

        # Diagnostics (logging only; no decision reads these).
        if int(uniq.numel()) > 0:
            self._ta_diag = {
                "ta_unique_ids": float(uniq.numel()),
                "ta_repeated_ids": float(batch_size - uniq.numel()),
                "ta_newly_initialized": float((~was_initialized).sum().item()),
                "ta_mean_entropy": float(
                    (
                        -(blended.clamp_min(1e-8).log() * blended).sum(dim=-1).mean()
                    ).item()
                ),
            }
        return memory[sample_ids].reshape(batch_size, num_classes)

    def ta_diagnostics(self) -> dict[str, float]:
        return dict(self._ta_diag)

    def predict(self, output: ModelOutput) -> PredictionOutput:
        values = output.auxiliary.get("prototail")
        if not isinstance(values, Mapping):
            raise RuntimeError("ProtoTail output was not augmented")
        logits = values["global_logits"]
        part_scores = values["part_scores"]
        if not isinstance(logits, torch.Tensor) or not isinstance(
            part_scores, torch.Tensor
        ):
            raise TypeError("ProtoTail inference outputs must be tensors")

        parts = values["parts"]
        global_features = values["global_features"]
        if not isinstance(parts, torch.Tensor) or not isinstance(
            global_features, torch.Tensor
        ):
            raise TypeError("ProtoTail inference features must be tensors")
        part_classes = part_scores.argmax(dim=-1)
        feature_mode = self.config.get("eval_feature_mode", "original_parts_concat")
        if feature_mode == "original_parts_concat":
            # Per-class gate pooling: the whole point of class-conditioned
            # capacity is that head classes keep more slots open than tail
            # classes. Pooling with gates.mean(dim=0) (old behaviour)
            # discarded that structure entirely — Full and Full_wo_Tail
            # evaluated with the SAME fixed mask, so the ablation could not
            # show anything. Per-class soft gates keep the head/tail
            # contrast inside the KMeans feature space (normalization makes
            # the per-class scale shift mild for clustering).
            bank = self._components().prototypes
            gates_all = bank.gates()
            gates = gates_all[part_classes]
            pooled_parts = (parts * gates.unsqueeze(-1)).sum(dim=1)
            pooled_parts = pooled_parts / gates.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-6)
            global_for_eval = F.normalize(global_features, dim=-1)
            part_for_eval = F.normalize(pooled_parts, dim=-1)
        elif feature_mode == "legacy_concat":
            gates = self._components().prototypes.gates()[part_classes]
            pooled_parts = (parts * gates.unsqueeze(-1)).sum(dim=1)
            pooled_parts = pooled_parts / gates.sum(dim=-1, keepdim=True).clamp_min(
                1e-6
            )
            global_for_eval, part_for_eval = global_features, pooled_parts
        else:
            raise ValueError(f"Unknown eval_feature_mode: {feature_mode}")
        features = F.normalize(
            torch.cat((global_for_eval, part_for_eval), dim=-1),
            dim=-1,
        )
        return PredictionOutput(class_ids=None, features=features)

    def evaluation_diagnostics(
        self,
        output: ModelOutput,
    ) -> Mapping[str, torch.Tensor]:
        values = output.auxiliary.get("prototail")
        if not isinstance(values, Mapping):
            raise RuntimeError("ProtoTail output was not augmented")
        global_logits = values["global_logits"]
        part_scores = values["part_scores"]
        if not isinstance(global_logits, torch.Tensor) or not isinstance(
            part_scores, torch.Tensor
        ):
            raise TypeError("ProtoTail diagnostic logits must be tensors")
        fused_logits = global_logits + float(
            self.config.get("part_weight", 0.5)
        ) * part_scores
        return {
            "fused": fused_logits.argmax(dim=-1),
            "global": global_logits.argmax(dim=-1),
        }

    def diagnostic_features(
        self,
        output: ModelOutput,
    ) -> Mapping[str, torch.Tensor]:
        """KMeans decomposition: global-only and part-only features for exact part-boost attribution."""
        values = output.auxiliary.get("prototail")
        if not isinstance(values, Mapping):
            raise RuntimeError("ProtoTail output was not augmented")
        global_features = values.get("global_features")
        parts = values.get("parts")
        part_scores = values.get("part_scores")
        if not isinstance(global_features, torch.Tensor):
            raise TypeError("ProtoTail diagnostic features must be tensors")
        out_feats: dict[str, torch.Tensor] = {
            "global_kmeans": F.normalize(global_features.float(), dim=-1),
        }
        if isinstance(parts, torch.Tensor) and isinstance(part_scores, torch.Tensor):
            bank = self._components().prototypes
            gates = bank.gates()[part_scores.argmax(dim=-1)]
            pooled = (parts.float() * gates.float().unsqueeze(-1)).sum(dim=1)
            pooled = pooled / gates.float().sum(dim=-1, keepdim=True).clamp_min(1e-6)
            out_feats["part_kmeans"] = F.normalize(pooled, dim=-1)
        return out_feats
