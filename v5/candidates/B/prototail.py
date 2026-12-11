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
        # A row is semantic only after its first evidence-backed write.
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))
        self.register_buffer("pending_mass", torch.zeros(num_classes, dtype=torch.float32))
        self.register_buffer("pending_sum", torch.zeros(num_classes, num_slots, feature_dim, dtype=torch.float32))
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
        # P0 has no capacity budget: all three slots contribute smoothly.
        g = gates.to(dtype=similarities.dtype)
        scores = (similarities * g.unsqueeze(0)).sum(dim=-1)
        scores = scores / g.sum(dim=-1).unsqueeze(0).clamp_min(1e-6)
        # Missing local evidence is neutral in fused inference, not random.
        scores = scores.masked_fill(~self.initialized.unsqueeze(0), 0.0)
        return scores, similarities, gates

    @torch.no_grad()
    def update_evidence(self, parts, weights, momentum, source, min_mass=0.5):
        # weights: [B,C], original GT one-hot or detached teacher responsibility.
        parts, weights = parts.float(), weights.float()
        mass = weights.sum(0)
        sums = torch.einsum("bc,bmd->cmd", weights, parts)
        if source == 1:
            unseen = ~self.initialized
            self.pending_mass[unseen] += mass[unseen]
            self.pending_sum[unseen] += sums[unseen]
            mass = torch.where(unseen, self.pending_mass, mass)
            sums = torch.where(unseen[:,None,None], self.pending_sum, sums)
            # Few classes can accumulate fractional evidence across batches;
            # initialized rows need not reach the bootstrap mass on every visit.
            active = torch.where(unseen, mass >= min_mass, mass >= 0.05)
        else:
            active = mass >= min_mass
        centroids = F.normalize(sums / mass.clamp_min(1e-8)[:,None,None], dim=-1)
        active = active & (centroids.norm(dim=-1).amin(dim=-1) > 0.5)
        ids = active.nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            return
        old = self.prototypes[ids].float()
        new = centroids[ids]
        eta = torch.full_like(mass[ids], 1.0 - momentum)
        if source == 1:
            eta = eta * mass[ids].clamp(0.0, 1.0)
        eta = eta[:,None,None]
        mixed = F.normalize((1.0 - eta) * old + eta * new, dim=-1)
        mixed = torch.where(self.initialized[ids,None,None], mixed, new)
        self.prototypes[ids] = mixed.to(self.prototypes.dtype)
        self.initialized[ids] = True
        self.pending_mass[ids] = 0.0
        self.pending_sum[ids] = 0.0
        for cid in ids.tolist():
            audit("wrote", source, cid)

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
        if bool(self.config.get("detach_part_backbone", False)):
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

    @staticmethod
    def _improved_teacher(context, logits, batch_size):
        # This experiment is R2, so its existing EMA teacher must be present.
        teacher = context.get("teacher_logits")
        if not torch.is_tensor(teacher) or teacher.shape != logits.shape:
            raise RuntimeError("Improved P0 requires R2 EMA logits for every view")
        if logits.shape[0] != 2 * batch_size:
            raise RuntimeError("Improved P0 expects exactly two stacked views")
        return (teacher.detach().float() / 0.1).softmax(-1).reshape(2, batch_size, -1)

    def _improved_local_loss(self, values, labels, labeled, context):
        scores = values["part_scores"].float()
        batch_size = labels.numel()
        epoch = int(context["epoch"])
        bank = self._components().prototypes
        active = bank.initialized
        zero = scores.sum() * 0.0
        q = self._improved_teacher(context, values["global_logits"], batch_size)
        ramp = max(0.0, min(1.0, (epoch - 9) / 10.0))
        sup = unsup = prior = zero
        # Invalid classes are excluded from local categorical supervision only.
        # A teacher target on a missing row must not be reassigned to Known.
        if ramp > 0 and int(active.sum().item()) >= 2:
            s = scores.reshape(2, batch_size, -1)[..., active] / 0.1
            logp = F.log_softmax(s, dim=-1)
            valid_ids = active.nonzero(as_tuple=True)[0]
            target_match = labels[:,None] == valid_ids[None,:]
            keep = labeled & target_match.any(-1)
            if keep.any():
                sup = -(logp[:,keep] * target_match[keep].float().unsqueeze(0)).sum(-1).mean()
            # Opposite-view teacher targets. Keep original valid probability mass.
            # Divide by all unlabeled visits, NOT by accepted mass (no forced Known target).
            u = ~labeled
            if u.any():
                target = q.flip(0)[:,u][...,active]
                agreement = (q[0,u] * q[1,u]).clamp_min(0).sqrt().sum(-1).clamp(0,1)
                # Do not hard-reject low confidence unlabeled training examples.
                reliability = 0.25 + 0.75 * agreement
                unsup = (-(target * logp[:,u]).sum(-1) * reliability.unsqueeze(0)).mean()
            # Match the local marginal to BaCon's TRAINING estimate, never true novel counts.
            freq = context.get("estimated_frequencies")
            if freq is None:
                raise RuntimeError("Missing native estimated frequencies")
            f = torch.as_tensor(freq, device=scores.device, dtype=torch.float32).detach()[active]
            f = f.clamp_min(1e-8); f = f / f.sum()
            marginal = logp.exp().mean((0,1)).clamp_min(1e-8)
            prior = (f * (f.log() - marginal.log())).sum()
        cat = ramp * (0.35 * sup + 0.65 * unsup + 0.1 * prior)
        return {"part_classification": cat, "local_sup": sup,
                "local_distill": unsup, "local_prior": prior,
                "local_ramp": scores.new_tensor(ramp),
                "valid_novel_rows": active[int(context["num_known_classes"]):].sum().float()}

    @torch.no_grad()
    def _improved_bank_step(self, values, batch, context, labels, labeled):
        bank = self._components().prototypes
        epoch = int(context["epoch"])
        k = int(context["num_known_classes"])
        c = bank.num_classes
        b = labels.numel()
        # Average same-slot descriptors over the two views before aggregating.
        parts = F.normalize(values["parts"].detach().float().reshape(2,b,bank.num_slots,-1).mean(0), dim=-1)
        w = parts.new_zeros((b,c))
        if labeled.any():
            assert ((labels[labeled] >= 0) & (labels[labeled] < k)).all()
            w[labeled] = F.one_hot(labels[labeled], c).float()
        momentum = 0.95 if epoch < 20 else 0.99
        bank.update_evidence(parts, w, momentum, source=0)
        if epoch < 5 or not (~labeled).any():
            return
        q = self._improved_teacher(context, values["global_logits"], b)
        # Agreement across augmentations, not feedback from the local bank.
        product = (q[0] * q[1]).clamp_min(0).sqrt()
        agreement = product.sum(-1).clamp(0,1)
        consensus = product / product.sum(-1, keepdim=True).clamp_min(1e-8)
        confidence, destination = consensus.max(-1)
        novel_mass = consensus[:,k:].sum(-1)
        accept = (~labeled) & (destination >= k) & (novel_mass >= 0.7) & (agreement >= 0.5)
        top_values, top_ids = consensus[:,k:].topk(min(2,c-k), dim=-1)
        weights = top_values * (top_values >= 0.15) * agreement[:,None] * accept[:,None]
        w = parts.new_zeros((b,c))
        w.scatter_(1, top_ids + k, weights)
        # Fractional votes are not renormalized to 1; weak evidence stays weak.
        bank.update_evidence(parts, w, momentum, source=1, min_mass=0.75)
        # Existing audit schema is top-1 only. Actual multi-row writes are logged by wrote().
        audit("bank_route", batch, ~labeled, values["global_logits"][:b],
              w.max(-1).values, destination, 0.0)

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

        if is_simgcd or v3_spec is not None or context.get("schedule_spec") is not None:
            raise RuntimeError("This patch is only for Wave-1 R2 + P0")
        losses.update(self._improved_local_loss(values, labels, labeled, context))

        gates = values["gates"]
        use_fixed_gates = bool(v3_spec is not None and v3_spec.fixed_capacity_gates)
        gate_regularization = logits.sum() * 0.0
        if (not use_fixed_gates) and (is_simgcd or has_labeled):
            gate_regularization = F.relu(
                1.0 - gates.sum(dim=-1)
            ).mean()  # outer weight is already 0.05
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
        if is_simgcd:
            losses["aux_fused"] = losses["part_classification"]
            losses["gate"] = losses["gate_regularization"]
            if capacity_weight > 0:
                losses["dist_gate"] = capacity_loss
        else:
            losses["local_objective"] = losses["part_classification"]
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
        if self.config.get("proto_ta") or self.config.get("proto_ca"):
            raise RuntimeError("Improved P0 must not enable legacy TA/CA")
        self._improved_bank_step(values, batch, context, labels, labeled)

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
        active = self._components().prototypes.initialized
        rank_scores = part_scores.masked_fill(~active.unsqueeze(0), -float("inf")) if active.any() else part_scores
        part_classes = rank_scores.argmax(dim=-1)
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
            active = bank.initialized
            rank_scores = part_scores.masked_fill(~active.unsqueeze(0), -float("inf")) if active.any() else part_scores
            gates = bank.gates()[rank_scores.argmax(dim=-1)]
            pooled = (parts.float() * gates.float().unsqueeze(-1)).sum(dim=1)
            pooled = pooled / gates.float().sum(dim=-1, keepdim=True).clamp_min(1e-6)
            out_feats["part_kmeans"] = F.normalize(pooled, dim=-1)
        return out_feats
