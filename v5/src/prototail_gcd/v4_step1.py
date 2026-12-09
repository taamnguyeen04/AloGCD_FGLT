"""V4 Step-1 Anti-Collapse & Baseline Comparison Suite (prototail_v4_step1_collapse).

Implements 4 clean controlled experiments on top of e1_bacon (BaCon + GlobalEMATeacher,
no ProtoTail parts, no pseudo-labeling) plus real-time Rank / Known-Subspace audit:

  - m1_lpft  : BaCon + Teacher + LP-FT head warmup (freeze Block 11 for first 5 epochs,
               then unfreeze with backbone_lr_scale=0.2 and 3-epoch linear ramp).
  - m2_full  : M1 + full-space feature distillation to frozen ep0 DINOv2 (no gate, no P_orth).
  - m2_gated : M1 + Known-distance-gated feature distillation to frozen ep0 DINOv2
               (zero-oracle gate calibrated strictly from labeled Known D_L centroids in ep0).
  - b_bia    : BaCon + Teacher + BIA (Bures-Isotropy Alignment, ICLR 2026: maximize nuclear
               norm of stacked L2-normalized class tokens per view).

Also provides:
  - PretrainedBlock11Anchor: lightweight (~7M param) frozen copy of pretrained Block 11 + norm
    reusing TrainingEngine's already-computed shared_frozen_tokens (blocks 0..10).
  - compute_rank_and_subspace_audit: logs EffRank (PR), E_in_KnSpan (Kn/Nov), and cos_to_ep0
    at ep 1, 2, 5 and every eval_interval.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from prototail_gcd.models.dino_backbone import _iter_blocks, forward_frozen_trunk
from prototail_gcd.schedules import _unpack_dist_batch
from prototail_gcd.training.engine import autocast_cuda


@dataclass(frozen=True)
class V4Spec:
    name: str
    short_id: str
    description: str
    head_warmup_epochs: int
    backbone_lr_scale: float
    backbone_ramp_epochs: int
    ep0_distill_mode: str  # "off" | "full" | "gated"
    ep0_distill_weight: float
    gate_sharpness: float
    gate_percentile: float
    use_orth_proj: bool
    bia_weight: float
    eval_kmeans_restarts: int


V4_MODES: dict[str, V4Spec] = {
    "m1_lpft": V4Spec(
        name="m1_lpft",
        short_id="m1-lpft",
        description="M1: BaCon + Teacher + LP-FT (5-ep head warmup, backbone_lr_scale=0.2, 3-ep ramp)",
        head_warmup_epochs=5,
        backbone_lr_scale=0.2,
        backbone_ramp_epochs=3,
        ep0_distill_mode="off",
        ep0_distill_weight=0.0,
        gate_sharpness=12.0,
        gate_percentile=25.0,
        use_orth_proj=False,
        bia_weight=0.0,
        eval_kmeans_restarts=5,
    ),
    "m2_full": V4Spec(
        name="m2_full",
        short_id="m2-full",
        description="M2-full: M1 (LP-FT) + uniform full-space feature distillation to ep0 DINOv2 (no gate)",
        head_warmup_epochs=5,
        backbone_lr_scale=0.2,
        backbone_ramp_epochs=3,
        ep0_distill_mode="full",
        ep0_distill_weight=1.0,
        gate_sharpness=12.0,
        gate_percentile=25.0,
        use_orth_proj=False,
        bia_weight=0.0,
        eval_kmeans_restarts=5,
    ),
    "m2_gated": V4Spec(
        name="m2_gated",
        short_id="m2-gated",
        description="M2-gated: M1 (LP-FT) + Known-distance-gated feature distillation to ep0 DINOv2 (zero-oracle D_L gate)",
        head_warmup_epochs=5,
        backbone_lr_scale=0.2,
        backbone_ramp_epochs=3,
        ep0_distill_mode="gated",
        ep0_distill_weight=1.5,
        gate_sharpness=12.0,
        gate_percentile=25.0,
        use_orth_proj=False,
        bia_weight=0.0,
        eval_kmeans_restarts=5,
    ),
    "b_bia": V4Spec(
        name="b_bia",
        short_id="b-bia",
        description="BIA Baseline (ICLR 2026): BaCon + Teacher + nuclear-norm Bures-Isotropy Alignment loss",
        head_warmup_epochs=0,
        backbone_lr_scale=1.0,
        backbone_ramp_epochs=1,
        ep0_distill_mode="off",
        ep0_distill_weight=0.0,
        gate_sharpness=12.0,
        gate_percentile=25.0,
        use_orth_proj=False,
        bia_weight=1.0,
        eval_kmeans_restarts=5,
    ),
}

V4_ALIASES: dict[str, str] = {
    "m1": "m1_lpft",
    "m1_lpft": "m1_lpft",
    "m1-lpft": "m1_lpft",
    "lpft": "m1_lpft",
    "lp-ft": "m1_lpft",
    "m2_full": "m2_full",
    "m2-full": "m2_full",
    "m2full": "m2_full",
    "m2_gated": "m2_gated",
    "m2-gated": "m2_gated",
    "m2gated": "m2_gated",
    "m2": "m2_gated",
    "b_bia": "b_bia",
    "b-bia": "b_bia",
    "bia": "b_bia",
    "bacon-bia": "b_bia",
    "bacon_bia": "b_bia",
}


def resolve_v4_mode(raw: str | None) -> V4Spec | None:
    if raw is None:
        return None
    key = str(raw).strip().lower()
    if not key or key in ("none", "off"):
        return None
    canon = V4_ALIASES.get(key)
    if canon is None:
        valid = ", ".join(sorted(V4_MODES))
        raise ValueError(f"Unknown --v4-mode {raw!r}; expected one of: {valid}")
    return V4_MODES[canon]


class PretrainedBlock11Anchor(nn.Module):
    """Frozen pretrained tail (blocks >= finetune_from_block + norm) for zero-overhead ep0 reference.

    Reuses the frozen trunk tokens (blocks 0..10) already computed inside TrainingEngine.
    Also holds zero-oracle labeled Known centroids C_0, orthonormal basis Q_0, and
    cross-validated Known similarity threshold tau_kn computed strictly from D_L.
    """

    def __init__(self, pretrained_backbone: nn.Module, finetune_from_block: int = 11) -> None:
        super().__init__()
        self.finetune_from_block = int(finetune_from_block)
        self.tail_blocks = nn.ModuleList(
            [
                copy.deepcopy(blk)
                for idx, blk in enumerate(_iter_blocks(pretrained_backbone))
                if idx >= self.finetune_from_block
            ]
        )
        self.norm = copy.deepcopy(pretrained_backbone.norm)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

        # Calibration buffers populated from D_L before epoch 0
        self.register_buffer("known_centroids", torch.empty(0))
        self.register_buffer("known_basis_q", torch.empty(0))
        self.tau_kn: float = 0.55
        self.known_median_sim: float = 0.65
        self.calibrated: bool = False

    def train(self, mode: bool = True):  # keep permanently in eval mode
        return super().train(False)

    @torch.no_grad()
    def forward_from_tokens(self, frozen_tokens: torch.Tensor) -> torch.Tensor:
        x = frozen_tokens
        for blk in self.tail_blocks:
            x = blk(x)
        x = self.norm(x)
        return F.normalize(x[:, 0].float(), dim=-1)

    @torch.no_grad()
    def calibrate_from_labeled(
        self,
        model: nn.Module,
        dist_loader: Any,
        device: torch.device,
        *,
        n_known: int,
        gate_percentile: float = 25.0,
        use_fp16: bool = True,
    ) -> dict[str, float]:
        """Compute known_centroids C_0, orthonormal basis Q_0, and cross-validated tau_kn strictly from D_L."""
        was_training = model.training
        model.eval()
        feats_lab: list[torch.Tensor] = []
        targets_lab: list[torch.Tensor] = []

        bb_trunk = getattr(model, "classification_backbone", getattr(model, "contrastive_backbone", None))
        assert bb_trunk is not None, "Expected BaConNetwork backbone"

        for raw_batch in dist_loader:
            images, targets_np, labeled_np, _ = _unpack_dist_batch(raw_batch)
            if not np.any(labeled_np):
                continue
            lmask_t = torch.as_tensor(labeled_np, dtype=torch.bool)
            imgs_l = images[lmask_t].to(device, non_blocking=True)
            with autocast_cuda(enabled=(use_fp16 and device.type == "cuda")):
                ft = forward_frozen_trunk(bb_trunk, imgs_l, finetune_from_block=self.finetune_from_block)
                f0 = self.forward_from_tokens(ft)
            feats_lab.append(f0.float().cpu())
            targets_lab.append(torch.as_tensor(targets_np[labeled_np], dtype=torch.long))

        if was_training:
            model.train()

        if not feats_lab:
            raise RuntimeError("No labeled samples found in distribution_loader for ep0 anchor calibration")

        x_lab = torch.cat(feats_lab, dim=0)  # [N_L, D], unit-norm
        y_lab = torch.cat(targets_lab, dim=0)
        d = x_lab.shape[1]

        # Full D_L centroids for inference-time gating & Q_0 basis
        cents_full = torch.zeros((n_known, d), dtype=torch.float32)
        cents_a = torch.zeros((n_known, d), dtype=torch.float32)
        cents_b = torch.zeros((n_known, d), dtype=torch.float32)
        valid_mask = torch.zeros(n_known, dtype=torch.bool)
        idx_a_all: list[torch.Tensor] = []
        idx_b_all: list[torch.Tensor] = []

        cv_gen = torch.Generator().manual_seed(0)
        for c in range(n_known):
            idx = torch.nonzero(y_lab == c, as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            valid_mask[c] = True
            cents_full[c] = F.normalize(x_lab[idx].mean(dim=0, keepdim=True), dim=-1)[0]
            if idx.numel() >= 2:
                perm = torch.randperm(idx.numel(), generator=cv_gen)
                idx_shuf = idx[perm]
                half = idx_shuf.numel() // 2
                ia, ib = idx_shuf[:half], idx_shuf[half:]
                cents_a[c] = F.normalize(x_lab[ia].mean(dim=0, keepdim=True), dim=-1)[0]
                cents_b[c] = F.normalize(x_lab[ib].mean(dim=0, keepdim=True), dim=-1)[0]
                idx_a_all.append(ia)
                idx_b_all.append(ib)
            else:
                cents_a[c] = cents_full[c]
                cents_b[c] = cents_full[c]

        # Out-of-sample cross-validated max similarity of true Known samples to Known centroids
        cross_sims: list[torch.Tensor] = []
        if idx_a_all and idx_b_all:
            ia_cat = torch.cat(idx_a_all)
            ib_cat = torch.cat(idx_b_all)
            cross_sims.append((x_lab[ib_cat] @ cents_a[valid_mask].T).max(dim=1).values)
            cross_sims.append((x_lab[ia_cat] @ cents_b[valid_mask].T).max(dim=1).values)
        if cross_sims:
            sims_np = torch.cat(cross_sims).numpy()
        else:
            sims_np = (x_lab @ cents_full[valid_mask].T).max(dim=1).values.numpy()

        self.tau_kn = float(np.percentile(sims_np, float(gate_percentile)))
        self.known_median_sim = float(np.median(sims_np))

        c_valid = cents_full[valid_mask]
        q_mat, _ = torch.linalg.qr(c_valid.T, mode="reduced")  # [D, K_valid]
        self.known_centroids = c_valid.to(device)
        self.known_basis_q = q_mat.to(device)
        self.calibrated = True

        stats = {
            "n_labeled": int(x_lab.shape[0]),
            "n_known_valid": int(valid_mask.sum().item()),
            "tau_kn": round(self.tau_kn, 4),
            "known_median_sim": round(self.known_median_sim, 4),
            "gate_percentile": float(gate_percentile),
        }
        print(
            f"[V4 EP0 ANCHOR] Calibrated strictly on D_L (N_L={stats['n_labeled']}, K={stats['n_known_valid']}): "
            f"tau_kn(p{gate_percentile:.0f})={self.tau_kn:.4f} | median_kn_sim={self.known_median_sim:.4f}",
            flush=True,
        )
        return stats

    @torch.no_grad()
    def compute_gate(
        self,
        f0: torch.Tensor,
        labeled_mask: torch.Tensor,
        num_views: int,
        *,
        sharpness: float = 12.0,
    ) -> torch.Tensor:
        """Zero-oracle soft novel-ness gate g(x) in [0, 1] computed in frozen ep0 space.

        - Explicitly labeled Known samples get g = 0.0 (free to sharpen Old).
        - Unlabeled samples get g = sigmoid(-sharpness * (max_k cos(f0, mu_k) - tau_kn)):
          low (~0.1-0.2) for unlabeled Known, high (~0.95+) for Novel / Novel-Few!
        """
        assert self.calibrated, "Call calibrate_from_labeled before compute_gate"
        with autocast_cuda(enabled=False):
            sim_kn = (f0.float() @ self.known_centroids.float().T).max(dim=1).values
            gate = torch.sigmoid(-float(sharpness) * (sim_kn - float(self.tau_kn)))
            lab_rep = labeled_mask.bool().repeat(num_views)
            gate = torch.where(lab_rep, torch.zeros_like(gate), gate)
        return gate


def bia_nuclear_norm_loss(features: torch.Tensor, num_views: int) -> torch.Tensor:
    """Bures-Isotropy Alignment (BIA, ICLR 2026) surrogate: maximize nuclear norm of L2-normalized class tokens.

    Computed per augmented view [B, D] and averaged over views so identical-image view pairs
    do not artificially penalize intra-pair alignment. Uses smooth Gram eigenvalues in strict FP32
    sqrt(clamp(eigvalsh(Z Z^T), 0) + eps) for guaranteed finite, NaN-free gradients under AMP.
    """
    with autocast_cuda(enabled=False):
        z = F.normalize(features.float(), dim=-1)
        views = z.chunk(num_views, dim=0)
        total = z.new_zeros(())
        for v in views:
            b, d = v.shape
            if b <= 1:
                continue
            gram = v @ v.T  # [B, B], strict FP32 symmetric PSD, trace = B
            eigs = torch.linalg.eigvalsh(gram).clamp_min(0.0)
            nuc_norm = torch.sqrt(eigs + 1e-6).sum()
            upper = float((b * min(b, d)) ** 0.5)
            total = total + (1.0 - nuc_norm / max(upper, 1e-6))
        return total / float(max(len(views), 1))


def ep0_feature_distill_loss(
    student_features: torch.Tensor,
    ep0_features: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
    known_basis_q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine feature distillation to frozen ep0 DINOv2 (optional gating and optional P_orth)."""
    with autocast_cuda(enabled=False):
        s = F.normalize(student_features.float(), dim=-1)
        t = F.normalize(ep0_features.float().detach(), dim=-1)
        if known_basis_q is not None and known_basis_q.numel() > 0:
            q = known_basis_q.to(device=s.device, dtype=torch.float32)
            s_orth = s - (s @ q) @ q.T
            t_orth = t - (t @ q) @ q.T
            s_orth = F.normalize(s_orth, dim=-1, eps=1e-6)
            t_orth = F.normalize(t_orth, dim=-1, eps=1e-6)
            cos_sim = (s_orth * t_orth).sum(dim=-1)
        else:
            cos_sim = (s * t).sum(dim=-1)
        per_sample = 1.0 - cos_sim
        if sample_weights is not None:
            w = sample_weights.to(device=per_sample.device, dtype=torch.float32).detach()
            loss = (w * per_sample).mean()
        else:
            loss = per_sample.mean()
        return loss, cos_sim.detach().mean()


class LPFTController:
    """Manages LP-FT warmup (freeze Block 11 for first E_warm epochs) + lower backbone LR ramp."""

    def __init__(
        self,
        optimizers: dict[str, torch.optim.Optimizer],
        *,
        head_warmup_epochs: int,
        backbone_lr_scale: float,
        backbone_ramp_epochs: int,
        total_epochs: int,
        min_lr_ratio: float,
    ) -> None:
        self.optimizers = optimizers
        self.head_warmup_epochs = max(0, int(head_warmup_epochs))
        self.backbone_lr_scale = float(backbone_lr_scale)
        self.backbone_ramp_epochs = max(1, int(backbone_ramp_epochs))
        self.total_epochs = max(1, int(total_epochs))
        self.min_lr_ratio = float(min_lr_ratio)

        # Snapshot original base LR and weight_decay of every param group
        self._orig_groups: list[tuple[dict[str, Any], float, float]] = []
        for opt in self.optimizers.values():
            for grp in opt.param_groups:
                self._orig_groups.append((grp, float(grp["lr"]), float(grp.get("weight_decay", 0.0))))

    def apply_epoch(self, epoch: int) -> dict[str, float]:
        """Set exact requires_grad, LR, and weight_decay at the start of `epoch` (0-indexed)."""
        import math

        # Standard cosine factor at epoch `epoch` matching CosineAnnealingLR(T_max=total_epochs)
        cos_factor = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (
            1.0 + math.cos(math.pi * min(epoch, self.total_epochs) / float(self.total_epochs))
        )
        bb_frozen = epoch < self.head_warmup_epochs
        if bb_frozen:
            bb_mult = 0.0
        else:
            ramp_step = epoch - self.head_warmup_epochs + 1
            ramp = min(1.0, float(ramp_step) / float(self.backbone_ramp_epochs))
            bb_mult = self.backbone_lr_scale * ramp

        head_lr_report = 0.0
        bb_lr_report = 0.0
        for grp, base_lr, orig_wd in self._orig_groups:
            role = grp.get("role", "head")
            if role == "backbone":
                if bb_frozen:
                    grp["lr"] = 0.0
                    grp["weight_decay"] = 0.0
                    for p in grp["params"]:
                        p.requires_grad = False
                else:
                    grp["lr"] = base_lr * cos_factor * bb_mult
                    grp["weight_decay"] = orig_wd
                    for p in grp["params"]:
                        p.requires_grad = True
                bb_lr_report = float(grp["lr"])
            else:
                grp["lr"] = base_lr * cos_factor
                grp["weight_decay"] = orig_wd
                for p in grp["params"]:
                    p.requires_grad = True
                head_lr_report = float(grp["lr"])
        return {"head_lr": head_lr_report, "backbone_lr": bb_lr_report, "bb_frozen": float(bb_frozen)}


@torch.no_grad()
def compute_rank_and_subspace_audit(
    model: nn.Module,
    test_loader: Any,
    dist_loader: Any,
    device: torch.device,
    *,
    n_known: int,
    ep0_anchor: PretrainedBlock11Anchor | None = None,
    use_fp16: bool = True,
) -> dict[str, float]:
    """Fast (~2s) real-time geometric audit: EffRank (PR), E_in_KnSpan(Kn/Nov), and cos_to_ep0 on cl & ce."""
    was_training = model.training
    model.eval()
    ft_block = int(getattr(model, "finetune_from_block", 11))
    bb_trunk = getattr(model, "classification_backbone", getattr(model, "contrastive_backbone", None))

    def _collect_split(loader: Any, only_labeled: bool = False):
        cl_l, ce_l, f0_l, y_l = [], [], [], []
        for raw_batch in loader:
            if only_labeled:
                imgs, targets_np, labeled_np, _ = _unpack_dist_batch(raw_batch)
                if not np.any(labeled_np):
                    continue
                imgs = imgs[torch.as_tensor(labeled_np, dtype=torch.bool)]
                targets_arr = np.asarray(targets_np[labeled_np], dtype=np.int64)
            else:
                if isinstance(raw_batch, (tuple, list)):
                    imgs, raw_targets = raw_batch[0], raw_batch[1]
                else:
                    imgs, raw_targets = raw_batch.images, raw_batch.targets
                targets_arr = (
                    raw_targets.long().cpu().numpy()
                    if torch.is_tensor(raw_targets)
                    else np.asarray(raw_targets, dtype=np.int64)
                )
            imgs_gpu = imgs.to(device, non_blocking=True)
            with autocast_cuda(enabled=(use_fp16 and device.type == "cuda")):
                ft = forward_frozen_trunk(bb_trunk, imgs_gpu, finetune_from_block=ft_block)
                out = model(imgs_gpu, include_projection=False, frozen_tokens=ft)
                cl_f = F.normalize(out.branches["contrastive"].global_features.float(), dim=-1)
                ce_f = F.normalize(out.branches["classification"].global_features.float(), dim=-1)
                if ep0_anchor is not None:
                    f0 = ep0_anchor.forward_from_tokens(ft)
                    f0_l.append(f0.cpu().numpy().astype(np.float32))
            cl_l.append(cl_f.cpu().numpy().astype(np.float32))
            ce_l.append(ce_f.cpu().numpy().astype(np.float32))
            y_l.append(targets_arr)
        return (
            np.concatenate(cl_l, axis=0),
            np.concatenate(ce_l, axis=0),
            np.concatenate(f0_l, axis=0) if f0_l else None,
            np.concatenate(y_l, axis=0),
        )

    lab_cl, lab_ce, _, lab_y = _collect_split(dist_loader, only_labeled=True)
    te_cl, te_ce, te_f0, te_y = _collect_split(test_loader, only_labeled=False)

    if was_training:
        model.train()

    def _branch_stats(x_te: np.ndarray, x_lab: np.ndarray, f0: np.ndarray | None) -> dict[str, float]:
        x = x_te.astype(np.float64)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        mv = x.mean(axis=0)
        xc = x - mv[None, :]
        cov = (xc.T @ xc) / float(len(x))
        eigs = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        pr = float((eigs.sum() ** 2) / max((eigs ** 2).sum(), 1e-12))
        top10 = float(eigs[-10:].sum() / max(eigs.sum(), 1e-12))

        xl = x_lab.astype(np.float64)
        xl = xl / np.maximum(np.linalg.norm(xl, axis=1, keepdims=True), 1e-8)
        cents = []
        for c in range(n_known):
            m = lab_y == c
            if np.any(m):
                mc = xl[m].mean(axis=0)
                cents.append(mc / max(np.linalg.norm(mc), 1e-8))
        Q, _ = np.linalg.qr(np.array(cents).T)
        kn_m = te_y < n_known
        nov_m = ~kn_m
        e_kn = float(np.sum((x[kn_m] @ Q) ** 2, axis=1).mean()) * 100.0 if np.any(kn_m) else 0.0
        e_nov = float(np.sum((x[nov_m] @ Q) ** 2, axis=1).mean()) * 100.0 if np.any(nov_m) else 0.0
        cos0 = float((x * f0.astype(np.float64)).sum(axis=1).mean()) if f0 is not None else -1.0
        return {
            "eff_rank": round(pr, 1),
            "top10_pct": round(top10 * 100.0, 1),
            "e_kn_pct": round(e_kn, 1),
            "e_nov_pct": round(e_nov, 1),
            "cos_ep0": round(cos0, 4),
        }

    s_cl = _branch_stats(te_cl, lab_cl, te_f0)
    s_ce = _branch_stats(te_ce, lab_ce, te_f0)
    return {
        "cl_eff_rank": s_cl["eff_rank"],
        "cl_top10_pct": s_cl["top10_pct"],
        "cl_e_kn_pct": s_cl["e_kn_pct"],
        "cl_e_nov_pct": s_cl["e_nov_pct"],
        "cl_cos_ep0": s_cl["cos_ep0"],
        "ce_eff_rank": s_ce["eff_rank"],
        "ce_e_kn_pct": s_ce["e_kn_pct"],
        "ce_e_nov_pct": s_ce["e_nov_pct"],
        "ce_cos_ep0": s_ce["cos_ep0"],
    }
