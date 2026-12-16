"""BaCon adapter preserving the two-branch baseline objectives."""

from typing import Any, Mapping, Sequence

import numpy as np
from prototail_gcd.diagnostics import audit
import torch
import torch.nn as nn
import torch.nn.functional as F

from prototail_gcd.baselines.bacon.losses import (
    distribution_logit_adjustment,
    distribution_regularizer,
    estimate_class_frequencies,
    soft_pseudo_label_contrastive_loss,
)
from prototail_gcd.baselines.bacon.model import (
    BaConNetwork,
    BaConProjectionHead,
    CosineClassifier,
)
from prototail_gcd.baselines.simgcd.components import (
    DistillLoss,
    SupConLoss,
    info_nce_logits,
    parameter_groups,
)
from prototail_gcd.contracts import (
    ModelOutput,
    PredictionOutput,
    TrainingBatch,
)
from prototail_gcd.models.dino_backbone import (
    backbone_spec,
    load_backbone,
    set_finetune_blocks,
)


class BaConAdapter:
    name = "bacon"
    capabilities = frozenset(
        {
            "global_features",
            "patch_tokens",
            "projection",
            "parametric_logits",
            "two_branches",
            "distribution_estimator",
            "cluster_inference",
        }
    )

    def build_model(
        self,
        model_config: Mapping[str, Any],
        baseline_config: Mapping[str, Any],
        num_classes: int,
    ) -> BaConNetwork:
        backbone_name = str(model_config["backbone"])
        feature_dim = backbone_spec(backbone_name)["feature_dim"]
        finetune_from_block = int(model_config["finetune_from_block"])
        pretrained = bool(model_config.get("pretrained", True))

        classification_backbone = load_backbone(
            backbone_name,
            pretrained=pretrained,
        )
        contrastive_backbone = load_backbone(
            backbone_name,
            pretrained=pretrained,
        )
        set_finetune_blocks(classification_backbone, finetune_from_block)
        set_finetune_blocks(contrastive_backbone, finetune_from_block)

        classification_head = CosineClassifier(
            feature_dim,
            num_classes,
            norm_last_layer=bool(baseline_config["norm_last_layer"]),
        )
        contrastive_head = BaConProjectionHead(
            in_dim=feature_dim,
            out_dim=int(baseline_config["projection_dim"]),
            num_layers=int(baseline_config["num_mlp_layers"]),
            hidden_dim=int(baseline_config["hidden_dim"]),
            bottleneck_dim=int(baseline_config["bottleneck_dim"]),
            use_bn=bool(baseline_config["use_bn"]),
            norm_last_layer=bool(baseline_config["norm_last_layer"]),
        )
        return BaConNetwork(
            classification_backbone,
            classification_head,
            contrastive_backbone,
            contrastive_head,
            finetune_from_block=finetune_from_block,
        )

    def forward(
        self,
        model: BaConNetwork,
        batch: TrainingBatch,
        *,
        frozen_tokens: torch.Tensor | None = None,
    ) -> ModelOutput:
        if len(batch.views) < 2:
            raise ValueError("BaCon requires at least two augmented views")
        if frozen_tokens is not None:
            return model(batch.views[0], frozen_tokens=frozen_tokens)
        return model(torch.cat(tuple(batch.views), dim=0))

    def forward_eval(
        self,
        model: BaConNetwork,
        images: torch.Tensor,
    ) -> ModelOutput:
        return model(images, include_projection=False)

    def create_training_context(
        self,
        config: Mapping[str, Any],
        *,
        num_views: int,
        total_epochs: int,
    ) -> Mapping[str, Any]:
        criterion = DistillLoss(
            warmup_epochs=int(config["warmup_teacher_temp_epochs"]),
            total_epochs=total_epochs,
            num_views=num_views,
            warmup_temperature=float(config["warmup_teacher_temp"]),
            teacher_temperature=float(config["teacher_temp"]),
            student_temperature=float(config["student_temp"]),
        )
        return {"cluster_criterion": criterion, "num_views": num_views}

    def compute_losses(
        self,
        output: ModelOutput,
        batch: TrainingBatch,
        context: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> Mapping[str, torch.Tensor]:
        class_logits = output.branches["classification"].logits
        contrastive_features = output.branches["contrastive"].projection
        if class_logits is None or contrastive_features is None:
            raise ValueError("BaCon requires class logits and CL projections")

        num_views = int(context["num_views"])
        batch_size = int(batch.sample_ids.numel())
        mask = torch.as_tensor(
            batch.labeled_mask,
            device=class_logits.device,
        ).bool()
        targets = torch.as_tensor(
            batch.known_targets,
            device=class_logits.device,
        ).long()
        if targets.numel() != batch_size or mask.numel() != batch_size:
            raise ValueError("BaCon targets/mask do not match batch size")

        frequencies = context.get("estimated_frequencies")
        adjustment = context.get("logit_adjustment")
        if frequencies is None or adjustment is None:
            raise RuntimeError(
                "BaCon frequency estimate is missing; call before_epoch"
            )

        logits_by_view = class_logits.chunk(num_views)
        labeled_logits = torch.cat(
            [view_logits[mask] for view_logits in logits_by_view],
            dim=0,
        )
        labeled_targets = targets[mask].repeat(num_views)
        if not labeled_targets.numel():
            raise ValueError("BaCon requires labeled samples in each batch")

        criterion = context["cluster_criterion"]
        teacher_logits = context.get("teacher_logits")
        if teacher_logits is None:
            teacher_logits = class_logits.detach()
        distillation = criterion(
            class_logits,
            teacher_logits,
            int(context["epoch"]),
        )
        if bool(context.get("eb_v2_use_prior", False)) and context.get("eb_v2_du_freqs") is not None:
            from prototail_gcd.methods.ebward import du_eb_prior_loss

            orig_mask_prior = (
                torch.as_tensor(batch.original_labeled_mask, device=class_logits.device).bool()
                if batch.original_labeled_mask is not None
                else mask
            )
            distribution_loss = du_eb_prior_loss(
                class_logits,
                orig_mask_prior,
                context["eb_v2_du_freqs"],
                num_views=num_views,
                temperature=float(config["student_temp"]),
                power=float(context.get("eb_v2_prior_power", 0.75)),
            )
        else:
            distribution_loss = distribution_regularizer(
                class_logits,
                frequencies,
                temperature=float(config["student_temp"]),
                power=float(config["distribution_power"]),
            )
        supervised_logits = labeled_logits / float(config["student_temp"])
        if bool(config.get("use_logit_adjust", False)):
            supervised_logits = supervised_logits - adjustment
        classification_loss = F.cross_entropy(
            supervised_logits,
            labeled_targets,
        )
        classification_objective = (
            (1.0 - float(config["supervised_weight"]))
            * (
                distillation
                + float(config["distribution_loss_weight"])
                * distribution_loss
            )
            + float(config["supervised_weight"]) * classification_loss
        )

        eb_fnm_frac = 0.0
        if (
            bool(context.get("eb_v2_use_fnm", False))
            and int(context["epoch"]) >= int(context.get("eb_v2_fnm_start", 5))
            and context.get("eb_v2_sid_to_cid") is not None
        ):
            from prototail_gcd.methods.ebward import info_nce_logits_fnm

            sid_to_cid = context["eb_v2_sid_to_cid"]
            orig_mask_fnm = (
                torch.as_tensor(batch.original_labeled_mask, device=class_logits.device).bool()
                if batch.original_labeled_mask is not None
                else mask
            )
            sid_cpu = batch.sample_ids.detach().cpu().tolist()
            om_cpu = orig_mask_fnm.detach().cpu().tolist()
            kt_cpu = targets.detach().cpu().tolist()
            cid_list = [
                int(kt_cpu[i]) if om_cpu[i] else sid_to_cid.get(int(sid_cpu[i]), -1)
                for i in range(len(sid_cpu))
            ]
            batch_cid = torch.tensor(cid_list, dtype=torch.long, device=contrastive_features.device)
            info_logits, info_targets, eb_fnm_frac = info_nce_logits_fnm(
                contrastive_features,
                cluster_ids=batch_cid,
                labeled_mask=orig_mask_fnm,
                known_targets=targets,
                num_views=num_views,
                temperature=float(config["contrastive_temperature"]),
            )
        else:
            info_logits, info_targets = info_nce_logits(
                contrastive_features,
                num_views=num_views,
                temperature=float(config["contrastive_temperature"]),
            )
        unsupervised_contrastive = F.cross_entropy(info_logits, info_targets)
        normalized_features = F.normalize(contrastive_features, dim=-1)
        feature_views = normalized_features.chunk(num_views)
        supervised_features = torch.stack(
            [view_features[mask] for view_features in feature_views],
            dim=1,
        )
        supervised_contrastive = SupConLoss(
            temperature=float(config["supervised_contrastive_temperature"])
        )(supervised_features, targets[mask])

        soft_contrastive = class_logits.new_zeros(())
        if int(context["epoch"]) >= int(config["contrastive_warmup_epochs"]):
            soft_contrastive = soft_pseudo_label_contrastive_loss(
                logits=class_logits,
                contrastive_features=contrastive_features,
                labeled_targets=targets,
                labeled_mask=mask,
                estimated_frequencies=frequencies,
                logit_adjustment=adjustment,
                num_views=num_views,
                temperature=float(config["student_temp"]),
                known_sampling_power=float(config["known_sampling_power"]),
                novel_sampling_power=float(config["novel_sampling_power"]),
            )
            contrastive_objective = (
                (1.0 - float(config["supervised_weight"]))
                * unsupervised_contrastive
                + 0.5 * float(config["supervised_weight"])
                * supervised_contrastive
                + 0.5 * float(config["supervised_weight"]) * soft_contrastive
            )
        else:
            contrastive_objective = (
                (1.0 - float(config["supervised_weight"]))
                * unsupervised_contrastive
                + float(config["supervised_weight"])
                * supervised_contrastive
            )

        # -------------------------------------------------------------------------
        # Pseudo-labeling (Semi-Supervised Consistency / Cross-Entropy on Unlabeled)
        # -------------------------------------------------------------------------
        enable_pseudo = bool(
            config.get("enable_pseudo_labeling", False)
            or context.get("enable_pseudo_labeling", False)
        )
        enable_novel = bool(
            config.get("enable_novel_pseudo", False)
            or context.get("enable_novel_pseudo", False)
        )
        # With the D1/D2 promotion store active the engine supervises PROMOTED
        # samples as labeled; inline pseudo-CE must skip those IDs but stays
        # ON for everything else. Disabling it wholesale (the old behaviour)
        # removed ALL inline novel supervision — D2 promotes 0/12 rounds —
        # and regressed novel acc by ~7 points in every Full run.
        promoted_ids: frozenset[int] = frozenset()
        store = context.get("promotion_store")
        if store is not None:
            promoted_ids = frozenset(int(sid) for sid in store.export_state())
        epoch = int(context.get("epoch", 0))
        total_epochs = int(context.get("total_epochs", 200))
        pseudo_warmup = int(
            config.get("pseudo_warmup_epochs", 0 if total_epochs <= 5 else 10)
        )

        unlabeled_mask = ~mask
        pseudo_loss = class_logits.sum() * 0.0
        schedule_spec = context.get("schedule_spec")
        v3_spec = context.get("v3_spec")
        auditor = context.get("schedule_auditor")
        if (v3_spec is not None and v3_spec.inline_pseudo_mode == "off") or (
            context.get("v4_spec") is not None
        ):
            inline_mode = "off"
        elif schedule_spec is not None:
            inline_mode = schedule_spec.inline_pseudo_mode
        else:
            inline_mode = "legacy"

        if inline_mode == "joint_ot" and unlabeled_mask.any() and num_views >= 2:
            ot_assigner = context.get("ot_assigner")
            if ot_assigner is not None and epoch >= int(schedule_spec.ot_start_epoch):
                student_temp = float(config["student_temp"])
                u_logits_v0 = logits_by_view[0][unlabeled_mask]
                u_logits_v1 = logits_by_view[1][unlabeled_mask]
                with torch.no_grad():
                    q_v0 = ot_assigner.assign(F.softmax(u_logits_v0.float() / student_temp, dim=-1))
                    q_v1 = ot_assigner.assign(F.softmax(u_logits_v1.float() / student_temp, dim=-1))
                context["last_ot_q_v0"] = q_v0
                loss_0_to_1 = -(q_v0 * F.log_softmax(u_logits_v1 / student_temp, dim=-1)).sum(dim=-1).mean()
                loss_1_to_0 = -(q_v1 * F.log_softmax(u_logits_v0 / student_temp, dim=-1)).sum(dim=-1).mean()
                pseudo_loss = 0.5 * (loss_0_to_1 + loss_1_to_0)
                pseudo_weight = float(config.get("pseudo_loss_weight", config.get("supervised_weight", 0.35)))
                classification_objective = classification_objective + pseudo_weight * pseudo_loss
                if auditor is not None:
                    pred_q0 = q_v0.argmax(dim=-1)
                    auditor.record_inline_batch(
                        batch.sample_ids[unlabeled_mask],
                        pred_q0,
                        torch.ones_like(pred_q0, dtype=torch.bool),
                        is_ot=True,
                        ot_nov_mass=float(q_v0[:, int(context.get("num_known_classes", 50)):].sum(dim=-1).mean().item()),
                    )
        else:
            known_class_count = int(context.get("num_known_classes", 100))
            if inline_mode == "off":
                inline_active = False
                allow_inline_known = False
            elif inline_mode == "after_d2_novel_only":
                has_d2_novel = store is not None and any(int(c) >= known_class_count for c in store.export_state().values())
                inline_active = enable_pseudo and has_d2_novel and unlabeled_mask.any() and num_views >= 2
                allow_inline_known = False
            else:
                inline_active = enable_pseudo and epoch >= pseudo_warmup and unlabeled_mask.any() and num_views >= 2
                allow_inline_known = True

            if inline_active:
                student_temp = float(config["student_temp"])
                pseudo_temp = float(config.get("pseudo_temp", student_temp))
                threshold = float(config.get("pseudo_confidence", 0.7))

                u_logits_v0 = logits_by_view[0][unlabeled_mask]
                u_logits_v1 = logits_by_view[1][unlabeled_mask]
                u_sids = batch.sample_ids[unlabeled_mask]

                if promoted_ids:
                    sid_unl = u_sids.cpu().tolist()
                    promoted_view = torch.as_tensor(
                        [int(sid) in promoted_ids for sid in sid_unl],
                        device=u_logits_v0.device,
                    ).bool()
                    if promoted_view.any():
                        keep = ~promoted_view
                        u_logits_v0 = u_logits_v0[keep]
                        u_logits_v1 = u_logits_v1[keep]
                        u_sids = u_sids[keep]

                if u_logits_v0.shape[0] > 0:
                    with torch.no_grad():
                        probs_v0 = F.softmax(u_logits_v0 / pseudo_temp, dim=-1)
                        conf_v0, pred_v0 = probs_v0.max(dim=-1)
                        mask_0_known = (
                            (pred_v0 < known_class_count) & (conf_v0 >= threshold)
                            if allow_inline_known
                            else torch.zeros_like(pred_v0, dtype=torch.bool)
                        )
                        mask_0_novel = (
                            (pred_v0 >= known_class_count) & (conf_v0 >= threshold)
                            if enable_novel
                            else torch.zeros_like(mask_0_known)
                        )
                        valid_v0 = mask_0_known | mask_0_novel

                        probs_v1 = F.softmax(u_logits_v1 / pseudo_temp, dim=-1)
                        conf_v1, pred_v1 = probs_v1.max(dim=-1)
                        mask_1_known = (
                            (pred_v1 < known_class_count) & (conf_v1 >= threshold)
                            if allow_inline_known
                            else torch.zeros_like(pred_v1, dtype=torch.bool)
                        )
                        mask_1_novel = (
                            (pred_v1 >= known_class_count) & (conf_v1 >= threshold)
                            if enable_novel
                            else torch.zeros_like(mask_1_known)
                        )
                        valid_v1 = mask_1_known | mask_1_novel

                    audit("inline_targets", batch, unlabeled_mask, promoted_ids, pred_v0, pred_v1, conf_v0, conf_v1, valid_v0, valid_v1)
                    if auditor is not None:
                        auditor.record_inline_batch(u_sids, pred_v0, valid_v0)
                    loss_0_to_1 = (
                        F.cross_entropy(
                            u_logits_v1[valid_v0] / student_temp,
                            pred_v0[valid_v0],
                        )
                        if valid_v0.any()
                        else class_logits.sum() * 0.0
                    )
                    loss_1_to_0 = (
                        F.cross_entropy(
                            u_logits_v0[valid_v1] / student_temp,
                            pred_v1[valid_v1],
                        )
                        if valid_v1.any()
                        else class_logits.sum() * 0.0
                    )

                    pseudo_loss = 0.5 * (loss_0_to_1 + loss_1_to_0)
                    pseudo_weight = float(
                        config.get("pseudo_loss_weight", config.get("supervised_weight", 0.35))
                    )
                    classification_objective = classification_objective + pseudo_weight * pseudo_loss

        # -------------------------------------------------------------------------
        # V4 Step-1 Regularizers (ep0 feature distillation: full / gated, and BIA)
        # -------------------------------------------------------------------------
        v4_extra_metrics: dict[str, torch.Tensor] = {}
        v4_spec = context.get("v4_spec")
        if v4_spec is not None:
            from prototail_gcd.v4_step1 import (
                bia_nuclear_norm_loss,
                ep0_feature_distill_loss,
            )

            cl_global = output.branches["contrastive"].global_features
            ce_global = output.branches["classification"].global_features
            v4_head_warm = int(context.get("v4_head_warmup_epochs", v4_spec.head_warmup_epochs))
            v4_distill_w = float(context.get("v4_ep0_distill_weight", v4_spec.ep0_distill_weight))
            v4_distill_w_cl = float(context.get("v4_ep0_distill_weight_cl", v4_distill_w))
            v4_bia_w = float(context.get("v4_bia_weight", v4_spec.bia_weight))
            bb_active = epoch >= v4_head_warm

            if (
                bb_active
                and v4_spec.ep0_distill_mode in ("full", "gated")
                and (v4_distill_w > 0.0 or v4_distill_w_cl > 0.0)
                and context.get("ep0_features") is not None
            ):
                ep0_feats = context["ep0_features"]
                v4_anchor = context.get("v4_ep0_anchor")
                sample_weights = None
                if v4_spec.ep0_distill_mode == "gated":
                    assert v4_anchor is not None, "m2_gated requires calibrated v4_ep0_anchor"
                    sharp = float(context.get("v4_gate_sharpness", v4_spec.gate_sharpness))
                    sample_weights = v4_anchor.compute_gate(
                        ep0_feats,
                        mask,
                        num_views=num_views,
                        sharpness=sharp,
                    )
                    unl_rep = (~mask).repeat(num_views)
                    if unl_rep.any():
                        v4_extra_metrics["gate_mean_unl"] = sample_weights[unl_rep].mean().detach()
                    v4_extra_metrics["gate_mean_all"] = sample_weights.mean().detach()
                use_orth = bool(context.get("v4_use_orth_proj", v4_spec.use_orth_proj))
                basis_q = (
                    v4_anchor.known_basis_q
                    if (use_orth and v4_anchor is not None and v4_anchor.calibrated)
                    else None
                )
                ep0_cl, cos_cl0 = ep0_feature_distill_loss(
                    cl_global,
                    ep0_feats,
                    sample_weights=sample_weights,
                    known_basis_q=basis_q,
                )
                ep0_ce, cos_ce0 = ep0_feature_distill_loss(
                    ce_global,
                    ep0_feats,
                    sample_weights=sample_weights,
                    known_basis_q=basis_q,
                )
                contrastive_objective = contrastive_objective + v4_distill_w_cl * ep0_cl
                classification_objective = classification_objective + v4_distill_w * ep0_ce
                v4_extra_metrics["ep0_distill_cl"] = ep0_cl
                v4_extra_metrics["ep0_distill_ce"] = ep0_ce
                v4_extra_metrics["cos_cl_ep0"] = cos_cl0
                v4_extra_metrics["cos_ce_ep0"] = cos_ce0

            if bb_active and v4_bia_w > 0.0:
                bia_cl = bia_nuclear_norm_loss(cl_global, num_views=num_views)
                bia_ce = bia_nuclear_norm_loss(ce_global, num_views=num_views)
                contrastive_objective = contrastive_objective + v4_bia_w * bia_cl
                classification_objective = classification_objective + v4_bia_w * bia_ce
                v4_extra_metrics["bia_cl"] = bia_cl
                v4_extra_metrics["bia_ce"] = bia_ce

        if eb_fnm_frac > 0.0:
            v4_extra_metrics["eb_v2_fnm_frac"] = class_logits.new_tensor(eb_fnm_frac)

        return {
            "total": classification_objective + contrastive_objective,
            "loss_ce": classification_objective,
            "loss_cl": contrastive_objective,
            "classification": classification_loss,
            "cls_loss": classification_loss,
            "distillation": distillation,
            "cps_loss": distillation,
            "distribution": distribution_loss,
            "reg_loss": distribution_loss,
            "contrastive": unsupervised_contrastive,
            "contrastive_loss": unsupervised_contrastive,
            "supervised_contrastive": supervised_contrastive,
            "sup_con_loss": supervised_contrastive,
            "soft_contrastive": soft_contrastive,
            "pseudo_loss": pseudo_loss,
            "pseudo": pseudo_loss,
            "classification_objective": classification_objective,
            "contrastive_objective": contrastive_objective,
            **v4_extra_metrics,
        }

    def optimizer_groups(
        self,
        model: BaConNetwork,
        config: Mapping[str, Any],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        if bool(config.get("v4_split_backbone_head", False)):
            ce_groups: list[dict[str, Any]] = []
            for grp in parameter_groups(model.classification_backbone):
                ce_groups.append({**grp, "role": "backbone"})
            for grp in parameter_groups(model.classification_head):
                ce_groups.append({**grp, "role": "head"})
            cl_bb_params = [
                p for p in model.contrastive_backbone.parameters() if p.requires_grad
            ]
            cl_head_params = [
                p for p in model.contrastive_head.parameters() if p.requires_grad
            ]
            cl_groups: list[dict[str, Any]] = []
            if cl_bb_params:
                cl_groups.append({"params": cl_bb_params, "role": "backbone"})
            if cl_head_params:
                cl_groups.append({"params": cl_head_params, "role": "head"})
            return {
                "classification": ce_groups,
                "contrastive": cl_groups,
            }
        classification_model = nn.Sequential(
            model.classification_backbone,
            model.classification_head,
        )
        return {
            "classification": parameter_groups(classification_model),
            "contrastive": [
                {
                    "params": list(model.contrastive_backbone.parameters())
                    + list(model.contrastive_head.parameters())
                }
            ],
        }

    def before_epoch(
        self,
        model: BaConNetwork,
        epoch: int,
        context: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> Mapping[str, Any] | None:
        interval = int(config["distribution_estimate_interval"])
        if epoch != 0 and epoch % interval:
            return None
        loader = context.get("distribution_loader")
        if loader is None:
            raise RuntimeError(
                "BaCon requires a distribution_loader in context"
            )
        device = next(model.contrastive_backbone.parameters()).device
        estimation_mode = str(config.get("frequency_estimation_mode", "kmeans"))
        if estimation_mode == "parametric_hungarian":
            from prototail_gcd.baselines.bacon.losses import (
                _collect_logits_and_labels,
                estimate_class_frequencies_parametric,
            )
            logits, targets, labeled = _collect_logits_and_labels(
                model,
                loader,
                num_classes=int(context["num_classes"]),
                num_known_classes=int(context["num_known_classes"]),
                finetune_from_block=model.finetune_from_block,
                device=device,
            )
            raw = estimate_class_frequencies_parametric(
                logits,
                targets,
                labeled,
                num_classes=int(context["num_classes"]),
                num_known_classes=int(context["num_known_classes"]),
            )
            audit("frequencies", logits, raw)
            raw_t = torch.as_tensor(raw, dtype=torch.float32, device=device)
            # Known-class frequencies are EXACTLY known: the long-tail
            # protocol builds the labeled split from the per-class support.
            # Soft-count estimates of known classes had correlation ~0.2 with
            # the true counts (capacity targets assigned almost randomly).
            # Novel classes stay parametric. Feeds capacity targets and
            # warm-start only; logit adjustment stays off.
            known_bincount = np.bincount(
                targets[
                    (labeled)
                    & (targets >= 0)
                    & (targets < int(context["num_known_classes"]))
                ].astype(np.int64),
                minlength=int(context["num_known_classes"]),
            ).astype(np.float64)
            raw_t[: int(context["num_known_classes"])] = torch.as_tensor(
                known_bincount, dtype=torch.float32, device=device
            )
            previous = context.get("estimated_frequencies")
            if previous is not None:
                ema = float(config.get("frequency_estimation_ema", 0.5))
                frequencies = ema * torch.as_tensor(
                    previous, dtype=torch.float32, device=device
                ) + (1.0 - ema) * raw_t
            else:
                frequencies = raw_t
            print(
                f"[FREQ ESTIMATE] Epoch {epoch + 1} mode=parametric_hungarian "
                f"head={frequencies.max().item():.0f} tail={frequencies.min().item():.0f} "
                f"ratio={frequencies.max().item() / max(frequencies.min().item(), 1e-6):.1f}",
                flush=True,
            )
        else:
            try:
                frequencies = estimate_class_frequencies(
                    model,
                    loader,
                    num_classes=int(context["num_classes"]),
                    num_known_classes=int(context["num_known_classes"]),
                    finetune_from_block=model.finetune_from_block,
                    random_state=int(config["distribution_cluster_seed"]),
                    device=device,
                    kmeans_backend=str(
                        context.get("kmeans_backend", "sklearn_cpu")
                    ),
                    kmeans_n_init=int(context.get("kmeans_n_init", 10)),
                    kmeans_max_iter=int(context.get("kmeans_max_iter", 300)),
                    known_frequency_mapping=str(
                        context.get(
                            "known_frequency_mapping", "bacon_rank"
                        )
                    ),
                )
            except RuntimeError:
                # Fallback: plain sklearn KMeans with standard settings.
                frequencies = estimate_class_frequencies(
                    model,
                    loader,
                    num_classes=int(context["num_classes"]),
                    num_known_classes=int(context["num_known_classes"]),
                    finetune_from_block=model.finetune_from_block,
                    random_state=int(config["distribution_cluster_seed"]),
                    device=device,
                    kmeans_backend="sklearn_cpu",
                    kmeans_n_init=4,
                    kmeans_max_iter=300,
                )
        prior_mode = str(context.get("prior_mode") or "estimated")
        if prior_mode == "oracle":
            # v7 DIAGNOSTIC ONLY: true train counts (uses unlabeled ground
            # truth). Upper bound for "how much does the prior matter".
            from prototail_gcd.v7_diag import oracle_prior

            class_counts = context.get("class_counts")
            if class_counts is None:
                raise RuntimeError("--prior-mode oracle needs dataset class_counts")
            frequencies = oracle_prior(
                class_counts,
                int(context["num_known_classes"]),
                device=frequencies.device,
            )
        elif prior_mode == "oracle_sampling":
            # v7 DIAGNOSTIC ONLY: the composition of a training batch under
            # the 50/50 sampler (what the regulariser actually sees).
            from prototail_gcd.v7_diag import sampling_prior

            if estimation_mode != "parametric_hungarian":
                raise RuntimeError("--prior-mode oracle_sampling needs frequency_estimation_mode=parametric_hungarian")
            frequencies = sampling_prior(
                targets,
                labeled,
                int(context["num_classes"]),
                int(context["num_known_classes"]),
                power=float(config.get("distribution_power", 1.1)),
                class_counts=context.get("class_counts"),
                device=frequencies.device,
            )
        elif prior_mode != "estimated":
            raise ValueError(f"Unsupported prior_mode: {prior_mode}")
        try:
            from prototail_gcd.v7_diag import prior_summary

            print(
                f"[FREQ DETAIL] Epoch {epoch + 1} mode={prior_mode} | "
                + prior_summary(
                    frequencies,
                    int(context["num_known_classes"]),
                    float(config.get("distribution_power", 1.1)),
                ),
                flush=True,
            )
        except Exception as exc:  # logging must never stop training
            print(f"[FREQ DETAIL] unavailable: {exc!r}", flush=True)
        adjustment = distribution_logit_adjustment(
            frequencies,
            strength=float(config["logit_adjustment_strength"]),
        )
        model.train()
        v3_spec = context.get("v3_spec")
        if v3_spec is not None and v3_spec.fixed_capacity_gates and hasattr(model, "prototail"):
            targets = model.prototail.prototypes.set_fixed_gates_from_frequencies(frequencies)
            print(
                f"[FIXED GATE] Epoch {epoch + 1}: Deterministic Matryoshka slot weights updated | "
                f"Head cap={targets.max().item():.2f}, Tail cap={targets.min().item():.2f}, "
                f"Mean open={model.prototail.prototypes.gates().sum(dim=-1).mean().item():.2f}",
                flush=True,
            )
        elif epoch == 0 and bool(context.get("gate_warm_start_from_support", False)):
            if hasattr(model, "prototail"):
                model.prototail.prototypes.warm_start_from_estimated_support(frequencies)
                targets = model.prototail.prototypes.target_capacities(frequencies)
                print(
                    f"\n[ProtoTail Warm-Start] Epoch 0 (BaCon): Initialized gates from estimated support! "
                    f"Head capacity ~ {targets.max().item():.2f}, Tail capacity ~ {targets.min().item():.2f}, "
                    f"Gate mean ~ {model.prototail.prototypes.gates().mean().item():.3f}",
                    flush=True,
                )
        return {
            "estimated_frequencies": frequencies,
            "logit_adjustment": adjustment,
        }

    def after_optimizer_step(
        self,
        model,
        batch,
        output,
        epoch,
        context,
        config,
    ) -> None:
        return None

    def after_epoch(self, model, epoch, context, config):
        return None

    def predict(self, output: ModelOutput) -> PredictionOutput:
        features = output.branches["contrastive"].global_features
        if features is not None:
            features = F.normalize(features, dim=-1)
        return PredictionOutput(class_ids=None, features=features)
