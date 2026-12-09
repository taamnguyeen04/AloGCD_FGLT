"""C8 acceptance: SimGCD port of head warmup + gated ep0 distillation."""

from pathlib import Path
import sys

import torch

SRC = Path(__file__).resolve().parents[1] / "v5" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prototail_gcd.baselines.simgcd.adapter import (  # noqa: E402
    SimGCDAdapter,
    compute_simgcd_losses,
)
from prototail_gcd.baselines.simgcd.components import DINOHead  # noqa: E402
from prototail_gcd.contracts import TrainingBatch  # noqa: E402
from prototail_gcd.v4_step1 import V4Spec  # noqa: E402

FEAT = 16
CLASSES = 5


class _TinySim:
    def __init__(self):
        self.finetune_from_block = 0
        self.backbone = torch.nn.Linear(FEAT, FEAT)
        self.projector = DINOHead(
            in_dim=FEAT, out_dim=CLASSES, use_bn=False, norm_last_layer=False,
            num_layers=1, hidden_dim=32, bottleneck_dim=8,
        )


def _spec(mode: str, w: float) -> V4Spec:
    return V4Spec(
        name="m2_gated", short_id="m2-gated", description="",
        head_warmup_epochs=5, backbone_lr_scale=1.0, backbone_ramp_epochs=3,
        ep0_distill_mode=mode, ep0_distill_weight=w, gate_sharpness=12.0,
        gate_percentile=25.0, use_orth_proj=False, bia_weight=0.0,
        eval_kmeans_restarts=1,
    )


def _config():
    return {
        "student_temp": 0.1,
        "sup_weight": 0.35,
        "memax_weight": 1.0,
        "contrastive_temp": 0.07,
        "supervised_contrastive_temp": 0.07,
    }


def _batch(n=4, views=2):
    return TrainingBatch(
        views=(torch.zeros(n, 3, FEAT),) * views,
        known_targets=torch.arange(n) % CLASSES,
        labeled_mask=torch.ones(n, dtype=torch.bool),
        sample_ids=torch.arange(n),
    )


class _Criterion:
    def __call__(self, logits, teacher, epoch):
        return logits.sum() * 0.0 + 1.0


def _run(distill_mode, weight, epoch, with_ep0):
    n, views = 4, 2
    projection = torch.randn(views * n, 8)
    logits = torch.randn(views * n, CLASSES)
    features = torch.randn(views * n, FEAT)
    ctx = {
        "num_views": views,
        "batch_size": n,
        "epoch": epoch,
        "cluster_criterion": _Criterion(),
        "v4_spec": _spec(distill_mode, weight),
    }
    if with_ep0:
        ctx["ep0_features"] = torch.randn(views * n, FEAT)
    return compute_simgcd_losses(
        projection=projection, logits=logits, features=features,
        batch=_batch(n, views), context=ctx, config=_config(),
    )


def test_ep0_distill_off_by_default():
    out = _run("off", 0.0, epoch=10, with_ep0=False)
    assert "ep0_distill" not in out


def test_ep0_distill_full_adds_loss_after_warmup():
    early = _run("full", 1.0, epoch=0, with_ep0=True)
    assert "ep0_distill" not in early, "distillation must wait for head warmup"
    after = _run("full", 1.0, epoch=10, with_ep0=True)
    assert "ep0_distill" in after
    assert after["ep0_distill"].item() >= 0.0
    assert "ep0_cos" in after


def test_ep0_distill_increases_total_loss():
    base = _run("off", 0.0, epoch=10, with_ep0=False)["total"].item()
    distilled = _run("full", 1.0, epoch=10, with_ep0=True)["total"].item()
    assert distilled > base


def test_simgcd_optimizer_groups_split_backbone_and_head():
    adapter = SimGCDAdapter()
    model = _TinySim()
    groups = adapter.optimizer_groups(model, {"v4_split_backbone_head": True})
    roles = [g.get("role") for g in groups["main"]]
    assert "backbone" in roles and "head" in roles
    # Default (no HW) stays a single unsplit group.
    default_groups = adapter.optimizer_groups(model, {})
    assert all("role" not in g for g in default_groups["main"])
