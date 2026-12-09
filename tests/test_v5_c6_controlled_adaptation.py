"""C6 acceptance (T2): Controlled Prototype Adaptation routes only its own gradient.

- s = 0 gives exactly zero gradient on the shared backbone from the Prototype
  loss, and non-zero gradient on Prototype parameters
- s = 0.2 gives a backbone gradient norm 0.2x the free (s = 1) case
- the native BaCon gradient is identical with and without CA
- proto_backbone_scale follows the 0 / ramp / 0.2 schedule
"""

from pathlib import Path
import sys

import torch
import torch.nn as nn

SRC = Path(__file__).resolve().parents[1] / "v5" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prototail_gcd.baselines.bacon.model import CosineClassifier, BaConNetwork  # noqa: E402
from prototail_gcd.contracts import BranchOutput, ModelOutput, TrainingBatch  # noqa: E402
from prototail_gcd.methods.prototail import (  # noqa: E402
    ProtoTailPlugin,
    proto_backbone_scale,
    scale_grad,
)

FEAT = 16
CLASSES = 5


def test_scale_grad_zero_blocks_and_scales():
    x = torch.randn(4, FEAT, requires_grad=True)
    scale_grad(x, 0.0).sum().backward()
    assert torch.allclose(x.grad, torch.zeros_like(x))

    x2 = torch.randn(4, FEAT, requires_grad=True)
    scale_grad(x2, 0.2).sum().backward()
    assert torch.allclose(x2.grad, torch.full_like(x2, 0.2))


def test_proto_backbone_scale_schedule():
    kw = dict(warmup=5, ramp=3, scale=0.2)
    assert proto_backbone_scale(1, **kw) == 0.0
    assert proto_backbone_scale(5, **kw) == 0.0
    assert abs(proto_backbone_scale(6, **kw) - 0.2 / 3) < 1e-9
    assert abs(proto_backbone_scale(8, **kw) - 0.2) < 1e-9
    assert abs(proto_backbone_scale(50, **kw) - 0.2) < 1e-9


def _tiny_model():
    torch.manual_seed(0)
    backbone = nn.Sequential(nn.Linear(FEAT, FEAT))
    head = CosineClassifier(FEAT, CLASSES, norm_last_layer=False)
    return backbone, head


def _output(patch_tokens, ce_feat, cl_feat, logits):
    return ModelOutput(
        branches={
            "classification": BranchOutput(global_features=ce_feat, logits=logits),
            "contrastive": BranchOutput(
                global_features=cl_feat, patch_tokens=patch_tokens
            ),
        }
    )


def _batch(n=4, views=2):
    return TrainingBatch(
        views=(torch.zeros(n, 3, 4, 4),) * views,
        known_targets=torch.arange(n) % CLASSES,
        labeled_mask=torch.ones(n, dtype=torch.bool),
        sample_ids=torch.arange(n),
    )


def _attach(ca: bool):
    backbone, head = _tiny_model()
    model = BaConNetwork(backbone, head, nn.Sequential(nn.Linear(FEAT, FEAT)), None,
                         finetune_from_block=0)
    plugin = ProtoTailPlugin()
    plugin.attach(model, {"num_slots": 2, "proto_ca": ca, "proto_ca_scale": 0.2,
                          "proto_ca_warmup": 0, "proto_ca_ramp": 1,
                          "part_weight": 0.5, "temperature": 0.1,
                          "part_loss_weight": 1.0, "gate_bound_weight": 0.0,
                          "capacity_regularization_weight": 0.0,
                          "gate_learning_rate": 0.01}, CLASSES, FEAT)
    return model, plugin, backbone, head


def _proto_backbone_grad(model, plugin, s_epoch):
    n, views = 4, 2
    # Features must flow THROUGH the backbone, otherwise no gradient can reach
    # it and the test would pass trivially.
    raw_patch = torch.randn(views * n, 9, FEAT)
    raw_ce = torch.randn(views * n, FEAT)
    raw_cl = torch.randn(views * n, FEAT)
    patch_tokens = model.contrastive_backbone(raw_patch)
    cl_feat = model.contrastive_backbone(raw_cl)
    ce_feat = model.classification_backbone(raw_ce)
    logits = model.classification_head(ce_feat)
    out = _output(patch_tokens, ce_feat, cl_feat, logits)
    context = {"epoch": s_epoch, "estimated_frequencies": torch.ones(CLASSES)}
    out = plugin.augment_output(out, context)
    losses = plugin.compute_losses(out, _batch(n, views), context)
    model.zero_grad(set_to_none=True)
    losses["total"].backward()
    return sum(
        float(p.grad.norm()) for p in model.classification_backbone.parameters()
        if p.grad is not None
    ), sum(
        float(p.grad.norm()) for p in plugin.components.parameters() if p.grad is not None
    )


def test_ca_zero_scale_kills_backbone_grad_only():
    model, plugin, _, _ = _attach(ca=True)
    # epoch=0 -> s(t)=0 with warmup=0? warmup=0 means epoch 1 > 0 -> ramp.
    # Use a schedule that is exactly 0: warmup>=1 and epoch=0.
    plugin.config = dict(plugin.config, proto_ca_warmup=1, proto_ca_ramp=1)
    backbone_grad, proto_grad = _proto_backbone_grad(model, plugin, 0)
    assert backbone_grad == 0.0, backbone_grad
    assert proto_grad > 0.0, proto_grad


def test_ca_scale_is_proportional():
    model, plugin, _, _ = _attach(ca=True)
    plugin.config = dict(plugin.config, proto_ca_warmup=0, proto_ca_ramp=1, proto_ca_scale=1.0)
    free, _ = _proto_backbone_grad(model, plugin, 5)

    model2, plugin2, _, _ = _attach(ca=True)
    plugin2.config = dict(plugin2.config, proto_ca_warmup=0, proto_ca_ramp=1, proto_ca_scale=0.2)
    scaled, _ = _proto_backbone_grad(model2, plugin2, 5)

    assert free > 0
    assert abs(scaled / free - 0.2) < 1e-3, (scaled, free)


def test_native_bacon_grad_unaffected_by_ca():
    """The contrastive-branch tokens seen by native losses are unscaled."""
    model, plugin, _, _ = _attach(ca=True)
    plugin.config = dict(plugin.config, proto_ca_scale=0.0, proto_ca_warmup=0, proto_ca_ramp=1)
    n, views = 4, 2
    patch_tokens = torch.randn(views * n, 9, FEAT)
    out = _output(patch_tokens, torch.randn(views * n, FEAT), torch.randn(views * n, FEAT),
                  torch.randn(views * n, CLASSES))
    augmented = plugin.augment_output(out, {"epoch": 5})
    # The branch output handed back to the baseline is untouched.
    assert augmented.branches["contrastive"].patch_tokens is out.branches["contrastive"].patch_tokens
