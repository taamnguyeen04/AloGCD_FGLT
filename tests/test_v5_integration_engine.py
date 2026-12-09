"""Integration smoke: the P0 plugin path runs through the real TrainingEngine.

Uses a tiny synthetic model wrapped to satisfy the BaCon/prototail contract, so
it catches wiring mistakes (augment_output signature, after_optimizer_step,
optimizer groups) that unit tests on isolated pieces can miss.
"""

from pathlib import Path
import sys

import torch
import torch.nn as nn

SRC = Path(__file__).resolve().parents[1] / "v5" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prototail_gcd.contracts import (  # noqa: E402
    BranchOutput,
    ModelOutput,
    TrainingBatch,
)
from prototail_gcd.methods.prototail import ProtoTailPlugin  # noqa: E402
from prototail_gcd.training.engine import TrainingEngine  # noqa: E402

FEAT = 12
CLASSES = 4
PATCHES = 6


class _StubBaseline:
    """Minimal baseline that satisfies the engine's expectations."""

    name = "stub"
    capabilities = frozenset({"global_features", "patch_tokens", "parametric_logits"})

    def forward(self, model, batch, frozen_tokens=None):
        n = len(batch.views) * int(batch.sample_ids.numel())
        patch_tokens = model.patch_proj(torch.randn(n, PATCHES, FEAT))
        cl = model.cl_proj(patch_tokens.mean(dim=1))
        ce = model.ce_proj(cl)
        logits = model.head(ce)
        return ModelOutput(
            branches={
                "classification": BranchOutput(global_features=ce, logits=logits),
                "contrastive": BranchOutput(global_features=cl, patch_tokens=patch_tokens),
            }
        )

    def compute_losses(self, output, batch, context, config):
        cl = output.branches["contrastive"].global_features
        return {"total": cl.pow(2).mean()}

    def optimizer_groups(self, model, config):
        # Exclude the attached prototail module: train.py gives it its own
        # optimizer, and the engine rejects shared parameters.
        params = [
            p for name, p in model.named_parameters()
            if p.requires_grad and not name.startswith("prototail.")
        ]
        return {"main": [{"params": params}]}

    def create_training_context(self, config, *, num_views, total_epochs):
        return {"num_views": num_views}


class _StubModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_proj = nn.Linear(FEAT, FEAT)
        self.cl_proj = nn.Linear(FEAT, FEAT)
        self.ce_proj = nn.Linear(FEAT, FEAT)
        self.head = nn.Linear(FEAT, CLASSES)
        self.finetune_from_block = 0


def _batch(n=4, views=2):
    return TrainingBatch(
        views=(torch.zeros(n, 1, FEAT),) * views,
        known_targets=torch.arange(n) % CLASSES,
        labeled_mask=torch.ones(n, dtype=torch.bool),
        sample_ids=torch.arange(n),
        original_labeled_mask=torch.ones(n, dtype=torch.bool),
    )


def _run(flags: dict, epochs=12):
    torch.manual_seed(0)
    model = _StubModel()
    baseline = _StubBaseline()
    plugin = ProtoTailPlugin()
    config = {
        "num_slots": 2,
        "part_weight": 0.5,
        "temperature": 0.1,
        "part_loss_weight": 1.0,
        "gate_bound_weight": 0.05,
        "capacity_regularization_weight": 0.0,
        "prototype_momentum": 0.99,
        "prototype_warmup_epochs": 1,
        "novel_prototype_end_epoch": 100,
        "pseudo_confidence": 0.7,
        **flags,
    }
    plugin.attach(model, config, CLASSES, FEAT)
    # The engine rejects any parameter owned by two optimizers, and train.py
    # never puts the prototail module in the baseline optimizer.
    main_params = [
        p for name, p in model.named_parameters()
        if not name.startswith("prototail.")
    ]
    opt = torch.optim.SGD(main_params, lr=0.01)
    part_opt = torch.optim.SGD(plugin.components.parameters(), lr=0.01)
    context = {
        "num_views": 2,
        "num_classes": CLASSES,
        "num_known_classes": 2,
        "total_epochs": epochs,
        "estimated_frequencies": torch.ones(CLASSES),
    }
    engine = TrainingEngine(
        model=model,
        baseline=baseline,
        optimizers={"main": opt, "prototail_part": part_opt},
        baseline_config={},
        method=plugin,
        method_config=config,
        context=context,
        schedulers={},
        use_fp16=False,
    )
    losses = []
    for epoch in range(epochs):
        losses.append(engine.train_epoch([_batch()], epoch)["total"])
    return losses, plugin


def test_p0_ta_ca_runs_end_to_end():
    losses, plugin = _run({"proto_ta": True, "proto_ta_rho": 0.8, "proto_ca": True,
                           "proto_ca_warmup": 2, "proto_ca_ramp": 2, "proto_ca_scale": 0.2})
    assert len(losses) == 12
    assert all(isinstance(v, float) and v == v for v in losses), "NaN/inf in loss"
    # TA memory must exist and be initialized after the first step.
    assert plugin.assignment_memory is not None
    assert bool(plugin.memory_initialized.any())
    assert plugin._ta_diag.get("ta_unique_ids", 0) > 0


def test_p0_without_ta_or_ca_still_trains():
    losses, plugin = _run({"proto_ta": False, "proto_ca": False})
    assert len(losses) == 12
    assert all(v == v for v in losses)
    assert plugin.assignment_memory is None


def test_ca_scale_reaches_expected_values_over_epochs():
    _, plugin = _run({"proto_ca": True, "proto_ca_warmup": 2, "proto_ca_ramp": 2,
                      "proto_ca_scale": 0.2}, epochs=8)
    # apply_epoch is called with a 0-based epoch; _proto_scale adds 1.
    expected = {
        0: 0.0,   # epoch 1 -> warmup
        1: 0.0,   # epoch 2 -> warmup
        2: 0.1,   # epoch 3 -> ramp 1/2
        3: 0.2,   # epoch 4 -> ramp done
    }
    for epoch, want in expected.items():
        got = plugin._proto_scale({"epoch": epoch})
        assert abs(got - want) < 1e-9, (epoch, got, want)
