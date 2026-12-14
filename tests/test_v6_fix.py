"""v6 fixes: P0 activation under v4 recipes, read-only plugin, paired RNG."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "v5" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prototail_gcd.baselines.bacon.model import CosineClassifier, BaConNetwork  # noqa: E402
from prototail_gcd.contracts import BranchOutput, ModelOutput, TrainingBatch  # noqa: E402
from prototail_gcd.methods.prototail import ProtoTailPlugin  # noqa: E402
from prototail_gcd.training.engine import reseed_epoch  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


train = _load("v6_train", SRC / "prototail_gcd" / "train.py")

FEAT = 16
CLASSES = 5


# ---------------------------------------------------------------- activation
def _activation(**kw):
    base = dict(v4_active=False, v3_spec=None, proto_on=False, use_parts=False,
                enable_prototail_flag=False, yaml_enabled=False)
    base.update(kw)
    return train.resolve_method_activation(**base)


def test_v4_recipe_with_p0_attaches_plugin():
    # The v5 bug: hw/m1/m2 + --proto p0 gave method.enabled == False.
    assert _activation(v4_active=True, proto_on=True, use_parts=True) == (True, True)


def test_v4_recipe_without_proto_stays_pure_host():
    assert _activation(v4_active=True, proto_on=False, yaml_enabled=True) == (False, False)


def test_r1_r2_path_unchanged():
    # r1/r2/c/d (no v4 mode): --proto p0 sets use_parts -> enabled, as before.
    assert _activation(proto_on=True, use_parts=True) == (True, True)
    assert _activation() == (False, False)
    assert _activation(enable_prototail_flag=True) == (False, True)


def test_v3_path_unchanged():
    spec = argparse.Namespace(enable_prototail=True)
    assert _activation(v3_spec=spec) == (True, True)
    spec = argparse.Namespace(enable_prototail=False)
    assert _activation(v3_spec=spec, use_parts=True) == (False, False)


# ----------------------------------------------------------------- read-only
def _attach(read_only: bool = False, **extra):
    torch.manual_seed(0)
    backbone = nn.Sequential(nn.Linear(FEAT, FEAT))
    head = CosineClassifier(FEAT, CLASSES, norm_last_layer=False)
    model = BaConNetwork(backbone, head, nn.Sequential(nn.Linear(FEAT, FEAT)), None,
                         finetune_from_block=0)
    plugin = ProtoTailPlugin()
    cfg = {"num_slots": 2, "part_weight": 0.5, "temperature": 0.1,
           "part_loss_weight": 1.0, "gate_bound_weight": 0.05,
           "capacity_regularization_weight": 0.0,
           "gate_learning_rate": 0.01,
           "proto_read_only": read_only}
    cfg.update(extra)
    plugin.attach(model, cfg, CLASSES, FEAT)
    return model, plugin


def _grads(read_only: bool = False, epoch: int = 10, **extra):
    model, plugin = _attach(read_only, **extra)
    n, views = 4, 2
    raw_patch = torch.randn(views * n, 9, FEAT)
    raw_ce = torch.randn(views * n, FEAT)
    raw_cl = torch.randn(views * n, FEAT)
    patch_tokens = model.contrastive_backbone(raw_patch)
    cl_feat = model.contrastive_backbone(raw_cl)
    ce_feat = model.classification_backbone(raw_ce)
    logits = model.classification_head(ce_feat)
    out = ModelOutput(branches={
        "classification": BranchOutput(global_features=ce_feat, logits=logits),
        "contrastive": BranchOutput(global_features=cl_feat, patch_tokens=patch_tokens),
    })
    context = {"epoch": epoch, "estimated_frequencies": torch.ones(CLASSES)}
    out = plugin.augment_output(out, context)
    batch = TrainingBatch(
        views=(torch.zeros(n, 3, 4, 4),) * views,
        known_targets=torch.arange(n) % CLASSES,
        labeled_mask=torch.ones(n, dtype=torch.bool),
        sample_ids=torch.arange(n),
    )
    losses = plugin.compute_losses(out, batch, context)
    model.zero_grad(set_to_none=True)
    if losses["total"].requires_grad:
        losses["total"].backward()

    def norm(params):
        return sum(float(p.grad.norm()) for p in params if p.grad is not None)

    return {
        "contrastive_backbone": norm(model.contrastive_backbone.parameters()),
        "classification_backbone": norm(model.classification_backbone.parameters()),
        "classification_head": norm(model.classification_head.parameters()),
        "plugin_parts": norm(plugin.components.parts.parameters()),
    }


def test_read_only_blocks_backbone_and_head_but_trains_parts():
    free = _grads(read_only=False)
    ro = _grads(read_only=True)
    assert free["classification_head"] > 0
    assert free["contrastive_backbone"] > 0
    assert ro["contrastive_backbone"] == 0.0
    assert ro["classification_backbone"] == 0.0
    assert ro["classification_head"] == 0.0
    assert ro["plugin_parts"] > 0


def test_detach_logits_blocks_head_but_keeps_patch_gradient():
    g = _grads(proto_detach_logits=True)
    assert g["classification_backbone"] == 0.0
    assert g["classification_head"] == 0.0
    assert g["contrastive_backbone"] > 0.0
    assert g["plugin_parts"] > 0.0


def test_detach_patch_blocks_contrastive_but_keeps_logit_gradient():
    g = _grads(proto_detach_patch=True)
    assert g["contrastive_backbone"] == 0.0
    assert g["classification_backbone"] > 0.0
    assert g["classification_head"] > 0.0
    assert g["plugin_parts"] > 0.0


def test_late_loss_start_zeros_before_threshold_and_trains_at_threshold():
    before = _grads(epoch=29, proto_loss_start_epoch=30)
    at = _grads(epoch=30, proto_loss_start_epoch=30)
    assert all(v == 0.0 for v in before.values())
    assert at["classification_head"] > 0.0
    assert at["contrastive_backbone"] > 0.0
    assert at["plugin_parts"] > 0.0


def test_engine_skips_optimizers_without_grads():
    engine_src = (SRC / "prototail_gcd" / "training" / "engine.py").read_text(encoding="utf-8")
    assert "param.grad is not None" in engine_src


def test_p0sym_uses_host_objective_no_global_logits_and_keeps_backbone_grad():
    from prototail_gcd.baselines.simgcd.components import DistillLoss

    model, plugin = _attach(read_only=False, proto_sym=True)
    n, views = 4, 2
    raw_patch = torch.randn(views * n, 9, FEAT)
    raw_ce = torch.randn(views * n, FEAT)
    raw_cl = torch.randn(views * n, FEAT)
    patch_tokens = model.contrastive_backbone(raw_patch)
    cl_feat = model.contrastive_backbone(raw_cl)
    ce_feat = model.classification_backbone(raw_ce)
    logits = model.classification_head(ce_feat)
    out = ModelOutput(branches={
        "classification": BranchOutput(global_features=ce_feat, logits=logits),
        "contrastive": BranchOutput(global_features=cl_feat, patch_tokens=patch_tokens),
    })
    criterion = DistillLoss(
        warmup_epochs=30,
        total_epochs=100,
        num_views=views,
        warmup_temperature=0.07,
        teacher_temperature=0.04,
        student_temperature=0.1,
    )
    context = {
        "epoch": 0,
        "estimated_frequencies": torch.ones(CLASSES),
        "cluster_criterion": criterion,
        "baseline_student_temp": 0.1,
        "baseline_supervised_weight": 0.35,
        "baseline_distribution_loss_weight": 1.0,
        "baseline_distribution_power": 1.1,
    }
    out = plugin.augment_output(out, context)
    batch = TrainingBatch(
        views=(torch.zeros(n, 3, 4, 4),) * views,
        known_targets=torch.tensor([0, 1, -1, -1]),
        labeled_mask=torch.tensor([True, True, False, False]),
        sample_ids=torch.arange(n),
    )
    losses = plugin.compute_losses(out, batch, context)
    expected = (
        0.65 * (losses["part_distill"] + 1.0 * losses["part_dist_reg"])
        + 0.35 * losses["part_sup_ce"]
    )
    assert torch.allclose(losses["part_classification"], expected, atol=1e-5)

    model.zero_grad(set_to_none=True)
    losses["total"].backward()

    def norm(params):
        return sum(float(p.grad.norm()) for p in params if p.grad is not None)

    # No global logits in loss -> zero grad into classification head/backbone.
    assert norm(model.classification_backbone.parameters()) == 0.0
    assert norm(model.classification_head.parameters()) == 0.0
    # Keeps gradient into contrastive backbone and plugin parts.
    assert norm(model.contrastive_backbone.parameters()) > 0.0
    assert norm(plugin.components.parts.parameters()) > 0.0


def test_p0sym_cli_and_launcher():
    text = (SRC / "prototail_gcd" / "train.py").read_text(encoding="utf-8")
    assert '"p0sym"' in text
    runner = (ROOT / "v5" / "kaggle_train.py").read_text(encoding="utf-8")
    assert '"p0sym"' in runner
    wave = _load("v6_wave_sym", ROOT / "tools" / "kaggle_wave1.py")
    assert wave.EXP_SPECS["m2-p0sym-pr"][0] == [
        "--recipe", "m2", "--proto", "p0sym", "--paired-rng"
    ]
    assert wave._slug_ok("pt-m2-p0sym-pr-in100-s0-v6")
    assert wave._slug_ok("pt-m1-p0sym-pr-in100-s0-v6")


# ---------------------------------------------------------------- paired RNG
def test_reseed_epoch_is_deterministic_and_epoch_dependent():
    reseed_epoch(0, 3)
    a = torch.multinomial(torch.ones(100), 20, replacement=True)
    torch.randn(1000)  # unrelated RNG use in between must not matter
    reseed_epoch(0, 3)
    b = torch.multinomial(torch.ones(100), 20, replacement=True)
    reseed_epoch(0, 4)
    c = torch.multinomial(torch.ones(100), 20, replacement=True)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_train_cli_accepts_new_flags():
    text = (SRC / "prototail_gcd" / "train.py").read_text(encoding="utf-8")
    assert '"--proto-read-only"' in text and '"--paired-rng"' in text
    runner = (ROOT / "v5" / "kaggle_train.py").read_text(encoding="utf-8")
    assert 'cmd.append("--proto-read-only")' in runner
    assert 'cmd.append("--paired-rng")' in runner


# ------------------------------------------------------------- launcher/tool
def test_launcher_has_v6_exps():
    wave = _load("v6_wave", ROOT / "tools" / "kaggle_wave1.py")
    flags, _ = wave.EXP_SPECS["m2-p0-ro-pr"]
    assert flags == ["--recipe", "m2", "--proto", "p0", "--proto-read-only", "--paired-rng"]
    assert "--paired-rng" in wave.EXP_SPECS["m2-pr"][0]
    assert [r[0] for r in wave.BATCHES["6-v6-decide"]["runs"]] == [
        "m2-pr", "m2-p0-pr", "m2-p0-ro-pr", "m1-pr", "m1-p0-pr"]
    for key in ("m1-p0-ro-pr", "m2-p0-ro-tail-pr"):
        slug = f"pt-{key}-in100-s0-v6"
        assert wave._slug_ok(slug), slug


def test_compare_marks_disabled_p0_invalid(tmp_path):
    tool = _load("v6_compare", ROOT / "tools" / "v6_compare.py")
    rec = {"baseline": "bacon", "epoch": 50, "method": {"applied": False},
           "test": {"km_multi_all_mean": 85.0, "km_multi_old_mean": 86.0,
                    "km_multi_new_mean": 84.0}}
    log = tmp_path / "bad.log"
    log.write_text("\n".join([
        "[Runner] launch: python kaggle_train.py --run-name pt_m2_p0_x --recipe m2 --proto p0",
        "Composition:              v4_mode=m2_gated | proto=p0 | proto_tail=off",
        "  [2] ProtoTail Parts:      DISABLED",
        json.dumps(rec),
        "Training finished successfully!",
    ]), encoding="utf-8")
    info = tool.parse_log(log)
    assert info["status"].startswith("INVALID")
    assert info["all"] == 85.0
