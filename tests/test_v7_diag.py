"""v7 diagnostics: xce control, dlogit/dpatch, loss window, oracle prior,
snapshots and the gradient probe (through the REAL BaCon adapter on a tiny
DINOv2-shaped backbone, so the probe is checked on the code path it will
measure on Kaggle)."""

import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "v5" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prototail_gcd.baselines.bacon.adapter import BaConAdapter  # noqa: E402
from prototail_gcd.baselines.bacon.model import (  # noqa: E402
    BaConNetwork,
    BaConProjectionHead,
    CosineClassifier,
)
from prototail_gcd.contracts import BranchOutput, ModelOutput, TrainingBatch  # noqa: E402
from prototail_gcd.methods.prototail import ProtoTailPlugin  # noqa: E402
from prototail_gcd.models.dino_backbone import set_finetune_blocks  # noqa: E402
from prototail_gcd.training.engine import TrainingEngine  # noqa: E402
from prototail_gcd import v7_diag  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


FEAT = 16
CLASSES = 6
KNOWN = 3
PATCHES = 4


# ------------------------------------------------------------ tiny DINOv2
class _Block(nn.Module):
    # DINOv2 blocks have no numeric children (attn.qkv, mlp.fc1, ls1.gamma);
    # parse_block_index relies on that, so the stub mirrors it.
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(FEAT)
        self.fc1 = nn.Linear(FEAT, FEAT)
        self.fc2 = nn.Linear(FEAT, FEAT)

    def forward(self, x):
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm1(x))))


class TinyViT(nn.Module):
    """Exposes what dino_backbone.py touches: prepare_tokens_with_masks,
    blocks, norm, num_register_tokens, patch_embed/cls_token/pos_embed."""

    num_register_tokens = 0

    def __init__(self, depth=2):
        super().__init__()
        self.patch_embed = nn.Linear(3, FEAT)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, FEAT))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + PATCHES, FEAT))
        self.blocks = nn.ModuleList([_Block() for _ in range(depth)])
        self.norm = nn.LayerNorm(FEAT)

    def prepare_tokens_with_masks(self, images):  # images: [B, 3, PATCHES]
        tokens = self.patch_embed(images.transpose(1, 2))
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        return torch.cat([cls, tokens], dim=1) + self.pos_embed


def _baseline_config():
    train = _load("v7_train_cfg", SRC / "prototail_gcd" / "train.py")
    cfg = train.load_experiment(ROOT / "v5" / "configs" / "experiment_bacon.yaml")
    resolved = dict(cfg["baseline"]["resolved"])
    resolved.update(projection_dim=32, hidden_dim=32, bottleneck_dim=16, num_mlp_layers=2)
    return resolved


def _model(seed=0):
    torch.manual_seed(seed)
    ce_bb, cl_bb = TinyViT(), TinyViT()
    set_finetune_blocks(ce_bb, 1)
    set_finetune_blocks(cl_bb, 1)
    cfg = _baseline_config()
    head = CosineClassifier(FEAT, CLASSES, norm_last_layer=True)
    proj = BaConProjectionHead(in_dim=FEAT, out_dim=cfg["projection_dim"], num_layers=cfg["num_mlp_layers"],
                               hidden_dim=cfg["hidden_dim"], bottleneck_dim=cfg["bottleneck_dim"],
                               use_bn=False, norm_last_layer=True)
    return BaConNetwork(ce_bb, head, cl_bb, proj, finetune_from_block=1), cfg


def _batch(n=8, views=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    labeled = torch.zeros(n, dtype=torch.bool)
    labeled[: n // 2] = True
    targets = torch.randint(0, KNOWN, (n,), generator=g)
    targets[n // 2:] = -1
    return TrainingBatch(
        views=tuple(torch.randn(n, 3, PATCHES, generator=g) for _ in range(views)),
        known_targets=torch.where(labeled, targets, torch.zeros_like(targets)),
        labeled_mask=labeled,
        sample_ids=torch.arange(n),
        original_labeled_mask=labeled.clone(),
    )


def _engine(model, cfg, *, plugin=None, context_extra=None):
    adapter = BaConAdapter()
    groups = adapter.optimizer_groups(model, cfg)
    optimizers = {name: torch.optim.SGD([p for g in grp for p in g["params"]], lr=0.1, momentum=0.9)
                  for name, grp in groups.items()}
    if plugin is not None:
        optimizers["prototail_part"] = torch.optim.SGD(plugin.components.parameters(), lr=0.05)
    context = dict(adapter.create_training_context(cfg, num_views=2, total_epochs=10))
    freq = torch.tensor([20.0, 10.0, 5.0, 8.0, 8.0, 8.0])
    context.update(
        num_classes=CLASSES,
        num_known_classes=KNOWN,
        total_epochs=10,
        estimated_frequencies=freq,
        logit_adjustment=torch.log((freq / freq.sum()).pow(0.5)),
    )
    context.update(context_extra or {})
    return TrainingEngine(model=model, baseline=adapter, optimizers=optimizers, baseline_config=cfg,
                          method=plugin, method_config=(plugin.config if plugin else {}),
                          context=context, schedulers={}, use_fp16=False)


def _plugin_cfg(**flags):
    return {"num_slots": 2, "part_weight": 0.5, "temperature": 0.1, "part_loss_weight": 1.0,
            "gate_bound_weight": 0.05, "capacity_regularization_weight": 0.0,
            "gate_learning_rate": 0.01, "prototype_warmup_epochs": 30,
            "novel_prototype_end_epoch": 60, "prototype_momentum": 0.99,
            "pseudo_confidence": 0.7, **flags}


# ------------------------------------------------------------------- tests
def test_parse_epoch_list():
    assert v7_diag.parse_epoch_list("5,6,7,10-12") == (5, 6, 7, 10, 11, 12)
    assert v7_diag.parse_epoch_list(None) == ()
    with pytest.raises(ValueError):
        v7_diag.parse_epoch_list("0,3")


def test_xce_equals_fused_ce_without_part_term():
    model, _cfg = _model()
    plugin = ProtoTailPlugin()
    plugin.attach(model, _plugin_cfg(part_weight=0.0), CLASSES, FEAT)
    batch = _batch()
    out = BaConAdapter().forward(model, batch)
    out = plugin.augment_output(out, {"epoch": 3})
    fused = plugin.compute_losses(out, batch, {"epoch": 3, "estimated_frequencies": torch.ones(CLASSES)})
    xce = v7_diag.extra_labeled_ce(out, batch, temperature=0.1)
    assert torch.allclose(fused["part_classification"], xce, atol=1e-6)


def _plugin_grads(**flags):
    model, _cfg = _model()
    plugin = ProtoTailPlugin()
    plugin.attach(model, _plugin_cfg(**flags), CLASSES, FEAT)
    batch = _batch()
    out = BaConAdapter().forward(model, batch)
    ctx = {"epoch": 3, "estimated_frequencies": torch.ones(CLASSES)}
    out = plugin.augment_output(out, ctx)
    losses = plugin.compute_losses(out, batch, ctx)
    model.zero_grad(set_to_none=True)
    losses["total"].backward()

    def norm(module):
        return sum(float(p.grad.norm()) for p in module.parameters() if p.grad is not None)

    return {"cl_backbone": norm(model.contrastive_backbone), "ce_backbone": norm(model.classification_backbone),
            "head": norm(model.classification_head), "parts": norm(plugin.components.parts),
            "window_on": float(losses["window_on"]), "total": float(losses["total"])}


def test_detach_logits_and_patch_split_the_two_paths():
    free = _plugin_grads()
    dlogit = _plugin_grads(proto_detach_logits=True)
    dpatch = _plugin_grads(proto_detach_patch=True)
    assert free["head"] > 0 and free["ce_backbone"] > 0 and free["cl_backbone"] > 0
    assert dlogit["head"] == 0.0 and dlogit["ce_backbone"] == 0.0
    assert dlogit["cl_backbone"] > 0 and dlogit["parts"] > 0
    assert dpatch["cl_backbone"] == 0.0 and dpatch["parts"] > 0
    assert dpatch["head"] > 0 and dpatch["ce_backbone"] > 0


def test_loss_window_zeroes_everything_outside():
    # context epoch 3 (= log epoch 4). Window that starts at index 20 -> off.
    late = _plugin_grads(proto_loss_start_epoch=20)
    assert late["window_on"] == 0.0 and late["total"] == 0.0
    assert late["head"] == 0.0 and late["cl_backbone"] == 0.0 and late["parts"] == 0.0
    # early-only window ending at index 3 (exclusive) -> epoch 3 is off
    early = _plugin_grads(proto_loss_end_epoch=3)
    assert early["window_on"] == 0.0 and early["total"] == 0.0
    inside = _plugin_grads(proto_loss_start_epoch=0, proto_loss_end_epoch=10)
    assert inside["window_on"] == 1.0 and inside["total"] > 0


def test_oracle_prior_convention():
    counts = [50, 10, 30, 2, 40, 7]
    prior = v7_diag.oracle_prior(counts, KNOWN)
    assert prior.tolist() == [50.0, 10.0, 30.0, 40.0, 7.0, 2.0]
    line = v7_diag.prior_summary(prior, KNOWN)
    assert "Known" in line and "Novel" in line


def test_snapshot_drops_frozen_trunk_only():
    model, _ = _model()
    plugin = ProtoTailPlugin()
    plugin.attach(model, _plugin_cfg(), CLASSES, FEAT)
    keys = set(v7_diag.snapshot_state_dict(model))
    assert any(k.startswith("classification_backbone.blocks.1.") for k in keys)
    assert any(k.startswith("contrastive_backbone.blocks.1.") for k in keys)
    assert not any(k.startswith("classification_backbone.blocks.0.") for k in keys)
    assert not any("patch_embed" in k or "pos_embed" in k or "cls_token" in k for k in keys)
    assert not any(k.startswith("contrastive_backbone.norm.") for k in keys)
    assert any(k.startswith("classification_head.") for k in keys)
    assert any(k.startswith("prototail.") for k in keys)
    # every kept key, merged into a fresh model, reproduces the original
    fresh, _ = _model(seed=1)
    p2 = ProtoTailPlugin()
    p2.attach(fresh, _plugin_cfg(), CLASSES, FEAT)
    missing, unexpected = fresh.load_state_dict(v7_diag.snapshot_state_dict(model), strict=False)
    assert not unexpected
    assert all(v7_diag.is_trunk_key(k, 1) for k in missing)


def _train_one_epoch(probe_epochs, xce=0.0, seed=0):
    model, cfg = _model(seed)
    engine = _engine(model, cfg, context_extra={"grad_probe_epochs": probe_epochs, "extra_ce_weight": xce})
    torch.manual_seed(123)
    batches = [_batch(seed=s) for s in range(3)]
    metrics = engine.train_epoch(batches, 2)
    return model, engine, metrics


def test_grad_probe_reports_every_term_and_changes_nothing(capsys):
    plain, _, m_plain = _train_one_epoch(())
    probed, engine, m_probed = _train_one_epoch((3,))  # epoch index 2 -> log epoch 3
    out = capsys.readouterr().out
    assert "[GRAD PROBE] ep=  3" in out
    records = engine.context["grad_probe_records"]
    assert len(records) == 1
    terms = records[0]["terms"]
    for key in ("classification", "distillation", "distribution", "contrastive",
                "supervised_contrastive", "soft_contrastive", "TOTAL"):
        assert key in terms, key
    assert terms["classification"]["ce_block"]["norm"] > 0
    assert terms["contrastive"]["cl_block"]["norm"] > 0
    assert terms["classification"]["cl_block"] is None or terms["classification"]["cl_block"]["norm"] == 0.0
    # the probe is pure measurement: identical training with or without it
    for (n1, p1), (n2, p2) in zip(plain.state_dict().items(), probed.state_dict().items()):
        assert n1 == n2 and torch.equal(p1, p2), n1
    assert m_plain["total"] == m_probed["total"]


def test_grad_probe_sees_frozen_block_and_restores_flags():
    model, cfg = _model()
    for p in model.classification_backbone.blocks[1].parameters():
        p.requires_grad_(False)  # LP-FT warmup state
    engine = _engine(model, cfg)
    rec = v7_diag.run_grad_probe(engine, _batch(), 0)
    assert rec["terms"]["classification"]["ce_block"]["norm"] > 0  # virtual gradient
    assert not any(p.requires_grad for p in model.classification_backbone.blocks[1].parameters())


def test_xce_through_engine_adds_the_term():
    _, _, m0 = _train_one_epoch((), xce=0.0)
    _, _, m1 = _train_one_epoch((), xce=1.0)
    assert "extra_ce" in m1 and m1["extra_ce"] > 0
    assert m1["total"] > m0["total"]


def test_oracle_prior_mode_in_before_epoch():
    model, cfg = _model()
    adapter = BaConAdapter()
    loader = [(torch.randn(6, 3, PATCHES), torch.tensor([0, 1, 2, 0, 1, 2]), torch.arange(6),
               torch.tensor([True, True, True, False, False, False]))]
    counts = (40, 20, 10, 5, 30, 15)
    ctx = {"distribution_loader": loader, "num_classes": CLASSES, "num_known_classes": KNOWN,
           "class_counts": counts, "prior_mode": "oracle"}
    out = adapter.before_epoch(model, 0, ctx, cfg)
    assert out["estimated_frequencies"].tolist() == [40.0, 20.0, 10.0, 30.0, 15.0, 5.0]
    ctx["prior_mode"] = "estimated"
    est = adapter.before_epoch(model, 0, ctx, cfg)["estimated_frequencies"]
    assert est[:KNOWN].tolist() == [1.0, 1.0, 1.0]  # labeled bincount (one each)


def test_cli_and_runner_and_launcher_know_v7():
    text = (SRC / "prototail_gcd" / "train.py").read_text(encoding="utf-8")
    for flag in ("--proto-detach-logits", "--proto-detach-patch", "--proto-loss-start-epoch",
                 "--proto-loss-end-epoch", "--extra-ce-weight", "--prior-mode", "--save-epochs",
                 "--grad-probe-epochs"):
        assert f'"{flag}"' in text, flag
    runner = (ROOT / "v5" / "kaggle_train.py").read_text(encoding="utf-8")
    assert 'cmd.append("--proto-detach-logits")' in runner and '"--grad-probe-epochs"' in runner
    wave = _load("v7_wave", ROOT / "tools" / "kaggle_wave1.py")
    runs = [r[0] for r in wave.BATCHES["8-v7-diag"]["runs"]]
    assert runs == ["m2-xce-pr", "m2-p0-dlogit-pr", "m2-p0-dpatch-pr", "m2-p0-late-pr", "m2-p0-snap-pr"]
    for key in runs:
        flags = wave.EXP_SPECS[key][0]
        assert "--grad-probe-epochs" in flags and "--save-epochs" in flags, key
    for key, (flags, _desc) in wave.EXP_SPECS.items():
        if key.startswith(("m2-snap", "m2-p0-snap", "m2-xce", "m2-p0-dlogit", "m2-oprior", "m2-osprior",
                           "m2-p0-dpatch", "m2-p0-late", "m2-p0-early")):
            assert "--paired-rng" in flags, key
            assert wave._slug_ok(f"pt-{key}-in100-s0-v7"), key


def test_sampling_prior_matches_batch_composition():
    # 2 known (labeled + unlabeled), 2 novel (unlabeled only)
    y = np.array([0] * 6 + [1] * 2 + [0] * 4 + [1] * 4 + [2] * 8 + [3] * 2)
    labeled = np.array([True] * 8 + [False] * 18)
    prior = v7_diag.sampling_prior(y, labeled, 4, 2, power=1.1)
    target = prior.double().pow(1.1)
    target = target / target.sum()
    # batch = 0.5 * labeled share + 0.5 * unlabeled share
    expected = np.array([0.5 * 6 / 8 + 0.5 * 4 / 18, 0.5 * 2 / 8 + 0.5 * 4 / 18, 0.5 * 8 / 18, 0.5 * 2 / 18])
    assert np.allclose(target.numpy(), expected, atol=1e-6)
    assert float(target[:2].sum()) > 0.5  # the batch over-represents Known vs the dataset (16/26)


def test_oracle_sampling_mode_in_before_epoch():
    model, cfg = _model()
    adapter = BaConAdapter()
    # Real distribution_loader masks unlabeled targets to UNKNOWN_TARGET (-1).
    y_true = torch.tensor([0, 1, 2, 0, 1, 3, 4, 4, 5])
    labeled = torch.tensor([True, True, True, False, False, False, False, False, False])
    y_masked = torch.where(labeled, y_true, torch.full_like(y_true, -1))
    counts = (2, 2, 1, 1, 2, 1)
    loader_masked = [(torch.randn(9, 3, PATCHES), y_masked, torch.arange(9), labeled)]
    loader_unmasked = [(torch.randn(9, 3, PATCHES), y_true, torch.arange(9), labeled)]
    ctx = {"distribution_loader": loader_masked, "num_classes": CLASSES, "num_known_classes": KNOWN,
           "class_counts": counts, "prior_mode": "oracle_sampling"}
    out_masked = adapter.before_epoch(model, 0, ctx, cfg)["estimated_frequencies"]
    ctx_unmasked = {**ctx, "distribution_loader": loader_unmasked}
    out_unmasked = adapter.before_epoch(model, 0, ctx_unmasked, cfg)["estimated_frequencies"]
    assert out_masked.shape == (CLASSES,) and torch.all(out_masked > 0)
    assert torch.allclose(out_masked, out_unmasked, atol=1e-6)
