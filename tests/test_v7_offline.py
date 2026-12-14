"""v7 offline tools (tools/offline): analysis maths on synthetic data, and the
checkpoint/snapshot loader on a tiny DINOv2-shaped model."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "v5" / "src"
OFF = ROOT / "tools" / "offline"
for p in (SRC, OFF):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import o1_leak_anatomy as o1  # noqa: E402
import o2_prior_audit as o2  # noqa: E402
import o4_part_ceiling as o4  # noqa: E402
import o5_trajectory as o5  # noqa: E402
import pt_offline_common as common  # noqa: E402


# ----------------------------------------------------------------- O2
def _cosine_logits(n_per_class, num_classes=20, dim=32, seed=0, spread=0.35):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(num_classes, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    xs, ys = [], []
    for c, n in enumerate(n_per_class):
        x = centers[c] + spread * rng.normal(size=(n, dim))
        xs.append(x / np.linalg.norm(x, axis=1, keepdims=True))
        ys.append(np.full(n, c))
    x, y = np.concatenate(xs), np.concatenate(ys)
    return x @ centers.T, y  # cosine logits in [-1, 1], like CosineClassifier


def test_code_prior_is_flat_on_cosine_logits_even_for_a_long_tail():
    num_known = 10
    counts = np.array([200, 150, 120, 90, 70, 50, 40, 30, 20, 10] + [400, 200, 100, 60, 30, 15, 8, 5, 3, 2])
    logits, y = _cosine_logits(counts)
    labeled = np.zeros_like(y, dtype=bool)
    for c in range(num_known):
        idx = np.flatnonzero(y == c)
        labeled[idx[: len(idx) // 2]] = True
    est_t1 = o2.repo_estimate(logits, y, labeled, 20, num_known, 1.0)
    est_t01 = o2.repo_estimate(logits, y, labeled, 20, num_known, 0.1)
    nov_t1 = np.sort(est_t1[num_known:])
    true_ratio = counts[num_known:].max() / counts[num_known:].min()
    assert true_ratio == 200
    assert nov_t1[-1] / nov_t1[0] < 2.0          # T=1 on cosine logits: almost flat
    nov_t01 = np.sort(est_t01[num_known:])
    assert nov_t01[-1] / nov_t01[0] > nov_t1[-1] / nov_t1[0]  # sharper temperature keeps more tail
    assert est_t1[:num_known].tolist() == np.bincount(y[labeled], minlength=num_known)[:num_known].tolist()
    prof = o2.profile(est_t1, num_known)
    assert 0 < prof["known_share_of_target_pct"] < 100


def test_softcon_composition_partitions_the_positive_mass():
    counts = np.array([60] * 10 + [60] * 10)
    logits, y = _cosine_logits(counts, seed=1)
    labeled = np.zeros_like(y, dtype=bool)
    for c in range(10):
        idx = np.flatnonzero(y == c)
        labeled[idx[:30]] = True
    out = o2.softcon_composition(logits, y, labeled, counts.astype(float), 10, batches=20, batch_size=64)
    assert abs(out["same_class"] + out["novel_known_pairs"] + out["other_wrong"] - 100.0) < 0.05  # 2-dp rounding
    assert 0.0 <= out["keep_rate_unl_novel_pct"] <= 100.0


# ----------------------------------------------------------------- O1
def test_semantic_rank_and_absorption():
    means = np.eye(4)
    means[3] = np.array([0.9, 0.1, 0, 0]) / np.linalg.norm([0.9, 0.1, 0, 0])
    rank = o1.semantic_rank(means, num_known=2)
    assert rank[3, 0] == 1 and rank[3, 1] == 2
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    mapped = [np.array([0, 0, 1, 1, 2, 2, 0, 0])]  # novel class 3 swallowed by known class 0
    counts = np.array([10, 5, 4, 3])
    rows = o1.absorption_table(y, mapped, 2, counts, rank)
    row3 = [r for r in rows if r["novel_class"] == 3][0]
    assert row3["pct_to_known"] == 100.0 and row3["main_absorber"] == 0 and row3["absorber_ep0_rank"] == 1
    assert o5.absorbed_classes(y, mapped, 2, 4) == {3}


def test_head_leak_counts_dead_columns():
    y = np.array([0, 1, 2, 3, 2, 3])
    logits = np.zeros((6, 4))
    logits[np.arange(6), [0, 1, 0, 2, 2, 2]] = 1.0  # column 3 never wins
    out = o1.head_leak(logits, y, 2)
    assert out["dead_novel_cols"] == 1 and out["active_novel_cols"] == 1
    assert out["nov_to_kn_pct"] == 25.0


# ----------------------------------------------------------------- O4
def test_part_head_learns_and_targets_are_sound():
    rng = np.random.default_rng(0)
    n, p, d, c = 120, 6, 16, 4
    y = np.repeat(np.arange(c), n // c)
    tokens = rng.normal(size=(n, p, d)).astype(np.float32)
    tokens[np.arange(n), 0, :c] += 4.0 * np.eye(c)[y]  # class signal lives in ONE patch
    labeled = np.zeros(n, dtype=bool)
    labeled[(y < 2) & (np.arange(n) % 2 == 0)] = True
    idx_k, t_k = o4._targets("known", y, labeled, None, 2, c, 0)
    assert set(t_k.tolist()) <= {0, 1} and labeled[idx_k].all()
    idx_o, t_o = o4._targets("oracle", y, labeled, None, 2, c, 0)
    assert np.array_equal(t_o, y)
    head = o4.PartHead(d, c, slots=2, adapter="mlp")
    torch.manual_seed(0)
    with torch.no_grad():
        before = torch.nn.functional.cross_entropy(head(torch.from_numpy(tokens))[1] / 0.1, torch.from_numpy(y))
    o4.train_head(head, tokens, idx_o, t_o, epochs=30, batch_size=32, lr=1e-2, device=torch.device("cpu"), seed=0)
    with torch.no_grad():
        after = torch.nn.functional.cross_entropy(head(torch.from_numpy(tokens))[1] / 0.1, torch.from_numpy(y))
    assert float(after) < 0.5 * float(before)
    emb = o4.embed_parts(head, tokens, torch.device("cpu"))
    assert emb.shape == (n, d) and np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)


# ------------------------------------------------------------ loader
FEAT = 8


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(FEAT)
        self.fc1 = nn.Linear(FEAT, FEAT)

    def forward(self, x):
        return x + self.fc1(self.norm1(x))


class _TinyViT(nn.Module):
    num_register_tokens = 0

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(3, FEAT)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, FEAT))
        self.pos_embed = nn.Parameter(torch.randn(1, 5, FEAT))
        self.blocks = nn.ModuleList([_Block(), _Block()])
        self.norm = nn.LayerNorm(FEAT)

    def prepare_tokens_with_masks(self, images):
        t = self.patch_embed(images.transpose(1, 2))
        return torch.cat([self.cls_token.expand(t.shape[0], -1, -1), t], 1) + self.pos_embed


def _install_fakes(monkeypatch, seed_box):
    from prototail_gcd.baselines import registry
    from prototail_gcd.baselines.bacon.adapter import BaConAdapter
    from prototail_gcd.baselines.bacon.model import BaConNetwork, BaConProjectionHead, CosineClassifier
    import prototail_gcd.data as data_mod
    import prototail_gcd.models.dino_backbone as dino
    from prototail_gcd.models.dino_backbone import set_finetune_blocks

    class _Adapter(BaConAdapter):
        def build_model(self, model_config, baseline_config, num_classes):
            torch.manual_seed(seed_box[0])  # "pretrained" trunk: same seed -> same trunk
            a, b = _TinyViT(), _TinyViT()
            torch.manual_seed(seed_box[0])
            b.load_state_dict(a.state_dict())
            set_finetune_blocks(a, 1)
            set_finetune_blocks(b, 1)
            return BaConNetwork(a, CosineClassifier(FEAT, 4, norm_last_layer=True), b,
                                BaConProjectionHead(in_dim=FEAT, out_dim=8, num_layers=1, hidden_dim=8,
                                                    bottleneck_dim=8, use_bn=False, norm_last_layer=True),
                                finetune_from_block=1)

    class _Data:
        num_classes = 4
        known_class_ids = (0, 1)
        class_counts = (10, 5, 4, 3)
        evaluation_loaders = {"test": [(torch.randn(3, 3, 4), torch.tensor([0, 2, 3]), torch.arange(3))]}

    monkeypatch.setattr(registry, "build_baseline", lambda name: _Adapter())
    monkeypatch.setattr(data_mod, "get_dataset_adapter", lambda name: type("A", (), {"build": staticmethod(lambda cfg: _Data())}))
    monkeypatch.setattr(dino, "backbone_spec", lambda name: {"feature_dim": FEAT})
    return _Adapter


def _cfg():
    return {"data": {"name": "imagenet100", "root": "x", "protocol": {"known_class_count": 2}},
            "optimization": {"num_workers": 2, "batch_size": 128},
            "model": {"backbone": "dinov2_vitb14", "finetune_from_block": 1},
            "baseline": {"name": "bacon", "resolved": {}}, "method": {"enabled": False, "config": {}}}


def test_loader_accepts_snapshot_and_rejects_missing_trained_keys(monkeypatch, tmp_path):
    from prototail_gcd.v7_diag import snapshot_state_dict

    seed_box = [0]
    adapter_cls = _install_fakes(monkeypatch, seed_box)
    trained = adapter_cls().build_model({}, {}, 4)
    with torch.no_grad():
        for p in trained.contrastive_backbone.blocks[1].parameters():
            p.add_(0.5)
    snap = tmp_path / "snap.pt"
    torch.save({"snapshot": True, "model": snapshot_state_dict(trained), "epoch": 6, "config": _cfg(),
                "estimated_frequencies": torch.tensor([5.0, 2.0, 3.0, 3.0])}, snap)
    run = common.load_run(snap, tag="t", data_root=Path("d"), splits_root=Path("s"), device=torch.device("cpu"))
    assert run.is_snapshot and run.epoch == 6 and run.method is None
    for k, v in trained.state_dict().items():
        assert torch.equal(run.model.state_dict()[k], v), k  # trunk rebuilt + snapshot merged = trained model
    arrays = common.extract(run, "test", device=torch.device("cpu"), fp16=False)
    assert arrays["cl"].shape == (3, FEAT) and arrays["logits"].shape == (3, 4)
    assert arrays["estimated_frequencies"].tolist() == [5.0, 2.0, 3.0, 3.0]

    bad = {k: v for k, v in snapshot_state_dict(trained).items() if not k.startswith("classification_head.")}
    full_bad = tmp_path / "bad.pt"
    torch.save({"snapshot": True, "model": bad, "epoch": 6, "config": _cfg()}, full_bad)
    with pytest.raises(RuntimeError, match="load failed"):
        common.load_run(full_bad, tag="bad", data_root=Path("d"), splits_root=Path("s"), device=torch.device("cpu"))
