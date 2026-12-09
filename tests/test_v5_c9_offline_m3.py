"""C9 acceptance: offline M3 analysis runs on CPU and reports the right fields."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load():
    spec = importlib.util.spec_from_file_location("v5_offline_m3", TOOLS / "offline_m3.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


m3 = _load()


def _synth(n_known=6, per_class=12, dim=8, seed=0):
    """Long-tailed synthetic set so Many/Med/Few buckets are all non-empty."""
    rng = np.random.default_rng(seed)
    n_classes = n_known * 2
    centroids = rng.normal(size=(n_classes, dim)).astype(np.float32)
    feats, labels = [], []
    for c in range(n_classes):
        # 30, 20, 12, 8, 4, 2 ... decays with the class index
        count = max(2, int(per_class * (0.55 ** (c % n_known))))
        for _ in range(count):
            feats.append(centroids[c] + 0.1 * rng.normal(size=dim).astype(np.float32))
            labels.append(c)
    feats = np.asarray(feats, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    return feats, labels


def test_analyse_returns_expected_fields():
    ep0, y = _synth()
    final = ep0 + 0.01
    result = m3.analyse(ep0, final, y, 6, sharpness=12.0, percentile=25.0)
    for key in ("tau_D_ep0_ncm", "tau_kn", "credibility_k", "groups", "auroc_known_vs_novel"):
        assert key in result
    assert 0.0 <= result["tau_D_ep0_ncm"] <= 1.0
    assert "g_fixed" in result["auroc_known_vs_novel"]
    assert "g_support" in result["auroc_known_vs_novel"]
    # Separable synthetic data: gate should rank novel above known.
    assert result["auroc_known_vs_novel"]["g_fixed"] > 0.5


def test_groups_cover_known_and_novel():
    ep0, y = _synth()
    result = m3.analyse(ep0, ep0, y, 6, sharpness=12.0, percentile=25.0)
    names = set(result["groups"])
    assert "known_many" in names or "known_few" in names
    assert "novel_siblings" in names
    total = sum(stats["n"] for stats in result["groups"].values())
    assert total > 0


def test_cli_end_to_end(tmp_path=None):
    ep0, y = _synth()
    base = Path(__file__).resolve().parent
    ep0_path = base / "_m3_ep0.npz"
    final_path = base / "_m3_final.npz"
    out_path = base / "_m3_out.json"
    try:
        np.savez_compressed(ep0_path, test_cl=ep0)
        np.savez_compressed(final_path, test_ce=ep0, test_y=y)
        proc = subprocess.run(
            [
                sys.executable, str(TOOLS / "offline_m3.py"),
                "--ep0", str(ep0_path), "--final", str(final_path),
                "--n-known", "6", "--out", str(out_path),
            ],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert data["n_known"] == 6
        assert "AUROC" in proc.stdout
    finally:
        for p in (ep0_path, final_path, out_path):
            if p.exists():
                p.unlink()
