"""C2 acceptance: summary window means equal a manual average of logged evals."""

import importlib.util
import json
from pathlib import Path
import sys

TRAIN_PATH = Path(__file__).resolve().parents[1] / "v5" / "src" / "prototail_gcd" / "train.py"


def _load_train_module():
    spec = importlib.util.spec_from_file_location("v5_train_under_test", TRAIN_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


train = _load_train_module()


def _record(epoch: int, all_mean: float, old: float, new: float, k_few: float, u_few: float):
    return {
        "epoch": epoch,
        "test": {
            "km_multi_all_mean": all_mean,
            "km_multi_old_mean": old,
            "km_multi_new_mean": new,
            "km_multi_k_few_mean": k_few,
            "km_multi_u_few_mean": u_few,
        },
        "unlabeled_train": {
            "km_multi_all_mean": all_mean - 5.0,
            "km_multi_old_mean": old - 2.0,
            "km_multi_new_mean": new - 8.0,
        },
    }


def test_window_mean_matches_manual_average():
    records = [
        _record(10, 70.0, 80.0, 60.0, 40.0, 30.0),
        _record(50, 81.0, 88.0, 74.0, 66.0, 55.0),
        _record(60, 83.0, 89.0, 77.0, 68.0, 58.0),
        _record(70, 82.0, 90.0, 74.0, 67.0, 56.0),
    ]
    means, epochs = train._window_means(records, 50)

    assert epochs == [50, 60, 70], epochs
    # Manual average of the logged KM-5 lines inside the window.
    assert means["test"]["km_multi_all_mean"] == round((81.0 + 83.0 + 82.0) / 3, 2)
    assert means["test"]["km_multi_new_mean"] == round((74.0 + 77.0 + 74.0) / 3, 2)
    assert means["test"]["km_multi_u_few_mean"] == round((55.0 + 58.0 + 56.0) / 3, 2)
    assert means["du"]["km_multi_all_mean"] == round((76.0 + 78.0 + 77.0) / 3, 2)
    assert means["test"]["km_multi_all_mean_n"] == 3
    # Epoch 10 is outside the window and must not contribute.
    assert means["test"]["km_multi_all_mean"] != round((70.0 + 81.0 + 83.0 + 82.0) / 4, 2)


def test_window_mean_ignores_single_restart_epochs():
    """An epoch evaluated without KM-5 has no km_multi_* keys and is skipped."""
    records = [
        {"epoch": 60, "test": {"all_acc": 75.0}, "unlabeled_train": {"all_acc": 70.0}},
        _record(70, 80.0, 86.0, 74.0, 60.0, 50.0),
        _record(80, 82.0, 88.0, 76.0, 62.0, 52.0),
    ]
    means, epochs = train._window_means(records, 50)
    assert epochs == [60, 70, 80]
    assert means["test"]["km_multi_all_mean"] == 81.0
    assert means["test"]["km_multi_all_mean_n"] == 2


def test_window_mean_omits_missing_metrics():
    records = [_record(50, 81.0, 88.0, 74.0, 66.0, 55.0)]
    means, _ = train._window_means(records, 50)
    assert "global_kmeans_km_multi_all_mean" not in means["test"]


def test_dump_features_writes_expected_keys(tmp_path=None):
    import numpy as np

    out = Path(__file__).resolve().parent / "_features_final_test.npz"
    extras = {
        "cl_features": np.zeros((4, 3), dtype=np.float32),
        "ce_features": np.ones((4, 3), dtype=np.float32),
        "targets": np.array([0, 0, 1, 1]),
        "sample_ids": np.array([10, 11, 12, 13]),
        "predicted_ids": np.array([0, 0, 1, 1]),
    }
    try:
        assert train._dump_features(out, extras) is True
        with np.load(out) as data:
            assert set(data.files) == {
                "test_cl",
                "test_ce",
                "test_y",
                "test_sample_ids",
                "test_predicted_ids",
            }
            assert data["test_y"].tolist() == [0, 0, 1, 1]
    finally:
        if out.exists():
            out.unlink()


def test_dump_features_skips_when_incomplete():
    out = Path(__file__).resolve().parent / "_features_incomplete.npz"
    try:
        assert train._dump_features(out, {"targets": [1]}) is False
        assert not out.exists()
    finally:
        if out.exists():
            out.unlink()
