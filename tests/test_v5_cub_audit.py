"""CUB dataset audit compatibility.

The CUB run crashed in ScheduleAuditor.__init__:
  AttributeError: '_CUBDistributionSet' object has no attribute 'base_dataset'

Both the schedule auditor and the diagnostics observer assumed the ImageNet
wrapper layout (.base_dataset.targets_arr). CUB keeps a pandas frame plus a
class_to_id map. training_truth() normalises both; audit paths that cannot get
ground truth now disable themselves instead of killing the run.
"""

import importlib.util
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "v5" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prototail_gcd.dataset_truth import training_truth  # noqa: E402


class _Frame:
    def __init__(self, targets):
        self._t = np.asarray(targets, dtype=np.int64)
        self.columns = ["image_id", "target"]

    def __getitem__(self, key):
        assert key == "target"
        return self

    def to_numpy(self, dtype=None):
        return self._t.astype(dtype or self._t.dtype)


class _CubImages:
    def __init__(self, targets):
        self.data = _Frame(targets)


class _CubDist:
    def __init__(self, targets, class_to_id):
        self.dataset = _CubImages(targets)
        self.class_to_id = class_to_id
        self.labeled_indices = np.array([0, 1])


class _Base:
    def __init__(self, targets):
        self.targets_arr = np.asarray(targets, dtype=np.int64)


class _ImagenetDist:
    def __init__(self, targets):
        self.base_dataset = _Base(targets)
        self.labeled_indices = np.array([0])


def test_imagenet_layout_unchanged():
    dist = _ImagenetDist([0, 1, 2])
    assert training_truth(dist).tolist() == [0, 1, 2]


def test_cub_layout_maps_one_based_targets():
    # CUB metadata is 1-based; class_to_id is keyed by the 0-based original id
    # (data/cub.py subtracts 1 before building the map).
    dist = _CubDist([1, 2, 3, 200], {0: 0, 1: 1, 2: 2, 199: 199})
    assert training_truth(dist).tolist() == [0, 1, 2, 199]


def test_cub_layout_without_mapping_is_zero_based():
    dist = _CubDist([1, 2, 3], None)
    assert training_truth(dist).tolist() == [0, 1, 2]


def test_unknown_layout_raises_attribute_error():
    class _Nothing:
        pass

    try:
        training_truth(_Nothing())
    except AttributeError:
        return
    raise AssertionError("expected AttributeError")


class _Dataset:
    def __init__(self, dist, n_classes=200, n_known=100, class_counts=None):
        self.evaluation_loaders = {"distribution": _Loader(dist), "test": _Loader(dist)}
        self.num_classes = n_classes
        self.known_class_ids = tuple(range(n_known))
        self.class_counts = class_counts


class _Loader:
    def __init__(self, ds):
        self.dataset = ds


class _Model:
    """No prototail module: log_bank must early-return, not crash."""


def test_schedule_auditor_accepts_cub_truth():
    import importlib

    schedules = importlib.import_module("prototail_gcd.schedules")
    dist = _CubDist([1, 2, 3, 200], {0: 0, 1: 1, 2: 2, 199: 199})
    auditor = schedules.ScheduleAuditor(
        output_dir=Path(__file__).resolve().parent / "_audit_tmp",
        experiment_name="cub_fake",
        schedule_name="test",
        dataset=_Dataset(dist),
        model=_Model(),
        n_known=100,
        n_classes=200,
    )
    assert auditor.disabled is False
    assert len(auditor.train_truth) == 4
    assert auditor.buckets  # computed without raising
    import shutil

    shutil.rmtree(Path(__file__).resolve().parent / "_audit_tmp", ignore_errors=True)


def test_auditor_prefers_split_class_counts():
    """A dataset spanning more images than the split must not flatten buckets."""
    import importlib

    schedules = importlib.import_module("prototail_gcd.schedules")
    dist = _CubDist([1, 2, 3, 200], {0: 0, 1: 1, 2: 2, 199: 199})
    # Split counts are long-tailed; raw truth above is uniform.
    counts = tuple(max(1, 30 - (i % 30)) for i in range(200))
    dataset = _Dataset(dist, class_counts=counts)
    auditor = schedules.ScheduleAuditor(
        output_dir=Path(__file__).resolve().parent / "_audit_tmp2",
        experiment_name="cub_counts",
        schedule_name="test",
        dataset=dataset,
        model=_Model(),
        n_known=100,
        n_classes=200,
    )
    assert auditor.train_counts.tolist() == list(counts)
    total = sum(
        len(auditor.buckets[k]) for k in ("k_many", "k_med", "k_few", "u_many", "u_med", "u_few")
    )
    assert total == 200, (total, auditor.buckets)
    import shutil

    shutil.rmtree(Path(__file__).resolve().parent / "_audit_tmp2", ignore_errors=True)