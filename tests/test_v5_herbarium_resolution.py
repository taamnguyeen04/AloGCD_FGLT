"""Herbarium 19 resolution.

Herbarium 19 is inside `nguyntrnminhtm/gcd-data` (the legacy BaCon launcher
attaches no extra dataset for `herb19`), but its directory is not reliably
named one of the obvious candidates. The old runner found it structurally, by
looking for a directory holding 683 class subdirs; kaggle_train.py must accept
both layouts.

The threshold is patched down so the fixture stays a handful of directories.
"""

import importlib.util
import shutil
import sys
from pathlib import Path

V5 = Path(__file__).resolve().parents[1] / "v5"
CASE = Path(__file__).resolve().parent / "_herbarium_case"


def _load_kaggle_train():
    spec = importlib.util.spec_from_file_location("v5_kaggle_train_herb", V5 / "kaggle_train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


kt = _load_kaggle_train()
kt.HERB_MIN_CLASS_DIRS = 3


def _make_splits(root: Path) -> None:
    d = root / "data_uq_idxs" / "herbarium19_k341_imb20"
    d.mkdir(parents=True, exist_ok=True)
    for name in ("l_k_uq_idxs.pt", "unl_k_uq_idxs.pt", "unl_unk_uq_idxs.pt"):
        (d / name).write_bytes(b"x")


def _make_classes(parent: Path, n: int = 4) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (parent / f"class_{i}").mkdir(exist_ok=True)
    return parent


def _reset() -> None:
    if CASE.exists():
        shutil.rmtree(CASE)


def test_named_herbarium_folder_is_found():
    _reset()
    try:
        _make_classes(CASE / "data" / "Herbarium 19" / "small-train")
        _make_splits(CASE)
        data_root, splits_root = kt._prepare_gcd_dataset(
            dataset_name="herbarium19", imb_ratio=20, repo_root=CASE
        )
        assert "Herbarium 19" in str(data_root)
        assert (Path(splits_root) / "herbarium19_k341_imb20").is_dir()
    finally:
        _reset()


def test_structurally_named_folder_is_found():
    """A differently named class-dir holder under a herb-named path still resolves."""
    _reset()
    try:
        _make_classes(CASE / "data" / "herb19_natural" / "images")
        _make_splits(CASE)
        data_root, _ = kt._prepare_gcd_dataset(
            dataset_name="herbarium19", imb_ratio=20, repo_root=CASE
        )
        assert Path(data_root).name == "images", data_root
    finally:
        _reset()


def test_unrelated_class_dir_folder_is_not_mistaken_for_herbarium():
    _reset()
    try:
        _make_classes(CASE / "data" / "something_else")
        _make_splits(CASE)
        data_root, _ = kt._prepare_gcd_dataset(
            dataset_name="herbarium19", imb_ratio=20, repo_root=CASE
        )
        assert Path(data_root).name != "something_else", data_root
    finally:
        _reset()


def test_launcher_attaches_the_public_herbarium_dataset():
    """A plain herbarium push must attach and select parkjohnychae/herbarium-2019."""
    import importlib.util
    import json

    tools = Path(__file__).resolve().parents[1] / "tools"
    spec = importlib.util.spec_from_file_location("v5_wave1_herb", tools / "kaggle_wave1.py")
    wave1 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = wave1
    spec.loader.exec_module(wave1)

    out = Path(__file__).resolve().parent / "_launcher_case"
    try:
        kernel = wave1._build_one(
            owner="someone",
            exp_key="m2",
            dataset="herbarium19",
            seed=0,
            tag="g",
            epochs=200,
            out_dir=out,
            private=True,
            bundle_b64="dGVzdA==",
            bundle_sha="0" * 64,
        )
        meta = json.loads((kernel / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert "parkjohnychae/herbarium-2019" in meta["dataset_sources"]
        runner = (kernel / "run_script.py").read_text(encoding="utf-8")
        assert "parkjohnychae/herbarium-2019" in runner
    finally:
        shutil.rmtree(out, ignore_errors=True)
