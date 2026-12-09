"""Split-tag acceptance: a tagged CUB split is actually found by the runner.

kaggle_train.py used to hardcode `cub200_k100_imb{IR}`, so a generated
`cub200_ssb_k100_imb{IR}` directory was invisible and the run failed looking
for the legacy split. These tests pin the resolution behaviour.
"""

import importlib.util
from pathlib import Path
import sys

V5 = Path(__file__).resolve().parents[1] / "v5"


def _load_kaggle_train():
    spec = importlib.util.spec_from_file_location("v5_kaggle_train", V5 / "kaggle_train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


kt = _load_kaggle_train()


def _make_split(root: Path, name: str, parent: str = "splits/cub") -> None:
    d = root / parent / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "l_k_uq_idxs.pt").write_bytes(b"x")
    (d / "unl_k_uq_idxs.pt").write_bytes(b"x")
    (d / "unl_unk_uq_idxs.pt").write_bytes(b"x")


def test_tagged_split_is_found():
    root = Path(__file__).resolve().parent / "_split_tag_case"
    import shutil

    if root.exists():
        shutil.rmtree(root)
    try:
        _make_split(root, "cub200_ssb_k100_imb20")
        _data, splits_root = kt._prepare_gcd_dataset(
            dataset_name="cub", imb_ratio=20, repo_root=root, split_tag="ssb"
        )
        resolved = Path(splits_root)
        assert resolved == root / "splits" / "cub", resolved
        assert (resolved / "cub200_ssb_k100_imb20").is_dir()
    finally:
        if root.exists():
            shutil.rmtree(root)


def test_legacy_dir_not_chosen_when_tag_requested():
    root = Path(__file__).resolve().parent / "_split_tag_case2"
    import shutil

    if root.exists():
        shutil.rmtree(root)
    try:
        # Both exist; the tagged request must win.
        _make_split(root, "cub200_k100_imb20", parent="data_uq_idxs")
        _make_split(root, "cub200_ssb_k100_imb20")
        _data, splits_root = kt._prepare_gcd_dataset(
            dataset_name="cub", imb_ratio=20, repo_root=root, split_tag="ssb"
        )
        assert (Path(splits_root) / "cub200_ssb_k100_imb20").is_dir()
    finally:
        if root.exists():
            shutil.rmtree(root)


def test_no_tag_keeps_legacy_behaviour():
    root = Path(__file__).resolve().parent / "_split_tag_case3"
    import shutil

    if root.exists():
        shutil.rmtree(root)
    try:
        _make_split(root, "cub200_k100_imb20", parent="data_uq_idxs")
        _data, splits_root = kt._prepare_gcd_dataset(
            dataset_name="cub", imb_ratio=20, repo_root=root
        )
        assert (Path(splits_root) / "cub200_k100_imb20").is_dir()
    finally:
        if root.exists():
            shutil.rmtree(root)


def test_cli_forwards_split_tag():
    import subprocess

    help_text = subprocess.run(
        [sys.executable, str(V5 / "kaggle_train.py"), "--help"],
        capture_output=True, text=True,
    ).stdout
    assert "--split-tag" in help_text
    train_help = subprocess.run(
        [sys.executable, str(V5 / "src" / "prototail_gcd" / "train.py"), "--help"],
        capture_output=True, text=True,
    ).stdout
    assert "--split-tag" in train_help
