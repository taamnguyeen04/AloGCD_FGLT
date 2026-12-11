"""CUB kernels must carry their split files.

The first CUB wave-1 run died with:
  FileNotFoundError: Required CUB split file is missing:
    /kaggle/working/data_uq_idxs/cub200_k100_imb20/l_k_uq_idxs.pt

because the bundle only shipped `splits/imagenet100` and the Kaggle dataset
does not contain CUB long-tail splits. The launcher now embeds
`data_uq_idxs/cub200_*` for CUB targets, and the resolver also finds a split by
its files if the directory name does not match.
"""

import importlib.util
import io
import zipfile
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wave1 = _load("v5_wave1_cubsplit", TOOLS / "kaggle_wave1.py")
kt = _load("v5_kt_cubsplit", REPO / "v5" / "kaggle_train.py")


def _names(bundle: bytes) -> set[str]:
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        return set(z.namelist())


def test_cub_bundle_contains_cub_splits():
    names = _names(wave1._bundle_bytes(include_cub_splits=True))
    cub = sorted(n for n in names if n.startswith("data_uq_idxs/cub200_"))
    assert cub, "no cub200_* split files bundled"
    assert any(n.startswith("data_uq_idxs/cub200_k100_imb20/") for n in cub), cub[:5]
    assert "data_uq_idxs/cub200_k100_imb20/l_k_uq_idxs.pt" in names
    assert "data_uq_idxs/cub200_k100_imb20/unl_k_uq_idxs.pt" in names
    assert "data_uq_idxs/cub200_k100_imb20/unl_unk_uq_idxs.pt" in names
    # No unrelated dataset is dragged in.
    assert not any(n.startswith("data_uq_idxs/inat2018") for n in names)
    assert not any(n.startswith("data_uq_idxs/cifar") for n in names)


def test_in100_bundle_stays_lean():
    names = _names(wave1._bundle_bytes(include_cub_splits=False))
    assert "splits/imagenet100/imageNet_100_LT_train_cmc.txt" in names
    assert not any(n.startswith("data_uq_idxs/") for n in names)


def test_cub_bundle_has_the_resolver_target():
    """After unpacking, repo/data_uq_idxs/<pattern> must exist for the loader."""
    import shutil
    import tempfile

    bundle = wave1._bundle_bytes(include_cub_splits=True)
    tmp = Path(tempfile.mkdtemp())
    try:
        with zipfile.ZipFile(io.BytesIO(bundle)) as z:
            z.extractall(tmp)
        assert (tmp / "data_uq_idxs" / "cub200_k100_imb20").is_dir()
        _data, splits_root = kt._prepare_gcd_dataset(
            dataset_name="cub", imb_ratio=20, repo_root=tmp
        )
        assert (Path(splits_root) / "cub200_k100_imb20" / "l_k_uq_idxs.pt").is_file()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_resolver_finds_split_under_a_searched_subdir():
    """A split nested inside repo/data must still be located."""
    import shutil

    root = Path(__file__).resolve().parent / "_cub_nested"
    if root.exists():
        shutil.rmtree(root)
    try:
        d = root / "data" / "extra" / "cub200_k100_imb20"
        d.mkdir(parents=True)
        for f in ("l_k_uq_idxs.pt", "unl_k_uq_idxs.pt", "unl_unk_uq_idxs.pt"):
            (d / f).write_bytes(b"x")
        _data, splits_root = kt._prepare_gcd_dataset(
            dataset_name="cub", imb_ratio=20, repo_root=root
        )
        assert (Path(splits_root) / "cub200_k100_imb20" / "l_k_uq_idxs.pt").is_file()
    finally:
        if root.exists():
            shutil.rmtree(root)
