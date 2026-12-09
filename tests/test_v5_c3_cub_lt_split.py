"""C3 acceptance: CUB-LT SSB split generator invariants + split_tag dispatch."""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
CUB_DATA = Path(__file__).resolve().parents[1] / "v5" / "src" / "prototail_gcd" / "data" / "cub.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ssb = _load(TOOLS / "make_cub_lt_ssb_split.py", "v5_make_cub_ssb")


def _write_fake_cub(root: Path, per_class: int = 30, num_classes: int = 200) -> None:
    root.mkdir(parents=True, exist_ok=True)
    labels: list[str] = []
    splits: list[str] = []
    image_id = 1
    for cls in range(1, num_classes + 1):
        for _ in range(per_class):
            labels.append(f"{image_id} {cls}")
            # 80/20 train/test, deterministic
            splits.append(f"{image_id} {1 if image_id % 5 else 0}")
            image_id += 1
    (root / "image_class_labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    (root / "train_test_split.txt").write_text("\n".join(splits) + "\n", encoding="utf-8")


def _run(df: str, root: Path, ssb_file: Path, out_root: Path) -> Path:
    argv = sys.argv
    sys.argv = [
        "make_cub_lt_ssb_split.py",
        "--cub-root", str(root),
        "--ssb-split", str(ssb_file),
        "--if", df,
        "--labeled-frac", "0.5",
        "--min-per-class", "2",
        "--seed", "0",
        "--out-root", str(out_root),
    ]
    try:
        ssb.main()
    finally:
        sys.argv = argv
    return out_root / "cub" / f"cub200_ssb_k100_imb{df}"


def test_split_is_disjoint_and_covers_ssb_known(tmp_path=None):
    tmp = Path(__file__).resolve().parent / "_c3_tmp"
    if tmp.exists():
        import shutil

        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        cub_root = tmp / "cub"
        _write_fake_cub(cub_root)
        known = list(range(0, 100))
        ssb_file = tmp / "ssb.txt"
        ssb_file.write_text("\n".join(str(c) for c in known) + "\n", encoding="utf-8")

        out = _run("20", cub_root, ssb_file, tmp / "splits")

        l_k = torch.load(out / "l_k_uq_idxs.pt", weights_only=False)
        unl_k = torch.load(out / "unl_k_uq_idxs.pt", weights_only=False)
        unl_unk = torch.load(out / "unl_unk_uq_idxs.pt", weights_only=False)
        assert l_k.dtype == torch.int64 and unl_k.dtype == torch.int64 and unl_unk.dtype == torch.int64

        all_idx = np.concatenate([l_k.numpy(), unl_k.numpy(), unl_unk.numpy()])
        assert len(np.unique(all_idx)) == len(all_idx), "index sets overlap"

        # Recover classes for each set to verify the SSB known set is respected.
        targets = ssb.read_cub_train_targets(cub_root)
        known_in_split = set(targets[l_k.numpy()].tolist()) | set(targets[unl_k.numpy()].tolist())
        novel_in_split = set(targets[unl_unk.numpy()].tolist())
        assert known_in_split == set(known), (sorted(known_in_split)[:5], len(known_in_split))
        assert not (novel_in_split & set(known)), "novel set contains a known class"

        stats = json.loads((out / "split_stats.json").read_text(encoding="utf-8"))
        assert stats["ssb_known_classes"] == known
        assert stats["counts"]["labeled"] == int(len(l_k))
        # Every known class must keep at least one labeled image.
        labeled_classes = set(targets[l_k.numpy()].tolist())
        assert labeled_classes == set(known)
    finally:
        import shutil

        if tmp.exists():
            shutil.rmtree(tmp)


def test_split_tag_changes_directory():
    """data/cub.py must read cub200_{tag}_k{K}_imb{IR} when split_tag is set."""
    source = CUB_DATA.read_text(encoding="utf-8")
    assert 'split_tag' in source
    assert 'cub200_{tag_part}k{known_class_count}_imb{imbalance_ratio}' in source
