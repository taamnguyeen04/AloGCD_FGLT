"""ImageNet-100 Long-Tail GCD data adapter matching BaCon benchmark protocol.

Natively operates on ImageNet-100 Long-Tail distribution (12,205 training images across 100 classes,
5,000 test images across 100 classes).
Splits:
- 50 Known classes (0..49): 50% labeled (l_k: 3,166 images), 50% unlabeled (unl_k: 3,146 images)
- 50 Novel classes (50..99): 100% unlabeled (unl_unk: 5,893 images)
Total train: 12,205 images.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from prototail_gcd.contracts import (
    DistributionBatch,
    TrainingBatch,
    UNKNOWN_TARGET,
)
from prototail_gcd.data.protocol import DatasetBundle

N_CLASS = 100
N_KNOWN = 50


def resolve_imagenet100_root(root: Path) -> Path:
    """Find or unify the directory containing train/ and val/ folders for ImageNet-100."""
    root = Path(root).expanduser().resolve()

    # 1. Check if train/ already exists and contains synset directories
    if (root / "train").is_dir() and any((root / "train").iterdir()):
        return root

    candidates = [
        root,
        root / "imagenet100-cmc",
        root / "imagenet100",
        root / "imagenet",
        Path("/kaggle/input/imagenet100-cmc"),
        Path("/kaggle/input/datasets/minhtmnguyntrn/imagenet100-cmc"),
        Path("/kaggle/input/imagenet100"),
        Path("/kaggle/input/gcd-data/imagenet100"),
        Path("D:/data/kaggle_datasets/imagenet100_cmc"),
    ]
    for c in candidates:
        if (c / "train").is_dir() and any((c / "train").iterdir()):
            return c
    if root.is_dir():
        for child in root.iterdir():
            if child.is_dir() and (child / "train").is_dir() and any((child / "train").iterdir()):
                return child

    # 2. If parts exist (e.g. imagenet100_cmc_train_part01..05, imagenet100_cmc_val_part01..05), unify them
    unified_dir = (
        Path("/kaggle/working/data/imagenet100")
        if Path("/kaggle/working").is_dir()
        else Path(tempfile.gettempdir()) / "imagenet100_unified"
    )
    unified_train = unified_dir / "train"
    unified_val = unified_dir / "val"
    unified_train.mkdir(parents=True, exist_ok=True)
    unified_val.mkdir(parents=True, exist_ok=True)

    parts_found = 0
    search_dirs = [root, root.parent, Path("/kaggle/input/imagenet100-cmc"), Path("/kaggle/input")]
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        cands = [sdir]
        try:
            cands.extend([c for c in sdir.iterdir() if c.is_dir()])
        except Exception:
            pass
        for cand in cands:
            for sub, target_sub in (("train", unified_train), ("val", unified_val)):
                sub_path = cand / sub
                if sub_path.is_dir():
                    for syn_dir in sub_path.iterdir():
                        if syn_dir.is_dir():
                            target_sub.mkdir(parents=True, exist_ok=True)
                            dst = target_sub / syn_dir.name
                            if not dst.exists():
                                try:
                                    os.symlink(syn_dir, dst, target_is_directory=True)
                                    parts_found += 1
                                except Exception:
                                    pass

    if parts_found > 0 or (unified_train.is_dir() and any(unified_train.iterdir())):
        print(f"[Dataset] Unified ImageNet-100 created at: {unified_dir}")
        return unified_dir

    return root


def _parse_prefix_and_int(filename: str) -> tuple[str, int] | None:
    """Extract (prefix, integer_id) from names like 'n02869837_7193.JPEG' or 'n02869837_007193.JPEG'."""
    stem = os.path.splitext(filename)[0]
    if "_" not in stem:
        return None
    prefix, num_str = stem.rsplit("_", 1)
    if num_str.isdigit():
        return prefix, int(num_str)
    return None


def _resolve_in_synset_dir(synset_dir: Path, fname: str) -> Path | None:
    """Resolve an ImageNet-100 image filename inside a synset dir, handling zero-padding and extension case."""
    direct = synset_dir / fname
    if direct.is_file():
        return direct
    parsed = _parse_prefix_and_int(fname)
    if parsed is None or not synset_dir.is_dir():
        return None
    prefix, num_id = parsed
    # Fast direct probes for common zero-padding widths & extensions
    for width in (6, 5, 7, 8, 0):
        num_part = f"{num_id:0{width}d}" if width > 0 else str(num_id)
        for ext in (".JPEG", ".jpg", ".jpeg", ".JPG"):
            cand = synset_dir / f"{prefix}_{num_part}{ext}"
            if cand.is_file():
                return cand
    return None


def resolve_imagenet100_splits(splits_root: Path, image_root: Path) -> tuple[Path, Path]:
    """Resolve the train and test split files, choosing between original (.JPEG, padded or unpadded) and CMC (_000000.jpg)."""
    splits_root = Path(splits_root).expanduser().resolve()
    candidates = [
        splits_root,
        splits_root / "imagenet100",
        splits_root / "splits/imagenet100",
        Path("splits/imagenet100"),
        Path("../splits/imagenet100"),
        Path("/kaggle/working/splits/imagenet100"),
        Path("/kaggle/working/splits"),
    ]
    split_dir = None
    for c in candidates:
        if (c / "imageNet_100_LT_train.txt").is_file() or (c / "imageNet_100_LT_train_cmc.txt").is_file():
            split_dir = c
            break

    if split_dir is None:
        raise FileNotFoundError(
            f"Could not find ImageNet-100 split files in candidates: {[str(c) for c in candidates]}"
        )

    standard_train = split_dir / "imageNet_100_LT_train.txt"
    standard_test = split_dir / "ImageNet_100_test.txt"
    cmc_train = split_dir / "imageNet_100_LT_train_cmc.txt"
    cmc_test = split_dir / "ImageNet_100_test_cmc.txt"

    use_cmc = False
    if cmc_train.is_file():
        with open(cmc_train, "r", encoding="utf-8") as f:
            first_cmc_rel = f.readline().split()[0]
        first_cmc_exists = (image_root / first_cmc_rel).is_file()
        if not first_cmc_exists:
            p_parts = first_cmc_rel.replace("\\", "/").strip("/").split("/")
            if len(p_parts) >= 3:
                for base in [image_root, image_root.parent, Path("/kaggle/input/imagenet100-cmc"), Path("/kaggle/input")]:
                    if base.is_dir():
                        for m in base.glob(f"*{p_parts[0]}*/**/{p_parts[1]}/{p_parts[2]}"):
                            if m.is_file():
                                first_cmc_exists = True
                                break
        if first_cmc_exists:
            use_cmc = True
        elif standard_train.is_file():
            with open(standard_train, "r", encoding="utf-8") as f:
                first_std_rel = f.readline().split()[0]
            std_parts = first_std_rel.replace("\\", "/").strip("/").split("/")
            std_exists = (image_root / first_std_rel).is_file()
            if not std_exists and len(std_parts) >= 3:
                syn_dir = image_root / std_parts[0] / std_parts[1]
                std_exists = _resolve_in_synset_dir(syn_dir, std_parts[2]) is not None
            if not std_exists:
                use_cmc = True

    if use_cmc and cmc_train.is_file():
        return cmc_train, (cmc_test if cmc_test.is_file() else standard_test)
    return standard_train, standard_test


def partition_imagenet100(
    targets: Sequence[int] | np.ndarray,
    known_class_count: int = 50,
    anno_ratio: float = 50.0,
    seed: int = 416,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically partition ImageNet-100 training set matching BaCon exactly.

    - Known classes (0..known_class_count-1):
        anno_ratio (50%) -> labeled (l_k)
        remaining  (50%) -> unlabeled (unl_k)
    - Novel classes (known_class_count..99):
        100% -> unlabeled (unl_unk)
    """
    targets = np.asarray(targets, dtype=np.int64)
    known_classes = list(range(known_class_count))
    known_indices = [x for x, t in enumerate(targets) if t in known_classes]
    known_targets = np.array([targets[x] for x in known_indices])

    np.random.seed(seed)
    labeled_sub_idxs: list[int] = []
    unlabeled_sub_idxs: list[int] = []

    for cls in np.unique(known_targets):
        cls_idxs = np.where(known_targets == cls)[0]
        v_ = np.random.choice(
            cls_idxs,
            replace=False,
            size=(int((1 - anno_ratio / 100.0) * len(cls_idxs)),),
        )
        t_ = [x for x in cls_idxs if x not in v_]
        labeled_sub_idxs.extend(t_)
        unlabeled_sub_idxs.extend(v_)

    l_k = np.array(known_indices, dtype=np.int64)[labeled_sub_idxs]
    unl_k = np.array(known_indices, dtype=np.int64)[unlabeled_sub_idxs]
    unl_unk = np.array(
        [x for x, t in enumerate(targets) if t not in known_classes],
        dtype=np.int64,
    )
    return l_k, unl_k, unl_unk


class _MultiViewTransform:
    def __init__(self, base_transform: Any, view_count: int = 2):
        self.base_transform = base_transform
        self.view_count = view_count

    def __call__(self, image: Image.Image) -> tuple[torch.Tensor, ...]:
        return tuple(self.base_transform(image) for _ in range(self.view_count))


class _ImageNet100RawDataset(Dataset):
    def __init__(self, root: Path, txt_path: Path, transform: Any = None):
        self.root = Path(root)
        self.transform = transform
        self.img_paths: list[str] = []
        self.targets: list[int] = []

        # Build fallback synset map across part folders
        self.synset_map: dict[tuple[str, str], Path] = {}
        search_dirs = [self.root, self.root.parent, Path("/kaggle/input/imagenet100-cmc"), Path("/kaggle/input")]
        for base in search_dirs:
            if not base.is_dir():
                continue
            cands = [base]
            try:
                cands.extend([c for c in base.iterdir() if c.is_dir()])
            except Exception:
                pass
            for p in cands:
                for sub in ("train", "val"):
                    sdir = p / sub
                    if sdir.is_dir():
                        for syn in sdir.iterdir():
                            if syn.is_dir() and (sub, syn.name) not in self.synset_map:
                                self.synset_map[(sub, syn.name)] = syn

        # Lazy per-synset indices:
        #   1) (prefix, int_id) -> full path (handles zero-padding/extension differences)
        #   2) sorted file list -> full path by local_idx (handles globally-numbered / renamed synset dirs)
        synset_id_index: dict[tuple[str, str], dict[tuple[str, int], str]] = {}
        synset_sorted_files: dict[tuple[str, str], list[str]] = {}
        img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

        def _ensure_synset_indexed(key: tuple[str, str], sdir: Path) -> None:
            if key in synset_id_index:
                return
            idx_map: dict[tuple[str, int], str] = {}
            files_list: list[str] = []
            if sdir.is_dir():
                entries = sorted(
                    (
                        e
                        for e in sdir.iterdir()
                        if e.is_file() and e.suffix.lower() in img_exts
                    ),
                    key=lambda p: p.name,
                )
                for entry in entries:
                    s_entry = str(entry)
                    files_list.append(s_entry)
                    parsed_e = _parse_prefix_and_int(entry.name)
                    if parsed_e is not None and parsed_e not in idx_map:
                        idx_map[parsed_e] = s_entry
            synset_id_index[key] = idx_map
            synset_sorted_files[key] = files_list

        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                rel_path = parts[0]
                target = int(parts[1])
                full_path = os.path.join(self.root, rel_path)
                if not os.path.isfile(full_path):
                    norm_rel = rel_path.replace("\\", "/").strip("/")
                    p_parts = norm_rel.split("/")
                    if len(p_parts) >= 3:
                        sub_name, syn_name, fname = p_parts[0], p_parts[1], p_parts[2]
                        syn_dir = self.synset_map.get((sub_name, syn_name), self.root / sub_name / syn_name)
                        cand = os.path.join(syn_dir, fname)
                        if os.path.isfile(cand):
                            full_path = cand
                        else:
                            parsed = _parse_prefix_and_int(fname)
                            if parsed is not None:
                                key = (sub_name, syn_name)
                                _ensure_synset_indexed(key, syn_dir)
                                hit = synset_id_index[key].get(parsed)
                                if hit is not None:
                                    full_path = hit
                                else:
                                    # Positional fallback for CMC split (local_idx 0..N_c-1) on renamed synset folders
                                    local_idx = parsed[1]
                                    sfiles = synset_sorted_files[key]
                                    if 0 <= local_idx < len(sfiles):
                                        full_path = sfiles[local_idx]
                self.img_paths.append(full_path)
                self.targets.append(target)

        self.targets_arr = np.asarray(self.targets, dtype=np.int64)
        self.uq_idxs = np.arange(len(self.targets), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[Any, int, int]:
        path = self.img_paths[index]
        target = self.targets[index]
        with open(path, "rb") as f:
            sample = Image.open(f).convert("RGB")
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, target, int(self.uq_idxs[index])


class _ImageNet100Subset(Dataset):
    def __init__(
        self,
        base_dataset: _ImageNet100RawDataset,
        indices: Sequence[int],
        *,
        labeled: bool,
    ):
        self.base_dataset = base_dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labeled = labeled

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Any, int, int, bool]:
        source_index = int(self.indices[index])
        image, target, sample_id = self.base_dataset[source_index]
        assigned_target = target if self.labeled else UNKNOWN_TARGET
        return image, assigned_target, sample_id, self.labeled


class _MergedImageNet100TrainingSet(Dataset):
    def __init__(self, labeled: _ImageNet100Subset, unlabeled: _ImageNet100Subset):
        self.labeled = labeled
        self.unlabeled = unlabeled

    def __len__(self) -> int:
        return len(self.labeled) + len(self.unlabeled)

    def __getitem__(self, index: int) -> tuple[Any, int, int, bool]:
        if index < len(self.labeled):
            return self.labeled[index]
        return self.unlabeled[index - len(self.labeled)]


class _ImageNet100DistributionSet(Dataset):
    def __init__(
        self,
        base_dataset: _ImageNet100RawDataset,
        labeled_indices: Sequence[int],
        unlabeled_indices: Sequence[int],
    ):
        self.base_dataset = base_dataset
        self.labeled_indices = np.asarray(labeled_indices, dtype=np.int64)
        self.unlabeled_indices = np.asarray(unlabeled_indices, dtype=np.int64)
        self.labeled_id_set = set(self.labeled_indices.tolist())
        self.indices = np.concatenate((self.labeled_indices, self.unlabeled_indices))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Any, int, int, bool]:
        source_index = int(self.indices[index])
        image, target, sample_id = self.base_dataset[source_index]
        is_labeled = source_index in self.labeled_id_set
        assigned_target = target if is_labeled else UNKNOWN_TARGET
        return image, assigned_target, sample_id, is_labeled


class _ImageNet100TestSet(Dataset):
    def __init__(self, base_dataset: _ImageNet100RawDataset):
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int, bool]:
        image, target, sample_id = self.base_dataset[index]
        return image, target, sample_id, True


def _collate_training(samples: Sequence[tuple[Any, int, int, bool]]) -> TrainingBatch:
    view_count = len(samples[0][0])
    views = tuple(
        torch.stack([sample[0][view_index] for sample in samples])
        for view_index in range(view_count)
    )
    return TrainingBatch(
        views=views,
        known_targets=torch.tensor([sample[1] for sample in samples]),
        sample_ids=torch.tensor([sample[2] for sample in samples]),
        labeled_mask=torch.tensor([sample[3] for sample in samples]),
    )


def _collate_distribution(samples: Sequence[tuple[Any, int, int, bool]]) -> DistributionBatch:
    return DistributionBatch(
        images=torch.stack([sample[0] for sample in samples]),
        known_targets=torch.tensor([sample[1] for sample in samples]),
        sample_ids=torch.tensor([sample[2] for sample in samples]),
        labeled_mask=torch.tensor([sample[3] for sample in samples]),
    )


def _make_transforms(image_size: int, crop_pct: float) -> tuple[transforms.Compose, transforms.Compose]:
    interpolation = transforms.InterpolationMode.BICUBIC
    resize_size = int(round(image_size / crop_pct))
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_transform = transforms.Compose([
        transforms.Resize(resize_size, interpolation=interpolation),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(resize_size, interpolation=interpolation),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_transform, test_transform


class ImageNet100LongTailAdapter:
    name = "imagenet100"

    def build(self, config: Mapping[str, Any]) -> DatasetBundle:
        data_config = config["data"]
        optimization = config["optimization"]
        protocol_config = data_config.get("protocol", {})
        known_class_count = int(protocol_config.get("known_class_count", N_KNOWN))
        image_size = int(data_config.get("image_size", 224))
        crop_pct = float(data_config.get("crop_pct", 0.875))

        root = resolve_imagenet100_root(Path(data_config["root"]))
        splits_root = Path(data_config.get("splits_root", "splits/imagenet100"))
        train_txt, test_txt = resolve_imagenet100_splits(splits_root, root)

        train_transform, test_transform = _make_transforms(image_size, crop_pct)
        view_count = int(optimization.get("num_views", 2))

        raw_train = _ImageNet100RawDataset(
            root=root,
            txt_path=train_txt,
            transform=_MultiViewTransform(train_transform, view_count),
        )
        raw_dist = _ImageNet100RawDataset(
            root=root,
            txt_path=train_txt,
            transform=test_transform,
        )
        raw_test = _ImageNet100RawDataset(
            root=root,
            txt_path=test_txt,
            transform=test_transform,
        )

        labeled_indices, unlabeled_known_indices, unlabeled_novel_indices = partition_imagenet100(
            raw_train.targets_arr,
            known_class_count=known_class_count,
            anno_ratio=50.0,
            seed=416,
        )

        all_unlabeled_indices = np.concatenate((unlabeled_known_indices, unlabeled_novel_indices))

        print("=" * 65)
        print(f"[DATASET PROTOCOL] Dataset: ImageNet-100 Long-Tail | Train Split: {train_txt.name}")
        print(f" - Image Root:              {root}")
        print(f" - Labeled Samples:         {len(labeled_indices)}")
        print(f" - Unlabeled Known Samples: {len(unlabeled_known_indices)}")
        print(f" - Unlabeled Novel Samples: {len(unlabeled_novel_indices)}")
        print(f" - Total Train Samples:     {len(raw_train)}")
        print(f" - Total Test Samples:      {len(raw_test)}")
        print("=" * 65)

        labeled_view = _ImageNet100Subset(raw_train, labeled_indices, labeled=True)
        unlabeled_view = _ImageNet100Subset(raw_train, all_unlabeled_indices, labeled=False)
        merged_train = _MergedImageNet100TrainingSet(labeled_view, unlabeled_view)

        labeled_count = len(labeled_view)
        unlabeled_count = len(unlabeled_view)
        sample_weights = np.empty(len(merged_train), dtype=np.float64)
        sample_weights[:labeled_count] = 1.0
        sample_weights[labeled_count:] = float(labeled_count) / float(unlabeled_count)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(merged_train),
            replacement=True,
        )

        batch_size = int(optimization["batch_size"])
        num_workers = int(optimization["num_workers"])

        train_loader = DataLoader(
            merged_train,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=_collate_training,
            drop_last=True,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )

        distribution_set = _ImageNet100DistributionSet(raw_dist, labeled_indices, all_unlabeled_indices)
        distribution_loader = DataLoader(
            distribution_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_collate_distribution,
            drop_last=False,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )

        mapped_test = _ImageNet100TestSet(raw_test)
        unlabeled_eval = _ImageNet100Subset(raw_dist, all_unlabeled_indices, labeled=True)

        eval_batch_size = int(data_config.get("eval_batch_size", 256))
        test_loader = DataLoader(
            mapped_test,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )

        unlabeled_train_loader = DataLoader(
            unlabeled_eval,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )

        evaluation_loaders = {
            "test": test_loader,
            "distribution": distribution_loader,
            "unlabeled_train": unlabeled_train_loader,
        }

        class_counts = np.bincount(raw_train.targets_arr, minlength=N_CLASS)

        return DatasetBundle(
            train_loader=train_loader,
            evaluation_loaders=evaluation_loaders,
            num_classes=N_CLASS,
            known_class_ids=tuple(range(known_class_count)),
            class_counts=tuple(int(c) for c in class_counts),
        )
