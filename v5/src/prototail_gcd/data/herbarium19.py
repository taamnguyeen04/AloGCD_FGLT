"""Herbarium 19 GCD data adapter using the official CVPR 2022 GCD split (herbarium_19_class_splits.pkl).

Matches SimGCD and SelEx bit-for-bit:
  - Full natural long-tailed small-train (~34,225 images, 683 species).
  - Official 341 Old (Known) / 342 New (Novel) class split from herbarium_19_class_splits.pkl.
  - 50% of Old class instances sampled with seed=0 (exact subsample_instances parity) -> D_L;
    remaining 50% Old + 100% New -> D_U.
  - Test evaluation on small-validation when present (fallback to D_U if absent).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder

from prototail_gcd.contracts import (
    DistributionBatch,
    TrainingBatch,
    UNKNOWN_TARGET,
)
from prototail_gcd.data.protocol import DatasetBundle

N_CLASS = 683
N_KNOWN = 341
SPLIT_PKL_NAME = "herbarium_19_class_splits.pkl"


def resolve_herbarium_image_dir(root: Path) -> Path:
    """Auto-resolve the train directory containing 683 class subdirectories."""
    root = Path(root).expanduser().resolve()
    candidates = [
        root / "small-train" / "small-train",
        root / "small-train",
        root / "train" / "train",
        root / "train",
        root,
    ]
    for c in candidates:
        if c.is_dir():
            subdirs = [x for x in c.iterdir() if x.is_dir()]
            if len(subdirs) == N_CLASS:
                return c
    raise FileNotFoundError(
        f"Could not find {N_CLASS} class directories in Herbarium 19 root: {root}. "
        "Checked: " + ", ".join(str(c) for c in candidates)
    )


def resolve_herbarium_val_dir(root: Path) -> Path | None:
    """Auto-resolve small-validation containing 683 class subdirectories (None if absent)."""
    root = Path(root).expanduser().resolve()
    candidates = [
        root / "small-validation" / "small-validation",
        root / "small-validation",
        root / "val" / "val",
        root / "val",
        root / "validation",
    ]
    for c in candidates:
        if c.is_dir():
            subdirs = [x for x in c.iterdir() if x.is_dir()]
            if len(subdirs) == N_CLASS:
                return c
    return None


def locate_herbarium_class_splits(splits_root: Path | None = None) -> Path:
    """Locate the official GCD herbarium_19_class_splits.pkl file."""
    this_file = Path(__file__).resolve()
    v5_root = this_file.parents[3]  # .../v5
    candidates: list[Path] = []
    if splits_root is not None:
        sr = Path(splits_root)
        candidates.extend([
            sr / SPLIT_PKL_NAME,
            sr / "herbarium19" / SPLIT_PKL_NAME,
            sr / "herbarium_19" / SPLIT_PKL_NAME,
            sr / "ssb_splits" / SPLIT_PKL_NAME,
        ])
    candidates.extend([
        v5_root / "splits" / "herbarium19" / SPLIT_PKL_NAME,
        v5_root / "splits" / SPLIT_PKL_NAME,
        v5_root.parent / "v5" / "splits" / "herbarium19" / SPLIT_PKL_NAME,
        v5_root.parent / "data" / "ssb_splits" / SPLIT_PKL_NAME,
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not find official Herbarium-19 split file {SPLIT_PKL_NAME!r}. "
        "Checked: " + ", ".join(str(c) for c in candidates)
    )


class HerbariumDataset(Dataset):
    """Herbarium 19 dataset wrapping a 683-class ImageFolder directory."""

    def __init__(self, img_dir: Path, transform: Any = None):
        self.img_dir = Path(img_dir).expanduser().resolve()
        self.transform = transform

        folder_ds = ImageFolder(str(self.img_dir))
        self.samples = folder_ds.samples
        self.targets = folder_ds.targets
        self.classes = folder_ds.classes
        self.uq_indices = np.arange(len(self.samples), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, int, int]:
        path, target = self.samples[index]
        with open(path, "rb") as f:
            image = Image.open(f).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(target), int(self.uq_indices[index])


class _MultiViewTransform:
    def __init__(self, base_transform: Any, view_count: int) -> None:
        self.base_transform = base_transform
        self.view_count = view_count

    def __call__(self, image: Any) -> Sequence[Any]:
        return [self.base_transform(image) for _ in range(self.view_count)]


class _HerbariumSubset(Dataset):
    def __init__(
        self,
        dataset: HerbariumDataset,
        indices: Sequence[int],
        class_to_id: Mapping[int, int],
        *,
        labeled: bool,
    ):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.class_to_id = class_to_id
        self.labeled = labeled

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Any, int, int, bool]:
        source_index = int(self.indices[index])
        image, original_target, sample_id = self.dataset[source_index]
        class_id = (
            self.class_to_id[original_target] if self.labeled else UNKNOWN_TARGET
        )
        return image, class_id, sample_id, self.labeled


class _MergedHerbariumTrainingSet(Dataset):
    def __init__(self, labeled: Dataset, unlabeled: Dataset) -> None:
        self.labeled = labeled
        self.unlabeled = unlabeled

    def __len__(self) -> int:
        return len(self.labeled) + len(self.unlabeled)

    def __getitem__(self, index: int) -> tuple[Any, int, int, bool]:
        if index < len(self.labeled):
            return self.labeled[index]
        return self.unlabeled[index - len(self.labeled)]


class _HerbariumDistributionSet(Dataset):
    def __init__(
        self,
        dataset: HerbariumDataset,
        labeled_indices: Sequence[int],
        unlabeled_indices: Sequence[int],
        class_to_id: Mapping[int, int],
    ):
        self.dataset = dataset
        self.labeled_indices = np.asarray(labeled_indices, dtype=np.int64)
        self.unlabeled_indices = np.asarray(unlabeled_indices, dtype=np.int64)
        self.labeled_id_set = set(self.labeled_indices.tolist())
        self.indices = np.concatenate((self.labeled_indices, self.unlabeled_indices))
        self.class_to_id = class_to_id

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Any, int, int, bool]:
        source_index = int(self.indices[index])
        image, original_target, sample_id = self.dataset[source_index]
        is_labeled = source_index in self.labeled_id_set
        target = self.class_to_id[original_target] if is_labeled else UNKNOWN_TARGET
        return image, target, sample_id, is_labeled


def _collate_training(samples: Sequence[tuple[Any, int, int, bool]]) -> TrainingBatch:
    view_count = len(samples[0][0])
    views = tuple(
        torch.stack([sample[0][view_index] for sample in samples])
        for view_index in range(view_count)
    )
    return TrainingBatch(
        views=views,
        known_targets=torch.tensor([sample[1] for sample in samples], dtype=torch.long),
        sample_ids=torch.tensor([sample[2] for sample in samples], dtype=torch.long),
        labeled_mask=torch.tensor([sample[3] for sample in samples], dtype=torch.bool),
    )


def _collate_distribution(
    samples: Sequence[tuple[Any, int, int, bool]]
) -> DistributionBatch:
    return DistributionBatch(
        images=torch.stack([sample[0] for sample in samples]),
        known_targets=torch.tensor([sample[1] for sample in samples], dtype=torch.long),
        sample_ids=torch.tensor([sample[2] for sample in samples], dtype=torch.long),
        labeled_mask=torch.tensor([sample[3] for sample in samples], dtype=torch.bool),
    )


def _make_transforms(image_size: int, crop_pct: float):
    interpolation = transforms.InterpolationMode.BICUBIC
    resize_size = int(round(image_size / crop_pct))
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_transform = transforms.Compose([
        transforms.Resize(resize_size, interpolation=interpolation),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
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


class HerbariumLongTailAdapter:
    """Official natural long-tailed Herbarium 19 adapter (herbarium_19_class_splits.pkl)."""

    name = "herbarium19"

    def build(self, config: Mapping[str, Any]) -> DatasetBundle:
        data_config = config["data"]
        optimization = config["optimization"]
        protocol_config = data_config.get("protocol", {})

        prop_train_labels = float(protocol_config.get("prop_train_labels", 0.5))
        image_size = int(data_config.get("image_size", 224))
        crop_pct = float(data_config.get("crop_pct", 0.875))

        splits_root = Path(data_config["splits_root"]) if data_config.get("splits_root") else None
        pkl_path = locate_herbarium_class_splits(splits_root)
        with pkl_path.open("rb") as f:
            class_splits = pickle.load(f)

        known_classes = [int(c) for c in class_splits["Old"]]
        novel_classes = [int(c) for c in class_splits["New"]]
        known_class_count = len(known_classes)
        if known_class_count != N_KNOWN or len(novel_classes) != (N_CLASS - N_KNOWN):
            raise ValueError(
                f"Expected 341/342 Old/New classes in {pkl_path}, "
                f"got {known_class_count}/{len(novel_classes)}"
            )
        if set(known_classes) & set(novel_classes):
            raise ValueError("Herbarium known and novel class splits overlap")

        train_transform, test_transform = _make_transforms(image_size, crop_pct)
        view_count = int(optimization.get("num_views", 2))
        root = Path(data_config.get("root", r"D:\data\Herbarium 19"))
        train_img_dir = resolve_herbarium_image_dir(root)
        val_img_dir = resolve_herbarium_val_dir(root)

        train_dataset = HerbariumDataset(
            train_img_dir, transform=_MultiViewTransform(train_transform, view_count)
        )
        eval_dataset = HerbariumDataset(train_img_dir, transform=test_transform)

        train_targets = np.asarray(train_dataset.targets, dtype=np.int64)
        known_set = set(known_classes)

        # Exact GCD / SimGCD / SelEx subsample_instances parity (seed=0, prop=0.5 over Old classes)
        old_positions = np.asarray(
            [idx for idx, t in enumerate(train_targets) if int(t) in known_set],
            dtype=np.int64,
        )
        rng = np.random.RandomState(0)
        chosen = rng.choice(
            len(old_positions),
            replace=False,
            size=int(prop_train_labels * len(old_positions)),
        )
        lab_mask_old = np.zeros(len(old_positions), dtype=bool)
        lab_mask_old[chosen] = True
        labeled_indices = old_positions[lab_mask_old]
        unlabeled_known_indices = old_positions[~lab_mask_old]
        unlabeled_novel_indices = np.asarray(
            [idx for idx, t in enumerate(train_targets) if int(t) not in known_set],
            dtype=np.int64,
        )
        labeled_set = set(labeled_indices.tolist())
        all_unlabeled_indices = np.asarray(
            [idx for idx in range(len(train_targets)) if idx not in labeled_set],
            dtype=np.int64,
        )
        all_indices = np.concatenate((labeled_indices, all_unlabeled_indices))

        print("=" * 65)
        print(f"[DATASET PROTOCOL] Dataset: Herbarium 19 (Official Natural LT)")
        print(f" - Class Split File:        {pkl_path}")
        print(f" - Train Dir:               {train_img_dir}")
        print(f" - Val/Test Dir:            {val_img_dir or '(fallback -> D_U)'}")
        print(f" - Labeled Samples (50% O): {len(labeled_indices)}")
        print(f" - Unlabeled Known Samples: {len(unlabeled_known_indices)}")
        print(f" - Unlabeled Novel Samples: {len(unlabeled_novel_indices)}")
        print(f" - Total Train Samples:     {len(all_indices)}")
        print("=" * 65)

        class_to_id = {
            original_id: mapped_id
            for mapped_id, original_id in enumerate(known_classes + novel_classes)
        }

        labeled_view = _HerbariumSubset(
            train_dataset, labeled_indices, class_to_id, labeled=True
        )
        unlabeled_view = _HerbariumSubset(
            train_dataset, all_unlabeled_indices, class_to_id, labeled=False
        )
        merged_train = _MergedHerbariumTrainingSet(labeled_view, unlabeled_view)

        labeled_count = len(labeled_view)
        unlabeled_count = len(unlabeled_view)
        sample_weights = torch.ones(len(merged_train), dtype=torch.double)
        sample_weights[labeled_count:] = labeled_count / unlabeled_count
        sampler = WeightedRandomSampler(
            sample_weights, num_samples=len(merged_train), replacement=True
        )

        train_loader = DataLoader(
            merged_train,
            batch_size=int(optimization["batch_size"]),
            sampler=sampler,
            num_workers=int(optimization.get("num_workers", 2)),
            drop_last=True,
            pin_memory=True,
            collate_fn=_collate_training,
        )

        unlabeled_eval = _HerbariumSubset(
            eval_dataset, all_unlabeled_indices, class_to_id, labeled=True
        )
        if val_img_dir is not None:
            val_dataset = HerbariumDataset(val_img_dir, transform=test_transform)
            test_eval = _HerbariumSubset(
                val_dataset, np.arange(len(val_dataset), dtype=np.int64), class_to_id, labeled=True
            )
        else:
            test_eval = unlabeled_eval

        distribution_view = _HerbariumDistributionSet(
            eval_dataset, labeled_indices, all_unlabeled_indices, class_to_id
        )

        mapped_train_targets = np.asarray(
            [class_to_id[int(train_targets[idx])] for idx in all_indices],
            dtype=np.int64,
        )
        class_counts = np.bincount(mapped_train_targets, minlength=len(class_to_id))

        eval_batch_size = int(data_config.get("eval_batch_size", 256))
        evaluation_loaders = {
            "test": DataLoader(
                test_eval,
                batch_size=eval_batch_size,
                shuffle=False,
                num_workers=int(optimization.get("num_workers", 2)),
            ),
            "unlabeled_train": DataLoader(
                unlabeled_eval,
                batch_size=eval_batch_size,
                shuffle=False,
                num_workers=int(optimization.get("num_workers", 2)),
            ),
            "distribution": DataLoader(
                distribution_view,
                batch_size=eval_batch_size,
                shuffle=False,
                num_workers=int(optimization.get("num_workers", 2)),
                collate_fn=_collate_distribution,
            ),
        }

        return DatasetBundle(
            train_loader=train_loader,
            evaluation_loaders=evaluation_loaders,
            num_classes=len(class_to_id),
            known_class_ids=tuple(range(known_class_count)),
            class_counts=tuple(int(c) for c in class_counts),
        )


Herbarium19Adapter = HerbariumLongTailAdapter
