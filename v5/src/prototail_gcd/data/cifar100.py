"""CIFAR-100 GCD data adapter with precomputed long-tail splits."""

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
from torchvision.datasets import CIFAR100

from prototail_gcd.contracts import (
    DistributionBatch,
    TrainingBatch,
    UNKNOWN_TARGET,
)
from prototail_gcd.data.protocol import DatasetBundle

N_TRAIN, N_TEST, N_CLASS = 50000, 10000, 100


def _load_split_tensor(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Required CIFAR-100 split file is missing: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.Tensor):
        return obj.cpu().numpy().astype(np.int64)
    if isinstance(obj, np.ndarray):
        return obj.astype(np.int64)
    if isinstance(obj, (list, tuple)):
        return np.array(obj, dtype=np.int64)
    raise TypeError(f"Split file {path} contained unsupported type: {type(obj)}")


def _normalize_cifar_root(root: Path) -> Path:
    clean = str(root).rstrip("/\\")
    if clean.endswith("cifar-100-python"):
        return Path(os.path.dirname(clean))
    if os.path.exists(os.path.join(clean, "train")) and not os.path.exists(os.path.join(clean, "cifar-100-python")):
        proxy_dir = os.path.join(tempfile.gettempdir(), "cifar_proxy_cifar-100-python")
        sub_dir = os.path.join(proxy_dir, "cifar-100-python")
        if not os.path.exists(sub_dir):
            os.makedirs(proxy_dir, exist_ok=True)
            try:
                os.symlink(clean, sub_dir, target_is_directory=True)
            except Exception:
                os.makedirs(sub_dir, exist_ok=True)
                for fname in os.listdir(clean):
                    src_f = os.path.join(clean, fname)
                    dst_f = os.path.join(sub_dir, fname)
                    if os.path.isfile(src_f) and not os.path.exists(dst_f):
                        try:
                            os.link(src_f, dst_f)
                        except Exception:
                            shutil.copyfile(src_f, dst_f)
        return Path(proxy_dir)
    return Path(clean)


class _MultiViewTransform:
    def __init__(self, base_transform: Any, view_count: int = 2):
        self.base_transform = base_transform
        self.view_count = view_count

    def __call__(self, image: Image.Image) -> tuple[torch.Tensor, ...]:
        return tuple(self.base_transform(image) for _ in range(self.view_count))


class _CIFAR100Subset(Dataset):
    def __init__(
        self,
        base_dataset: CIFAR100,
        indices: Sequence[int],
        labeled: bool,
    ):
        self.base_dataset = base_dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labeled = labeled

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Any, int, int, bool]:
        source_index = int(self.indices[index])
        image, target = self.base_dataset[source_index]
        assigned_target = target if self.labeled else UNKNOWN_TARGET
        return image, assigned_target, source_index, self.labeled


class _MergedCIFAR100TrainingSet(Dataset):
    def __init__(self, labeled: _CIFAR100Subset, unlabeled: _CIFAR100Subset):
        self.labeled = labeled
        self.unlabeled = unlabeled

    def __len__(self) -> int:
        return len(self.labeled) + len(self.unlabeled)

    def __getitem__(self, index: int) -> tuple[Any, int, int, bool]:
        if index < len(self.labeled):
            return self.labeled[index]
        return self.unlabeled[index - len(self.labeled)]


class _CIFAR100DistributionSet(Dataset):
    def __init__(
        self,
        base_dataset: CIFAR100,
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
        image, target = self.base_dataset[source_index]
        is_labeled = source_index in self.labeled_id_set
        assigned_target = target if is_labeled else UNKNOWN_TARGET
        return image, assigned_target, source_index, is_labeled


class _CIFAR100TestSet(Dataset):
    def __init__(self, base_dataset: CIFAR100):
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int, bool]:
        image, target = self.base_dataset[index]
        return image, target, index, True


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


def _collate_test(samples: Sequence[tuple[torch.Tensor, int, int]]):
    return (
        torch.stack([sample[0] for sample in samples]),
        torch.tensor([sample[1] for sample in samples]),
        torch.tensor([sample[2] for sample in samples]),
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


class CIFAR100LongTailAdapter:
    name = "cifar100"

    def build(self, config: Mapping[str, Any]) -> DatasetBundle:
        data_config = config["data"]
        optimization = config["optimization"]
        protocol_config = data_config.get("protocol", {})
        imbalance_ratio = int(protocol_config.get("imbalance_ratio", 10))
        known_class_count = int(protocol_config.get("known_class_count", 80))
        image_size = int(data_config.get("image_size", 224))
        crop_pct = float(data_config.get("crop_pct", 0.875))

        splits_root = Path(data_config["splits_root"])
        split_cand = splits_root / f"cifar100_k{known_class_count}_imb{imbalance_ratio}"
        if not split_cand.is_dir():
            # In GCD benchmark, CIFAR-100 has 80 labeled classes (k80).
            # If known_class_count was inherited as 100 from general config, fallback to 80.
            for fallback_k in (80,):
                alt = splits_root / f"cifar100_k{fallback_k}_imb{imbalance_ratio}"
                if alt.is_dir():
                    split_cand = alt
                    known_class_count = fallback_k
                    break
            else:
                for match in splits_root.glob(f"cifar100_*_imb{imbalance_ratio}"):
                    if match.is_dir():
                        split_cand = match
                        break
        split_directory = split_cand
        labeled_indices = _load_split_tensor(split_directory / "l_k_uq_idxs.pt")
        unlabeled_known_indices = _load_split_tensor(split_directory / "unl_k_uq_idxs.pt")
        unlabeled_novel_indices = _load_split_tensor(split_directory / "unl_unk_uq_idxs.pt")
        print("=" * 65)
        print(f"[DATASET PROTOCOL] Dataset: CIFAR-100 | Split: {split_directory.name}")
        print(f" - Splits Directory: {split_directory}")
        print(f" - Labeled Samples:         {len(labeled_indices)}")
        print(f" - Unlabeled Known Samples: {len(unlabeled_known_indices)}")
        print(f" - Unlabeled Novel Samples: {len(unlabeled_novel_indices)}")
        print(f" - Total Train Samples:     {len(labeled_indices) + len(unlabeled_known_indices) + len(unlabeled_novel_indices)}")
        print("=" * 65)

        train_transform, test_transform = _make_transforms(image_size, crop_pct)
        view_count = int(optimization.get("num_views", 2))
        root = _normalize_cifar_root(Path(data_config["root"]))

        raw_train = CIFAR100(root=str(root), train=True, download=True, transform=_MultiViewTransform(train_transform, view_count))
        raw_dist = CIFAR100(root=str(root), train=True, download=True, transform=test_transform)
        raw_test = CIFAR100(root=str(root), train=False, download=True, transform=test_transform)

        all_unlabeled_indices = np.concatenate((unlabeled_known_indices, unlabeled_novel_indices))

        labeled_view = _CIFAR100Subset(raw_train, labeled_indices, labeled=True)
        unlabeled_view = _CIFAR100Subset(raw_train, all_unlabeled_indices, labeled=False)
        merged_train = _MergedCIFAR100TrainingSet(labeled_view, unlabeled_view)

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

        distribution_set = _CIFAR100DistributionSet(raw_dist, labeled_indices, all_unlabeled_indices)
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

        mapped_test = _CIFAR100TestSet(raw_test)
        unlabeled_eval = _CIFAR100Subset(raw_dist, all_unlabeled_indices, labeled=True)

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

        return DatasetBundle(
            train_loader=train_loader,
            evaluation_loaders=evaluation_loaders,
            num_classes=N_CLASS,
            known_class_ids=tuple(range(known_class_count)),
        )
