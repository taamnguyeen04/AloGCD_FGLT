"""Build the CUB-LT split used by the IJCAI wave-1 matrix (C3).

Difference from tools/make_cub_lt_splits.py: the known-class set is not
"the first K classes in profile rank order". It is the SSB (SimGCD/GCD
standard) class split, so both known and novel halves mix head and tail
classes. Frequency ranks are still drawn from a seeded permutation of all
200 classes.

Output layout matches what data/cub.py reads with
`data.protocol.split_tag: ssb`:

    <out-root>/cub/cub200_ssb_k{K}_imb{IF}/
        l_k_uq_idxs.pt
        unl_k_uq_idxs.pt
        unl_unk_uq_idxs.pt
        split_stats.json

Index space: position in the CUB training set ordered by image id, the same
convention as data/cub.py and tools/make_cub_lt_splits.py.

Usage:
    python tools/make_cub_lt_ssb_split.py \
        --cub-root D:/data/CUB_200_2011 \
        --ssb-split D:/data/cub_osr_splits.pkl \
        --imb 20 --labeled-frac 0.5 --min-per-class 2 --seed 0
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

NUM_CLASSES = 200


def read_cub_train_targets(cub_root: Path) -> np.ndarray:
    labels: dict[int, int] = {}
    with (cub_root / "image_class_labels.txt").open(encoding="utf-8") as stream:
        for line in stream:
            key, value = line.split()
            labels[int(key)] = int(value) - 1
    split: dict[int, int] = {}
    with (cub_root / "train_test_split.txt").open(encoding="utf-8") as stream:
        for line in stream:
            key, value = line.split()
            split[int(key)] = int(value)
    targets = [labels[image_id] for image_id in sorted(labels) if split[image_id] == 1]
    return np.asarray(targets, dtype=np.int64)


def _first_int_list(obj) -> list[int] | None:
    if isinstance(obj, (list, tuple, np.ndarray)) and len(obj) > 0:
        arr = np.asarray(obj).reshape(-1)
        if arr.dtype.kind in "iu":
            return [int(x) for x in arr]
    return None


def load_ssb_known_classes(path: Path, num_known: int) -> list[int]:
    """Extract the known-class list from an SSB split file.

    The released `cub_osr_splits.pkl` files are pickled dicts whose values are
    numpy arrays, but the exact key names differ between re-releases. Accept a
    pickle (searching for the first index array of the right type), a .npy, or
    a plain text file with one class id per line.
    """
    if path.suffix in (".txt", ".csv"):
        values = [int(line.strip()) for line in path.read_text().splitlines() if line.strip()]
        return _validate(values, num_known, path)
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload.get("known_classes") if isinstance(payload, dict) else None
        if not isinstance(values, list):
            raise SystemExit(f"{path} has no 'known_classes' list")
        return _validate([int(v) for v in values], num_known, path)
    if path.suffix == ".npy":
        return _validate(_first_int_list(np.load(path)) or [], num_known, path)

    with path.open("rb") as stream:
        payload = pickle.load(stream)
    candidates: list[list[int]] = []
    if isinstance(payload, dict):
        for value in payload.values():
            found = _first_int_list(value)
            if found:
                candidates.append(found)
    else:
        found = _first_int_list(payload)
        if found:
            candidates.append(found)
    for candidate in candidates:
        subset = [c for c in candidate if 0 <= c < NUM_CLASSES]
        if len(set(subset)) >= num_known:
            return _validate(subset[:num_known], num_known, path)
    raise SystemExit(
        f"Could not find a known-class list of length >= {num_known} in {path}; "
        "pass a .txt with one class id per line instead."
    )


def _validate(classes: list[int], num_known: int, path: Path) -> list[int]:
    unique = sorted({int(c) for c in classes})
    if len(unique) != num_known:
        raise SystemExit(
            f"{path} yields {len(unique)} distinct known classes, expected {num_known}"
        )
    if unique[0] < 0 or unique[-1] >= NUM_CLASSES:
        raise SystemExit(f"{path} contains class ids outside [0, {NUM_CLASSES})")
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cub-root", type=Path, required=True)
    parser.add_argument("--ssb-split", type=Path, required=True)
    parser.add_argument("--num-known", type=int, default=100)
    parser.add_argument("--if", dest="imb_factor", type=int, required=True, choices=[10, 20])
    parser.add_argument("--labeled-frac", type=float, default=0.5)
    parser.add_argument("--min-per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-root", type=Path, default=Path("splits"))
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    targets = read_cub_train_targets(args.cub_root)
    per_class = {c: np.where(targets == c)[0] for c in range(NUM_CLASSES)}

    known_classes = load_ssb_known_classes(args.ssb_split, args.num_known)
    novel_classes = [c for c in range(NUM_CLASSES) if c not in set(known_classes)]

    # Frequency rank: seeded permutation over ALL classes, so both halves get
    # head and tail classes. n_c = max(min_per_class, floor(n_avail * IF^(-r/199)))
    perm = rng.permutation(NUM_CLASSES)
    rank_of = {int(c): rank for rank, c in enumerate(perm)}
    kept: dict[int, np.ndarray] = {}
    for cls in range(NUM_CLASSES):
        available = per_class[cls]
        rank = rank_of[cls]
        target_n = int(np.floor(len(available) * (args.imb_factor ** (-rank / (NUM_CLASSES - 1)))))
        n_c = max(args.min_per_class, min(target_n, len(available)))
        kept[cls] = np.sort(rng.choice(available, size=n_c, replace=False))

    labeled: list[int] = []
    unlabeled_known: list[int] = []
    for cls in known_classes:
        indices = kept[cls]
        n_labeled = max(1, int(np.ceil(args.labeled_frac * len(indices))))
        chosen = rng.choice(len(indices), size=n_labeled, replace=False)
        mask = np.zeros(len(indices), dtype=bool)
        mask[chosen] = True
        labeled.extend(indices[mask].tolist())
        unlabeled_known.extend(indices[~mask].tolist())
    unlabeled_novel: list[int] = []
    for cls in novel_classes:
        unlabeled_novel.extend(kept[cls].tolist())

    sets = {
        "l_k_uq_idxs": np.sort(np.asarray(labeled, dtype=np.int64)),
        "unl_k_uq_idxs": np.sort(np.asarray(unlabeled_known, dtype=np.int64)),
        "unl_unk_uq_idxs": np.sort(np.asarray(unlabeled_novel, dtype=np.int64)),
    }
    all_idx = np.concatenate(list(sets.values()))
    if len(np.unique(all_idx)) != len(all_idx):
        raise SystemExit("split index collision between labeled/unlabeled sets")
    if len(all_idx) and all_idx.max() >= len(targets):
        raise SystemExit("split index outside the CUB training set")

    out_dir = args.out_root / "cub" / f"cub200_ssb_k{args.num_known}_imb{args.imb_factor}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, array in sets.items():
        torch.save(torch.as_tensor(array, dtype=torch.int64), out_dir / f"{name}.pt")

    counts = {cls: int(len(kept[cls])) for cls in range(NUM_CLASSES)}
    by_class = np.asarray([counts[c] for c in range(NUM_CLASSES)], dtype=np.int64)

    def buckets(ids: list[int]) -> dict[str, list[int]]:
        arr = np.asarray(ids, dtype=np.int64)
        values = by_class[arr]
        order = np.argsort(values)[::-1]
        third = max(1, len(arr) // 3)
        return {
            "many": sorted(arr[order[:third]].tolist()),
            "med": sorted(arr[order[third: 2 * third]].tolist()),
            "few": sorted(arr[order[2 * third:]].tolist()),
        }

    stats = {
        "protocol": "cub200_ssb",
        "ssb_known_classes": known_classes,
        "imbalance_factor": args.imb_factor,
        "seed": args.seed,
        "labeled_fraction": args.labeled_frac,
        "min_per_class": args.min_per_class,
        "counts": {
            "labeled": int(len(sets["l_k_uq_idxs"])),
            "unlabeled_known": int(len(sets["unl_k_uq_idxs"])),
            "unlabeled_novel": int(len(sets["unl_unk_uq_idxs"])),
        },
        "per_class_kept": counts,
        "known_buckets": buckets(known_classes),
        "novel_buckets": buckets(novel_classes),
    }
    (out_dir / "split_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("=" * 68)
    print(f"[CUB-LT SSB] wrote {out_dir}")
    print(f" known={len(known_classes)} novel={len(novel_classes)} IF={args.imb_factor}")
    print(
        f" labeled={len(sets['l_k_uq_idxs'])} "
        f"unlabeled_known={len(sets['unl_k_uq_idxs'])} "
        f"unlabeled_novel={len(sets['unl_unk_uq_idxs'])}"
    )
    print(f" per-class kept: head={by_class.max()} tail={by_class.min()}")
    print("=" * 68)


if __name__ == "__main__":
    main()
