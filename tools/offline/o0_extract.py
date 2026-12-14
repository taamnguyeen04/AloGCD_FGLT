"""Step 0 (GPU, once per checkpoint): dump per-image arrays for o1..o5.

Example (PowerShell, one line per run):
  python tools/offline/o0_extract.py --ckpt D:/ckpt/pt_m2_pr_in100_s0_v6.pt --tag host ^
      --data-root D:/data/imagenet100 --splits-root D:/splits/imagenet100 --splits test,du,dist --out D:/pt_v7/feats
  python tools/offline/o0_extract.py --pretrained --config-from D:/ckpt/pt_m2_pr_in100_s0_v6.pt --tag ep0 ...

Writes <out>/<tag>_<split>.npz with: cl, ce (L2-normalised CLS of each branch),
logits (raw cosine logits of the classification head), part_pooled /
part_scores (plugin runs only), y, sid, labeled, num_known, epoch,
class_counts (true train counts, diagnostics only), estimated_frequencies (v7
snapshots only).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from pt_offline_common import add_common_args, extract, load_run, save_npz


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, default=None, help="full checkpoint or v7 snapshot")
    parser.add_argument("--pretrained", action="store_true", help="dump the pretrained DINOv2 reference (ep0)")
    parser.add_argument("--config-from", type=Path, default=None, help="any checkpoint of the same setup (for --pretrained)")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--splits", default="test,du,dist")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-batches", type=int, default=None, help="smoke test only")
    parser.add_argument("--no-fp16", action="store_true")
    add_common_args(parser)
    args = parser.parse_args()
    if args.pretrained == (args.ckpt is not None):
        raise SystemExit("give exactly one of --ckpt or --pretrained")
    device = torch.device(args.device)
    run = load_run(
        None if args.pretrained else args.ckpt,
        tag=args.tag,
        data_root=args.data_root,
        splits_root=args.splits_root,
        device=device,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        config_from=args.config_from,
    )
    print(f"[load] {args.tag}: epoch={run.epoch} snapshot={run.is_snapshot} plugin={run.method is not None}", flush=True)
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        arrays = extract(run, split, device=device, max_batches=args.max_batches, fp16=not args.no_fp16)
        meta = {"tag": args.tag, "split": split, "checkpoint": str(args.ckpt) if args.ckpt else "pretrained",
                "epoch": run.epoch, "snapshot": run.is_snapshot, "plugin": run.method is not None}
        save_npz(args.out / f"{args.tag}_{split}.npz", arrays, meta)


if __name__ == "__main__":
    main()
