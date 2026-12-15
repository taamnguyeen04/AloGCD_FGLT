"""O3: anatomy of the fine-tuned block (block 11) in each branch - the same kind
of look that found the block-11 problem behind M1/M2, now host vs P0 vs RO.

Part 1 (CPU, checkpoints only): relative weight change ||W - W0|| / ||W0|| per
sub-module of block 11 (attn.qkv, attn.proj, mlp.fc1, mlp.fc2, ls1, ls2,
norm1, norm2) for the classification AND the contrastive branch, plus the
geometry of the cosine classifier (Known vs Novel class vectors).

Part 2 (CPU, from o0 npz): linear CKA between each run's CLS features and the
pretrained ones, separately on Known and Novel images.

Part 3 (GPU, optional --attention): CLS->patch attention of block 11, per
head: entropy and top-5 patch mass, on --n-images test images, for each
checkpoint and for pretrained DINOv2.

Example:
  python tools/offline/o3_block11_anatomy.py --ckpts host=D:/ckpt/pt_m2_pr_in100_s0_v6.pt p0=D:/ckpt/pt_m2_p0_pr_in100_s0_v6.pt ^
     --npz-dir D:/pt_v7/feats --split test --data-root D:/data/imagenet100 --splits-root D:/splits/imagenet100 --attention --out D:/pt_v7/o3
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pt_offline_common import add_common_args, load_npz, load_run

SUBMODULES = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2", "ls1", "ls2", "norm1", "norm2")


def _pretrained_backbone_state(cfg: dict) -> dict[str, torch.Tensor]:
    from prototail_gcd.models.dino_backbone import load_backbone

    bb = load_backbone(str(cfg["model"]["backbone"]), pretrained=True)
    return {k: v.detach().float().cpu() for k, v in bb.state_dict().items()}


def weight_deltas(state: dict[str, torch.Tensor], pre: dict[str, torch.Tensor], ft: int) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for branch in ("classification_backbone", "contrastive_backbone"):
        acc = defaultdict(lambda: [0.0, 0.0])
        for key, value in state.items():
            if not key.startswith(branch + ".blocks."):
                continue
            inner = key[len(branch) + 1:]
            m = re.match(r"blocks\.(?:\d+\.)?(\d+)\.(.+)$", inner)
            if not m or int(m.group(1)) < ft:
                continue
            ref = pre.get(inner)
            if ref is None:
                continue
            sub = next((s for s in SUBMODULES if m.group(2).startswith(s)), "other")
            diff = (value.float().cpu() - ref).norm().item() ** 2
            acc[sub][0] += diff
            acc[sub][1] += ref.norm().item() ** 2
        out[branch] = {s: round(float(np.sqrt(a / max(b, 1e-12))), 5) for s, (a, b) in acc.items()}
    return out


def head_geometry(state: dict[str, torch.Tensor], num_known: int) -> dict[str, float]:
    v = state.get("classification_head.last_layer.weight_v")
    if v is None:
        v = state.get("classification_head.last_layer.weight")
    if v is None:
        return {}
    w = torch.nn.functional.normalize(v.float(), dim=1)
    sims = w @ w.T
    sims.fill_diagonal_(-1.0)
    kn, nov = slice(0, num_known), slice(num_known, w.shape[0])
    return {
        "novel_to_nearest_known_cos": round(float(sims[nov, kn].max(dim=1).values.mean()), 4),
        "novel_to_nearest_novel_cos": round(float(sims[nov, nov].max(dim=1).values.mean()), 4),
        "known_to_nearest_known_cos": round(float(sims[kn, kn].max(dim=1).values.mean()), 4),
        "weight_v_norm_known": round(float(v[kn].float().norm(dim=1).mean()), 4),
        "weight_v_norm_novel": round(float(v[nov].float().norm(dim=1).mean()), 4),
    }


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(x.T @ y, "fro") ** 2
    return float(hsic / (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro") + 1e-12))


@torch.no_grad()
def cls_attention_stats(backbone, images: torch.Tensor, ft: int) -> tuple[np.ndarray, np.ndarray]:
    from prototail_gcd.models.dino_backbone import _iter_blocks, forward_frozen_trunk

    tokens = forward_frozen_trunk(backbone, images, finetune_from_block=ft)
    block = list(_iter_blocks(backbone))[ft]
    x = block.norm1(tokens)
    b, n, c = x.shape
    heads = block.attn.num_heads
    qkv = block.attn.qkv(x).reshape(b, n, 3, heads, c // heads).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    attn = (q[:, :, :1] @ k.transpose(-2, -1)) * (c // heads) ** -0.5  # CLS row only
    attn = attn.float().softmax(dim=-1)[:, :, 0, :]
    reg = int(getattr(backbone, "num_register_tokens", 0) or 0)
    patch = attn[:, :, 1 + reg:]
    patch = patch / patch.sum(dim=-1, keepdim=True)
    entropy = -(patch * torch.log(patch + 1e-12)).sum(dim=-1)  # [B, H]
    top5 = patch.topk(5, dim=-1).values.sum(dim=-1)
    return entropy.mean(dim=0).cpu().numpy(), top5.mean(dim=0).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpts", nargs="+", required=True, help="tag=checkpoint (full or v7 snapshot)")
    parser.add_argument("--npz-dir", type=Path, default=None, help="o0 output dir (for CKA; needs <tag>_<split>.npz and ep0_<split>.npz)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--n-images", type=int, default=512)
    parser.add_argument("--num-known", type=int, default=50, help="Known classes (ImageNet-100-LT: 50)")
    parser.add_argument("--out", type=Path, required=True)
    add_common_args(parser)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    report: dict = {}
    pre_state = None
    first_cfg = None
    for item in args.ckpts:
        tag, path = item.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        first_cfg = first_cfg or cfg
        if pre_state is None:
            pre_state = _pretrained_backbone_state(cfg)
        ft = int(cfg["model"]["finetune_from_block"])
        num_known = int(args.num_known)
        report[tag] = {"epoch": ck.get("epoch"), "weights": weight_deltas(ck["model"], pre_state, ft),
                       "head": head_geometry(ck["model"], num_known)}
        if args.npz_dir is not None:
            run = args.npz_dir / f"{tag}_{args.split}.npz"
            ep0 = args.npz_dir / f"ep0_{args.split}.npz"
            if run.exists() and ep0.exists():
                d, e = load_npz(run), load_npz(ep0)
                kn = d["y"] < int(d["num_known"])
                report[tag]["cka_vs_ep0"] = {
                    f"{feat}_{grp}": round(linear_cka(d[feat][m], e[feat][m]), 4)
                    for feat in ("cl", "ce") for grp, m in (("known", kn), ("novel", ~kn))
                }
        print(f"[{tag}] {json.dumps(report[tag])}", flush=True)

    if args.attention:
        dataset = None
        images = None
        first_ckpt = Path(args.ckpts[0].split("=", 1)[1])
        for item in ["ep0=PRETRAINED"] + args.ckpts:
            tag, path = item.split("=", 1)
            run = load_run(None if path == "PRETRAINED" else Path(path), tag=tag, data_root=args.data_root,
                           splits_root=args.splits_root, device=device, eval_batch_size=args.eval_batch_size,
                           num_workers=args.num_workers, config_from=first_ckpt, dataset=dataset)
            dataset = run.dataset
            if images is None:
                chunks = []
                for batch in dataset.evaluation_loaders["test"]:
                    chunks.append(batch[0])
                    if sum(x.shape[0] for x in chunks) >= args.n_images:
                        break
                images = torch.cat(chunks)[: args.n_images]
            ft = int(run.model.finetune_from_block)
            res = {}
            for branch in ("classification_backbone", "contrastive_backbone"):
                ents, tops = [], []
                for i in range(0, images.shape[0], 32):
                    with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                        e, t = cls_attention_stats(getattr(run.model, branch), images[i:i + 32].to(device), ft)
                    ents.append(e)
                    tops.append(t)
                res[branch] = {"entropy_per_head": np.round(np.mean(ents, axis=0), 3).tolist(),
                               "top5_mass_per_head": np.round(np.mean(tops, axis=0), 3).tolist()}
            report.setdefault(tag, {})["cls_attention"] = res
            print(f"[{tag}] attention: " + json.dumps({b: float(np.mean(v["entropy_per_head"])) for b, v in res.items()}), flush=True)
            del run
            if device.type == "cuda":
                torch.cuda.empty_cache()

    (args.out / "o3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# O3 block-11 anatomy", "", "| run | branch | " + " | ".join(SUBMODULES) + " |",
             "|---|---|" + "---|" * len(SUBMODULES)]
    for tag, rep in report.items():
        for branch, vals in rep.get("weights", {}).items():
            lines.append(f"| {tag} | {branch.split('_')[0]} | " + " | ".join(str(vals.get(s, '-')) for s in SUBMODULES) + " |")
    lines += ["", "| run | " + " | ".join(["novel->nearest Known cos", "novel->nearest Novel cos", "Known->Known cos"]) + " | CKA cl known/novel | CKA ce known/novel |",
              "|---|---|---|---|---|---|"]
    for tag, rep in report.items():
        h = rep.get("head", {})
        c = rep.get("cka_vs_ep0", {})
        lines.append(f"| {tag} | {h.get('novel_to_nearest_known_cos', '-')} | {h.get('novel_to_nearest_novel_cos', '-')} | "
                     f"{h.get('known_to_nearest_known_cos', '-')} | {c.get('cl_known', '-')}/{c.get('cl_novel', '-')} | "
                     f"{c.get('ce_known', '-')}/{c.get('ce_novel', '-')} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
