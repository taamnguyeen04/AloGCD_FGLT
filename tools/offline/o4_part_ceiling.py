"""O4: information ceiling of PART features (is the Prototype route worth it at all?).

The P0 part module has 3 queries (2,304 trainable numbers): its parts are
attention-pooled patch tokens of the contrastive backbone. Everything else it
"learns" it has to get by moving the host. This test removes the host from
the question: patch tokens are computed ONCE from a frozen backbone (pretrained
DINOv2, or the contrastive branch of a checkpoint) and the part module is
trained on top of them under several supervision regimes:

  gap     mean patch token, no training           (cheap local baseline)
  random  3 orthogonal queries, no training
  known   CE on labeled Known images only          (what P0's fused CE gives)
  pseudo  CE on K-means(CLS) pseudo-labels of every train image, labeled
          Known images keep their label             (host-derived pseudo-labels)
  oracle  CE with the TRUE label of every train image (upper bound, cheating)

each with --adapters none (queries only, like P0) and/or mlp (a residual
token MLP = the part branch gets capacity of its own).

Then K-means (k = #classes) on the TEST set with: CLS only, PART only,
CLS (+) alpha*PART. If even 'oracle' does not lift CLS(+)PART above CLS, no
training trick on the part branch can give +2-3 pp through the concat route.

Step 1 (GPU, ~10-15 min for ImageNet-100-LT):
  python tools/offline/o4_part_ceiling.py cache --source pretrained --config-from D:/ckpt/pt_m2_pr_in100_s0_v6.pt ^
      --data-root D:/data/imagenet100 --splits-root D:/splits/imagenet100 --out D:/pt_v7/o4_ep0
  (or --source D:/ckpt/pt_m2_pr_in100_s0_v6.pt to use the host's trained contrastive branch)
Step 2 (GPU or CPU):
  python tools/offline/o4_part_ceiling.py run --cache D:/pt_v7/o4_ep0 --out D:/pt_v7/o4_ep0/results
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pt_offline_common import acc_split, add_common_args, kmeans_mapped, load_run, _unpack


# ------------------------------------------------------------------ cache
@torch.no_grad()
def cache_tokens(args) -> None:
    from prototail_gcd.models.dino_backbone import forward_from_tokens, forward_frozen_trunk

    device = torch.device(args.device)
    run = load_run(None if args.source == "pretrained" else Path(args.source), tag="o4",
                   data_root=args.data_root, splits_root=args.splits_root, device=device,
                   eval_batch_size=args.eval_batch_size, num_workers=args.num_workers,
                   config_from=args.config_from)
    backbone = run.model.contrastive_backbone
    ft = int(run.model.finetune_from_block)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"source": str(args.source), "pool": args.pool, "num_known": run.num_known,
            "num_classes": int(run.dataset.num_classes)}
    for split, loader_name in (("train", "distribution"), ("test", "test")):
        loader = run.dataset.evaluation_loaders[loader_name]
        n = len(loader.dataset)
        tok_mm = None
        cls_all, y_all, lab_all, sid_all = [], [], [], []
        i0, t0 = 0, time.time()
        for batch in loader:
            images, y, sid, labeled = _unpack(batch)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                tokens = forward_frozen_trunk(backbone, images.to(device), finetune_from_block=ft)
                cls, patches = forward_from_tokens(backbone, tokens, finetune_from_block=ft)
            b, p, d = patches.shape
            side = int(round(p ** 0.5))
            grid = patches.float().reshape(b, side, side, d).permute(0, 3, 1, 2)
            if args.pool > 1:
                grid = F.avg_pool2d(grid, args.pool)
            pooled = grid.flatten(2).transpose(1, 2).contiguous()  # [B, P', D]
            if tok_mm is None:
                tok_mm = np.lib.format.open_memmap(args.out / f"{split}_tokens.npy", mode="w+",
                                                   dtype=np.float16, shape=(n, pooled.shape[1], d))
            tok_mm[i0:i0 + b] = pooled.cpu().numpy().astype(np.float16)
            cls_all.append(F.normalize(cls.float(), dim=-1).cpu().numpy())
            y_all.append(y)
            sid_all.append(sid)
            lab_all.append(labeled if split == "train" else np.zeros_like(y, dtype=bool))
            i0 += b
        tok_mm.flush()
        y_arr = np.concatenate(y_all).astype(np.int64)
        lab_arr = np.concatenate(lab_all).astype(bool)
        sid_arr = np.concatenate(sid_all).astype(np.int64)
        if split == "train" and np.any(y_arr < 0):
            base_ds = getattr(loader.dataset, "base_dataset", None)
            base_targets = getattr(base_ds, "targets", None)
            if base_targets is not None:
                y_arr = np.asarray([int(base_targets[int(s)]) for s in sid_arr], dtype=np.int64)
            else:
                unl_loader = run.dataset.evaluation_loaders.get("unlabeled_train")
                if unl_loader is not None:
                    sid_to_y = {}
                    for ub in unl_loader:
                        _uimg, uy, usid, _ulab = _unpack(ub)
                        for s_i, y_i in zip(usid.tolist(), uy.tolist()):
                            sid_to_y[int(s_i)] = int(y_i)
                    for idx in np.flatnonzero(y_arr < 0):
                        y_arr[idx] = sid_to_y[int(sid_arr[idx])]
        np.save(args.out / f"{split}_cls.npy", np.concatenate(cls_all).astype(np.float32))
        np.save(args.out / f"{split}_y.npy", y_arr)
        np.save(args.out / f"{split}_labeled.npy", lab_arr)
        print(f"[cache] {split}: {i0} images in {time.time() - t0:.0f}s", flush=True)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ model
class PartHead(nn.Module):
    def __init__(self, dim: int, num_classes: int, slots: int, adapter: str, temperature: float = 0.07):
        super().__init__()
        from prototail_gcd.methods.prototail import LatentPartModule

        self.adapter = None
        if adapter == "mlp":
            self.adapter = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)
        self.parts = LatentPartModule(dim, slots, temperature)
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_classes, slots, dim), dim=-1))

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.adapter is not None:
            tokens = tokens + self.adapter(tokens)
        parts, _ = self.parts(tokens)  # [B, M, D], normalised
        protos = F.normalize(self.prototypes, dim=-1)
        scores = torch.einsum("bmd,cmd->bcm", parts, protos).mean(dim=-1)
        return parts, scores


def _targets(regime: str, y: np.ndarray, labeled: np.ndarray, cls: np.ndarray, num_known: int,
             num_classes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (indices to train on, their targets)."""
    if regime == "known":
        idx = np.flatnonzero(labeled & (y < num_known))
        return idx, y[idx]
    if regime == "oracle":
        idx = np.arange(y.size)
        return idx, y
    if regime == "pseudo":
        from prototail_gcd.utils.kmeans_backend import fit_predict_kmeans
        from scipy.optimize import linear_sum_assignment

        clusters = fit_predict_kmeans(cls, num_classes, seed=seed, backend="sklearn_cpu", n_init=4, max_iter=300)
        # align clusters to Known ids using LABELED images only (no novel GT)
        conf = np.zeros((num_classes, num_classes), dtype=np.int64)
        np.add.at(conf, (clusters[labeled], y[labeled]), 1)
        rows, cols = linear_sum_assignment(conf.max() - conf)
        mapping = dict(zip(rows.tolist(), cols.tolist()))
        pseudo = np.asarray([mapping.get(int(c), int(c)) for c in clusters], dtype=np.int64)
        pseudo[labeled] = y[labeled]
        return np.arange(y.size), pseudo
    raise ValueError(regime)


def train_head(head: PartHead, tokens: np.ndarray, idx: np.ndarray, targets: np.ndarray, *, epochs: int,
               batch_size: int, lr: float, device: torch.device, seed: int) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * int(np.ceil(idx.size / batch_size))))
    head.train()
    for ep in range(epochs):
        order = rng.permutation(idx.size)
        total = 0.0
        for start in range(0, idx.size, batch_size):
            sel = order[start:start + batch_size]
            tb = torch.from_numpy(tokens[np.sort(idx[sel])].astype(np.float32)).to(device)
            yb = torch.from_numpy(targets[sel][np.argsort(idx[sel])]).long().to(device)
            _, scores = head(tb)
            loss = F.cross_entropy(scores / 0.1, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss) * sel.size
        if ep in (0, epochs - 1):
            print(f"    epoch {ep + 1}/{epochs} CE {total / idx.size:.4f}", flush=True)


@torch.no_grad()
def embed_parts(head: PartHead | None, tokens: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    out = []
    for start in range(0, tokens.shape[0], batch_size):
        tb = torch.from_numpy(tokens[start:start + batch_size].astype(np.float32)).to(device)
        if head is None:  # gap
            v = tb.mean(dim=1)
        else:
            head.eval()
            parts, _ = head(tb)
            v = parts.mean(dim=1)
        out.append(F.normalize(v, dim=-1).cpu().numpy())
    return np.concatenate(out)


def run_eval(args) -> None:
    device = torch.device(args.device)
    meta = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    num_known, num_classes = int(meta["num_known"]), int(meta["num_classes"])
    tr_tok = np.load(args.cache / "train_tokens.npy", mmap_mode="r")
    te_tok = np.load(args.cache / "test_tokens.npy", mmap_mode="r")
    if args.in_ram:
        tr_tok, te_tok = np.asarray(tr_tok), np.asarray(te_tok)
    tr_cls, te_cls = np.load(args.cache / "train_cls.npy"), np.load(args.cache / "test_cls.npy")
    tr_y, te_y = np.load(args.cache / "train_y.npy"), np.load(args.cache / "test_y.npy")
    tr_lab = np.load(args.cache / "train_labeled.npy")
    seeds = [int(s) for s in args.seeds.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)

    def km(features):
        res = [acc_split(te_y, kmeans_mapped(features, te_y, num_classes, seed=s, n_init=args.n_init), num_known)
               for s in seeds]
        return {k: round(float(np.mean([r[k] for r in res])), 2) for k in ("all", "old", "new")}

    rows = [{"regime": "-", "adapter": "-", "features": "CLS", **km(te_cls)}]
    print(f"[CLS] {rows[-1]}", flush=True)
    configs = []
    for regime in args.regimes.split(","):
        if regime in ("gap", "random"):
            configs.append((regime, "none"))
        else:
            configs.extend((regime, a) for a in args.adapters.split(","))
    for regime, adapter in configs:
        t0 = time.time()
        if regime == "gap":
            head = None
        else:
            torch.manual_seed(args.train_seed)
            head = PartHead(tr_tok.shape[-1], num_classes, args.slots, adapter).to(device)
            if regime != "random":
                idx, tgt = _targets(regime, tr_y, tr_lab, tr_cls, num_known, num_classes, args.train_seed)
                print(f"[{regime}/{adapter}] training on {idx.size} images", flush=True)
                train_head(head, tr_tok, idx, tgt, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                           device=device, seed=args.train_seed)
        parts = embed_parts(head, te_tok, device)
        rows.append({"regime": regime, "adapter": adapter, "features": "PART", **km(parts)})
        for alpha in [float(a) for a in args.alphas.split(",")]:
            cat = np.concatenate([te_cls, alpha * parts], axis=1)
            cat = cat / np.linalg.norm(cat, axis=1, keepdims=True).clip(1e-12)
            rows.append({"regime": regime, "adapter": adapter, "features": f"CLS+{alpha:g}*PART", **km(cat)})
        print(f"[{regime}/{adapter}] {rows[-1 - len(args.alphas.split(','))]} ... {time.time() - t0:.0f}s", flush=True)

    base = rows[0]
    lines = [f"# O4 part ceiling (source: {meta['source']}, pool {meta['pool']}, seeds {seeds})", "",
             "| regime | adapter | features | All | Old | New | dAll vs CLS | dNew vs CLS |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['regime']} | {r['adapter']} | {r['features']} | {r['all']} | {r['old']} | {r['new']} | "
                     f"{r['all'] - base['all']:+.2f} | {r['new'] - base['new']:+.2f} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--source", required=True, help="'pretrained' or a checkpoint path (its contrastive branch is used)")
    c.add_argument("--config-from", type=Path, default=None)
    c.add_argument("--pool", type=int, default=2, help="avg-pool the 16x16 patch grid (2 -> 64 tokens, ~1.7 GB)")
    c.add_argument("--out", type=Path, required=True)
    add_common_args(c)
    r = sub.add_parser("run")
    r.add_argument("--cache", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--regimes", default="gap,random,known,pseudo,oracle")
    r.add_argument("--adapters", default="none,mlp")
    r.add_argument("--alphas", default="1.0,0.5")
    r.add_argument("--slots", type=int, default=3)
    r.add_argument("--epochs", type=int, default=20)
    r.add_argument("--batch-size", type=int, default=256)
    r.add_argument("--lr", type=float, default=1e-3)
    r.add_argument("--seeds", default="0,1")
    r.add_argument("--n-init", type=int, default=10)
    r.add_argument("--train-seed", type=int, default=0)
    r.add_argument("--in-ram", action="store_true", help="load the token cache into RAM (faster, ~1.7 GB)")
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.cmd == "cache":
        if args.source == "pretrained" and args.config_from is None:
            raise SystemExit("--source pretrained needs --config-from <any checkpoint of the same setup>")
        cache_tokens(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
