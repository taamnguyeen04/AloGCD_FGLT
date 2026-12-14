"""O1 (CPU): WHICH Novel classes does the plugin lose, and WHO swallows them?

Paired, per class, on the same images (test or D_U) for several runs:
  * K-means (k = #classes, n_init 10, several seeds) on the evaluation
    features, joint Hungarian exactly like the repo -> per-class accuracy.
  * For every Novel class: share of its images mapped to a Known class, the
    main absorbing class, that class's train count (head vs tail) and its
    SEMANTIC rank at ep0 (1 = the nearest Known class in pretrained DINOv2).
  * Parametric head: Nov->Kn / Kn->Nov leak and dead Novel columns.
  * Paired deltas vs --ref: the most damaged Novel classes and their absorbers.

Reading the verdict (summary.md):
  - absorbers mostly ep0-nearest (rank <= 3)  -> fine-grained confusion that
    Known-only supervision amplifies (semantic mechanism);
  - absorbers mostly head Known classes        -> frequency / prior mechanism;
  - damaged classes = Novel-Few mostly          -> tail mechanism.

Example:
  python tools/offline/o1_leak_anatomy.py --runs host=D:/pt_v7/feats/host_test.npz p0=D:/pt_v7/feats/p0_test.npz ^
      ro=D:/pt_v7/feats/ro_test.npz --ref host --ep0 D:/pt_v7/feats/ep0_test.npz --out D:/pt_v7/o1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pt_offline_common import acc_split, hungarian_map, kmeans_mapped, load_npz


def _features(d: dict, which: str) -> np.ndarray:
    if which == "cl":
        return d["cl"]
    if which == "concat":
        if "part_pooled" not in d:
            return d["cl"]
        x = np.concatenate([d["cl"], d["part_pooled"]], axis=1)
        return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
    raise ValueError(which)


def class_means(x: np.ndarray, y: np.ndarray, num_classes: int) -> np.ndarray:
    m = np.zeros((num_classes, x.shape[1]), dtype=np.float64)
    for c in range(num_classes):
        if (y == c).any():
            m[c] = x[y == c].mean(axis=0)
    return m / np.linalg.norm(m, axis=1, keepdims=True).clip(1e-12)


def semantic_rank(ep0_means: np.ndarray, num_known: int) -> np.ndarray:
    """rank[n, k] = rank of Known class k among the Known classes nearest to class n (1 = nearest)."""
    sims = ep0_means @ ep0_means[:num_known].T
    order = np.argsort(-sims, axis=1)
    rank = np.empty_like(order)
    rows = np.arange(order.shape[0])[:, None]
    rank[rows, order] = np.arange(1, num_known + 1)[None, :]
    return rank


def per_class_kmeans(x: np.ndarray, y: np.ndarray, k: int, seeds: list[int], n_init: int) -> tuple[np.ndarray, list[np.ndarray]]:
    mapped_all = [kmeans_mapped(x, y, k, seed=s, n_init=n_init) for s in seeds]
    acc = np.zeros((len(seeds), k))
    for i, mapped in enumerate(mapped_all):
        for c in range(k):
            sel = y == c
            acc[i, c] = 100.0 * np.mean(mapped[sel] == c) if sel.any() else np.nan
    return acc.mean(axis=0), mapped_all


def head_leak(logits: np.ndarray, y: np.ndarray, num_known: int) -> dict[str, float]:
    pred = logits.argmax(axis=1)
    kn, nov = y < num_known, y >= num_known
    novel_cols = np.unique(pred[pred >= num_known])
    mapping = hungarian_map(y, pred)
    mapped = np.asarray([mapping.get(int(c), -1) for c in pred])
    return {
        "head_all": 100.0 * float(np.mean(mapped == y)),
        "nov_to_kn_pct": 100.0 * float(np.mean(pred[nov] < num_known)) if nov.any() else float("nan"),
        "kn_to_nov_pct": 100.0 * float(np.mean(pred[kn] >= num_known)) if kn.any() else float("nan"),
        "active_novel_cols": int(novel_cols.size),
        "dead_novel_cols": int((logits.shape[1] - num_known) - novel_cols.size),
    }


def absorption_table(y: np.ndarray, mapped_all: list[np.ndarray], num_known: int, counts: np.ndarray,
                     sem_rank: np.ndarray | None) -> list[dict]:
    num_classes = counts.size
    known_order = np.argsort(-counts[:num_known])
    head_third = set(known_order[: max(1, num_known // 3)].tolist())
    rows = []
    for c in range(num_known, num_classes):
        sel = y == c
        if not sel.any():
            continue
        to_known = np.mean([np.mean(m[sel] < num_known) for m in mapped_all]) * 100.0
        absorbed = np.concatenate([m[sel][m[sel] < num_known] for m in mapped_all])
        if absorbed.size:
            vals, cnt = np.unique(absorbed, return_counts=True)
            main = int(vals[np.argmax(cnt)])
            main_share = 100.0 * cnt.max() / (sel.sum() * len(mapped_all))
        else:
            main, main_share = -1, 0.0
        rows.append({
            "novel_class": c,
            "train_count": int(counts[c]),
            "pct_to_known": round(float(to_known), 2),
            "main_absorber": main,
            "main_absorber_share_pct": round(float(main_share), 2),
            "absorber_train_count": int(counts[main]) if main >= 0 else -1,
            "absorber_is_head_third": bool(main in head_third) if main >= 0 else False,
            "absorber_ep0_rank": int(sem_rank[c, main]) if (main >= 0 and sem_rank is not None) else -1,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="tag=path.npz (same split for all)")
    parser.add_argument("--ref", required=True, help="tag of the host run")
    parser.add_argument("--ep0", type=Path, default=None, help="pretrained reference npz of the same split")
    parser.add_argument("--features", default="cl", choices=("cl", "concat"),
                        help="cl = global (host metric); concat = what the plugin runs report as Main")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    runs = {}
    for item in args.runs:
        tag, path = item.split("=", 1)
        runs[tag] = load_npz(Path(path))
    if args.ref not in runs:
        raise SystemExit("--ref must be one of the --runs tags")
    ref = runs[args.ref]
    y = ref["y"].astype(np.int64)
    num_known = int(ref["num_known"])
    counts = ref["class_counts"].astype(np.int64)
    k = counts.size
    for tag, d in runs.items():
        if not np.array_equal(d["sid"], ref["sid"]) or not np.array_equal(d["y"], y):
            raise SystemExit(f"{tag}: not the same images/order as {args.ref} (extract with the same split)")

    sem = None
    if args.ep0 is not None:
        e0 = load_npz(args.ep0)
        if not np.array_equal(e0["sid"], ref["sid"]):
            raise SystemExit("ep0 npz is not the same split/order")
        sem = semantic_rank(class_means(e0["cl"], y, k), num_known)

    summary, per_class = {}, {}
    for tag, d in runs.items():
        x = _features(d, args.features)
        acc_c, mapped_all = per_class_kmeans(x, y, k, seeds, args.n_init)
        splits = [acc_split(y, m, num_known) for m in mapped_all]
        absorb = absorption_table(y, mapped_all, num_known, counts, sem)
        per_class[tag] = (acc_c, absorb)
        summary[tag] = {
            "kmeans": {key: round(float(np.mean([s[key] for s in splits])), 2) for key in ("all", "old", "new")},
            "head": head_leak(d["logits"], y, num_known),
            "novel_pct_to_known_mean": round(float(np.mean([r["pct_to_known"] for r in absorb])), 2),
        }
        with (args.out / f"absorption_{tag}.csv").open("w", encoding="utf-8") as fh:
            fh.write(",".join(absorb[0].keys()) + "\n")
            for r in absorb:
                fh.write(",".join(str(v) for v in r.values()) + "\n")
        print(f"[{tag}] {json.dumps(summary[tag])}", flush=True)

    ref_acc, ref_abs = per_class[args.ref]
    lines = [f"# O1 leak anatomy ({args.features} features, seeds {seeds})", ""]
    lines.append("| run | KM All | Old | New | head All | Nov->Kn % | Kn->Nov % | dead novel cols | Novel->Known (KM) % |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for tag, s in summary.items():
        h = s["head"]
        lines.append(f"| {tag} | {s['kmeans']['all']} | {s['kmeans']['old']} | {s['kmeans']['new']} | "
                     f"{h['head_all']:.2f} | {h['nov_to_kn_pct']:.1f} | {h['kn_to_nov_pct']:.1f} | "
                     f"{h['dead_novel_cols']} | {s['novel_pct_to_known_mean']} |")
    for tag, (acc_c, absorb) in per_class.items():
        if tag == args.ref:
            continue
        delta = acc_c - ref_acc
        novel_ids = np.arange(num_known, k)
        worst = novel_ids[np.argsort(delta[num_known:])][:15]
        by_class = {r["novel_class"]: r for r in absorb}
        damaged = [c for c in novel_ids if delta[c] <= -10.0]
        lines += ["", f"## {tag} vs {args.ref}",
                  f"- Novel classes losing >= 10 pp: {len(damaged)} / {len(novel_ids)}; "
                  f"gaining >= 10 pp: {int(np.sum(delta[num_known:] >= 10.0))}",
                  f"- Known classes: mean delta {np.nanmean(delta[:num_known]):+.2f} pp; Novel: {np.nanmean(delta[num_known:]):+.2f} pp"]
        if damaged:
            near = [by_class[c]["absorber_ep0_rank"] for c in damaged if by_class[c]["main_absorber"] >= 0]
            head = [by_class[c]["absorber_is_head_third"] for c in damaged if by_class[c]["main_absorber"] >= 0]
            few_cut = np.quantile(counts[num_known:], 1 / 3)
            lines.append(f"- damaged classes absorbed by an ep0-nearest-3 Known class: "
                         f"{sum(1 for r in near if 0 < r <= 3)}/{len(near)}; by a head-third Known class: {sum(head)}/{len(head)}; "
                         f"damaged classes that are Novel-tail (train count <= {few_cut:.0f}): "
                         f"{sum(1 for c in damaged if counts[c] <= few_cut)}/{len(damaged)}")
        lines.append("")
        lines.append("| novel class | train count | ref acc | run acc | delta | -> Known % | main absorber | absorber count | absorber ep0 rank |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for c in worst:
            r = by_class[int(c)]
            lines.append(f"| {c} | {r['train_count']} | {ref_acc[c]:.1f} | {acc_c[c]:.1f} | {delta[c]:+.1f} | "
                         f"{r['pct_to_known']} | {r['main_absorber']} | {r['absorber_train_count']} | {r['absorber_ep0_rank']} |")
        np.savetxt(args.out / f"per_class_delta_{tag}.csv",
                   np.column_stack([np.arange(k), counts, ref_acc, acc_c, delta]),
                   delimiter=",", header="class,train_count,ref_acc,run_acc,delta", comments="", fmt="%.4f")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
