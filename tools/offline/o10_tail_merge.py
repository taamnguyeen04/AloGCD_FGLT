"""O10 (CPU): replace K-means at INFERENCE with a tail-aware over-cluster-and-merge.

O7-O9 found that the features keep the fragile Novel classes locally separable (10-NN purity 0.87, sibling
AUROC 0.99) and that K-means with k = #classes loses them through its centroid budget (merged pairs free
centroids that split large or diffuse classes). No label-free edit of the features recovered the O8 leverage
on test. O10 asks whether the CLUSTERING step itself, done in a tail-aware way, recovers it. Nothing is
retrained, so a module that passes plugs into any host's features (BaCon, SimGCD, SelEx).

Per run, split and seed:
  1. fine partition  K-means with M = r x #classes on the scored features (r in --ratios)
  2. merge           greedy, two groups at a time, down to exactly #classes groups, by one criterion:
       knn       share of a group's 10-NN edges that land in the other group, max of the two directions.
                 Size-agnostic: a small group merges only if most of ITS OWN neighbours lie elsewhere.
       sep       (1 - cos(centroids)) / (spread_a + spread_b), O7's separation: spread-aware, size-agnostic
       centroid  1 - cos(centroids): size-agnostic but spread-blind (FINCH's last step)
       ward      size-weighted squared distance of the means: size-PENALISING like K-means (ablation)
     anch_*  one anchor group per Known class, built from the labeled TRAIN images (labeled Known images
             are allowed at inference). Anchors never merge with one another; fine clusters may join them.
     free_*  no label at all.
  3. scoring exactly as in O1/O7-O9: joint Hungarian, per-class accuracy.

References on the same split and seed:
  km        K-means, k = #classes, n_init 10: the host's evaluation, the baseline every delta is taken from
  sskm      semi-supervised K-means on labeled train + split (labeled images clamped; Vaze et al. style)
  gmm       diagonal GMM on a 64-d PCA (the GPC family)
  oracle_r  the fine partition merged by ground truth (majority class): the ceiling of ANY merge of it
Retention = (variant - km) / (oracle_r - km), same r; given only when the ceiling gain is >= 0.5.

Pre-registered main variant: anch_knn_r3. Ground truth is used for the oracle and the scoring only.

Example:
  python tools/offline/o10_tail_merge.py --runs S_host_s0 S_host_s1 K_late21 --feats D:/pt_v7/eval9/feats ^
      --split test --o7-summary D:/pt_v7/eval9/o7/test/summary.json --out D:/pt_v7/eval9/o10/test
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from o7_sibling_geometry import budget_events, kmeans_labels, per_class_acc
from o9_labelfree import ss_kmeans
from pt_offline_common import load_npz

CRITERIA = ("knn", "sep", "centroid", "ward")
MAIN = "anch_knn_r3"


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


# ----------------------------------------------------------------- graphs
def knn_graph(xs: np.ndarray, xl: np.ndarray | None = None, k: int = 10, chunk: int = 1024) -> dict:
    """Cosine k-NN, self excluded. 'free': split rows -> split columns. With xl (labeled train): 'all': split
    rows -> split + labeled columns (labeled column j is ns + j), 'lab': labeled rows -> the same columns."""
    xs = np.ascontiguousarray(xs, dtype=np.float32)
    ns = len(xs)
    pool = xs if xl is None else np.ascontiguousarray(np.concatenate([xs, np.asarray(xl, dtype=np.float32)]))
    free = np.empty((ns, k), dtype=np.int64)
    allp = np.empty((ns, k), dtype=np.int64) if xl is not None else None
    for i in range(0, ns, chunk):
        sims = xs[i:i + chunk] @ pool.T
        rows = np.arange(sims.shape[0])
        sims[rows, i + rows] = -np.inf
        free[i:i + chunk] = np.argpartition(-sims[:, :ns], k, axis=1)[:, :k]
        if allp is not None:
            allp[i:i + chunk] = np.argpartition(-sims, k, axis=1)[:, :k]
    lab = None
    if xl is not None:
        nl = len(xl)
        lab = np.empty((nl, k), dtype=np.int64)
        for i in range(0, nl, chunk):
            sims = pool[ns + i:ns + i + chunk] @ pool.T
            rows = np.arange(sims.shape[0])
            sims[rows, ns + i + rows] = -np.inf
            lab[i:i + chunk] = np.argpartition(-sims, k, axis=1)[:, :k]
    return {"free": free, "all": allp, "lab": lab, "k": k, "ns": ns}


# ------------------------------------------------------------------ merge
def merge_to(fine: np.ndarray, xs: np.ndarray, num_groups: int, crit: str, graph: dict | None = None,
             xl: np.ndarray | None = None, yl: np.ndarray | None = None, floor_frac: float = 0.5) -> dict:
    """Greedy merge of the fine clusters of the split rows (labels 0..M-1) down to num_groups groups.

    With xl / yl, one anchor node per labeled class holds that class's labeled train images; two anchors never
    merge. Returns the group of every split row (compact ids), whether that group is an anchor group, and the
    class of that anchor (-1 for free groups)."""
    if crit not in CRITERIA:
        raise ValueError(f"unknown criterion {crit}")
    xs = np.asarray(xs, dtype=np.float64)
    m = int(fine.max()) + 1
    anchored = xl is not None and yl is not None and len(yl) > 0
    a_classes = np.unique(yl) if anchored else np.zeros(0, dtype=np.int64)
    n_nodes = m + len(a_classes)
    cnt = np.zeros(n_nodes)
    tot = np.zeros((n_nodes, xs.shape[1]))
    np.add.at(cnt, fine, 1.0)
    np.add.at(tot, fine, xs)
    lab_node = None
    if anchored:
        a_index = {int(c): m + j for j, c in enumerate(a_classes)}
        lab_node = np.asarray([a_index[int(c)] for c in yl], dtype=np.int64)
        np.add.at(cnt, lab_node, 1.0)
        np.add.at(tot, lab_node, np.asarray(xl, dtype=np.float64))
    is_anchor = np.zeros(n_nodes, dtype=bool)
    is_anchor[m:] = True
    alive = cnt > 0
    allowed = alive[:, None] & alive[None, :] & ~(is_anchor[:, None] & is_anchor[None, :])
    np.fill_diagonal(allowed, False)

    edges = None
    if crit == "knn":
        if graph is None:
            raise ValueError("knn criterion needs the k-NN graph")
        k = graph["k"]
        edges = np.zeros((n_nodes, n_nodes))
        if anchored:
            node_of = np.concatenate([fine, lab_node])
            np.add.at(edges, (np.repeat(fine, k), node_of[graph["all"].ravel()]), 1.0)
            np.add.at(edges, (np.repeat(lab_node, k), node_of[graph["lab"].ravel()]), 1.0)
        else:
            np.add.at(edges, (np.repeat(fine, k), fine[graph["free"].ravel()]), 1.0)
        np.fill_diagonal(edges, 0.0)
    safe = np.maximum(cnt, 1.0)
    mu = _norm(tot)
    cos = mu @ mu.T
    spread = 1.0 - np.linalg.norm(tot, axis=1) / safe
    ok = alive & ~is_anchor & (cnt >= 5)
    floor = floor_frac * float(np.median(spread[ok])) if ok.any() else 1e-3
    mean = tot / safe[:, None]
    sq = np.sum(mean * mean, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * mean @ mean.T

    def scores() -> np.ndarray:
        if crit == "knn":
            aff = edges / (graph["k"] * safe[:, None])
            s = np.maximum(aff, aff.T)
        elif crit == "centroid":
            s = cos
        elif crit == "sep":
            sp = np.maximum(spread, floor)
            s = -(1.0 - cos) / (sp[:, None] + sp[None, :])
        else:
            w = cnt[:, None] * cnt[None, :] / np.maximum(cnt[:, None] + cnt[None, :], 1.0)
            s = -w * d2
        return np.where(allowed, s, -np.inf)

    parent = np.arange(n_nodes)
    groups = int(alive.sum())
    while groups > num_groups:
        s = scores()
        flat = int(np.argmax(s))
        if not np.isfinite(s.flat[flat]):
            break
        a, b = divmod(flat, n_nodes)
        if is_anchor[b] or (not is_anchor[a] and cnt[b] > cnt[a]):
            a, b = b, a  # keep the anchor, else the larger group
        cnt[a] += cnt[b]
        tot[a] += tot[b]
        parent[b] = a
        alive[b] = False
        allowed[b, :] = False
        allowed[:, b] = False
        safe[a] = max(cnt[a], 1.0)
        if edges is not None:
            edges[a, :] += edges[b, :]
            edges[:, a] += edges[:, b]
            edges[a, a] = 0.0
            edges[b, :] = 0.0
            edges[:, b] = 0.0
        mu[a] = _norm(tot[a])
        cos[a, :] = mu @ mu[a]
        cos[:, a] = cos[a, :]
        spread[a] = 1.0 - np.linalg.norm(tot[a]) / safe[a]
        mean[a] = tot[a] / safe[a]
        sq[a] = float(mean[a] @ mean[a])
        d2[a, :] = sq[a] + sq - 2.0 * mean @ mean[a]
        d2[:, a] = d2[a, :]
        groups -= 1

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    roots = np.asarray([root(i) for i in range(n_nodes)])
    r_rows = roots[fine]
    uniq, group = np.unique(r_rows, return_inverse=True)
    anchor_class = np.full(n_nodes, -1, dtype=np.int64)
    if anchored:
        anchor_class[m:] = a_classes
    return {"group": group.astype(np.int64), "in_anchor": is_anchor[r_rows], "anchor_class": anchor_class[r_rows],
            "groups": int(groups)}


# ----------------------------------------------------------------- baselines
def oracle_merge(fine: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Each fine cluster takes the majority ground-truth class of its split images."""
    out = np.empty_like(y)
    for j in np.unique(fine):
        sel = fine == j
        out[sel] = np.bincount(y[sel]).argmax()
    return out


def sskm_labels(xs: np.ndarray, xl: np.ndarray, yl: np.ndarray, num_known: int, num_classes: int, seed: int) -> np.ndarray:
    pool = np.concatenate([xl, xs]).astype(np.float64)
    yp = np.concatenate([yl, np.zeros(len(xs), dtype=np.int64)])
    lab = np.concatenate([np.ones(len(xl), dtype=bool), np.zeros(len(xs), dtype=bool)])
    cent = ss_kmeans(pool, yp, lab, num_known, num_classes, seed=seed)
    return np.argmax(np.asarray(xs, dtype=np.float64) @ cent.T, axis=1)


def gmm_labels(xs: np.ndarray, num_classes: int, seed: int, dim: int = 64) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture

    z = PCA(n_components=min(dim, xs.shape[1], len(xs) - 1), random_state=seed).fit_transform(xs)
    g = GaussianMixture(num_classes, covariance_type="diag", reg_covar=1e-4, max_iter=200, random_state=seed,
                        init_params="kmeans")
    return g.fit_predict(z)


# ----------------------------------------------------------------- scoring
def tiers(counts: np.ndarray, num_known: int) -> dict[str, list[int]]:
    """Bottom / top third of train counts, within Known and within Novel."""
    out = {}
    for name, cls in (("old", np.arange(num_known)), ("new", np.arange(num_known, counts.size))):
        if cls.size == 0:
            continue
        lo, hi = np.quantile(counts[cls], [1 / 3, 2 / 3])
        out[f"{name}_tail"] = [int(c) for c in cls if counts[c] <= lo]
        out[f"{name}_head"] = [int(c) for c in cls if counts[c] >= hi]
    return out


def evaluate(y: np.ndarray, pred: np.ndarray, num_classes: int, num_known: int, fragile: list[int],
             tier: dict[str, list[int]]) -> tuple[dict, np.ndarray]:
    acc = per_class_acc(y, pred, num_classes)
    cnt = np.bincount(y, minlength=num_classes)

    def wmean(cls) -> float:
        cls = [c for c in cls if cnt[c] > 0]
        return float(np.nansum(acc[cls] * cnt[cls]) / cnt[cls].sum()) if cls else float("nan")

    merged, orph = budget_events(y, pred, num_classes)
    res = {"all": wmean(range(num_classes)), "old": wmean(range(num_known)), "new": wmean(range(num_known, num_classes)),
           "fragile_acc": wmean(fragile) if fragile else float("nan"), "orphans": float(len(orph)),
           "merged_groups": float(len(merged)), "groups": float(len(np.unique(pred)))}
    for name, cls in tier.items():
        res[name] = wmean(cls)
    return res, acc


METRICS = ("all", "old", "new", "fragile_acc", "old_tail", "new_tail", "old_head", "new_head", "orphans",
           "merged_groups", "groups", "novel_in_anchor", "known_in_anchor")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="run tags; needs <tag>_<split>.npz, and <tag>_dist.npz "
                                                                 "for the anchored variants and sskm")
    parser.add_argument("--feats", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--o7-summary", type=Path, default=None, help="optional: fragile list for 'fragile_acc'")
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--ratios", default="2,3,5", help="fine clusters per class")
    parser.add_argument("--criteria", default=",".join(CRITERIA))
    parser.add_argument("--knn", type=int, default=10)
    parser.add_argument("--n-init", type=int, default=10, help="km baseline (as O1/O7-O9)")
    parser.add_argument("--n-init-fine", type=int, default=3)
    parser.add_argument("--no-gmm", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ratios = [int(v) for v in args.ratios.split(",") if v.strip()]
    crits = [c.strip() for c in args.criteria.split(",") if c.strip()]
    fragile = []
    if args.o7_summary is not None and args.o7_summary.exists():
        fragile = [int(c) for c in json.loads(args.o7_summary.read_text(encoding="utf-8"))["fragile"]]

    rows, per_class, info = [], [], {}
    for tag in args.runs:
        tg_path, tr_path = args.feats / f"{tag}_{args.split}.npz", args.feats / f"{tag}_dist.npz"
        if not tg_path.exists():
            print(f"[{tag}] skipped: needs {tg_path.name}", flush=True)
            continue
        t0 = time.time()
        target = load_npz(tg_path)
        x, y = target["cl"].astype(np.float32), target["y"].astype(np.int64)
        num_known, C = int(target["num_known"]), int(target["class_counts"].size)
        tier = tiers(np.asarray(target["class_counts"]), num_known)
        xl = yl = None
        if tr_path.exists():
            tr = load_npz(tr_path)
            lab = tr["labeled"].astype(bool)
            if lab.any():
                xl, yl = tr["cl"][lab].astype(np.float32), tr["y"][lab].astype(np.int64)
        else:
            print(f"[{tag}] no {tr_path.name}: anchored variants and sskm skipped", flush=True)
        graph = knn_graph(x, xl, args.knn)
        info[tag] = {"n_split": int(len(y)), "n_labeled_train": int(0 if yl is None else len(yl)), "classes": C,
                     "num_known": num_known, "tiers": {k: len(v) for k, v in tier.items()}}
        acc_keep: dict[str, list[np.ndarray]] = {}

        def record(method: str, seed: int, pred: np.ndarray, extra: dict | None = None) -> None:
            res, acc = evaluate(y, pred, C, num_known, fragile, tier)
            res.update(extra or {})
            rows.append({"run": tag, "method": method, "seed": seed, **{k: round(v, 3) for k, v in res.items()}})
            acc_keep.setdefault(method, []).append(acc)

        for s in seeds:
            record("km", s, kmeans_labels(x, C, s, args.n_init))
            if yl is not None:
                record("sskm", s, sskm_labels(x, xl, yl, num_known, C, s))
            if not args.no_gmm:
                record("gmm", s, gmm_labels(x, C, s))
            for r in ratios:
                fine = np.unique(kmeans_labels(x, r * C, s, args.n_init_fine), return_inverse=True)[1].reshape(-1)
                record(f"oracle_r{r}", s, oracle_merge(fine, y))
                for anch in ([False, True] if yl is not None else [False]):
                    for crit in crits:
                        res = merge_to(fine, x, C, crit, graph, xl if anch else None, yl if anch else None)
                        extra = {}
                        if anch:
                            kn = y < num_known
                            extra = {"novel_in_anchor": 100.0 * float(res["in_anchor"][~kn].mean()) if (~kn).any() else float("nan"),
                                     "known_in_anchor": 100.0 * float(res["in_anchor"][kn].mean()) if kn.any() else float("nan")}
                        record(f"{'anch' if anch else 'free'}_{crit}_r{r}", s, res["group"], extra)
            last = {r_["method"]: r_["all"] for r_ in rows if r_["run"] == tag and r_["seed"] == s}
            show = ["km", "sskm", "gmm", "oracle_r3", MAIN, "free_knn_r3"]
            print(f"[{tag} seed {s}] " + "  ".join(f"{k} {last[k]:.2f}" for k in show if k in last)
                  + f"  ({time.time() - t0:.0f}s)", flush=True)
        main_key = MAIN if MAIN in acc_keep else ("free_knn_r3" if "free_knn_r3" in acc_keep else None)
        if main_key:
            a_km, a_main = np.mean(acc_keep["km"], axis=0), np.mean(acc_keep[main_key], axis=0)
            for c in range(C):
                per_class.append({"run": tag, "class": c, "known": int(c < num_known),
                                  "train_count": int(target["class_counts"][c]), "fragile": int(c in fragile),
                                  "variant": main_key, "acc_km": round(float(a_km[c]), 2),
                                  "acc_variant": round(float(a_main[c]), 2),
                                  "delta": round(float(a_main[c] - a_km[c]), 2)})
        info[tag]["seconds"] = round(time.time() - t0, 1)

    keys = ["run", "method", "seed", *METRICS]
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    if per_class:
        with (args.out / "per_class_main_vs_km.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_class[0].keys()))
            w.writeheader()
            w.writerows(per_class)
    report = summarize(rows, args.split, seeds, ratios, info)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out / "summary.md").write_text(render(report), encoding="utf-8")
    print("\n".join(report["verdict"]), flush=True)


# ----------------------------------------------------------------- summary
def summarize(rows: list[dict], split: str, seeds: list[int], ratios: list[int], info: dict) -> dict:
    runs = list(dict.fromkeys(r["run"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))

    def mean_of(run: str, method: str, key: str) -> float:
        v = [r[key] for r in rows if r["run"] == run and r["method"] == method and r.get(key, "") != ""
             and np.isfinite(r[key])]
        return float(np.mean(v)) if v else float("nan")

    base = {r: {m: {k: round(mean_of(r, m, k), 2) for k in ("all", "old", "new", "fragile_acc", "orphans")}
                for m in ("km", "sskm", "gmm") if np.isfinite(mean_of(r, m, "all"))} for r in runs}
    table, used = {}, {}
    for m in methods:
        if m == "km":
            continue
        t = {}
        used[m] = [r for r in runs if np.isfinite(mean_of(r, m, "all"))]
        if len(used[m]) < len(runs):
            t["runs"] = len(used[m])
        for key in ("all", "old", "new", "fragile_acc", "old_tail", "new_tail", "old_head", "new_head", "orphans"):
            d = [mean_of(r, m, key) - mean_of(r, "km", key) for r in runs]
            d = [v for v in d if np.isfinite(v)]
            if d:
                t[key] = {"mean": round(float(np.mean(d)), 2), "min": round(float(np.min(d)), 2),
                          "max": round(float(np.max(d)), 2)}
        for key in ("novel_in_anchor", "known_in_anchor"):
            v = [mean_of(r, m, key) for r in runs]
            v = [x for x in v if np.isfinite(x)]
            if v:
                t[key] = round(float(np.mean(v)), 1)
        if t:
            table[m] = t
    for m, t in table.items():
        if m.startswith(("anch_", "free_")):
            ref = "oracle_r" + m.rsplit("_r", 1)[1]
            if ref not in table:
                continue
            # the same runs on both sides: anchored variants exist only for runs with a dist file
            gain = float(np.mean([mean_of(r, ref, "all") - mean_of(r, "km", "all") for r in used[m]]))
            if gain >= 0.5:
                t["reference"] = ref
                t["retention"] = round(t["all"]["mean"] / gain, 2)

    verdict = []
    ceil = table.get("oracle_r3")
    if ceil:
        line = f"Ceiling: the r=3 fine partition merged by ground truth gives {ceil['all']['mean']:+.2f} All vs km"
        verdict.append(line + (" (small headroom: < +3)." if ceil["all"]["mean"] < 3.0 else "."))
    main = table.get(MAIN)
    if main:
        ok = main["all"]["mean"] >= 1.5 and main["all"]["min"] >= 0.0 and main["old"]["mean"] >= -0.5
        verdict.append(f"{'PASS' if ok else 'FAIL'} (pre-registered {MAIN}: >= +1.5 All, no run below km, Old >= -0.5): "
                       f"{main['all']['mean']:+.2f} All [{main['all']['min']:+.2f}, {main['all']['max']:+.2f}], "
                       f"Old {main['old']['mean']:+.2f}, New {main['new']['mean']:+.2f}"
                       + (f", retention {main['retention']:.0%}" if "retention" in main else ""))
    cands = [m for m in table if m.startswith(("anch_", "free_"))]
    if cands:
        best = max(cands, key=lambda m: table[m]["all"]["mean"])
        b = table[best]
        verdict.append(f"Best merge variant (chosen after the fact, confirm before using): {best} "
                       f"{b['all']['mean']:+.2f} All [{b['all']['min']:+.2f}, {b['all']['max']:+.2f}], "
                       f"Old {b['old']['mean']:+.2f}, New {b['new']['mean']:+.2f}")
    for a, b_, what in (("anch_knn_r3", "anch_ward_r3", "size-agnostic vs size-penalising merge"),
                        ("anch_sep_r3", "anch_centroid_r3", "spread-aware vs spread-blind merge"),
                        ("anch_knn_r3", "free_knn_r3", "labeled-Known anchors vs none"),
                        (MAIN, "sskm", "main vs SS-K-means"), ("gmm", "sskm", "GMM vs SS-K-means")):
        if a in table and b_ in table:
            verdict.append(f"{what}: {a} {table[a]['all']['mean']:+.2f} vs {b_} {table[b_]['all']['mean']:+.2f} All")
    return {"split": split, "runs": runs, "seeds": seeds, "ratios": ratios, "main": MAIN, "base": base,
            "deltas_vs_km": table, "verdict": verdict, "info": info}


def _cell(t: dict, key: str) -> str:
    v = t.get(key)
    return f"{v['mean']:+.2f}" if isinstance(v, dict) else "-"


def render(rep: dict) -> str:
    table = rep["deltas_vs_km"]
    order = sorted(table, key=lambda m: (not m.startswith("oracle_"), m not in ("sskm", "gmm"), -table[m]["all"]["mean"]))
    L = [f"# O10 tail-aware over-cluster and merge vs K-means ({rep['split']}; {len(rep['runs'])} runs x seeds {rep['seeds']})",
         "", "## Verdict", ""] + [f"- {v}" for v in rep["verdict"]] + [
         "", "## Deltas vs km (k = #classes, n_init 10), mean over runs [min, max]", "",
         "retention = delta / delta of the GT merge of the same fine partition; tail / head = bottom / top third "
         "of train counts; 'Novel in anchor' = share of Novel images put in a Known anchor group (leak).", "",
         "| method | dAll | dOld | dNew | d fragile | d Old tail | d New tail | d New head | d orphans | retention | Novel in anchor | Known in anchor |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in order:
        t = table[m]
        ret = f"{t['retention']:.0%}" if "retention" in t else "-"
        name = m + (f" ({t['runs']} runs)" if "runs" in t else "")
        L.append(f"| {name} | {t['all']['mean']:+.2f} [{t['all']['min']:+.2f}, {t['all']['max']:+.2f}] | {_cell(t, 'old')} | "
                 f"{_cell(t, 'new')} | {_cell(t, 'fragile_acc')} | {_cell(t, 'old_tail')} | {_cell(t, 'new_tail')} | "
                 f"{_cell(t, 'new_head')} | {_cell(t, 'orphans')} | {ret} | {t.get('novel_in_anchor', '-')} | "
                 f"{t.get('known_in_anchor', '-')} |")
    L += ["", "## Baselines (absolute, mean over seeds)", "", "| run | method | All | Old | New | fragile | orphans |",
          "|---|---|---|---|---|---|---|"]
    for r, b in rep["base"].items():
        for m, v in b.items():
            L.append(f"| {r} | {m} | {v['all']:.2f} | {v['old']:.2f} | {v['new']:.2f} | {v['fragile_acc']} | {v['orphans']:.1f} |")
    L += ["", "## Runs", "", "| run | split images | labeled train images | classes (Known) | seconds |", "|---|---|---|---|---|"]
    for r, i in rep["info"].items():
        L.append(f"| {r} | {i['n_split']} | {i['n_labeled_train']} | {i['classes']} ({i['num_known']}) | {i.get('seconds', '-')} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
