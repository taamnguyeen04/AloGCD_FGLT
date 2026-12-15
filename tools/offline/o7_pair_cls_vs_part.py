"""O7 addendum (CPU, ~10s): Pairwise Known-Novel separability on CLS vs Part vs Concat
for the EXACT SAME images of each (novel, ep0-sibling Known) pair.

For every Novel class n and its ep0-nearest Known sibling k, restricts to the
exact same image subset {i : y_i in {n, k}} and compares `cl`, `part_pooled`,
and `concat` on:
  - loo_bal_acc : exact Leave-One-Out nearest-centroid balanced accuracy (0..100%)
  - lin_auroc   : 5-fold stratified cosine-margin / linear-difference AUROC (0..1)
  - pair_knn10  : pairwise 10-NN accuracy within {n, k} (0..100%)
  - sep         : centroid distance d / (spread_n + spread_k)
  - ov_nk       : share of n's images nearer to centroid_k than centroid_n
  - rescue_pct  : among Novel images misassigned to sibling k by CLS (LOO),
                  the % correctly assigned to n by Part (complementary signal)
  - hurt_pct    : among Novel images correctly assigned to n by CLS (LOO),
                  the % misassigned to k by Part

Writes per-pair tables (`pair_cls_vs_part.csv`, `pair_cls_vs_part.json`,
`pair_cls_vs_part_summary.md`) into `--out`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from o1_leak_anatomy import _features, class_means
from pt_offline_common import load_npz


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def _loo_nearest_centroid(xn: np.ndarray, xk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean correctness arrays (correct_n, correct_k) under exact LOO nearest centroid."""
    nn, nk = len(xn), len(xk)
    if nn < 2 or nk < 2:
        return np.zeros(nn, dtype=bool), np.zeros(nk, dtype=bool)
    sum_n = xn.sum(axis=0)
    sum_k = xk.sum(axis=0)
    mu_n_full = sum_n / max(float(np.linalg.norm(sum_n)), 1e-12)
    mu_k_full = sum_k / max(float(np.linalg.norm(sum_k)), 1e-12)

    # LOO centroids for each sample in n
    loo_n = sum_n[None, :] - xn
    loo_n = loo_n / np.clip(np.linalg.norm(loo_n, axis=1, keepdims=True), 1e-12, None)
    sim_nn = np.sum(xn * loo_n, axis=1)
    sim_nk = xn @ mu_k_full
    correct_n = sim_nn > sim_nk

    # LOO centroids for each sample in k
    loo_k = sum_k[None, :] - xk
    loo_k = loo_k / np.clip(np.linalg.norm(loo_k, axis=1, keepdims=True), 1e-12, None)
    sim_kk = np.sum(xk * loo_k, axis=1)
    sim_kn = xk @ mu_n_full
    correct_k = sim_kk > sim_kn
    return correct_n, correct_k


def _cv_centroid_auroc(xn: np.ndarray, xk: np.ndarray, seed: int = 0) -> float:
    """5-fold stratified CV AUROC of the cosine centroid-difference score s(x) = x.(mu_n - mu_k)."""
    nn, nk = len(xn), len(xk)
    n_splits = min(5, nn, nk)
    if n_splits < 2:
        return float("nan")
    X = np.concatenate([xn, xk], axis=0)
    y = np.concatenate([np.ones(nn, dtype=np.int64), np.zeros(nk, dtype=np.int64)])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = np.empty(len(y), dtype=np.float64)
    for tr, te in skf.split(X, y):
        tr_n = X[tr][y[tr] == 1]
        tr_k = X[tr][y[tr] == 0]
        mu_n = tr_n.mean(axis=0)
        mu_n /= max(float(np.linalg.norm(mu_n)), 1e-12)
        mu_k = tr_k.mean(axis=0)
        mu_k /= max(float(np.linalg.norm(mu_k)), 1e-12)
        scores[te] = X[te] @ (mu_n - mu_k)
    return float(roc_auc_score(y, scores))


def _pairwise_knn_acc(xn: np.ndarray, xk: np.ndarray, k_nn: int = 10) -> float:
    """Pairwise k-NN balanced accuracy within the exact two-class subset {n, k}."""
    nn, nk = len(xn), len(xk)
    if nn + nk <= 2:
        return float("nan")
    X = np.concatenate([xn, xk], axis=0)
    y = np.concatenate([np.ones(nn, dtype=np.int64), np.zeros(nk, dtype=np.int64)])
    k_eff = min(k_nn, len(y) - 1)
    sims = X @ X.T
    np.fill_diagonal(sims, -np.inf)
    idx = np.argpartition(-sims, k_eff, axis=1)[:, :k_eff]
    votes = y[idx].mean(axis=1)
    pred = (votes >= 0.5).astype(np.int64)
    acc_n = float(np.mean(pred[:nn] == 1))
    acc_k = float(np.mean(pred[nn:] == 0))
    return 100.0 * 0.5 * (acc_n + acc_k)


def _pair_stats(xn: np.ndarray, xk: np.ndarray, k_nn: int = 10) -> dict[str, float]:
    mu_n = xn.mean(axis=0)
    mu_n /= max(float(np.linalg.norm(mu_n)), 1e-12)
    mu_k = xk.mean(axis=0)
    mu_k /= max(float(np.linalg.norm(mu_k)), 1e-12)
    d = 1.0 - float(mu_n @ mu_k)
    sp_n = 1.0 - float(np.mean(xn @ mu_n))
    sp_k = 1.0 - float(np.mean(xk @ mu_k))
    sep = d / max(sp_n + sp_k, 1e-12)
    ov_nk = float(np.mean(xn @ mu_k > xn @ mu_n))
    cn, ck = _loo_nearest_centroid(xn, xk)
    loo_bal = 100.0 * 0.5 * (float(cn.mean()) + float(ck.mean()))
    loo_n = 100.0 * float(cn.mean())
    auroc = _cv_centroid_auroc(xn, xk)
    pknn = _pairwise_knn_acc(xn, xk, k_nn=k_nn)
    return {
        "d": d, "sep": sep, "ov_nk": ov_nk,
        "loo_bal": loo_bal, "loo_n": loo_n,
        "auroc": auroc, "pknn": pknn,
        "_cn": cn,
    }


def _fmt(v: float, nd: int = 2) -> str:
    return "nan" if not np.isfinite(v) else f"{v:.{nd}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="tag=path.npz (same split)")
    parser.add_argument("--ep0", type=Path, required=True)
    parser.add_argument("--o7-summary", type=Path, default=None, help="Optional o7 summary.json to mark fragile classes")
    parser.add_argument("--knn", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    e0 = load_npz(args.ep0)
    y = e0["y"].astype(np.int64)
    num_known = int(e0["num_known"])
    counts = e0["class_counts"].astype(np.int64)
    C = counts.size
    novel = list(range(num_known, C))

    mu0 = class_means(e0["cl"], y, C)
    sims0 = mu0[num_known:] @ mu0[:num_known].T
    sib = {n: int(np.argmax(sims0[n - num_known])) for n in novel}

    fragile_set: set[int] = set()
    if args.o7_summary is not None and args.o7_summary.is_file():
        s = json.loads(args.o7_summary.read_text(encoding="utf-8"))
        fragile_set = {int(c) for c in s.get("fragile", [])}

    rows = []
    part_runs = []
    for item in args.runs:
        tag, path = item.split("=", 1)
        d = load_npz(Path(path))
        if not np.array_equal(d["sid"], e0["sid"]) or not np.array_equal(d["y"], y):
            raise SystemExit(f"{tag}: not the same images/order as ep0")
        if "part_pooled" not in d:
            continue
        part_runs.append(tag)
        x_cl = _normalize(d["cl"])
        x_pt = _normalize(d["part_pooled"])
        x_cc = _normalize(_features(d, "concat"))
        for n in novel:
            k = sib[n]
            sel_n = y == n
            sel_k = y == k
            if sel_n.sum() < 2 or sel_k.sum() < 2:
                continue
            sc = _pair_stats(x_cl[sel_n], x_cl[sel_k], k_nn=args.knn)
            sp = _pair_stats(x_pt[sel_n], x_pt[sel_k], k_nn=args.knn)
            sk = _pair_stats(x_cc[sel_n], x_cc[sel_k], k_nn=args.knn)
            cn_cl, cn_pt = sc["_cn"], sp["_cn"]
            cls_wrong = ~cn_cl
            cls_right = cn_cl
            rescue = 100.0 * float(cn_pt[cls_wrong].mean()) if cls_wrong.any() else float("nan")
            hurt = 100.0 * float((~cn_pt[cls_right]).mean()) if cls_right.any() else float("nan")
            rows.append({
                "run": tag, "novel": n, "sibling": k,
                "train_n": int(counts[n]), "train_k": int(counts[k]),
                "fragile": int(n in fragile_set),
                "n_eval_n": int(sel_n.sum()), "n_eval_k": int(sel_k.sum()),
                "auroc_cl": sc["auroc"], "auroc_part": sp["auroc"], "auroc_concat": sk["auroc"],
                "d_auroc_part": sp["auroc"] - sc["auroc"],
                "d_auroc_concat": sk["auroc"] - sc["auroc"],
                "loo_bal_cl": sc["loo_bal"], "loo_bal_part": sp["loo_bal"], "loo_bal_concat": sk["loo_bal"],
                "d_loo_bal_part": sp["loo_bal"] - sc["loo_bal"],
                "d_loo_bal_concat": sk["loo_bal"] - sc["loo_bal"],
                "pknn_cl": sc["pknn"], "pknn_part": sp["pknn"], "pknn_concat": sk["pknn"],
                "sep_cl": sc["sep"], "sep_part": sp["sep"], "sep_concat": sk["sep"],
                "ov_nk_cl": sc["ov_nk"], "ov_nk_part": sp["ov_nk"], "ov_nk_concat": sk["ov_nk"],
                "rescue_pct": rescue, "hurt_pct": hurt,
            })

    if not rows:
        raise SystemExit("No runs with part_pooled features found")

    fieldnames = list(rows[0].keys())
    with (args.out / "pair_cls_vs_part.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()})

    # Aggregate per (novel, sibling) across runs with part features
    by_pair = {}
    for n in novel:
        pr = [r for r in rows if r["novel"] == n]
        if not pr:
            continue
        def _m(key):
            vals = [r[key] for r in pr if np.isfinite(r[key])]
            return float(np.mean(vals)) if vals else float("nan")
        by_pair[n] = {
            "novel": n, "sibling": sib[n], "train_n": int(counts[n]), "train_k": int(counts[sib[n]]),
            "fragile": int(n in fragile_set), "n_runs": len(pr),
            "auroc_cl": _m("auroc_cl"), "auroc_part": _m("auroc_part"), "auroc_concat": _m("auroc_concat"),
            "d_auroc_part": _m("d_auroc_part"), "d_auroc_concat": _m("d_auroc_concat"),
            "loo_bal_cl": _m("loo_bal_cl"), "loo_bal_part": _m("loo_bal_part"), "loo_bal_concat": _m("loo_bal_concat"),
            "d_loo_bal_part": _m("d_loo_bal_part"), "d_loo_bal_concat": _m("d_loo_bal_concat"),
            "pknn_cl": _m("pknn_cl"), "pknn_part": _m("pknn_part"), "pknn_concat": _m("pknn_concat"),
            "ov_nk_cl": _m("ov_nk_cl"), "ov_nk_part": _m("ov_nk_part"),
            "sep_cl": _m("sep_cl"), "sep_part": _m("sep_part"),
            "rescue_pct": _m("rescue_pct"), "hurt_pct": _m("hurt_pct"),
            "part_wins_auroc": sum(1 for r in pr if r["auroc_part"] > r["auroc_cl"]),
            "concat_wins_auroc": sum(1 for r in pr if r["auroc_concat"] > r["auroc_cl"]),
        }

    def _agg(pair_list: list[dict]) -> dict[str, float]:
        if not pair_list:
            return {}
        out = {}
        for k in ("auroc_cl", "auroc_part", "auroc_concat", "d_auroc_part", "d_auroc_concat",
                  "loo_bal_cl", "loo_bal_part", "loo_bal_concat", "d_loo_bal_part", "d_loo_bal_concat",
                  "pknn_cl", "pknn_part", "pknn_concat", "ov_nk_cl", "ov_nk_part", "sep_cl", "sep_part",
                  "rescue_pct", "hurt_pct"):
            vals = [p[k] for p in pair_list if np.isfinite(p[k])]
            out[k] = round(float(np.mean(vals)), 4) if vals else float("nan")
        out["pairs_part_beats_cls_auroc"] = sum(1 for p in pair_list if p["d_auroc_part"] > 0)
        out["pairs_concat_beats_cls_auroc"] = sum(1 for p in pair_list if p["d_auroc_concat"] > 0)
        out["pairs_part_beats_cls_loo"] = sum(1 for p in pair_list if p["d_loo_bal_part"] > 0)
        out["pairs_concat_beats_cls_loo"] = sum(1 for p in pair_list if p["d_loo_bal_concat"] > 0)
        out["n_pairs"] = len(pair_list)
        return out

    all_pairs = list(by_pair.values())
    frag_pairs = [p for p in all_pairs if p["fragile"]]
    core8 = {60, 90, 83, 59, 70, 64, 57, 88}
    core8_pairs = [p for p in all_pairs if p["novel"] in core8]

    summary = {
        "runs_with_part": part_runs,
        "all_50_pairs": _agg(all_pairs),
        "fragile_pairs": _agg(frag_pairs),
        "core8_pairs": _agg(core8_pairs),
        "per_pair": sorted(all_pairs, key=lambda p: (p["auroc_cl"])),
    }
    (args.out / "pair_cls_vs_part.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    L = [f"# O7 Pairwise Known-Novel Separability: CLS vs Part vs Concat (same images, {len(part_runs)} runs with part)", ""]
    L.append(f"Runs included: {', '.join(part_runs)}")
    L.append("")
    L += ["## Summary across pair subsets", "",
          "| subset | n_pairs | AUROC CLS | AUROC Part | AUROC Concat | LOO BalAcc CLS | LOO BalAcc Part | LOO BalAcc Concat | pKNN10 CLS | pKNN10 Part | ov_nk CLS | ov_nk Part | Rescue % | Hurt % | Part>CLS (AUROC) | Concat>CLS (AUROC) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, agg in (("All 50 pairs", summary["all_50_pairs"]),
                       (f"Fragile ({len(frag_pairs)})", summary["fragile_pairs"]),
                       ("Core-8 (test+DU)", summary["core8_pairs"])):
        if not agg:
            continue
        L.append(
            f"| {label} | {agg['n_pairs']} | {_fmt(agg['auroc_cl'], 4)} | {_fmt(agg['auroc_part'], 4)} | {_fmt(agg['auroc_concat'], 4)} | "
            f"{_fmt(agg['loo_bal_cl'], 2)} | {_fmt(agg['loo_bal_part'], 2)} | {_fmt(agg['loo_bal_concat'], 2)} | "
            f"{_fmt(agg['pknn_cl'], 2)} | {_fmt(agg['pknn_part'], 2)} | "
            f"{_fmt(agg['ov_nk_cl'], 3)} | {_fmt(agg['ov_nk_part'], 3)} | "
            f"{_fmt(agg['rescue_pct'], 1)} | {_fmt(agg['hurt_pct'], 1)} | "
            f"{agg['pairs_part_beats_cls_auroc']}/{agg['n_pairs']} | {agg['pairs_concat_beats_cls_auroc']}/{agg['n_pairs']} |"
        )

    L += ["", "## Hardest 20 Known-Novel sibling pairs (sorted by CLS AUROC ascending)", "",
          "| novel | sib | train_n | fragile | AUROC CLS | AUROC Part | ΔPart | AUROC Concat | LOO CLS | LOO Part | LOO Concat | ov_nk CLS | ov_nk Part | Rescue % | Hurt % |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in summary["per_pair"][:20]:
        L.append(
            f"| {p['novel']} | {p['sibling']} | {p['train_n']} | {p['fragile']} | "
            f"{_fmt(p['auroc_cl'], 4)} | {_fmt(p['auroc_part'], 4)} | {p['d_auroc_part']:+.4f} | {_fmt(p['auroc_concat'], 4)} | "
            f"{_fmt(p['loo_bal_cl'], 1)} | {_fmt(p['loo_bal_part'], 1)} | {_fmt(p['loo_bal_concat'], 1)} | "
            f"{_fmt(p['ov_nk_cl'], 3)} | {_fmt(p['ov_nk_part'], 3)} | "
            f"{_fmt(p['rescue_pct'], 1)} | {_fmt(p['hurt_pct'], 1)} |"
        )

    (args.out / "pair_cls_vs_part_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:15]))


if __name__ == "__main__":
    main()
