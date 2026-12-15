"""O2 (CPU): audit BaCon's distribution prior and the classifier->contrastive coupling.

Uses the 'dist' npz (every train image: logits, y, labeled) of one or more runs.

Part A - the prior BaCon regularises towards (re-computed with the repo's own
estimator, so it is the exact formula the run used):
  * estimate_class_frequencies_parametric at T = 1.0 (what the code does on
    cosine logits in [-1, 1]) and at T = 0.1 (the student temperature);
  * Known override = labeled counts (what the code does) vs true counts;
  * novel profile flatness (max/min) vs the TRUE novel profile;
  * Known share of the prior target f^1.1 vs the Known share of a training
    batch (50 % labeled + 50 % unlabeled sampler) and of D_U;
  * two oracles kept apart: prior_truth = DATASET counts, prior_sampling =
    the BATCH composition the regulariser actually averages over.

Part B - SoftCon composition: simulate training batches with the 50/50
sampler, compute SoftCon's soft targets (softmax(logits/0.1 - 0.5 log p)),
its frequency-based Binomial keep rates and the soft positive mask, then split
the positive mass by ground truth: same class / Novel image <-> Known class /
Known image <-> Novel class / other. This is the channel through which the
classification head moves the CONTRASTIVE features (the ones K-means reads).

Ground truth is used for diagnosis only.

Example:
  python tools/offline/o2_prior_audit.py --runs host=D:/pt_v7/feats/host_dist.npz p0=D:/pt_v7/feats/p0_dist.npz --out D:/pt_v7/o2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pt_offline_common import load_npz


def repo_estimate(logits, y, labeled, num_classes, num_known, temperature):
    from prototail_gcd.baselines.bacon.losses import estimate_class_frequencies_parametric

    raw = estimate_class_frequencies_parametric(logits, y, labeled, num_classes=num_classes,
                                                num_known_classes=num_known, soft_temperature=temperature)
    known_bincount = np.bincount(y[labeled & (y < num_known)], minlength=num_known)[:num_known]
    out = raw.copy()
    out[:num_known] = known_bincount
    return out


def profile(freq: np.ndarray, num_known: int, power: float = 1.1) -> dict[str, float]:
    f = np.asarray(freq, dtype=np.float64).clip(1e-12)
    t = f ** power
    t = t / t.sum()
    nov = np.sort(f[num_known:])[::-1]
    kn = f[:num_known]
    return {
        "known_share_of_target_pct": round(100.0 * float(t[:num_known].sum()), 2),
        "novel_max_over_min": round(float(nov[0] / nov[-1]), 3),
        "known_max_over_min": round(float(kn.max() / kn.min()), 3),
        "novel_median": round(float(np.median(nov)), 1),
        "known_total": round(float(kn.sum()), 1),
        "novel_total": round(float(nov.sum()), 1),
    }


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softcon_composition(logits, y, labeled, prior, num_known, *, batches=200, batch_size=128,
                        temperature=0.1, strength=0.5, known_power=0.8, novel_power=0.5, seed=0):
    rng = np.random.default_rng(seed)
    p = prior / prior.sum()
    adj = np.log(p ** strength + 1e-12)
    probs_all = softmax(logits / temperature - adj[None, :])
    lab_idx, unl_idx = np.flatnonzero(labeled), np.flatnonzero(~labeled)
    ratio = prior.min() / prior.clip(1e-12)
    acc = {"same_class": 0.0, "novel_known_pairs": 0.0, "other_wrong": 0.0}
    sel_stats = {"selected_unl_novel": 0, "selected_unl_known": 0, "unl_novel_in_batch": 0, "unl_known_in_batch": 0}
    for _ in range(batches):
        bl = rng.choice(lab_idx, batch_size // 2, replace=True)
        bu = rng.choice(unl_idx, batch_size - batch_size // 2, replace=True)
        pu = probs_all[bu]
        conf, pred = pu.max(axis=1), pu.argmax(axis=1)
        rates = ratio ** novel_power
        known_in_batch = np.unique(y[bl])
        rates = rates.copy()
        rates[known_in_batch] = (ratio ** known_power)[known_in_batch]
        keep = []
        for c in np.unique(pred):
            pos = np.flatnonzero(pred == c)
            n_keep = min(rng.binomial(pos.size, min(1.0, max(0.0, rates[c]))), pos.size)
            if n_keep:
                keep.extend(pos[np.argsort(-conf[pos])[:n_keep]].tolist())
        keep = np.asarray(keep, dtype=np.int64)
        members = np.concatenate([bl, bu[keep]]) if keep.size else bl
        P = np.concatenate([probs_all[bl], pu[keep]]) if keep.size else probs_all[bl]
        M = P @ P.T
        np.fill_diagonal(M, 0.0)
        g = y[members]
        is_lab = np.zeros(members.size, dtype=bool)
        is_lab[: bl.size] = True
        same = g[:, None] == g[None, :]
        nov_img = g >= num_known
        total = M.sum()
        if total <= 0:
            continue
        acc["same_class"] += M[same].sum() / total
        # a Novel image linked to a Known image (labeled or not): the pull that merges Novel into Known
        cross_nk = nov_img[:, None] != nov_img[None, :]
        acc["novel_known_pairs"] += M[cross_nk].sum() / total
        acc["other_wrong"] += M[~same & ~cross_nk].sum() / total
        sel_stats["selected_unl_novel"] += int(np.sum(y[bu[keep]] >= num_known)) if keep.size else 0
        sel_stats["selected_unl_known"] += int(np.sum(y[bu[keep]] < num_known)) if keep.size else 0
        sel_stats["unl_novel_in_batch"] += int(np.sum(y[bu] >= num_known))
        sel_stats["unl_known_in_batch"] += int(np.sum(y[bu] < num_known))
    out = {k: round(100.0 * v / batches, 2) for k, v in acc.items()}
    out["keep_rate_unl_novel_pct"] = round(100.0 * sel_stats["selected_unl_novel"] / max(1, sel_stats["unl_novel_in_batch"]), 2)
    out["keep_rate_unl_known_pct"] = round(100.0 * sel_stats["selected_unl_known"] / max(1, sel_stats["unl_known_in_batch"]), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="tag=path_to_dist.npz")
    parser.add_argument("--power", type=float, default=1.1)
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    report = {}
    lines = ["# O2 prior / SoftCon audit", ""]
    for item in args.runs:
        tag, path = item.split("=", 1)
        d = load_npz(Path(path))
        logits, y = d["logits"].astype(np.float64), d["y"].astype(np.int64).copy()
        labeled = d["labeled"].astype(bool)
        if np.any(y[~labeled] < 0):
            dist_path = Path(path)
            du_path = dist_path.with_name(dist_path.name.replace("_dist.npz", "_du.npz"))
            if not du_path.is_file():
                raise SystemExit(
                    f"{tag}: unlabeled targets in {dist_path.name} are masked (-1) and sibling {du_path.name} was not found"
                )
            du = load_npz(du_path)
            sid_to_y = dict(zip(du["sid"].astype(np.int64).tolist(), du["y"].astype(np.int64).tolist()))
            unl_idx = np.flatnonzero(~labeled)
            for idx in unl_idx:
                sid = int(d["sid"][idx])
                if sid not in sid_to_y:
                    raise SystemExit(f"{tag}: sid {sid} missing in {du_path.name}")
                y[idx] = sid_to_y[sid]
        num_known = int(d["num_known"])
        num_classes = logits.shape[1]
        counts = d["class_counts"].astype(np.float64)
        if labeled.sum() == 0:
            raise SystemExit(f"{tag}: no labeled images in this npz - use the 'dist' split")
        est_t1 = repo_estimate(logits, y, labeled, num_classes, num_known, 1.0)
        est_t01 = repo_estimate(logits, y, labeled, num_classes, num_known, 0.1)
        truth = np.concatenate([counts[:num_known], np.sort(counts[num_known:])[::-1]])
        from prototail_gcd.v7_diag import sampling_prior

        sampling = sampling_prior(y, labeled, num_classes, num_known, power=args.power).numpy().astype(np.float64)
        unl = ~labeled
        batch_known_share = 50.0 + 50.0 * float(np.mean(y[unl] < num_known))
        du_known_share = 100.0 * float(np.mean(y[unl] < num_known))
        marg = softmax(logits / 0.1)
        model_known_mass = 0.5 * marg[labeled][:, :num_known].sum(axis=1).mean() + \
            0.5 * marg[unl][:, :num_known].sum(axis=1).mean()
        entry = {
            "prior_code_T1": profile(est_t1, num_known, args.power),
            "prior_T0.1": profile(est_t01, num_known, args.power),
            "prior_truth": profile(truth, num_known, args.power),
            "prior_sampling": profile(sampling, num_known, args.power),
            "batch_known_share_pct": round(batch_known_share, 2),
            "du_known_share_pct": round(du_known_share, 2),
            "model_known_mass_on_batch_pct": round(100.0 * float(model_known_mass), 2),
            "softcon_code_prior": softcon_composition(logits, y, labeled, est_t1, num_known, batches=args.batches),
            "softcon_true_prior": softcon_composition(logits, y, labeled, truth, num_known, batches=args.batches),
            "softcon_sampling_prior": softcon_composition(logits, y, labeled, sampling, num_known, batches=args.batches),
        }
        if "estimated_frequencies" in d:
            entry["prior_used_in_run(snapshot)"] = profile(d["estimated_frequencies"], num_known, args.power)
        report[tag] = entry
        np.savetxt(args.out / f"priors_{tag}.csv", np.column_stack([np.arange(num_classes), est_t1, est_t01, truth]),
                   delimiter=",", header="class,code_T1,T0.1,truth_sorted_novel", comments="", fmt="%.3f")
        lines += [f"## {tag}",
                  f"- batch Known share (sampler) {entry['batch_known_share_pct']}% | D_U Known share {entry['du_known_share_pct']}% | "
                  f"model's predicted Known mass on a batch {entry['model_known_mass_on_batch_pct']}%",
                  "",
                  "| prior | Known share of target | Novel max/min | Known max/min | Novel median | Known total | Novel total |",
                  "|---|---|---|---|---|---|---|"]
        for name in ("prior_code_T1", "prior_T0.1", "prior_truth", "prior_sampling") + (("prior_used_in_run(snapshot)",) if "prior_used_in_run(snapshot)" in entry else ()):
            pr = entry[name]
            lines.append(f"| {name} | {pr['known_share_of_target_pct']}% | {pr['novel_max_over_min']} | {pr['known_max_over_min']} | "
                         f"{pr['novel_median']} | {pr['known_total']} | {pr['novel_total']} |")
        lines += ["", "| SoftCon positive mass | same class % | Novel<->Known % | other wrong % | keep rate unl-Novel % | keep rate unl-Known % |",
                  "|---|---|---|---|---|---|"]
        for name in ("softcon_code_prior", "softcon_true_prior", "softcon_sampling_prior"):
            sc = entry[name]
            lines.append(f"| {name} | {sc['same_class']} | {sc['novel_known_pairs']} | {sc['other_wrong']} | "
                         f"{sc['keep_rate_unl_novel_pct']} | {sc['keep_rate_unl_known_pct']} |")
        lines.append("")
        print(f"[{tag}] done", flush=True)
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
