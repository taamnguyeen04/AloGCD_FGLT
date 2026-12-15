"""v7 offline driver (tools/offline/run_v7_eval.py) and O6 consistency."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OFF = ROOT / "tools" / "offline"
if str(OFF) not in sys.path:
    sys.path.insert(0, str(OFF))

import run_v7_eval as drv  # noqa: E402


def _manifest(tmp: Path) -> dict:
    m = json.loads((OFF / "manifest_v7.json").read_text(encoding="utf-8"))
    for key in m["ckpt_dirs"]:
        (tmp / key).mkdir(parents=True, exist_ok=True)
        m["ckpt_dirs"][key] = str(tmp / key)
    m["out_root"] = str(tmp / "out")
    m["data_root"] = str(tmp / "data")
    m["splits_root"] = str(tmp / "splits")
    return m


def test_manifest_dry_run_lists_every_step(tmp_path, capsys):
    m = _manifest(tmp_path)
    d = drv.Driver(m, dry_run=True, force=False, attention=False)
    for step in drv.STEPS:
        getattr(d, step)()
    out = capsys.readouterr().out
    assert out.count("o0_extract.py") >= 15  # every final + needed snapshots + ep0
    assert "--pretrained" in out and "o1_leak_anatomy.py" in out and "o5_trajectory.py" in out
    assert "o6_consistency.py" in out and "o4_part_ceiling.py" in out
    # snapshot tags follow o5's naming; only snapshots a later step reads are extracted
    assert "K_late21_ep006" in out and "K_dlogit_ep050" in out and "S_host_s0_ep006" in out
    assert "K_late21_ep021" not in out and "S_host_s0_ep050" not in out
    # o3 tags match the npz names so CKA finds them
    assert "K_xce_ep006=" in out and "--npz-dir" in out


def test_final_falls_back_and_scope_limits_o0(tmp_path):
    m = _manifest(tmp_path)
    sv7 = Path(m["ckpt_dirs"]["server_v7"])
    (sv7 / "pt_m2_snap_pr_in100_s0_v7.pt").write_bytes(b"x")          # no snap_ep100: run stopped early
    (sv7 / "pt_m2_snap_pr_in100_s0_v7.snap_ep006.pt").write_bytes(b"x")
    d = drv.Driver(m, dry_run=False, force=False, attention=False, o0_scope="finals")
    assert d.path("S_host_s0").name == "pt_m2_snap_pr_in100_s0_v7.pt"
    calls = []
    d.run = lambda step, name, cmd, env_src=None: calls.append(name) or True
    d.o0()
    assert "S_host_s0" in calls and "ep0" in calls and not any("_ep0" in c for c in calls)
    d2 = drv.Driver(m, dry_run=False, force=False, attention=False, o0_scope="snapshots")
    calls.clear()
    d2.run = lambda step, name, cmd, env_src=None: calls.append(name) or True
    d2.o0()
    assert calls == ["S_host_s0_ep006"]


def test_missing_files_are_skipped_not_fatal(tmp_path):
    m = _manifest(tmp_path)
    # only two server finals exist
    for name in ("pt_m2_pr_in100_s1_v7.pt", "pt_m2_p0_dlogit_pr_in100_s1_v7.snap_ep100.pt"):
        (Path(m["ckpt_dirs"]["server_v7"]) / name).write_bytes(b"x")
    d = drv.Driver(m, dry_run=False, force=False, attention=False)
    calls = []
    d.run = lambda step, name, cmd, env_src=None: calls.append((step, name)) or True
    d.o0()
    names = [n for s, n in calls if s == "o0"]
    assert "S_host_s1" in names and "S_dlogit_s1" in names
    assert "K_dlogit" not in names
    assert d.status["steps"]["o0"]["K_dlogit"].startswith("skipped")
    assert any("pt_m2_p0_dlogit_pr_in100_s0_v7" in f for f in d.status["missing_files"])
    assert any(f.endswith("(optional)") for f in d.status["missing_files"])


def test_o1_group_needs_its_ref(tmp_path):
    m = _manifest(tmp_path)
    d = drv.Driver(m, dry_run=False, force=False, attention=False)
    feats = Path(m["out_root"]) / "feats"
    for tag in ("S_host_s1", "S_dlogit_s1", "ep0"):
        np.savez(feats / f"{tag}_test.npz", y=np.zeros(2))
    calls = []
    d.run = lambda step, name, cmd, env_src=None: calls.append((name, cmd)) or True
    d.o1()
    ran = [n for n, _ in calls]
    assert "S_s1_cl_test" in ran and "S_s1_concat_test" in ran
    assert not any(n.startswith("K_s0") for n in ran)
    cmd = dict(calls)["S_s1_cl_test"]
    assert "--ep0" in cmd and "--ref" in cmd


def test_o6_consistency_runs(tmp_path):
    k, c = 4, 10
    rng = np.random.default_rng(0)
    base = rng.normal(0, 5, c)
    base[6] = -20.0
    for name, noise in (("a", 0.5), ("b", 0.5)):
        delta = base + rng.normal(0, noise, c)
        np.savetxt(tmp_path / f"{name}.csv", np.column_stack([np.arange(c), np.arange(c) + 5, np.zeros(c), delta, delta]),
                   delimiter=",", header="class,train_count,ref_acc,run_acc,delta", comments="", fmt="%.4f")
    out = tmp_path / "o6"
    r = subprocess.run([sys.executable, str(OFF / "o6_consistency.py"), "--effects", f"a={tmp_path / 'a.csv'}",
                        f"b={tmp_path / 'b.csv'}", "--num-known", str(k), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads((out / "summary.json").read_text())
    assert rep["pairs"]["a|b"]["pearson"] > 0.9
    assert "6" in rep["recurring"]


def test_bundle_keeps_summaries_only(tmp_path):
    m = _manifest(tmp_path)
    d = drv.Driver(m, dry_run=False, force=False, attention=False)
    out = Path(m["out_root"])
    (out / "o1" / "g").mkdir(parents=True)
    (out / "o1" / "g" / "summary.md").write_text("x")
    (out / "feats" / "a_test.npz").write_bytes(b"x")
    (out / "o4" / "pretrained" / "cache").mkdir(parents=True)
    (out / "o4" / "pretrained" / "cache" / "meta.json").write_text("{}")
    d.bundle()
    import zipfile
    names = zipfile.ZipFile(out / "v7_eval_bundle.zip").namelist()
    assert "o1/g/summary.md" in names
    assert not any(n.startswith("feats/") or "/cache/" in n for n in names)


def test_check_reads_epoch_and_writes_inventory(tmp_path):
    import torch

    m = _manifest(tmp_path)
    sv7 = Path(m["ckpt_dirs"]["server_v7"])
    torch.save({"epoch": 90, "model": {}}, sv7 / "pt_m2_snap_pr_in100_s0_v7.pt")
    torch.save({"epoch": 100, "snapshot": True, "model": {}}, sv7 / "pt_m2_p0_dlogit_pr_in100_s1_v7.snap_ep100.pt")
    d = drv.Driver(m, dry_run=False, force=False, attention=False, label="check")
    d.check()
    inv = {r["run"]: r for r in d.status["inventory"]}
    assert inv["S_host_s0"]["epoch"] == 90 and inv["S_dlogit_s1"]["epoch"] == 100
    assert inv["K_dlogit"]["file"] == "MISSING"
    assert (Path(m["out_root"]) / "inventory.csv").exists()
    assert (Path(m["out_root"]) / "status_check.json").exists()


def _o7_synthetic(tmp: Path) -> list[str]:
    rng = np.random.default_rng(0)
    C, K, D, per = 8, 4, 32, 40
    centers = rng.normal(size=(C, D))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    centers[6] = centers[2] + 0.35 * rng.normal(size=D) / np.sqrt(D)
    centers[6] /= np.linalg.norm(centers[6])
    y = np.repeat(np.arange(C), per)
    counts = np.array([50, 40, 30, 20, 60, 25, 6, 12])

    def feats(sep_scale, wide0):
        c = centers.copy()
        c[6] = c[2] + sep_scale * (centers[6] - centers[2])
        c[6] /= np.linalg.norm(c[6])
        x = c[y] + 0.25 * rng.normal(size=(len(y), D)) / np.sqrt(D) * np.where(y == 0, wide0, 1.0)[:, None]
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)

    def save(path, x, part):
        arr = dict(cl=x, y=y, sid=np.arange(len(y)), num_known=np.array(K), class_counts=counts,
                   meta=np.array(json.dumps({})))
        if part:
            arr["part_pooled"] = feats(3.0, 1.0)
        np.savez(path, **arr)

    save(tmp / "ep0_test.npz", feats(1.0, 1.0), False)
    args = []
    for i, (sc, w) in enumerate([(0.3, 3.0), (2.5, 1.0), (0.3, 3.0), (2.5, 1.0), (0.4, 2.5), (2.0, 1.0)]):
        save(tmp / f"r{i}_test.npz", feats(sc, w), i % 2 == 0)
        args.append(f"r{i}={tmp / f'r{i}_test.npz'}")
    return args


def test_o7_finds_the_planted_sibling_merge(tmp_path):
    runs = _o7_synthetic(tmp_path)
    out = tmp_path / "o7"
    r = subprocess.run([sys.executable, str(OFF / "o7_sibling_geometry.py"), "--runs", *runs,
                        "--ep0", str(tmp_path / "ep0_test.npz"), "--seeds", "0,1", "--n-perm", "50", "--out", str(out)],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads((out / "summary.json").read_text())
    assert rep["fragile"] == [6] and rep["siblings"]["6"] == 2
    assert rep["merge_kinds_per_run_seed"].get("Novel-Known (ep0 sibling)", 0) > 0
    assert rep["within_class"]["fragile"]["d"]["rho"] > 0.5
    assert any("centroid distance" in v for v in rep["verdict"])
    assert (out / "pairs.csv").exists() and (out / "merges.csv").exists() and (out / "orphans.csv").exists()


def test_driver_plans_o7_per_split(tmp_path, capsys):
    m = _manifest(tmp_path)
    d = drv.Driver(m, dry_run=True, force=False, attention=False)
    d.o7()
    out = capsys.readouterr().out
    assert out.count("o7_sibling_geometry.py") == 2 and "K_dlogit=" in out and "--ep0" in out


def test_o8_runs_and_base_matches_o7_kmeans(tmp_path):
    runs = _o7_synthetic(tmp_path)
    o7 = tmp_path / "o7"
    r = subprocess.run([sys.executable, str(OFF / "o7_sibling_geometry.py"), "--runs", *runs,
                        "--ep0", str(tmp_path / "ep0_test.npz"), "--seeds", "0,1", "--n-perm", "20", "--out", str(o7)],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    out = tmp_path / "o8"
    r = subprocess.run([sys.executable, str(OFF / "o8_counterfactual.py"), "--runs", runs[0], runs[1],
                        "--o7-summary", str(o7 / "summary.json"), "--seeds", "0,1", "--out", str(out)],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads((out / "summary.json").read_text())
    assert "compact_novel_all_0.8" in rep["deltas_vs_base"] and "repel_fragile_0.5" in rep["deltas_vs_base"]
    assert rep["deltas_vs_base"]["repel_fragile_0.5"]["sibling_d_ratio_fragile"] > 1.2
    assert rep["deltas_vs_base"]["compact_novel_all_0.6"]["spread_ratio_novel"] < 0.6
    # unedited K-means equals O7's per-class result for the same seeds (same K-means)
    import csv as _csv
    rows = list(_csv.DictReader((out / "results.csv").open()))
    base_r0 = np.mean([float(x["new"]) for x in rows if x["run"] == "r0" and x["edit"] == "base"])
    pairs = list(_csv.DictReader((o7 / "pairs.csv").open()))
    o7_new_r0 = np.mean([float(x["acc_n"]) for x in pairs if x["run"] == "r0"])
    assert abs(base_r0 - o7_new_r0) < 1e-6


def test_driver_plans_o8_after_o7(tmp_path, capsys):
    m = _manifest(tmp_path)
    d = drv.Driver(m, dry_run=True, force=False, attention=False)
    d.o8()
    out = capsys.readouterr().out
    assert out.count("o8_counterfactual.py") == 2 and "--o7-summary" in out


def test_o9_runs_on_synthetic(tmp_path):
    runs = _o7_synthetic(tmp_path)
    o7 = tmp_path / "o7"
    r = subprocess.run([sys.executable, str(OFF / "o7_sibling_geometry.py"), "--runs", *runs,
                        "--ep0", str(tmp_path / "ep0_test.npz"), "--seeds", "0", "--n-perm", "20", "--out", str(o7)],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    rng = np.random.default_rng(1)
    for tag in ("r0", "r1"):
        d = dict(np.load(tmp_path / f"{tag}_test.npz"))
        x, y = d["cl"], d["y"]
        xt = x + 0.05 * rng.normal(size=x.shape) / np.sqrt(x.shape[1])
        xt /= np.linalg.norm(xt, axis=1, keepdims=True)
        lab = np.concatenate([np.zeros(len(y), bool), (y < int(d["num_known"])) & (rng.random(len(y)) < 0.5)])
        np.savez(tmp_path / f"{tag}_dist.npz", cl=np.concatenate([x, xt]).astype(np.float32), y=np.concatenate([y, y]),
                 sid=np.arange(2 * len(y)), labeled=lab, num_known=d["num_known"], class_counts=d["class_counts"],
                 meta=np.array(json.dumps({})))
    out = tmp_path / "o9"
    r = subprocess.run([sys.executable, str(OFF / "o9_labelfree.py"), "--runs", "r0", "r1", "--feats", str(tmp_path),
                        "--split", "test", "--o7-summary", str(o7 / "summary.json"), "--seeds", "0", "--out", str(out)],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads((out / "summary.json").read_text())
    for e in ("oracle_all_0.8", "km_0.8", "sskm_0.8", "km2x_0.8", "km3x_0.8", "knn_0.8", "km2x_level", "knn_level", "repel_0.5"):
        assert e in rep["deltas_vs_base"], e
    assert rep["info"]["r0"]["center_purity"]["km2x"] > 0.5
    # GT reference compacts every class: achieved spreads shrink on both sides
    t = rep["deltas_vs_base"]["oracle_all_0.6"]
    assert t["spread_ratio_novel"] < 0.6 and t["spread_ratio_known"] < 0.6


def test_driver_plans_o9_with_dist(tmp_path, capsys):
    m = _manifest(tmp_path)
    d = drv.Driver(m, dry_run=True, force=False, attention=False)
    d.o9()
    out = capsys.readouterr().out
    assert out.count("o9_labelfree.py") == 2 and "--feats" in out and "--o7-summary" in out


# ------------------------------------------------------------------ O10
def _strip_and_blob(seed: int = 0):
    """One class A spread along a strip and cut into three fine clusters, a small compact class B next to the
    first piece, and a far class C. Five fine clusters, three true classes."""
    rng = np.random.default_rng(seed)
    D = 8
    base = np.zeros(D)
    base[0] = 1.0

    def pts(off1, off2, n, sigma=0.01):
        x = np.tile(base, (n, 1))
        x[:, 1] += off1
        x[:, 2] += off2
        x[:, 3:] += sigma * rng.normal(size=(n, D - 3))
        x[:, 1:3] += sigma * rng.normal(size=(n, 2))
        return x

    a1 = rng.uniform(0.0, 0.3, size=300)
    xa = pts(a1, 0.0, 300)
    xb = pts(0.05, 0.17, 15)
    xc = pts(0.15, -0.8, 100)
    x = np.concatenate([xa, xb, xc])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.concatenate([np.zeros(300, int), np.ones(15, int), np.full(100, 2)])
    fine = np.concatenate([np.minimum((a1 / 0.1).astype(int), 2), np.full(15, 3), np.full(100, 4)])
    return x.astype(np.float32), y, fine


def test_o10_size_agnostic_merges_keep_the_small_class():
    import o10_tail_merge as o10

    x, y, fine = _strip_and_blob()
    g = o10.knn_graph(x, None, k=5)
    out = {}
    for crit in o10.CRITERIA:
        grp = o10.merge_to(fine, x, 3, crit, g)["group"]
        a_groups, b_groups = set(grp[y == 0]), set(grp[y == 1])
        out[crit] = (len(a_groups) == 1 and len(b_groups) == 1 and not (a_groups & b_groups))
    # knn, sep and centroid merge the three pieces of A and keep B; ward (K-means-like) swallows B
    assert out["knn"] and out["sep"] and out["centroid"], out
    assert not out["ward"], out
    assert len(np.unique(o10.merge_to(fine, x, 3, "knn", g)["group"])) == 3


def test_o10_anchors_take_known_and_leave_novel_free():
    import o10_tail_merge as o10

    rng = np.random.default_rng(0)
    D = 16
    cen = np.eye(D)[:3]
    def draw(c, n):
        v = cen[c] + 0.15 * rng.normal(size=(n, D)) / np.sqrt(D)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    xs = np.concatenate([draw(0, 60), draw(1, 60), draw(2, 60)]).astype(np.float32)
    ys = np.repeat(np.arange(3), 60)
    xl = np.concatenate([draw(0, 40), draw(1, 40)]).astype(np.float32)
    yl = np.repeat(np.arange(2), 40)
    fine = np.concatenate([np.repeat([0, 1], 30), np.repeat([2, 3], 30), np.repeat([4, 5], 30)])
    g = o10.knn_graph(xs, xl, k=10)
    for crit in o10.CRITERIA:
        res = o10.merge_to(fine, xs, 3, crit, g, xl, yl)
        assert not res["in_anchor"][ys == 2].any(), crit
        assert (res["anchor_class"][ys < 2] == ys[ys < 2]).all(), crit
        assert len(np.unique(res["group"])) == 3, crit


def test_o10_runs_on_synthetic(tmp_path):
    import o10_tail_merge as o10
    from o7_sibling_geometry import kmeans_labels

    runs = _o7_synthetic(tmp_path)
    o7 = tmp_path / "o7"
    r = subprocess.run([sys.executable, str(OFF / "o7_sibling_geometry.py"), "--runs", *runs,
                        "--ep0", str(tmp_path / "ep0_test.npz"), "--seeds", "0", "--n-perm", "20", "--out", str(o7)],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    rng = np.random.default_rng(1)
    d = dict(np.load(tmp_path / "r0_test.npz"))
    x, y = d["cl"], d["y"]
    xt = x + 0.05 * rng.normal(size=x.shape) / np.sqrt(x.shape[1])
    xt /= np.linalg.norm(xt, axis=1, keepdims=True)
    lab = (y < int(d["num_known"])) & (rng.random(len(y)) < 0.5)
    np.savez(tmp_path / "r0_dist.npz", cl=xt.astype(np.float32), y=y, sid=np.arange(len(y)), labeled=lab,
             num_known=d["num_known"], class_counts=d["class_counts"], meta=np.array(json.dumps({})))
    out = tmp_path / "o10"
    r = subprocess.run([sys.executable, str(OFF / "o10_tail_merge.py"), "--runs", "r0", "r1", "--feats", str(tmp_path),
                        "--split", "test", "--o7-summary", str(o7 / "summary.json"), "--seeds", "0",
                        "--ratios", "2,3", "--out", str(out)], capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads((out / "summary.json").read_text())
    t = rep["deltas_vs_km"]
    for m in ("sskm", "gmm", "oracle_r2", "oracle_r3", o10.MAIN, "free_knn_r3", "anch_ward_r2", "free_sep_r2"):
        assert m in t, m
    assert "anch_knn_r3" in t and "novel_in_anchor" in t["anch_knn_r3"] and t["anch_knn_r3"]["runs"] == 1
    # any merge of a fine partition is bounded by its GT merge: retention <= 100% on the same runs
    assert all(v.get("retention", 0) <= 1.0 + 1e-9 for k, v in t.items() if k.startswith(("anch_", "free_")))
    assert rep["info"]["r1"]["n_labeled_train"] == 0 and rep["info"]["r0"]["n_labeled_train"] == int(lab.sum())
    assert any(v.startswith(("PASS", "FAIL")) for v in rep["verdict"])
    # the km baseline is the same K-means O1/O7-O9 use
    import csv as _csv
    rows = list(_csv.DictReader((out / "results.csv").open()))
    km_r0 = float(next(x for x in rows if x["run"] == "r0" and x["method"] == "km")["all"])
    from pt_offline_common import hungarian_map
    pred = kmeans_labels(x, int(d["class_counts"].size), 0, 10)
    mp = hungarian_map(y, pred)
    assert abs(km_r0 - 100.0 * np.mean(np.asarray([mp[int(c)] for c in pred]) == y)) < 1e-2
    # the GT merge of a finer partition is never below its own purity bound
    orc = float(next(x for x in rows if x["run"] == "r0" and x["method"] == "oracle_r3")["all"])
    assert orc >= km_r0 - 5.0
    assert (out / "per_class_main_vs_km.csv").exists() and (out / "summary.md").read_text().startswith("# O10")


def test_driver_plans_o10_and_falls_back_to_o9_runs(tmp_path, capsys):
    m = _manifest(tmp_path)
    d = drv.Driver(m, dry_run=True, force=False, attention=False)
    d.o10()
    out = capsys.readouterr().out
    assert out.count("o10_tail_merge.py") == 2 and "--ratios" in out and "--o7-summary" in out
    m.pop("o10")
    d = drv.Driver(m, dry_run=True, force=False, attention=False)
    d.o10()
    out = capsys.readouterr().out
    assert "using the o9 runs" in out and out.count("o10_tail_merge.py") == 2
