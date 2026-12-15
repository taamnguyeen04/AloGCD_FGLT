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
