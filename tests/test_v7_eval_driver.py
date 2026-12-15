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
