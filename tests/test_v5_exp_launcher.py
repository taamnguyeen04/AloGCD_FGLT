"""Exp-mode acceptance: `--exp/--seed/--tag` builds a v5 kernel like the old launcher."""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load():
    spec = importlib.util.spec_from_file_location("v5_wave1_exp", TOOLS / "kaggle_wave1.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wave1 = _load()


def test_bundle_hash_is_reproducible():
    first = wave1._bundle_bytes()
    last_write = (TOOLS.parent / "v5" / "src" / "prototail_gcd" / "train.py").stat().st_mtime
    second = wave1._bundle_bytes()
    import hashlib

    assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()
    # Timestamps must not matter (fixed date_time in the zip entry).
    assert abs((TOOLS.parent / "v5" / "src" / "prototail_gcd" / "train.py").stat().st_mtime - last_write) < 1


def test_exp_aliases_resolve():
    assert wave1._resolve_exp("m1-lpft") == "m1"
    assert wave1._resolve_exp("m2-gated") == "m2"
    assert wave1._resolve_exp("e1-bacon") == "r1"
    assert wave1._resolve_exp("docx-d") == "d"


def test_exp_maps_to_v5_flags_not_legacy_modes():
    """Every exp must go through --recipe, never the frozen --v4-mode path."""
    for key, (flags, _desc) in wave1.EXP_SPECS.items():
        assert "--recipe" in flags or "--eval-only-ep0" in flags, key
        assert "--v4-mode" not in flags, key


def test_exp_cli_builds_kernel_with_recipe():
    out = Path(__file__).resolve().parent / "_exp_build"
    if out.exists():
        shutil.rmtree(out)
    try:
        proc = subprocess.run(
            [
                sys.executable, str(TOOLS / "kaggle_wave1.py"),
                "--exp", "m1-lpft", "--seed", "0", "--tag", "step1",
                "--owner", "tester", "--out", str(out),
            ],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr
        kernel = out / "pt-m1-in100-s0-step1"
        assert kernel.is_dir(), list(out.iterdir())
        meta = json.loads((kernel / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == "tester/pt-m1-in100-s0-step1"
        runner = (kernel / "run_script.py").read_text(encoding="utf-8")
        assert "'--recipe', 'm1'" in runner
        assert "--eval-du-km5-from" in runner
        assert "--dump-features" in runner
        assert "--v4-mode" not in runner
    finally:
        if out.exists():
            shutil.rmtree(out)


def test_exp_cub_dataset():
    out = Path(__file__).resolve().parent / "_exp_cub"
    if out.exists():
        shutil.rmtree(out)
    try:
        proc = subprocess.run(
            [
                sys.executable, str(TOOLS / "kaggle_wave1.py"),
                "--exp", "d", "--dataset", "cub", "--seed", "1", "--tag", "s1",
                "--owner", "tester", "--out", str(out),
            ],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr
        runner = next(out.rglob("run_script.py")).read_text(encoding="utf-8")
        assert "'--dataset-name', 'cub'" in runner
        assert "'--recipe', 'd'" in runner
        assert "'--seed', '1'" in runner
    finally:
        if out.exists():
            shutil.rmtree(out)
