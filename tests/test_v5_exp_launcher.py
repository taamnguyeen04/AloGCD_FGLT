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
                "--owner", "tester", "--out", str(out), "--dry-run",
            ],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr
        # --out is the root; the kernel dir is root/<slug> (no double nesting).
        kernel = out / "pt-m1-in100-s0-step1"
        assert kernel.is_dir(), list(out.iterdir())
        assert not (kernel / "pt-m1-in100-s0-step1").exists(), "double-nested path"
        meta = json.loads((kernel / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == "tester/pt-m1-in100-s0-step1"
        runner = (kernel / "run_script.py").read_text(encoding="utf-8")
        assert "'--recipe', 'm1'" in runner
        assert "--eval-du-km5-from" in runner
        assert "--dump-features" in runner
        assert "--v4-mode" not in runner
        assert "DRY RUN" in proc.stdout
    finally:
        if out.exists():
            shutil.rmtree(out)


def test_push_is_the_default():
    """kaggle_push.py pushes unless --dry-run; this launcher must match."""
    import inspect

    source = inspect.getsource(wave1.main)
    assert "if not args.dry_run:" in source
    # The push helper is the only thing that shells out to the kaggle CLI.
    helper = inspect.getsource(wave1._run_kaggle)
    assert '"kaggle", "kernels", "push"' in helper
    assert "if not args.dry_run:" in source.split("if args.exp:")[1]


def test_dry_run_flag_exists():
    import subprocess

    text = subprocess.run(
        [sys.executable, str(TOOLS / "kaggle_wave1.py"), "--help"],
        capture_output=True, text=True,
    ).stdout
    assert "--dry-run" in text
    assert "--push" in text


def test_exp_cub_dataset():
    out = Path(__file__).resolve().parent / "_exp_cub"
    if out.exists():
        shutil.rmtree(out)
    try:
        proc = subprocess.run(
            [
                sys.executable, str(TOOLS / "kaggle_wave1.py"),
                "--exp", "d", "--dataset", "cub", "--seed", "1", "--tag", "s1",
                "--owner", "tester", "--out", str(out), "--dry-run",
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


def test_docx_a_exp_exists():
    """docx notebook A needs R2 (EMA teacher) + P0, which is not p0 or m1-p0."""
    assert wave1._resolve_exp("r2-p0") == "r2-p0"
    flags = wave1.EXP_SPECS["r2-p0"][0]
    assert flags == ["--recipe", "r2", "--proto", "p0"]


def test_owner_auto_detected_from_env(monkeypatch=None):
    import os

    old = os.environ.get("KAGGLE_USERNAME")
    os.environ["KAGGLE_USERNAME"] = "autoacct"
    try:
        assert wave1.detect_kaggle_username() == "autoacct"
        assert wave1.detect_kaggle_username("explicit") == "explicit"
    finally:
        if old is None:
            os.environ.pop("KAGGLE_USERNAME", None)
        else:
            os.environ["KAGGLE_USERNAME"] = old


def test_batches_reference_known_exps():
    for name, batch in wave1.BATCHES.items():
        for exp_key, dataset, seed, tag in batch["runs"]:
            wave1._resolve_exp(exp_key)  # raises if unknown
            assert dataset in ("in100", "cub"), (name, exp_key)
            assert wave1._slug_ok(f"pt-{exp_key}-{dataset}-s{seed}-{tag}"), (name, exp_key, tag)


def test_wave_plan_covers_both_documents():
    runs_1 = {(e, d) for e, d, _s, _t in wave1.BATCHES["1-docx"]["runs"]}
    # docx A-E: R2+P0, M1+P0, R1+P0+TA, R1+P0+TA+CA, M1 alone at 200 epochs
    assert ("r2-p0", "in100") in runs_1
    assert ("m1-p0", "in100") in runs_1
    assert ("c", "in100") in runs_1
    assert ("d", "in100") in runs_1
    assert ("m1", "in100") in runs_1
    assert wave1.BATCHES["1-docx"]["overrides"]["doce200"]["epochs"] == 200
    # md wave-1: CUB ladder exists and is gated behind wave 2
    cub = {e for e, d, _s, _t in wave1.BATCHES["3-cub"]["runs"] if d == "cub"}
    assert {"r1", "r2", "hw", "m1", "m2", "p0"} <= cub

