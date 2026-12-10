"""Regression tests for three bugs found in the wave-1 logs.

1. The generated runner carried two --epochs (the common block plus the
   runner's own), so the 200-epoch docx-E run stopped at epoch 100.
2. Recipes without a --v4/--v3 mode (r1, r2, c, d) fell back to a single
   KMeans, so their summary.json had no KM-5 window metrics at all.
3. Runs without a ProtoTail module printed an AttributeError traceback from
   the diagnostics observer.
"""

import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"
TRAIN = REPO / "v5" / "src" / "prototail_gcd" / "train.py"
DIAG = REPO / "v5" / "src" / "prototail_gcd" / "diagnostics.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wave1 = _load("v5_wave1_lognbugs", TOOLS / "kaggle_wave1.py")


def test_common_blocks_have_no_epochs_override():
    for block, name in ((wave1.IN100_COMMON, "IN100"), (wave1.CUB_COMMON, "CUB")):
        assert "--epochs" not in block, name
        assert "--eval-interval" not in block, name


def test_runner_has_exactly_one_epochs_flag():
    bundle = wave1._bundle_bytes()
    import base64

    b64 = base64.b64encode(bundle).decode("ascii")
    runner = wave1._runner(b64, "run", wave1.IN100_COMMON + ["--recipe", "m1"], "200", "10")
    occurrences = re.findall(r"--epochs[\"',\s]+(\d+)", runner)
    assert occurrences == ["200"], occurrences


def test_built_kernel_passes_requested_epochs():
    out = Path(__file__).resolve().parent / "_epochs_case"
    if out.exists():
        shutil.rmtree(out)
    try:
        import os

        env = dict(os.environ, KAGGLE_USERNAME="tester")
        proc = subprocess.run(
            [
                sys.executable, str(TOOLS / "kaggle_wave1.py"),
                "--exp", "m1", "--dataset", "in100", "--seed", "0",
                "--tag", "doce200", "--epochs", "200",
                "--out", str(out), "--dry-run",
            ],
            capture_output=True, text=True, env=env,
        )
        assert proc.returncode == 0, proc.stderr
        runner = next(out.rglob("run_script.py")).read_text(encoding="utf-8")
        assert "--epochs\", \"200" in runner
        assert "--epochs', '100" not in runner
    finally:
        if out.exists():
            shutil.rmtree(out)


def test_eval_restarts_default_to_five():
    """The non-v4/v3 fallback must be 5, not 1, so KM-5 exists everywhere."""
    source = TRAIN.read_text(encoding="utf-8")
    # The exact fallback expression lives in one place.
    assert "else 5" in source
    assert "else (int(v3_spec.eval_kmeans_restarts) if v3_spec is not None else 1)" not in source


def test_diagnostics_skip_without_prototail():
    source = DIAG.read_text(encoding="utf-8")
    assert 'if not hasattr(model, "prototail"):' in source
    assert "self.active = False" in source
    assert 'if not self.active and event != "setup":' in source
