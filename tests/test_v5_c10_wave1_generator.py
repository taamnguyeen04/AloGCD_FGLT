"""C10 acceptance: wave-1 notebook generator builds valid, runnable kernels."""

import base64
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

TOOLS = Path(__file__).resolve().parents[1] / "tools"
V5 = Path(__file__).resolve().parents[1] / "v5"


def _load():
    spec = importlib.util.spec_from_file_location("v5_kaggle_wave1", TOOLS / "kaggle_wave1.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wave1 = _load()


def test_matrix_covers_spec_rows():
    slugs = {row[0] for row in wave1.expand_matrix()}
    required = {
        "ijcai-w1-in100-m1-p0-s0",
        "ijcai-w1-in100-r1-p0-ta-ca-s0",
        "ijcai-w1-in100-m2-p0-ta-ca-s0",
        "ijcai-w1-in100-hw-s0",
        "ijcai-w1-in100-r1-p0-ta-s0",
        "ijcai-w1-cub-r1",
        "ijcai-w1-cub-m2-p0-ta-ca",
        "ijcai-w1-cub-ep0",
        "ijcai-w1-in100-m2-s1",
        "ijcai-w1-in100-m2-s2",
    }
    assert required <= slugs, required - slugs
    for slug in slugs:
        assert len(slug) <= 50 and slug == slug.lower()


def test_bundle_contains_v5_sources():
    bundle = wave1._bundle_bytes()
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        names = set(archive.namelist())
    assert "kaggle_train.py" in names
    assert "configs/experiment_bacon.yaml" in names
    assert "src/prototail_gcd/train.py" in names
    assert "splits/imagenet100/imageNet_100_LT_train_cmc.txt" in names
    assert not any("__pycache__" in n for n in names)


def test_generated_runner_unpacks_bundle_and_launches():
    bundle = wave1._bundle_bytes()
    b64 = base64.b64encode(bundle).decode("ascii")
    runner = wave1._runner(b64, "test_run", ["--recipe", "m2", "--seed", "0"], "100", "10")
    compile(runner, "run_script.py", "exec")
    assert 'RUN_NAME = "test_run"' in runner
    assert "--eval-interval" in runner
    assert "kaggle_train.py" in runner

    # The embedded bundle must round-trip to a valid ZIP.
    start = runner.index('BUNDLE_B64 = """') + len('BUNDLE_B64 = """')
    end = runner.index('"""', start)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(runner[start:end]))) as archive:
        assert "src/prototail_gcd/train.py" in archive.namelist()


def test_cli_builds_one_kernel(tmp_path=None):
    out = Path(__file__).resolve().parent / "_wave1_build"
    if out.exists():
        shutil.rmtree(out)
    try:
        proc = subprocess.run(
            [
                sys.executable, str(TOOLS / "kaggle_wave1.py"),
                "--owner", "testuser", "--out", str(out),
                "--only", "ijcai-w1-cub-ep0", "--dry-run",
            ],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr
        kernel = out / "ijcai-w1-cub-ep0"
        assert (kernel / "run_script.py").is_file()
        meta = json.loads((kernel / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == "testuser/ijcai-w1-cub-ep0"
        assert meta["enable_gpu"] is True
        assert meta["dataset_sources"] == wave1.DATASET_SOURCES
        assert "--eval-only-ep0" in (kernel / "run_script.py").read_text(encoding="utf-8")
    finally:
        if out.exists():
            shutil.rmtree(out)


def test_cli_list_mode():
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "kaggle_wave1.py"), "--list"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ijcai-w1-in100-m1-p0-s0" in proc.stdout
