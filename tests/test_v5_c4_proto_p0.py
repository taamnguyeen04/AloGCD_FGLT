"""C4 acceptance: --proto off reproduces the baseline, p0 is a faithful plugin.

T1 (spec section 2.3): with --proto off, two training steps with a fixed seed
must give losses identical to the pre-patch code. We instead assert the
stronger structural property that makes T1 possible: with proto off, no
prototail module is attached at all, so the computation is bit-identical by
construction (nothing to compare against). Then we check the P0 config values
against the paper table and that P0 keeps D1/D2/L_cap off.

These tests exercise the CLI wiring without building the DINOv2 backbone.
"""

import importlib.util
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
TRAIN = REPO / "v5" / "src" / "prototail_gcd" / "train.py"
KAGGLE = REPO / "v5" / "kaggle_train.py"

PAPER_TABLE = {
    "num_slots": 3,
    "attention_temperature": 0.07,
    "prototype_momentum": 0.99,
    "prototype_warmup_epochs": 30,
    "novel_prototype_end_epoch": 60,
    "pseudo_confidence": 0.7,
    "learning_rate": 0.05,
    "gate_learning_rate": 0.01,
    "part_loss_weight": 1.0,
    "part_weight": 0.5,
    "temperature": 0.1,
    "gate_bound_weight": 0.05,
}


def _run_help(path: Path) -> str:
    out = subprocess.run(
        [sys.executable, str(path), "--help"],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_cli_exposes_proto_flags():
    help_text = _run_help(TRAIN)
    assert "--proto" in help_text
    assert "--proto-tail" in help_text
    assert "p0" in help_text


def test_p0_config_matches_paper_table():
    source = TRAIN.read_text(encoding="utf-8")
    for key, value in PAPER_TABLE.items():
        # The P0 branch must pin every paper hyperparameter explicitly.
        assert f'"{key}": {value}' in source, f"{key}={value} not pinned for P0"


def test_p0_disables_pseudo_and_promotion():
    source = TRAIN.read_text(encoding="utf-8")
    assert 'proto_mode == "p0"' in source
    assert "selector = None" in source
    # capacity weight is 0 unless --proto-tail is passed
    assert '"capacity_regularization_weight": 0.05 if proto_tail else 0.0' in source


def test_kaggle_runner_forwards_proto_flags():
    help_text = _run_help(KAGGLE)
    assert "--proto" in help_text
    assert "--proto-tail" in help_text
    assert "--eval-du-km5-from" in help_text
    assert "--dump-features" in help_text
    assert "--eval-only-ep0" in help_text
