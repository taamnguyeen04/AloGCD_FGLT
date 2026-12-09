"""C5 acceptance (T3): Temporal Assignment Memory semantics.

- a batch with repeated sample ids updates each unique id exactly once
- duplicate rows in the batch map back to the same stabilized row
- initialization sets q̄ = q, later steps blend with rho
- disabling the flag leaves the plugin's C4 behaviour untouched
"""

import importlib.util
from pathlib import Path
import sys

import torch

SRC = Path(__file__).resolve().parents[1] / "v5" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prototail_gcd.contracts import TrainingBatch  # noqa: E402
from prototail_gcd.methods.prototail import ProtoTailPlugin  # noqa: E402


def _plugin(rho: float = 0.8) -> ProtoTailPlugin:
    plugin = ProtoTailPlugin()
    plugin.config = {"proto_ta": True, "proto_ta_rho": rho}
    return plugin


def _batch(sample_ids):
    n = len(sample_ids)
    return TrainingBatch(
        views=(torch.zeros(n, 3, 4, 4),),
        known_targets=torch.zeros(n, dtype=torch.long),
        labeled_mask=torch.zeros(n, dtype=torch.bool),
        sample_ids=torch.tensor(sample_ids, dtype=torch.long),
    )


def test_new_ids_initialize_to_current_assignment():
    plugin = _plugin()
    batch = _batch([3, 4])
    probs = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    out = plugin._update_assignment_memory(batch, probs, num_views=1, num_classes=3)
    assert torch.allclose(out, probs), out
    assert plugin.memory_initialized[3] and plugin.memory_initialized[4]


def test_second_step_blends_with_rho():
    plugin = _plugin(rho=0.8)
    batch = _batch([0])
    first = torch.tensor([[1.0, 0.0, 0.0]])
    second = torch.tensor([[0.0, 1.0, 0.0]])
    plugin._update_assignment_memory(batch, first, num_views=1, num_classes=3)
    blended = plugin._update_assignment_memory(batch, second, num_views=1, num_classes=3)
    expected = torch.tensor([[0.8 * 1.0, 0.2 * 1.0, 0.0]])
    assert torch.allclose(blended, expected, atol=1e-6), blended


def test_repeated_ids_update_once_and_stay_consistent():
    plugin = _plugin(rho=0.5)
    batch = _batch([7, 7, 8])
    probs = torch.tensor(
        [
            [0.6, 0.4, 0.0],
            [0.2, 0.8, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    out = plugin._update_assignment_memory(batch, probs, num_views=1, num_classes=3)
    # Duplicate id 7 rows must be identical (scatter-mean then single update).
    assert torch.allclose(out[0], out[1], atol=1e-6), out
    # Mean of the two id-7 rows is [0.4, 0.6, 0.0]; it is the first observation.
    assert torch.allclose(out[0], torch.tensor([0.4, 0.6, 0.0]), atol=1e-6), out[0]
    assert plugin._ta_diag["ta_repeated_ids"] == 1.0


def test_views_are_averaged_before_update():
    plugin = _plugin(rho=0.0)  # rho=0 makes the update equal to the averaged probs
    batch = _batch([0])
    # Two views, same image: [0.9,0.1] and [0.1,0.9] -> average [0.5,0.5]
    probs = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
    out = plugin._update_assignment_memory(batch, probs, num_views=2, num_classes=2)
    assert torch.allclose(out, torch.tensor([[0.5, 0.5]]), atol=1e-6), out


def test_flag_off_means_no_memory():
    plugin = ProtoTailPlugin()
    plugin.config = {"proto_ta": False}
    assert plugin._ta_enabled() is False
    assert plugin.assignment_memory is None
