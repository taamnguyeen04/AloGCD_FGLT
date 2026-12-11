"""The committed A/B/C forks must match the spec's hashes exactly.

These files exist so the candidate code lives in git. This test is the
provenance guard: any edit, including a line-ending change, breaks it.
"""

import hashlib
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
CAND = REPO / "v5" / "candidates"

EXPECTED = {
    "A": "1787e25f853460399be9da43a812167166593581803a517f7ff8d01eb13265f5",
    "B": "e0aaac1087a564e1a3eb4de5dcf0c687a39a0f789ba215f51a47335be77ba13f",
    "C": "72d66e8ffb6e959aa31ce9a9b2c11df91ed35f061ec7f2e8eaef3d9a29c0c611",
}
PATCHES = {
    "A": "26734",
    "B": "28496",
    "C": "28377",
}


def test_committed_forks_match_spec_hashes():
    for key, expected in EXPECTED.items():
        path = CAND / key / "prototail.py"
        assert path.is_file(), path
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == expected, f"{key}: {digest}"


def test_forks_compile():
    for key in EXPECTED:
        source = (CAND / key / "prototail.py").read_bytes()
        compile(source, f"candidates/{key}/prototail.py", "exec")


def test_patches_are_lf_and_target_the_right_file():
    for key in EXPECTED:
        text = (CAND / "patches" / f"{key}.diff").read_text(encoding="utf-8")
        assert "\r" not in text
        assert text.startswith("--- a/src/prototail_gcd/methods/prototail.py\n")
        assert "+++ b/src/prototail_gcd/methods/prototail.py\n" in text
        assert len(text) >= int(PATCHES[key])


def test_forks_expose_the_new_local_objective_names():
    """Spec section 5: the historical fused_ce name is gone; local_* replaces it."""
    a = (CAND / "A" / "prototail.py").read_text(encoding="utf-8")
    for name in ("local_sup", "local_distill", "local_prior", "local_ramp", "valid_novel_rows"):
        assert name in a, name
    assert "fused_ce" not in a
    assert "part_classification" in a

    c = (CAND / "C" / "prototail.py").read_text(encoding="utf-8")
    for name in ("local_relation", "local_attention_overlap", "local_categorical"):
        assert name in c, name

    for key in ("A", "B", "C"):
        source = (CAND / key / "prototail.py").read_text(encoding="utf-8")
        # Evidence-gated rows: the spec's central fix.
        assert "initialized" in source
        assert "teacher_logits" in source
