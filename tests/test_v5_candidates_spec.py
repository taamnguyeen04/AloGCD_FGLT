"""Acceptance for the A/B/C candidate builder (NCD_GCD (1).docx).

These checks only run when the spec .docx is present locally, because the
expected hashes belong to that document. They verify the harness the way the
document does: apply exactly one patch to the sohu snapshot's prototail.py,
require the exact patched hash, and run the document's synthetic smoke test.

Override the document path with NCD_CANDIDATES_DOCX if it lives elsewhere.
"""

import io
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
DOCX = Path(os.environ.get("NCD_CANDIDATES_DOCX", r"C:\Users\tam\Downloads\NCD_GCD (1).docx"))
SNAPSHOT_COMMIT = "ba09e2c8"

sys.path.insert(0, str(REPO / "tools"))
import ijcai_candidates as cand  # noqa: E402

pytestmark = pytest.mark.skipif(
    not DOCX.is_file(), reason=f"spec docx not found at {DOCX}"
)


@pytest.fixture(scope="module")
def spec() -> str:
    return cand.docx_text(DOCX)


def _snapshot(tmp: Path) -> Path:
    """Files of the expected snapshot commit plus the untracked split files."""
    proc = subprocess.run(
        ["git", "archive", "--format=tar", SNAPSHOT_COMMIT,
         "v5/kaggle_train.py", "v5/configs", "v5/src"],
        cwd=REPO, capture_output=True, check=True,
    )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
        tar.extractall(tmp)
    shutil.copytree(REPO / "v5" / "splits", tmp / "v5" / "splits", dirs_exist_ok=True)
    return tmp / "v5"


def test_snapshot_matches_expected_prototail_hash():
    tree = Path(tempfile.mkdtemp())
    try:
        snap = _snapshot(tree)
        old = (snap / cand.REL).read_bytes().replace(b"\r\n", b"\n")
        assert cand.sha(old) == cand.PROTOTAIL_SHA
    finally:
        shutil.rmtree(tree, ignore_errors=True)


def test_each_patch_hits_its_expected_hash(spec):
    tree = Path(tempfile.mkdtemp())
    try:
        snap = _snapshot(tree)
        old = (snap / cand.REL).read_bytes().replace(b"\r\n", b"\n")
        for key, (_name, expected) in cand.CANDIDATES.items():
            diff = cand.section(spec, f"PATCH {key}", f"PATCH {key}")
            patched = cand.apply_patch(old, diff)
            assert cand.sha(patched) == expected, key
            compile(patched, cand.REL, "exec")
    finally:
        shutil.rmtree(tree, ignore_errors=True)


def test_smoke_test_passes_for_all_candidates(spec):
    smoke = cand.section(spec, "SMOKE TEST", "SMOKE TEST")
    tree = Path(tempfile.mkdtemp())
    try:
        snap = _snapshot(tree)
        old = (snap / cand.REL).read_bytes().replace(b"\r\n", b"\n")
        for key, (_name, _expected) in cand.CANDIDATES.items():
            patched = cand.apply_patch(old, cand.section(spec, f"PATCH {key}", f"PATCH {key}"))
            work = Path(tempfile.mkdtemp())
            try:
                shutil.copytree(snap, work, dirs_exist_ok=True)
                (work / cand.REL).write_bytes(patched)
                ok, detail = cand.run_smoke(work / "src", smoke)
            finally:
                shutil.rmtree(work, ignore_errors=True)
            assert ok, f"{key}: {detail}"
    finally:
        shutil.rmtree(tree, ignore_errors=True)


def test_docx_extraction_is_faithful(spec):
    """Diff context must keep its leading spaces or patches cannot apply."""
    diff = cand.section(spec, "PATCH A", "PATCH A")
    assert diff.startswith("--- a/src/prototail_gcd/methods/prototail.py\n")
    assert "\r" not in diff
    assert any(line.startswith("+" ) and line[1:5] == "    " for line in diff.splitlines())
