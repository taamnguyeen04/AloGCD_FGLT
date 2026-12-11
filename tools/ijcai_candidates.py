"""Build and launch the three improved-Prototype candidates from NCD_GCD (1).docx.

That spec is not the wave-1 matrix: it asks for three independent patches (A/B/C)
applied to ONE specific source snapshot — the runner embedded in the Kaggle
kernel `nguyeentaam/pt-r2-p0-in100-s0-doca2` — with hard-coded SHA256 checks.
This tool automates the whole flow and refuses to continue if any hash differs.

Steps:
  1. pull the source kernel from Kaggle (run_script.py + kernel-metadata.json)
  2. extract the spec text and the three patches from the .docx
  3. verify bundle sha256 f95073aa... and prototail.py sha256 6c7ce8ab...
  4. apply exactly one patch per candidate, assert the expected patched hash
  5. run the spec's synthetic smoke test per candidate (CPU, no dataset)
  6. write one kernel directory per candidate with cloned metadata
  7. optionally push

Windows note: `git apply` must run with `-c core.autocrlf=false`. With the
machine default it writes CRLF and every expected hash mismatches, which looks
like a bad patch but is only a line-ending artifact.

Usage:
  python tools/ijcai_candidates.py \
      --docx "C:/Users/tam/Downloads/NCD_GCD (1).docx" \
      --pull-ref nguyeentaam/pt-r2-p0-in100-s0-doca2 \
      --out build/candidates
  python tools/ijcai_candidates.py ... --push
"""

from __future__ import annotations

import argparse
import ast
import base64
import copy
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
REL = "src/prototail_gcd/methods/prototail.py"
REPO_ROOT = Path(__file__).resolve().parents[1]

BUNDLE_SHA = "f95073aa31a4dd64701dd1a315c4c0a096c3df968e125290cb1075554155b5ac"
PROTOTAIL_SHA = "6c7ce8abf12373185e2c5c193190034f5f8be1faaa145b9b5519e8d2733b91ba"

CANDIDATES = {
    "A": ("pt_r2_p0_local_distill_in100_s0", "1787e25f853460399be9da43a812167166593581803a517f7ff8d01eb13265f5"),
    "B": ("pt_r2_p0_reliable_soft_bank_in100_s0", "e0aaac1087a564e1a3eb4de5dcf0c687a39a0f789ba215f51a47335be77ba13f"),
    "C": ("pt_r2_p0_relational_parts_in100_s0", "72d66e8ffb6e959aa31ce9a9b2c11df91ed35f061ec7f2e8eaef3d9a29c0c611"),
}
SLUGS = {
    "A": "pt-r2-p0-local-distill-in100-s0",
    "B": "pt-r2-p0-reliable-soft-bank-in100-s0",
    "C": "pt-r2-p0-relational-parts-in100-s0",
}


def docx_text(path: Path) -> str:
    """Faithful paragraph text: preserve runs, tabs and breaks.

    Leading spaces matter: they are diff context. Joining w:t in document order
    keeps them as Word stored them.
    """
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    paragraphs = []
    for para in root.iter(W + "p"):
        parts = []
        for node in para.iter():
            tag = node.tag.split("}")[-1]
            if tag == "t":
                parts.append(node.text or "")
            elif tag == "tab":
                parts.append("\t")
            elif tag == "br":
                parts.append("\n")
        paragraphs.append("".join(parts))
    return "\n".join(paragraphs)


def section(spec: str, begin: str, end: str) -> str:
    marker = f"----- BEGIN {begin} -----"
    stop = f"----- END {end} -----"
    if marker not in spec or stop not in spec:
        raise SystemExit(f"spec is missing markers for {begin}")
    body = spec.split(marker, 1)[1].split(stop, 1)[0]
    return body.strip("\n").rstrip("\n") + "\n"


def decode_bundle(runner: str) -> bytes:
    tree = ast.parse(runner)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "BUNDLE_B64" for t in node.targets
        ):
            return base64.b64decode(ast.literal_eval(node.value))
    raise SystemExit("BUNDLE_B64 not found in runner")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def apply_patch(old: bytes, diff: str) -> bytes:
    """Apply one unified diff with autocrlf disabled (Windows-safe)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = root / REL
        target.parent.mkdir(parents=True)
        target.write_bytes(old)
        patch = root / "candidate.diff"
        patch.write_bytes(diff.replace("\r\n", "\n").encode("utf-8"))
        base = ["git", "-c", "core.autocrlf=false", "apply"]
        check = subprocess.run(base + ["--check", str(patch)], cwd=root, capture_output=True, text=True)
        if check.returncode != 0:
            raise SystemExit(f"patch does not apply: {check.stderr.strip()[:400]}")
        subprocess.run(base + [str(patch)], cwd=root, check=True)
        return target.read_bytes()


def repack(source: zipfile.ZipFile, patched: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for info in source.infolist():
            out.writestr(copy.copy(info), patched if info.filename == REL else source.read(info.filename))
    return buffer.getvalue()


def replace_once(pattern: str, replacement: str, text: str, flags: int) -> str:
    new, count = re.subn(pattern, lambda _m: replacement, text, count=1, flags=flags)
    if count != 1:
        raise SystemExit(f"expected exactly one match for {pattern!r}, got {count}")
    return new


def load_pulled(source_dir: Path) -> tuple[Path, Path | None]:
    """Return (runner, metadata) from a pulled kernel directory.

    `kaggle kernels pull` yields a .py for script kernels and a .ipynb for
    notebook kernels; the spec allows both, concatenating code cells in order.
    """
    metadata = next(source_dir.glob("*.json"), None)
    scripts = sorted(source_dir.glob("*.py"))
    if scripts:
        return scripts[0], metadata
    notebooks = sorted(source_dir.glob("*.ipynb"))
    if notebooks:
        data = json.loads(notebooks[0].read_text(encoding="utf-8"))
        code = "\n\n".join(
            "".join(cell.get("source", []))
            for cell in data.get("cells", [])
            if cell.get("cell_type") == "code"
        )
        runner = source_dir / "_extracted_runner.py"
        runner.write_bytes(code.replace("\r\n", "\n").encode("utf-8"))
        return runner, metadata
    raise SystemExit(f"no .py or .ipynb runner under {source_dir}")


def run_smoke(unpacked_src: Path, smoke_code: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "smoke_pt.py"
        script.write_bytes(smoke_code.replace("\r\n", "\n").encode("utf-8"))
        env = dict(**__import__("os").environ, PYTHONPATH=str(unpacked_src))
        proc = subprocess.run(
            [sys.executable, str(script)], cwd=tmp, capture_output=True, text=True, env=env
        )
        ok = proc.returncode == 0 and "PASS" in proc.stdout
        detail = (proc.stdout + proc.stderr).strip()
        return ok, detail[-1500:]


def _default_docx() -> Path | None:
    """Locate the spec .docx without making the caller pass it every time."""
    for candidate in (
        REPO_ROOT / "ijcnn" / "NCD_GCD_candidates.docx",
        Path.home() / "Downloads" / "NCD_GCD (1).docx",
    ):
        if candidate.is_file():
            return candidate
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docx", type=Path, default=None, help="Spec .docx (default: auto-detect)")
    parser.add_argument(
        "--pull-ref",
        default="nguyeentaam/pt-r2-p0-in100-s0-doca2",
        help="Kaggle kernel ref to pull as the source snapshot",
    )
    parser.add_argument("--runner", type=Path, default=None, help="Already-pulled run_script.py")
    parser.add_argument("--out", type=Path, default=Path("build/candidates"))
    parser.add_argument("--cand", choices=["A", "B", "C", "all"], default="all",
                        help="Which candidate to build/push (default: all)")
    parser.add_argument("--owner", default=None, help="Kaggle account for the new kernel(s)")
    parser.add_argument(
        "--owners",
        default=None,
        help="Per-candidate accounts, e.g. A:acct1,B:acct2,C:acct3 (overrides --owner)",
    )
    parser.add_argument("--push", action="store_true",
                        help="Deprecated: pushing is the default; kept for compatibility")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build and verify only, do not push")
    parser.add_argument("--no-smoke", action="store_true", help="Skip the synthetic smoke test")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    source_dir = args.out / "source"

    per_owner: dict[str, str] = {}
    if args.owners:
        for chunk in args.owners.split(","):
            if not chunk.strip():
                continue
            key, _, account = chunk.partition(":")
            key = key.strip().upper()
            if key not in CANDIDATES:
                raise SystemExit(f"--owners has an unknown candidate {key!r} (use A, B, C)")
            per_owner[key] = account.strip().lower()

    selected = list(CANDIDATES) if args.cand == "all" else [args.cand]

    docx = args.docx or _default_docx()
    patches_dir = REPO_ROOT / "v5" / "candidates" / "patches"
    spec: str | None = None
    if docx is not None and docx.is_file():
        spec = docx_text(docx)
        print(f"[Spec] {len(spec)} chars from {docx.name}")
    elif patches_dir.is_dir():
        print(f"[Spec] docx not found; using committed patches in {patches_dir}")
    else:
        raise SystemExit(
            "spec .docx not found and no committed patches; pass --docx "
            "(or put it at ijcnn/NCD_GCD_candidates.docx)"
        )

    def patch_text(key: str) -> str:
        if spec is not None:
            return section(spec, f"PATCH {key}", f"PATCH {key}")
        return (patches_dir / f"{key}.diff").read_text(encoding="utf-8")

    runner_path = args.runner
    meta_path = None
    if runner_path is None:
        if not source_dir.exists():
            print(f"[Pull] kaggle kernels pull {args.pull_ref} -p {source_dir} -m")
            subprocess.run(
                ["kaggle", "kernels", "pull", args.pull_ref, "-p", str(source_dir), "-m"],
                check=True,
            )
        runner_path, meta_path = load_pulled(source_dir)
    if runner_path is None or not runner_path.is_file():
        raise SystemExit("pass --pull-ref or --runner")

    runner = runner_path.read_text(encoding="utf-8")

    bundle = decode_bundle(runner)
    bundle_sha = sha(bundle)
    print(f"[Bundle] sha256={bundle_sha}")
    if bundle_sha != BUNDLE_SHA:
        raise SystemExit(
            "bundle sha256 mismatch: this is not the snapshot the spec expects.\n"
            f"  expected {BUNDLE_SHA}\n  got      {bundle_sha}"
        )

    source_zip = zipfile.ZipFile(io.BytesIO(bundle))
    old = source_zip.read(REL).replace(b"\r\n", b"\n")
    old_sha = sha(old)
    print(f"[Source] {REL} sha256={old_sha}")
    if old_sha != PROTOTAIL_SHA:
        raise SystemExit(f"prototail.py mismatch: expected {PROTOTAIL_SHA}, got {old_sha}")

    smoke_code = None
    if not args.no_smoke:
        if spec is not None:
            smoke_code = section(spec, "SMOKE TEST", "SMOKE TEST")
        else:
            print("[Smoke] skipped: no .docx available for the smoke test code")

    built = []
    for key, (run_name, expected) in CANDIDATES.items():
        if key not in selected:
            continue
        diff = patch_text(key)
        patched = apply_patch(old, diff)
        patched_sha = sha(patched)
        status = "OK" if patched_sha == expected else "MISMATCH"
        print(f"[Patch {key}] sha256={patched_sha} {status}")
        if patched_sha != expected:
            raise SystemExit(f"candidate {key} hash mismatch: expected {expected}")
        compile(patched, REL, "exec")

        new_bundle = repack(source_zip, patched)
        new_b64 = base64.b64encode(new_bundle).decode("ascii")
        code = replace_once(r'^BUNDLE_B64 = """.*?"""',
                            'BUNDLE_B64 = """' + new_b64 + '"""', runner, re.M | re.S)
        code = replace_once(r'^RUN_NAME = "[^"]+"', f'RUN_NAME = "{run_name}"', code, re.M)
        compile(code, run_name + ".py", "exec")

        if smoke_code is not None:
            with tempfile.TemporaryDirectory() as tmp:
                with zipfile.ZipFile(io.BytesIO(new_bundle)) as z:
                    z.extractall(tmp)
                ok, detail = run_smoke(Path(tmp) / "src", smoke_code)
            print(f"[Smoke {key}] {'PASS' if ok else 'FAIL'}")
            if not ok:
                print(detail)
                raise SystemExit(f"smoke test failed for candidate {key}; stopping per spec")

        kernel_dir = args.out / SLUGS[key]
        kernel_dir.mkdir(parents=True, exist_ok=True)
        code_file = run_name + ".py"
        (kernel_dir / code_file).write_bytes(code.replace("\r\n", "\n").encode("utf-8"))

        metadata = {}
        if meta_path is not None and meta_path.is_file():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata.pop("id_no", None)
        owner = per_owner.get(key) or args.owner or str(metadata.get("id", "/")).split("/")[0]
        metadata.update(
            id=f"{owner}/{SLUGS[key]}",
            title=SLUGS[key],
            code_file=code_file,
            kernel_type="script",
            language="python",
            enable_gpu=True,
            enable_internet=True,
        )
        (kernel_dir / "kernel-metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        built.append(kernel_dir)
        print(f"[Built] {kernel_dir}  bundle sha256={sha(new_bundle)}")

    print(f"\n{len(built)} candidate kernel(s) under {args.out}")
    if args.dry_run:
        for kernel_dir in built:
            print(f"  kaggle kernels push -p {kernel_dir}")
        return
    failed = []
    for kernel_dir in built:
        print(f"[Push] {kernel_dir.name}")
        proc = subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)])
        if proc.returncode != 0:
            failed.append(kernel_dir.name)
    if failed:
        raise SystemExit(f"push failed for: {', '.join(failed)}")
    print("All pushed.")


if __name__ == "__main__":
    main()
