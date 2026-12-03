"""Prepare one private Kaggle kernel from its verified historical source."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
from urllib.error import URLError
from urllib.request import urlopen
import zipfile

KIT = Path(__file__).resolve().parent
MANIFEST = json.loads((KIT / 'manifest.json').read_text())
BUNDLE = re.compile(r'(BUNDLE_B64 = """)([A-Za-z0-9+/=\s]+)(""")')
EXISTING = {'src/prototail_gcd/' + name for name in (
    'baselines/bacon/adapter.py', 'methods/prototail.py',
    'pseudo/paper_selector.py', 'train.py', 'training/engine.py',
)}
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def wrapper(args, mode):
    if not args.offline:
        url = 'https://api.kaggle.com/v1/kernels/pull/' + mode['ref']
        try:
            with urlopen(url, timeout=25) as response:
                source = json.load(response)['blob']['source'].replace('\r\n', '\n')
            if sha(source.encode()) == mode['wrapper_sha256']:
                print('Source: verified Kaggle pull', mode['ref'])
                return source
            print('Remote wrapper differs from pinned version. Using archived snapshot.')
        except (URLError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print('Kaggle pull unavailable:', type(exc).__name__)
    source = (KIT / (args.mode + '.original.py')).read_text(encoding='utf8')
    if sha(source.encode()) != mode['wrapper_sha256']:
        raise SystemExit('Archived wrapper SHA256 mismatch')
    print('Source: verified archived Kaggle snapshot', mode['ref'])
    return source


def prepare(args):
    mode = MANIFEST['modes'][args.mode]
    slug = 'pt-diag-' + args.mode + '-' + args.tag
    if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', slug) or len(slug) > 50:
        raise SystemExit('Invalid tag: use lowercase letters/digits and single dashes, up to 50 characters in total slug.')
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', args.owner):
        raise SystemExit('Supply the destination Kaggle account username in lowercase.')
    source = wrapper(args, mode)
    matches = list(BUNDLE.finditer(source))
    if len(matches) != 1:
        raise SystemExit('Expected exactly one source bundle')
    match = matches[0]
    original = base64.b64decode(match[2])
    if sha(original) != MANIFEST['base_zip_sha256']:
        raise SystemExit('Embedded training ZIP SHA256 mismatch')
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    work = root / 'source'
    work.mkdir()
    with zipfile.ZipFile(io.BytesIO(original)) as archive:
        for name in archive.namelist():
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = archive.read(name)
            path.write_bytes(data.replace(b'\r\n', b'\n') if name in EXISTING else data)
    subprocess.run(['git', 'init', '--quiet'], cwd=work, check=True)
    cmd = ['git', '-c', 'core.autocrlf=false', 'apply', '--whitespace=nowarn']
    patch = str(KIT / 'diagnostics.patch')
    subprocess.run(cmd + ['--check', patch], cwd=work, check=True)
    subprocess.run(cmd + [patch], cwd=work, check=True)
    files = {p.relative_to(work).as_posix(): p.read_bytes() for p in work.rglob('*')
             if '.git' not in p.relative_to(work).parts and p.is_file()}
    if {name: sha(data) for name, data in files.items()} != MANIFEST['patched_files']:
        raise SystemExit('Patched file list or SHA256 differs from manifest')
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, 'w') as archive:
        for name, data in sorted(files.items()):
            if name.endswith('.py'):
                compile(data, name, 'exec')
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    encoded = base64.b64encode(packed.getvalue()).decode('ascii')
    runner = source[:match.start(2)] + encoded + source[match.end(2):]
    compile(runner, 'run_script.py', 'exec')
    kernel = root / 'kernel'
    kernel.mkdir()
    (kernel / 'run_script.py').write_bytes(runner.encode())
    metadata = dict(id=args.owner + '/' + slug, title=slug, code_file='run_script.py',
                    language='python', kernel_type='script', is_private=True, enable_gpu=True,
                    machine_shape='NvidiaTeslaT4', enable_internet=True, docker_image=IMAGE,
                    dataset_sources=['nguyntrnminhtm/gcd-data', 'minhtmnguyntrn/imagenet100-cmc'],
                    competition_sources=[], kernel_sources=[])
    (kernel / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f"Verified {len(files)} files; source v{mode['version']} (scriptVersionId={mode['script_version_id']}).")
    print('Original bundle SHA256:', sha(original))
    print('Runner SHA256:', sha(runner.encode()))
    print('Destination:', metadata['id'])
    print('Push directory:', kernel)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=MANIFEST['modes'])
    parser.add_argument('--owner', required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--out', type=Path, required=True, help='A new directory')
    parser.add_argument('--offline', action='store_true', help='Use bundled original snapshot')
    prepare(parser.parse_args())
