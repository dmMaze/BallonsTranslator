"""Install the stable-diffusion.cpp runtime the Qwen-Image inpaint draws with.

``qwen-image-2-1-turbo`` runs Qwen-Image 2.1 Turbo on stable-diffusion.cpp,
the build Koharu ships, so it needs that library and the CUDA DLLs it links
against. This script puts both in ``data/models/sdcpp`` and then asks the
library which devices it sees.

    python scripts/setup_qwen_inpaint.py            # install what is missing
    python scripts/setup_qwen_inpaint.py --check    # report only
    python scripts/setup_qwen_inpaint.py --koharu-root E:/koharu

A Koharu install already holds both in ``<root>/store/diffusion`` and
``<root>/store/cuda``, and reusing them costs no disk space when the target
volume is the same one: the files are hard-linked. Without one, the library
comes from the release the crate pins and the CUDA DLLs from NVIDIA's wheels
on PyPI, which ``--pip-cuda`` installs into this interpreter first.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import tarfile
import urllib.request

RELEASE = 'master-1171-f93d45b'
TRIPLE = 'x86_64-pc-windows-msvc-cuda'
ARCHIVE = f'https://github.com/koharu-rs/diffusion/releases/download/{RELEASE}/{TRIPLE}.tar.gz'
LIBRARY = 'stable-diffusion.dll'
CUDA_WHEELS = [
    'nvidia-cuda-runtime-cu13',
    'nvidia-nvjitlink-cu13',
    'nvidia-cuda-nvrtc-cu13',
    'nvidia-cublas-cu13',
    'nvidia-cufft-cu13',
    'nvidia-curand-cu13',
    'nvidia-cusparse-cu13',
    'nvidia-cusolver-cu13',
    'nvidia-cudnn-cu13',
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNTIME = os.path.join(ROOT, 'data', 'models', 'sdcpp')
CUDA = os.path.join(RUNTIME, 'cuda')


def report(message: str) -> None:
    print(message, flush=True)


def place(source: str, target: str) -> None:
    """Put ``source`` at ``target``, hard-linking it when the volume allows."""

    if os.path.exists(target):
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def download_library(target: str) -> str:
    """Fetch the release archive and keep only the library inside it."""

    os.makedirs(os.path.dirname(target), exist_ok=True)
    archive = target + '.tar.gz'
    report(f'downloading {ARCHIVE}')
    with urllib.request.urlopen(ARCHIVE) as response, open(archive, 'wb') as handle:
        total = int(response.headers.get('content-length', 0))
        seen = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            seen += len(chunk)
            if total:
                report(f'\r  {seen * 100 // total}%  {seen >> 20}/{total >> 20} MiB')
    try:
        with tarfile.open(archive, 'r:gz') as tar:
            for member in tar.getmembers():
                if os.path.basename(member.name) == LIBRARY:
                    member.name = LIBRARY
                    tar.extract(member, os.path.dirname(target))
                    break
            else:
                raise SystemExit(f'{LIBRARY} is not in {ARCHIVE}')
    finally:
        os.remove(archive)
    return target


def koharu_runtime(root: str) -> str | None:
    """The library in a Koharu install's store, if it is there."""

    matches = sorted(
        glob.glob(os.path.join(root, 'store', 'diffusion', '*', '*', LIBRARY))
    )
    return matches[0] if matches else None


def koharu_cuda(root: str) -> list:
    folder = os.path.join(root, 'store', 'cuda')
    return sorted(glob.glob(os.path.join(folder, '**', '*.dll'), recursive=True)) if os.path.isdir(folder) else []


def installed_cuda() -> list:
    """The CUDA DLLs NVIDIA's wheels installed into this interpreter's site-packages."""

    roots = {path for path in sys.path if path.endswith('site-packages') and os.path.isdir(path)}
    found = []
    for root in roots:
        found.extend(glob.glob(os.path.join(root, 'nvidia', '**', '*.dll'), recursive=True))
    return sorted(found)


def pip_cuda() -> None:
    import subprocess

    report('installing NVIDIA CUDA wheels into this interpreter')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *CUDA_WHEELS])


def verify() -> bool:
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    from ballontranslator.modules.inpaint import sd_cpp

    try:
        bindings = sd_cpp.Bindings(RUNTIME)
    except sd_cpp.SdCppError as error:
        report(f'not usable yet: {error}')
        return False
    report(f'stable-diffusion.cpp {bindings.version()} at {bindings.path}')
    report('devices: ' + ', '.join(bindings.devices()))
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='report without installing')
    parser.add_argument('--koharu-root', default='', help='a Koharu install to link from')
    parser.add_argument('--pip-cuda', action='store_true', help='install the CUDA wheels with pip')
    arguments = parser.parse_args()

    library = os.path.join(RUNTIME, LIBRARY)
    if arguments.check:
        report(f'library: {library} {"present" if os.path.isfile(library) else "missing"}')
        report(f'cuda dlls: {len(glob.glob(os.path.join(CUDA, "*.dll")))} in {CUDA}')
        return 0 if verify() else 1

    source = koharu_runtime(arguments.koharu_root) if arguments.koharu_root else None
    if os.path.isfile(library):
        report(f'library: {library}')
    elif source:
        place(source, library)
        report(f'library linked from {source}')
    else:
        download_library(library)
        report(f'library downloaded to {library}')

    cuda_files = koharu_cuda(arguments.koharu_root) if arguments.koharu_root else []
    if not cuda_files:
        cuda_files = installed_cuda()
    if not cuda_files and arguments.pip_cuda:
        pip_cuda()
        cuda_files = installed_cuda()
    if not cuda_files:
        report('no CUDA DLLs found: pass --koharu-root, --pip-cuda, or install the '
               'nvidia-*-cu13 wheels and pass nothing (site-packages is searched).')
    for path in cuda_files:
        place(path, os.path.join(CUDA, os.path.basename(path)))
    report(f'cuda dlls: {len(glob.glob(os.path.join(CUDA, "*.dll")))} in {CUDA}')

    return 0 if verify() else 1


if __name__ == '__main__':
    raise SystemExit(main())
