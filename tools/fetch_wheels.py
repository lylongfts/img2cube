# SPDX-License-Identifier: GPL-3.0-or-later
"""Maintainer-only build step. Never shipped with, or run by, the extension."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


VERSION = '4.11.0.86'  # NumPy 1.x (Blender 4.2) and NumPy 2.x, stable CPython ABI
HASHES = {
    'macosx_13_0_arm64': '48128188ade4a7e517237c8e1e11a9cdf5c282761473383e77beb875bb1e61ca',
    'macosx_13_0_x86_64': 'a66c1b286a9de872c343ee7c3553b084244299714ebb50fbdcd76f07ebbe6c81',
    'manylinux_2_17_x86_64.manylinux2014_x86_64': '0e0a27c19dd1f40ddff94976cfe43066fbbe9dfbb2ec1907d66c19caef42a57b',
    'win_amd64': '6c304df9caa7a6a5710b91709dd4786bf20a74d57672b3c31f7033cc638174ca',
}


def fetch():
    directory = Path(__file__).resolve().parents[1] / 'wheels'
    directory.mkdir(exist_ok=True)
    with urlopen(f'https://pypi.org/pypi/opencv-python-headless/{VERSION}/json', timeout=30) as response:
        urls = {item['filename']: item['url'] for item in json.load(response)['urls']}
    for platform, sha in HASHES.items():
        name = f'opencv_python_headless-{VERSION}-cp37-abi3-{platform}.whl'
        path = directory / name
        if path.exists():
            with path.open('rb') as wheel:
                if hashlib.file_digest(wheel, 'sha256').hexdigest() == sha:
                    continue
        temp = path.with_suffix('.part')
        digest = hashlib.sha256()
        try:
            with urlopen(urls[name], timeout=60) as response, temp.open('wb') as file:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    file.write(chunk)
            if digest.hexdigest() != sha:
                raise ValueError(f'Unexpected SHA-256 for {name}')
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == '__main__':
    fetch()
