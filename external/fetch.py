"""Fetch the public research assets documented in README.md; never unpack them."""
import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1] / '.local' / 'external'
COMMONS = 'https://upload.wikimedia.org/wikipedia/commons/'
ZENODO = 'https://zenodo.org/api/records/'
FILES = {
    'photos': [
        ('cu-front.jpg', COMMONS + 'd/d2/Femur_-_anterior_view_%28sin%2C_dex%29.jpg',
         3294596, 'ef8fb4ff3ea8d24604afa48b7a878806eb6f6c1acefb5d905d5beb9ffa174562'),
        ('cu-back.jpg', COMMONS + '2/2d/Femur_-_posterior_view_%28sin%2C_dex%29.jpg',
         3928274, '857d19f7d14f9751a440f7053284329fc55fa28edaac6775fd3be252940ba662'),
        ('cu-both.jpg', COMMONS + '9/9a/Femur_-_anterior%2C_posterior.jpg',
         4980001, '37a1ef99742cbf8e6fc53259cde889773b7736e51abeef861d3a1fcfc022b42b'),
    ],
    'icl': [
        ('Readme.txt', ZENODO + '167808/files/Readme.txt/content',
         830, '30b442ba8a3e52c50ea130293c2933c38bd11d205397c89449ae305c89ee2a29'),
        ('femur_3D_surface_meshes.zip', ZENODO + '167808/files/femur_3D_surface_meshes.zip/content',
         52112646, '77eaef4ef950f3183ac95b2b12a27c830de635b7215e2b8faa5cbf7300a7c03d'),
        ('tibia_3D_surface_meshes.zip', ZENODO + '167808/files/tibia_3D_surface_meshes.zip/content',
         101069933, '0942100e2f61a01c42f1a02fc761b385b54d1c5ea4070f588e6f45dd048fde1a'),
    ],
    'athens': [
        ('Long Bone Dataset.zip', ZENODO + '6614647/files/Long%20Bone%20Dataset.zip/content',
         81552941, '4a099947e1b5ddd8581d97bf487c0844fcfcc173dcb0270a4918f21eec8d6fe5'),
    ],
}


def verify(path, size, expected):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if path.stat().st_size != size or digest.hexdigest() != expected:
        raise ValueError(f'Unexpected file size or SHA-256 for {path}')


def fetch(name, url, size, expected, check=False):
    path = ROOT / name
    if check or path.exists():
        verify(path, size, expected)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={'User-Agent': 'Evolution-BoneStudy/1.0 (research)'})
    with urlopen(req, timeout=120) as response:
        with NamedTemporaryFile(dir=ROOT, delete=False) as out:
            tmp = Path(out.name)
            try:
                for chunk in iter(lambda: response.read(1024 * 1024), b''):
                    if out.tell() + len(chunk) > size:
                        raise ValueError(f'Oversized response for {name}')
                    out.write(chunk)
                out.close()
                verify(tmp, size, expected)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', nargs='?', choices=['all', *FILES], default='all')
    parser.add_argument('--check', action='store_true', help='Verify local files without network access')
    args = parser.parse_args()
    for group, files in FILES.items():
        if args.group in ('all', group):
            for entry in files:
                fetch(*entry, check=args.check)
                print('OK', entry[0])
