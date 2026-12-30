"""Reproduce the two photographic checks and the reproducible demo input."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path
import subprocess
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def prepare():
    for key in ('front','back'):
        src = ROOT/'.local/external'/('cu-'+key+'.jpg')
        with Image.open(src) as raw:
            image = ImageOps.exif_transpose(raw).convert('RGBA')
        image.thumbnail((1000,1000),Image.Resampling.LANCZOS)
        (ROOT/'.local'/(key+'.rgba')).write_bytes(image.tobytes())
        if key=='front':
            buf = BytesIO()
            image.convert('RGB').save(buf,format='PNG',optimize=True)
            data = b64encode(buf.getvalue()).decode('ascii')
            (ROOT/'lab/demo.js').write_text(
                '// MAKY.OREL 2019, Charles University, CC0 1.0, resized. See external/README.md.\n'
                'window.demoImage = "data:image/png;base64,' +data+'";\n')
    subprocess.run(['node','photos/test-real.js'],cwd=ROOT,check=True)


if __name__ == '__main__':
    prepare()
