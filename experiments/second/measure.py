"""Generate scalar camera measurements; no test outcomes in this stage."""
from pathlib import Path
import json
import subprocess
import numpy as np
from anatomy.geometry import main_component, diameter
from anatomy.model import SOURCE
from external import icl
from experiments.transfer import REFERENCE
from photos.projection import CACHE, SCALE, femur, render
from shape import IDS, ROOT

HERE = Path(__file__).resolve().parent
BRIDGE = """
const data = require('fs').readFileSync(0);
const {extract} = require('./photos/segment.js');
try {
  const obs = extract({width:+process.argv[1],height:+process.argv[2],data});
  console.log(JSON.stringify({height:obs.heightPx}));
} catch (e) { console.log(JSON.stringify({error:e.message})); }
"""


def camera(mesh, tilt=0, yaw=0, seed=13):
    picture, _ = render(mesh, tilt=tilt, yaw=yaw, seed=seed)
    h, w, _ = picture.shape
    result = subprocess.run(['node', '-e', BRIDGE, str(w),str(h)], cwd=ROOT,
                            input=picture.tobytes(), stdout=subprocess.PIPE, check=True)
    observed = json.loads(result.stdout)
    if 'error' in observed:
        raise ValueError(observed['error'])
    return observed['height']/SCALE


def measure(key):
    mesh = femur(key)
    with np.load(CACHE/(key+'.npz'), allow_pickle=False) as data:
        front = float(data['length'])
    row = dict(id=key, direct=diameter(main_component(mesh)))
    for angle in ([0] if key in IDS else [0,15,-15]):
        row[str(angle)] = dict(
            front=front if angle == 0 else camera(mesh, angle),
            side=camera(mesh, angle, yaw=90, seed=31))
    return row


if __name__ == '__main__':
    rows = []
    for key in [*IDS,*icl.IDS]:
        rows.append(measure(key))
        print(key,flush=True)
    (HERE/'observations.json').write_text(json.dumps(dict(sources=[SOURCE,REFERENCE], rows=rows),
                                                    allow_nan=False,indent=2)+'\n')
