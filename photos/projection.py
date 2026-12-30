"""Simulate calibrated front views, preserving held-out camera pose for scoring only."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import subprocess
import json
import cv2
import numpy as np
from scipy.io import loadmat
from scipy.spatial.transform import Rotation
from shape import ROOT, IDS
from external import icl

HERE = Path(__file__).resolve().parent
SCALE = 1.6  # pixels per mm
CACHE = ROOT/'.local/projections'


def femur(key):
    if key in IDS:
        items = loadmat(ROOT/'.local/vsd/Bones'/(key+'.mat'),simplify_cells=True)['B']
        return next(r['mesh'] for r in items if r['name']=='Femur_R')
    return icl.load(key)[0]


def render(mesh, *, roll=0, tilt=0, yaw=0, distance=None, seed=13):
    """Fixed resolution and scale. The full image origin is not supplied to the estimator."""
    w,h = (1000,1000) if roll else (400,960)
    v = mesh['vertices']
    v = v - (v.min(0)+v.max(0))/2
    v = Rotation.from_euler('xyz',[tilt,roll,yaw], degrees=True).apply(v)
    xy = v[:,[0,2]]*np.array([SCALE,-SCALE])
    if distance:
        xy *= (distance/(distance+v[:,1:2]))
    xy += [w/2,h/2]
    if not ((xy>1).all() and (xy<[w-1,h-1]).all()):
        raise ValueError('Synthetic object outside sensor')
    # Render the union of projected facets with subpixel vertices.
    mask = np.zeros((h,w),np.uint8)
    pts = np.round((xy-.5)*16).astype(np.int32)
    for tri in pts[mesh['faces'].astype(int)-1]:
        cv2.fillConvexPoly(mask,tri,255,shift=4)
    t = cv2.GaussianBlur(mask.astype(np.float32)/255,(5,5),.85)[:,:,None]
    light = np.linspace(.92,1.08,w,dtype=np.float32)[None,:,None]
    rng = np.random.default_rng(seed)
    color = (1-t)*[31,36,39]+t*[207,185,158]
    rgb = np.clip(color*light+rng.normal(0,2.0,(h,w,3)),0,255).astype(np.uint8)
    image = cv2.cvtColor(rgb,cv2.COLOR_RGB2RGBA)
    return image, dict(vertices=v,faces=mesh['faces'])


def observe(image):
    h,w,_ = image.shape
    with NamedTemporaryFile(suffix='.rgba') as tmp:
        tmp.write(image.tobytes())
        tmp.flush()
        out = subprocess.check_output(['node',str(HERE/'read.cjs'),tmp.name,str(w),str(h)])
    return json.loads(out)


def align(mesh, obs):
    # Rotate target using only the 2D silhouette transform, with y up in the volume.
    m = np.array(obs['orientation']['matrix'])
    v = mesh['vertices'].copy()
    v[:,[0,2]] = (v[:,[0,2]]*[1,-1]) @ m.T * [1,-1]
    return dict(vertices=v,faces=mesh['faces'])


def render_case(key, config=None):
    image, mesh = render(femur(key),**(config or {}))
    obs = observe(image)
    if 'error' in obs:
        return obs, None
    return obs,align(mesh,obs)


if __name__ == '__main__':
    for key in IDS+list(icl.IDS):
        obs,target=render_case(key)
        if target is None:
            print(key,obs,flush=True)
            continue
        print(key,round(obs['heightPx']/SCALE,1),obs['orientation']['rotationDeg'],
              obs['orientation']['reflected'],obs['orientation']['confidence'],flush=True)
