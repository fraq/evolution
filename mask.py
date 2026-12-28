"""Experimental inference from a binary frontal silhouette, without CT at runtime."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from shape import ROOT, N, fit, center


def load_cases():
    src = (ROOT/'shape-data.js').read_text()
    return json.loads(src.split('const experiment = ',1)[1].strip().removesuffix(';'))['cases']


def measure(image, pixel_mm):
    if not np.isfinite(pixel_mm) or pixel_mm <= 0:
        raise ValueError('Expected positive mm per pixel')
    mask = np.array(image.convert('L')) > 127
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows) or len(rows)<N:
        raise ValueError('Provide a white silhouette at least 80 pixels tall on black')
    top, bottom = rows[0], rows[-1]
    if top==0 or bottom==mask.shape[0]-1 or mask[:,[0,-1]].any():
        raise ValueError('Cropped image: keep a black margin')
    h = bottom-top+1
    if len(rows)!=h:
        raise ValueError('Gap in silhouette')
    scan = mask[top+((np.arange(N)+0.5)*h/N).astype(int)]
    bounds = np.column_stack([scan.argmax(1),mask.shape[1]-scan[:,::-1].argmax(1)])
    return center(bounds*pixel_mm), h*pixel_mm


def reconstruct(image, pixel_mm, cases):
    front, length = measure(image,pixel_mm)
    sizes = np.array([c['length'] for c in cases])
    if not sizes.min() <= length <= sizes.max():
        raise ValueError(f'Outside training heights {sizes.min():.2f} to {sizes.max():.2f} mm')
    fit_model = fit(*(np.array([c[k] for c in cases]) for k in ('front','truth','length','tibia')))
    prediction = fit_model(front,length)['ridge']
    side = prediction[:-1].reshape(N,2)
    if np.any(np.diff(side)<=0):
        raise ValueError('Invalid predicted profile')
    return front, side, length, prediction[-1]


def write_obj(path, front, side, length):
    # Elliptical envelope only. No joint surface is estimated.
    m = 32
    with path.open('x') as out:
        print('# mm; elliptical approximation; Fischer doi:10.5281/zenodo.8316730 CC BY-NC-SA 4.0',file=out)
        for i, ((a,b),(c,d)) in enumerate(zip(front,side)):
            for t in np.arange(m)*2*np.pi/m:
                print('v', (a+b+(b-a)*np.cos(t))/2,(c+d+(d-c)*np.sin(t))/2,
                      length*(1-(i+0.5)/N),file=out)
        for i in range(N-1):
            for j in range(m):
                a, b = i*m+j+1, i*m+(j+1)%m+1
                print('f', a,a+m,b+m,b,file=out)
        print('f',*range(1,m+1),file=out)
        print('f',*range(N*m,(N-1)*m,-1),file=out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mask',type=Path)
    parser.add_argument('--mm-per-pixel',type=float,required=True)
    parser.add_argument('--obj',type=Path,required=True)
    args = parser.parse_args()
    with Image.open(args.mask) as image:
        front, side, length, tibia = reconstruct(image,args.mm_per_pixel,load_cases())
    write_obj(args.obj,front,side,length)
    print(f'Femur projection {length:.2f} mm; estimated tibia projection {tibia:.2f} mm. Experimental only.')
