"""Rebuild the redistributable, offline 3D demonstration assets."""
from base64 import b64encode
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import cv2
import fast_simplification as simplify
import mujoco as mj
import numpy as np
from PIL import Image

from external import icl
from photos.projection import femur, render, observe, align, SCALE
from photos.cross_section import read
from shape import ROOT, IDS
from volume import slices

HERE = Path(__file__).resolve().parent
VERSION = '0b8773ab17a2472e819ac366cd9f73d4df352435'
MODEL = ROOT/'.local/menagerie/ms_human_700/MS-Human-700.xml'
ATTR = ('Tsang et al. (2016), Imperial College London femur and tibia surface mesh set. '
        'https://doi.org/10.5281/zenodo.167808 CC BY 4.0. Rendered and reduced meshes.')


def write(name, symbol, data, credit):
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
    (HERE/name).write_text(f'// {credit}\nwindow.{symbol} = {payload};\n')


def packed(xyz, faces):
    # Little endian int16 = tenths of millimetres. uint16 face indices are local.
    verts = np.rint(xyz*1e4)
    if not (np.isfinite(verts).all() and abs(verts).max() < 32768 and
            0 <= faces.min() <= faces.max() < len(xyz) <= 65536):
        raise ValueError('Geometry out of range')
    return [b64encode(a.tobytes()).decode('ascii') for a in
            (verts.astype('<i2'), faces.astype('<u2'))]


def reduce_mesh(xyz, faces, triangles):
    if len(faces) > triangles:
        return simplify.simplify(xyz.astype(np.float64), faces.astype(np.int32),
                                 target_count=triangles)
    return xyz, faces


def skeleton():
    model = mj.MjModel.from_xml_path(str(MODEL))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    anchor = lambda name: data.joint(name).xanchor
    origin = (anchor('hip_flexion_r') + anchor('hip_flexion_l'))/2
    points, groups = {}, defaultdict(list)
    for side in ['r', 'l']:
        for k, j in [('hip','hip_flexion'), ('knee','knee_angle'), ('ankle','ankle_angle'),
                     ('shoulder','elv_angle'), ('elbow','elbow_flexion')]:
            points[k+'_'+side] = (anchor(j+'_'+side)-origin)[[1,2,0]].round(7).tolist()
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.type[0] != mj.mjtGeom.mjGEOM_MESH:
            continue
        name = model.body(int(g.bodyid[0])).name
        stem, _, side = name.rpartition('_')
        if stem == 'femur':  # Replaced by a surface fitted to the visible profile.
            continue
        section = {'hand':'forearm', 'ulna':'forearm', 'radius':'forearm',
                   'proximal_row':'forearm', 'humerus':'arm', 'tibia':'shank',
                   'patella':'patella', 'talus':'foot', 'calcn':'foot', 'toes':'foot'}.get(stem)
        key = section+'_'+side if section else ('pelvis' if name in ('pelvis','sacrum') else 'torso')
        idx = g.dataid[0]
        a, b = model.mesh_vertadr[idx], model.mesh_faceadr[idx]
        v = model.mesh_vert[a:a+model.mesh_vertnum[idx]]
        f = model.mesh_face[b:b+model.mesh_facenum[idx]]
        v = v @ data.geom_xmat[i].reshape(3,3).T + data.geom_xpos[i] - origin
        v, f = reduce_mesh(v[:, [1,2,0]], f, 260 if section=='forearm' else 12000)
        groups[key].append((v, f))
    meshes = {}
    for key, items in groups.items():
        starts = np.cumsum([0]+[len(v) for v,_ in items])[:-1]
        meshes[key] = packed(np.vstack([v for v,_ in items]),
                             np.vstack([f+s for s,(_,f) in zip(starts,items)]))
    write('body.js','bodyTemplate',dict(points=points, parts=meshes, revision=VERSION),
          'Adapted MS-Human-700, LNS Group via MuJoCo Menagerie. Reduced, reoriented, regrouped. Apache 2.0, see vendor/MS-Human-700-LICENSE.txt.')
    print('MS-Human-700', len(meshes), 'mesh groups')


def gait():
    a, b = [json.loads((ROOT/'gait'/name).read_text()) for name in ['mechanics.json','example.json']]
    motion = {side:{k:r['mean'] for k,r in rows.items()} for side,rows in a['landmark_position_m'].items()}
    motion.update(pelvis=a['pelvis_displacement_m']['mean'], forces=a['grf_mean_bw'],
                  seconds=a['cycle_duration_s']['mean'], angles=b['angle_mean_deg'],
                  contact=b['contact_fraction'], speed=a['speed_mps'], cycles=a['cycles'])
    write('walk.js','walkCycle',motion,
          'Mundinger & van der Zee, https://doi.org/10.6084/m9.figshare.16530939.v4 CC BY 4.0. Averaged and reoriented. See gait/README.md.')


def aligned_reference(mesh, obs, choice):
    v = align(mesh, obs)['vertices']
    v *= [-1 if choice['x'] else 1, 1, -1 if choice['y'] else 1]
    # Remove the common centre of the transverse slice boundaries (volume.slices).
    _, origin = slices(dict(vertices=v,faces=mesh['faces']), return_origin=True)
    v -= [*origin, v[:,2].max()]
    v = v[:, [0,2,1]] * [1,1,-1] / 1000
    return packed(*reduce_mesh(v, mesh['faces'].astype(int)-1, 2200))


def case_image(mesh):
    # Clean two-tone raster and 100 mm scale, for a small distributable input.
    image, _ = render(mesh)
    grey = np.where(image[:,:,0]>115, 215, 34).astype(np.uint8)
    x, y = 357, 530
    cv2.line(grey, (x,y), (x,y+160), 215, 2)
    for k in range(11):
        u = 13 if k in (0,10) else 7
        cv2.line(grey, (x-u,y+16*k), (x+u,y+16*k), 215, 2)
    return grey


def cases():
    from anatomy.model import fit
    from photos.study import training_rows
    from photos.cross_section import model, predict, score_surface, U, ray_bounds
    training = {key:read(key) for key in IDS}
    train = list(training.values())
    center, W = model(train)
    estimate = fit(training_rows(training))
    cases, truth = {}, {}
    labels = json.loads((ROOT/'photos/scores.json').read_text())['scores']
    for key in icl.IDS:
        mesh = femur(key)
        grey = case_image(mesh)
        obs = observe(cv2.cvtColor(grey,cv2.COLOR_GRAY2RGBA))
        if 'error' in obs:
            raise ValueError(f"{key} {obs['error']}")
        raw = np.array(obs['front'])/obs['heightPx']
        p = predict(raw, center, W, train)
        choice = p[-1]
        length = obs['heightPx']/SCALE
        buf = BytesIO()
        Image.fromarray(grey).save(buf, format='PNG', optimize=True)
        cases[key] = 'data:image/png;base64,'+b64encode(buf.getvalue()).decode('ascii')
        ref = next(x for x in labels if x['id']==key)
        frame = align(mesh, obs)
        A = np.array(obs['orientation']['matrix'])
        xf, yf = A[0,0]<0, A[1,1]<0
        frame['vertices'] *= [-1 if xf else 1, 1, -1 if yf else 1]
        cuts = slices(frame)
        cache = dict(xflip=xf, yflip=yf, length=length, axis=A,
                     side=np.array([[s[:,:,1].min(),s[:,:,1].max()] for s in cuts])/length,
                     rays=np.array([ray_bounds(s,U) for s in cuts])/length)
        s = score_surface(key,cache,p)
        from anatomy import KEYS
        tibia = estimate(p[0]*length,length)['contour'][0][KEYS.index('tibia_r')]
        truth[key] = dict(tibia=ref['tibia']['contour']['truth'],
                          expected=tibia, height=length, iou=s['rays'],
                          mesh=aligned_reference(mesh,obs,choice))
        print(key,round(length,1),round(s['rays'],3),flush=True)
    write('cases.js','studyImages',cases,ATTR)
    write('truth.js','studyTruth',truth,ATTR)


if __name__ == '__main__':
    skeleton()
    gait()
    cases()
