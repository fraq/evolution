"""Read Imperial College London surface meshes (DOI 10.5281/zenodo.167808).

Coordinates are unchanged. Faces use one-based indexing, as in shape.sections.
"""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1] / '.local' / 'external'
IDS = tuple(f'C{i:02d}' for i in range(1, 36))
TRIANGLE = np.dtype([('normal', '<3f4'), ('vertices', '<(3,3)f4'), ('attribute', '<u2')])


def _read(path, member):
    with ZipFile(path) as archive:
        raw = archive.read(member)
    count = int.from_bytes(raw[80:84], 'little')
    if not count or len(raw) != 84 + count * TRIANGLE.itemsize:
        raise ValueError(f'Bad binary STL: {member}')
    points = np.frombuffer(raw, TRIANGLE, offset=84)['vertices'].reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError(f'Non-finite vertices: {member}')
    vertices, inv = np.unique(points, axis=0, return_inverse=True)
    return dict(vertices=vertices.astype(float), faces=inv.reshape(-1, 3) + 1)


def load(subject, side='R', folder=ROOT):
    """Return femur and whole shank, including the fibula."""
    if subject not in IDS or side not in ('L', 'R'):
        raise ValueError((subject, side))
    prefix = subject + side
    femur = _read(Path(folder) / 'femur_3D_surface_meshes.zip', prefix + 'FE.stl')
    shank = _read(Path(folder) / 'tibia_3D_surface_meshes.zip', prefix + 'TF.stl')
    return femur, shank


def components(mesh):
    """Yield connected components in descending vertex count."""
    v = mesh['vertices']
    f = mesh['faces'] - 1
    i, j, k = f.T
    edges = (np.r_[i, j], np.r_[j, k])
    graph = coo_matrix((np.ones(2 * len(f), np.uint8), edges), shape=(len(v), len(v)))
    _, labels = connected_components(graph, directed=False)
    for label in np.bincount(labels).argsort()[::-1]:
        keep = labels == label
        index = keep.cumsum()
        yield dict(vertices=v[keep], faces=index[f[keep[i]]])


def check():
    """Validate all 70 legs and report dimensions in the original coordinates."""
    sizes = []
    for subject in IDS:
        for side in ('R', 'L'):
            femur, shank = load(subject, side)
            tibia, fibula = components(shank)
            if len(list(components(femur))) != 1:
                raise ValueError(f'Unexpected femur components: {subject} {side}')
            for part in (femur, tibia, fibula):
                faces = part['faces']
                if faces.min() != 1 or faces.max() != len(part['vertices']):
                    raise ValueError(f'Invalid indices: {subject} {side}')
            spans = np.array([np.ptp(m['vertices'], axis=0) for m in (femur, tibia, fibula)])
            if not (spans[1, 0] > spans[2, 0] and femur['vertices'][:, 2].mean() >
                    tibia['vertices'][:, 2].mean()):
                raise ValueError(f'Unexpected geometry: {subject} {side}')
            sizes.append(spans)
    print(f'{len(IDS)} subjects, {len(sizes)} legs')
    for name, spans in zip(('femur', 'tibia', 'fibula'), np.array(sizes).transpose(1, 0, 2)):
        print(name, 'z span', np.round([min(spans[:, 2]), max(spans[:, 2])], 2))


if __name__ == '__main__':
    check()
