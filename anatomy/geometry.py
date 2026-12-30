"""3-D reference measurements only. Never pass their landmarks to the image model."""
import numpy as np
from numpy.linalg import norm
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

DIAMETERS = {
    'femur_l': 'Femur_L', 'tibia_r': 'Tibia_R', 'tibia_l': 'Tibia_L',
    'fibula_r': 'Fibula_R', 'calcaneus_r': 'Calcaneus_R', 'talus_r': 'Talus_R',
    'patella_r': 'Patella_R',
}
KEYS = ('hip_width', 'pelvis_width', 'thigh', 'shank', *DIAMETERS)


def main_component(mesh):
    """Ignore disconnected accessory ossicles. Input faces are indexed from 1."""
    v = np.asarray(mesh['vertices'], float)
    f = mesh['faces'].astype(int) - 1
    edges = f.ravel(), np.roll(f, 1, axis=1).ravel()
    graph = coo_matrix((np.ones(f.size), edges), shape=(len(v), len(v)))
    count, labels = connected_components(graph, directed=False)
    if count == 1:
        return v
    return v[labels == np.bincount(labels).argmax()]


def diameter(v):
    """Exact longest chord between mesh vertices, invariant to rigid motion."""
    return float(pdist(v[ConvexHull(v).vertices]).max())


def unit(v):
    return v / norm(v)


def axis(v, toward):
    u = np.linalg.eigh(np.cov(v.T))[1][:, -1]
    return u if u @ toward > 0 else -u


def sphere(points):
    origin = points.mean(0)
    p = points - origin
    center = np.linalg.lstsq(np.c_[2*p, np.ones(len(p))], (p*p).sum(1), rcond=None)[0][:3]
    return center + origin, norm(p-center, axis=1).mean()


def head_center(v, u):
    """Fit the dominant proximal sphere by deterministic 4-point sampling, then trim."""
    h = v @ u
    length = np.ptp(h)
    cap = v[h >= h.max() - .22*length]
    # Searching in normalised coordinates makes thresholds independent of units.
    base = cap.mean(0)
    p = (cap - base) / length
    rng = np.random.default_rng(42)
    sel = rng.integers(len(p), size=(2048, 4))
    a = p[sel[:, 0]]
    d = p[sel[:, 1:]] - a[:, None]
    valid = np.abs(np.linalg.det(d)) > 1e-6
    d = d[valid]
    rel = np.linalg.solve(2*d, (d*d).sum(-1)[..., None])[..., 0]
    radii = norm(rel, axis=1)
    centers = a[valid] + rel
    keep = (radii > .035) & (radii < .075)
    centers, radii = centers[keep], radii[keep]
    if not len(centers):
        raise ValueError('No candidate femoral head sphere')
    sample = p[rng.choice(len(p), min(2000, len(p)), replace=False)]
    from scipy.spatial.distance import cdist
    score = np.sum(abs(cdist(centers, sample) - radii[:, None]) < .0025, axis=1)
    c, r = centers[score.argmax()], radii[score.argmax()]
    for tol in [.004, .003, .0025, .0025]:
        mask = abs(norm(p - c, axis=1) - r) < tol
        c, r = sphere(p[mask])
    return c*length + base


def tip(v, along, depth):
    h = v @ along
    return v[h > h.max() - depth].mean(0)


def landmarks(bones, side='R'):
    """Return proxies in native VSD coordinates (works with reflected coordinates)."""
    if side not in ('R', 'L'):
        raise ValueError('side must be R or L')
    f, t, b = [main_component(bones[s+'_'+side]) for s in ('Femur', 'Tibia', 'Fibula')]
    up = f.mean(0)-t.mean(0)
    u = axis(f, up)
    h = f @ u
    size = np.ptp(h)
    hip = head_center(f, u)
    # Estimate transverse orientation in the distal epiphysis, in a plane normal
    # to the long axis. Use fibula only to label medial and lateral endpoints.
    distal = f[h < h.min() + .135*size]
    xy = distal - np.outer(distal @ u, u)
    lateral = axis(xy, b.mean(0)-t.mean(0))
    band = distal[distal @ u > h.min() + .035*size]
    med, lat = [tip(band, sign*lateral, .004*size) for sign in (-1, 1)]
    down = axis(t, -up)
    mal_m, mal_l = [tip(v, down, .005*size) for v in (t, b)]
    return dict(hip=hip, knee=(med+lat)/2, ankle=(mal_m+mal_l)/2,
                epicondyle_medial=med, epicondyle_lateral=lat,
                malleolus_medial=mal_m, malleolus_lateral=mal_l)


def measurements(bones):
    right = landmarks(bones)
    left = landmarks(bones, 'L')
    pelvis = [main_component(bones[k]) for k in ('Hip_R', 'Hip_L')]
    transverse = unit(pelvis[1].mean(0)-pelvis[0].mean(0))
    return dict(
        hip_width=norm(left['hip']-right['hip']),
        pelvis_width=np.ptp(np.concatenate(pelvis) @ transverse),
        thigh=norm(right['hip']-right['knee']),
        shank=norm(right['knee']-right['ankle']),
        **{key: diameter(main_component(bones[name])) for key, name in DIAMETERS.items()},
    )
