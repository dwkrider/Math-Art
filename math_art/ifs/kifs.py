# Kaleidoscopic IFS: fractals made by folding space in mirrors.
#
# Part of the Math Art IFS engine (`math_art/ifs/`).  Python + numpy
# only -- no `bpy` -- so the engine imports and self-tests headlessly;
# the registered operator is the Escape-time Fractal generator.
#
# A classic IFS builds a fractal forwards, as copies of copies.  A
# kaleidoscopic IFS (knighty, 2010) runs it backwards: each step folds
# the point into one wedge of a polyhedron's mirror group -- reflecting
# it across the symmetry planes it lies on the wrong side of, so every
# copy of the pattern lands on the one beside a chosen vertex -- then
# scales up about that vertex, which undoes the shrink of the IFS map
# there.  A point is in the fractal to depth n when, after n steps, it
# lies in the seed solid; the distance to the seed, divided by the total
# scale, is a distance estimate to the fractal, which is contoured.
#
# With no rotation the three symmetries give exactly the classic solids:
#
#   TETRA  folds in the planes x + y = 0, x + z = 0, y + z = 0 and scales
#          by 2 about (1, 1, 1): the Sierpinski tetrahedron;
#   CUBE   folds by |x|, |y|, |z| and sorts x >= y >= z, scales by 3 about
#          (1, 1, 1) and moves the middle slab back: the Menger sponge;
#   OCTA   folds by |x|, |y|, |z| and sorts, scales by 2 about (1, 0, 0):
#          the Sierpinski octahedron.
#
# A rotation before the fold, after it, or both, is what makes the
# family: the copies turn a little more at every level, and the solids
# break open into the spiralling, crystalline forms the method is known
# for.  Other scales than the classic ones also change the form.
#
# References:
# - knighty, "Kaleidoscopic (escape time) IFS", FractalForums,
#   Sierpinski gasket board, May 2010
#   (https://www.fractalforums.com/sierpinski-gasket/kaleidoscopic-(escape-time-ifs)/)
#   -- the method.
# - J. E. Hutchinson, "Fractals and self similarity", Indiana University
#   Mathematics Journal 30, 1981 -- the IFS attractor.
# - J. C. Hart, D. J. Sandin and L. H. Kauffman, "Ray tracing
#   deterministic 3-D fractals", Computer Graphics (SIGGRAPH) 23(3),
#   1989, 289-296 -- distance estimation.

import numpy as np

# symmetry -> (classic scale, the vertex the folds gather points to)
SYMMETRIES = {
    'TETRA': (2.0, (1.0, 1.0, 1.0)),
    'CUBE': (3.0, (1.0, 1.0, 1.0)),
    'OCTA': (2.0, (1.0, 0.0, 0.0)),
}

AXES = {'X': (1.0, 0.0, 0.0), 'Y': (0.0, 1.0, 0.0), 'Z': (0.0, 0.0, 1.0),
        'DIAGONAL': (1.0, 1.0, 1.0)}

DEFAULT_ITERATIONS = {'TETRA': 7, 'CUBE': 4, 'OCTA': 6}


def rotation(axis, angle):
    """Rodrigues rotation matrix about `axis` by `angle` radians."""
    u = np.asarray(AXES.get(axis, axis), float)
    u = u / np.linalg.norm(u)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]],
                  [-u[1], u[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _fold(P, symmetry):
    """Fold points (N, 3) in place into the symmetry's wedge."""
    if symmetry == 'TETRA':
        for a, b in ((0, 1), (0, 2), (1, 2)):
            m = P[:, a] + P[:, b] < 0.0
            pa = P[m, a].copy()
            P[m, a] = -P[m, b]
            P[m, b] = -pa
        return P
    np.abs(P, out=P)
    P.sort(axis=1)
    return P[:, ::-1].copy()                 # x >= y >= z


def _seed_distance(P, symmetry):
    """Signed distance (or a lower bound) to the seed solid."""
    if symmetry == 'TETRA':
        V = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)],
                     float)
        return ((-P @ V.T).max(axis=1) - 1.0) / np.sqrt(3.0)
    if symmetry == 'CUBE':
        return np.abs(P).max(axis=1) - 1.0
    return (np.abs(P).sum(axis=1) - 1.0) / np.sqrt(3.0)


def kifs_field(symmetry='TETRA', iterations=None, scale=None,
               pre=None, post=None):
    """field(X, Y, Z): a distance estimate to the kaleidoscopic IFS,
    negative inside.  `pre` and `post` are rotation matrices applied
    before and after each fold (None for none)."""
    s0, vertex = SYMMETRIES[symmetry]
    s = float(scale or s0)
    n = int(iterations or DEFAULT_ITERATIONS[symmetry])
    off = np.asarray(vertex, float) * (s - 1.0)

    def field(X, Y, Z):
        P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(float)
        for _ in range(n):
            if pre is not None:
                P = P @ pre.T
            P = _fold(P, symmetry)
            if post is not None:
                P = P @ post.T
            P = s * P - off
            if symmetry == 'CUBE':
                # the Menger step: the middle slab of z belongs to the
                # copy above it, so move it back
                m = P[:, 2] < -0.5 * off[2]
                P[m, 2] += off[2]
        return (_seed_distance(P, symmetry) * s ** -n).reshape(X.shape)
    return field


def _keep_pieces(verts, tris, fraction):
    """Drop the connected pieces smaller than `fraction` of the biggest
    one: specks the grid only grazed, not parts of the fractal."""
    parent = np.arange(len(verts))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for t in tris:
        a = find(int(t[0]))
        for i in (1, 2):
            b = find(int(t[i]))
            if a != b:
                parent[b] = a
    lab = np.array([find(int(t[0])) for t in tris])
    vals, counts = np.unique(lab, return_counts=True)
    big = vals[counts >= fraction * counts.max()]
    keep = tris[np.isin(lab, big)]
    used = np.unique(keep)
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], remap[keep]


def build_kifs(symmetry='TETRA', iterations=0, scale=0.0, axis='DIAGONAL',
               pre_angle=0.0, post_angle=0.0, res=128, size=2.0,
               shell=1.0, min_piece=0.01):
    """(verts, tris) of a kaleidoscopic IFS, centred, `size` across.
    Angles in radians; 0 iterations or scale picks the classic value.

    Turned copies no longer touch, so at depth n the set is dust finer
    than the grid can hold.  As a ray-marcher does, the surface drawn is
    the level `shell` voxels out from the set, which keeps the dust as
    the beaded filigree it looks like rather than losing it between
    grid points; pieces under `min_piece` of the largest are dropped."""
    try:
        from .voxel import _toolkit, center_fit
    except ImportError:
        from ifs.voxel import _toolkit, center_fit
    pre = rotation(axis, pre_angle) if pre_angle else None
    post = rotation(axis, post_angle) if post_angle else None
    field = kifs_field(symmetry, iterations or None, scale or None,
                       pre, post)
    # the attractor stays inside the seed's circumscribed ball when there
    # is no rotation; turned copies can reach further
    turned = pre is not None or post is not None
    r = 2.0 if turned else 1.05
    if symmetry == 'CUBE' and turned:
        r *= np.sqrt(3.0)
    eps = shell * 2.0 * r / res
    mst = _toolkit()
    V, T = mst.marching_tets(lambda X, Y, Z: field(X, Y, Z) - eps,
                             (-r,) * 3, (r,) * 3, (res,) * 3)
    if not len(T):
        raise ValueError("the fractal came out empty at these settings")
    if min_piece > 0:
        V, T = _keep_pieces(V, T, min_piece)
    return center_fit(V, size / 2.0), T


def _selftest():
    rng = np.random.default_rng(7)
    X = rng.uniform(-1.0, 1.0, (60000, 3))
    # TETRA with no rotation is the Sierpinski tetrahedron: compare with
    # the union of the 4^n half-scale copies built forwards
    n = 3
    V = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)], float)
    copies = [(np.zeros(3), 1.0)]
    for _ in range(n):
        copies = [(c + v * h / 2.0, h / 2) for c, h in copies for v in V]
    inside = np.zeros(len(X), bool)
    for c, h in copies:
        inside |= ((-(X - c) @ V.T).max(axis=1) <= h)
    f = kifs_field('TETRA', n)(X[:, 0], X[:, 1], X[:, 2])
    margin = np.abs(f) > 1e-6
    agree = np.mean((f[margin] <= 0) == inside[margin])
    if agree < 0.999:
        raise AssertionError(f"KIFS tetra vs Sierpinski: {agree:.4f}")
    # CUBE with no rotation is the Menger sponge (the digit rule)
    try:
        from .menger import menger_inside
    except ImportError:
        from ifs.menger import menger_inside
    n = 3
    f = kifs_field('CUBE', n)(X[:, 0], X[:, 1], X[:, 2])
    ins = menger_inside(0.5 * (X + 1.0), 1, n)
    margin = np.abs(f) > 1e-6
    agree = np.mean((f[margin] <= 0) == ins[margin])
    if agree < 0.999:
        raise AssertionError(f"KIFS cube vs Menger: {agree:.4f}")
    # OCTA: the Sierpinski octahedron, built forwards the same way
    O = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                  (0, 0, 1), (0, 0, -1)], float)
    copies = [(np.zeros(3), 1.0)]
    for _ in range(3):
        copies = [(c + v * h / 2.0, h / 2) for c, h in copies for v in O]
    inside = np.zeros(len(X), bool)
    for c, h in copies:
        inside |= np.abs(X - c).sum(axis=1) <= h
    f = kifs_field('OCTA', 3)(X[:, 0], X[:, 1], X[:, 2])
    margin = np.abs(f) > 1e-6
    agree = np.mean((f[margin] <= 0) == inside[margin])
    if agree < 0.999:
        raise AssertionError(f"KIFS octa vs Sierpinski: {agree:.4f}")
    # a rotation changes the form but keeps the symmetry's mesh closed
    Vm, Tm = build_kifs('TETRA', 5, axis='Z', post_angle=0.3, res=64)
    from collections import Counter
    E = Counter()
    for t in Tm:
        for k in range(3):
            a, b = int(t[k]), int(t[(k + 1) % 3])
            E[(min(a, b), max(a, b))] += 1
    if not len(Tm) or any(c != 2 for c in E.values()):
        raise AssertionError("rotated KIFS mesh is not closed")
    if np.abs(Vm).max() > 1.0 + 1e-9:
        raise AssertionError("KIFS exceeds the 2 m cube")
    print(f"kifs: tetra, cube and octa reproduce Sierpinski and Menger; "
          f"rotated mesh closed ({len(Tm)} triangles)")
    print("RESULT: OK")
