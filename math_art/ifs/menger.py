# Menger-type sponges and Sierpinski solids by recursive subdivision.
#
# Part of the Math Art IFS engine (`math_art/ifs/`).  Python + numpy
# only -- no `bpy` -- so the engine imports and self-tests headlessly;
# the registered operators stay in their flat generator modules.
#
# Each of these is a digit rule: subdivide the cube into 3^3 (or 2^3)
# subcells and keep those whose index vector satisfies a predicate.  The
# Menger sponge keeps cells with at most one coordinate equal to 1 (so
# the centre of a face, and the body centre, are removed); the Vicsek
# cross keeps the opposite.  Writing the rule as a predicate on the digit
# vector, rather than as a hand-listed cell set, is what makes the whole
# family one function.  The same rule in any dimension is Hocking's
# M^n_k (at most k digit-1 coordinates per level); its 4-D sponges are
# sliced by diagonal hyperplanes below, and the 3-D sponges can be
# twisted and given larger holes as solid copies.
#
# The seed solids come from `polyhedra.seeds`: the tetrahedron and
# octahedron here are the same ones the rest of the project uses, and
# were three verbatim copies of one table before.
#
# References:
# - K. Menger, "Allgemeine Raume und Cartesische Raume II", Proceedings
#   of the Amsterdam Academy 29, 1926, pp. 1125-1128.
# - W. Sierpinski, "Sur une courbe cantorienne dont tout point est un
#   point de ramification", Comptes Rendus 160, 1915, pp. 302-305.
# - T. Vicsek, "Fractal models for diffusion controlled aggregation",
#   Journal of Physics A 16, 1983, L647.
# - Rob Hocking, "Three-Dimensional Diagonal Cross-Sections of
#   Four-Dimensional Menger Sponges", Bridges 2023, 291-298 -- the
#   sponges M^n_k by their digit rule, and the slice frame of the
#   hyperplane x + y + z + w = c.

import numpy as np

from .voxel import _FACE_DIRS

try:
    from ..polyhedra.seeds import seed_poly
except ImportError:  # flat import outside the package
    from polyhedra.seeds import seed_poly

# The seed solids are the project's canonical ones, from
# `polyhedra.seeds` -- this module carried a verbatim second copy of the
# same vertices and winding.
_TETRA, _TETRA_F = seed_poly("TETRA")
_OCTA, _OCTA_F = seed_poly("OCTA")

def _grid_rule(kind):
    """Which of the 3x3x3 (or 3x3x1) subcells survive one step."""
    keep = []
    for x in range(3):
        for y in range(3):
            for z in range(3):
                mid = (x == 1, y == 1, z == 1)
                if kind == 'MENGER':
                    ok = sum(mid) < 2
                elif kind == 'VICSEK':
                    ok = sum(mid) >= 2
                elif kind == 'CARPET':
                    ok = z == 0 and not (mid[0] and mid[1])
                elif kind == 'MOSELY':
                    ok = sum(mid) >= 1          # keep all but 8 corners
                elif kind == 'MOSELYL':
                    ok = 1 <= sum(mid) <= 2     # also drop body centre
                elif kind == 'CANTOR':
                    ok = sum(mid) == 0          # keep only the corners
                else:
                    raise ValueError(kind)
                if ok:
                    keep.append((x, y, z))
    return keep


def sponge_cells(kind, level):
    """Occupied unit cells of the level-n grid sponge, as integer
    coordinates in a 3^n grid."""
    rule = _grid_rule(kind)
    cells = [(0, 0, 0)]
    for _ in range(level):
        cells = [(3 * cx + dx, 3 * cy + dy, 3 * cz + dz)
                 for (cx, cy, cz) in cells
                 for (dx, dy, dz) in rule]
    return cells


def build_grid_sponge(kind, level, size=2.0):
    """Watertight exterior surface of a grid sponge: only faces
    between a solid cell and an empty neighbour are emitted, with
    shared vertices."""
    cells = sponge_cells(kind, level)
    occ = set(cells)
    n = 3 ** level
    s = size / n
    off = size / 2.0
    zoff = (size / 2.0 if kind != 'CARPET'
            else s / 2.0)          # carpet: one cell thick, centred
    verts = []
    vid = {}
    faces = []

    def vertex(ix, iy, iz):
        key = (ix, iy, iz)
        i = vid.get(key)
        if i is None:
            i = len(verts)
            vid[key] = i
            verts.append((ix * s - off, iy * s - off, iz * s - zoff))
        return i

    for (cx, cy, cz) in cells:
        for (d, corners) in _FACE_DIRS:
            if (cx + d[0], cy + d[1], cz + d[2]) in occ:
                continue
            faces.append([vertex(cx + a, cy + b, cz + c)
                          for (a, b, c) in corners])
    return verts, faces










def build_corner_sponge(kind, level, size=2.0):
    """Sierpinski tetrahedron / octahedron: recursive half-scale
    copies at the vertices, meeting at points. One closed solid per
    smallest copy."""
    base_v, base_f = ((_TETRA, _TETRA_F) if kind == 'TETRA'
                      else (_OCTA, _OCTA_F))
    centres = [(0.0, 0.0, 0.0)]
    sc = size / 2.0
    for _ in range(level):
        sc /= 2.0
        centres = [(c[0] + v[0] * sc, c[1] + v[1] * sc,
                    c[2] + v[2] * sc)
                   for c in centres for v in base_v]
    verts = []
    faces = []
    for c in centres:
        base = len(verts)
        for v in base_v:
            verts.append((c[0] + v[0] * sc, c[1] + v[1] * sc,
                          c[2] + v[2] * sc))
        for f in base_f:
            faces.append([base + i for i in f])
    return verts, faces


GRID_KINDS = ('MENGER', 'VICSEK', 'CARPET', 'MOSELY', 'MOSELYL',
              'CANTOR')


MAX_LEVEL = {'MENGER': 4, 'VICSEK': 5, 'CARPET': 6,
             'MOSELY': 3, 'MOSELYL': 3, 'CANTOR': 4,
             'TETRA': 6, 'OCTA': 5}


def build_sponge(kind='MENGER', level=3, size=2.0):
    level = min(level, MAX_LEVEL[kind])
    if kind in GRID_KINDS:
        return build_grid_sponge(kind, level, size)
    return build_corner_sponge(kind, level, size)



# --------------------------------------------------------------------
# Twisted and resized sponges: the digit rule as solid copies
# --------------------------------------------------------------------
# A grid sponge is the attractor of one map per kept subcell.  Writing
# the maps out lets two things the grid cannot do: a hole of any size
# (the middle slab `hole` wide instead of a third, the corner cells
# growing to match, so the maps scale unequally along the axes), and a
# turn of every copy about its own centre by `twist` -- compounded
# level by level, so the level-n copies are turned n times.  Turned
# cubes no longer sit on a grid, so the result is solid copies (the IFS
# engine's SOLIDS output) rather than one merged surface.

def sponge_maps(kind='MENGER', hole=1.0 / 3.0, twist=0.0,
                axis=(0.0, 0.0, 1.0)):
    """[(A, b, p)] taking the cube [-1, 1]^3 onto each kept subcell of a
    grid sponge, with a middle slab `hole` wide (1/3 is the classic) and
    each copy turned by `twist` radians about `axis` through its own
    centre."""
    if kind not in GRID_KINDS or kind == 'CARPET':
        raise ValueError(f"{kind} has no twisted form")
    if not 0.0 < hole < 1.0:
        raise ValueError("the hole must be between 0 and the whole cube")
    a = 0.5 * (1.0 - hole)
    width = (a, hole, a)
    start = (0.0, a, a + hole)
    u = np.asarray(axis, float)
    u = u / np.linalg.norm(u)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]],
                  [-u[1], u[0], 0.0]])
    R = np.eye(3) + np.sin(twist) * K + (1.0 - np.cos(twist)) * (K @ K)
    maps = []
    for d in _grid_rule(kind):
        s = np.array([width[k] for k in d])
        c = np.array([2.0 * (start[k] + 0.5 * width[k]) - 1.0 for k in d])
        maps.append((R @ np.diag(s), c, 1.0))
    return maps


def build_twisted_sponge(kind='MENGER', level=3, hole=1.0 / 3.0,
                         twist=0.0, axis=(0.0, 0.0, 1.0), size=2.0):
    """(verts, faces) of a twisted or resized sponge as solid cube
    copies, one per word of `level` maps, centred and `size` across."""
    try:
        from .affine import build_ifs
    except ImportError:
        from ifs.affine import build_ifs
    maps = sponge_maps(kind, hole, twist, axis)
    V, F, _info = build_ifs(maps=maps, output='SOLIDS',
                            depth=max(1, int(level)), seed_solid='CUBE',
                            scale=size / 2.0)
    return V, F


# --------------------------------------------------------------------
# Menger sponges in n dimensions, and 3-D slices of the 4-D ones
# --------------------------------------------------------------------
# Hocking's digit rule: M^n_k is the set of points of [0, 1]^n none of
# whose base-3 digit positions has more than k coordinates with digit 1.
# M^3_1 is the Menger sponge and M^2_1 the carpet; k is Menger's own
# topological dimension.  The slice of the 4-D sponge by the hyperplane
# x + y + z + w = c (in the cube [-1, 1]^4) is parametrised by Hocking's
# orthonormal frame A, so a 3-D point X is the 4-D point A X + c/4 (1,
# 1, 1, 1).
#
# For contouring, the rule is turned into a continuous signed field.  At
# level i, a coordinate sits at fraction u of its level-i cell; its
# margin inside the middle third is min(u - 1/3, 2/3 - u) times the
# cell's width -- positive in the middle third, negative outside, and
# -1/3 of the width at either end of the cell, so it is continuous
# across cells.  A hole at level i needs k + 1 coordinates in their
# middle thirds, so its depth there is the (k+1)-th largest margin; the
# field is the deepest hole over all levels, or the distance outside
# the cube, whichever is larger.  Its zero set is exactly the faces of
# the hole boxes, and it is linear between them, so the contour is
# sharp-edged.

HOCKING_FRAME = 0.5 * np.array([[1.0, 1.0, -1.0],
                                [-1.0, -1.0, -1.0],
                                [1.0, -1.0, 1.0],
                                [-1.0, 1.0, 1.0]])


def menger_inside(T, k, level):
    """Whether points T (N, n) of [0, 1]^n lie in M^n_k to `level`."""
    T = np.asarray(T, float)
    ok = np.all((T >= 0.0) & (T <= 1.0), axis=1)
    for i in range(1, level + 1):
        digit = np.floor(T * 3 ** i).astype(np.int64) % 3
        ok &= (digit == 1).sum(axis=1) <= k
    return ok


def menger_field(T, k, level):
    """Signed field of M^n_k at points T (N, n) of [0, 1]^n: negative in
    the sponge, positive in its holes and outside the cube, zero on the
    faces."""
    T = np.asarray(T, float)
    n = T.shape[1]
    f = np.max(np.maximum(-T, T - 1.0), axis=1)          # the cube
    if k >= n:
        return f
    for i in range(1, level + 1):
        w = 3.0 ** (1 - i)                                # cell width
        u = (T / w) % 1.0
        m = np.minimum(u - 1.0 / 3.0, 2.0 / 3.0 - u) * w
        hole = -np.sort(-m, axis=1)[:, k]                 # (k+1)-th
        f = np.maximum(f, hole)
    return f


def slice_frame(c):
    """(A, b): the 3-D point X is the 4-D point A X + b on the
    hyperplane x + y + z + w = c, in the cube [-1, 1]^4."""
    return HOCKING_FRAME, np.full(4, c / 4.0)


def slice_box(c):
    """A box in slice coordinates holding the slice of [-1, 1]^4."""
    A, b = slice_frame(c)
    corners = np.array([[x, y, z, w] for x in (-1, 1) for y in (-1, 1)
                        for z in (-1, 1) for w in (-1, 1)], float)
    P = (corners - b) @ A                                  # A^T (x - b)
    r = float(np.abs(P).max())
    return -r, r


def menger4_slice_field(k=1, c=0.0, level=2):
    """field(X, Y, Z) of the slice of M^4_k by x + y + z + w = c."""
    A, b = slice_frame(c)

    def field(X, Y, Z):
        P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        x4 = P @ A.T + b
        return menger_field(0.5 * (x4 + 1.0), k, level).reshape(X.shape)
    return field


def build_menger4_slice(k=1, c=0.0, level=2, res=120, size=2.0):
    """(verts, tris) of Hocking's 3-D slice of the 4-D Menger sponge
    M^4_k by the hyperplane x + y + z + w = c, centred, `size` across."""
    if not -4.0 < c < 4.0:
        raise ValueError("the slice misses the hypercube (|c| < 4)")
    try:
        from .voxel import _toolkit, center_fit
    except ImportError:
        from ifs.voxel import _toolkit, center_fit
    lo, hi = slice_box(c)
    pad = 2.0 * (hi - lo) / res
    mst = _toolkit()
    V, T = mst.marching_tets(menger4_slice_field(k, c, level),
                             (lo - pad,) * 3, (hi + pad,) * 3,
                             (res, res, res))
    if not len(T):
        raise ValueError("the slice is empty")
    return center_fit(V, size / 2.0), T


def _selftest():
    # the twisted sponge at the classic hole, untwisted, keeps volume
    # (20/27)^n of the cube and puts its copies on the grid cells
    for n in (1, 2, 3):
        maps = sponge_maps('MENGER')
        vol = 8.0 * sum(abs(np.linalg.det(A)) for A, _b, _p in maps) ** n
        if abs(vol - 8.0 * (20 / 27) ** n) > 1e-12:
            raise AssertionError("sponge volume")
    cells = {tuple(c) for c in sponge_cells('MENGER', 1)}
    centres = {tuple(int(round(1.5 * (b_ + 1.0) - 0.5)) for b_ in b)
               for _A, b, _p in sponge_maps('MENGER')}
    if cells != centres:
        raise AssertionError("the maps miss the grid cells")
    # a twist turns copies but keeps their volume; a larger hole shrinks it
    tw = sponge_maps('MENGER', twist=0.4, axis=(1, 1, 1))
    if abs(sum(abs(np.linalg.det(A)) for A, _b, _p in tw) - 20 / 27) \
            > 1e-12:
        raise AssertionError("twist changed the volume")
    big = sum(abs(np.linalg.det(A)) for A, _b, _p in
              sponge_maps('MENGER', hole=0.5))
    if not big < 20 / 27:
        raise AssertionError("a larger hole should remove more")
    V, F = build_twisted_sponge('MENGER', 2, twist=0.3)
    if len(F) != 6 * 400 or np.abs(V).max() > 1.0 + 1e-9:
        raise AssertionError("twisted sponge mesh")
    # the digit rule in 3-D is the Menger sponge, cell for cell
    lev = 2
    occ = {tuple(c) for c in sponge_cells('MENGER', lev)}
    g = np.array([(i, j, k) for i in range(9) for j in range(9)
                  for k in range(9)], float)
    inside = menger_inside((g + 0.5) / 9.0, 1, lev)
    if {tuple(int(v) for v in p) for p, ok in zip(g, inside) if ok} != occ:
        raise AssertionError("digit rule is not the Menger sponge")
    # ... and the field agrees with it in sign at the cell centres
    f = menger_field((g + 0.5) / 9.0, 1, lev)
    if not np.array_equal(f < 0, inside):
        raise AssertionError("field sign disagrees with the digit rule")
    # Hocking's frame is orthonormal and lies in the hyperplane
    A, _b = slice_frame(0.0)
    if not np.allclose(A.T @ A, np.eye(3)) or \
            not np.allclose(A.sum(axis=0), 0.0):
        raise AssertionError("slice frame")
    # the central slice has octahedral symmetry (Hocking, Prop. 2): the
    # field is unchanged by X -> -X and by every permutation of the four
    # 4-D coordinates, carried into the slice
    rng = np.random.default_rng(3)
    X = rng.uniform(-1.2, 1.2, (4000, 3))
    for k in (1, 2):
        fld = menger4_slice_field(k, 0.0, 2)
        f0 = fld(X[:, 0], X[:, 1], X[:, 2])
        fm = fld(-X[:, 0], -X[:, 1], -X[:, 2])
        P = np.eye(4)[[1, 2, 3, 0]]
        Y = X @ (A.T @ P @ A).T
        fp = fld(Y[:, 0], Y[:, 1], Y[:, 2])
        if not (np.allclose(f0, fm) and np.allclose(f0, fp)):
            raise AssertionError(f"M^4_{k} central slice not symmetric")
    # an off-centre slice keeps only the tetrahedral half: X -> -X fails
    fld = menger4_slice_field(1, 1.0, 2)
    if np.allclose(fld(X[:, 0], X[:, 1], X[:, 2]),
                   fld(-X[:, 0], -X[:, 1], -X[:, 2])):
        raise AssertionError("the c = 1 slice should not be centrally "
                             "symmetric")
    # the central slice of the solid hypercube is an octahedron
    fld = menger4_slice_field(4, 0.0, 1)
    oct_ = np.abs(X @ A.T).max(axis=1) <= 1.0
    if not np.array_equal(fld(X[:, 0], X[:, 1], X[:, 2]) <= 0, oct_):
        raise AssertionError("hypercube slice")
    V, T = build_menger4_slice(2, 0.0, 1, res=48)
    if not len(T):
        raise AssertionError("slice mesh")
    print(f"menger: twisted maps keep (20/27)^n, digit rule = Menger, "
          f"4-D slices symmetric; slice mesh {len(T)} triangles")
    print("RESULT: OK")
