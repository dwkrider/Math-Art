# A three-dimensional Truchet tile: the batwing cube.
#
# Alan Schoen's batwing is a triply periodic minimal surface whose cubic
# unit cell is built from eight small cubes, each the mirror image of its
# neighbours.  One small cube -- an octant of the cell -- is the tile.  It
# is symmetric under inversion through its centre, so of the eight ways to
# reflect it in the three axis planes only four are distinct, and those
# four orientations are the 3-D Truchet tiles of Lord and Ranganathan.
#
# Where two tiles meet across a face, the surface's trace on that face
# must agree.  A mirror join (the neighbour reflected in the shared face)
# agrees exactly, because the cell is built that way.  A translation join
# (the neighbour the same way round) only nearly agrees: Ken Brakke notes
# that opposite faces of the small cube "almost match under translation",
# with a small gap.  So a block of tiles is fixed by one choice per lattice
# plane -- mirror or translation -- and every cell's orientation follows
# from the parity of mirror planes crossed to reach it along each axis.
# The choices along each axis form a binary word, as in hitomezashi
# stitching: all mirrors is Schoen's batwing itself, all translations a
# stack of identical cubes, and anything between a new periodic or
# aperiodic arrangement.  (Requiring every face to match forces this form:
# a reflection that changes along a face would put a mirrored trace
# against an unmirrored one.)
#
# Translation seams are closed by snapping: each side's boundary vertices
# move halfway to the other side's boundary curve, and the move fades out
# smoothly over a third of the tile, so the seam closes to within the
# sampling and the surface stays smooth.  The gap before and after is
# reported.
#
# Pure Python + NumPy; the tile comes from the batwing cell in
# minsurf/fecells.py (Brakke's Surface Evolver data, batwingadj.fe).
#
# References:
# - Alan H. Schoen, "Infinite periodic minimal surfaces without
#   self-intersections", NASA Technical Note TN D-5541 (1970) -- the
#   batwing surface.
# - E. A. Lord and S. Ranganathan, "Truchet Tilings and their
#   Generalisations", Resonance 11(6) (2006), 42-50 -- the batwing cube
#   as a three-dimensional Truchet tile.
# - Kenneth A. Brakke, "Triply Periodic Minimal Surfaces - Batwing
#   Family", Surface Evolver examples,
#   https://kenbrakke.com/evolver/examples/periodic/batwing.html -- the
#   cell data and the near-match of opposite faces.

import random

import numpy as np

_TILES = {}


def octant_tile(res=16):
    """(V, faces) of the batwing surface inside the small cube [0, 1]^3:
    one eighth of Schoen's cubic cell [-1, 1]^3."""
    if res in _TILES:
        return _TILES[res]
    try:
        from ..minsurf.plateau import fe_cell_build
    except ImportError:                       # flat import outside the package
        from minsurf.plateau import fe_cell_build
    V, Q = fe_cell_build('SCHOEN_BATWING', 1, res, 1.0, 0.0)
    V = np.asarray(V, float)
    keep = [list(q) for q in Q if np.all(V[list(q)].mean(axis=0) > 0)]
    used = sorted({i for q in keep for i in q})
    remap = {old: new for new, old in enumerate(used)}
    tile = (V[used].copy(), [[remap[i] for i in q] for q in keep])
    _TILES[res] = tile
    return tile


def face_boundary(V, faces, tol=1e-7):
    """{(axis, side): array of boundary edges (i, j)} -- the surface's
    trace on each face of the unit cube."""
    count = {}
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            e = (min(a, b), max(a, b))
            count[e] = count.get(e, 0) + 1
    out = {(a, s): [] for a in range(3) for s in (0, 1)}
    for (i, j), c in count.items():
        if c != 1:
            continue
        for a in range(3):
            for s in (0, 1):
                if abs(V[i, a] - s) < tol and abs(V[j, a] - s) < tol:
                    out[(a, s)].append((i, j))
    return {k: np.array(v, int).reshape(-1, 2) for k, v in out.items()}


def orientations(words):
    """Per-axis signs from the plane words: sign[a][i] for cell i along
    axis a, flipping at every mirror plane (bit 1)."""
    out = []
    for w in words:
        s = [1]
        for bit in w:
            s.append(-s[-1] if bit else s[-1])
        out.append(s)
    return out


def _nearest_on_segments(P, A, B):
    """For points P (n, d), the nearest points on segments A-B (m, d)."""
    if not len(A):
        return P.copy()
    D = B - A
    L2 = np.maximum((D * D).sum(axis=1), 1e-30)
    t = ((P[:, None, :] - A[None]) * D[None]).sum(axis=2) / L2[None]
    t = np.clip(t, 0.0, 1.0)
    Q = A[None] + t[..., None] * D[None]
    d2 = ((Q - P[:, None, :]) ** 2).sum(axis=2)
    k = np.argmin(d2, axis=1)
    return Q[np.arange(len(P)), k]


def _seam_gap(PA, eA, PB, eB):
    """Largest distance from a boundary vertex on either side to the
    other side's boundary curve (a Hausdorff distance)."""
    g = 0.0
    for P, E, Q in ((PA, eB, PB), (PB, eA, PA)):
        if len(P) and len(E):
            N = _nearest_on_segments(P, Q[E[:, 0]], Q[E[:, 1]])
            g = max(g, float(np.linalg.norm(N - P, axis=1).max()))
    return g


def block(n=(3, 3, 3), words=None, res=16, snap=True, falloff=0.35):
    """Assemble an n0 x n1 x n2 block of batwing tiles.

    `words` is three bit lists, one per axis, of length n_a - 1: bit 1 makes
    that lattice plane a mirror join, 0 a translation join.  Returns a dict
    with V, faces, cell (per-face cell index), orient (per-face orientation
    class 0-3), gap_before, gap_after (largest translation-seam gaps)."""
    n = tuple(int(x) for x in n)
    if words is None:
        words = [[1] * (k - 1) for k in n]
    words = [list(w)[:k - 1] + [1] * max(0, k - 1 - len(w))
             for w, k in zip(words, n)]
    sign = orientations(words)
    TV, TF = octant_tile(res)
    TB = face_boundary(TV, TF)
    nv = len(TV)
    cells = [(i, j, k) for i in range(n[0]) for j in range(n[1])
             for k in range(n[2])]
    V = np.zeros((len(cells) * nv, 3))
    faces, cell_of, orient = [], [], []
    where = {}
    for c, ijk in enumerate(cells):
        g = np.array([sign[a][ijk[a]] for a in range(3)], float)
        P = TV.copy()
        for a in range(3):
            if g[a] < 0:
                P[:, a] = 1.0 - P[:, a]
        V[c * nv:(c + 1) * nv] = P + np.array(ijk, float)
        flip = int(np.prod(g)) < 0
        for f in TF:
            ff = [c * nv + i for i in f]
            faces.append(ff[::-1] if flip else ff)
            cell_of.append(c)
        # orientation class: g up to the tile's inversion symmetry
        key = tuple(g) if g[0] > 0 else tuple(-g)
        orient.extend([_CLASS[key]] * len(TF))
        where[ijk] = (c, g)

    def side_data(ijk, a, side):
        """Global boundary vertices and edges of a cell's face at its
        local side (0 low, 1 high) along axis a."""
        c, g = where[ijk]
        s = side if g[a] > 0 else 1 - side      # tile face that lands there
        E = TB[(a, s)] + c * nv
        idx = np.unique(E)
        return idx, E

    seams = []
    for a in range(3):
        for p in range(n[a] - 1):
            if words[a][p]:
                continue
            for ijk in cells:
                if ijk[a] != p:
                    continue
                nb = list(ijk)
                nb[a] += 1
                seams.append((a, tuple(ijk), tuple(nb)))
    gap_before = 0.0
    moves = []
    for a, lo, hi in seams:
        iL, eL = side_data(lo, a, 1)
        iR, eR = side_data(hi, a, 0)
        gap_before = max(gap_before, _seam_gap(V[iL], _local(eL, iL),
                                               V[iR], _local(eR, iR)))
        if not snap:
            continue
        for idx, oe in ((iL, eR), (iR, eL)):
            Pn = _nearest_on_segments(V[idx], V[oe[:, 0]], V[oe[:, 1]])
            d = 0.5 * (Pn - V[idx])
            d[:, a] = 0.0
            moves.append((a, idx, d))
    if snap and moves:
        V0 = V.copy()
        disp = np.zeros_like(V)
        for a, idx, d in moves:
            c = idx[0] // nv
            rng_ = slice(c * nv, (c + 1) * nv)
            U = V0[rng_]
            plane = V0[idx[0], a]
            t = np.abs(U[:, a] - plane) / falloff
            w = np.where(t < 1, (1 - t) ** 2 * (1 + 2 * t), 0.0)
            near = np.argmin(((U[:, None, :] - V0[idx][None]) ** 2)
                             .sum(axis=2), axis=1)
            disp[rng_] += w[:, None] * d[near]
        # vertices on a cell face stay on it
        on_face = np.abs(V0 - np.round(V0)) < 1e-7
        disp[on_face] = 0.0
        # ... except along the seam's own plane, where the seam moves them
        for a, idx, d in moves:
            for b in range(3):
                if b != a:
                    stay = on_face[idx, b]
                    d[stay, b] = 0.0
            disp[idx] = d
        V = V0 + disp
    gap_after = 0.0
    for a, lo, hi in seams:
        iL, eL = side_data(lo, a, 1)
        iR, eR = side_data(hi, a, 0)
        gap_after = max(gap_after, _seam_gap(V[iL], _local(eL, iL),
                                             V[iR], _local(eR, iR)))
    return dict(V=V, faces=faces, cell=cell_of, orient=orient,
                gap_before=gap_before, gap_after=gap_after,
                seams=len(seams), words=words)


_CLASS = {(1.0, 1.0, 1.0): 0, (1.0, -1.0, 1.0): 1, (1.0, 1.0, -1.0): 2,
          (1.0, -1.0, -1.0): 3}


def _local(E, idx):
    """Edges re-indexed into the vertex list idx."""
    pos = {v: i for i, v in enumerate(idx)}
    return np.array([[pos[a], pos[b]] for a, b in E], int).reshape(-1, 2)


def weld(V, faces, decimals=6):
    """Merge coincident vertices (the mirror seams)."""
    key = np.round(V, decimals)
    index = {}
    remap = np.empty(len(V), int)
    out = []
    for i, k in enumerate(map(tuple, key)):
        if k not in index:
            index[k] = len(out)
            out.append(V[i])
        remap[i] = index[k]
    F = []
    for f in faces:
        g = [int(remap[i]) for i in f]
        g = [v for j, v in enumerate(g) if v != g[j - 1]]
        if len(g) >= 3:
            F.append(g)
    return np.array(out), F


def random_words(n, seed=0, chance=0.5):
    rng = random.Random(seed)
    return [[1 if rng.random() < chance else 0 for _ in range(k - 1)]
            for k in n]


def parse_word(text, length):
    """Bits from a word: '1' or 'M' a mirror plane, '0' or 'T' a
    translation; repeated to the length needed."""
    bits = [1 if ch in '1Mm' else 0 for ch in text if ch in '01MmTt']
    if not bits:
        bits = [1]
    return [bits[i % len(bits)] for i in range(length)]


def _selftest():
    import time
    t0 = time.time()
    TV, TF = octant_tile(12)
    # the tile fills the small cube and is symmetric under inversion
    if TV.min() < -1e-9 or TV.max() > 1 + 1e-9:
        raise AssertionError("tile leaves the unit cube")
    inv = 1.0 - TV
    d = np.sqrt(((inv[:, None, :] - TV[None]) ** 2).sum(axis=2)).min(axis=1)
    if d.max() > 1e-9:
        raise AssertionError(f"tile not centrally symmetric ({d.max():.2e})")
    TB = face_boundary(TV, TF)
    if any(len(e) == 0 for e in TB.values()):
        raise AssertionError("a cube face carries no trace")
    # Schoen's cell: all mirror joins -- seams coincide exactly
    B = block((2, 2, 2), None, 12)
    if B['seams'] or B['gap_after'] > 0:
        raise AssertionError("mirror joins report a gap")
    W, F = weld(B['V'], B['faces'])
    if len(W) >= len(B['V']):
        raise AssertionError("mirror seams did not weld")
    # translation joins nearly match (Brakke), and snapping closes them
    B = block((3, 1, 1), [[0, 0], [], []], 12, snap=False)
    if not 0.005 < B['gap_before'] < 0.2:
        raise AssertionError(f"translation gap {B['gap_before']:.4f}")
    S = block((3, 1, 1), [[0, 0], [], []], 12, snap=True)
    if S['gap_after'] > 0.25 * S['gap_before']:
        raise AssertionError(f"snapping left {S['gap_after']:.4f} of "
                             f"{S['gap_before']:.4f}")
    # orientations: four classes appear in a mixed block
    M = block((3, 3, 3), [[1, 0], [0, 1], [1, 1]], 8)
    if len(set(M['orient'])) != 4:
        raise AssertionError("expected all four tile orientations")
    if orientations([[1, 0, 1]])[0] != [1, -1, -1, 1]:
        raise AssertionError("orientation parity")
    print(f"truchet3d: batwing tile ({len(TF)} faces) centrally symmetric, "
          f"mirror seams exact, translation gap {B['gap_before']:.4f} -> "
          f"{S['gap_after']:.4f} after snapping, 4 orientations "
          f"({time.time() - t0:.1f} s)")
    print("RESULT: OK")
