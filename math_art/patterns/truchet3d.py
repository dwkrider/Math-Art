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
# stitching: all mirrors is Schoen's batwing itself; all translations a
# stack of identical cubes, which is near Brakke's "pseudobatwing" (a
# different minimal surface whose whole cell is a module of almost the
# same shape -- Lord and Ranganathan call the difference imperceptible --
# but not equal to it, hence the snapped seams); and anything between a
# new periodic or aperiodic arrangement, Mackay's observation that the
# module generates infinitely many surfaces.  (Requiring every face to match forces this form:
# a reflection that changes along a face would put a mirrored trace
# against an unmirrored one.)
#
# Translation seams are closed by snapping: each side's boundary vertices
# move halfway to the other side's boundary curve, and the move fades out
# smoothly over a third of the tile, so the seam closes to within the
# sampling and the surface stays smooth.  The gap before and after is
# reported.
#
# Pure Python + NumPy; the tile is the batwing cell built by
# minsurf/plateau.py from the fundamental patch recorded in
# minsurf/fecells.py (Brakke's Surface Evolver data, batwingadj.fe).
# That patch is a quadrilateral -- arcs on the mirrors x = 0, y = x and
# y + z = 1 and a straight edge on the half-turn axis x = z, y = 1/2 --
# and, as in Brakke's datafile, its mirror arcs are left free to slide in
# their planes while the area is minimised.
#
# References:
# - E. A. Lord and A. L. Mackay, "Periodic minimal surfaces of cubic
#   symmetry", Current Science 85(3) (2003), 346-362 -- Schoen's batwing
#   as the surface Pa, (Im3m) efI, genus 25 per cubic cell.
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
    one eighth of Schoen's cubic cell.  `res` sets
    the fundamental patch's boundary samples (3 res of them); the patch
    is laid down 96 times, so the cell is built here rather than through
    fe_cell_build, which coarsens 96-copy cells to keep the whole-cell
    triangle count down."""
    if res in _TILES:
        return _TILES[res]
    try:
        from ..minsurf.plateau import fe_cell_patch, fe_cell_assemble
    except ImportError:                       # flat import outside the package
        from minsurf.plateau import fe_cell_patch, fe_cell_assemble
    m = 3 * int(res)
    P, Q = fe_cell_patch('SCHOEN_BATWING', m=m, rings=max(4, m // 6))
    got = fe_cell_assemble('SCHOEN_BATWING', np.asarray(P, float), Q)
    if got is None:
        raise ValueError("the batwing cell did not assemble")
    V, Q = np.asarray(got[0], float), got[1]
    lo, hi = V.min(axis=0), V.max(axis=0)
    V = (V - 0.5 * (lo + hi)) * (2.0 / float(np.max(hi - lo)))
    V[np.abs(V) < 1e-9] = 0.0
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
        # ends of the trace on a cube edge: one side can run a short way
        # along the edge where the other just touches it, so halving the
        # distance never closes them.  Both sides' points on each edge
        # line collapse to one common point instead (welded later).
        edge_target = {}
        for idx in (iL, iR):
            P = V[idx]
            on = np.abs(P - np.round(P)) < 1e-7
            on[:, a] = False
            for r in np.nonzero(on.any(axis=1))[0]:
                axes = tuple(int(x) for x in np.nonzero(on[r])[0])
                line = (axes, tuple(np.round(P[r, list(axes)], 6)))
                edge_target.setdefault(line, []).append(P[r])
        for idx, oe in ((iL, eR), (iR, eL)):
            P = V[idx]
            Pn = _nearest_on_segments(P, V[oe[:, 0]], V[oe[:, 1]])
            d = 0.5 * (Pn - P)
            on = np.abs(P - np.round(P)) < 1e-7
            on[:, a] = False
            for r in np.nonzero(on.any(axis=1))[0]:
                axes = tuple(int(x) for x in np.nonzero(on[r])[0])
                line = (axes, tuple(np.round(P[r, list(axes)], 6)))
                pts = edge_target[line]
                d[r] = np.mean(pts, axis=0) - P[r]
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
        seam_d = {}
        for a, idx, d in moves:
            for b in range(3):
                if b != a:
                    stay = on_face[idx, b]
                    d[stay, b] = 0.0
            for i, dv in zip(idx, d):
                seam_d.setdefault(int(i), []).append(dv)
        # every copy of a point (cells meeting across mirror seams share
        # it) moves together, so mirror seams stay exact
        groups = {}
        for i in seam_d:
            groups.setdefault(tuple(np.round(V0[i], 6)), []).append(i)
        key = np.round(V0, 6)
        index = {}
        for i, k in enumerate(map(tuple, key)):
            if k in groups:
                index.setdefault(k, []).append(i)
        for k, members in groups.items():
            dv = np.mean([v for i in members for v in seam_d[i]], axis=0)
            for i in index[k]:
                disp[i] = dv
        V = V0 + disp
    gap_after = 0.0
    for a, lo, hi in seams:
        iL, eL = side_data(lo, a, 1)
        iR, eR = side_data(hi, a, 0)
        gap_after = max(gap_after, _seam_gap(V[iL], _local(eL, iL),
                                             V[iR], _local(eR, iR)))
    # The tile edges: the surface's trace on every cube face, drawn once
    # per face -- each cell's low face along each axis, and the high face
    # of the last cell -- so a join shared by two cells is not doubled.
    traces = []
    for ijk in cells:
        for a in range(3):
            sides = (0, 1) if ijk[a] == n[a] - 1 else (0,)
            for side in sides:
                _idx, E = side_data(ijk, a, side)
                traces.extend(V[ch] for ch in _chains(E))
    return dict(V=V, faces=faces, cell=cell_of, orient=orient,
                gap_before=gap_before, gap_after=gap_after,
                seams=len(seams), words=words, traces=traces)


def _chains(E):
    """Edges (k, 2) chained into vertex-index polylines, open or closed
    (a closed one repeats its first index at the end)."""
    adj = {}
    for a, b in np.asarray(E, int).reshape(-1, 2):
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    used, out = set(), []
    ends = [v for v, nb in adj.items() if len(nb) != 2]
    for start in ends + list(adj):
        for nxt in adj[start]:
            if (min(start, nxt), max(start, nxt)) in used:
                continue
            ch = [start]
            prev, cur = start, nxt
            used.add((min(prev, cur), max(prev, cur)))
            while True:
                ch.append(cur)
                if cur == start or len(adj[cur]) != 2:
                    break
                a, b = adj[cur]
                nxt2 = b if a == prev else a
                e = (min(cur, nxt2), max(cur, nxt2))
                if e in used:
                    break
                used.add(e)
                prev, cur = cur, nxt2
            if len(ch) >= 2:
                out.append(np.array(ch, int))
    return out


_CLASS = {(1.0, 1.0, 1.0): 0, (1.0, -1.0, 1.0): 1, (1.0, 1.0, -1.0): 2,
          (1.0, -1.0, -1.0): 3}


def _local(E, idx):
    """Edges re-indexed into the vertex list idx."""
    pos = {v: i for i, v in enumerate(idx)}
    return np.array([[pos[a], pos[b]] for a, b in E], int).reshape(-1, 2)


def weld(V, faces, decimals=6, keep=None):
    """Merge coincident vertices (mirror seams, and the collapsed ends of
    translation seams); faces that collapse are dropped.  With `keep`, a
    per-face list, returns (V, faces, keep) filtered alike."""
    key = np.round(V, decimals)
    index = {}
    remap = np.empty(len(V), int)
    out = []
    for i, k in enumerate(map(tuple, key)):
        if k not in index:
            index[k] = len(out)
            out.append(V[i])
        remap[i] = index[k]
    F, K = [], []
    for n, f in enumerate(faces):
        g = [int(remap[i]) for i in f]
        g = [v for j, v in enumerate(g) if v != g[j - 1]]
        if len(g) >= 3:
            F.append(g)
            if keep is not None:
                K.append(keep[n])
    if keep is not None:
        return np.array(out), F, K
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
    # the centre is a smooth point of the surface: the twelve patch
    # corners meeting there close up to 360 degrees.  A cone (454 when the
    # recorded arcs were pinned) shows as a pinch in every opening.
    c = int(np.argmin(np.linalg.norm(TV - 0.5, axis=1)))
    if np.linalg.norm(TV[c] - 0.5) > 1e-9:
        raise AssertionError("the tile misses its centre")
    turn = 0.0
    for f in TF:
        for k in range(1, len(f) - 1):
            t = (f[0], f[k], f[k + 1])
            if c in t:
                i = t.index(c)
                a = TV[t[(i + 1) % 3]] - TV[c]
                b = TV[t[(i + 2) % 3]] - TV[c]
                turn += np.degrees(np.arccos(np.clip(
                    a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))
    if abs(turn - 360.0) > 8.0:
        raise AssertionError(f"cone at the tile centre ({turn:.1f} deg)")
    TB = face_boundary(TV, TF)
    if any(len(e) == 0 for e in TB.values()):
        raise AssertionError("a cube face carries no trace")
    # watertight inside: every free edge lies on a face of the cube
    count = {}
    for f in TF:
        for i in range(len(f)):
            e = (min(f[i], f[(i + 1) % len(f)]), max(f[i], f[(i + 1) % len(f)]))
            count[e] = count.get(e, 0) + 1
    free = {e for e, c in count.items() if c == 1}
    on_faces = {tuple(e) for E in TB.values() for e in E.tolist()}
    if free - on_faces:
        raise AssertionError(f"{len(free - on_faces)} free edges inside "
                             f"the tile")
    # Schoen's cell: all mirror joins -- seams coincide exactly
    B = block((2, 2, 2), None, 12)
    if B['seams'] or B['gap_after'] > 0:
        raise AssertionError("mirror joins report a gap")
    W, F = weld(B['V'], B['faces'])
    if len(W) >= len(B['V']):
        raise AssertionError("mirror seams did not weld")
    # translation joins nearly match -- Brakke measures gaps "of about
    # .02" -- and snapping closes them.  His cell has side 1 (the patch
    # reaches (0, 1/2, 0)); ours is rescaled to side 2, so his figure is
    # half of ours.  The measure is resolution-stable for a well-recorded
    # loop (0.0377 at res 12, 20 and 32); a gap several times Brakke's
    # means the patch is wrong (a mis-recorded arc gave 0.069 here).
    B = block((3, 1, 1), [[0, 0], [], []], 12, snap=False)
    if not 0.01 < 0.5 * B['gap_before'] < 0.03:
        raise AssertionError(f"translation gap {B['gap_before']:.4f} "
                             f"(Brakke's units {0.5 * B['gap_before']:.4f})")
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
    # tile edges: every cube face of a block carries its trace once
    B = block((2, 1, 1), [[1], [], []], 8)
    faces_drawn = 3 + 2 * 2 + 2 * 2         # x: 3 planes; y, z: 2 per cell
    if len(B['traces']) < 2 * faces_drawn:
        raise AssertionError(f"tile edges: {len(B['traces'])} traces")
    for P in B['traces']:
        if not np.any(np.all(np.abs(P - np.round(P)) < 1e-6, axis=0)):
            raise AssertionError("a tile edge leaves its cube face")
    print(f"truchet3d: batwing tile ({len(TF)} faces) centrally symmetric, "
          f"smooth centre ({turn:.1f} deg), "
          f"mirror seams exact, translation gap {B['gap_before']:.4f} -> "
          f"{S['gap_after']:.4f} after snapping, 4 orientations "
          f"({time.time() - t0:.1f} s)")
    print("RESULT: OK")
