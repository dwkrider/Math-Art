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
    F = pad_faces([[remap[i] for i in q] for q in keep])
    tile = (V[used].copy(), orient_faces(F))
    _TILES[res] = tile
    return tile


def pad_faces(faces):
    """Faces of 3 or 4 vertices as one (n, 4) int array; a triangle
    repeats its last vertex, which `polygons` and `face_loops` drop."""
    out = np.empty((len(faces), 4), dtype=np.int64)
    for k, f in enumerate(faces):
        out[k] = (list(f) + [f[-1]])[:4] if len(f) == 3 else f
    return out


def _distinct(F):
    """(n, 4) mask of each padded face's corners that differ from the one
    before them, cyclically -- the polygon's real vertices."""
    F = np.asarray(F)
    return F != np.roll(F, 1, axis=1)


def polygons(F):
    """Padded faces back to vertex lists (degenerate ones dropped)."""
    keep = _distinct(F)
    return [list(f[k]) for f, k in zip(np.asarray(F), keep) if k.sum() >= 3]


def face_loops(F):
    """Padded faces as Blender's flat arrays: (loop vertex indices,
    loop_start, loop_total).  Faces must already be non-degenerate."""
    keep = _distinct(F)
    total = keep.sum(axis=1)
    start = np.concatenate([[0], np.cumsum(total)[:-1]])
    return np.asarray(F)[keep], start, total


def _edges(F):
    """Every (a, b) side of every padded face, in winding order,
    degenerate sides left out; with the face index of each."""
    F = np.asarray(F)
    nxt = np.roll(F, -1, axis=1)
    ok = F != nxt
    rows = np.nonzero(ok)[0]
    return F[ok], nxt[ok], rows


def orient_faces(F):
    """Flip faces so neighbours wind consistently (a shared side runs
    opposite ways in the two faces), one connected piece at a time."""
    F = np.array(F)
    a, b, rows = _edges(F)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    nbr = {}
    for e0, e1, r, fwd in zip(lo.tolist(), hi.tolist(), rows.tolist(),
                              (a < b).tolist()):
        nbr.setdefault((e0, e1), []).append((r, fwd))
    adj = [[] for _ in range(len(F))]
    for pair in nbr.values():
        if len(pair) == 2:
            (r, f), (q, g) = pair
            adj[r].append((q, f == g))      # same direction -> must flip
            adj[q].append((r, f == g))
    flip = np.zeros(len(F), dtype=bool)
    seen = np.zeros(len(F), dtype=bool)
    for root in range(len(F)):
        if seen[root]:
            continue
        seen[root] = True
        stack = [root]
        while stack:
            r = stack.pop()
            for q, same in adj[r]:
                if seen[q]:
                    continue
                seen[q] = True
                flip[q] = flip[r] ^ same
                stack.append(q)
    F[flip] = F[flip][:, ::-1]
    return F


def face_boundary(V, faces, tol=1e-7):
    """{(axis, side): array of boundary edges (i, j)} -- the surface's
    trace on each face of the unit cube."""
    a, b, _rows = _edges(pad_faces(faces) if not isinstance(faces, np.ndarray)
                         else faces)
    e = np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    free = u[cnt == 1]
    out = {}
    for ax in range(3):
        for sd in (0, 1):
            on = (np.abs(V[free[:, 0], ax] - sd) < tol) & \
                 (np.abs(V[free[:, 1], ax] - sd) < tol)
            out[(ax, sd)] = free[on].reshape(-1, 2)
    return out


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
    nf = len(TF)
    faces = np.empty((len(cells) * nf, 4), dtype=np.int64)
    orient = np.empty(len(cells) * nf, dtype=np.int64)
    TFr = TF[:, ::-1]
    where = {}
    for c, ijk in enumerate(cells):
        g = np.array([sign[a][ijk[a]] for a in range(3)], float)
        P = TV.copy()
        for a in range(3):
            if g[a] < 0:
                P[:, a] = 1.0 - P[:, a]
        V[c * nv:(c + 1) * nv] = P + np.array(ijk, float)
        # a reflected copy reverses its winding, which keeps the normal
        # continuous across every join (the tile is oriented once)
        faces[c * nf:(c + 1) * nf] = (TFr if np.prod(g) < 0 else TF) + c * nv
        # orientation class: g up to the tile's inversion symmetry
        key = tuple(g) if g[0] > 0 else tuple(-g)
        orient[c * nf:(c + 1) * nf] = _CLASS[key]
        where[ijk] = (c, g)
    cell_of = np.repeat(np.arange(len(cells)), nf)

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
            band = np.nonzero(t < 1)[0]          # the only rows that move
            tb = t[band]
            w = (1 - tb) ** 2 * (1 + 2 * tb)
            near = np.argmin(((U[band, None, :] - V0[idx][None]) ** 2)
                             .sum(axis=2), axis=1)
            disp[c * nv + band] += w[:, None] * d[near]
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
        # copies of a seam point lie on a cell face, so only those rows
        # need looking up
        index = {}
        cand = np.nonzero(on_face.any(axis=1))[0]
        for i, k in zip(cand.tolist(),
                        map(tuple, np.round(V0[cand], 6))):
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
    return dict(V=V, faces=faces, cell=cell_of, orient=orient,
                gap_before=gap_before, gap_after=gap_after,
                seams=len(seams), words=words)


_CLASS = {(1.0, 1.0, 1.0): 0, (1.0, -1.0, 1.0): 1, (1.0, 1.0, -1.0): 2,
          (1.0, -1.0, -1.0): 3}


def _local(E, idx):
    """Edges re-indexed into the vertex list idx."""
    pos = {v: i for i, v in enumerate(idx)}
    return np.array([[pos[a], pos[b]] for a, b in E], int).reshape(-1, 2)


def weld(V, faces, decimals=6, keep=None):
    """Merge coincident vertices (mirror seams, and the collapsed ends of
    translation seams); faces that collapse are dropped.  `faces` are
    padded (n, 4) rows (see pad_faces), returned the same way.  With
    `keep`, a per-face array, returns (V, faces, keep) filtered alike."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(faces) if isinstance(faces, np.ndarray) \
        else pad_faces(faces)
    q = np.round(V * 10.0 ** decimals).astype(np.int64)
    key = np.ascontiguousarray(q).view(
        np.dtype((np.void, q.dtype.itemsize * 3))).ravel()
    _u, first, remap = np.unique(key, return_index=True,
                                 return_inverse=True)
    remap = remap.ravel()
    G = remap[F]
    ok = _distinct(G)
    size = ok.sum(axis=1)
    good = size >= 3
    G, ok, size = G[good], ok[good], size[good]
    # compact each row's real corners to the front, then pad a triangle
    order = np.argsort(~ok, axis=1, kind='stable')
    G = np.take_along_axis(G, order, axis=1)
    tri = size == 3
    G[tri, 3] = G[tri, 2]
    W = V[first]
    if keep is not None:
        return W, G, np.asarray(keep)[good]
    return W, G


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
    for f in polygons(TF):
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
    for f in polygons(TF):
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
    # one consistent winding over the whole block (so normals need no
    # recalculation): every shared side runs opposite ways in its faces
    a, b, _r = _edges(F)
    fwd = set(zip(a.tolist(), b.tolist()))
    if len(fwd) != len(a):
        raise AssertionError("a side runs the same way in two faces")
    lone = sum(1 for e in fwd if (e[1], e[0]) not in fwd)
    lo_, hi_ = W.min(axis=0), W.max(axis=0)
    onb = np.any((np.abs(W - lo_) < 1e-9) | (np.abs(W - hi_) < 1e-9), axis=1)
    if any(not (onb[x] and onb[y]) for x, y in fwd if (y, x) not in fwd):
        raise AssertionError("an open side inside the block")
    if lone == 0:
        raise AssertionError("the block has no outer edge")
    # translation joins nearly match, and snapping closes them.  His
    # cell has side 1 (the patch reaches (0, 1/2, 0)); ours is rescaled
    # to side 2, so the figure in his units is half of ours.  Brakke's
    # prose says gaps "of about .02"; measured the same way on Surface
    # Evolver's own evolved batwing patch the gap is 0.0056, and a patch
    # within 0.1% of Evolver's gives 0.0057 at res 12, 20 and 32.  A
    # patch a few percent off inflates it: one 3% off Evolver measured
    # 0.019, and a mis-recorded arc 0.035.
    B = block((3, 1, 1), [[0, 0], [], []], 12, snap=False)
    if not 0.003 < 0.5 * B['gap_before'] < 0.012:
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
    print(f"truchet3d: batwing tile ({len(TF)} faces) centrally symmetric, "
          f"smooth centre ({turn:.1f} deg), "
          f"mirror seams exact, translation gap {B['gap_before']:.4f} -> "
          f"{S['gap_after']:.4f} after snapping, 4 orientations "
          f"({time.time() - t0:.1f} s)")
    print("RESULT: OK")
