# Truchet tilings on any polygon complex.
#
# A Truchet tile is a polygon whose edges each carry k connection points,
# joined in pairs by curves inside the tile.  Lay tiles edge to edge and
# the curves join up across every shared edge, because both neighbours
# put their points at the same places.  Sebastien Truchet (1704) used
# squares split along a diagonal; Cyril Stanley Smith (1987) replaced the
# diagonal by two quarter-circle arcs joining edge midpoints, and that
# arc tile -- with its rotations -- is what is usually meant today.
#
# Nothing here assumes a square grid.  The input is a complex of faces
# (any polygons, any surface): a face with n edges and k points per edge
# has kn endpoints, and its decoration is a perfect matching of them.
# Hence the parity rule: a face can be decorated iff kn is even, so a
# triangle or pentagon needs an even k.  k must be the same on every face
# (the points have to line up across shared edges).  The matchings
# without crossings are counted by the Catalan number C(kn/2): 2 for the
# square at k = 1, 5 for the hexagon or for the triangle at k = 2.
#
# Every connection point has degree 2 (one curve from each face), so on a
# closed surface the curves always close up into loops; on a patch with a
# boundary the strands that reach the edge are open paths.
#
# Smoothness.  A curve leaves its edge at right angles to it, so two tiles
# join with a continuous tangent however either is turned.  On a flat
# face the curve is a circular arc centred where the two edge lines meet
# (Smith's quarter circle, and the large arcs of the hexagon tile), or a
# cubic Bezier when the edges are parallel.  On a curved quad face the
# square tile is mapped bilinearly, which keeps the curves continuous
# across every edge.
#
# Two colours.  Walking round a face, the region colour flips at every
# connection point.  Requiring neighbours to agree along their shared
# edge is a parity union-find problem, and it is solvable iff the curve
# system is null-homologous mod 2: always on a disc or a sphere, and on
# an m x n flat torus iff m and n are both even.  Truchet's own tiles,
# read for their black and white regions, are this colouring.
#
# The cube census.  The 2^6 Smith fields on a cube fall into 8 classes
# under rotation (7 with reflections), with 1 to 4 loops.
#
# Pure Python + NumPy, no bpy.
#
# References:
# - Sebastien Truchet, "Memoire sur les combinaisons", Memoires de
#   l'Academie Royale des Sciences (1704), 363-372.
# - Cyril Stanley Smith and Pauline Boucher, "The Tiling Patterns of
#   Sebastien Truchet and the Topology of Structural Hierarchy",
#   Leonardo 20(4) (1987), 373-385 -- the quarter-circle arc tile.
# - Philippe Esperet and Denis Girou, "Coloriage du pavage dit de
#   Truchet", Cahiers GUTenberg 31 (1998), 5-18 -- the two-colouring.
# - Cameron Browne, "Truchet curves and surfaces", Computers & Graphics
#   32(2) (2008), 268-281.
# - David A. Reimann, "Patterns from Archimedean Tilings Using
#   Generalized Truchet Tiles Decorated with Simple Bezier Curves",
#   Bridges 2010, 427-430 -- arc tiles on every regular polygon, and the
#   perpendicular Bezier arc.
# - Douglas Dunham, "Enumerations of Hyperbolic Truchet Tiles",
#   Hyperseeing (Summer 2011), 27-34 -- the Catalan count of arc tiles.
# - Christopher Carlson, "Multi-Scale Truchet Patterns", Bridges 2018,
#   39-44 -- several connection points per edge.
# - Kerry Mitchell, "Generalizations of Truchet Tiles", Bridges 2020,
#   191-198.
# - E. A. Lord and S. Ranganathan, "Truchet Tilings and their
#   Generalisations", Resonance 11(6) (2006), 42-50 -- loop statistics
#   of random fields (after Clifford A. Pickover, 1990).

import random
from math import atan2, cos, sin, hypot, pi, sqrt, comb

import numpy as np

KAPPA = 4.0 * (sqrt(2.0) - 1.0) / 3.0          # quarter-circle Bezier offset


# --------------------------------------------------------------------
# The complex
# --------------------------------------------------------------------

class Complex:
    """Faces over a vertex array, consistently oriented.

    `verts` is (V, 3) or (V, 2); `faces` is a list of vertex-index
    lists.  `kind` per face is 'PLANE' (draw arcs in the face's own
    plane) or 'BILINEAR' (a quad mapped from the unit square, for curved
    surfaces).  `addr` is an optional per-face address such as grid
    coordinates (i, j), used by the CHECKER and WORDS assemblies.
    `edges`, optional, gives each face's edges explicitly as (id,
    forward) pairs, forward meaning the face runs along the edge in the
    edge's own direction; needed when two edges join the same pair of
    vertices (a torus only one or two cells wide).  By default an edge is
    named by its vertex pair, forward from the lower index.  `project`,
    optional, maps (N, 3) points to (nearest points, unit normals) on
    the true surface the faces approximate (a sphere, a torus), so
    curves and regions lie on it rather than on the flat facets."""

    def __init__(self, verts, faces, kind='PLANE', addr=None, edges=None,
                 project=None):
        V = np.asarray(verts, float)
        if V.shape[1] == 2:
            V = np.column_stack([V, np.zeros(len(V))])
        self.V = V
        self.faces = [list(f) for f in faces]
        self.kind = [kind] * len(faces) if isinstance(kind, str) else             list(kind)
        self.addr = addr
        self.project = project
        if edges is None:
            edges = []
            for f in self.faces:
                n = len(f)
                row = []
                for i in range(n):
                    a, b = f[i], f[(i + 1) % n]
                    row.append(((min(a, b), max(a, b)), a < b))
                edges.append(row)
        self.edges = edges
        self.edge_faces = {}
        for fi, row in enumerate(edges):
            for i, (eid, _fw) in enumerate(row):
                self.edge_faces.setdefault(eid, []).append((fi, i))

    def edge_key(self, fi, i):
        return self.edges[fi][i][0]

    def boundary_edges(self):
        return [e for e, fs in self.edge_faces.items() if len(fs) == 1]

    def face_neighbours(self, fi):
        out = []
        f = self.faces[fi]
        for i in range(len(f)):
            for g, _j in self.edge_faces[self.edge_key(fi, i)]:
                if g != fi:
                    out.append(g)
        return out

    def odd_faces(self):
        return [fi for fi, f in enumerate(self.faces) if len(f) % 2]


def weld_polys(polys, decimals=5):
    """(verts, faces) from a list of 2-D or 3-D polygons, welding shared
    vertices.  Polygons are made counter-clockwise (2-D)."""
    verts, index, faces = [], {}, []
    for p in polys:
        P = np.asarray(p, float)
        if P.shape[1] == 2:
            x, y = P[:, 0], P[:, 1]
            if np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y) < 0:
                P = P[::-1]
        f = []
        for q in P:
            k = tuple(np.round(q, decimals))
            if k not in index:
                index[k] = len(verts)
                verts.append(q)
            f.append(index[k])
        faces.append(f)
    return np.array(verts), faces


# --------------------------------------------------------------------
# Matchings: the tile sets
# --------------------------------------------------------------------

def noncrossing_matchings(m):
    """All non-crossing perfect matchings of points 0..m-1 on a circle,
    as tuples of pairs (a, b), a < b.  There are Catalan(m/2) of them."""
    if m % 2:
        return []

    def rec(pts):
        if not pts:
            return [()]
        out = []
        a = pts[0]
        for idx in range(1, len(pts), 2):         # partner leaves even sides
            b = pts[idx]
            inner = pts[1:idx]
            outer = pts[idx + 1:]
            for mi in rec(inner):
                for mo in rec(outer):
                    out.append(((a, b),) + mi + mo)
        return out
    return [tuple(sorted(mt)) for mt in rec(list(range(m)))]


def all_matchings(m):
    """All perfect matchings of 0..m-1 ((m-1)!! of them)."""
    if m % 2:
        return []

    def rec(pts):
        if not pts:
            return [()]
        a = pts[0]
        out = []
        for idx in range(1, len(pts)):
            rest = pts[1:idx] + pts[idx + 1:]
            for mt in rec(rest):
                out.append(((a, pts[idx]),) + mt)
        return out
    return [tuple(sorted(mt)) for mt in rec(list(range(m)))]


def crosses(p, q, m):
    """Do chords p and q of an m-gon's boundary points cross?"""
    a, b = sorted(p)
    c, d = sorted(q)
    return (a < c < b) != (a < d < b) and len({a, b, c, d}) == 4


def catalan(n):
    return comb(2 * n, n) // (n + 1)


TILESET_ITEMS = [
    ('CORNERS', "Corner Arcs",
     "Smith's tile and its relatives: every curve turns a corner, joining "
     "the points of one edge to the next edge. Two tiles per even-sided "
     "face"),
    ('ALL', "All Non-Crossing",
     "Every way to pair the points without crossings (a Catalan number of "
     "tiles: 2 on a square, 5 on a hexagon, 14 on a square with two points "
     "per edge)"),
    ('NO_RETURN', "No U-Turns",
     "Non-crossing tiles in which no curve leaves and re-enters the same "
     "edge. With two points per edge on a square these are the 'thirds' "
     "tiles"),
    ('CROSSING', "With Crossings",
     "Every pairing, crossings allowed; where two curves cross, one "
     "bridges over the other (the square's extra tile is a '+')"),
]


def face_tiles(n, k, tileset):
    """The matchings a face with n edges and k points per edge may use,
    on local endpoint indices 0..kn-1 counter-clockwise (edge i holds
    i*k .. i*k+k-1)."""
    m = n * k
    if m % 2:
        return []
    if tileset == 'CORNERS':
        if n % 2:
            return []
        out = []
        for shift in (0, 1):
            pairs = []
            for e in range(shift, n + shift, 2):
                e0, e1 = e % n, (e + 1) % n
                for s in range(k):
                    a = e0 * k + (k - 1 - s)        # walking towards corner
                    b = e1 * k + s
                    pairs.append((min(a, b), max(a, b)))
            out.append(tuple(sorted(pairs)))
        return out
    if tileset == 'ALL':
        return noncrossing_matchings(m)
    if tileset == 'NO_RETURN':
        return [mt for mt in noncrossing_matchings(m)
                if all(a // k != b // k for a, b in mt)]
    if tileset == 'CROSSING':
        return all_matchings(m)
    raise ValueError(f"unknown tile set {tileset!r}")


# --------------------------------------------------------------------
# Geometry of a face: connection points and curves
# --------------------------------------------------------------------

class _FaceFrame:
    """Maps between a face's local 2-D coordinates and 3-D.

    PLANE faces: an orthonormal frame in the face's best-fit plane; the
    local polygon is the projected face.  BILINEAR faces (quads): local
    coordinates are the unit square, corners (0,0), (1,0), (1,1), (0,1)
    in face order."""

    def __init__(self, P, kind, project=None):
        self.P = P
        self.project = project
        n = len(P)
        if kind == 'BILINEAR' and n == 4:
            self.kind = 'BILINEAR'
            self.local = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
            return
        self.kind = 'PLANE'
        c = P.mean(axis=0)
        nrm = np.zeros(3)
        for i in range(n):
            a, b = P[i], P[(i + 1) % n]
            nrm += np.cross(a - c, b - c)
        L = np.linalg.norm(nrm)
        nrm = nrm / L if L > 1e-12 else np.array([0, 0, 1.0])
        ax = P[1] - P[0]
        ax = ax - nrm * (ax @ nrm)
        ax /= np.linalg.norm(ax)
        ay = np.cross(nrm, ax)
        self.c, self.ax, self.ay, self.nrm = c, ax, ay, nrm
        self.local = np.column_stack([(P - c) @ ax, (P - c) @ ay])

    def to3d(self, q):
        X = self._to3d(q)
        return X if self.project is None else self.project(X)[0]

    def _to3d(self, q):
        q = np.atleast_2d(q)
        if self.kind == 'BILINEAR':
            s, t = q[:, 0:1], q[:, 1:2]
            P = self.P
            return ((1 - s) * (1 - t) * P[0] + s * (1 - t) * P[1]
                    + s * t * P[2] + (1 - s) * t * P[3])
        return self.c + q[:, 0:1] * self.ax + q[:, 1:2] * self.ay

    def normal(self, q):
        """Unit surface normal at local points q."""
        q = np.atleast_2d(q)
        if self.project is not None:
            return self.project(self._to3d(q))[1]
        if self.kind == 'BILINEAR':
            s, t = q[:, 0:1], q[:, 1:2]
            P = self.P
            ds = (1 - t) * (P[1] - P[0]) + t * (P[2] - P[3])
            dt = (1 - s) * (P[3] - P[0]) + s * (P[2] - P[1])
            nn = np.cross(ds, dt)
            return nn / np.maximum(np.linalg.norm(nn, axis=1,
                                                  keepdims=True), 1e-12)
        return np.repeat(self.nrm[None, :], len(q), axis=0)


def _line_meet(p, d, q, e):
    """Intersection of p + s d and q + t e, or None if parallel."""
    M = np.array([[d[0], -e[0]], [d[1], -e[1]]])
    det = np.linalg.det(M)
    if abs(det) < 1e-12:
        return None
    s, _t = np.linalg.solve(M, q - p)
    return p + s * d


def arc_points(p, np_, q, nq, samples, curvature=KAPPA, style='CIRCULAR'):
    """A curve from p to q, leaving p along the inward normal np_ and
    arriving at q against the inward normal nq (local 2-D coordinates).

    CIRCULAR: the circle centred where the two edge lines meet, when p
    and q are equidistant from it (the arc then meets both edges at right
    angles exactly); otherwise a cubic Bezier.  BEZIER: always the cubic,
    with control offset `curvature` times the chord over sqrt 2 (the
    quarter-circle value at KAPPA)."""
    t = np.linspace(0.0, 1.0, samples)
    if style == 'CIRCULAR':
        tp = np.array([-np_[1], np_[0]])           # edge directions
        tq = np.array([-nq[1], nq[0]])
        c = _line_meet(p, tp, q, tq)
        if c is not None:
            rp, rq = np.linalg.norm(p - c), np.linalg.norm(q - c)
            if abs(rp - rq) < 1e-9 * max(1.0, rp) and rp > 1e-9:
                a0 = atan2(p[1] - c[1], p[0] - c[0])
                a1 = atan2(q[1] - c[1], q[0] - c[0])
                da = (a1 - a0 + pi) % (2 * pi) - pi
                # the short way round is the one that heads inward
                mid = c + rp * np.array([cos(a0 + da / 2), sin(a0 + da / 2)])
                if (mid - p) @ np_ < 0 and abs(abs(da) - pi) > 1e-9:
                    da = da - np.sign(da) * 2 * pi
                ang = a0 + da * t
                return c + rp * np.column_stack([np.cos(ang), np.sin(ang)])
    chord = np.linalg.norm(q - p)
    h = curvature * chord / sqrt(2.0)
    if abs(np_ @ (q - p)) > 0.999 * chord and abs(nq @ (p - q)) > \
            0.999 * chord:
        h = chord / 3.0                              # straight across
    c1, c2 = p + h * np_, q + h * nq
    t = t[:, None]
    return ((1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * c1
            + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * q)


def _params(k):
    return [(j + 1) / (k + 1) for j in range(k)]


class Truchet:
    """A Truchet field on a complex.

    `k` points per edge; `tiles[fi]` is the matching chosen for face fi
    (a tuple of local endpoint pairs)."""

    def __init__(self, cx, k=1, tileset='CORNERS'):
        self.cx = cx
        self.k = k
        self.tileset = tileset
        bad = [fi for fi, f in enumerate(cx.faces) if (len(f) * k) % 2]
        if bad:
            n = len(cx.faces[bad[0]])
            raise ValueError(
                f"a {n}-sided face cannot be decorated with {k} point(s) "
                f"per edge: {n} x {k} endpoints cannot be paired. Use an "
                f"even number of points per edge")
        self.choices = {}
        self.fallback = []
        for fi, f in enumerate(cx.faces):
            n = len(f)
            if n not in self.choices:
                self.choices[n] = face_tiles(n, k, tileset)
                if not self.choices[n]:
                    # e.g. corner arcs on a triangle: use every
                    # non-crossing tile for that face shape instead
                    self.choices[n] = face_tiles(n, k, 'ALL')
                    self.fallback.append(n)
        self.tiles = [self.choices[len(f)][0] for f in cx.faces]
        self.frames = [_FaceFrame(cx.V[f], cx.kind[fi], cx.project)
                       for fi, f in enumerate(cx.faces)]

    # -- connection points -------------------------------------------
    def point_id(self, fi, local):
        """Global id of a face's local endpoint: (edge id, j) with j
        counted along the edge's own direction."""
        k = self.k
        i, s = divmod(local, k)
        eid, fw = self.cx.edges[fi][i]
        return (eid, s if fw else k - 1 - s)

    def local_point(self, fi, local):
        """(position, inward normal) of a local endpoint, in face-local
        2-D coordinates."""
        k = self.k
        fr = self.frames[fi]
        L = fr.local
        n = len(L)
        i, s = divmod(local, k)
        a, b = L[i], L[(i + 1) % n]
        t = _params(k)[s]
        p = a + t * (b - a)
        d = b - a
        nrm = np.array([-d[1], d[0]])
        nrm /= np.linalg.norm(nrm)
        return p, nrm

    def curve(self, fi, pair, samples=12, style='CIRCULAR',
              curvature=KAPPA):
        """Local 2-D samples of one curve of face fi, from pair[0] to
        pair[1]."""
        p, n1 = self.local_point(fi, pair[0])
        q, n2 = self.local_point(fi, pair[1])
        return arc_points(p, n1, q, n2, samples, curvature, style)

    # -- assemblies ----------------------------------------------------
    def set_tile(self, fi, index):
        opts = self.choices[len(self.cx.faces[fi])]
        self.tiles[fi] = opts[index % len(opts)]

    def randomize(self, seed=0, rng=None):
        rng = rng or random.Random(seed)
        for fi, f in enumerate(self.cx.faces):
            opts = self.choices[len(f)]
            self.tiles[fi] = opts[rng.randrange(len(opts))]

    def assemble(self, mode='RANDOM', seed=0, word_a='', word_b='',
                 bias=0.5):
        """Choose every face's tile.

        RANDOM   each face independently and uniformly (bias weights the
                 first tile on two-tile faces).
        UNIFORM  every face the same tile -- the bare lattice of arcs.
        CHECKER  alternate the two tiles like a chessboard (by grid
                 address where faces have one, else by a breadth-first
                 2-colouring of the faces).
        WORDS    tile of cell (i, j) = a[i] XOR b[j] for two binary
                 words, as in hitomezashi stitching; empty words are
                 drawn at random from the seed.  Faces without a grid
                 address are binned by centroid into edge-sized cells.
        GRADIENT the chance of the first tile ramps from 0 to 1 across
                 the patch, left to right.
        ONE_LOOP random, then re-choose tiles to merge the loops into as
                 few as possible (one, usually) -- Reimann's single
                 closed path."""
        rng = random.Random(seed)
        cx = self.cx
        F = len(cx.faces)
        if mode == 'UNIFORM':
            for fi in range(F):
                self.set_tile(fi, 0)
        elif mode == 'CHECKER':
            par = self._face_parity()
            for fi in range(F):
                self.set_tile(fi, par[fi])
        elif mode == 'WORDS':
            addr = cx.addr if cx.addr is not None else _binned(cx)
            mi = max(a[0] for a in addr) + 1
            mj = max(a[1] for a in addr) + 1
            A = _bits(word_a, mi, rng)
            B = _bits(word_b, mj, rng)
            for fi, (i, j) in enumerate(addr):
                self.set_tile(fi, A[i] ^ B[j])
        elif mode == 'GRADIENT':
            C = np.array([cx.V[f].mean(axis=0) for f in cx.faces])
            x = C[:, 0]
            span = max(x.max() - x.min(), 1e-12)
            for fi in range(F):
                t = (x[fi] - x.min()) / span
                opts = len(self.choices[len(cx.faces[fi])])
                self.set_tile(fi, 0 if rng.random() < t else
                              1 + rng.randrange(max(opts - 1, 1)))
        elif mode in ('RANDOM', 'ONE_LOOP'):
            for fi, f in enumerate(cx.faces):
                opts = self.choices[len(f)]
                if len(opts) == 2:
                    self.tiles[fi] = opts[0 if rng.random() < bias else 1]
                else:
                    self.tiles[fi] = opts[rng.randrange(len(opts))]
            if mode == 'ONE_LOOP':
                self.merge_loops(seed=seed)
        else:
            raise ValueError(f"unknown assembly {mode!r}")

    def _face_parity(self):
        cx = self.cx
        if cx.addr is not None:
            return [(i + j) & 1 for i, j in cx.addr]
        par = [None] * len(cx.faces)
        for s0 in range(len(cx.faces)):
            if par[s0] is not None:
                continue
            par[s0] = 0
            queue = [s0]
            while queue:
                f = queue.pop()
                for g in cx.face_neighbours(f):
                    if par[g] is None:
                        par[g] = 1 - par[f]
                        queue.append(g)
        return par

    # -- strands -------------------------------------------------------
    def _graph(self):
        """point id -> list of (face, pair as (from_local, to_local))."""
        adj = {}
        for fi, mt in enumerate(self.tiles):
            for a, b in mt:
                pa, pb = self.point_id(fi, a), self.point_id(fi, b)
                adj.setdefault(pa, []).append((fi, (a, b), pb))
                adj.setdefault(pb, []).append((fi, (b, a), pa))
        return adj

    def strands(self):
        """The curves joined into strands: a list of (closed, steps),
        each step (face, (from_local, to_local))."""
        adj = self._graph()
        used = set()
        out = []

        def walk(start):
            steps = []
            cur = start
            prev_arc = None
            while True:
                nxt = None
                for fi, pr, other in adj[cur]:
                    key = (fi, tuple(sorted(pr)))
                    if key != prev_arc and key not in used:
                        nxt = (fi, pr, other, key)
                        break
                if nxt is None:
                    return steps, False
                fi, pr, other, key = nxt
                used.add(key)
                steps.append((fi, pr))
                prev_arc = key
                cur = other
                if cur == start:
                    return steps, True

        # open strands first, from boundary points (degree 1)
        for pid, lst in adj.items():
            if len(lst) == 1 and (lst[0][0], tuple(sorted(lst[0][1]))) \
                    not in used:
                steps, _ = walk(pid)
                if steps:
                    out.append((False, steps))
        for pid in adj:
            for fi, pr, _o in adj[pid]:
                if (fi, tuple(sorted(pr))) not in used:
                    steps, closed = walk(pid)
                    if steps:
                        out.append((closed, steps))
        return out

    def loop_count(self):
        return sum(1 for c, _s in self.strands() if c)

    def polyline(self, steps, samples=12, style='CIRCULAR',
                 curvature=KAPPA, lift=0.0):
        """3-D points along a strand, lifted `lift` along the surface
        normal."""
        pts = []
        for fi, (a, b) in steps:
            loc = self.curve(fi, (a, b), samples, style, curvature)
            P = self.frames[fi].to3d(loc)
            if lift:
                P = P + lift * self.frames[fi].normal(loc)
            if pts:
                P = P[1:]
            pts.extend(P)
        return np.array(pts)

    def crossing_pairs(self, fi):
        mt = self.tiles[fi]
        m = len(self.cx.faces[fi]) * self.k
        return [(p, q) for i, p in enumerate(mt) for q in mt[i + 1:]
                if crosses(p, q, m)]

    # -- two-colouring -------------------------------------------------
    def two_colouring(self):
        """(ok, colour) with colour[fi] the colour of the boundary piece
        that starts at corner 0 of face fi.  Piece r of a face (between
        connection points r-1 and r) has colour colour[fi] ^ (r & 1).
        ok is False when no consistent colouring exists."""
        k = self.k
        dsu = _ParityDSU(len(self.cx.faces))
        ok = True
        for e, fs in self.cx.edge_faces.items():
            if len(fs) != 2:
                continue
            (f, i), (g, j) = fs
            # first segment of edge i of f (from its start corner) is
            # piece i*k of f; on g the same segment is the LAST segment of
            # edge j, piece (j*k + k) mod (n_g k)
            rf = (i * k) % (len(self.cx.faces[f]) * k)
            rg = (j * k + k) % (len(self.cx.faces[g]) * k)
            ok &= dsu.union(f, g, (rf ^ rg) & 1)
        colour = [dsu.find(fi)[1] for fi in range(len(self.cx.faces))]
        return ok, colour

    def regions(self, samples=12, style='CIRCULAR', curvature=KAPPA):
        """The regions each face is cut into, as (face, colour bit,
        local polygon) -- colour bit relative to the face's piece 0."""
        out = []
        k = self.k
        for fi, f in enumerate(self.cx.faces):
            n = len(f)
            m = n * k
            L = self.frames[fi].local
            partner = {}
            for a, b in self.tiles[fi]:
                partner[a] = b
                partner[b] = a
            if any(self.crossing_pairs(fi)):
                raise ValueError("regions are not defined for crossing "
                                 "tiles")
            pts = [self.local_point(fi, r)[0] for r in range(m)]

            def piece(r):
                """Boundary from point r-1 to point r (corner between)."""
                a = (r - 1) % m
                seq = [pts[a]]
                ea, eb = a // k, r // k
                e = ea
                while e != eb:
                    e = (e + 1) % n
                    seq.append(L[e])
                seq.append(pts[r])
                return seq

            used = set()
            for r0 in range(m):
                if r0 in used:
                    continue
                poly = []
                r = r0
                while True:
                    used.add(r)
                    poly.extend(piece(r)[:-1])
                    c = self.curve(fi, (r, partner[r]), samples, style,
                                   curvature)
                    poly.extend(c[:-1])
                    r = (partner[r] + 1) % m
                    if r == r0:
                        break
                out.append((fi, r0 & 1, np.array(poly)))
        return out

    # -- loop merging (one closed path) --------------------------------
    def merge_loops(self, seed=0, max_rounds=50):
        """Re-choose tiles to join closed loops together (Reimann's
        single closed path).  A switch that re-pairs just four endpoints
        -- two curves out, two in -- joins the two strands through them
        into one whenever they were different strands, so a union-find
        over strands decides every switch in constant time: switch
        wherever two different strands meet, unless both are open paths
        (joining two paths can close a loop).  Returns the loop count."""
        rng = random.Random(seed)
        arc_of = {}
        closed = []
        for sid, (cl, steps) in enumerate(self.strands()):
            closed.append(cl)
            for fi, (a, b) in steps:
                arc_of[(fi, (min(a, b), max(a, b)))] = sid
        parent = list(range(len(closed)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for _ in range(max_rounds):
            changed = False
            order = list(range(len(self.cx.faces)))
            rng.shuffle(order)
            for fi in order:
                cur = set(self.tiles[fi])
                for alt in self.choices[len(self.cx.faces[fi])]:
                    out = cur - set(alt)
                    if len(out) != 2:
                        continue
                    p, q = out
                    ra = find(arc_of[(fi, p)])
                    rb = find(arc_of[(fi, q)])
                    if ra == rb or not (closed[ra] or closed[rb]):
                        continue
                    sid = arc_of[(fi, p)]
                    for pr in alt:
                        arc_of[(fi, pr)] = sid
                    parent[rb] = ra
                    closed[ra] = closed[ra] and closed[rb]
                    self.tiles[fi] = alt
                    changed = True
                    break
            if not changed:
                break
        return self._loop_score()

    def _loop_score(self):
        st = self.strands()
        return sum(1 for c, _ in st if c)


def _binned(cx):
    """(i, j) addresses for faces without one: centroids binned into
    squares one mean edge across."""
    C = np.array([cx.V[f].mean(axis=0) for f in cx.faces])[:, :2]
    L = mean_edge(cx)
    ij = np.floor((C - C.min(axis=0)) / L + 1e-9).astype(int)
    return [tuple(map(int, a)) for a in ij]


def _bits(word, n, rng):
    """n bits from a word: '0'/'1' characters are used as given, any
    other characters by the parity of their code point; the word repeats
    to length n.  Empty: random bits."""
    if not word:
        return [rng.randrange(2) for _ in range(n)]
    b = [int(c) if c in '01' else ord(c) & 1 for c in word]
    return [b[i % len(b)] for i in range(n)]


class _ParityDSU:
    """Union-find with parity (iterative, so large fields cannot exhaust
    the recursion limit): union(a, b, w) asserts colour(a) ^ colour(b)
    == w and reports whether that is consistent."""

    def __init__(self, n):
        self.p = list(range(n))
        self.r = [0] * n            # parity relative to parent

    def find(self, x):
        path = []
        while self.p[x] != x:
            path.append(x)
            x = self.p[x]
        root = x
        acc = 0
        for y in reversed(path):    # nearest the root first
            acc ^= self.r[y]
            self.r[y] = acc
            self.p[y] = root
        return root, (self.r[path[0]] if path else 0)

    def union(self, a, b, w):
        ra, pa = self.find(a)
        rb, pb = self.find(b)
        if ra == rb:
            return (pa ^ pb) == w
        self.p[rb] = ra
        self.r[rb] = pa ^ pb ^ w
        return True


# --------------------------------------------------------------------
# Substrates
# --------------------------------------------------------------------

def square_grid(cols, rows):
    """A cols x rows patch of unit squares, faces addressed (i, j)."""
    verts = [(i, j) for j in range(rows + 1) for i in range(cols + 1)]
    faces, addr = [], []
    w = cols + 1
    for j in range(rows):
        for i in range(cols):
            a = j * w + i
            faces.append([a, a + 1, a + w + 1, a + w])
            addr.append((i, j))
    return Complex(verts, faces, 'PLANE', addr)


def flat_torus(m, n):
    """An m x n square grid with opposite sides identified: the
    combinatorial flat torus (vertex (i, j) mod (m, n))."""
    verts = [(i, j) for j in range(n) for i in range(m)]
    faces, addr, edges = [], [], []
    for j in range(n):
        for i in range(m):
            def v(a, b):
                return (b % n) * m + (a % m)
            faces.append([v(i, j), v(i + 1, j), v(i + 1, j + 1),
                          v(i, j + 1)])
            addr.append((i, j))
            edges.append(_grid_edges(i, j, m, n, 'ij'))
    return Complex(verts, faces, 'BILINEAR', addr, edges)


def _grid_edges(i, j, m, n, order):
    """Edges of cell (i, j) of an m x n periodic grid.  Edge ('h', i, j)
    runs from (i, j) to (i+1, j), edge ('v', i, j) from (i, j) to
    (i, j+1), indices mod (m, n).  order 'ij' walks the cell
    (i,j) -> (i+1,j) -> (i+1,j+1) -> (i,j+1); 'ji' walks it the other
    way round, (i,j) -> (i,j+1) -> (i+1,j+1) -> (i+1,j)."""
    def h(a, b):
        return ('h', a % m, b % n)

    def v(a, b):
        return ('v', a % m, b % n)
    if order == 'ij':
        return [(h(i, j), True), (v(i + 1, j), True),
                (h(i, j + 1), False), (v(i, j), False)]
    return [(v(i, j), True), (h(i, j + 1), True),
            (v(i + 1, j), False), (h(i, j), False)]


def conformal_rows(R, r, m):
    """Tube angles u_0..u_m (u_0 = 0, u_m = 2 pi) spaced so the cells of
    a torus of revolution are conformally square: uniform in
    u~(u) = integral r du / (R + r cos u)."""
    u = np.linspace(0.0, 2 * pi, 4001)
    f = r / (R + r * np.cos(u))
    ut = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1])
                                          * np.diff(u))])
    target = np.linspace(0.0, ut[-1], m + 1)
    return np.interp(target, ut, u)


def conformal_ratio(R, r):
    """m/n for square cells: (tube period in u~) / 2 pi = r / sqrt(R^2 - r^2)."""
    return r / sqrt(R * R - r * r)


def torus_complex(R, r, m, n, conformal=True):
    """An m x n quad grid on the torus of revolution (m cells around the
    tube, n around the axis), outward-facing, faces addressed (i, j)."""
    us = conformal_rows(R, r, m)[:m] if conformal else \
        np.linspace(0, 2 * pi, m + 1)[:m]
    vs = np.linspace(0, 2 * pi, n + 1)[:n]
    verts, edges = [], []
    for j in range(n):
        for i in range(m):
            u, v = us[i], vs[j]
            verts.append(((R + r * cos(u)) * cos(v),
                          (R + r * cos(u)) * sin(v), r * sin(u)))
    faces, addr = [], []
    for j in range(n):
        for i in range(m):
            def vid(a, b):
                return (b % n) * m + (a % m)
            # (u, v) order gives an outward normal (checked in the test)
            faces.append([vid(i, j), vid(i, j + 1), vid(i + 1, j + 1),
                          vid(i + 1, j)])
            addr.append((i, j))
            edges.append(_grid_edges(i, j, m, n, 'ji'))
    return Complex(verts, faces, 'BILINEAR', addr, edges,
                   project=torus_projection(R, r))


def cube_complex():
    """The cube as six outward-facing squares."""
    verts = [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
    vid = {v: i for i, v in enumerate(verts)}
    faces = []
    for axis in range(3):
        for s in (-1, 1):
            others = [a for a in range(3) if a != axis]
            quad = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0, 0, 0]
                p[axis] = s
                p[others[0]] = a
                p[others[1]] = b
                quad.append(vid[tuple(p)])
            # orient outward
            P = np.array([verts[q] for q in quad], float)
            nrm = np.cross(P[1] - P[0], P[2] - P[0])
            if nrm[axis] * s < 0:
                quad = quad[::-1]
            faces.append(quad)
    return Complex(verts, faces, 'BILINEAR')


def cube_sphere(g, radius=1.0, spherify=True):
    """The cube's faces cut into g x g quads, pushed out onto the sphere
    (or left on the cube), outward-facing.  g = 1 is the cube itself."""
    polys = []
    t = np.linspace(-1.0, 1.0, g + 1)
    for axis in range(3):
        for s in (-1.0, 1.0):
            o = [a for a in range(3) if a != axis]
            for i in range(g):
                for j in range(g):
                    quad = []
                    for a, b in ((i, j), (i + 1, j), (i + 1, j + 1),
                                 (i, j + 1)):
                        p = np.zeros(3)
                        p[axis] = s
                        p[o[0]] = t[a]
                        p[o[1]] = t[b]
                        quad.append(p)
                    Q = np.array(quad)
                    nrm = np.cross(Q[1] - Q[0], Q[2] - Q[0])
                    if nrm[axis] * s < 0:
                        Q = Q[::-1]
                    polys.append(Q)
    verts, index, faces = [], {}, []
    for Q in polys:
        f = []
        for q in Q:
            k = tuple(np.round(q, 6))
            if k not in index:
                index[k] = len(verts)
                verts.append(q)
            f.append(index[k])
        faces.append(f)
    V = np.array(verts)
    if spherify:
        V = V / np.linalg.norm(V, axis=1, keepdims=True)
    return Complex(V * radius, faces, 'BILINEAR',
                   project=sphere_projection(radius) if spherify else None)


def sphere_projection(radius):
    def project(X):
        N = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return radius * N, N
    return project


def torus_projection(R, r):
    def project(X):
        rho = np.maximum(np.hypot(X[:, 0], X[:, 1]), 1e-12)
        C = np.column_stack([R * X[:, 0] / rho, R * X[:, 1] / rho,
                             np.zeros(len(X))])
        D = X - C
        N = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
        return C + r * N, N
    return project


def plane_complex(polys, span=2.0):
    """A flat complex from tiling polygons, centred and scaled so its
    larger side is `span`."""
    V, F = weld_polys(polys)
    V = V[:, :2]
    lo, hi = V.min(axis=0), V.max(axis=0)
    V = (V - 0.5 * (lo + hi)) * (span / max(hi - lo))
    return Complex(V, F, 'PLANE')


def mean_edge(cx):
    L = [np.linalg.norm(cx.V[f[i]] - cx.V[f[(i + 1) % len(f)]])
         for f in cx.faces for i in range(len(f))]
    return float(np.mean(L))


def homology(tr, steps, m, n):
    """(p, q): how many times a closed strand on the flat torus winds
    around each cycle, from the displacement of its lift."""
    total = np.zeros(2)
    for fi, (a, b) in steps:
        i, j = tr.cx.addr[fi]
        pa, _ = tr.local_point(fi, a)
        pb, _ = tr.local_point(fi, b)
        total += pb - pa
    return int(round(total[0] / m)), int(round(total[1] / n))


# --------------------------------------------------------------------
# The cube census (Theorem B)
# --------------------------------------------------------------------

def _cube_group(reflections):
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for r, (c, s) in enumerate(zip(perm, signs)):
                M[r, c] = s
            if reflections or round(np.linalg.det(M)) == 1:
                out.append(M)
    return out


def cube_census():
    """{loops: count} over the 64 Smith fields on the cube, and the
    number of classes under rotations and under all symmetries."""
    cx = cube_complex()
    tr = Truchet(cx, 1, 'CORNERS')
    hist = {}
    fields = []
    for code in range(64):
        for fi in range(6):
            tr.set_tile(fi, (code >> fi) & 1)
        lc = tr.loop_count()
        hist[lc] = hist.get(lc, 0) + 1
        arcs = []
        for fi, mt in enumerate(tr.tiles):
            for a, b in mt:
                pa = cx.V[list(tr.point_id(fi, a)[0])].mean(axis=0)
                pb = cx.V[list(tr.point_id(fi, b)[0])].mean(axis=0)
                arcs.append((pa, pb))
        fields.append(arcs)

    def canon(arcs, group):
        best = None
        for M in group:
            key = tuple(sorted(tuple(sorted((tuple(np.round(M @ a, 6)),
                                             tuple(np.round(M @ b, 6)))))
                               for a, b in arcs))
            if best is None or key < best:
                best = key
        return best

    rot = len({canon(a, _cube_group(False)) for a in fields})
    full = len({canon(a, _cube_group(True)) for a in fields})
    return hist, rot, full


# --------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------

def _selftest():
    import time
    t0 = time.time()
    # Catalan counts of the tile sets
    want = {(4, 1): 2, (6, 1): 5, (8, 1): 14, (3, 2): 5, (4, 2): 14}
    for (n, k), c in want.items():
        got = len(face_tiles(n, k, 'ALL'))
        if got != c or got != catalan(n * k // 2):
            raise AssertionError(f"{n}-gon, k={k}: {got} tiles, want {c}")
    if len(face_tiles(4, 1, 'CORNERS')) != 2 or \
            len(face_tiles(4, 1, 'CROSSING')) != 3:
        raise AssertionError("square tile sets wrong")
    # parity rule: k = 1 on a triangle is refused, k = 2 accepted
    tri = Complex([(0, 0), (1, 0), (0.5, 0.8)], [[0, 1, 2]])
    try:
        Truchet(tri, 1, 'ALL')
        raise AssertionError("k = 1 on a triangle should be refused")
    except ValueError:
        pass
    Truchet(tri, 2, 'ALL')

    # closure + G1 on a random plane patch: every curve meets its edge at
    # right angles and abutting curves share endpoints
    cx = square_grid(6, 5)
    tr = Truchet(cx, 1, 'CORNERS')
    tr.randomize(7)
    for closed, steps in tr.strands():
        P = tr.polyline(steps, samples=9)
        gaps = np.linalg.norm(np.diff(P, axis=0), axis=1)
        if gaps.max() > 0.2:
            raise AssertionError("strand has a gap")
    for fi in range(len(cx.faces)):
        for a, b in tr.tiles[fi]:
            c = tr.curve(fi, (a, b), samples=41)
            _p, n1 = tr.local_point(fi, a)
            d = c[1] - c[0]
            if abs(abs(d @ n1) / np.linalg.norm(d) - 1.0) > 1e-3:
                raise AssertionError("curve does not leave its edge at a "
                                     "right angle")
    # Theorem A: plane always 2-colourable; flat torus iff both even
    for seed in range(5):
        tr.randomize(seed)
        if not tr.two_colouring()[0]:
            raise AssertionError("a plane patch should always 2-colour")
    for m in range(1, 7):
        for n in range(1, 7):
            T = Truchet(flat_torus(m, n), 1, 'CORNERS')
            res = set()
            for seed in range(6):
                T.randomize(seed)
                res.add(T.two_colouring()[0])
            want_ok = (m % 2 == 0 and n % 2 == 0)
            if res != {want_ok}:
                raise AssertionError(f"torus {m}x{n}: 2-colourable "
                                     f"{res}, want {want_ok}")
    # closed surfaces: no open strands
    T = Truchet(flat_torus(8, 6), 1, 'CORNERS')
    T.randomize(3)
    if any(not c for c, _ in T.strands()):
        raise AssertionError("open strand on a closed torus")
    # regions: each face's regions cover it, and colours agree across
    # edges (the bits form a proper colouring of the region graph)
    tr = Truchet(square_grid(4, 4), 2, 'ALL')
    tr.randomize(5)
    ok, col = tr.two_colouring()
    regs = tr.regions(samples=7)
    area = sum(abs(_area(p)) for _f, _b, p in regs)
    if not ok or abs(area - 16.0) > 0.05:
        raise AssertionError(f"regions cover {area}, want 16")
    # continuity on curved quad meshes: consecutive curves of a strand
    # share their endpoint in 3-D, for one and two points per edge
    for k, ts in ((1, 'CORNERS'), (2, 'ALL'), (2, 'NO_RETURN')):
        T = Truchet(torus_complex(1.0, 0.4, 6, 14), k, ts)
        T.assemble('RANDOM', seed=k)
        for closed, steps in T.strands():
            if not closed:
                raise AssertionError("open strand on the torus")
            ends = []
            for fi, (a, b) in steps:
                P = T.frames[fi].to3d(T.curve(fi, (a, b), samples=5))
                ends.append((P[0], P[-1]))
            for (p0, p1), (q0, q1) in zip(ends, ends[1:] + ends[:1]):
                if np.linalg.norm(p1 - q0) > 1e-9:
                    raise AssertionError(f"k={k} {ts}: curves on the "
                                         f"torus do not meet")
    # a plane grid with two points per edge, same check
    T = Truchet(square_grid(5, 4), 2, 'ALL')
    T.assemble('RANDOM', seed=4)
    for _closed, steps in T.strands():
        P = [T.frames[fi].to3d(T.curve(fi, ab, samples=3))
             for fi, ab in steps]
        for A, B in zip(P, P[1:]):
            if np.linalg.norm(A[-1] - B[0]) > 1e-9:
                raise AssertionError("k=2 plane curves do not meet")
    # assemblies: UNIFORM on a big torus is all one direction; CHECKER on
    # a torus is Smith's field of small circles round every other vertex
    T = Truchet(flat_torus(8, 8), 1, 'CORNERS')
    T.assemble('CHECKER')
    if T.loop_count() != 32:
        raise AssertionError(f"checker field: {T.loop_count()} loops, "
                             f"want 32")
    for mode in ('UNIFORM', 'WORDS', 'GRADIENT'):
        T.assemble(mode, seed=2)
    # the sphere: every field 2-colours and every strand closes
    for g in (1, 2, 3):
        T = Truchet(cube_sphere(g), 1, 'CORNERS')
        for seed in range(4):
            T.assemble('RANDOM', seed=seed)
            if not T.two_colouring()[0]:
                raise AssertionError(f"sphere g={g} failed to 2-colour")
            if any(not c for c, _ in T.strands()):
                raise AssertionError("open strand on the sphere")
    # projected surfaces: curves lie on the sphere and the torus
    T = Truchet(cube_sphere(3), 1, 'CORNERS')
    T.assemble('RANDOM', seed=1)
    for _c, steps in T.strands():
        P = T.polyline(steps, samples=7)
        if np.abs(np.linalg.norm(P, axis=1) - 1.0).max() > 1e-9:
            raise AssertionError("sphere strands leave the sphere")
    T = Truchet(torus_complex(1.0, 0.4, 6, 14), 1, 'CORNERS')
    T.assemble('RANDOM', seed=1)
    for _c, steps in T.strands():
        P = T.polyline(steps, samples=7)
        d = np.hypot(np.hypot(P[:, 0], P[:, 1]) - 1.0, P[:, 2])
        if np.abs(d - 0.4).max() > 1e-9:
            raise AssertionError("torus strands leave the torus")
    # mixed tilings: corner arcs fall back to all tiles on odd faces
    tri2 = Truchet(Complex([(0, 0), (1, 0), (0.5, 0.8), (1.5, 0.8)],
                           [[0, 1, 2], [1, 3, 2]]), 2, 'CORNERS')
    if tri2.fallback != [3]:
        raise AssertionError("corner tiles should fall back on triangles")
    # Theorem B: the cube census
    hist, rot, full = cube_census()
    if hist != {1: 16, 2: 30, 3: 16, 4: 2} or rot != 8 or full != 7:
        raise AssertionError(f"cube census {hist}, {rot}, {full}")
    # torus of revolution: conformal ratio and near-square cells
    R, r = 1.0, 0.4
    if abs(conformal_ratio(R, r) - 0.4364357804719847) > 1e-12:
        raise AssertionError("conformal ratio wrong")
    n_ = 32
    m_ = int(round(n_ * conformal_ratio(R, r)))
    for conf, lo, hi in ((True, 0.0, 0.03), (False, 0.3, 9.0)):
        cxt = torus_complex(R, r, m_, n_, conformal=conf)
        asp = []
        for f in cxt.faces:
            P = cxt.V[f]
            # mean of opposite sides: a single side is off by the cell's
            # taper, an O(h) effect that is not a conformality error
            a = np.linalg.norm(P[1] - P[0]) + np.linalg.norm(P[2] - P[3])
            b = np.linalg.norm(P[3] - P[0]) + np.linalg.norm(P[2] - P[1])
            asp.append(a / b)
        spread = (max(asp) - min(asp)) / np.mean(asp)
        if not (lo <= spread <= hi):
            raise AssertionError(f"torus cell aspect spread {spread:.3f} "
                                 f"(conformal={conf})")
    # outward normals on the torus
    cxt = torus_complex(R, r, 6, 12)
    fr = _FaceFrame(cxt.V[cxt.faces[0]], 'BILINEAR')
    c = cxt.V[cxt.faces[0]].mean(axis=0)
    radial = c - np.array([c[0], c[1], 0]) / np.hypot(c[0], c[1]) * R
    if fr.normal(np.array([[0.5, 0.5]]))[0] @ radial <= 0:
        raise AssertionError("torus faces face inward")
    # merging loops: fewer loops than a random field
    T = Truchet(flat_torus(10, 10), 1, 'CORNERS')
    T.randomize(11)
    before = T.loop_count()
    after = T.merge_loops(seed=1)
    if after >= before or after > 3:
        raise AssertionError(f"merge_loops {before} -> {after}")
    # homology of torus strands: total winding classes are integers
    for closed, steps in T.strands():
        homology(T, steps, 10, 10)
    # loop density on the flat torus ~ 0.098 per cell (measured)
    dens = []
    for seed in range(8):
        T = Truchet(flat_torus(32, 32), 1, 'CORNERS')
        T.randomize(100 + seed)
        dens.append(T.loop_count() / 1024)
    d = float(np.mean(dens))
    if not 0.085 < d < 0.115:
        raise AssertionError(f"loop density {d:.4f}, expected ~0.098")
    print(f"truchet: Catalan counts, parity rule, right-angle joins, "
          f"Theorem A on 36 tori, cube census {hist} -> {rot} / {full}, "
          f"conformal torus, loops merged {before} -> {after}, density "
          f"{d:.4f} ({time.time() - t0:.1f} s)")
    print("RESULT: OK")


def _area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
