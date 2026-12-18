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
# On a sphere the edges are great-circle arcs, and the curve is the small
# circle about the point where the two edges' great circles meet (Matt
# Zucker's construction), or about the edge midpoint when both points
# lie on one edge: every great circle through that pole crosses the
# small circle square, so the right angles are exact on the sphere
# itself, not just in the flat parameter square.  Zucker works on
# uniform polyhedra, where the two points are always equidistant from
# the pole.  The cube-sphere grid used here has unequal edges once it
# is subdivided, so there the radius is blended between the two ends
# (zero slope at both, so still square to the edges) and the arc is a
# small circle only on the plain cube.
#
# An open patch can be closed: pair the boundary points round each
# boundary component with arcs just outside the patch (close_border), and
# then every strand is a loop and the merge can thread them into one.
#
# Pictures.  The IMAGE arrangement is Bosch and Colley's flexible duotone
# tile: on a square grid the corner regions are checkerboard-coloured
# whatever the tiles, so choosing a tile chooses whether its two corner
# discs or its central band is light, and moving the arc centres along
# the diagonal (endpoints fixed) dials its brightness anywhere in
# 0.30-0.70.  The TEXT arrangement writes letters with the regions: on a
# square grid the vertices of one parity form a 45-degree lattice, each
# cell joins or separates its two such vertices, so a pixel font laid on
# that lattice decides every cell its letters touch.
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
# - David A. Reimann, "Text from Truchet Tiles", Bridges 2009, 325-326
#   -- letters drawn by the regions of a Smith tiling (the font and the
#   tile rule here are this module's own).
# - Robert Bosch and Urchin Colley, "Figurative mosaics from flexible
#   Truchet tiles", Journal of Mathematics and the Arts 7(3-4) (2013),
#   122-135 -- duotone tiles flexed to a target brightness.
# - Matt Zucker, "Squiggle Orbs: Segmented-Torus Truchet Tilings of the
#   Sphere", Bridges 2025, 531-534 -- the small-circle arc that meets
#   great-circle edges at right angles.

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
        self.sphere_radius = None     # set when the faces tile a sphere
        self.torus = None             # (R, r) when it tiles a torus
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

    def unproject(self, X, guess):
        """Local coordinates whose 3-D image lies along the directions
        X from the origin (a radial projection, as onto a sphere):
        Gauss-Newton from `guess`, solving B(s, t) x X = 0."""
        q = np.array(guess, float)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        P = self.P
        for _ in range(8):
            s, t = q[:, 0:1], q[:, 1:2]
            B = self._to3d(q)
            ds = (1 - t) * (P[1] - P[0]) + t * (P[2] - P[3])
            dt = (1 - s) * (P[3] - P[0]) + s * (P[2] - P[1])
            F = np.cross(B, X)
            Js = np.cross(ds, X)
            Jt = np.cross(dt, X)
            a = (Js * Js).sum(1)
            b = (Js * Jt).sum(1)
            d = (Jt * Jt).sum(1)
            gs = (Js * F).sum(1)
            gt = (Jt * F).sum(1)
            det = a * d - b * b
            det = np.where(np.abs(det) < 1e-18, 1e-18, det)
            q[:, 0] -= (d * gs - b * gt) / det
            q[:, 1] -= (a * gt - b * gs) / det
        return q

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
        self.border = []        # closing arcs outside the patch
        self.exact_sphere = True
        self.flex = {}          # face -> arc half-angle (IMAGE)
        self.flip = 0           # global swap of the two region colours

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
        if fi in self.flex:
            out = self._flexed(fi, pair, p, q, samples)
            if out is not None:
                return out
        loc = arc_points(p, n1, q, n2, samples, curvature, style)
        if (style == 'CIRCULAR' and self.exact_sphere
                and self.cx.sphere_radius is not None
                and self.frames[fi].kind == 'BILINEAR'):
            X = self._sphere_arc(fi, pair, samples)
            if X is not None:
                out = self.frames[fi].unproject(X, loc)
                out[0], out[-1] = p, q          # exact shared endpoints
                return out
        return loc

    def _corner_of(self, fi, a, b):
        """The corner between the edges of local points a and b, when
        they are neighbouring edges (k = 1 corner arcs), else None."""
        n = len(self.cx.faces[fi])
        ea, eb = a // self.k, b // self.k
        if (ea + 1) % n == eb:
            return eb
        if (eb + 1) % n == ea:
            return ea
        return None

    def _flexed(self, fi, pair, p, q, samples):
        """Bosch and Colley's flexed arc: the circle through the two
        edge points whose centre lies on the corner's diagonal, bulging
        away from the corner with half-angle self.flex[fi] (pi/4 is the
        quarter circle of an unflexed square tile)."""
        c = self._corner_of(fi, *pair)
        if c is None:
            return None
        C = self.frames[fi].local[c]
        al = self.flex[fi]
        ch = q - p
        L = np.linalg.norm(ch)
        rho = L / (2 * sin(al))
        mid = 0.5 * (p + q)
        u = np.array([-ch[1], ch[0]]) / L
        if u @ (C - mid) < 0:
            u = -u                                  # towards the corner
        ctr = mid + rho * cos(al) * u
        a0 = atan2(p[1] - ctr[1], p[0] - ctr[0])
        a1 = atan2(q[1] - ctr[1], q[0] - ctr[0])
        da = (a1 - a0 + pi) % (2 * pi) - pi
        m = ctr + rho * np.array([cos(a0 + da / 2), sin(a0 + da / 2)])
        if (m - mid) @ u > 0:                       # must bulge outward
            da -= np.sign(da) * 2 * pi
        ang = a0 + da * np.linspace(0.0, 1.0, samples)
        return ctr + rho * np.column_stack([np.cos(ang), np.sin(ang)])

    def _edge_pole(self, fi, local):
        """Unit normal of the great circle carrying a local point's
        edge."""
        f = self.cx.faces[fi]
        i = local // self.k
        a = self.cx.V[f[i]]
        b = self.cx.V[f[(i + 1) % len(f)]]
        n = np.cross(a, b)
        L = np.linalg.norm(n)
        return n / L if L > 1e-12 else None

    def _sphere_arc(self, fi, pair, samples):
        """Zucker's exact arc on a sphere (unit directions), or None.

        The edges are great-circle arcs.  Their two great circles meet
        at a pole c (the corner they share, for neighbouring edges), and
        every great circle through c crosses every small circle about c
        at right angles -- so the small circle about c through the two
        connection points meets both edges exactly square.  That needs
        the points equidistant from c; where the edges differ in length
        the angular radius is blended between the two with zero slope at
        both ends, which keeps the right angles exact."""
        fr = self.frames[fi]
        p, _ = self.local_point(fi, pair[0])
        q, _ = self.local_point(fi, pair[1])
        X1, X2 = fr._to3d(np.array([p, q]))
        X1 = X1 / np.linalg.norm(X1)
        X2 = X2 / np.linalg.norm(X2)
        g1 = self._edge_pole(fi, pair[0])
        g2 = self._edge_pole(fi, pair[1])
        if g1 is None or g2 is None:
            return None
        c = np.cross(g1, g2)
        L = np.linalg.norm(c)
        if L < 1e-6:
            # Both points on one great circle (two points of the same
            # edge): Zucker takes the pole at the edge midpoint, so the
            # arc is the small semicircle about it, turned into the face.
            c = X1 + X2
            if np.linalg.norm(c) < 1e-9:
                return None
            c /= np.linalg.norm(c)
            e1 = X1 - (X1 @ c) * c
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(c, e1)
            ctr = self.cx.V[list(self.cx.faces[fi])].mean(axis=0)
            if (ctr - (ctr @ c) * c) @ e2 < 0:
                e2 = -e2
            rho = np.arccos(np.clip(X1 @ c, -1, 1))
            th = np.linspace(0.0, np.pi, samples)
            return (np.cos(rho) * c[None, :]
                    + np.sin(rho) * (np.cos(th)[:, None] * e1
                                     + np.sin(th)[:, None] * e2))
        c /= L
        if c @ (X1 + X2) < 0:
            c = -c
        e1 = X1 - (X1 @ c) * c
        if np.linalg.norm(e1) < 1e-9:
            return None
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(c, e1)
        r1 = np.arccos(np.clip(X1 @ c, -1, 1))
        r2 = np.arccos(np.clip(X2 @ c, -1, 1))
        th2 = atan2(X2 @ e2, X2 @ e1)
        t = np.linspace(0.0, 1.0, samples)
        h = t * t * (3 - 2 * t)
        th = th2 * t
        rho = r1 + (r2 - r1) * h
        X = (np.cos(rho)[:, None] * c
             + np.sin(rho)[:, None] * (np.cos(th)[:, None] * e1
                                        + np.sin(th)[:, None] * e2))
        return X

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
                 bias=0.5, close=False, image=None, quiet=True):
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
                 closed path.
        IMAGE    Bosch and Colley's flexible duotone mosaic of
                 image(u, v) -> brightness in [0, 1] over the patch
                 (u, v in [0, 1]); square faces, one point per edge.
        TEXT     the letters of cx.letters (a text_complex), raised as
                 one colour; background tiles random, or all turned to
                 leave small discs if `quiet`.
        close    on an open patch, first join the boundary points in
                 pairs just outside it (close_border), so no strand is
                 left open -- with ONE_LOOP, a single closed path."""
        rng = random.Random(seed)
        cx = self.cx
        F = len(cx.faces)
        self.border = []
        self.flex = {}
        self.flip = 0
        if close:
            self.close_border()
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
        elif mode == 'IMAGE':
            self._image(image or (lambda u, v: 0.5))
        elif mode == 'TEXT':
            self._text(rng, quiet)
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

    def _square_faces(self, what):
        if self.k != 1 or any(len(f) != 4 for f in self.cx.faces):
            raise ValueError(f"{what} needs square tiles with one point "
                             f"per edge (the Square tiling)")
        if self.tileset != 'CORNERS':
            raise ValueError(f"{what} needs the corner-arc tile set")

    def _disc_tile(self, fi, corners):
        """Index of the corner tile whose two arcs go round `corners`
        (0 and 2, or 1 and 3)."""
        return 1 if 0 in corners else 0

    def _image(self, image):
        """Bosch and Colley: brightness b becomes b' = 0.3 + 0.4 b.  The
        corner discs of a face have a fixed colour (the checkerboard of
        corner regions), so b' <= 0.5 takes the tile whose discs are
        light (unflexed brightness pi/8 = 0.39), otherwise the one whose
        discs are dark (0.61); then the arcs are flexed until the light
        area is exactly b'."""
        self._square_faces("The image arrangement")
        ok, colour = self.two_colouring()
        cx = self.cx
        C = np.array([cx.V[f].mean(axis=0) for f in cx.faces])[:, :2]
        lo, hi = C.min(axis=0), C.max(axis=0)
        span = np.maximum(hi - lo, 1e-12)
        for fi in range(len(cx.faces)):
            u, v = (C[fi] - lo) / span
            b = 0.3 + 0.4 * min(max(float(image(u, v)), 0.0), 1.0)
            # corner c's region colour is colour ^ (c & 1); light = 1
            light_odd = (colour[fi] ^ 1) == 1
            want_light_discs = b <= 0.5
            corners = (1, 3) if light_odd == want_light_discs else (0, 2)
            self.set_tile(fi, self._disc_tile(fi, corners))
            L = self.frames[fi].local
            area = abs(_area(L))
            disc = (b if want_light_discs else 1.0 - b) * area / 2
            c0 = corners[0]
            p = self.local_point(fi, (c0 - 1) % 4)[0]
            q = self.local_point(fi, c0)[0]
            self.flex[fi] = _flex_angle(L[c0], p, q, disc)

    def _text(self, rng, quiet):
        """Letters on the 45-degree lattice of even vertices: a cell
        with both its even corners in a letter joins them (arcs round its
        odd corners), a cell with just one separates them, and a cell
        with none is background."""
        self._square_faces("The text arrangement")
        cx = self.cx
        if getattr(cx, 'vgrid', None) is None:
            raise ValueError("the text arrangement needs a text panel")
        S = cx.letters
        for fi, f in enumerate(cx.faces):
            i, j = cx.vgrid[f[0]]
            evens = (0, 2) if (i + j) % 2 == 0 else (1, 3)
            odds = (1, 3) if evens == (0, 2) else (0, 2)
            inside = sum(_lattice(cx.vgrid[f[c]]) in S for c in evens)
            if inside == 2:
                corners = odds                 # discs off: evens joined
            elif inside == 1 or quiet:
                corners = evens
            else:
                corners = evens if rng.random() < 0.5 else odds
            self.set_tile(fi, self._disc_tile(fi, corners))
        # the even vertices' regions -- the letters -- take colour 1
        ok, colour = self.two_colouring()
        f0 = cx.faces[0]
        i, j = cx.vgrid[f0[0]]
        ce = 0 if (i + j) % 2 == 0 else 1
        self.flip = 1 ^ colour[0] ^ (ce & 1)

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
        """point id -> list of (face, pair as (from_local, to_local)).
        Border arcs appear as face -(i + 1) with pair (0, 1) or (1, 0)."""
        adj = {}
        for fi, mt in enumerate(self.tiles):
            for a, b in mt:
                pa, pb = self.point_id(fi, a), self.point_id(fi, b)
                adj.setdefault(pa, []).append((fi, (a, b), pb))
                adj.setdefault(pb, []).append((fi, (b, a), pa))
        for i, (fa, la, fb, lb) in enumerate(self.border):
            pa, pb = self.point_id(fa, la), self.point_id(fb, lb)
            adj.setdefault(pa, []).append((-(i + 1), (0, 1), pb))
            adj.setdefault(pb, []).append((-(i + 1), (1, 0), pa))
        return adj

    # -- closing the border of a patch ----------------------------------
    def boundary_loops(self):
        """The connection points on the patch boundary, as cyclic lists
        of (face, local) in boundary order, one list per boundary
        component."""
        cx = self.cx
        k = self.k
        out_of = {}
        for fi, f in enumerate(cx.faces):
            n = len(f)
            for i in range(n):
                if len(cx.edge_faces[cx.edge_key(fi, i)]) == 1:
                    out_of.setdefault(f[i], []).append((fi, i))
        seen = set()
        loops = []
        for v0, lst in out_of.items():
            for he in lst:
                if he in seen:
                    continue
                pts = []
                cur = he
                while cur not in seen:
                    seen.add(cur)
                    fi, i = cur
                    pts.extend((fi, i * k + s) for s in range(k))
                    f = cx.faces[fi]
                    nxt = [h for h in out_of.get(f[(i + 1) % len(f)], [])
                           if h not in seen]
                    if not nxt:
                        break
                    cur = nxt[0]
                loops.append(pts)
        return loops

    def close_border(self):
        """Join the boundary points of an open patch in pairs by arcs
        just outside it, so that every strand closes up.

        Walking round each boundary component, neighbouring points are
        paired; arcs between neighbours never cross one another, so the
        border is itself a valid non-crossing tile for the outside.  Of
        the two ways to pair round a component, the one with more pairs
        turning a corner of a single face is kept (those make round
        corner loops rather than bumps along a straight side).  With
        every strand closed, merge_loops can thread the field onto one
        path."""
        self.border = []
        for pts in self.boundary_loops():
            m = len(pts)
            if m < 2:
                continue
            best = None
            for off in (0, 1):
                prs = [(pts[(off + 2 * j) % m], pts[(off + 2 * j + 1) % m])
                       for j in range(m // 2)]
                score = sum(a[0] == b[0] for a, b in prs)
                if best is None or score > best[0]:
                    best = (score, prs)
            for (fa, la), (fb, lb) in best[1]:
                self.border.append((fa, la, fb, lb))
        return len(self.border)

    def _border_points(self, i, samples, style, curvature):
        """3-D samples and normals of border arc i, from its first
        point to its second."""
        fa, la, fb, lb = self.border[i]
        ends = []
        for fi, lo in ((fa, la), (fb, lb)):
            fr = self.frames[fi]
            p, n_in = self.local_point(fi, lo)
            eps = 1e-4 * max(1.0, float(np.ptp(fr.local, axis=0).max()))
            X0, X1 = fr.to3d(np.array([p, p + eps * n_in]))
            d = X0 - X1
            ends.append((X0, d / np.linalg.norm(d), fr.normal(p)[0]))
        (A, da, N), (B, db, _n) = ends
        e1 = da
        e2 = np.cross(N, e1)
        e2 /= np.linalg.norm(e2)

        def to2(v):
            return np.array([v @ e1, v @ e2])
        loc = arc_points(np.zeros(2), to2(da), to2(B - A), to2(db),
                         samples, curvature, style)
        P = A + loc[:, 0:1] * e1 + loc[:, 1:2] * e2
        return P, np.repeat(N[None, :], len(P), axis=0)

    def step_points(self, fi, pair, samples=12, style='CIRCULAR',
                    curvature=KAPPA):
        """(3-D points, unit normals) along one strand step."""
        if fi < 0:
            P, N = self._border_points(-fi - 1, samples, style, curvature)
            if tuple(pair) == (1, 0):
                P, N = P[::-1], N[::-1]
            return P, N
        loc = self.curve(fi, pair, samples, style, curvature)
        fr = self.frames[fi]
        return fr.to3d(loc), fr.normal(loc)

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
            P, N = self.step_points(fi, (a, b), samples, style, curvature)
            if lift:
                P = P + lift * N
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

    # -- can the field be one loop at all? ------------------------------
    def loop_floor(self):
        """The fewest closed loops the merge can reach, when a parity
        argument settles it, else 1.

        On a sphere -- or a panel whose border has been closed, which is
        the same thing with the outside as one more face -- the curves
        cut the surface into regions of two colours, and the loops are
        one fewer than the regions.  One loop means one region of each
        colour, both discs, so the black region's Euler characteristic
        is 1.  That characteristic is (black corner and gap pieces) +
        the sum over black face pieces of (1 - segments it touches), and
        each face's term mod 2 depends only on its tile.  When every
        face's tiles -- and both pairings of every border -- agree mod
        2, the parity is fixed, and if it is even no tiling of this
        patch is a single loop: at least 2.  Hexagon corner tiles on a
        patch whose border holds an odd number of pairs are the common
        case; any tile set with a face that breaks the tie (all tiles,
        say) escapes it."""
        cx = self.cx
        k = self.k
        if cx.boundary_edges() and not self.border:
            return 1
        if cx.sphere_radius is None and not cx.boundary_edges():
            return 1                # a torus or an unknown closed surface
        ok, colour = self.two_colouring()
        if not ok:
            return 1
        atoms = set()
        chi = 0
        for fi, f in enumerate(cx.faces):
            m = len(f) * k
            for r in range(m):
                if colour[fi] ^ (r & 1):
                    continue
                a, b = (r - 1) % m, r
                if a // k == b // k and k > 1:
                    key = ('g', frozenset((self.point_id(fi, a),
                                           self.point_id(fi, b))))
                else:
                    key = ('v', f[r // k])
                atoms.add(key)
            terms = {self._black_term(t, m, colour[fi])
                     for t in self.choices[len(f)]}
            if len(terms) > 1:
                return 1
            chi += terms.pop()
        for pts in self.boundary_loops():
            if (len(pts) // 2) % 2 == 0:
                return 1            # its two pairings differ mod 2
            # (1 - m/2) is even: the outside adds nothing mod 2
        chi += len(atoms)
        return 2 if chi % 2 == 0 else 1

    @staticmethod
    def _black_term(tile, m, c0):
        """Sum over the tile's colour-0 pieces of (1 - segments), mod 2.
        Segment r (between points r-1 and r) has colour c0 ^ (r & 1)."""
        partner = {}
        for a, b in tile:
            partner[a], partner[b] = b, a
        seen = set()
        tot = 0
        for r0 in range(m):
            if r0 in seen:
                continue
            size = 0
            r = r0
            while r not in seen:
                seen.add(r)
                size += 1
                r = (partner[r] + 1) % m
            if not (c0 ^ (r0 & 1)):
                tot += 1 - size
        return tot % 2

    # -- loop merging (one closed path) --------------------------------
    def merge_loops(self, seed=0, time_limit=3.0):
        """Re-choose tiles to thread the strands onto as few closed loops
        as possible (Reimann's single closed path).  Returns the count.

        Annealing over single-tile changes.  What a change does to the
        loop count depends only on how the face's endpoints are joined
        outside it, so each candidate is scored exactly in time
        proportional to the face (_LoopIndex).  Joins are always taken;
        a change that keeps the count is taken too, which lets the field
        drift along a plateau until a join opens up; a split is taken
        with a chance that falls as the search cools.  Faces with many
        tiles are offered their two-arc re-pairings, the moves that can
        join two strands.  When the border has been closed, its two
        pairings are a move too: they differ in the parity of the
        region count, and on some patches only one of them admits a
        single loop."""
        import math
        import time
        rng = random.Random(seed * 7919 + 17)
        floor = self.loop_floor()
        ix = _LoopIndex(self)
        best = ix.loops()
        best_state = ix.state()
        H = len(ix.points)
        t0 = time.time()
        T0, T1 = 0.6, 0.02
        while best > floor:
            el = time.time() - t0
            if el > time_limit:
                break
            temp = T0 * (T1 / T0) ** (el / time_limit)
            h = rng.randrange(H)
            if len(ix.options[h]) < 2:
                continue
            out = ix.outside(h)
            cur = ix.tile[h]
            now = ix.closed_through(h, cur, out)
            scored = [(ix.closed_through(h, t, out) - now, t)
                      for t in ix.candidates(h, rng)]
            if not scored:
                continue
            dmin = min(d for d, _t in scored)
            if dmin < 0:
                d = dmin
                pick = rng.choice([t for dd, t in scored if dd == dmin])
            else:
                d, pick = rng.choice(scored)
                if d > 0 and rng.random() >= math.exp(-d / temp):
                    continue
            ix.apply(h, pick)
            n = ix.loops()
            if n < best:
                best, best_state = n, ix.state()
        ix.restore(best_state)
        return best

    def _loop_score(self):
        return self.loop_count()


class _LoopIndex:
    """The strands of a Truchet field, indexed for fast loop counting.

    Holders are the faces, plus one per closed border component.  Every
    connection point gets an integer id and is linked to one point per
    holder it lies on.  A walk labels every point with its strand and its
    position along it; from those labels, the points of one holder pair
    up OUTSIDE it, and the closed loops through the holder for any tile
    are the cycles of that tile joined with the outside pairing."""

    def __init__(self, tr):
        self.tr = tr
        cx = tr.cx
        k = tr.k
        pid = {}
        self.points = []            # holder -> global point ids
        self.options = []           # holder -> admissible tiles
        self.tile = []              # holder -> current tile
        self.valid = []             # holder -> set of tiles, or None
        sets = {}
        for fi, f in enumerate(cx.faces):
            self.points.append([pid.setdefault(tr.point_id(fi, loc),
                                               len(pid))
                                for loc in range(len(f) * k)])
            opts = tr.choices[len(f)]
            self.options.append(opts)
            self.tile.append(tr.tiles[fi])
            if len(opts) > 16:
                if len(f) not in sets:
                    sets[len(f)] = set(opts)
                self.valid.append(sets[len(f)])
            else:
                self.valid.append(None)
        F = len(cx.faces)
        self.borders = []           # holder index of each border loop
        if tr.border:
            have = {}
            for fa, la, fb, lb in tr.border:
                a, b = pid[tr.point_id(fa, la)], pid[tr.point_id(fb, lb)]
                have[a], have[b] = b, a
            for pts in tr.boundary_loops():
                g = [pid[tr.point_id(fi, lo)] for fi, lo in pts]
                m = len(g)
                if m < 2 or any(p not in have for p in g):
                    continue
                opts = []
                for off in ((0, 1) if m % 2 == 0 else (0,)):
                    prs = [((off + 2 * j) % m, (off + 2 * j + 1) % m)
                           for j in range(m // 2)]
                    opts.append(tuple(sorted((min(a, b), max(a, b))
                                             for a, b in prs)))
                loc = {p: i for i, p in enumerate(g)}
                cur = tuple(sorted((min(loc[p], loc[have[p]]),
                                    max(loc[p], loc[have[p]]))
                                   for p in g if loc[p] < loc[have[p]]))
                self.borders.append((len(self.points), pts))
                self.points.append(g)
                self.options.append(opts)
                self.tile.append(cur)
                self.valid.append(None)
        self.F = F
        P = self.P = len(pid)
        self.sides = [[] for _ in range(P)]     # (holder, local)
        for h, row in enumerate(self.points):
            for loc, p in enumerate(row):
                self.sides[p].append((h, loc))
        self.mate = [self._mate(h) for h in range(len(self.points))]
        self.nb = [None] * P
        for p in range(P):
            self._link(p)
        self.relabel()

    def _mate(self, h):
        mt = [0] * len(self.points[h])
        for a, b in self.tile[h]:
            mt[a], mt[b] = b, a
        return mt

    def _link(self, p):
        self.nb[p] = [self.points[h][self.mate[h][loc]]
                      for h, loc in self.sides[p]]

    def relabel(self):
        P = self.P
        self.sid = [-1] * P
        self.pos = [0] * P
        self.closed = []
        for p in range(P):
            if self.sid[p] < 0 and len(self.nb[p]) == 1:
                self._walk(p, False)
        for p in range(P):
            if self.sid[p] < 0:
                self._walk(p, True)

    def _walk(self, start, closed):
        s = len(self.closed)
        nb, sid, pos = self.nb, self.sid, self.pos
        prev, cur, i = -1, start, 0
        while True:
            sid[cur] = s
            pos[cur] = i
            i += 1
            n = nb[cur]
            if n[0] != prev:
                nxt = n[0]
            elif len(n) > 1:
                nxt = n[1]          # also a two-point loop's way back
            else:
                nxt = -1
            if nxt < 0 or sid[nxt] == s:
                break
            prev, cur = cur, nxt
        self.closed.append(closed)

    def loops(self):
        return sum(1 for c in self.closed if c)

    def outside(self, h):
        """For each local point of holder h, its partner along the route
        outside h, or -1 where that route runs to an open end."""
        row = self.points[h]
        mt = self.mate[h]
        by = {}
        for loc, p in enumerate(row):
            by.setdefault(self.sid[p], []).append(loc)
        out = [-1] * len(row)
        for s, locs in by.items():
            locs.sort(key=lambda lo: self.pos[row[lo]])
            n = len(locs)
            if self.closed[s]:
                if n == 2:
                    out[locs[0]], out[locs[1]] = locs[1], locs[0]
                    continue
                # consecutive points along the loop alternate between an
                # arc of h and a route outside it
                ph = 1 if mt[locs[0]] == locs[1] else 0
                for j in range(ph, n + ph, 2):
                    a, b = locs[j % n], locs[(j + 1) % n]
                    out[a], out[b] = b, a
            else:
                for j in range(1, n - 1, 2):
                    a, b = locs[j], locs[j + 1]
                    out[a], out[b] = b, a
        return out

    @staticmethod
    def closed_through(h, tile, out):
        """Closed loops through the holder when it carries `tile`."""
        m = len(out)
        par = list(range(m))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        for a, b in tile:
            par[find(a)] = find(b)
        for a in range(m):
            if out[a] >= 0:
                par[find(a)] = find(out[a])
        roots = {find(a) for a in range(m)}
        return len(roots - {find(a) for a in range(m) if out[a] < 0})

    def candidates(self, h, rng):
        """Tiles to try on holder h: all of them when there are few, else
        the admissible re-pairings of two of its arcs."""
        cur = self.tile[h]
        valid = self.valid[h]
        if valid is None:
            return [t for t in self.options[h] if t != cur]
        arcs = list(cur)
        out = []
        for i in range(len(arcs)):
            for j in range(i + 1, len(arcs)):
                (a, b), (c, d) = arcs[i], arcs[j]
                rest = arcs[:i] + arcs[i + 1:j] + arcs[j + 1:]
                for p, q in (((a, c), (b, d)), ((a, d), (b, c))):
                    t = tuple(sorted(rest + [(min(p), max(p)),
                                             (min(q), max(q))]))
                    if t in valid:
                        out.append(t)
        for _ in range(4):
            out.append(self.options[h][rng.randrange(len(self.options[h]))])
        return [t for t in out if t != cur]

    def apply(self, h, tile):
        self.tile[h] = tile
        self.mate[h] = self._mate(h)
        for p in self.points[h]:
            self._link(p)
        self.relabel()

    def state(self):
        return list(self.tile)

    def restore(self, tiles):
        """Write a tile list back into the field (faces and border)."""
        tr = self.tr
        for fi in range(self.F):
            tr.tiles[fi] = tiles[fi]
        if self.borders:
            tr.border = []
            for h, pts in self.borders:
                for a, b in tiles[h]:
                    (fa, la), (fb, lb) = pts[a], pts[b]
                    tr.border.append((fa, la, fb, lb))


def _flex_angle(C, p, q, area):
    """Half-angle of the arc from p to q (centre on the corner C's side
    of the chord, bulging away from C) that cuts off `area` around C.
    The area is the triangle C p q plus a circular segment, which grows
    monotonically with the half-angle; clamped to (0, pi/2]."""
    tri = abs(_area(np.array([C, p, q])))
    chord = float(np.linalg.norm(q - p))
    seg = area - tri

    def segment(a):
        r = chord / (2 * sin(a))
        return r * r * (a - sin(a) * cos(a))
    if seg <= segment(1e-3):
        return 1e-3
    if seg >= segment(pi / 2):
        return pi / 2
    lo, hi = 1e-3, pi / 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if segment(mid) < seg:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _lattice(ij):
    """(a, b) on the 45-degree lattice of an even vertex (i, j)."""
    i, j = ij
    return ((i + j) // 2, (j - i) // 2)


# A 5 x 7 pixel font (this module's own), seven rows top to bottom.
_FONT = {
    'A': ('.###.', '#...#', '#...#', '#####',
          '#...#', '#...#', '#...#'),
    'B': ('####.', '#...#', '#...#', '####.',
          '#...#', '#...#', '####.'),
    'C': ('.###.', '#...#', '#....', '#....',
          '#....', '#...#', '.###.'),
    'D': ('####.', '#...#', '#...#', '#...#',
          '#...#', '#...#', '####.'),
    'E': ('#####', '#....', '#....', '####.',
          '#....', '#....', '#####'),
    'F': ('#####', '#....', '#....', '####.',
          '#....', '#....', '#....'),
    'G': ('.###.', '#...#', '#....', '#.###',
          '#...#', '#...#', '.####'),
    'H': ('#...#', '#...#', '#...#', '#####',
          '#...#', '#...#', '#...#'),
    'I': ('#####', '..#..', '..#..', '..#..',
          '..#..', '..#..', '#####'),
    'J': ('..###', '...#.', '...#.', '...#.',
          '...#.', '#..#.', '.##..'),
    'K': ('#...#', '#..#.', '#.#..', '##...',
          '#.#..', '#..#.', '#...#'),
    'L': ('#....', '#....', '#....', '#....',
          '#....', '#....', '#####'),
    'M': ('#...#', '##.##', '#.#.#', '#.#.#',
          '#...#', '#...#', '#...#'),
    'N': ('#...#', '##..#', '#.#.#', '#..##',
          '#...#', '#...#', '#...#'),
    'O': ('.###.', '#...#', '#...#', '#...#',
          '#...#', '#...#', '.###.'),
    'P': ('####.', '#...#', '#...#', '####.',
          '#....', '#....', '#....'),
    'Q': ('.###.', '#...#', '#...#', '#...#',
          '#.#.#', '#..#.', '.##.#'),
    'R': ('####.', '#...#', '#...#', '####.',
          '#.#..', '#..#.', '#...#'),
    'S': ('.####', '#....', '#....', '.###.',
          '....#', '....#', '####.'),
    'T': ('#####', '..#..', '..#..', '..#..',
          '..#..', '..#..', '..#..'),
    'U': ('#...#', '#...#', '#...#', '#...#',
          '#...#', '#...#', '.###.'),
    'V': ('#...#', '#...#', '#...#', '#...#',
          '#...#', '.#.#.', '..#..'),
    'W': ('#...#', '#...#', '#...#', '#.#.#',
          '#.#.#', '#.#.#', '.#.#.'),
    'X': ('#...#', '#...#', '.#.#.', '..#..',
          '.#.#.', '#...#', '#...#'),
    'Y': ('#...#', '#...#', '.#.#.', '..#..',
          '..#..', '..#..', '..#..'),
    'Z': ('#####', '....#', '...#.', '..#..',
          '.#...', '#....', '#####'),
    '0': ('.###.', '#...#', '#..##', '#.#.#',
          '##..#', '#...#', '.###.'),
    '1': ('..#..', '.##..', '..#..', '..#..',
          '..#..', '..#..', '.###.'),
    '2': ('.###.', '#...#', '....#', '...#.',
          '..#..', '.#...', '#####'),
    '3': ('#####', '...#.', '..#..', '...#.',
          '....#', '#...#', '.###.'),
    '4': ('...#.', '..##.', '.#.#.', '#..#.',
          '#####', '...#.', '...#.'),
    '5': ('#####', '#....', '####.', '....#',
          '....#', '#...#', '.###.'),
    '6': ('..##.', '.#...', '#....', '####.',
          '#...#', '#...#', '.###.'),
    '7': ('#####', '....#', '...#.', '..#..',
          '.#...', '.#...', '.#...'),
    '8': ('.###.', '#...#', '#...#', '.###.',
          '#...#', '#...#', '.###.'),
    '9': ('.###.', '#...#', '#...#', '.####',
          '....#', '...#.', '.##..'),
    ' ': ('.....', '.....', '.....', '.....',
          '.....', '.....', '.....'),
    '.': ('.....', '.....', '.....', '.....',
          '.....', '.##..', '.##..'),
    ',': ('.....', '.....', '.....', '.....',
          '.##..', '.##..', '.#...'),
    '!': ('..#..', '..#..', '..#..', '..#..',
          '.....', '..#..', '.....'),
    '?': ('.###.', '#...#', '....#', '...#.',
          '..#..', '.....', '..#..'),
    '-': ('.....', '.....', '.....', '#####',
          '.....', '.....', '.....'),
    '+': ('.....', '..#..', '..#..', '#####',
          '..#..', '..#..', '.....'),
    '=': ('.....', '.....', '#####', '.....',
          '#####', '.....', '.....'),
    "'": ('..#..', '..#..', '.#...', '.....',
          '.....', '.....', '.....'),
    '&': ('.##..', '#..#.', '#.#..', '.#...',
          '#.#.#', '#..#.', '.##.#'),
    # capital pi: the text is upper-cased before lookup, so pi maps here
    '\u03a0': ('#####', '.#.#.', '.#.#.', '.#.#.',
               '.#.#.', '.#.#.', '##..#'),
}


def glyph_pixels(text):
    """Pixels (a, b) of text in the 5 x 7 font, b up; letters advance 6
    columns.  '|' starts a new line, 9 rows down, and each line is
    centred on the longest (Reimann sets "Bridges" over "2009").  Every
    pixel sits on the even lattice, so his parity condition on letter,
    word and baseline spacing holds for any spacing.  Unknown characters
    draw as blanks."""
    lines = text.upper().split('|')
    width = max(len(ln) for ln in lines)
    S = set()
    for row, ln in enumerate(lines):
        shift = 3 * (width - len(ln))
        for n, ch in enumerate(ln):
            g = _FONT.get(ch)
            if g is None:
                continue
            for r in range(7):
                for c in range(5):
                    if g[r][c] == '#':
                        S.add((shift + n * 6 + c, 6 - r - 9 * row))
    return S


def thicken(S):
    """Make diagonal pixel steps 4-connected (a cell can join only
    lattice neighbours, so a diagonal step would break the letter)."""
    S = set(S)
    for a, b in list(S):
        for da, db in ((1, 1), (1, -1)):
            if (a + da, b + db) in S and (a + da, b) not in S and \
                    (a, b + db) not in S:
                S.add((a + da, b) if db > 0 else (a, b + db))
    return S


def text_complex(text, margin=2, span=2.0):
    """A square grid turned 45 degrees and trimmed to a rectangle round
    a line of text, with the text's pixels on its even vertices.  Returns
    a Complex carrying .vgrid (integer (i, j) per vertex) and .letters
    (the set of lattice pixels)."""
    S = thicken(glyph_pixels(text))
    if not S:
        S = {(0, 0)}
        letters = set()
    else:
        letters = S
    A = [a for a, _ in S]
    B = [b for _, b in S]
    a0, a1 = min(A) - margin, max(A) + margin
    b0, b1 = min(B) - margin, max(B) + margin
    cells = []
    for i in range(a0 - b1 - 2, a1 - b0 + 3):
        for j in range(a0 + b0 - 2, a1 + b1 + 3):
            ca, cb = (i + j + 1) / 2, (j - i) / 2
            if a0 - 0.5 <= ca <= a1 + 0.5 and b0 - 0.5 <= cb <= b1 + 0.5:
                cells.append((i, j))
    index, verts, vgrid, faces, addr = {}, [], [], [], []
    for i, j in cells:
        f = []
        for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
            key = (i + di, j + dj)
            if key not in index:
                index[key] = len(verts)
                vgrid.append(key)
                verts.append(((key[0] + key[1]) / 2, (key[1] - key[0]) / 2))
            f.append(index[key])
        faces.append(f)
    V = np.array(verts, float)
    lo, hi = V.min(axis=0), V.max(axis=0)
    V = (V - 0.5 * (lo + hi)) * (span / max(hi - lo))
    cx = Complex(V, faces, 'PLANE')
    cx.vgrid = vgrid
    cx.letters = letters
    return cx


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
    cx = Complex(verts, faces, 'BILINEAR', addr, edges,
                 project=torus_projection(R, r))
    cx.torus = (R, r)
    return cx


def _even_count(x, lo=4):
    return max(lo, 2 * int(round(x / 2)))


def even_torus_complex(R, r, n, relax=20, _nudge=0):
    """A torus of revolution covered by quads of nearly one size: n cells
    around the axis at the tube's top (radius R), rings spaced evenly
    round the tube, and each ring given as many cells as its
    circumference holds -- more on the outside of the hole than the
    inside.  Where the count changes between two rings, one cell becomes
    three by the all-quad transition (a cell split into a lower quad and
    three upper ones), so every face stays a quad and every cycle of
    vertices keeps the parity the two-colouring needs.  The vertices are
    then relaxed on the torus (umbrella smoothing, re-projected) so the
    cells even out.  No torus of revolution has a flat grid of equal
    squares, since it is curved; this trades the conformal grid's
    shrinking cells on the inside for a few odd-sized cells where the
    count changes."""
    ell = 2 * pi * R / n
    m = _even_count(2 * pi * r / ell)
    us = 2 * pi * np.arange(m) / m
    N = [_even_count(2 * pi * (R + r * cos(u)) / ell) for u in us]
    golden = 0.6180339887498949
    uv = []
    ring = []
    for i, u in enumerate(us):
        phase = 2 * pi * ((i * golden) % 1.0) / N[i]
        ring.append(list(range(len(uv), len(uv) + N[i])))
        uv.extend((u, phase + 2 * pi * k / N[i]) for k in range(N[i]))
    faces = []
    for i in range(m):
        lo, hi = ring[i], ring[(i + 1) % m]
        u0, u1 = us[i], us[i] + 2 * pi / m
        flip = len(hi) < len(lo)
        if flip:                          # build from the shorter ring
            lo, hi = hi, lo
            u0, u1 = u1, u0
        a, b = len(lo), len(hi)
        c = (b - a) // 2
        if c > a:
            raise ValueError("tube too fat for the transition")
        # start the upper ring above the lower ring's first vertex
        v0 = uv[lo[0]][1]
        shift = min(range(b), key=lambda t: abs(
            ((uv[hi[t]][1] - v0 + pi) % (2 * pi)) - pi))
        if i == 0:
            shift += _nudge
        hi = hi[shift % b:] + hi[:shift % b]
        off = ((i * golden * 3.7) % 1.0) * a / max(c, 1)
        sel = {int((k + 0.5) * a / c + off) % a for k in range(c)} \
            if c else set()
        while len(sel) < c:               # (never, but keep the count)
            sel.add(next(j for j in range(a) if j not in sel))
        t = 0
        new = []
        for j in range(a):
            B0, B1 = lo[j], lo[(j + 1) % a]
            T = [hi[(t + q) % b] for q in range(4)]
            if j in sel:
                vb0 = uv[B0][1]
                vb1 = vb0 + ((uv[B1][1] - vb0) % (2 * pi))
                um = 0.5 * (u0 + u1)
                q1, q2 = len(uv), len(uv) + 1
                uv.append((um, vb0 + (vb1 - vb0) / 3))
                uv.append((um, vb0 + 2 * (vb1 - vb0) / 3))
                new += [[B0, B1, q2, q1], [B0, q1, T[1], T[0]],
                        [q1, q2, T[2], T[1]], [q2, B1, T[3], T[2]]]
                t += 3
            else:
                new.append([B0, B1, T[1], T[0]])
                t += 1
        if t != b:
            raise AssertionError("transition count")
        faces += [f[::-1] for f in new] if flip else new
    if _nudge == 0 and not _bipartite(faces, len(uv)):
        return even_torus_complex(R, r, n, relax, 1)
    uv = np.array(uv, float)
    # straighten the cells: slide each ring vertex along its own ring
    # (u fixed, so the rings stay evenly spaced round the tube) to the
    # mean of its neighbours, and move the transition vertices freely
    nb = [set() for _ in range(len(uv))]
    for f in faces:
        for k in range(4):
            nb[f[k]].update((f[k - 1], f[(k + 1) % 4]))
    rows = np.repeat(np.arange(len(uv)), [len(q) for q in nb])
    cols = np.array([q for s_ in nb for q in s_])
    deg = np.array([len(q) for q in nb], float)
    free = np.zeros(len(uv), bool)
    free[sum(N):] = True
    for _ in range(relax):
        dv = (uv[cols, 1] - uv[rows, 1] + pi) % (2 * pi) - pi
        du = uv[cols, 0] - uv[rows, 0]
        du = (du + pi) % (2 * pi) - pi
        sv = np.zeros(len(uv))
        su = np.zeros(len(uv))
        np.add.at(sv, rows, dv)
        np.add.at(su, rows, du)
        uv[:, 1] += 0.5 * sv / deg
        uv[free, 0] += 0.5 * su[free] / deg[free]
    V = np.column_stack([(R + r * np.cos(uv[:, 0])) * np.cos(uv[:, 1]),
                         (R + r * np.cos(uv[:, 0])) * np.sin(uv[:, 1]),
                         r * np.sin(uv[:, 0])])
    project = torus_projection(R, r)
    cx = Complex(V, faces, 'BILINEAR', project=project)
    cx.torus = (R, r)
    return cx


def _bipartite(faces, nv):
    """Can the vertices be 2-coloured along the edges of these faces?"""
    adj = [[] for _ in range(nv)]
    for f in faces:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            adj[a].append(b)
            adj[b].append(a)
    col = [-1] * nv
    for s0 in range(nv):
        if col[s0] >= 0:
            continue
        col[s0] = 0
        stack = [s0]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if col[y] < 0:
                    col[y] = 1 - col[x]
                    stack.append(y)
                elif col[y] == col[x]:
                    return False
    return True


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
    cx = Complex(V * radius, faces, 'BILINEAR',
                 project=sphere_projection(radius) if spherify else None)
    if spherify:
        cx.sphere_radius = radius
    return cx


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


def main_piece(cx):
    """(complex, dropped): the largest set of faces joined edge to edge,
    and how many faces were left out.  A tiling clipped to a panel can
    leave a tile or two touching the rest only at a corner; no strand
    crosses a corner, so each such island holds a loop of its own and a
    single closed path is out of reach until it goes."""
    F = len(cx.faces)
    comp = [-1] * F
    sizes = []
    for s in range(F):
        if comp[s] >= 0:
            continue
        c = len(sizes)
        comp[s] = c
        stack, n = [s], 0
        while stack:
            fi = stack.pop()
            n += 1
            for g in cx.face_neighbours(fi):
                if comp[g] < 0:
                    comp[g] = c
                    stack.append(g)
        sizes.append(n)
    if len(sizes) <= 1:
        return cx, 0
    big = max(range(len(sizes)), key=sizes.__getitem__)
    keep = [fi for fi in range(F) if comp[fi] == big]
    used = sorted({v for fi in keep for v in cx.faces[fi]})
    re = {v: i for i, v in enumerate(used)}
    out = Complex(cx.V[used], [[re[v] for v in cx.faces[fi]] for fi in keep],
                  [cx.kind[fi] for fi in keep],
                  None if cx.addr is None else [cx.addr[fi] for fi in keep],
                  project=cx.project)
    out.sphere_radius = cx.sphere_radius
    return out, F - len(keep)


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

def _selftest_even_torus():
    # even-size torus: a quad torus (chi 0), 2-colourable, with tiles
    # the same size inside the hole as outside, where the conformal grid
    # differs several-fold
    for t in (0.2, 0.4, 0.7):
        R = 1 / (1 + t)
        r = t * R
        cx = even_torus_complex(R, r, 32)
        E = {tuple(sorted((f[k], f[(k + 1) % 4]))) for f in cx.faces
             for k in range(4)}
        if any(len(f) != 4 for f in cx.faces) or                 len(cx.V) - len(E) + len(cx.faces) != 0:
            raise AssertionError("even torus is not a quad torus")
        if not _bipartite(cx.faces, len(cx.V)):
            raise AssertionError("even torus cannot be 2-coloured")
        P = cx.V[np.array(cx.faces)]
        A = 0.5 * (np.linalg.norm(np.cross(P[:, 1] - P[:, 0],
                                           P[:, 2] - P[:, 0]), axis=1)
                   + np.linalg.norm(np.cross(P[:, 2] - P[:, 0],
                                             P[:, 3] - P[:, 0]), axis=1))
        rho = np.hypot(P[:, :, 0].mean(1), P[:, :, 1].mean(1))
        ratio = A[rho > R + 0.5 * r].mean() / A[rho < R - 0.5 * r].mean()
        if not 0.85 < ratio < 1.2:
            raise AssertionError(f"even torus t={t}: outside/inside "
                                 f"tile size {ratio:.2f}")
        if np.abs(np.linalg.norm(cx.project(cx.V)[0] - cx.V, axis=1)).max()                 > 1e-9:
            raise AssertionError("even torus vertices off the surface")
        tr = Truchet(cx, 1, 'CORNERS')
        tr.assemble('RANDOM', seed=3)
        if not tr.two_colouring()[0]:
            raise AssertionError("even torus colouring")


def _selftest():
    import time
    t0 = time.time()
    _selftest_even_torus()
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
    # Zucker: on the sphere the arcs cross the great-circle edges square
    # -- k = 1 corners, and k = 2 with every tile, whose same-edge pairs
    # take Zucker's edge-midpoint pole
    worst = 0.0
    for k, tiles in ((1, 'CORNERS'), (2, 'ALL')):
        T = Truchet(cube_sphere(5), k, tiles)
        T.randomize(3)
        for fi, mt in enumerate(T.tiles):
            for pr in mt:
                if T._sphere_arc(fi, pr, 3) is None:
                    raise AssertionError("sphere arc fell back to flat")
                X = T.frames[fi].to3d(T.curve(fi, pr, 2001))
                for end, nb, lo in ((0, 1, pr[0]), (-1, -2, pr[1])):
                    tan = X[nb] - X[end]
                    tan /= np.linalg.norm(tan)
                    edge = np.cross(T._edge_pole(fi, lo), X[end])
                    worst = max(worst, abs(tan @ edge))
    T = Truchet(cube_sphere(5), 1, 'CORNERS')
    T.randomize(3)
    if worst > 2e-3:
        raise AssertionError(f"sphere arcs meet edges at cos {worst:.4f}")
    T.regions(8)
    # a closed border makes every strand a loop, and the square panel
    # threads onto one
    for g in (4, 7):
        T = Truchet(square_grid(g, g), 1, 'CORNERS')
        T.assemble('ONE_LOOP', seed=g, close=True)
        st = T.strands()
        if any(not c for c, _ in st) or len(st) != 1:
            raise AssertionError(f"{g} x {g} panel: {len(st)} strands "
                                 f"after closing the border")
        for _c, steps in st:
            T.polyline(steps, samples=5)
    # the merge's scoring: the loop change it predicts for a tile is the
    # change a full recount sees, on faces and on the closed border
    import importlib
    try:
        tg = importlib.import_module(__package__.rsplit('.', 1)[0]
                                     + '.tiling_generator')
    except (ImportError, AttributeError, TypeError, ValueError):
        tg = importlib.import_module('tiling_generator')
    rng = random.Random(5)
    for name, k, ts in (('RHOMBITRIHEX', 2, 'ALL'), ('HEX', 1, 'CORNERS'),
                        ('TRUNCSQ', 1, 'CORNERS')):
        T = Truchet(plane_complex(tg.substrate_faces(name, 3, 3)), k, ts)
        T.assemble('RANDOM', seed=3, close=True)
        ix = _LoopIndex(T)
        for _ in range(60):
            h = rng.randrange(len(ix.points))
            cand = ix.candidates(h, rng)
            if not cand:
                continue
            t = rng.choice(cand)
            out = ix.outside(h)
            d = (ix.closed_through(h, t, out)
                 - ix.closed_through(h, ix.tile[h], out))
            n0 = ix.loops()
            ix.apply(h, t)
            ix.restore(ix.state())
            if ix.loops() - n0 != d or T.loop_count() != ix.loops():
                raise AssertionError(f"{name}: predicted {d}, got "
                                     f"{ix.loops() - n0}")
    # one closed path where the old single-switch merge stalled (~60
    # loops on the rhombitrihexagonal, ~90 on the truncated hexagonal)
    for name, k, ts in (('RHOMBITRIHEX', 2, 'ALL'), ('TRUNCHEX', 2, 'ALL'),
                        ('TRUNCTRIHEX', 1, 'ALL'), ('SNUBSQ', 2, 'ALL')):
        cx, _d = main_piece(plane_complex(tg.substrate_faces(name, 5, 5)))
        T = Truchet(cx, k, ts)
        T.assemble('ONE_LOOP', seed=1, close=True)
        if T.loop_count() != 1:
            raise AssertionError(f"{name}: {T.loop_count()} loops")
    # parity: hexagon corner tiles on a border of an odd number of pairs
    # can never be one loop, and the merge stops at the 2 it proves
    cx = plane_complex(tg.substrate_faces('HEX', 10, 10))
    T = Truchet(cx, 1, 'CORNERS')
    T.close_border()
    if len(T.boundary_loops()[0]) // 2 % 2 != 1 or T.loop_floor() != 2:
        raise AssertionError("hex corner tiles: parity floor not found")
    T.assemble('ONE_LOOP', seed=0, close=True)
    if T.loop_count() != 2:
        raise AssertionError(f"hex corners: {T.loop_count()} loops")
    T = Truchet(cx, 1, 'ALL')
    T.close_border()
    if T.loop_floor() != 1:
        raise AssertionError("all tiles on hexagons break the parity")
    # an island touching the panel only at a corner is left out
    cx = plane_complex(tg.substrate_faces('DELTOIDAL', 10, 10))
    cx2, dropped = main_piece(cx)
    if dropped != 1 or len(cx2.faces) != len(cx.faces) - 1:
        raise AssertionError(f"deltoidal islands: {dropped}")
    T = Truchet(cx2, 1, 'CORNERS')
    T.assemble('ONE_LOOP', seed=0, close=True)
    if T.loop_count() != 1:
        raise AssertionError(f"deltoidal: {T.loop_count()} loops")
    # Bosch and Colley: flexed tiles hit the brightness exactly
    T = Truchet(square_grid(6, 6), 1, 'CORNERS')
    T.assemble('IMAGE', image=lambda u, v: u * v)
    ok, colour = T.two_colouring()
    light = np.zeros(36)
    total = np.zeros(36)
    for fi, bit, poly in T.regions(240):
        a = abs(_area(poly))
        total[fi] += a
        if colour[fi] ^ bit ^ T.flip:
            light[fi] += a
    C = np.array([T.cx.V[f].mean(axis=0) for f in T.cx.faces])[:, :2]
    uv = (C - C.min(axis=0)) / np.ptp(C, axis=0)
    want = 0.3 + 0.4 * uv[:, 0] * uv[:, 1]
    if np.abs(light / total - want).max() > 1e-3:
        raise AssertionError("flexed brightness misses its target")
    # text: every letter pixel lies in a region of the raised colour, and
    # two pixels share a region iff they are joined within the letter
    rows = {b // 9 for _a, b in glyph_pixels("HI|THERE")}
    if len(rows) != 2:
        raise AssertionError("'|' must start a second line")
    cx = text_complex("A")
    T = Truchet(cx, 1, 'CORNERS')
    T.assemble('TEXT')
    ok, colour = T.two_colouring()
    if not ok:
        raise AssertionError("text panel must 2-colour")
    for fi, f in enumerate(cx.faces):
        for c in range(4):
            if _lattice(cx.vgrid[f[c]]) in cx.letters and                     (cx.vgrid[f[c]][0] + cx.vgrid[f[c]][1]) % 2 == 0:
                if colour[fi] ^ (c & 1) ^ T.flip != 1:
                    raise AssertionError("letter pixel not raised")
    print(f"truchet: Catalan counts, parity rule, right-angle joins, "
          f"Theorem A on 36 tori, cube census {hist} -> {rot} / {full}, "
          f"conformal torus, loops merged {before} -> {after}, density "
          f"{d:.4f}, Zucker sphere arcs (cos {worst:.1e}), closed "
          f"borders, flexed brightness, text ({time.time() - t0:.1f} s)")
    print("RESULT: OK")


def _area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
