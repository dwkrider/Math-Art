# Hitomezashi on a sphere.
#
# Lay a cube's surface out as six n x n grids, with the stitch lines at
# the half-integer positions k + 1/2 rather than along the cube's edges.
# Then every stitch line runs straight on around the cube and closes up
# into a belt of 4n unit segments.  There are three families of n belts,
# one family around each axis, and each belt takes one bit from that
# axis's word, which sets whether its stitching starts above or below.
# Since 4n is even the alternation closes up consistently, and, as in
# the plane, exactly two stitches meet at every crossing, so the visible
# stitches form disjoint closed loops.  The cube is then inflated onto
# the sphere with the equal-angle (tangent) cube-sphere map.
#
# On a sphere -- unlike the torus -- every design can be 2-coloured: each
# loop is a closed curve that cuts the sphere in two (the Jordan curve
# theorem), so k disjoint loops leave exactly k + 1 regions, and a
# region's colour is just the parity of the loops around it.
#
# Pure NumPy; no bpy.  See patterns/hitomezashi.py for the flat and torus
# versions and the references.
#
# References:
# - Antara Sen and Megan Martinez, "Attainable Symmetry in Generalized
#   Hitomezashi Patterns", Bridges 2024, 227-234 -- the two-word
#   encoding, here extended to three words, one per cube axis.
# - Colin Defant and Noah Kravitz, "Loops and Regions in Hitomezashi
#   Patterns", arXiv:2201.03461 (2022),
#   https://arxiv.org/abs/2201.03461 -- loop structure.

import math
from collections import deque

import numpy as np


def _perimeter2(p2, q2, n2):
    """Position along the boundary of the square [0,n2]^2 (doubled
    units) of a point on it, counter-clockwise from the origin."""
    if q2 == 0:
        return p2
    if p2 == n2:
        return n2 + q2
    if q2 == n2:
        return 3 * n2 - p2
    return 4 * n2 - q2


class SphereDesign:
    """The cube lattice, its visible stitches and the region colouring.

    words: three bit lists (around X, Y and Z), each of length n.
    refine: fine steps per half stitch, for a smoother sphere."""

    def __init__(self, words, refine=2):
        n = len(words[0])
        if any(len(w) != n for w in words):
            raise ValueError("the three words need the same length")
        self.n, self.words = n, [list(w) for w in words]
        self.m = max(1, int(refine))
        self.D = 2 * self.m                       # fine steps per unit
        self.N = n * self.D                       # fine steps per face side
        self._build_quads()
        self._classify_edges()
        self._colour()

    # -- lattice --------------------------------------------------------
    def _build_quads(self):
        N = self.N
        quads = []                                # 4 lattice points each
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            for side in (0, N):
                for i in range(N):
                    for j in range(N):
                        pts = []
                        for (di, dj) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                            P = [0, 0, 0]
                            P[a], P[b], P[c] = side, i + di, j + dj
                            pts.append(tuple(P))
                        if side == 0:             # keep outward winding
                            pts = pts[::-1]
                        quads.append(pts)
        self.quads = quads
        edges = {}
        for qi, q in enumerate(quads):
            for k in range(4):
                e = (q[k], q[(k + 1) % 4])
                key = (min(e), max(e))
                edges.setdefault(key, []).append(qi)
        bad = [k for k, v in edges.items() if len(v) != 2]
        if bad:
            raise AssertionError("cube lattice is not a closed surface")
        self.edges = edges

    def _visible(self, P, Q):
        """Is the fine edge PQ part of a visible stitch?"""
        D, m, n = self.D, self.m, self.n
        c = next(ax for ax in range(3) if P[ax] != Q[ax])
        for b in range(3):
            if b == c or P[b] % D != m:
                continue
            k = P[b] // D                         # belt k around axis b
            p, q = (b + 1) % 3, (b + 2) % 3
            s2 = _perimeter2(P[p] + Q[p], P[q] + Q[q], 2 * self.N)
            seg = ((s2 + D) // (2 * D)) % (4 * n)
            return (seg + self.words[b][k]) % 2 == 1
        return False

    def _classify_edges(self):
        self.visible = {key: self._visible(*key) for key in self.edges}

    # -- colouring ------------------------------------------------------
    def _colour(self):
        Q = len(self.quads)
        nbr = [[] for _ in range(Q)]
        for key, (q1, q2) in self.edges.items():
            flip = 1 if self.visible[key] else 0
            nbr[q1].append((q2, flip))
            nbr[q2].append((q1, flip))
        col = [-1] * Q
        region = [-1] * Q
        consistent, nreg = True, 0
        for start in range(Q):
            if col[start] >= 0:
                continue
            col[start] = 0
            dq = deque([start])
            while dq:
                u = dq.popleft()
                for v, f in nbr[u]:
                    want = col[u] ^ f
                    if col[v] < 0:
                        col[v] = want
                        dq.append(v)
                    elif col[v] != want:
                        consistent = False
        # regions: connected without crossing a visible stitch
        for start in range(Q):
            if region[start] >= 0:
                continue
            region[start] = nreg
            dq = deque([start])
            while dq:
                u = dq.popleft()
                for v, f in nbr[u]:
                    if not f and region[v] < 0:
                        region[v] = nreg
                        dq.append(v)
            nreg += 1
        self.colour, self.region = col, region
        self.consistent, self.n_regions = consistent, nreg

    # -- stitches -------------------------------------------------------
    def loops(self):
        """The visible stitches chained into closed loops of lattice
        points.  Every lattice point on them has exactly two visible
        edges."""
        adj = {}
        for (P, Q), vis in self.visible.items():
            if vis:
                adj.setdefault(P, []).append(Q)
                adj.setdefault(Q, []).append(P)
        if any(len(v) != 2 for v in adj.values()):
            raise AssertionError("a stitch point does not have degree 2")
        seen, out = set(), []
        for start in adj:
            if start in seen:
                continue
            loop, prev, cur = [start], None, start
            seen.add(start)
            while True:
                a, b = adj[cur]
                nxt = b if a == prev else a
                if nxt == start:
                    break
                loop.append(nxt)
                seen.add(nxt)
                prev, cur = cur, nxt
            out.append(loop)
        return out

    # -- geometry -------------------------------------------------------
    def to_sphere(self, pts, radius=1.0):
        """Lattice points -> the sphere, by the equal-angle cube map."""
        P = np.asarray(pts, float) * (2.0 / self.N) - 1.0
        W = np.tan(P * (math.pi / 4))
        W /= np.linalg.norm(W, axis=-1, keepdims=True)
        return W * radius


def sphere_mesh(design, relief=0.0, radius=1.0):
    """The 2-coloured regions as a closed terraced sphere: colour-1
    regions stand at `radius`, colour-0 regions `relief` lower, with
    walls along the stitches.  Returns (V, faces, face_colour)."""
    lo, hi = radius - max(relief, 0.0), radius
    levels = (lo, hi) if relief > 0 else (hi, hi)
    index, keys = {}, []

    def vid(P, lev):
        if relief <= 0:
            lev = 1
        key = (P, lev)
        if key not in index:
            index[key] = len(keys)
            keys.append(key)
        return index[key]

    faces, fcol = [], []
    col = design.colour
    for qi, q in enumerate(design.quads):
        c = col[qi]
        faces.append([vid(P, c) for P in q])
        fcol.append(c)
    walls = []
    if relief > 0:
        for (P, Q), (q1, q2) in design.edges.items():
            if col[q1] == col[q2]:
                continue
            low_q = q1 if col[q1] == 0 else q2
            walls.append((P, Q, low_q))
            faces.append([vid(P, 1), vid(P, 0), vid(Q, 0), vid(Q, 1)])
            fcol.append(1)
    pts = design.to_sphere([k[0] for k in keys])
    rad = np.array([levels[k[1]] for k in keys])
    V = pts * rad[:, None]
    # orient each wall to face its low side
    nq = len(design.quads)
    for w, (P, Q, low_q) in enumerate(walls):
        f = faces[nq + w]
        a, b, c = V[f[0]], V[f[1]], V[f[2]]
        nrm = np.cross(b - a, c - b)
        low_c = V[faces[low_q]].mean(axis=0)
        mid = V[f].mean(axis=0)
        if nrm @ (low_c - mid) < 0:
            faces[nq + w] = f[::-1]
    return V, faces, fcol


def sphere_polylines(design, lift_radius=1.0):
    """Each loop as an (N, 3) polyline on the sphere of `lift_radius`."""
    return [(design.to_sphere(lp, lift_radius), True, len(lp))
            for lp in design.loops()]


def _selftest():
    rng = np.random.default_rng(7)
    trials = 0
    for n in (3, 4, 6, 9):
        for _ in range(6):
            words = [list(rng.integers(0, 2, n)) for _ in range(3)]
            d = SphereDesign(words, refine=1)
            if not d.consistent:
                raise AssertionError("a sphere design failed to 2-colour")
            k = len(d.loops())
            if d.n_regions != k + 1:
                raise AssertionError(f"{k} loops on a sphere should leave "
                                     f"{k + 1} regions, got {d.n_regions}")
            trials += 1
    # closed terraced mesh: every edge in exactly two faces, chi = 2
    d = SphereDesign([[0, 1, 1, 0] * 2] * 3, refine=2)
    V, F, _ = sphere_mesh(d, relief=0.05)
    count = {}
    for f in F:
        for i in range(len(f)):
            e = (min(f[i], f[i - 1]), max(f[i], f[i - 1]))
            count[e] = count.get(e, 0) + 1
    if any(c != 2 for c in count.values()):
        raise AssertionError("terraced sphere is not closed")
    chi = len(V) - len(count) + len(F)
    if chi != 2:
        raise AssertionError(f"terraced sphere has chi {chi}, not 2")
    r = np.linalg.norm(V, axis=1)
    if r.max() > 1 + 1e-9 or r.min() < 0.95 - 1e-9:
        raise AssertionError("sphere radii out of range")
    # outward orientation: signed volume positive
    vol = sum(np.dot(V[f[0]], np.cross(V[f[i]], V[f[i + 1]]))
              for f in F for i in range(1, len(f) - 1)) / 6
    if vol <= 0:
        raise AssertionError("terraced sphere faces point inward")
    print(f"hitomezashi sphere: {trials} designs 2-colour with loops + 1 "
          f"regions; terraced mesh closed, chi 2, volume {vol:.3f}")
    print("RESULT: OK")
