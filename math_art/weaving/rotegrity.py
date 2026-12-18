# Rotegrities: spheres of straps that rest on one another.
#
# Part of the Math Art weaving engine (`math_art/weaving/`).  Python + numpy
# only -- no `bpy` -- so the engine imports and self-tests headlessly;
# the registered operators stay in their flat generator modules.
#
# Start from a polyhedron on the unit sphere.  Every edge becomes a strap
# along a great circle; the strap is turned about the edge's midpoint by
# the twist angle, so near each vertex the straps no longer meet in one
# point but in a small ring, each strap crossing the one before it round
# the vertex.  A rotegrity (a reciprocal frame, or nexorade) is the
# version in which each strap stops exactly there: its end rests on the
# previous strap round the vertex, and so carries its load into it.  No
# fasteners, no cables -- the straps lock one another in a closed loop
# round every vertex.
#
# Nothing here is tuned.  A strap's end is the intersection of its great
# circle with its neighbour's, taken on the vertex's side of the sphere,
# so once the twist is chosen every strap length follows.  Each end
# must land between the two ends of the strap it rests on (checked), and
# no strap may pass through one it does not touch: past some twist, which
# depends on the seed, straps start to collide, and `contact_report`
# measures that clearance.  Straps of a geodesic sphere come in a few length
# classes, which is what makes a physical kit practical.
#
# Layering.  A strap's end lies ON the neighbour it rests on, so at that
# point the two straps are stacked: the resting strap one strap
# thickness further out.  Each strap therefore rides high at its ends
# and low between the two points where its neighbours rest on it, with a
# smooth bend between -- the way a strap rotegrity sits in reality --
# and the straps touch at every contact without passing through one
# another.
#
# References:
# - Adrian Rossiter, Antiprism, the `rotegrity` program
#   (https://antiprism.com/programs/rotegrity.html) -- rotegrity and
#   nexorade models from polyhedra and geodesic spheres.
# - O. Baverel et al., "Nexorades" -- the term for structures of
#   mutually supporting members.
# - D. G. Emmerich, "Structures Tendues et Autotendantes", 1988.
# - C. Kitrick, "A unified approach to class I, II & III geodesic
#   domes", International Journal of Space Structures 5, 1990.

import math
from math import sin, cos

import numpy as np

try:                                  # inside the math_art package
    from ..polyhedra.seeds import seed_poly as _shared_seed
    from ..polyhedra.conway import apply_conway
except ImportError:                   # flat import (test runner)
    from polyhedra.seeds import seed_poly as _shared_seed
    from polyhedra.conway import apply_conway


PHI = (1 + 5 ** 0.5) / 2

PLATONIC = ('TETRA', 'OCTA', 'CUBE', 'ICOSA', 'DODECA')


def seed_poly(kind):
    """Platonic seed normalised to unit circumradius."""
    return _shared_seed(kind, unit=True)


def _unit(v):
    l = math.sqrt(sum(x * x for x in v)) or 1.0
    return tuple(x / l for x in v)


def geodesic(V, F, freq):
    """Class-I geodesic subdivision of a triangular polyhedron,
    projected to the unit sphere."""
    if freq <= 1:
        return V, F
    verts = list(V)
    key = {}
    faces = []

    def vid(p):
        k = (round(p[0], 9), round(p[1], 9), round(p[2], 9))
        if k not in key:
            key[k] = len(verts)
            verts.append(p)
        return key[k]

    for f in F:
        if len(f) != 3:
            raise ValueError("geodesic subdivision needs triangles")
        A, B, C = (V[i] for i in f)
        grid = {}
        for i in range(freq + 1):
            for j in range(freq + 1 - i):
                k = freq - i - j
                p = _unit(tuple((i * A[c] + j * B[c] + k * C[c]) / freq
                                for c in range(3)))
                grid[(i, j)] = vid(p)
        for i in range(freq):
            for j in range(freq - i):
                faces.append([grid[(i, j)], grid[(i + 1, j)],
                              grid[(i, j + 1)]])
                if j < freq - i - 1:
                    faces.append([grid[(i + 1, j)], grid[(i + 1, j + 1)],
                                  grid[(i, j + 1)]])
    return verts, faces


def sphere_seed(seed='ICOSA', freq=1):
    """(V, F) on the unit sphere: a Platonic solid by name, or any
    Conway word, with class-I geodesic subdivision when every face is a
    triangle."""
    if seed in PLATONIC:
        V, F = seed_poly(seed)
    else:
        V, F = apply_conway(seed)
        c = [sum(v[k] for v in V) / len(V) for k in range(3)]
        V = [_unit(tuple(v[k] - c[k] for k in range(3))) for v in V]
    V = [_unit(tuple(v)) for v in V]
    if freq > 1 and all(len(f) == 3 for f in F):
        V, F = geodesic(V, F, freq)
    return V, F


def _rodrigues(p, axis, ang):
    c, s = cos(ang), sin(ang)
    d = sum(axis[k] * p[k] for k in range(3))
    cr = (axis[1] * p[2] - axis[2] * p[1],
          axis[2] * p[0] - axis[0] * p[2],
          axis[0] * p[1] - axis[1] * p[0])
    return tuple(p[k] * c + cr[k] * s + axis[k] * d * (1 - c)
                 for k in range(3))


def _slerp(a, b, t):
    d = max(-1.0, min(1.0, sum(a[k] * b[k] for k in range(3))))
    om = math.acos(d)
    if om < 1e-9:
        return a
    sa = sin((1 - t) * om) / sin(om)
    sb = sin(t * om) / sin(om)
    return _unit(tuple(a[k] * sa + b[k] * sb for k in range(3)))


def _edges(F):
    edges = {}
    for f in F:
        m = len(f)
        for i in range(m):
            a, b = f[i], f[(i + 1) % m]
            key = (min(a, b), max(a, b))
            if key not in edges:
                edges[key] = len(edges)
    return sorted(edges, key=edges.get)


def _arc(p, q):
    return math.acos(max(-1.0, min(1.0, float(np.dot(p, q)))))


class Strap:
    """One strap: the great circle with pole `pole` from `start` to
    `end` (unit vectors), resting on strap `rests_on[0]` at its start
    and `rests_on[1]` at its end; `carries` are the points where other
    straps' ends rest on it."""

    def __init__(self, edge, pole, start, end, rests_on):
        self.edge = edge
        self.pole = pole
        self.start = start
        self.end = end
        self.rests_on = rests_on
        self.carries = []

    @property
    def length(self):
        return _arc(self.start, self.end)

    def param(self, x):
        """Fraction of the way from start to end of the point x."""
        return _arc(self.start, x) / max(self.length, 1e-15)

    def holds(self, x, tol=1e-7):
        """x lies on this strap, between its ends."""
        return abs(_arc(self.start, x) + _arc(x, self.end)
                   - self.length) < tol


def strap_layout(V, F, twist):
    """Straps whose ends rest exactly on their neighbours (see the module
    header).  `twist` in radians, either sign; raises ValueError when a
    strap end would miss the strap it should rest on."""
    if abs(twist) < 1e-4:
        raise ValueError("a rotegrity needs some twist")
    V = np.array([_unit(tuple(v)) for v in V], float)
    edges = _edges(F)
    eid = {e: i for i, e in enumerate(edges)}
    poles = []
    for a, b in edges:
        M = np.array(_unit(tuple(V[a] + V[b])))
        A = np.array(_rodrigues(V[a], M, twist))
        B = np.array(_rodrigues(V[b], M, twist))
        p = np.cross(A, B)
        poles.append(p / np.linalg.norm(p))
    # the straps round each vertex in counterclockwise order from outside
    around = {}
    for v in range(len(V)):
        nb = [(eid[e], e[0] + e[1] - v) for e in edges if v in e]
        n = V[v]
        e1 = np.cross(n, (0.31, 0.72, 0.13))
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(n, (1.0, 0.0, 0.0))
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        nb.sort(key=lambda t: math.atan2(V[t[1]] @ e2, V[t[1]] @ e1))
        around[v] = [i for i, _w in nb]
    ends = {}
    for v, ring in around.items():
        k = len(ring)
        for j, i in enumerate(ring):
            other = ring[(j - 1) % k] if twist > 0 else ring[(j + 1) % k]
            x = np.cross(poles[i], poles[other])
            x /= np.linalg.norm(x)
            if x @ V[v] < 0:
                x = -x
            ends[(i, v)] = (x, other)
    straps = []
    for i, (a, b) in enumerate(edges):
        (xa, oa), (xb, ob) = ends[(i, a)], ends[(i, b)]
        straps.append(Strap((a, b), poles[i], xa, xb, (oa, ob)))
    for s in straps:
        for x, o in ((s.start, s.rests_on[0]), (s.end, s.rests_on[1])):
            if not straps[o].holds(x):
                raise ValueError("twist too large for this seed: a strap "
                                 "end misses the strap it should rest on")
            straps[o].carries.append(x)
    return straps


def _height(u, lo_a, lo_b, hi, lo):
    """Strap centre radius at fraction u: `hi` at and beyond the ends,
    `lo` between the two carried points, a smooth bend between."""
    if lo_a > lo_b:
        lo_a, lo_b = lo_b, lo_a
    if u <= 0.0 or u >= 1.0:
        return hi
    if u < lo_a:
        w = u / lo_a
    elif u > lo_b:
        w = (1.0 - u) / (1.0 - lo_b)
    else:
        return lo
    w = 0.5 - 0.5 * math.cos(math.pi * w)
    return hi + (lo - hi) * w


def _strap_solid(verts, faces, path, sides, width, radii, scale):
    """A rectangular strap through unit points `path` at centre radii
    `radii`, `sides` the in-plane width direction per sample."""
    base = len(verts)
    ring = []
    for i, (p, sd, r) in enumerate(zip(path, sides, radii)):
        qp = np.array(_unit(tuple(p + sd * (width / 2))))
        qm = np.array(_unit(tuple(p - sd * (width / 2))))
        ro, ri = r[1], r[0]
        row = [qp * ro, qm * ro, qm * ri, qp * ri]
        ring.append([base + 4 * i + j for j in range(4)])
        verts.extend(tuple(c * scale for c in q) for q in row)
    for i in range(len(path) - 1):
        r0, r1 = ring[i], ring[i + 1]
        for j in range(4):
            faces.append([r0[j], r0[(j + 1) % 4], r1[(j + 1) % 4], r1[j]])
    faces.append([ring[0][3], ring[0][2], ring[0][1], ring[0][0]])
    faces.append(list(ring[-1]))
    return 4 * (len(path) - 1) + 2


def build_rotegrity(kind='ICOSA', freq=2, twist=18.0, extension=0.35,
                    width=0.06, thickness=0.025, segments=24, scale=1.0,
                    mode='EXACT', overhang=0.04, layered=True):
    """One closed strap solid per edge of the (geodesic) seed.

    mode 'EXACT': strap ends rest on their neighbours; `overhang` (a
    fraction of the strap length) runs each strap on past its contact,
    and `layered` stacks the straps where they touch.  mode 'FREE': the
    older free construction -- every strap the edge's arc lengthened by
    `extension` at each end, all on one sphere.

    Returns (verts, faces, n_straps, face_strap, strap_len)."""
    V, F = sphere_seed(kind, freq)
    tw = math.radians(twist)
    verts, faces, face_strap, strap_len = [], [], [], []
    t = thickness
    if mode == 'FREE':
        edges = _edges(F)
        for si, (a, b) in enumerate(edges):
            A, B = _unit(V[a]), _unit(V[b])
            strap_len.append(_arc(A, B))
            mid = _unit(tuple(A[k] + B[k] for k in range(3)))
            A2 = _rodrigues(A, mid, tw)
            B2 = _rodrigues(B, mid, tw)
            pole = np.array(_unit(tuple(np.cross(A2, B2))))
            us = [-extension + (1 + 2 * extension) * i / segments
                  for i in range(segments + 1)]
            path = [np.array(_slerp(A2, B2, u)) for u in us]
            n = _strap_solid(verts, faces, path, [pole] * len(path), width,
                             [(1.0 - t / 2, 1.0 + t / 2)] * len(path),
                             scale)
            face_strap.extend([si] * n)
        return verts, faces, len(edges), face_strap, strap_len
    straps = strap_layout(V, F, tw)
    hi, lo = (1.0 + t / 2, 1.0 - t / 2) if layered else (1.0, 1.0)
    for si, s in enumerate(straps):
        strap_len.append(s.length)
        u_c = sorted(s.param(x) for x in s.carries)
        lo_a, lo_b = (u_c[0], u_c[-1]) if u_c else (0.5, 0.5)
        us = [-overhang + (1 + 2 * overhang) * i / segments
              for i in range(segments + 1)]
        # put samples on the carried points so the low run is exact
        us = sorted(set(round(u, 12) for u in us + u_c + [0.0, 1.0]))
        path = [np.array(_slerp(tuple(s.start), tuple(s.end), u))
                for u in us]
        radii = []
        for u in us:
            r = _height(u, lo_a, lo_b, hi, lo)
            radii.append((r - t / 2, r + t / 2))
        n = _strap_solid(verts, faces, path, [s.pole] * len(path), width,
                         radii, scale)
        face_strap.extend([si] * n)
    return verts, faces, len(straps), face_strap, strap_len


def contact_report(straps, thickness, layered=True):
    """(worst contact error, closest non-contact approach) for the
    layered centrelines, in units of strap thickness.  At a contact the
    resting strap's centre should sit exactly one thickness above the
    carrying strap's; elsewhere no two centrelines should come within a
    thickness of each other."""
    hi, lo = 1.0 + thickness / 2, 1.0 - thickness / 2
    worst = 0.0
    for s in straps:
        for x, o in ((s.start, s.rests_on[0]), (s.end, s.rests_on[1])):
            c = straps[o]
            u_c = sorted(c.param(y) for y in c.carries)
            r_c = _height(c.param(x), u_c[0], u_c[-1], hi, lo)
            worst = max(worst, abs((hi - r_c) - thickness) / thickness)
    # sampled centrelines, compared only between straps near enough
    # to meet, so the check stays linear in the number of straps
    lines = []
    for s in straps:
        u_c = sorted(s.param(y) for y in s.carries)
        us = np.linspace(0.0, 1.0, 41)
        P = np.array([np.array(_slerp(tuple(s.start), tuple(s.end), u))
                      * _height(u, u_c[0], u_c[-1], hi, lo) for u in us])
        lines.append(P)
    mids = np.array([P[20] / np.linalg.norm(P[20]) for P in lines])
    half = np.array([0.5 * s.length for s in straps])
    touching = set()
    for si, s in enumerate(straps):
        for o in s.rests_on:
            touching.add((min(si, o), max(si, o)))
    closest = float('inf')
    for a in range(len(straps)):
        ang = np.arccos(np.clip(mids @ mids[a], -1.0, 1.0))
        for b in np.nonzero(ang < half + half[a] + 2.0 * thickness)[0]:
            b = int(b)
            if b <= a or (a, b) in touching:
                continue
            d = np.linalg.norm(lines[a][:, None] - lines[b][None], axis=2)
            closest = min(closest, float(d.min()) / thickness)
    return worst, closest


def _selftest():
    bad = []
    cases = [('TETRA', 1), ('OCTA', 1), ('CUBE', 1), ('ICOSA', 1),
             ('DODECA', 1), ('ICOSA', 2), ('ICOSA', 3), ('aC', 1),
             ('tI', 1)]
    for kind, freq in cases:
        V, F = sphere_seed(kind, freq)
        ne = len(_edges(F))
        for tw in (6.0, 18.0, -18.0):
            try:
                straps = strap_layout(V, F, math.radians(tw))
            except ValueError as exc:
                if abs(tw) < 15.0:
                    bad.append("%s f%d twist %g: %s" % (kind, freq, tw, exc))
                continue
            if len(straps) != ne:
                bad.append("%s straps %d != edges %d" % (kind, len(straps),
                                                         ne))
            # every strap rests on two and carries two
            if any(len(s.carries) != 2 for s in straps):
                bad.append("%s f%d: a strap does not carry two ends"
                           % (kind, freq))
            # ends are ON the strap they rest on, inside its span
            for s in straps:
                for x, o in ((s.start, s.rests_on[0]),
                             (s.end, s.rests_on[1])):
                    if abs(float(np.dot(x, straps[o].pole))) > 1e-9 \
                            or not straps[o].holds(x):
                        bad.append("%s f%d end off its neighbour"
                                   % (kind, freq))
            if kind in ('ICOSA', 'CUBE', 'aC') and freq == 1:
                worst, closest = contact_report(straps, 0.025)
                if worst > 1e-9:
                    bad.append("%s contact error %.2e" % (kind, worst))
                if closest < 1.0:
                    bad.append("%s straps pass within %.2f thickness"
                               % (kind, closest))
    # a single strap class on the regular seeds
    for kind in PLATONIC:
        V, F = sphere_seed(kind, 1)
        L = [s.length for s in strap_layout(V, F, math.radians(12.0))]
        if max(L) - min(L) > 1e-9:
            bad.append("%s straps of unequal length" % kind)
    # ...and the clearance check sees a clash when there is one: at 35
    # degrees a cube strap passes through one it does not rest on
    V, F = sphere_seed('CUBE', 1)
    _w, closest = contact_report(strap_layout(V, F, math.radians(35.0)),
                                 0.025)
    if closest >= 1.0:
        bad.append("cube clash at 35 degrees not detected")
    v, f, ne, fs, sl = build_rotegrity('ICOSA', 2)
    if ne != 120 or len(fs) != len(f):
        bad.append("mesh")
    v, f, ne, fs, sl = build_rotegrity('ICOSA', 1, mode='FREE')
    if ne != 30 or len(fs) != len(f):
        bad.append("free mesh")
    print("rotegrity: ends rest on their neighbours for %d seeds; "
          "layered straps touch without passing through" % len(cases))
    print("RESULT:", "OK" if not bad else "BAD %s" % bad)
    assert not bad
