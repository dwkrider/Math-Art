# Polyforms on a grid: cells, symmetry, enumeration.
#
# A polyform is a connected union of n cells of a fixed tiling (the
# "host"): squares give the polyominoes, equilateral triangles the
# polyiamonds, hexagons the polyhexes, the kites of the deltoidal
# trihexagonal tiling the polykites, and cubes the polycubes.  Grunbaum
# and Shephard define this once for any tiling (the "poly-T-tile"), and
# that is how it is built here: a host is a prototile polygon plus the
# point group of the tiling, and everything else -- neighbours,
# canonical forms, counting -- is shared.
#
# Cells and neighbours.  Every planar host here has its edges on mirror
# lines of the tiling, so the neighbour across an edge is the cell's
# mirror image in that edge.  A cell is identified by its rounded vertex
# set, which also records its orientation (an up and a down triangle with
# the same centroid are different cells).
#
# Equivalence.  Two placements are the same FIXED polyform when one is a
# translate of the other, the same ONE-SIDED polyform when a rotation is
# also allowed, and the same FREE polyform when reflections are allowed
# too.  A shape's canonical key is its cell set translated so its least
# vertex is at the origin; its free key is the least such key over the
# point group.  Translating to the least vertex is exact on every host
# because a translation preserves cell orientation, and two same-
# orientation cells of these tilings always differ by a lattice
# translation.
#
# Enumeration grows each free (n-1)-form by one neighbouring cell and
# keeps the new free keys.  This reaches every free n-form: any polyform
# with n >= 2 cells has a cell whose removal leaves it connected (a leaf
# of a spanning tree).  The fixed and one-sided counts then come from the
# images of each free form under the point group.
#
# The counts this reproduces are published (OEIS A000105, A000577,
# A000228, A000162, A038119 and Myers' polykite table), so a matching
# count pins the neighbour function, the group action and the
# canonicaliser at once.
#
# Pure Python + NumPy, no bpy.
#
# References:
# - Solomon W. Golomb, "Checker Boards and Polyominoes", American
#   Mathematical Monthly 61 (1954) 675-682 -- the polyomino, and the
#   names of the twelve pentominoes.
# - Solomon W. Golomb, Polyominoes: Puzzles, Patterns, Problems, and
#   Packings, 2nd ed., Princeton University Press, 1994.
# - Branko Grunbaum and G. C. Shephard, Tilings and Patterns, W. H.
#   Freeman, 1987, section 9.4 -- the poly-T-tile over any tiling.
# - D. Hugh Redelmeier, "Counting Polyominoes: Yet Another Attack",
#   Discrete Mathematics 36 (1981) 191-203 -- the enumeration and its
#   counts.
# - W. F. Lunnon, "Counting Hexagonal and Triangular Polyominoes", in
#   R. C. Read (ed.), Graph Theory and Computing, Academic Press, 1972,
#   87-100 -- polyhex and polyiamond counts.
# - Joseph Myers, "Polyomino, polyhex and polyiamond tiling" (web
#   tables), and the OEIS: A000105 (free polyominoes), A000988
#   (one-sided), A001168 (fixed), A000577 (polyiamonds), A000228
#   (polyhexes), A001931, A000162 and A038119 (polycubes).

from math import sqrt, pi, cos, sin, atan2

import numpy as np

Q = 10000.0                     # rounding scale for vertex keys


def _rot(a):
    c, s = cos(a), sin(a)
    return np.array([[c, -s], [s, c]])


_MIRROR_X = np.array([[1.0, 0.0], [0.0, -1.0]])


def _dihedral(n):
    """(rotations, all): the dihedral group of order 2n about the
    origin, with the x-axis as a mirror."""
    rots = [_rot(2 * pi * k / n) for k in range(n)]
    return rots, rots + [r @ _MIRROR_X for r in rots]


def _vkey(x, y):
    return (int(round(x * Q)), int(round(y * Q)))


def cell_key(poly):
    """A cell's identity: its sorted, rounded vertex set."""
    return tuple(sorted(_vkey(x, y) for x, y in poly))


def _reflect(poly, a, b):
    """Mirror image of a polygon in the line through a and b (reversed,
    so it stays counter-clockwise)."""
    d = b - a
    d = d / np.hypot(d[0], d[1])
    rel = poly - a
    along = rel @ d
    proj = np.outer(along, d)
    out = a + 2 * proj - rel
    return out[::-1].copy()


class Host:
    """A planar host tiling: prototile + point group.  Neighbours are
    mirror images across edges."""
    dim = 2

    def __init__(self, key, label, suffix, proto, order, area,
                 names=None):
        self.key = key
        self.label = label
        self.suffix = suffix          # "omino", "iamond", "hex", ...
        self.proto = np.asarray(proto, float)
        self.rotations, self.group = _dihedral(order)
        self.cell_area = area
        self.names = names or {}

    # -- cells ---------------------------------------------------------
    def first_cell(self):
        return self.proto.copy()

    def neighbours(self, poly):
        n = len(poly)
        return [_reflect(poly, poly[i], poly[(i + 1) % n]) for i in range(n)]

    @staticmethod
    def centroid(poly):
        return poly.mean(axis=0)

    def transform(self, shape, g):
        return [p @ g.T for p in shape]

    # -- keys ----------------------------------------------------------
    def fixed_key(self, shape):
        verts = np.vstack(shape)
        keys = [_vkey(x, y) for x, y in verts]
        i = min(range(len(keys)), key=keys.__getitem__)
        m = verts[i]
        return tuple(sorted(cell_key(p - m) for p in shape))

    def free_key(self, shape, group=None):
        return min(self.fixed_key(self.transform(shape, g))
                   for g in (self.group if group is None else group))

    def images(self, shape, group=None):
        """Distinct fixed placements of a shape under the group: a list
        of (fixed_key, shape), one per orientation."""
        seen = {}
        for g in (self.group if group is None else group):
            img = self.transform(shape, g)
            k = self.fixed_key(img)
            if k not in seen:
                seen[k] = img
        return list(seen.items())

    def translate(self, shape, v):
        return [p + v for p in shape]


class CubicHost:
    """Polycubes: unit cubes keyed by integer centre, the 48-element
    cube group (24 rotations)."""
    dim = 3
    key = 'CUBE'
    label = "Polycubes"
    suffix = "cube"
    cell_area = 1.0
    names = {}

    def __init__(self):
        import itertools
        rots, allg = [], []
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((1, -1), repeat=3):
                M = np.zeros((3, 3), int)
                for r, (c, s) in enumerate(zip(perm, signs)):
                    M[r, c] = s
                allg.append(M)
                if round(np.linalg.det(M)) == 1:
                    rots.append(M)
        self.rotations, self.group = rots, allg

    def first_cell(self):
        return np.zeros(3, int)

    def neighbours(self, c):
        out = []
        for k in range(3):
            for s in (1, -1):
                d = np.zeros(3, int)
                d[k] = s
                out.append(c + d)
        return out

    @staticmethod
    def centroid(c):
        return np.asarray(c, float)

    def transform(self, shape, g):
        return [g @ c for c in shape]

    def fixed_key(self, shape):
        a = np.array(shape)
        m = a.min(axis=0)
        return tuple(sorted(tuple(int(v) for v in c - m) for c in shape))

    def free_key(self, shape, group=None):
        return min(self.fixed_key(self.transform(shape, g))
                   for g in (self.group if group is None else group))

    def images(self, shape, group=None):
        seen = {}
        for g in (self.group if group is None else group):
            img = self.transform(shape, g)
            k = self.fixed_key(img)
            if k not in seen:
                seen[k] = img
        return list(seen.items())

    def translate(self, shape, v):
        return [c + v for c in shape]

    @staticmethod
    def cell_key_of(c):
        return tuple(int(v) for v in c)


def _shape_keys(host, shape):
    if host.dim == 3:
        return {CubicHost.cell_key_of(c) for c in shape}
    return {cell_key(p) for p in shape}


# --------------------------------------------------------------------
# The hosts
# --------------------------------------------------------------------

_S3 = sqrt(3.0)


def _kite():
    """The kite of the deltoidal trihexagonal tiling: a regular hexagon
    of circumradius 1 centred at the origin, cut into six kites by its
    centre and edge midpoints.  Angles 60-90-120-90."""
    v0 = np.array([1.0, 0.0])
    v1 = np.array([0.5, _S3 / 2])
    v5 = np.array([0.5, -_S3 / 2])
    return [(0.0, 0.0), tuple((v5 + v0) / 2), tuple(v0), tuple((v0 + v1) / 2)]


HOSTS = {
    'SQUARE': Host('SQUARE', "Polyominoes", "omino",
                   [(0, 0), (1, 0), (1, 1), (0, 1)], 4, 1.0),
    'TRI': Host('TRI', "Polyiamonds", "iamond",
                [(0, 0), (1, 0), (0.5, _S3 / 2)], 6, _S3 / 4),
    'HEX': Host('HEX', "Polyhexes", "hex",
                [(cos(pi * k / 3), sin(pi * k / 3)) for k in range(6)], 6,
                3 * _S3 / 2),
    'KITE': Host('KITE', "Polykites", "kite", _kite(), 6, _S3 / 4),
    'CUBE': CubicHost(),
}

HOST_ITEMS = [
    ('SQUARE', "Polyominoes", "Unions of squares (the pentominoes are "
     "the order-5 set)"),
    ('TRI', "Polyiamonds", "Unions of equilateral triangles"),
    ('HEX', "Polyhexes", "Unions of regular hexagons"),
    ('KITE', "Polykites", "Unions of the 60-90-120-90 kites that cut a "
     "hexagon into six; the aperiodic hat is an 8-kite piece"),
    ('CUBE', "Polycubes", "Unions of cubes, in three dimensions"),
]

_GREEK = {1: "mono", 2: "di", 3: "tri", 4: "tetra", 5: "penta", 6: "hexa",
          7: "hepta", 8: "octa", 9: "ennea", 10: "deca", 11: "undeca",
          12: "dodeca"}


def family_name(host_key, n):
    """'pentomino', 'hexiamond', 'tetrahex', 'octakite', 'pentacube'."""
    suffix = HOSTS[host_key].suffix
    g = _GREEK.get(n, f"{n}-")
    if suffix == "omino":
        if n in (2, 3):
            return ("domino", "tromino")[n - 2]
        return (g[:-1] if g.endswith("a") or g == "mono" else g) + "omino"
    if suffix == "iamond":
        if n in (2, 3):
            return ("diamond", "triamond")[n - 2]
        return (g[:-1] if g.endswith(("a", "o")) else g) + "iamond"
    return g + suffix


# --------------------------------------------------------------------
# Enumeration
# --------------------------------------------------------------------

def _connected_grow(host, reps):
    """Free (n+1)-forms from the free n-forms in `reps`."""
    out = {}
    for shape in reps:
        have = _shape_keys(host, shape)
        for cell in shape:
            for nb in host.neighbours(cell):
                k = (CubicHost.cell_key_of(nb) if host.dim == 3
                     else cell_key(nb))
                if k in have:
                    continue
                new = shape + [nb]
                fk = host.free_key(new)
                if fk not in out:
                    out[fk] = new
    return out


_CACHE = {}


def free_forms(host_key, n):
    """The free n-forms of a host, as a list of shapes (lists of cell
    polygons, or integer cube centres), in a stable canonical order."""
    host = HOSTS[host_key]
    key = (host_key, n)
    if key in _CACHE:
        return _CACHE[key]
    if n < 1:
        raise ValueError("order must be at least 1")
    if n == 1:
        reps = {host.free_key([host.first_cell()]): [host.first_cell()]}
    else:
        reps = _connected_grow(host, free_forms(host_key, n - 1))
    shapes = [reps[k] for k in sorted(reps)]
    shapes = _sort_for_display(host, shapes)
    _CACHE[key] = shapes
    return shapes


def _sort_for_display(host, shapes):
    """Order pieces as people list them: by named letter where there is
    one, then compact pieces before long ones."""
    def spread(s):
        c = np.array([host.centroid(p) for p in s])
        return float(np.max(np.ptp(c, axis=0)))
    return sorted(shapes, key=lambda s: (spread(s), host.free_key(s)))


def counts(host_key, n):
    """(free, one-sided, fixed) counts of the n-forms."""
    host = HOSTS[host_key]
    free = free_forms(host_key, n)
    one_sided = fixed = 0
    for s in free:
        imgs = host.images(s)                 # distinct fixed placements
        fixed += len(imgs)
        one_sided += len({host.free_key(img, host.rotations)
                          for _k, img in imgs})
    return len(free), one_sided, fixed


# --------------------------------------------------------------------
# Shape properties
# --------------------------------------------------------------------

def boundary_loops(shape):
    """Boundary loops of a planar polyform as lists of points.  Cells
    are counter-clockwise, so the outer boundary comes out
    counter-clockwise and every hole clockwise.  Each loop keeps one
    component of the complement on its right, so at a pinch vertex the
    walk turns as far right as it can: a hole that touches the outside
    only at a corner is still its own loop."""
    pts, index = [], {}

    def vid(p):
        k = _vkey(*p)
        if k not in index:
            index[k] = len(pts)
            pts.append(np.asarray(p, float))
        return index[k]

    half = set()
    for poly in shape:
        ids = [vid(p) for p in poly]
        n = len(ids)
        for i in range(n):
            half.add((ids[i], ids[(i + 1) % n]))
    bnd = [(a, b) for a, b in half if (b, a) not in half]
    out_of = {}
    for a, b in bnd:
        out_of.setdefault(a, []).append(b)
    used = set()
    loops = []
    for start in bnd:
        if start in used:
            continue
        loop = [start[0]]
        a, b = start
        used.add(start)
        while True:
            loop.append(b)
            cands = [c for c in out_of.get(b, []) if (b, c) not in used]
            if not cands:
                break
            din = pts[b] - pts[a]
            def turn(c):
                dout = pts[c] - pts[b]
                return atan2(din[0] * dout[1] - din[1] * dout[0],
                             din @ dout)
            c = min(cands, key=turn)
            used.add((b, c))
            a, b = b, c
            if b == loop[0]:
                break
        if loop[-1] == loop[0]:
            loop.pop()
        loops.append([pts[i] for i in loop])
    return loops


def signed_area(loop):
    p = np.asarray(loop, float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def holes(shape):
    """Number of holes of a planar polyform."""
    return sum(1 for lp in boundary_loops(shape) if signed_area(lp) < 0)


def symmetry_order(host_key, shape):
    """How many point-group elements map the shape to itself."""
    host = HOSTS[host_key]
    k = host.fixed_key(shape)
    return sum(1 for g in host.group
               if host.fixed_key(host.transform(shape, g)) == k)


# --------------------------------------------------------------------
# Names
# --------------------------------------------------------------------

def _from_ascii(rows):
    cells = []
    h = len(rows)
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            if ch == '#':
                x, y = c, h - 1 - r
                cells.append(np.array([(x, y), (x + 1, y), (x + 1, y + 1),
                                       (x, y + 1)], float))
    return cells


# Golomb's letters (Conway's are the same set but O-Z; Golomb's are
# what puzzlers use).
_PENTOMINO_ART = {
    'F': [".##", "##.", ".#."],
    'I': ["#####"],
    'L': ["####", "#..."],
    'N': ["##..", ".###"],
    'P': ["##", "##", "#."],
    'T': ["###", ".#.", ".#."],
    'U': ["#.#", "###"],
    'V': ["#..", "#..", "###"],
    'W': ["#..", "##.", ".##"],
    'X': [".#.", "###", ".#."],
    'Y': ["####", ".#.."],
    'Z': ["##.", ".#.", ".##"],
}
_TETROMINO_ART = {
    'I': ["####"], 'O': ["##", "##"], 'T': ["###", ".#."],
    'S': [".##", "##."], 'L': ["###", "#.."],
}

_NAME_CACHE = {}


def piece_names(host_key, n):
    """Names for the pieces of one order, aligned with free_forms():
    Golomb's letters for tetrominoes and pentominoes, numbers
    otherwise."""
    key = (host_key, n)
    if key in _NAME_CACHE:
        return _NAME_CACHE[key]
    forms = free_forms(host_key, n)
    names = [str(i + 1) for i in range(len(forms))]
    art = None
    if host_key == 'SQUARE' and n == 5:
        art = _PENTOMINO_ART
    elif host_key == 'SQUARE' and n == 4:
        art = _TETROMINO_ART
    if art:
        host = HOSTS[host_key]
        by_key = {host.free_key(_from_ascii(rows)): letter
                  for letter, rows in art.items()}
        names = [by_key.get(host.free_key(s), names[i])
                 for i, s in enumerate(forms)]
    _NAME_CACHE[key] = names
    return names


def piece_label(host_key, n, index):
    return f"{family_name(host_key, n).capitalize()} " \
           f"{piece_names(host_key, n)[index]}"


# --------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------

# free, one-sided, fixed -- OEIS
_EXPECT = {
    'SQUARE': {'free': [1, 1, 2, 5, 12, 35, 108, 369],          # A000105
               'one': [1, 1, 2, 7, 18, 60, 196, 704],           # A000988
               'fixed': [1, 2, 6, 19, 63, 216, 760, 2725]},     # A001168
    'TRI': {'free': [1, 1, 1, 3, 4, 12, 24, 66]},               # A000577
    'HEX': {'free': [1, 1, 3, 7, 22, 82]},                      # A000228
    'KITE': {'free': [1, 2, 4, 10, 27, 85]},                    # Myers
    'CUBE': {'free': [1, 1, 2, 7, 23],                          # A038119
             'one': [1, 1, 2, 8, 29],                           # A000162
             'fixed': [1, 3, 15, 86, 534]},                     # A001931
}


def _selftest():
    import time
    t0 = time.time()
    for hk, exp in _EXPECT.items():
        for i, want in enumerate(exp['free']):
            n = i + 1
            f, o, x = counts(hk, n)
            if f != want:
                raise AssertionError(f"{hk} n={n}: {f} free, want {want}")
            if 'one' in exp and o != exp['one'][i]:
                raise AssertionError(f"{hk} n={n}: {o} one-sided, "
                                     f"want {exp['one'][i]}")
            if 'fixed' in exp and x != exp['fixed'][i]:
                raise AssertionError(f"{hk} n={n}: {x} fixed, "
                                     f"want {exp['fixed'][i]}")
    # pentomino letters: all twelve, each once
    names = piece_names('SQUARE', 5)
    if sorted(names) != sorted(_PENTOMINO_ART):
        raise AssertionError(f"pentomino names {names}")
    # the one heptomino with a hole (Golomb); no hexomino has one
    h7 = [s for s in free_forms('SQUARE', 7) if holes(s)]
    if len(h7) != 1 or any(holes(s) for s in free_forms('SQUARE', 6)):
        raise AssertionError(f"{len(h7)} heptominoes with holes, want 1")
    # boundary of the X pentomino: 12 edges, area 5, counter-clockwise
    x = free_forms('SQUARE', 5)[names.index('X')]
    loops = boundary_loops(x)
    if len(loops) != 1 or abs(signed_area(loops[0]) - 5.0) > 1e-9:
        raise AssertionError("X pentomino boundary wrong")
    if symmetry_order('SQUARE', x) != 8:
        raise AssertionError("X pentomino should have full D4 symmetry")
    if family_name('TRI', 6) != "hexiamond" or \
            family_name('HEX', 4) != "tetrahex" or \
            family_name('SQUARE', 5) != "pentomino" or \
            family_name('KITE', 8) != "octakite" or \
            family_name('CUBE', 5) != "pentacube":
        raise AssertionError("family names wrong: "
                             f"{family_name('TRI', 6)}, "
                             f"{family_name('HEX', 4)}, "
                             f"{family_name('KITE', 8)}")
    print(f"polyform counts match OEIS / Myers for "
          f"{', '.join(_EXPECT)} ({time.time() - t0:.1f} s); "
          f"pentomino letters, the holed heptomino")
    print("RESULT: OK")
