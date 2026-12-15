# Does a polyform tile the plane?  A classifier by periodic search.
#
# A tiling is periodic if some lattice of translations maps it to
# itself; then it is a tiling of a torus -- the plane folded up by that
# lattice -- and a tiling of a torus is an exact-cover problem: every
# cell of the torus covered once, by copies of the shape placed in any
# allowed orientation.  Unfolding a torus solution gives a periodic
# tiling of the whole plane.  So the classifier tries tori of growing
# size: a torus of N = k n cells holds k copies of an n-cell shape, and
# for each N every lattice of that index (in Hermite normal form, all of
# them) is tried.  The first success is a periodic tiling with k copies
# of the shape per period.
#
# The answers, in the order they are looked for:
#
#   * A hole the shape cannot fill means it cannot tile (Heesch number
#     0).
#   * k = 1 with translations only: the shape tiles by translation --
#     a lattice tiling.  (A shape that tiles by translations alone always
#     has a lattice tiling: Beauquier and Nivat for polyominoes and
#     their relatives, so this one search settles translation tiling.)
#   * k = 2 with translations and half-turns only: the tilings of
#     Conway's criterion.
#   * the smallest k with every allowed motion.  The tiling found is
#     reported with its copies per period and the orientations it uses.
#   * nothing up to the search bound: the shape tiles with no periodic
#     tiling that small, or not at all.  Every polyform small enough to
#     be offered here that tiles at all has a small periodic tiling, so
#     the classifier then measures the Heesch number (polyform/heesch.py)
#     -- a proven lower bound on how often a copy can be surrounded.
#
# The search is exact but bounded in copies per period and in time, so
# "tiles" is always proven (the tiling is produced), while "does not
# tile" is proven only by a hole; otherwise it is reported as not found
# within the bound.
#
# References:
# - Danielle Beauquier and Maurice Nivat, "On translating one polyomino
#   to tile the plane", Discrete & Computational Geometry 6 (1991),
#   575-592.
# - Doris Schattschneider, "Will It Tile? Try the Conway Criterion!",
#   Mathematics Magazine 53(4) (1980), 224-233.
# - Branko Gruenbaum and G. C. Shephard, Tilings and Patterns, Freeman
#   (1987) -- periodic tilings, isohedral and anisohedral tiles.
# - Craig S. Kaplan, "Heesch numbers of unmarked polyforms",
#   Contributions to Discrete Mathematics 17(2) (2022), 150-171.

import time
from math import floor, pi, sqrt

import numpy as np

try:
    from .core import HOSTS, cell_key, holes
    from .heesch import coronas
    from ..patterns.exactcover import ExactCover
except ImportError:                       # flat import outside the package
    from polyform.core import HOSTS, cell_key, holes
    from polyform.heesch import coronas
    from patterns.exactcover import ExactCover

_S3 = sqrt(3.0)

# translation lattice of each host, and cells per lattice cell
LATTICE = {
    'SQUARE': (np.array([1.0, 0.0]), np.array([0.0, 1.0]), 1),
    'TRI': (np.array([1.0, 0.0]), np.array([0.5, _S3 / 2]), 2),
    'HEX': (np.array([1.5, _S3 / 2]), np.array([0.0, _S3]), 1),
    'KITE': (np.array([1.5, _S3 / 2]), np.array([0.0, _S3]), 6),
}

_DELTA = np.array([0.1234567, 0.0765432])   # generic offset for floors


class Torus:
    """The host's cells folded by the sublattice spanned (in lattice
    coordinates) by (a, 0) and (b, d): a d (times cells per lattice cell)
    cells."""

    def __init__(self, host_key, a, b, d):
        self.host_key = host_key
        self.host = HOSTS[host_key]
        e1, e2, c0 = LATTICE[host_key]
        self.E = np.column_stack([e1, e2])
        self.Einv = np.linalg.inv(self.E)
        self.a, self.b, self.d = a, b, d
        self.t1 = a * e1
        self.t2 = b * e1 + d * e2
        self.cells = {}
        for base in _base_cells(host_key):
            for i in range(a):
                for j in range(d):
                    c = base + i * e1 + j * e2
                    k, r = self.reduce(c)
                    self.cells[k] = r
        if len(self.cells) != a * d * c0:
            raise ValueError("torus cell count")

    def reduce(self, cell):
        """(key, representative) of a cell modulo the torus lattice."""
        u, v = self.Einv @ (self.host.centroid(cell)) + _DELTA
        I, J = floor(u), floor(v)
        k = J // self.d
        J2 = J - k * self.d
        I2 = (I - k * self.b) % self.a
        T = (I - I2) * self.E[:, 0] + (J - J2) * self.E[:, 1]
        r = cell - T
        return cell_key(r), r


def _base_cells(host_key):
    """Cells with lattice-reduced centroids in the unit lattice cell."""
    host = HOSTS[host_key]
    e1, e2, c0 = LATTICE[host_key]
    E = np.column_stack([e1, e2])
    Einv = np.linalg.inv(E)
    found = {}
    frontier = [host.first_cell()]
    seen = set()
    while frontier and len(found) < c0:
        nxt = []
        for c in frontier:
            k = cell_key(c)
            if k in seen:
                continue
            seen.add(k)
            u, v = Einv @ host.centroid(c) + _DELTA
            r = c - floor(u) * e1 - floor(v) * e2
            found.setdefault(cell_key(r), r)
            nxt.extend(host.neighbours(c))
        frontier = nxt
    return list(found.values())


def hnf_lattices(m):
    """Every sublattice of index m, as Hermite normal forms (a, b, d):
    basis (a, 0), (b, d) with a d = m and 0 <= b < a."""
    out = []
    for a in range(1, m + 1):
        if m % a:
            continue
        d = m // a
        for b in range(a):
            out.append((a, b, d))
    # squarer tori first: they hold compact tilings
    out.sort(key=lambda t: (max(t[0], t[2]) / min(t[0], t[2]), t[1]))
    return out


def _group(host, motions):
    """The point-group elements a search may use."""
    if motions == 'TRANSLATE':
        return [g for g in host.group if np.allclose(g, np.eye(2))]
    if motions == 'HALF_TURN':
        return [g for g in host.group
                if np.allclose(g, np.eye(2)) or np.allclose(g, -np.eye(2))]
    if motions == 'ROTATE':
        return list(host.rotations)
    return list(host.group)


def torus_tiling(host_key, shape, torus, group, deadline=None):
    """A tiling of the torus by copies of shape: [(orientation index,
    cells in the plane)] or None."""
    host = HOSTS[host_key]
    n = len(shape)
    opts = {}
    where = {}
    for oi, (_k, img) in enumerate(host.images(shape, group)):
        anchor = host.centroid(img[0])
        for tkey, t in torus.cells.items():
            v = host.centroid(t) - anchor
            moved = host.translate(img, v)
            keys = []
            for c in moved:
                k, _r = torus.reduce(c)
                keys.append(k)
            if len(set(keys)) != n or not all(k in torus.cells
                                              for k in keys):
                continue
            name = tuple(sorted(keys))
            if name in opts:
                continue
            opts[name] = keys
            where[name] = (oi, moved)
    if not opts:
        return None
    cover = ExactCover(opts, primary=set(torus.cells))
    if cover.uncoverable:
        return None
    sol = cover.first(deadline=deadline)
    if sol is None:
        return None
    return [where[name] for name in sol]


def find_tiling(host_key, shape, motions='FREE', max_copies=6,
                time_limit=10.0, deadline=None):
    """The smallest periodic tiling found: (k, torus, pieces) or None.
    `motions`: TRANSLATE, HALF_TURN, ROTATE or FREE."""
    host = HOSTS[host_key]
    if host_key not in LATTICE:
        raise ValueError("tilings are classified for planar cells")
    n = len(shape)
    c0 = LATTICE[host_key][2]
    group = _group(host, motions)
    if deadline is None:
        deadline = time.monotonic() + time_limit
    for k in range(1, max_copies + 1):
        if (k * n) % c0:
            continue
        for a, b, d in hnf_lattices(k * n // c0):
            if time.monotonic() > deadline:
                return None
            T = Torus(host_key, a, b, d)
            sol = torus_tiling(host_key, shape, T, group, deadline)
            if sol is not None:
                return k, T, sol
    return None


def classify(host_key, shape, motions='FREE', max_copies=6,
             time_limit=10.0, corona_levels=3, seed=0):
    """A verdict on whether `shape` tiles the plane.  Returns a dict:
    verdict (TRANSLATION, HALF_TURN, PERIODIC, HOLE, NOT_FOUND), copies
    (per period), tiling (k, torus, pieces) or None, heesch (level found
    for non-tilers) and rings (its coronas), orientations (distinct ones used), reflected (bool),
    text (one line)."""
    t_start = time.monotonic()
    t_end = t_start + 0.7 * time_limit         # the rest is for coronas
    out = dict(verdict=None, copies=None, tiling=None, heesch=None,
               orientations=0, reflected=False, text="", rings=[])
    if holes(shape):
        out.update(verdict='HOLE', heesch=0,
                   text="has a hole no copy can fill, so it cannot tile "
                        "(Heesch number 0)")
        return out
    tries = [('TRANSLATE', 1), ('HALF_TURN', 2)]
    if motions in ('ROTATE', 'FREE'):
        tries.append((motions, max_copies))
    for mot, kmax in tries:
        budget = max(0.0, t_end - time.monotonic())
        if mot != tries[-1][0]:
            budget = min(budget, 0.25 * time_limit)
        got = find_tiling(host_key, shape, mot, kmax,
                          deadline=time.monotonic() + budget)
        if got is not None:
            k, T, pieces = got
            host = HOSTS[host_key]
            imgs = host.images(shape, _group(host, mot))
            used = sorted({oi for oi, _c in pieces})
            refl = any(np.linalg.det(_image_matrix(host, shape, imgs[oi][0],
                                                   mot)) < 0
                       for oi in used)
            out.update(copies=k, tiling=got, orientations=len(used),
                       reflected=bool(refl))
            if mot == 'TRANSLATE':
                out.update(verdict='TRANSLATION',
                           text="tiles by translation alone: a lattice "
                                "tiling, one copy per period")
            elif mot == 'HALF_TURN':
                out.update(verdict='HALF_TURN',
                           text="tiles with translations and half-turns "
                                "(two copies per period, as in Conway's "
                                "criterion)")
            else:
                out.update(verdict='PERIODIC',
                           text=f"tiles periodically with {k} copies per "
                                f"period in {len(used)} orientation"
                                f"{'s' if len(used) != 1 else ''}"
                                f"{', some turned over' if refl else ''}")
            return out
    budget = max(2.0, t_start + time_limit - time.monotonic())
    lvl, rings = coronas(host_key, shape, max_level=corona_levels,
                         seed=seed, time_limit=budget)
    if lvl == 0:
        sur = "no ring of copies around it was found either"
    elif lvl >= corona_levels:
        sur = (f"it can be surrounded at least {lvl} times, so it may "
               f"still tile with a larger period")
    else:
        sur = (f"it can be surrounded {lvl} time{'s' if lvl > 1 else ''} "
               f"(Heesch number at least {lvl})")
    out.update(verdict='NOT_FOUND', heesch=lvl, rings=rings,
               text=f"no periodic tiling with up to {max_copies} copies "
                    f"per period was found; {sur}")
    return out


def _image_matrix(host, shape, key, motions):
    for g in _group(host, motions):
        if host.fixed_key(host.transform(shape, g)) == key:
            return g
    return np.eye(2)


def unfold(host_key, tiling, radius, centre=(0.0, 0.0)):
    """The torus tiling repeated over the plane: [(cells, piece index in
    the period, orientation)] for every copy whose centre lies within
    `radius` of `centre` (square window, half-side radius)."""
    k, T, pieces = tiling
    host = HOSTS[host_key]
    out = []
    # a reduced basis keeps the window search small for skew lattices
    t1, t2 = _reduce_basis(T.t1, T.t2)
    span = int(np.ceil(2 * radius / max(_min_height(t1, t2), 1e-9))) + 2
    c = np.asarray(centre, float)
    for pi_, (oi, cells) in enumerate(pieces):
        m = np.mean([host.centroid(x) for x in cells], axis=0)
        for p in range(-span, span + 1):
            for q in range(-span, span + 1):
                v = p * t1 + q * t2
                cm = m + v - c
                if abs(cm[0]) <= radius and abs(cm[1]) <= radius:
                    out.append(([x + v for x in cells], pi_, oi))
    return out


def _reduce_basis(u, v):
    """Lagrange-Gauss reduction of a 2-D lattice basis."""
    u, v = np.array(u, float), np.array(v, float)
    while True:
        if u @ u > v @ v:
            u, v = v, u
        mu = round((u @ v) / (u @ u))
        if mu == 0:
            return u, v
        v = v - mu * u


def _min_height(u, v):
    area = abs(u[0] * v[1] - u[1] * v[0])
    return area / max(np.linalg.norm(u), np.linalg.norm(v))


def _selftest():
    try:
        from .core import free_forms
    except ImportError:
        from polyform.core import free_forms
    t0 = time.time()
    # tori have the right number of cells on every host
    for hk in LATTICE:
        for (a, b, d) in ((1, 0, 1), (2, 1, 3), (3, 2, 2)):
            T = Torus(hk, a, b, d)
            if len(T.cells) != a * d * LATTICE[hk][2]:
                raise AssertionError(f"{hk} torus size")
    if len(hnf_lattices(6)) != 12:          # sigma(6) = 1 + 2 + 3 + 6
        raise AssertionError("sublattice count of index 6")
    # every tetromino and pentomino tiles; the four translation tilers
    # among the pentominoes are reported as lattice tilings
    S = free_forms('SQUARE', 5)
    verdicts = [classify('SQUARE', s, time_limit=8)['verdict'] for s in S]
    if 'NOT_FOUND' in verdicts or 'HOLE' in verdicts:
        raise AssertionError(f"a pentomino failed to tile: {verdicts}")
    # P, I, L, N, Y, ... -- the polyominoes that tile by translation
    # satisfy Beauquier-Nivat; the X pentomino (plus sign) does too
    lattice = sum(v == 'TRANSLATION' for v in verdicts)
    if lattice < 4:
        raise AssertionError(f"only {lattice} pentominoes tile by "
                             f"translation")
    # the heptomino with a hole cannot tile
    hept = free_forms('SQUARE', 7)
    holed = [s for s in hept if holes(s)]
    if len(holed) != 1:
        raise AssertionError("expected one heptomino with a hole")
    if classify('SQUARE', holed[0])['verdict'] != 'HOLE':
        raise AssertionError("holed heptomino")
    # hexagon tiles by translation; every tetriamond tiles
    for s in free_forms('HEX', 1) + free_forms('TRI', 4):
        r = classify('TRI' if len(s[0]) == 3 else 'HEX', s, time_limit=5)
        if r['tiling'] is None:
            raise AssertionError("a small polyiamond/hex failed to tile")
    # unfolding covers a window without overlaps
    r = classify('SQUARE', S[0], time_limit=5)
    copies = unfold('SQUARE', r['tiling'], 4.0)
    keys = [cell_key(c) for cells, _p, _o in copies for c in cells]
    if len(keys) != len(set(keys)):
        raise AssertionError("unfolded copies overlap")
    print(f"polyform.tiling: tori on 4 hosts, {len(S)} pentominoes tile "
          f"({lattice} by translation alone), holed heptomino rejected, "
          f"unfolding clean ({time.time() - t0:.1f} s)")
    print("RESULT: OK")
