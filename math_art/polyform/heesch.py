# Heesch coronas of a polyform, found by exact cover.
#
# A corona of a patch is a ring of copies of a shape that surrounds it
# completely: every cell touching the patch (sharing an edge or just a
# corner) is covered, no copy overlaps the patch or another copy, and
# the patch plus the ring has no holes.  The Heesch number of a shape is
# the largest k for which a copy can be surrounded k times over; a shape
# that tiles the plane has none (it can be surrounded forever), and a
# shape with a hole that the shape cannot fill has Heesch number 0.
#
# One corona is an exact-cover problem.  The cells that must be covered
# -- the halo of the patch -- are primary items; every other free cell
# near the patch is a secondary item, which keeps copies from
# overlapping without forcing them to fill the space; and each placement
# of the shape that avoids the patch and reaches the halo is an option.
# A ring with a hole is rejected and the search moves on to the next
# solution.  Deeper coronas repeat this around the grown patch, depth
# first, backtracking into the previous ring's other solutions.
#
# The search is exact but bounded (`node_limit` per ring, `ring_limit`
# random restarts per level), so a result of k is a proven lower bound:
# the shape has Heesch number at least k (or tiles), and the limits
# decide how hard the search tried to go further.
#
# References:
# - Heinrich Heesch, "Aufbau der Ebene aus kongruenten Bereichen",
#   Nachrichten der Gesellschaft der Wissenschaften zu Goettingen (1935),
#   115-117 -- the surrounding problem.
# - Branko Gruenbaum and G. C. Shephard, Tilings and Patterns, Freeman
#   (1987), section 3.8 -- Heesch's problem.
# - Casey Mann, "Heesch's Tiling Problem", American Mathematical Monthly
#   111(6) (2004), 509-517.
# - Craig S. Kaplan, "Heesch numbers of unmarked polyforms",
#   Contributions to Discrete Mathematics 17(2) (2022), 150-171 --
#   coronas as a satisfiability problem over a halo of cells.

import time

import numpy as np

from .core import HOSTS, cell_key, holes
from .pack import board, placements
from ..patterns.exactcover import ExactCover


def _vertex_keys(poly):
    return {(int(round(x * 1e4)), int(round(y * 1e4))) for x, y in poly}


def halo(host_key, patch):
    """{key: cell} of the cells sharing at least a corner with the patch
    (a dict key -> cell polygon) and not in it."""
    host = HOSTS[host_key]
    pv = set()
    for c in patch.values():
        pv |= _vertex_keys(c)
    out = {}
    frontier = list(patch.values())
    seen = set(patch)
    for _depth in range(3):              # corner neighbours are <= 3 steps
        nxt = []
        for c in frontier:
            for d in host.neighbours(c):
                k = cell_key(d)
                if k in seen:
                    continue
                seen.add(k)
                nxt.append(d)
                if _vertex_keys(d) & pv:
                    out[k] = d
        frontier = nxt
    return out


def _region(host_key, patch, reach):
    C = np.array([HOSTS[host_key].centroid(c) for c in patch.values()])
    lo, hi = C.min(axis=0) - reach, C.max(axis=0) + reach
    return board(host_key, lambda p: bool(np.all(p > lo) and np.all(p < hi)),
                 limit=60000)


def corona_problem(host_key, shape, patch):
    """The exact-cover problem for one ring around `patch`: returns
    (ExactCover, where) with where[name] the cell keys of a placement."""
    C = np.array([HOSTS[host_key].centroid(c) for c in shape])
    reach = 2.0 * (float(np.max(np.ptp(C, axis=0))) + 2.0)
    region = _region(host_key, patch, reach)
    for k in patch:
        region.pop(k, None)
    ring = halo(host_key, patch)
    opts, where = {}, {}
    for j, keys in enumerate(placements(host_key, shape, region)):
        if any(k in ring for k in keys):
            opts[j] = list(keys)
            where[j] = keys
    for k in ring:
        if k not in region:              # a halo cell no copy can reach
            return None, where, region
    return ExactCover(opts, primary=set(ring)), where, region


def _grow(host_key, patch, sol, where, region):
    new = dict(patch)
    pieces = []
    for name in sol:
        cells = [region[k] for k in where[name]]
        pieces.append(cells)
        for k in where[name]:
            new[k] = region[k]
    return new, pieces


def coronas(host_key, shape, max_level=2, node_limit=200000,
            ring_limit=40, seed=None, time_limit=None):
    """Surround `shape` by as many coronas as can be found, up to
    `max_level`.  Returns (level reached, [ring pieces for each level]),
    each ring a list of pieces (lists of cells).  `time_limit` (seconds)
    bounds the whole search; the best result so far is returned."""
    deadline = None if time_limit is None else         time.monotonic() + time_limit
    if HOSTS[host_key].dim != 2:
        raise ValueError("coronas are implemented for planar hosts")
    patch0 = {cell_key(c): c for c in shape}
    best = (0, [])

    def search(patch, level, rings):
        nonlocal best
        if level > best[0]:
            best = (level, list(rings))
        if level >= max_level:
            return True
        if deadline is not None and time.monotonic() > deadline:
            return False
        cover, where, region = corona_problem(host_key, shape, patch)
        if cover is None:
            return False
        # random restarts: consecutive solutions of one search differ
        # only in their last few pieces, so to try genuinely different
        # rings each attempt reshuffles the option order
        seen = set()
        for attempt in range(ring_limit):
            if deadline is not None and time.monotonic() > deadline:
                return False
            sseed = (0 if seed is None else seed) * 7919 + attempt * 104729                 + level
            for sol in cover.solutions(limit=8, shuffle_seed=sseed,
                                       node_limit=node_limit,
                                       deadline=deadline):
                key = frozenset(sol)
                if key in seen:
                    continue
                seen.add(key)
                grown, pieces = _grow(host_key, patch, sol, where, region)
                if holes(list(grown.values())):
                    continue
                if search(grown, level + 1, rings + [pieces]):
                    return True
                break
        return False

    search(patch0, 0, [])
    return best


def _selftest():
    import time
    from .core import free_forms, symmetry_order
    t0 = time.time()
    # a square is ringed by exactly eight squares
    mono = free_forms('SQUARE', 1)[0]
    lvl, rings = coronas('SQUARE', mono, max_level=2)
    if lvl != 2 or len(rings[0]) != 8 or len(rings[1]) != 16:
        raise AssertionError(f"monomino coronas {lvl}, "
                             f"{[len(r) for r in rings]}")
    # the heptomino with a hole cannot be surrounded at all
    hept = [s for s in free_forms('SQUARE', 7) if holes(s)]
    lvl, _ = coronas('SQUARE', hept[0], max_level=1)
    if lvl != 0:
        raise AssertionError("the holed heptomino has Heesch number 0")
    # pentominoes all tile, so each has at least one corona; the X
    # pentomino two
    for s in free_forms('SQUARE', 5)[:3]:
        if coronas('SQUARE', s, max_level=1)[0] != 1:
            raise AssertionError("a pentomino failed to find a corona")
    X = [s for s in free_forms('SQUARE', 5)
         if symmetry_order('SQUARE', s) == 8]
    if len(X) != 1:
        raise AssertionError("expected one pentomino with D4 symmetry")
    if coronas('SQUARE', X[0], max_level=2)[0] != 2:
        raise AssertionError("the X pentomino has two coronas")
    # triangles: a single triangle is ringed by 12 (its corner halo)
    tri = free_forms('TRI', 1)[0]
    lvl, rings = coronas('TRI', tri, max_level=1)
    if lvl != 1 or len(rings[0]) != 12:
        raise AssertionError(f"triangle corona has {len(rings[0])} "
                             f"pieces, want 12")
    print(f"heesch: monomino 8 + 16, holed heptomino 0, pentominoes, "
          f"triangle 12 ({time.time() - t0:.1f} s)")
    print("RESULT: OK")
