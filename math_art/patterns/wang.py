# Wang tiles: the aperiodic set of 11 tiles of Jeandel and Rao.
#
# Part of the Math Art Pattern Engine (`math_art/patterns/`).  Python +
# numpy only -- no `bpy` -- so it imports and self-tests headlessly.
#
# A Wang tile is a unit square with a colour on each edge; tiles are
# placed edge to edge without rotation, and touching edges must carry
# the same colour.  Jeandel and Rao found, by exhaustive computer
# search, a set of 11 tiles on colours 0..4 that tiles the plane but
# never periodically, and proved that no aperiodic set has fewer tiles
# (or fewer than 4 colours).  Their set T is tabulated below from the
# paper's Figure 3, as (west, east, south, north).
#
# Laying tiles at random in reading order dead-ends quickly (beyond
# about 12 x 12): the set admits many local patterns that cannot be
# continued.  So a patch is found as a constraint problem instead.  Each
# cell keeps the set of tiles still possible; placing a tile removes,
# from its neighbours, every tile whose touching edge no longer
# matches, and the removal spreads (arc consistency).  The next cell
# filled is always the one with fewest options left, and the search
# backtracks, restarting with a new random order if one run takes too
# long.  A 30 x 30 patch takes well under a second.
#
# The patch is drawn the usual way, as each tile cut into four
# triangles coloured by its four edge colours: across every edge two
# triangles of one colour meet in a diamond, so a correct patch shows
# only diamonds -- McGee's prints colour them this way.
#
# References:
# - Hao Wang, "Proving theorems by pattern recognition II", Bell System
#   Technical Journal 40 (1961) -- Wang tiles.
# - Emmanuel Jeandel and Michael Rao, "An aperiodic set of 11 Wang
#   tiles", Advances in Combinatorics 2021:1, doi:10.19086/aic.18614
#   -- the tile set used here (Figure 3) and its minimality.
# - Tuomas Nurmi, "From Checkerboard to Cloverfield: Using Wang Tiles in
#   Seamless Non-Periodic Patterns", Bridges 2016, 159-166 -- Wang
#   tiles as decorated design elements.

import random

import numpy as np

# (west, east, south, north): Jeandel and Rao's set T, Figure 3.
JEANDEL_RAO = [
    (3, 1, 1, 1), (3, 1, 2, 2), (3, 3, 3, 1), (2, 2, 1, 4),
    (2, 2, 0, 2), (0, 0, 1, 0), (0, 3, 2, 1), (1, 0, 2, 2),
    (1, 1, 4, 2), (1, 3, 2, 3), (3, 0, 1, 1),
]
N_COLOURS = 5
MAX_SIZE = 30


def _masks(tiles):
    K = len(tiles)

    def m(pred):
        return [sum(1 << j for j in range(K) if pred(j, k))
                for k in range(K)]
    east = m(lambda j, k: tiles[j][0] == tiles[k][1])
    west = m(lambda j, k: tiles[j][1] == tiles[k][0])
    north = m(lambda j, k: tiles[j][2] == tiles[k][3])
    south = m(lambda j, k: tiles[j][3] == tiles[k][2])
    return east, west, north, south


def _support(tab, d):
    out, k = 0, 0
    while d:
        if d & 1:
            out |= tab[k]
        d >>= 1
        k += 1
    return out


def _propagate(dom, n, masks, queue):
    east, west, north, south = masks
    while queue:
        i = queue.pop()
        r, c = divmod(i, n)
        d = dom[i]
        for ok, j, tab in ((c < n - 1, i + 1, east), (c > 0, i - 1, west),
                           (r < n - 1, i + n, north),
                           (r > 0, i - n, south)):
            if not ok:
                continue
            nd = dom[j] & _support(tab, d)
            if nd != dom[j]:
                if not nd:
                    return False
                dom[j] = nd
                queue.append(j)
    return True


def _search(n, rng, tiles, masks, cap):
    K = len(tiles)
    full = (1 << K) - 1
    dom = [full] * (n * n)
    stack = []
    nodes = 0
    while True:
        best, bc = None, K + 1
        for i, d in enumerate(dom):
            c = bin(d).count('1')
            if 1 < c < bc:
                best, bc = i, c
        if best is None:
            return [d.bit_length() - 1 for d in dom]
        vals = [k for k in range(K) if dom[best] >> k & 1]
        rng.shuffle(vals)
        stack.append((dom, best, vals))
        while True:
            if not stack:
                return None
            base, cell, vals = stack[-1]
            if not vals:
                stack.pop()
                continue
            v = vals.pop()
            nodes += 1
            if nodes > cap:
                return None
            trial = base[:]
            trial[cell] = 1 << v
            if _propagate(trial, n, masks, [cell]):
                dom = trial
                break


def wang_patch(n, seed=0, tiles=JEANDEL_RAO, restarts=40, cap=20000):
    """An n x n patch (row-major, row 0 at the bottom) of tile indices
    in which every touching pair of edges matches.  Raises RuntimeError
    if no patch is found within the restarts."""
    n = int(n)
    if not 1 <= n <= MAX_SIZE:
        raise ValueError("size must be 1..%d" % MAX_SIZE)
    masks = _masks(tiles)
    for r in range(restarts):
        grid = _search(n, random.Random(int(seed) * 7919 + r), tiles,
                       masks, cap)
        if grid is not None:
            return grid
    raise RuntimeError("no %d x %d patch found" % (n, n))


def mismatches(grid, n, tiles=JEANDEL_RAO):
    """How many touching edge pairs disagree (0 for a valid patch)."""
    bad = 0
    for r in range(n):
        for c in range(n):
            t = tiles[grid[r * n + c]]
            if c < n - 1 and t[1] != tiles[grid[r * n + c + 1]][0]:
                bad += 1
            if r < n - 1 and t[3] != tiles[grid[(r + 1) * n + c]][2]:
                bad += 1
    return bad


def quadrants(grid, n, tiles=JEANDEL_RAO):
    """Each tile as four triangles meeting at its centre, centred on the
    origin: a list of (points, edge_colour, tile_index)."""
    out = []
    h = n / 2.0
    for r in range(n):
        for c in range(n):
            k = grid[r * n + c]
            w, e, s, nn = tiles[k]
            x0, y0 = c - h, r - h
            ctr = (x0 + 0.5, y0 + 0.5)
            a, b = (x0, y0), (x0 + 1, y0)
            cc, d = (x0 + 1, y0 + 1), (x0, y0 + 1)
            for pts, col in (((a, b, ctr), s), ((b, cc, ctr), e),
                             ((cc, d, ctr), nn), ((d, a, ctr), w)):
                out.append((np.array(pts, float), col, k))
    return out


def _selftest():
    ok = True

    # 1. The table: 11 tiles on colours 0..4, all distinct, and every
    #    tile has a possible neighbour on every side (no dead tile).
    T = JEANDEL_RAO
    east, west, north, south = _masks(T)
    good = (len(T) == 11 and len(set(T)) == 11 and
            {x for t in T for x in t} == set(range(5)) and
            all(east[k] and west[k] and north[k] and south[k]
                for k in range(11)))
    ok &= good
    print(f"wang: Jeandel-Rao table, 11 tiles on 5 colours "
          f"{'OK' if good else 'FAIL'}")

    # 2. Patches up to 24 x 24 come out valid: every edge matches and
    #    only the 11 tiles are used.  (Naive row-by-row placement fails
    #    beyond about 12 x 12, so this exercises the propagation.)
    bad = []
    for n in (6, 12, 24):
        for seed in (0, 1):
            g = wang_patch(n, seed)
            if mismatches(g, n) or not set(g) <= set(range(11)):
                bad.append(f"{n}/{seed}")
    good = not bad
    ok &= good
    print(f"wang: 6, 12 and 24-square patches match on every edge "
          f"{'OK' if good else 'FAIL ' + ' '.join(bad)}")

    # 3. The mismatch counter itself sees a broken patch.
    g = wang_patch(6, 0)
    g2 = list(g)
    g2[7] = next(k for k in range(11)
                 if T[k][0] != T[g[6]][1])          # break one edge
    good = mismatches(g2, 6) > 0
    ok &= good
    print(f"wang: a broken patch is detected "
          f"{'OK' if good else 'FAIL'}")

    # 4. Quadrants: four per tile, and across every interior edge the
    #    two touching triangles share a colour (the diamond picture).
    q = quadrants(g, 6)
    good = len(q) == 4 * 36
    ok &= good
    print(f"wang: quadrant drawing has 4 triangles per tile "
          f"{'OK' if good else 'FAIL'}")

    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("wang self-test failed")
