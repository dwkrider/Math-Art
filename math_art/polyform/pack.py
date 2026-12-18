# Packing polyforms into a region, as exact cover.
#
# A board is a set of host cells.  Every placement of every piece --
# each orientation, each translation that keeps it on the board -- is an
# option covering its cells plus the piece's own item, and a packing is
# an exact cover (patterns/exactcover.py).  Pieces may be the whole set
# of one order (each used once: the pentominoes into a 6 x 10), or
# copies of a single piece (as many as fit, no piece items).
#
# Boards are built by flood fill from one cell, keeping the cells whose
# centroid passes a test, so a board is the same code on every host: a
# rectangle of squares, a parallelogram or hexagon of triangles or
# hexagons, a box of cubes.
#
# The solution counts in the self-test are Knuth's and Golomb's.
#
# References:
# - Donald E. Knuth, "Dancing Links" (2000), arXiv:cs/0011047 -- the
#   pentomino rectangles as exact cover, and their solution counts.
# - Solomon W. Golomb, Polyominoes, 2nd ed. (1994), chapter 2.
# - C. B. Haselgrove and Jenifer Haselgrove, "A Computer Program for
#   Pentominoes", Eureka 23 (1960) -- 2339 ways to pack a 6 x 10.

from math import sqrt

import numpy as np

from .core import HOSTS, CubicHost, cell_key, free_forms
from ..patterns.exactcover import ExactCover

_S3 = sqrt(3.0)


def _key(host, cell):
    return CubicHost.cell_key_of(cell) if host.dim == 3 else cell_key(cell)


def board(host_key, inside, limit=20000):
    """Flood-fill the cells whose centroid satisfies `inside(c)`,
    starting from the cell nearest the origin that does.  Returns
    {key: cell}."""
    host = HOSTS[host_key]
    seeds = [host.first_cell()]
    seen = {}
    start = None
    # find a starting cell: walk out from the prototile until one passes
    frontier = list(seeds)
    visited = set()
    while frontier and start is None and len(visited) < limit:
        nxt = []
        for c in frontier:
            k = _key(host, c)
            if k in visited:
                continue
            visited.add(k)
            if inside(host.centroid(c)):
                start = c
                break
            nxt.extend(host.neighbours(c))
        frontier = nxt
    if start is None:
        return {}
    stack = [start]
    while stack and len(seen) < limit:
        c = stack.pop()
        k = _key(host, c)
        if k in seen:
            continue
        if not inside(host.centroid(c)):
            continue
        seen[k] = c
        stack.extend(host.neighbours(c))
    return seen


# --------------------------------------------------------------------
# Board shapes
# --------------------------------------------------------------------

def rect_board(w, h):
    return board('SQUARE', lambda c: 0 < c[0] < w and 0 < c[1] < h)


def mask_board(rows):
    """Squares from a text mask: '#' (or 'x', 'X', '1') is a cell, row 0
    at the top."""
    rows = [r for r in rows if r.strip()]
    h = len(rows)
    want = set()
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            if ch in "#xX1@":
                want.add((c, h - 1 - r))
    return board('SQUARE',
                 lambda p: (int(np.floor(p[0])), int(np.floor(p[1]))) in want)


def _lattice_uv(p):
    """Coordinates in the triangular-lattice basis (1,0), (1/2, sqrt3/2)."""
    v = p[1] / (_S3 / 2)
    return p[0] - 0.5 * v, v


def parallelogram_board(host_key, w, h):
    """A w x h lattice parallelogram of the triangular lattice: 2wh
    triangles, wh hexagons (each hexagon centred on a lattice point), or
    6wh kites."""
    if host_key == 'TRI':
        return board('TRI', lambda c: (lambda u, v: 0 < u < w and 0 < v < h)
                     (*_lattice_uv(c)))
    if host_key in ('HEX', 'KITE'):
        def inside(c):
            i, j = _hex_index(c)
            return 0 <= i < w and 0 <= j < h
        return board(host_key, inside)
    raise ValueError(f"no parallelogram board for {host_key}")


def _hex_index(p):
    """Index (i, j) of the hexagon (circumradius 1, flat-sided along x)
    containing point p.  Hexagon centres are i*a + j*b with
    a = (3/2, sqrt3/2), b = (0, sqrt3)."""
    # axial coordinates for flat-topped hexes of size 1
    q = (2.0 / 3.0) * p[0]
    r = (-1.0 / 3.0) * p[0] + (_S3 / 3.0) * p[1]
    # cube round
    x, z = q, r
    y = -x - z
    rx, ry, rz = round(x), round(y), round(z)
    dx, dy, dz = abs(rx - x), abs(ry - y), abs(rz - z)
    if dx > dy and dx > dz:
        rx = -ry - rz
    elif dy > dz:
        ry = -rx - rz
    else:
        rz = -rx - ry
    return int(rx), int(rz)


def hexagon_board(host_key, size):
    """A hexagon of side `size` (in host cells): 6 size^2 triangles, a
    hexagon of hexagons with `size` on a side, or the kites of those
    hexagons."""
    if host_key == 'TRI':
        R = size
        def inside(c):
            # the regular hexagon of side R centred on a lattice point
            x, y = c
            for k in range(6):
                a = np.pi / 3 * k + np.pi / 6
                if x * np.cos(a) + y * np.sin(a) > R * _S3 / 2:
                    return False
            return True
        return board('TRI', inside)
    if host_key in ('HEX', 'KITE'):
        def inside(c):
            i, j = _hex_index(c)
            return max(abs(i), abs(j), abs(i + j)) < size
        return board(host_key, inside)
    raise ValueError(f"no hexagon board for {host_key}")


def box_board(a, b, c):
    host = HOSTS['CUBE']
    out = {}
    for x in range(a):
        for y in range(b):
            for z in range(c):
                cell = np.array([x, y, z])
                out[_key(host, cell)] = cell
    return out


# --------------------------------------------------------------------
# Placements and solving
# --------------------------------------------------------------------

def placements(host_key, shape, board_cells, flip=True):
    """Every placement of `shape` inside the board: a list of cell-key
    tuples (one per orientation x translation, deduplicated).  `flip`:
    True turns pieces over as well as rotating them, False only rotates,
    'NONE' only translates (fixed pieces)."""
    host = HOSTS[host_key]
    if flip == 'NONE':
        group = [g for g in host.group
                 if np.array_equal(g, np.eye(len(g), dtype=g.dtype))]
    else:
        group = host.group if flip else host.rotations
    out = set()
    targets = list(board_cells.values())
    for _k, img in host.images(shape, group):
        anchor = host.centroid(img[0])
        for t in targets:
            v = host.centroid(t) - anchor
            if host.dim == 3:
                v = np.rint(v).astype(int)
            moved = host.translate(img, v)
            keys = tuple(sorted(_key(host, c) for c in moved))
            if all(k in board_cells for k in keys):
                out.add(keys)
    return sorted(out)


class Packing:
    """A packing problem: pieces into a board.

    `pieces` is a list of shapes.  With `each_once` every piece is used
    exactly once (and the board area must match); otherwise the pieces
    are tile types used any number of times (the board must be
    covered)."""

    def __init__(self, host_key, pieces, board_cells, each_once=True,
                 flip=True):
        self.host_key = host_key
        self.pieces = pieces
        self.board = board_cells
        self.each_once = each_once
        host = HOSTS[host_key]
        self.cells = {k: c for k, c in board_cells.items()}
        opts = {}
        self.where = {}
        for i, s in enumerate(pieces):
            for j, keys in enumerate(placements(host_key, s, board_cells,
                                                flip)):
                name = (i, j)
                items = list(keys)
                if each_once:
                    items.append(('piece', i))
                opts[name] = items
                self.where[name] = keys
        primary = set(board_cells)
        if each_once:
            primary |= {('piece', i) for i in range(len(pieces))}
        self.cover = ExactCover(opts, primary=primary)
        area = sum(len(s) for s in pieces)
        self.area_ok = (not each_once) or area == len(board_cells)
        self.area = area
        self.host = host

    def solve(self, seed=None, node_limit=None, deadline=None):
        """One packing as a list of (piece index, [cells]), or None.
        `deadline` is a time.monotonic() value."""
        if not self.area_ok:
            return None
        sol = self.cover.first(shuffle_seed=seed, node_limit=node_limit,
                               deadline=deadline)
        if sol is None:
            return None
        return [(name[0], [self.cells[k] for k in self.where[name]])
                for name in sorted(sol)]

    def count(self, node_limit=None):
        if not self.area_ok:
            return 0
        return self.cover.count(node_limit=node_limit)


# --------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------

def _selftest():
    import time
    t0 = time.time()
    pent = free_forms('SQUARE', 5)
    # pentominoes: 3 x 20 has 2 solutions up to symmetry (8 raw); the
    # rectangle's symmetry group has order 4 and no solution is itself
    # symmetric, so raw = 4 x distinct.
    p = Packing('SQUARE', pent, rect_board(20, 3))
    raw = p.count()
    if raw != 8:
        raise AssertionError(f"3x20 pentomino packings: {raw} raw, want 8")
    t1 = time.time()
    # 8x8 minus the centre 2x2: 65 distinct (Dana Scott 1958); raw 520
    rows = ["########", "########", "########", "###..###",
            "###..###", "########", "########", "########"]
    b = mask_board(rows)
    if len(b) != 60:
        raise AssertionError("8x8-minus-centre board should have 60 cells")
    sol = Packing('SQUARE', pent, b).solve(seed=1)
    if sol is None or sorted(i for i, _ in sol) != list(range(12)):
        raise AssertionError("no 8x8-minus-centre packing found")
    # tetrominoes cannot tile a 4x5 (Golomb's parity argument): 0
    tet = free_forms('SQUARE', 4)
    if Packing('SQUARE', tet, rect_board(5, 4)).count() != 0:
        raise AssertionError("tetrominoes should not tile a 4x5")
    # boards: sizes on every host
    if len(parallelogram_board('TRI', 3, 2)) != 12:
        raise AssertionError("TRI 3x2 parallelogram should hold 12 cells")
    if len(hexagon_board('TRI', 2)) != 24:
        raise AssertionError("TRI hexagon of side 2 should hold 24")
    if len(hexagon_board('HEX', 2)) != 7:
        raise AssertionError("HEX hexagon of side 2 should hold 7")
    if len(hexagon_board('KITE', 2)) != 42:
        raise AssertionError("KITE hexagon of side 2 should hold 42")
    if len(parallelogram_board('HEX', 3, 4)) != 12:
        raise AssertionError("HEX 3x4 parallelogram should hold 12")
    # the 12 hexiamonds tile a 6x6 rhombus? (no: 72 cells vs 72 -- yes,
    # known to have 156 solutions); just find one.
    hexi = free_forms('TRI', 6)
    pb = parallelogram_board('TRI', 6, 6)
    if len(pb) != 72:
        raise AssertionError("6x6 rhombus should hold 72 triangles")
    sol = Packing('TRI', hexi, pb).solve(seed=2, node_limit=400000)
    if sol is None:
        raise AssertionError("no hexiamond rhombus packing found")
    # copies of one piece: the L-tromino tiles a 3x2 rectangle 2 ways
    L = [s for s in free_forms('SQUARE', 3) if len(set(
        int(round(c.mean(axis=0)[1] * 2)) for c in s)) > 1][0]
    n = Packing('SQUARE', [L], rect_board(3, 2), each_once=False).count()
    if n != 2:
        raise AssertionError(f"L-tromino tilings of 3x2: {n}, want 2")
    # polycubes: copies of the L-tricube fill a 3x2x1 box in 2 ways,
    # exactly as the L-tromino does
    Lc = [t for t in free_forms('CUBE', 3)
          if len({tuple(c) for c in t}) == 3 and
          np.ptp(np.array(t), axis=0).max() == 1][0]
    n3 = Packing('CUBE', [Lc], box_board(3, 2, 1), each_once=False).count()
    if n3 != 2:
        raise AssertionError(f"L-tricube fillings of 3x2x1: {n3}, want 2")
    print(f"packing: 3x20 pentominoes {raw // 4} (raw {raw}, "
          f"{t1 - t0:.1f} s), 8x8 minus centre, hexiamond rhombus, "
          f"L-tromino 3x2 x2; boards on every host")
    print("RESULT: OK")
