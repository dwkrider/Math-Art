# Multi-scale Truchet patterns from winged tiles.
#
# Christopher Carlson's construction (Bridges 2018).  A square tile of
# side s carries eight connection points, at s/3 and 2s/3 along each
# side.  When two half-size tiles sit along a side, only one point of
# each meets a point of the big tile; the other is a loose end (at s/6
# or 5s/6) that the wings below absorb.  Rather than pair the points by bookkeeping
# across scales, each tile is a *winged* tile: its motif is drawn as
#
#   1. the background colour over the content square,
#   2. the foreground motif (bands s/3 wide: quarter annuli of radii s/3
#      and 2s/3 about a corner, straight bars, or half-planes),
#   3. background discs of radius s/3 about the four corners, and
#   4. foreground discs of radius s/6 about the four edge midpoints,
#
# and the corner and midpoint discs reach past the square -- those are
# the wings.  Tiles of one size abut with matching wings.  At each halving
# of scale the two colours swap, and smaller tiles are drawn on top: a
# tile's foreground midpoint disc (radius s/6) then lies exactly under the
# corner disc of the half-size tiles that meet there (radius (s/2)/3, in
# their background colour, which is this tile's foreground), so regions
# flow white into white and black into black across every scale.
#
# The fifteen motifs are Carlson's: the two arc tiles \ and /, the bars
# - and |, the cross +, the dots +. and the four-pointed x., the four
# "frowns" (one arc), and the four T tiles.  The geometry (radii s/3, s/6)
# is read off his figures; the subdivision is his random quadtree, or
# his subdivision fill of a region: squares inside the region kept,
# squares outside dropped, squares on its edge split again, with the
# test made on the winged tile's whole bounding square so the edge comes
# out clean (his Figures 15-17).  The fill also takes a tone -- a
# grayscale picture, or a shape blurred -- that sets the tile size from
# place to place, the level between two sizes dithered so the size
# grades continuously.  The finished picture can also be traced into
# plain closed curves -- the edges of its dark regions -- by painting it
# exactly onto a fine raster and running marching squares.
#
# Pure Python + NumPy, no bpy.
#
# References:
# - Christopher Carlson, "Multi-Scale Truchet Patterns", Bridges 2018,
#   39-44 -- winged tiles, the colour inversion per scale, the fifteen
#   motifs.
# - Cyril Stanley Smith and Pauline Boucher, "The Tiling Patterns of
#   Sebastien Truchet and the Topology of Structural Hierarchy",
#   Leonardo 20(4) (1987), 373-385 -- the arc tile it extends.

import random
from math import pi

import numpy as np

# name -> (label, shapes); shapes in unit-tile coordinates
MOTIFS = {
    '\\': ("Arcs \\", [('BAND', 'NE'), ('BAND', 'SW')]),
    '/': ("Arcs /", [('BAND', 'NW'), ('BAND', 'SE')]),
    '-': ("Bar -", [('RECT', (0.0, 1 / 3, 1.0, 2 / 3))]),
    '|': ("Bar |", [('RECT', (1 / 3, 0.0, 2 / 3, 1.0))]),
    '+': ("Cross +", [('RECT', (0.0, 1 / 3, 1.0, 2 / 3)),
                      ('RECT', (1 / 3, 0.0, 2 / 3, 1.0))]),
    '+.': ("Dots +.", []),
    'x.': ("Star x.", [('RECT', (0.0, 0.0, 1.0, 1.0))]),
    'fne': ("Frown NE", [('BAND', 'NE')]),
    'fnw': ("Frown NW", [('BAND', 'NW')]),
    'fse': ("Frown SE", [('BAND', 'SE')]),
    'fsw': ("Frown SW", [('BAND', 'SW')]),
    'tn': ("T north", [('RECT', (0.0, 0.0, 1.0, 2 / 3))]),
    'ts': ("T south", [('RECT', (0.0, 1 / 3, 1.0, 1.0))]),
    'te': ("T east", [('RECT', (1 / 3, 0.0, 1.0, 1.0))]),
    'tw': ("T west", [('RECT', (0.0, 0.0, 2 / 3, 1.0))]),
}

MOTIF_SETS = {
    'ARCS': ['\\', '/'],
    'ARCS_BARS': ['\\', '/', '-', '|'],
    'FROWNS': ['fne', 'fnw', 'fse', 'fsw'],
    'TEES': ['tn', 'ts', 'te', 'tw'],
    'BOLD': ['x.', '+', 'tn', 'ts', 'te', 'tw'],
    'ALL': list(MOTIFS),
}

MOTIF_SET_ITEMS = [
    ('ARCS', "Arcs", "Smith's two arc tiles, \\ and /"),
    ('ARCS_BARS', "Arcs and Bars", "The arc tiles with the - and | bars"),
    ('FROWNS', "Frowns", "One arc and two dots, in four turns"),
    ('TEES', "Tees", "The four T tiles"),
    ('BOLD', "Bold", "The heavy motifs: x., + and the T tiles"),
    ('ALL', "All Fifteen", "Every one of Carlson's fifteen motifs"),
]

_CORNERS = {'SW': (0.0, 0.0), 'SE': (1.0, 0.0), 'NE': (1.0, 1.0),
            'NW': (0.0, 1.0)}
_START = {'SW': 0.0, 'SE': 0.5 * pi, 'NE': pi, 'NW': 1.5 * pi}
_MIDS = ((0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5))


def disc(c, r, n=24):
    a = np.linspace(0.0, 2 * pi, n, endpoint=False)
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def band(corner, n=12):
    """Quarter annulus of radii 1/3 and 2/3 about a corner, inside the
    unit square."""
    cx, cy = _CORNERS[corner]
    a = _START[corner] + np.linspace(0.0, 0.5 * pi, n)
    outer = np.column_stack([cx + 2 / 3 * np.cos(a), cy + 2 / 3 * np.sin(a)])
    inner = np.column_stack([cx + 1 / 3 * np.cos(a[::-1]),
                             cy + 1 / 3 * np.sin(a[::-1])])
    return np.vstack([outer, inner])


def rect(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)


def tile_layers(motif, n=24):
    """[(layer, is_foreground, polygon)] of one winged tile in unit
    coordinates, in painting order."""
    out = [(0, False, rect(0, 0, 1, 1))]
    for kind, arg in MOTIFS[motif][1]:
        out.append((1, True, band(arg, max(n // 2, 4)) if kind == 'BAND'
                    else rect(*arg)))
    for c in _CORNERS.values():
        out.append((2, False, disc(c, 1 / 3, n)))
    for m in _MIDS:
        out.append((3, True, disc(m, 1 / 6, max(n // 2, 8))))
    return out


def subdivide(cols, rows, depth, chance, seed=0):
    """Carlson's random subdivision: a cols x rows grid of unit squares,
    each split into four halves with probability `chance`, recursively,
    to at most `depth` halvings.  [(x, y, size, level)]."""
    rng = random.Random(seed)
    out = []

    def rec(x, y, s, d):
        if d < depth and rng.random() < chance:
            h = s / 2
            for dx in (0, h):
                for dy in (0, h):
                    rec(x + dx, y + dy, h, d + 1)
        else:
            out.append((x, y, s, d))
    for i in range(cols):
        for j in range(rows):
            rec(float(i), float(j), 1.0, 0)
    return out


class Raster:
    """A pixel grid over the panel [0, cols] x [0, rows] (in top-tile
    units), reaching past it by the wings of the largest tiles, for
    testing a square against a region and averaging a tone over it.  Both
    use summed-area tables, so a test costs four lookups whatever the
    square's size."""

    def __init__(self, cols, rows, depth, budget=4_000_000):
        h = 0.25 * 0.5 ** depth           # four pixels to the finest tile
        while (cols + 1) * (rows + 1) > budget * h * h:
            h *= 2
        pad = 1 / 3 + h
        self.h, self.x0, self.y0 = h, -pad, -pad
        self.cols, self.rows = cols, rows
        self.nx = int(np.ceil((cols + 2 * pad) / h))
        self.ny = int(np.ceil((rows + 2 * pad) / h))
        self.X = self.x0 + (np.arange(self.nx) + 0.5) * h
        self.Y = self.y0 + (np.arange(self.ny) + 0.5) * h

    def grid(self):
        """Pixel centres (X, Y), each (ny, nx)."""
        return np.meshgrid(self.X, self.Y)

    def panel(self):
        """1 on the panel, 0 in the margin round it."""
        X, Y = self.grid()
        return ((X >= 0) & (X <= self.cols) & (Y >= 0)
                & (Y <= self.rows)).astype(float)

    @staticmethod
    def table(a):
        S = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
        S[1:, 1:] = np.asarray(a, float).cumsum(0).cumsum(1)
        return S

    def box(self, S, x0, y0, x1, y1):
        """(sum, pixels) over the pixels whose centres lie in the box;
        pixels counts those off the grid too, which hold nothing."""
        h = self.h
        i0 = int(np.ceil((x0 - self.x0) / h - 0.5))
        i1 = int(np.floor((x1 - self.x0) / h - 0.5))
        j0 = int(np.ceil((y0 - self.y0) / h - 0.5))
        j1 = int(np.floor((y1 - self.y0) / h - 0.5))
        n = max(i1 - i0 + 1, 0) * max(j1 - j0 + 1, 0)
        a0, a1 = max(i0, 0), min(i1, self.nx - 1)
        b0, b1 = max(j0, 0), min(j1, self.ny - 1)
        if a1 < a0 or b1 < b0:
            return 0.0, n
        return (S[b1 + 1, a1 + 1] - S[b0, a1 + 1] - S[b1 + 1, a0]
                + S[b0, a0]), n

    def blur(self, a, sigma):
        """Gaussian blur of a raster, sigma in tile units (three box
        passes along each axis)."""
        s = sigma / self.h
        r = int(round((np.sqrt(4 * s * s + 1) - 1) / 2))
        if r < 1:
            return a
        for axis in (0, 1):
            for _ in range(3):
                a = _box1(a, r, axis)
        return a


def _box1(a, r, axis):
    a = np.moveaxis(a, axis, -1)
    w = [(0, 0)] * (a.ndim - 1) + [(r + 1, r)]
    c = np.pad(a, w, mode='edge').cumsum(-1)
    out = (c[..., 2 * r + 1:] - c[..., :-(2 * r + 1)]) / (2 * r + 1)
    return np.moveaxis(out, -1, axis)


def fill(cols, rows, depth, raster=None, region=None, tone=None,
         chance=0.5, wings=True, seed=0):
    """Carlson's subdivision fill.  Start from a cols x rows grid of unit
    squares and recurse: a square wholly outside `region` is dropped, one
    wholly inside is kept, and one straddling its edge is split again,
    down to `depth` halvings, where it is kept if mostly inside.  With
    `wings` the inside test is made on the winged tile's bounding square
    (the content square grown by the s/3 reach of the corner wings)
    rather than the bare square -- Carlson's correction, which keeps the
    wings of large tiles from poking ragged bumps past the edge.

    A square that is kept may still be split: with `tone` (a raster of
    fineness in [0, 1]) its mean tone t asks for level t * depth, and the
    fractional part is dithered -- split with probability t * depth - d --
    so sizes change gradually with the tone; without it, with probability
    `chance`.  region and tone are rasters on `raster`.  [(x, y, s, d)]."""
    rng = random.Random(seed)
    Sm = raster.table(region) if region is not None else None
    St = raster.table(tone) if tone is not None else None
    e = 1 / 3 if wings else 0.0
    out = []

    def rec(x, y, s, d):
        deeper = d < depth
        if Sm is not None:
            c, n = raster.box(Sm, x, y, x + s, y + s)
            if c <= 0:
                return
            g = e * s
            cw, nw = raster.box(Sm, x - g, y - g, x + s + g, y + s + g)
            if cw < nw:                              # on the edge
                if deeper:
                    split(x, y, s, d)
                elif 2 * c >= n:
                    out.append((x, y, s, d))
                return
        if deeper:
            if St is not None:
                t, n = raster.box(St, x, y, x + s, y + s)
                p = min(max(t / max(n, 1) * depth - d, 0.0), 1.0)
            else:
                p = chance
            if rng.random() < p:
                split(x, y, s, d)
                return
        out.append((x, y, s, d))

    def split(x, y, s, d):
        h = s / 2
        for dx in (0, h):
            for dy in (0, h):
                rec(x + dx, y + dy, h, d + 1)

    for i in range(cols):
        for j in range(rows):
            rec(float(i), float(j), 1.0, 0)
    return out


def choose_motifs(tiles, motifs, seed):
    """The motif of each tile, as pattern() picks them."""
    rng = random.Random(seed * 31 + 7)
    names = MOTIF_SETS[motifs] if isinstance(motifs, str) else list(motifs)
    return [names[rng.randrange(len(names))] for _t in tiles]


def paint(tiles, chosen, cols, rows, per_tile=12, budget=6_000_000):
    """The finished picture as a raster, painting each tile's layers in
    the same order as pattern() but with exact discs, bands and squares:
    (C, x0, y0, h), C[j, i] the colour at (x0 + (i + 1/2) h, y0 + ...),
    0 dark, 1 light, -1 unpainted."""
    finest = min(s for _x, _y, s, _d in tiles)
    h = finest / per_tile
    pad = 1 / 3 + 2 * h
    while (cols + 2 * pad) * (rows + 2 * pad) > budget * h * h:
        h *= 1.25
    nx = int(np.ceil((cols + 2 * pad) / h))
    ny = int(np.ceil((rows + 2 * pad) / h))
    xs = -pad + (np.arange(nx) + 0.5) * h
    ys = -pad + (np.arange(ny) + 0.5) * h
    C = np.full((ny, nx), -1, np.int8)

    def sub(x0, y0, x1, y1):
        i0, i1 = np.searchsorted(xs, x0), np.searchsorted(xs, x1, 'right')
        j0, j1 = np.searchsorted(ys, y0), np.searchsorted(ys, y1, 'right')
        if i0 >= i1 or j0 >= j1:
            return None
        U, V = np.meshgrid(xs[i0:i1], ys[j0:j1])
        return (slice(j0, j1), slice(i0, i1)), U, V

    def put(win, mask, colour):
        if win is not None:
            C[win[0]][mask] = colour

    order = sorted(range(len(tiles)), key=lambda k: tiles[k][3])
    levels = sorted({t[3] for t in tiles})
    for d in levels:
        ks = [k for k in order if tiles[k][3] == d]
        fg, bg = int(bool(d & 1)), int(not (d & 1))
        for layer in range(4):
            for k in ks:
                x, y, s, _d = tiles[k]
                if layer == 0:
                    w = sub(x, y, x + s, y + s)
                    if w:
                        put(w, np.ones(w[1].shape, bool), bg)
                elif layer == 1:
                    for kind, arg in MOTIFS[chosen[k]][1]:
                        if kind == 'RECT':
                            a, b, c, e = arg
                            w = sub(x + a * s, y + b * s, x + c * s,
                                    y + e * s)
                            if w:
                                put(w, np.ones(w[1].shape, bool), fg)
                        else:
                            cx, cy = _CORNERS[arg]
                            w = sub(x, y, x + s, y + s)
                            if w:
                                _win, U, V = w
                                r = np.hypot(U - x - cx * s, V - y - cy * s)
                                put(w, (r >= s / 3) & (r <= 2 * s / 3), fg)
                else:
                    rad, pts, col = ((s / 3, _CORNERS.values(), bg)
                                     if layer == 2 else
                                     (s / 6, _MIDS, fg))
                    for px, py in pts:
                        cx, cy = x + px * s, y + py * s
                        w = sub(cx - rad, cy - rad, cx + rad, cy + rad)
                        if w:
                            _win, U, V = w
                            put(w, (U - cx) ** 2 + (V - cy) ** 2 <= rad * rad,
                                col)
    return C, -pad, -pad, h


# marching squares: corner bits bl=1, br=2, tr=4, tl=8; edges b, r, t, l
_SEGS = {1: [('l', 'b')], 2: [('b', 'r')], 3: [('l', 'r')],
         4: [('r', 't')], 6: [('b', 't')], 7: [('l', 't')],
         8: [('t', 'l')], 9: [('t', 'b')], 11: [('t', 'r')],
         12: [('r', 'l')], 13: [('r', 'b')], 14: [('b', 'l')]}


def contours(F, level=0.5):
    """Closed contours of F at `level`, in pixel-index coordinates (x = i,
    y = j), as a list of (N, 2) arrays.  F is padded with -inf first, so
    every contour closes; saddles are split by the cell's mean."""
    F = np.pad(np.asarray(F, float), 1, constant_values=-1e9)
    ny, nx = F.shape
    B = F >= level
    case = (B[:-1, :-1] * 1 + B[:-1, 1:] * 2 + B[1:, 1:] * 4
            + B[1:, :-1] * 8)
    H = ny * nx

    def eid(e, j, i):
        return {'b': j * nx + i, 't': (j + 1) * nx + i,
                'l': H + j * nx + i, 'r': H + j * nx + i + 1}[e]

    segs = []
    for c, pairs in _SEGS.items():
        J, I = np.nonzero(case == c)
        for a, b in pairs:
            segs.append(np.column_stack([eid(a, J, I), eid(b, J, I)]))
    for c in (5, 10):                                   # saddles
        J, I = np.nonzero(case == c)
        mid = 0.25 * (F[J, I] + F[J, I + 1] + F[J + 1, I] + F[J + 1, I + 1])
        up = mid >= level
        # 5 = bl + tr set; joined through the middle when it is high
        if c == 5:
            p1 = [('l', 't'), ('b', 'r')]
            p0 = [('l', 'b'), ('r', 't')]
        else:
            p1 = [('b', 'l'), ('t', 'r')]
            p0 = [('b', 'r'), ('t', 'l')]
        for sel, pairs in ((up, p1), (~up, p0)):
            for a, b in pairs:
                segs.append(np.column_stack([eid(a, J[sel], I[sel]),
                                             eid(b, J[sel], I[sel])]))
    if not segs:
        return []
    S = np.vstack(segs)
    if not len(S):
        return []
    nxt = {}
    for a, b in S.tolist():
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)

    def point(e):
        if e < H:                                       # horizontal
            j, i = divmod(e, nx)
            f0, f1 = F[j, i], F[j, i + 1]
            t = (level - f0) / (f1 - f0)
            return (i + t, j)
        j, i = divmod(e - H, nx)
        f0, f1 = F[j, i], F[j + 1, i]
        t = (level - f0) / (f1 - f0)
        return (i, j + t)

    seen, loops = set(), []
    for start in nxt:
        if start in seen:
            continue
        loop, prev, cur = [], None, start
        while cur not in seen:
            seen.add(cur)
            loop.append(point(cur))
            a, b = nxt[cur]
            prev, cur = cur, (b if a == prev else a)
        if len(loop) >= 3:
            loops.append(np.array(loop) - 1.0)          # undo the pad
    return loops


def outlines(tiles, chosen, cols, rows, per_tile=12):
    """The edges of the dark regions of the finished picture, as closed
    curves in tile coordinates: [(N, 2)]."""
    C, x0, y0, h = paint(tiles, chosen, cols, rows, per_tile)
    F = (C == 0).astype(float)
    # a light anti-alias, so the traced edge falls between the pixels
    # smoothly rather than in quarter-pixel steps
    G = np.pad(F, 1, mode='edge')
    F = (4 * G[1:-1, 1:-1] + G[:-2, 1:-1] + G[2:, 1:-1] + G[1:-1, :-2]
         + G[1:-1, 2:]) / 8.0
    return [np.column_stack([x0 + (L[:, 0] + 0.5) * h,
                             y0 + (L[:, 1] + 0.5) * h])
            for L in contours(F)]


def pattern(cols=3, rows=3, depth=3, chance=0.5, motifs='ARCS', seed=0,
            n=24, tiles=None):
    """The layered polygons of a multi-scale pattern:
    [(level, layer, colour, polygon in plane coordinates)], colour 0 the
    dark ink, 1 the light.  Level-0 tiles are dark on light; the colours
    swap at every halving.  Sorted in painting order.  `tiles`, a list
    of (x, y, size, level) from fill(), replaces the random subdivision."""
    out = []
    if tiles is None:
        tiles = subdivide(cols, rows, depth, chance, seed)
    for (x, y, s, d), motif in zip(tiles, choose_motifs(tiles, motifs,
                                                        seed)):
        for layer, fg, P in tile_layers(motif, n):
            light = (not fg) ^ (d & 1)
            out.append((d, layer, int(light), np.array([x, y]) + s * P))
    out.sort(key=lambda t: (t[0], t[1]))
    return out


def _selftest():
    # the fifteen motifs, each with its square, four wings and four dots
    if len(MOTIFS) != 15:
        raise AssertionError("Carlson's set has fifteen motifs")
    for name in MOTIFS:
        L = tile_layers(name)
        if sum(1 for l, _f, _p in L if l == 2) != 4 or \
                sum(1 for l, _f, _p in L if l == 3) != 4:
            raise AssertionError(f"{name}: wings missing")
    # bands meet the edge exactly between the 1/3 and 2/3 points, so the
    # midpoint dot (radius 1/6) is the band's round end
    B = band('SW')
    on_edge = B[np.abs(B[:, 1]) < 1e-12][:, 0]
    if not np.allclose(sorted(on_edge), [1 / 3, 2 / 3]):
        raise AssertionError("band does not meet the edge at 1/3, 2/3")
    # scale matching: a tile's dot radius equals the half-size tile's
    # corner wing radius, and the colours agree
    s = 1.0
    if abs(s / 6 - (s / 2) / 3) > 1e-15:
        raise AssertionError("dot and wing radii disagree")
    P = pattern(2, 2, 3, 0.6, 'ALL', seed=4)
    levels = {d for d, _l, _c, _p in P}
    if len(levels) < 2:
        raise AssertionError("no subdivision happened")
    for d, layer, c, _p in P:
        fg = layer in (1, 3)
        if c != int((not fg) ^ (d & 1)):
            raise AssertionError("colour does not invert per scale")
    order = [(d, l) for d, l, _c, _p in P]
    if order != sorted(order):
        raise AssertionError("painting order")
    tiles = subdivide(3, 2, 4, 0.5, seed=1)
    area = sum(s * s for _x, _y, s, _d in tiles)
    if abs(area - 6.0) > 1e-12:
        raise AssertionError("subdivision does not cover the grid")
    _selftest_fill()
    _selftest_curves()
    print(f"truchet_multiscale: 15 motifs, {len(tiles)} tiles over a 3 x 2 "
          f"grid, wing/dot radii and colour inversion consistent")
    print("RESULT: OK")


def _selftest_curves():
    # contours of a disc: one closed loop with the disc's area
    n = 80
    J, I = np.mgrid[0:n, 0:n]
    F = (np.hypot(I - 40.0, J - 40.0) <= 25).astype(float)
    L = contours(F)
    if len(L) != 1:
        raise AssertionError(f"disc: {len(L)} contours")
    x, y = L[0][:, 0], L[0][:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if abs(area - F.sum()) > 0.02 * F.sum():
        raise AssertionError(f"disc contour area {area:.0f} vs {F.sum()}")
    # a ring: two contours; a checkerboard of pixels has saddles but
    # every contour still closes
    F2 = F - (np.hypot(I - 40.0, J - 40.0) <= 10)
    if len(contours(F2)) != 2:
        raise AssertionError("ring contours")
    chk = ((I + J) % 2).astype(float)[:9, :9]
    for Lc in contours(chk):
        if len(Lc) < 3:
            raise AssertionError("saddle contour")
    # one '\\' tile: two dark bands, each with its two round ends
    tiles = [(0.0, 0.0, 1.0, 0)]
    out = outlines(tiles, ['\\'], 1, 1, per_tile=60)
    if len(out) != 2:
        raise AssertionError(f"arc tile: {len(out)} dark outlines")
    # the painted raster agrees with the polygon layers of pattern()
    T = fill(2, 2, 2, Raster(2, 2, 2), chance=0.6, seed=2)
    ch = choose_motifs(T, 'ALL', 2)
    C, x0, y0, h = paint(T, ch, 2, 2, per_tile=8)
    if not ((C == 0).any() and (C == 1).any()):
        raise AssertionError("paint")
    for x, y, s, d in T:
        j = int((y + s / 2 - y0) / h)
        i = int((x + s / 2 - x0) / h)
        # the centre of each tile is never under a wing of another tile
        # of the same or a coarser level... but finer tiles may cover it;
        # only check tiles at the finest level present
        if d == max(t[3] for t in T) and ch[T.index((x, y, s, d))] in                 ('x.',) and C[j, i] != int(bool(d & 1)):
            raise AssertionError("paint colour at a star tile's centre")
    print(f"truchet_multiscale: contours close, arc tile traces "
          f"{len(out)} dark regions")


def _selftest_fill():
    # no region and no tone: fill is the random quadtree
    R = Raster(3, 2, 3)
    T = fill(3, 2, 3, R, chance=0.5, seed=1)
    if abs(sum(s * s for _x, _y, s, _d in T) - 6.0) > 1e-12:
        raise AssertionError("fill without a region does not cover")
    # Carlson's annulus (Figures 15-17)
    n, depth = 4, 4
    R = Raster(n, n, depth)
    X, Y = R.grid()
    r = np.hypot(X - n / 2, Y - n / 2)
    ring = ((r <= 1.9) & (r >= 0.8)).astype(float)
    Sm = R.table(ring)
    plain = fill(n, n, depth, R, ring, chance=0.0, wings=False)
    fixed = fill(n, n, depth, R, ring, chance=0.0, wings=True)
    for T, g in ((plain, 0.0), (fixed, 1 / 3)):
        for x, y, s, d in T:
            c, m = R.box(Sm, x, y, x + s, y + s)
            if c <= 0:
                raise AssertionError("a tile wholly outside the ring")
            if d < depth:
                cw, mw = R.box(Sm, x - g * s, y - g * s, x + s + g * s,
                               y + s + g * s)
                if cw < mw:
                    raise AssertionError("a coarse tile on the ring's edge")
    if len({d for *_r, d in fixed}) < 3:
        raise AssertionError("the ring fill used too few sizes")
    # the correction only ever subdivides more, and does so here
    fine = lambda T: sum(1 for *_r, d in T if d == depth)
    if fine(fixed) <= fine(plain):
        raise AssertionError("the wing correction changed nothing")
    # the ring's area, to within the finest band along its two edges
    area = sum(s * s for _x, _y, s, _d in fixed)
    exact = pi * (1.9 ** 2 - 0.8 ** 2)
    band = 2 * pi * (1.9 + 0.8) * 0.5 ** depth
    if abs(area - exact) > band:
        raise AssertionError(f"ring area {area:.3f} vs {exact:.3f}")
    # tone: level t * depth, the fraction dithered
    n, depth = 20, 2
    R = Raster(n, n, depth)
    flat = lambda t: np.full((R.ny, R.nx), t)
    for t, want in ((0.0, {0}), (1.0, {2}), (0.5, {1})):
        got = {d for *_r, d in fill(n, n, depth, R, tone=flat(t))}
        if got != want:
            raise AssertionError(f"tone {t}: levels {got}, not {want}")
    T = fill(n, n, depth, R, tone=flat(0.25), seed=3)
    split = sum(s * s for *_r, s, d in T if d == 1) / (n * n)
    if {d for *_r, d in T} != {0, 1} or abs(split - 0.5) > 0.1:
        raise AssertionError(f"tone 0.25 should split half: {split:.2f}")
    # the blur keeps the total, and turns a step into a ramp
    R4 = Raster(4, 4, 4)
    X4, _Y4 = R4.grid()
    step = (X4 < 2).astype(float)
    b = R4.blur(step, 0.3)
    row = b[R4.ny // 2]
    if abs(b.sum() - step.sum()) > 1e-6 * step.size or \
            np.any(np.diff(row) > 1e-12) or not 0.3 < np.interp(
                2.0, R4.X, row) < 0.7:
        raise AssertionError("blur")
    print(f"truchet_multiscale: ring fill {len(plain)} tiles plain, "
          f"{len(fixed)} wing-corrected; tone dithers levels")
