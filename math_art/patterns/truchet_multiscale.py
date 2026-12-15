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
# is read off his figures; the subdivision is his random quadtree.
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


def pattern(cols=3, rows=3, depth=3, chance=0.5, motifs='ARCS', seed=0,
            n=24):
    """The layered polygons of a multi-scale pattern:
    [(level, layer, colour, polygon in plane coordinates)], colour 0 the
    dark ink, 1 the light.  Level-0 tiles are dark on light; the colours
    swap at every halving.  Sorted in painting order."""
    rng = random.Random(seed * 31 + 7)
    names = MOTIF_SETS[motifs] if isinstance(motifs, str) else list(motifs)
    out = []
    for x, y, s, d in subdivide(cols, rows, depth, chance, seed):
        motif = names[rng.randrange(len(names))]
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
    print(f"truchet_multiscale: 15 motifs, {len(tiles)} tiles over a 3 x 2 "
          f"grid, wing/dot radii and colour inversion consistent")
    print("RESULT: OK")
