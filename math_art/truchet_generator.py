# Truchet tiles on any tiling or surface.
#
# Adds a Truchet field -- curves joining connection points on the edges
# of every face -- over one of the 19 uniform plane tilings, a torus, a
# sphere, or the faces of the selected mesh.  The curves can be drawn as
# tubes or flat bands, and the regions they cut out as a two-colour
# relief.  The mathematics lives in patterns/truchet.py: tile sets as
# non-crossing matchings, arcs that meet every edge at right angles, the
# parity rule for odd faces, the two-colouring and its torus obstruction
# (an m x n torus field 2-colours iff m and n are both even), and the
# merge that threads a whole field onto one closed path (on an open patch
# after closing its border).  On the sphere the arcs are Zucker's small
# circles, square to the great-circle edges.  Three further arrangements
# make pictures: a flexible duotone mosaic of an image (Bosch and
# Colley), a line of text written by the regions (after Reimann), and
# Carlson's multi-scale winged tiles (patterns/truchet_multiscale.py),
# laid at random, as his subdivision fill of a shape (a disc, his ring,
# text, or a picture's dark parts), or sized from place to place by a
# grayscale picture or a blurred shape, so the scale of the pattern
# draws the picture.
# Swap Colors exchanges the two region colours: on a twin of the skinned
# object with the same faces and seed it makes the colour-inverted copy,
# as in Rowe and Zucker's linked pair of toroids.
#
# References:
# - Sebastien Truchet, "Memoire sur les combinaisons", Memoires de
#   l'Academie Royale des Sciences (1704), 363-372.
# - Cyril Stanley Smith and Pauline Boucher, "The Tiling Patterns of
#   Sebastien Truchet and the Topology of Structural Hierarchy",
#   Leonardo 20(4) (1987), 373-385.
# - David A. Reimann, "Patterns from Archimedean Tilings Using
#   Generalized Truchet Tiles Decorated with Simple Bezier Curves",
#   Bridges 2010, 427-430.
# - Christopher Carlson, "Multi-Scale Truchet Patterns", Bridges 2018,
#   39-44.
# - Kerry Mitchell, "Generalizations of Truchet Tiles", Bridges 2020,
#   191-198.
# - Cameron Browne, "Duotone Truchet-like tilings", Journal of
#   Mathematics and the Arts 2(4) (2008), 189-196.
# - Philippe Esperet and Denis Girou, "Coloriage du pavage dit de
#   Truchet", Cahiers GUTenberg 31 (1998), 5-18.
# - David A. Reimann, "Text from Truchet Tiles", Bridges 2009, 325-326.
# - JMM 2027 Art Exhibition: Rowe and Zucker, "Fused 6x6 toroidal
#   polyhedra" (a randomised Truchet skin on each of two linked toroids,
#   the second in inverted colours).
# - Robert Bosch and Urchin Colley, "Figurative mosaics from flexible
#   Truchet tiles", Journal of Mathematics and the Arts 7(3-4) (2013),
#   122-135.
# - Matt Zucker, "Squiggle Orbs: Segmented-Torus Truchet Tilings of the
#   Sphere", Bridges 2025, 531-534.

bl_info = {
    "name": "Truchet Tiles",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Mesh > Math Art > Patterns > Truchet Tiles",
    "description": "Truchet arc tiles on any tiling, a torus, a sphere "
                   "or the selected mesh, as strands or a two-colour "
                   "relief",
    "category": "Add Mesh",
}

import os
from math import pi, sin

import numpy as np

try:
    from .patterns.truchet import (TILESET_ITEMS, KAPPA, Truchet,
                                   conformal_ratio, cube_sphere, homology,
                                   mean_edge, plane_complex, torus_complex,
                                   Complex, text_complex, main_piece,
                                   glyph_pixels, even_torus_complex)
    from .patterns import truchet_multiscale as msc
    from .patterns.ribbon import miter_ribbon, band_ribbon_faces
    from .tiling_generator import TILING_ITEMS, substrate_faces
except ImportError:                       # flat import outside the package
    from patterns.truchet import (TILESET_ITEMS, KAPPA, Truchet,
                                  conformal_ratio, cube_sphere, homology,
                                  mean_edge, plane_complex, torus_complex,
                                  Complex, text_complex, main_piece,
                                  glyph_pixels, even_torus_complex)
    from patterns import truchet_multiscale as msc
    from patterns.ribbon import miter_ribbon, band_ribbon_faces
    from tiling_generator import TILING_ITEMS, substrate_faces

try:
    import bpy
    from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                           IntProperty, StringProperty)
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


_INK = ((0.08, 0.09, 0.12), (0.93, 0.90, 0.82))
_STRAND = (0.85, 0.32, 0.18)
_PALETTE = ((0.90, 0.30, 0.25), (0.95, 0.65, 0.20), (0.92, 0.85, 0.30),
            (0.40, 0.75, 0.35), (0.25, 0.70, 0.80), (0.55, 0.45, 0.85),
            (0.90, 0.45, 0.70), (0.30, 0.45, 0.85), (0.60, 0.80, 0.55),
            (0.80, 0.55, 0.35))

ASSEMBLY_ITEMS = [
    ('RANDOM', "Random", "Each tile chosen independently at random"),
    ('ONE_LOOP', "One Closed Path",
     "Random tiles, then re-chosen until the curves join into as few "
     "closed loops as possible -- usually a single path through the whole "
     "field (after Reimann's Permutation Perambulation)"),
    ('CHECKER', "Checkerboard",
     "Alternate the tiles like a chessboard: on squares, Smith's field of "
     "small circles"),
    ('UNIFORM', "Uniform", "Every tile turned the same way"),
    ('WORDS', "Two Words",
     "Grid surfaces: the tile of cell (i, j) is a[i] XOR b[j] for two "
     "binary words, as in hitomezashi stitching"),
    ('GRADIENT', "Gradient",
     "The chance of each tile ramps across the patch, from one tile on "
     "the left to the other on the right"),
    ('IMAGE', "Picture",
     "Square tiles as a flexible duotone mosaic (Bosch and Colley): each "
     "tile's arcs are bent until its light area matches the brightness "
     "of a picture"),
    ('TEXT', "Text",
     "A line of text written by the regions of a square arc tiling, on a "
     "grid turned 45 degrees (after Reimann)"),
    ('MULTISCALE', "Multi-Scale",
     "Carlson's winged tiles at several sizes at once, the two colours "
     "swapping at every halving; a flat layered panel"),
]

MS_LAYOUT_ITEMS = [
    ('RANDOM', "Random",
     "Carlson's random subdivision: each tile split at random"),
    ('FILL', "Fill Shape",
     "Carlson's subdivision fill: tiles only inside the shape, large in "
     "its interior and small along its edge"),
    ('SIZE', "Size from Shape",
     "Tiles over the whole panel, small where the shape is (or where the "
     "picture is dark) and large elsewhere; Blur grades the change, and "
     "a grayscale picture grades it by its own tones"),
]

MS_SHAPE_ITEMS = [
    ('DISC', "Disc", "A round disc"),
    ('RING', "Ring", "An annulus, as in Carlson's Figures 15-17"),
    ('TEXT', "Text", "A line of text in the pixel font, corners rounded"),
    ('PICTURE', "Picture",
     "The Picture: its dark parts as a shape, or its tones as tile size"),
]

PICTURE_ITEMS = [
    ('BALL', "Shaded Ball", "A lit sphere on a dark ground"),
    ('RINGS', "Rings", "Concentric rings of brightness"),
    ('GRADIENT', "Gradient", "Dark on the left to light on the right"),
    ('IMAGE', "Image", "An image loaded in this file, by name"),
]


def picture_function(kind, pixels=None, invert=False):
    """brightness(u, v) in [0, 1] over the unit square.  `pixels` is an
    (h, w) luminance array for IMAGE, sampled centre-cropped to a square
    so the picture keeps its proportions."""
    if kind == 'IMAGE' and pixels is not None and pixels.size:
        h, w = pixels.shape
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2

        def f(u, v):
            x = x0 + min(int(u * side), side - 1)
            y = y0 + min(int(v * side), side - 1)
            return float(pixels[y, x])
    elif kind == 'RINGS':
        def f(u, v):
            r = np.hypot(u - 0.5, v - 0.5)
            return 0.5 + 0.5 * np.cos(2 * pi * 3.5 * r)
    elif kind == 'GRADIENT':
        def f(u, v):
            return u
    else:
        L = np.array([-0.5, 0.6, 0.62])
        L /= np.linalg.norm(L)

        def f(u, v):
            x, y = (u - 0.5) / 0.42, (v - 0.5) / 0.42
            r2 = x * x + y * y
            if r2 >= 1:
                return 0.08
            return 0.1 + 0.9 * max(0.0, L @ (x, y, np.sqrt(1 - r2)))
    if invert:
        return lambda u, v: 1.0 - f(u, v)
    return f


def picture_array(kind, pixels=None, n=192):
    """The picture's brightness as a square (n, n) array, row 0 at the
    bottom; an image is centre-cropped to a square, as the mosaic does."""
    if kind == 'IMAGE' and pixels is not None and pixels.size:
        h, w = pixels.shape
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        a = np.asarray(pixels[y0:y0 + side, x0:x0 + side], float)
        step = max(1, side // 512)
        return np.clip(a[::step, ::step], 0.0, 1.0)
    f = picture_function(kind, pixels)
    t = (np.arange(n) + 0.5) / n
    return np.clip(np.array([[f(u, v) for u in t] for v in t], float),
                   0.0, 1.0)


def text_shape(text):
    """(bitmap, width, height) of text in the 5 x 7 pixel font with a
    one-pixel margin, bitmap[b, a] with row 0 at the bottom."""
    S = glyph_pixels(text)
    if not S:
        return None, 1, 1
    A = [a for a, _ in S]
    B = [b for _, b in S]
    a0, b0 = min(A) - 1, min(B) - 1
    w, h = max(A) - a0 + 2, max(B) - b0 + 2
    bm = np.zeros((h, w), bool)
    for a, b in S:
        bm[b - b0, a - a0] = True
    return bm, w, h


def triangles_mask(tris, u, v):
    """Which points of the grid u x v (ascending 1-D axes) lie in any of
    the triangles tris (N, 3, 2): a (len(v), len(u)) boolean array."""
    M = np.zeros((len(v), len(u)), bool)
    for a, b, c in np.asarray(tris, float):
        lo = np.minimum(np.minimum(a, b), c)
        hi = np.maximum(np.maximum(a, b), c)
        i0, i1 = np.searchsorted(u, lo[0]), np.searchsorted(u, hi[0], 'right')
        j0, j1 = np.searchsorted(v, lo[1]), np.searchsorted(v, hi[1], 'right')
        if i0 >= i1 or j0 >= j1:
            continue
        U, V = np.meshgrid(u[i0:i1], v[j0:j1])
        e = [(q[0] - p[0]) * (V - p[1]) - (q[1] - p[1]) * (U - p[0])
             for p, q in ((a, b), (b, c), (c, a))]
        M[j0:j1, i0:i1] |= (((e[0] >= 0) & (e[1] >= 0) & (e[2] >= 0))
                            | ((e[0] <= 0) & (e[1] <= 0) & (e[2] <= 0)))
    return M


def multiscale_tiles(cols, depth, chance, seed, layout='RANDOM',
                     shape='DISC', text='', picture=None, blur=0.0,
                     invert=False, wings=False, clean_edge=False,
                     glyphs=None):
    """(tiles, cols, rows) of a multi-scale panel: [(x, y, size,
    level)] in top-tile units over a cols x rows panel.  `picture` is a
    square brightness array (picture_array); `blur` is in fractions of
    the panel's width.  `wings` makes Fill Shape test the winged tile's
    bounding square (Carlson's correction); `clean_edge` treats the panel
    itself as the region, so no wing reaches past its edge.  `glyphs`,
    triangles (N, 3, 2) of text set in a real font, replaces the pixel
    font for the Text shape."""
    rows = cols
    bm = None
    text_tris = shape == 'TEXT' and glyphs is not None and len(glyphs)
    if layout != 'RANDOM' and shape == 'TEXT':
        if text_tris:
            g = np.asarray(glyphs, float)
            lo = g.reshape(-1, 2).min(0)
            hi = g.reshape(-1, 2).max(0)
            margin = 0.06 * (hi[1] - lo[1])
            lo, hi = lo - margin, hi + margin
            w, h = hi - lo
            bm = True
        else:
            bm, w, h = text_shape(text)
        rows = max(1, int(round(cols * h / w)))
    R = msc.Raster(cols, rows, depth)
    panel = R.panel()
    field = None
    sigma = blur * cols
    if layout != 'RANDOM':
        X, Y = R.grid()
        if shape in ('DISC', 'RING'):
            r = np.hypot(X - cols / 2, Y - rows / 2)
            out = 0.47 * min(cols, rows)
            field = r <= out
            if shape == 'RING':
                field &= r >= 0.4 * out
            field = field.astype(float)
        elif shape == 'TEXT':
            if bm is None:
                raise ValueError("the text has no drawable characters")
            q = cols / w
            oy = 0.5 * (rows - h * q)
            if text_tris:
                field = triangles_mask(
                    g, R.X / q + lo[0], (R.Y - oy) / q + lo[1]
                ).astype(float)
            else:
                field = None
        if shape == 'TEXT' and field is None:
            ia = np.floor(X / q).astype(int)
            ib = np.floor((Y - oy) / q).astype(int)
            ok = (ia >= 0) & (ia < w) & (ib >= 0) & (ib < h)
            field = np.zeros(X.shape)
            field[ok] = bm[ib[ok], ia[ok]]
            sigma = np.hypot(sigma, 0.3 * q)       # round the pixels
        elif shape == 'PICTURE':
            if picture is None:
                raise ValueError("no picture to use")
            m = picture.shape[0]
            iu = np.clip((X / cols * m).astype(int), 0, m - 1)
            iv = np.clip((Y / rows * m).astype(int), 0, m - 1)
            field = 1.0 - picture[iv, iu]          # darkness
        if invert:
            field = 1.0 - field
        field = R.blur(field * panel if not invert else field, sigma)
        field = np.clip(field, 0.0, 1.0) * panel
    region = tone = None
    if layout == 'FILL':
        region = (field >= 0.5).astype(float)
        if not region.any():
            raise ValueError("the shape is empty")
    else:
        if clean_edge:
            region, wings = panel, True
        if layout == 'SIZE':
            tone = field
    tiles = msc.fill(cols, rows, depth, R, region, tone, chance,
                     wings, seed)
    return tiles, cols, rows


def multiscale_curves(tiles, cols, rows, motifs, seed, z=0.0):
    """The edges of the dark regions of a multi-scale panel as closed
    (N, 3) polylines, in the same frame as multiscale_mesh, at height z."""
    k = 2.0 / max(cols, rows)
    c = np.array([0.5 * cols, 0.5 * rows])
    loops = msc.outlines(tiles, msc.choose_motifs(tiles, motifs, seed),
                         cols, rows)
    return [np.column_stack([(L - c) * k, np.full(len(L), z)])
            for L in loops]


def multiscale_mesh(cols, depth, chance, motifs, seed, samples, step,
                    **fill_args):
    """(verts, faces, mats, (tiles, cols, rows)) of a Carlson panel,
    centred and 2 across, each painting layer raised `step` above the one
    below.  fill_args go to multiscale_tiles."""
    tiles, cols, rows = multiscale_tiles(cols, depth, chance, seed,
                                         **fill_args)
    P = msc.pattern(cols, rows, depth, chance, motifs, seed,
                    n=max(4 * (samples // 2), 12), tiles=tiles)
    k = 2.0 / max(cols, rows)
    c = np.array([0.5 * cols, 0.5 * rows])
    verts, faces, mats = [], [], []
    for d, layer, colour, poly in P:
        z = (d * 4 + layer) * step
        b0 = len(verts)
        Q = (poly - c) * k
        verts.extend((q[0], q[1], z) for q in Q)
        faces.append(tuple(range(b0, b0 + len(Q))))
        mats.append(colour)
    return np.array(verts, float), faces, mats, (tiles, cols, rows)


def torus_winding(P, R):
    """(p, q) for a closed polyline on a torus of ring radius R: how many
    times it winds round the tube and round the central axis."""
    P = np.vstack([P, P[:1]])
    v = np.unwrap(np.arctan2(P[:, 1], P[:, 0]))
    u = np.unwrap(np.arctan2(P[:, 2], np.hypot(P[:, 0], P[:, 1]) - R))
    return (int(round((u[-1] - u[0]) / (2 * pi))),
            int(round((v[-1] - v[0]) / (2 * pi))))


def build_complex(surface, tiling, size, torus_cells, tube_ratio,
                  conformal, sphere_grid, spherify, even=False):
    """The face complex for a surface choice (not the active object).
    `even` lays the torus out in tiles of one size (even_torus_complex)
    instead of a grid."""
    if surface == 'PLANE':
        return plane_complex(substrate_faces(tiling, size, size))
    if surface == 'TORUS':
        R = 1.0 / (1.0 + tube_ratio)
        r = tube_ratio * R
        n = max(torus_cells, 3)
        if even:
            return even_torus_complex(R, r, max(n, 8))
        m = max(1, int(round(n * conformal_ratio(R, r))))
        return torus_complex(R, r, m, n, conformal=conformal)
    if surface == 'SPHERE':
        return cube_sphere(sphere_grid, 1.0, spherify)
    raise ValueError(surface)


def one_loop_note(tr, loops):
    """Why a One Closed Path field kept more than one loop."""
    if tr.loop_floor() >= loops:
        return (f"{loops} loops is the fewest possible here: every tile "
                f"choice leaves the colored regions the same parity, so "
                f"one loop cannot be reached (the All tile set, or a "
                f"different size, changes that)")
    if tr.k > 1 and tr.tileset in ('CORNERS', 'NO_RETURN'):
        return (f"with {tr.k} points per edge these tiles run the strands "
                f"in parallel pairs that only some faces can join; the All "
                f"tile set threads a single loop")
    return "the search stopped short of one loop; another seed may reach it"


def even_points(cx, k):
    """The smallest number of points per edge >= k that every face can
    be decorated with (odd faces need an even count)."""
    if any(len(f) % 2 for f in cx.faces) and k % 2:
        return k + 1
    return k


def strand_polylines(tr, samples, style, curvature, lift, bridge):
    """[(points (N, 3), closed, steps)] for every strand, lifted `lift`
    off the surface; where two curves cross inside a face the later one
    is raised by `bridge` in a smooth hump."""
    over = {}
    for fi in range(len(tr.cx.faces)):
        for _p, q in tr.crossing_pairs(fi):
            over[(fi, q)] = True
    out = []
    for closed, steps in tr.strands():
        pts = []
        for fi, (a, b) in steps:
            P, N = tr.step_points(fi, (a, b), samples, style, curvature)
            h = np.full(len(P), lift)
            if bridge and over.get((fi, tuple(sorted((a, b))))):
                h = h + bridge * np.sin(np.linspace(0, pi, len(P)))
            if np.any(h):
                P = P + h[:, None] * N
            if pts:
                P = P[1:]
            pts.extend(P)
        P = np.array(pts)
        if closed and len(P) > 2 and np.linalg.norm(P[0] - P[-1]) < 1e-9:
            P = P[:-1]
        out.append((P, closed, steps))
    return out


def region_mesh(tr, samples, style, curvature, relief, base, flat,
                subdivide=2):
    """(verts, faces, mats) of the two-colour regions.  Flat surfaces get
    one prism per region, colour 1 raised by `relief` above a `base`
    slab; curved ones are a single coloured skin, each region
    triangulated in its face's own parameters."""
    ok, colour = tr.two_colouring()
    verts, faces, mats = [], [], []
    letters = getattr(tr.cx, 'letters', None)
    lc = {}
    if letters:
        # corners of each face that are letter pixels (text panels)
        for fi, f in enumerate(tr.cx.faces):
            for c in range(len(f)):
                i, j = tr.cx.vgrid[f[c]]
                if (i + j) % 2 == 0 and ((i + j) // 2,
                                         (j - i) // 2) in letters:
                    lc.setdefault(fi, []).append(tr.frames[fi].local[c])
    for fi, bit, poly in tr.regions(samples, style, curvature):
        c = (colour[fi] ^ bit ^ tr.flip) if ok else 0
        if fi in lc and c == 1 and any(
                np.min(np.abs(poly - q).sum(axis=1)) < 1e-9
                for q in lc[fi]):
            c = 2                              # a letter: its own colour
        if flat:
            top = base + (relief * (1.6 if c == 2 else 1.0) if c else 0.0)
            P = tr.frames[fi].to3d(poly)
            n = len(P)
            b0 = len(verts)
            verts.extend((p[0], p[1], top) for p in P)
            verts.extend((p[0], p[1], 0.0) for p in P)
            faces.append(tuple(range(b0, b0 + n)))
            faces.append(tuple(b0 + n + i for i in reversed(range(n))))
            for i in range(n):
                j = (i + 1) % n
                faces.append((b0 + i, b0 + n + i, b0 + n + j, b0 + j))
            mats.extend([c] * (n + 2))
        else:
            # triangulate in the face's parameters, refine so the skin
            # follows the curved surface, then map to 3-D
            L, T = _refine(np.asarray(poly, float)[:, :2],
                           _triangulate(poly), subdivide)
            P = tr.frames[fi].to3d(L)
            b0 = len(verts)
            verts.extend(map(tuple, P))
            faces.extend(tuple(b0 + i for i in t) for t in T)
            mats.extend([c] * len(T))
    return np.array(verts, float), faces, mats, ok


def _refine(L, tris, levels):
    """Midpoint-subdivide triangles `levels` times: (points, triangles)."""
    pts = [tuple(p) for p in L]
    index = {}

    def mid(a, b):
        k = (min(a, b), max(a, b))
        if k not in index:
            index[k] = len(pts)
            pa, pb = pts[a], pts[b]
            pts.append(((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2))
        return index[k]
    for _ in range(levels):
        nxt = []
        for a, b, c in tris:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nxt += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        tris = nxt
    return np.array(pts), tris


def _triangulate(poly):
    """Ear-clipping triangulation of a simple polygon (index triples)."""
    P = np.asarray(poly, float)[:, :2]
    idx = list(range(len(P)))
    x, y = P[:, 0], P[:, 1]
    if np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y) < 0:
        idx.reverse()

    def cross(o, a, b):
        return ((P[a][0] - P[o][0]) * (P[b][1] - P[o][1])
                - (P[a][1] - P[o][1]) * (P[b][0] - P[o][0]))

    def inside(p, a, b, c):
        return (cross(a, b, p) >= -1e-14 and cross(b, c, p) >= -1e-14
                and cross(c, a, p) >= -1e-14)

    tris = []
    guard = 0
    while len(idx) > 3 and guard < 10 * len(P) * len(P):
        guard += 1
        n = len(idx)
        for k in range(n):
            a, b, c = idx[(k - 1) % n], idx[k], idx[(k + 1) % n]
            if cross(a, b, c) <= 1e-14:
                continue
            if any(inside(q, a, b, c) for q in idx
                   if q not in (a, b, c)):
                continue
            tris.append((a, b, c))
            del idx[k]
            break
        else:                                  # degenerate: fan the rest
            break
    if len(idx) >= 3:
        for k in range(1, len(idx) - 1):
            tris.append((idx[0], idx[k], idx[k + 1]))
    return tris


def band_mesh(lines, width, height, z0):
    """Flat bands (plane only): each strand offset to a ribbon of the
    given width, raised `height` above z0."""
    verts, faces = [], []
    for P, closed, _s in lines:
        pts = [(float(p[0]), float(p[1])) for p in P]
        if len(pts) < 2:
            continue
        left, right = miter_ribbon(pts, width, closed)
        cv, cf = band_ribbon_faces(left, right, closed, height)
        b0 = len(verts)
        verts.extend((v[0], v[1], v[2] + z0) for v in cv)
        faces.extend(tuple(b0 + i for i in f) for f in cf)
    return np.array(verts, float), faces


if _IN_BLENDER:

    def _material(name, rgb, rough=0.6):
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name)
            mat.diffuse_color = (*rgb, 1.0)
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
                bsdf.inputs["Roughness"].default_value = rough
        return mat

    def _object_complex(obj, depsgraph):
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        try:
            M = np.array(obj.matrix_world)
            V = np.array([v.co for v in me.vertices], float)
            V = V @ M[:3, :3].T + M[:3, 3]
            F = [list(p.vertices) for p in me.polygons]
        finally:
            ev.to_mesh_clear()
        kinds = ['BILINEAR' if len(f) == 4 else 'PLANE' for f in F]
        return Complex(V, F, kinds)

    class MESH_OT_truchet_add(bpy.types.Operator):
        """Add Truchet tiles: curves joining points on every edge of a
        tiling, a torus, a sphere or the selected mesh, meeting smoothly
        across every edge; drawn as strands or as a two-colour relief"""
        bl_idname = "mesh.truchet_add"
        bl_label = "Truchet Tiles"
        bl_options = {'REGISTER', 'UNDO'}

        surface: EnumProperty(
            name="Surface",
            items=[('PLANE', "Plane Tiling",
                    "A patch of any of the 19 uniform tilings"),
                   ('TORUS', "Torus",
                    "A grid of squares on a torus; every curve closes "
                    "into a loop"),
                   ('SPHERE', "Sphere",
                    "A cube of square grids pushed out onto a sphere"),
                   ('ACTIVE_OBJECT', "Selected Mesh",
                    "Skin the faces of the active mesh object (quads are "
                    "mapped smoothly; other faces drawn flat)")],
            default='PLANE',
            description="What the tiles are laid on")
        tiling: EnumProperty(
            name="Tiling", items=TILING_ITEMS, default='SQUARE',
            description="Plane: the tiling whose faces carry the tiles")
        size: IntProperty(
            name="Size", default=10, min=1, max=60,
            description="Plane: unit cells of the tiling in each "
                        "direction")
        torus_cells: IntProperty(
            name="Cells Around", default=32, min=3, max=200,
            description="Torus: squares around the central hole; the "
                        "count around the tube follows from the tube "
                        "ratio so the squares stay square")
        tube_ratio: FloatProperty(
            name="Tube Ratio", default=0.4, min=0.1, max=0.9,
            description="Torus: tube radius as a fraction of the ring "
                        "radius")
        even_tiles: BoolProperty(
            name="Even Tiles", default=False,
            description="Torus: tiles of one size all over, inside the "
                        "hole as well as outside -- rings evenly spaced "
                        "round the tube, each with as many tiles as its "
                        "length holds, joined where the count changes by "
                        "splitting a tile into four.  A grid cannot do "
                        "this: with the same count in every ring, the "
                        "tiles inside the hole are smaller")
        conformal: BoolProperty(
            name="Square Cells", default=True,
            description="Torus: space the rings so every cell is square "
                        "(conformal), instead of evenly in angle, which "
                        "squashes cells on the inside of the hole")
        sphere_grid: IntProperty(
            name="Grid per Cube Face", default=4, min=1, max=24,
            description="Sphere: squares along each edge of the "
                        "underlying cube (1 is the cube itself, whose 64 "
                        "fields fall into 8 kinds)")
        spherify: BoolProperty(
            name="Round", default=True,
            description="Sphere: push the cube's grid out onto the "
                        "sphere; off leaves it a cube")
        points: IntProperty(
            name="Points per Edge", default=1, min=1, max=4,
            description="Connection points on every edge. Faces with an "
                        "odd number of sides need an even count, and it "
                        "is raised to one automatically")
        tile_set: EnumProperty(
            name="Tile Set", items=TILESET_ITEMS, default='CORNERS',
            description="Which pairings of the points a tile may use")
        assembly: EnumProperty(
            name="Arrangement", items=ASSEMBLY_ITEMS, default='RANDOM',
            description="How each face's tile is chosen")
        seed: IntProperty(
            name="Seed", default=1, min=0,
            description="Which random arrangement")
        bias: FloatProperty(
            name="Bias", default=0.5, min=0.0, max=1.0,
            description="Random: the chance of the first tile, on faces "
                        "with just two")
        word_a: StringProperty(
            name="Column Word", default="0110",
            description="Two Words: one bit per column; 0 and 1 as "
                        "typed, other characters by odd or even code")
        word_b: StringProperty(
            name="Row Word", default="0011",
            description="Two Words: one bit per row")
        close_border: BoolProperty(
            name="Close at Border", default=True,
            description="One Closed Path on an open patch: join the "
                        "points on the patch's edge in pairs just outside "
                        "it, so no strand is left open and the whole "
                        "field can become a single loop")
        picture: EnumProperty(
            name="Picture", items=PICTURE_ITEMS, default='BALL',
            description="Picture: what the mosaic shows")
        image_name: StringProperty(
            name="Image", default="",
            description="Picture: the name of an image loaded in this "
                        "file (open one in the Image Editor first)")
        invert: BoolProperty(
            name="Invert", default=False,
            description="Picture: swap light and dark")
        swap_colors: BoolProperty(
            name="Swap Colors", default=False,
            description="Exchange the two region colors. On a twin of "
                        "the skinned object, with the same faces and "
                        "seed, this makes its color-inverted copy -- "
                        "Rowe and Zucker's linked pair of toroids")
        text: StringProperty(
            name="Text", default="TRUCHET",
            description="Text: what to write (letters, digits, \u03c0 "
                        "and . , ! ? - + = ' &); | starts a new line")
        text_background: EnumProperty(
            name="Background",
            items=[('QUIET', "Dots",
                    "Background tiles all turned the same way, leaving "
                    "rows of small discs"),
                   ('RANDOM', "Random", "Background tiles at random")],
            default='QUIET',
            description="Text: the tiles away from the letters")
        ms_tiles: IntProperty(
            name="Tiles Across", default=3, min=1, max=10,
            description="Multi-Scale: the largest tiles along each side")
        ms_depth: IntProperty(
            name="Levels", default=3, min=0, max=5,
            description="Multi-Scale: how many times a tile may be halved")
        ms_split: FloatProperty(
            name="Split Chance", default=0.5, min=0.0, max=1.0,
            description="Multi-Scale: the chance that a tile is split into "
                        "four half-size tiles")
        ms_layout: EnumProperty(
            name="Layout", items=MS_LAYOUT_ITEMS, default='RANDOM',
            description="Multi-Scale: how the tiles are sized and where "
                        "they go")
        ms_shape: EnumProperty(
            name="Shape", items=MS_SHAPE_ITEMS, default='RING',
            description="Multi-Scale: the shape to fill, or whose "
                        "darkness sets the tile size")
        ms_font: EnumProperty(
            name="Font",
            items=[('BLENDER', "Blender",
                    "Blender's built-in font, with smooth outlines"),
                   ('FILE', "Font File",
                    "A TrueType or OpenType font file of your choice"),
                   ('PIXEL', "Pixel", "The blocky 5 x 7 pixel font")],
            default='BLENDER',
            description="Multi-Scale Text shape: the typeface")
        ms_font_file: StringProperty(
            name="Font File", default="", subtype='FILE_PATH',
            description="Multi-Scale Text shape: a .ttf or .otf font, "
                        "e.g. from C:\\Windows\\Fonts")
        ms_blur: FloatProperty(
            name="Blur", default=0.0, min=0.0, max=0.5,
            description="Multi-Scale: soften the shape before it is used, "
                        "as a fraction of the panel's width; with Size "
                        "from Shape the tiles then shrink gradually "
                        "towards the shape instead of at its edge")
        ms_fit_wings: BoolProperty(
            name="Fit Wings", default=True,
            description="Fill Shape: split tiles until their wings, not "
                        "just their squares, clear the shape's edge, so "
                        "the edge comes out clean (Carlson's correction)")
        ms_clean_edge: BoolProperty(
            name="Clean Panel Edge", default=False,
            description="Random and Size from Shape: split the tiles "
                        "along the panel's edge until no wing reaches "
                        "past it, for a square-edged panel")
        ms_output: EnumProperty(
            name="Output",
            items=[('REGIONS', "Two Colors",
                    "The layered two-color panel"),
                   ('CURVES', "Curves",
                    "Only the edges of the dark regions, as plain closed "
                    "curves with no thickness -- for editing, plotting or "
                    "cutting"),
                   ('BOTH', "Both", "The panel with the curves on top")],
            default='REGIONS',
            description="Multi-Scale: which parts to build")
        ms_motifs: EnumProperty(
            name="Motifs", items=msc.MOTIF_SET_ITEMS, default='ARCS',
            description="Multi-Scale: which of Carlson's fifteen winged "
                        "motifs the tiles are drawn from")
        arc_style: EnumProperty(
            name="Curve",
            items=[('CIRCULAR', "Circular Arcs",
                    "True circle arcs wherever the two points are "
                    "equidistant from the corner, Bezier curves "
                    "elsewhere"),
                   ('BEZIER', "Bezier",
                    "Cubic Bezier curves throughout, with adjustable "
                    "bulge")],
            default='CIRCULAR',
            description="The shape of each curve; both leave the edge at "
                        "right angles, so neighbours join smoothly")
        curvature: FloatProperty(
            name="Bulge", default=KAPPA, min=0.05, max=1.5,
            description="Bezier: control-point distance, relative to a "
                        "quarter circle at 0.552")
        output: EnumProperty(
            name="Output",
            items=[('STRANDS', "Strands", "Only the curves"),
                   ('DUOTONE', "Two Colours",
                    "Only the regions the curves cut out, in two colours"),
                   ('BOTH', "Both", "The two-colour regions with the "
                    "curves on top")],
            default='STRANDS',
            description="Which parts to build")
        strand_style: EnumProperty(
            name="Strand Style",
            items=[('TUBE', "Tubes", "Round tubes along the curves"),
                   ('BAND', "Flat Bands",
                    "Plane: flat inlaid bands of constant width"),
                   ('CURVE', "Curves",
                    "Plain curves with no thickness, for editing, "
                    "plotting or cutting")],
            default='TUBE',
            description="How the curves are drawn")
        width: FloatProperty(
            name="Strand Width", default=0.16, min=0.01, max=0.8,
            description="Thickness of the curves, as a fraction of the "
                        "mean edge length")
        relief: FloatProperty(
            name="Relief", default=0.15, min=0.0, max=1.0,
            description="Plane: how far one colour stands above the "
                        "other, as a fraction of the mean edge length")
        base: FloatProperty(
            name="Base", default=0.1, min=0.0, max=1.0,
            description="Plane: thickness of the slab under the regions, "
                        "as a fraction of the mean edge length")
        color_by: EnumProperty(
            name="Color Strands",
            items=[('NONE', "One Color", "All strands alike"),
                   ('LOOP', "By Loop", "Every loop or path its own color"),
                   ('HOMOLOGY', "By Winding",
                    "Torus: color each loop by how it winds around the "
                    "hole and the tube")],
            default='NONE',
            description="How the strands are colored")
        samples: IntProperty(
            name="Smoothness", default=12, min=3, max=64,
            description="Points along each curve")

        def _complex(self, context):
            if self.surface == 'ACTIVE_OBJECT':
                obj = context.active_object
                if obj is None or obj.type != 'MESH':
                    raise ValueError("Select a mesh object to skin")
                return _object_complex(obj, context.evaluated_depsgraph_get())
            return build_complex(self.surface, self.tiling, self.size,
                                 self.torus_cells, self.tube_ratio,
                                 self.conformal, self.sphere_grid,
                                 self.spherify, self.even_tiles)

        def _pixels(self):
            pix = None
            if self.picture == 'IMAGE':
                img = bpy.data.images.get(self.image_name)
                if img is None:
                    raise ValueError("Picture: no image named "
                                     f"{self.image_name!r} is loaded; open "
                                     "one in the Image Editor first")
                w, h = img.size
                if not w or not h:
                    raise ValueError("Picture: the image has no pixels")
                a = np.empty(w * h * 4, np.float32)
                img.pixels.foreach_get(a)
                a = a.reshape(h, w, 4)
                pix = (0.2126 * a[..., 0] + 0.7152 * a[..., 1]
                       + 0.0722 * a[..., 2])
            return pix

        def _picture(self):
            return picture_function(self.picture, self._pixels(),
                                    self.invert)

        def _glyphs(self, context):
            """Triangles (N, 3, 2) of the text set in the chosen font,
            from a temporary Blender text object."""
            cu = bpy.data.curves.new("Truchet Text Shape", 'FONT')
            try:
                cu.body = self.text.replace('|', '\n')
                cu.align_x = 'CENTER'
                cu.resolution_u = 8
                if self.ms_font == 'FILE':
                    path = bpy.path.abspath(self.ms_font_file)
                    if not path or not os.path.isfile(path):
                        raise ValueError("choose a .ttf or .otf Font File")
                    try:
                        cu.font = bpy.data.fonts.load(path,
                                                      check_existing=True)
                    except RuntimeError as exc:
                        raise ValueError(f"cannot load the font: {exc}")
                ob = bpy.data.objects.new("Truchet Text Shape", cu)
                context.collection.objects.link(ob)
                try:
                    ev = ob.evaluated_get(context.evaluated_depsgraph_get())
                    me = ev.to_mesh()
                    me.calc_loop_triangles()
                    co = np.array([v.co[:2] for v in me.vertices], float)
                    tri = np.array([t.vertices[:]
                                    for t in me.loop_triangles], int)
                    ev.to_mesh_clear()
                finally:
                    bpy.data.objects.remove(ob)
            finally:
                bpy.data.curves.remove(cu)
            if not len(tri):
                raise ValueError("the text has no drawable characters in "
                                 "this font")
            return co[tri]

        def _multiscale(self, context):
            L = 2.0 / self.ms_tiles
            use_pic = (self.ms_layout != 'RANDOM'
                       and self.ms_shape == 'PICTURE')
            try:
                pic = (picture_array(self.picture, self._pixels())
                       if use_pic else None)
                glyphs = (self._glyphs(context)
                          if self.ms_layout != 'RANDOM'
                          and self.ms_shape == 'TEXT'
                          and self.ms_font != 'PIXEL' else None)
                V, F, M, (tiles, mcols, mrows) = multiscale_mesh(
                    self.ms_tiles, self.ms_depth, self.ms_split,
                    self.ms_motifs, self.seed, self.samples, 0.002 * L,
                    layout=self.ms_layout, shape=self.ms_shape,
                    text=self.text, picture=pic, blur=self.ms_blur,
                    invert=self.invert, wings=self.ms_fit_wings,
                    clean_edge=self.ms_clean_edge, glyphs=glyphs)
            except ValueError as exc:
                self.report({'ERROR'}, f"Multi-Scale: {exc}")
                return {'CANCELLED'}
            made = []
            if self.ms_output in ('CURVES', 'BOTH'):
                z = float(V[:, 2].max()) + 0.002 * L \
                    if self.ms_output == 'BOTH' else 0.0
                loops = multiscale_curves(tiles, mcols, mrows,
                                          self.ms_motifs, self.seed, z)
                cu = bpy.data.curves.new("Truchet Multi-Scale Curves",
                                         'CURVE')
                cu.dimensions = '3D'
                cu.materials.append(_material("Truchet Strand", _STRAND,
                                              0.4))
                for P in loops:
                    sp = cu.splines.new('POLY')
                    sp.points.add(len(P) - 1)
                    sp.points.foreach_set(
                        'co', np.column_stack([P, np.ones(len(P))])
                        .ravel().tolist())
                    sp.use_cyclic_u = True
                cobj = bpy.data.objects.new("Truchet Multi-Scale Curves",
                                            cu)
                context.collection.objects.link(cobj)
                made.append(cobj)
            if self.ms_output == 'CURVES':
                obj = made[0]
                obj.location = context.scene.cursor.location
                for o in context.selected_objects:
                    o.select_set(False)
                obj.select_set(True)
                context.view_layer.objects.active = obj
                self.report({'INFO'}, f"{len(loops)} closed curves from "
                                      f"{len(tiles)} winged tiles")
                return {'FINISHED'}
            me = bpy.data.meshes.new("Truchet Multi-Scale")
            me.from_pydata(V.tolist(), [], F)
            me.validate(clean_customdata=False)
            me.materials.append(_material("Truchet Dark", _INK[0]))
            me.materials.append(_material("Truchet Light", _INK[1]))
            if len(me.polygons) == len(F):
                me.polygons.foreach_set('material_index', M)
            me.update()
            obj = bpy.data.objects.new("Truchet Multi-Scale", me)
            context.collection.objects.link(obj)
            obj.location = context.scene.cursor.location
            for o in made:
                o.parent = obj
            for o in context.selected_objects:
                o.select_set(False)
            obj.select_set(True)
            for o in made:
                o.select_set(True)
            context.view_layer.objects.active = obj
            levels = len({d for *_r, d in tiles})
            self.report({'INFO'}, f"{len(tiles)} winged tiles in "
                                  f"{levels} sizes")
            return {'FINISHED'}

        def execute(self, context):
            if self.assembly == 'MULTISCALE':
                return self._multiscale(context)
            notes = []
            surface = self.surface
            try:
                if self.assembly == 'TEXT':
                    cx = text_complex(self.text)
                    if surface != 'PLANE':
                        notes.append("text is written on a flat panel")
                    surface = 'PLANE'
                    if not cx.letters:
                        notes.append("no drawable characters in the text")
                elif self.assembly == 'IMAGE':
                    cx = build_complex('PLANE', 'SQUARE', self.size, 0, 0,
                                       0, 0, 0)
                    if surface != 'PLANE' or self.tiling != 'SQUARE':
                        notes.append("the picture mosaic uses the square "
                                     "tiling on a flat panel")
                    surface = 'PLANE'
                else:
                    cx = self._complex(context)
                    if self.assembly == 'ONE_LOOP' and surface == 'PLANE':
                        cx, dropped = main_piece(cx)
                        if dropped:
                            notes.append(
                                f"{dropped} tile(s) touching the panel only "
                                f"at a corner left out, since no path can "
                                f"reach them")
                pic = self._picture() if self.assembly == 'IMAGE' else None
                k = even_points(cx, self.points)
                tileset = self.tile_set
                if self.assembly in ('IMAGE', 'TEXT'):
                    k, tileset = 1, 'CORNERS'
                tr = Truchet(cx, k, tileset)
                close = (self.close_border and self.assembly == 'ONE_LOOP'
                         and bool(cx.boundary_edges()))
                tr.assemble(self.assembly, self.seed, self.word_a,
                            self.word_b, self.bias, close=close,
                            image=pic,
                            quiet=self.text_background == 'QUIET')
                if self.swap_colors:
                    tr.flip ^= 1
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            if k != self.points:
                notes.append(f"{k} points per edge (odd faces need an "
                             f"even count)")
            if tr.fallback:
                notes.append("odd faces use every non-crossing tile")
            flat = surface == 'PLANE'
            L = mean_edge(cx)
            width = self.width * L
            crossing = tileset == 'CROSSING'
            made = []
            region_obj = None
            top = 0.0
            if self.output in ('DUOTONE', 'BOTH'):
                if crossing:
                    notes.append("regions need a tile set without "
                                 "crossings")
                else:
                    relief = self.relief * L
                    base = self.base * L
                    V, F, M, ok = region_mesh(
                        tr, self.samples, self.arc_style, self.curvature,
                        relief, base, flat)
                    if not ok:
                        notes.append("this field cannot be 2-colored "
                                     "(on an m x n torus both counts must "
                                     "be even); one color shown")
                    top = base + relief if flat else 0.0
                    me = bpy.data.meshes.new("Truchet Regions")
                    me.from_pydata(V.tolist(), [], F)
                    me.validate(clean_customdata=False)
                    me.materials.append(_material("Truchet Dark", _INK[0]))
                    me.materials.append(_material("Truchet Light", _INK[1]))
                    if 2 in M:
                        me.materials.append(_material("Truchet Letter",
                                                      _STRAND))
                    if len(me.polygons) == len(F):
                        me.polygons.foreach_set('material_index', M)
                    if not flat:
                        me.shade_smooth()
                    me.update()
                    region_obj = bpy.data.objects.new("Truchet Regions", me)
                    context.collection.objects.link(region_obj)
                    made.append(region_obj)

            lines = None
            if self.output in ('STRANDS', 'BOTH'):
                band = self.strand_style == 'BAND' and flat
                plain = self.strand_style == 'CURVE'
                lift = 0.0
                if self.output == 'BOTH' and not band:
                    lift = 0.02 * L if plain else 0.5 * width
                bridge = width * 1.2 if crossing else 0.0
                lines = strand_polylines(tr, self.samples, self.arc_style,
                                         self.curvature, lift, bridge)
                if flat and not band:
                    for P, _c, _s in lines:
                        P[:, 2] += top
                obj = (self._bands(context, lines, width, L, top) if band
                       else self._tubes(context, cx, tr, lines,
                                        0.0 if plain else width))
                if region_obj is not None:
                    obj.parent = region_obj
                made.append(obj)

            cursor = context.scene.cursor.location
            if surface != 'ACTIVE_OBJECT':
                made[0].location = cursor
            for o in context.selected_objects:
                o.select_set(False)
            for o in made:
                o.select_set(True)
            context.view_layer.objects.active = made[0]
            strands = tr.strands()
            loops = sum(1 for c, _ in strands if c)
            msg = (f"{len(cx.faces)} tiles, {k} point(s) per edge: "
                   f"{loops} loops, {len(strands) - loops} open paths")
            if self.assembly == 'ONE_LOOP' and len(strands) > loops:
                notes.append("strands that reach the edge of the patch "
                             "stay open; turn on Close at Border to join "
                             "them")
            elif self.assembly == 'ONE_LOOP' and loops > 1:
                notes.append(one_loop_note(tr, loops))
            if notes:
                msg += "; " + "; ".join(notes)
            self.report({'INFO'}, msg)
            return {'FINISHED'}

        def _tubes(self, context, cx, tr, lines, width):
            cu = bpy.data.curves.new("Truchet Strands", 'CURVE')
            cu.dimensions = '3D'
            cu.bevel_depth = 0.5 * width     # 0: a plain curve
            cu.bevel_resolution = 3
            cu.use_fill_caps = True
            idx = [0] * len(lines)
            if self.color_by == 'LOOP':
                idx = list(range(len(lines)))
            elif self.color_by == 'HOMOLOGY' and self.surface == 'TORUS'                     and tr.cx.addr is None and tr.cx.torus is not None:
                classes = {}
                for i, (P, closed, _steps) in enumerate(lines):
                    pq = torus_winding(P, tr.cx.torus[0]) if closed                         else None
                    if pq is not None and (pq[0] < 0 or
                                           (pq[0] == 0 and pq[1] < 0)):
                        pq = (-pq[0], -pq[1])
                    idx[i] = classes.setdefault(pq, len(classes))
            elif self.color_by == 'HOMOLOGY' and self.surface == 'TORUS':
                n = max(self.torus_cells, 3)
                m = max(1, int(round(n * conformal_ratio(
                    1.0, self.tube_ratio))))
                classes = {}
                for i, (_P, closed, steps) in enumerate(lines):
                    pq = homology(tr, steps, n, m) if closed else None
                    if pq is not None and (pq[0] < 0 or
                                           (pq[0] == 0 and pq[1] < 0)):
                        pq = (-pq[0], -pq[1])
                    idx[i] = classes.setdefault(pq, len(classes))
            if self.color_by == 'NONE' or (self.color_by == 'HOMOLOGY' and
                                           self.surface != 'TORUS'):
                cu.materials.append(_material("Truchet Strand", _STRAND,
                                              0.4))
                idx = [0] * len(lines)
            else:
                for i, rgb in enumerate(_PALETTE):
                    cu.materials.append(
                        _material(f"Truchet Loop {i + 1}", rgb, 0.4))
            for (P, closed, _s), mi in zip(lines, idx):
                if len(P) < 2:
                    continue
                sp = cu.splines.new('POLY')
                sp.points.add(len(P) - 1)
                sp.points.foreach_set(
                    'co', np.column_stack([P, np.ones(len(P))])
                    .ravel().tolist())
                sp.use_cyclic_u = bool(closed)
                sp.material_index = mi % len(cu.materials)
            obj = bpy.data.objects.new("Truchet Strands", cu)
            context.collection.objects.link(obj)
            return obj

        def _bands(self, context, lines, width, L, top):
            V, F = band_mesh(lines, width, 0.5 * width, top)
            me = bpy.data.meshes.new("Truchet Bands")
            me.from_pydata(V.tolist(), [], F)
            me.validate(clean_customdata=False)
            me.materials.append(_material("Truchet Strand", _STRAND, 0.4))
            me.update()
            obj = bpy.data.objects.new("Truchet Bands", me)
            context.collection.objects.link(obj)
            return obj

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            a = self.assembly
            if a == 'MULTISCALE':
                lay.prop(self, 'assembly')
                col = lay.column(align=True)
                col.prop(self, 'ms_tiles')
                col.prop(self, 'ms_depth')
                col.prop(self, 'ms_layout')
                ml = self.ms_layout
                if ml != 'SIZE':
                    col.prop(self, 'ms_split')
                col.prop(self, 'ms_motifs')
                col.prop(self, 'seed')
                lay.prop(self, 'ms_output')
                if ml != 'RANDOM':
                    col = lay.column(align=True)
                    col.prop(self, 'ms_shape')
                    if self.ms_shape == 'TEXT':
                        col.prop(self, 'text')
                        col.prop(self, 'ms_font')
                        if self.ms_font == 'FILE':
                            col.prop(self, 'ms_font_file')
                    elif self.ms_shape == 'PICTURE':
                        col.prop(self, 'picture')
                        if self.picture == 'IMAGE':
                            col.prop_search(self, 'image_name', bpy.data,
                                            'images')
                    col.prop(self, 'ms_blur')
                    col.prop(self, 'invert')
                lay.prop(self, 'ms_fit_wings' if ml == 'FILL'
                         else 'ms_clean_edge')
                lay.prop(self, 'samples')
                return
            if a in ('IMAGE', 'TEXT'):
                lay.prop(self, 'assembly')
                col = lay.column(align=True)
                if a == 'IMAGE':
                    col.prop(self, 'size')
                    col.prop(self, 'picture')
                    if self.picture == 'IMAGE':
                        col.prop_search(self, 'image_name', bpy.data,
                                        'images')
                    col.prop(self, 'invert')
                else:
                    col.prop(self, 'text')
                    col.prop(self, 'text_background')
                    if self.text_background == 'RANDOM':
                        col.prop(self, 'seed')
                lay.prop(self, 'samples')
                lay.prop(self, 'output')
                if self.output != 'STRANDS':
                    lay.prop(self, 'swap_colors')
                if self.output != 'STRANDS':
                    col = lay.column(align=True)
                    col.prop(self, 'relief')
                    col.prop(self, 'base')
                if self.output != 'DUOTONE':
                    col = lay.column(align=True)
                    col.prop(self, 'strand_style')
                    if self.strand_style != 'CURVE':
                        col.prop(self, 'width')
                return
            lay.prop(self, 'surface')
            s = self.surface
            col = lay.column(align=True)
            if s == 'PLANE':
                col.prop(self, 'tiling')
                col.prop(self, 'size')
            elif s == 'TORUS':
                col.prop(self, 'torus_cells')
                col.prop(self, 'tube_ratio')
                col.prop(self, 'even_tiles')
                if not self.even_tiles:
                    col.prop(self, 'conformal')
            elif s == 'SPHERE':
                col.prop(self, 'sphere_grid')
                col.prop(self, 'spherify')
            col = lay.column(align=True)
            col.prop(self, 'points')
            col.prop(self, 'tile_set')
            col = lay.column(align=True)
            col.prop(self, 'assembly')
            if self.assembly in ('RANDOM', 'ONE_LOOP', 'GRADIENT',
                                 'WORDS'):
                col.prop(self, 'seed')
            if self.assembly == 'RANDOM':
                col.prop(self, 'bias')
            if self.assembly == 'WORDS':
                col.prop(self, 'word_a')
                col.prop(self, 'word_b')
            if self.assembly == 'ONE_LOOP' and s in ('PLANE',
                                                      'ACTIVE_OBJECT'):
                col.prop(self, 'close_border')
            col = lay.column(align=True)
            col.prop(self, 'arc_style')
            if self.arc_style == 'BEZIER':
                col.prop(self, 'curvature')
            col.prop(self, 'samples')
            lay.prop(self, 'output')
            if self.output != 'STRANDS':
                lay.prop(self, 'swap_colors')
            if self.output != 'STRANDS' and s == 'PLANE':
                col = lay.column(align=True)
                col.prop(self, 'relief')
                col.prop(self, 'base')
            if self.output != 'DUOTONE':
                col = lay.column(align=True)
                col.prop(self, 'strand_style')
                if self.strand_style != 'CURVE':
                    col.prop(self, 'width')
                col.prop(self, 'color_by')

    def _menu_func(self, context):
        self.layout.operator("mesh.truchet_add", icon='MESH_GRID')

    _classes = (MESH_OT_truchet_add,)

    ADD_MENU = True   # the Math Art extension menu sets this False

    def register():
        for c in _classes:
            bpy.utils.register_class(c)
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.append(_menu_func)

    def unregister():
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.remove(_menu_func)
        for c in reversed(_classes):
            bpy.utils.unregister_class(c)


def _selftest_multiscale_shapes():
    # every layout and shape builds a finite panel inside the 2 m square
    pic = picture_array('BALL', n=48)
    for layout in ('FILL', 'SIZE'):
        for shape in ('DISC', 'RING', 'TEXT', 'PICTURE'):
            V, F, M, T = multiscale_mesh(
                4, 3, 0.3, 'ARCS', 2, 6, 0.002, layout=layout,
                shape=shape, text='\u03c0', picture=pic, blur=0.05,
                wings=True, clean_edge=True)
            if not len(F) or not np.all(np.isfinite(V)) or \
                    np.abs(V[:, :2]).max() > 1.0 + 0.4:
                raise AssertionError(f"multi-scale {layout} {shape}")
    # the pi glyph exists and fills
    T, cols, rows = multiscale_tiles(4, 4, 0.0, 0, 'FILL', 'TEXT',
                                     text='\u03c0', wings=True)
    if len(T) < 20 or cols != 4:
        raise AssertionError("pi fill")
    # a real font arrives as triangles: two halves of a square cover
    # exactly the square, and an 'O' (a triangulated annulus) fills as
    # a ring with its hole left empty
    u = (np.arange(40) + 0.5) / 20
    M = triangles_mask([[(0.5, 0.5), (1.5, 0.5), (1.5, 1.5)],
                        [(0.5, 0.5), (1.5, 1.5), (0.5, 1.5)]], u, u)
    U, V = np.meshgrid(u, u)
    if not np.array_equal(M, (U >= 0.5) & (U <= 1.5) & (V >= 0.5)
                          & (V <= 1.5)):
        raise AssertionError("triangle mask")
    a = np.linspace(0, 2 * pi, 49)
    ring = []
    for t0, t1 in zip(a[:-1], a[1:]):
        o0, o1 = 3 * np.array([np.cos(t0), np.sin(t0)]), \
            3 * np.array([np.cos(t1), np.sin(t1)])
        ring += [(o0, o1, o0 / 2), (o1, o1 / 2, o0 / 2)]
    T, cols, rows = multiscale_tiles(6, 4, 0.0, 0, 'FILL', 'TEXT',
                                     glyphs=np.array(ring), wings=True)
    c = 3.0
    rr = [np.hypot(x + s / 2 - c, y + s / 2 - c) for x, y, s, _d in T]
    if rows != 6 or not T or min(rr) < 0.8 or max(rr) > 2.9:
        raise AssertionError(f"font-outline fill {rows} "
                             f"{min(rr):.2f} {max(rr):.2f}")
    # winding of a (2, 1) torus knot drawn as a polyline
    tt = np.linspace(0, 2 * pi, 200, endpoint=False)
    knot = np.column_stack([(0.7 + 0.3 * np.cos(3 * tt)) * np.cos(2 * tt),
                            (0.7 + 0.3 * np.cos(3 * tt)) * np.sin(2 * tt),
                            0.3 * np.sin(3 * tt)])
    if torus_winding(knot, 0.7) != (3, 2):
        raise AssertionError("torus winding")
    # Curves: closed outlines of the dark regions, inside the frame
    V, F, M, (T, cols, rows) = multiscale_mesh(3, 2, 0.5, 'ARCS', 1, 6,
                                               0.002)
    loops = multiscale_curves(T, cols, rows, 'ARCS', 1, 0.05)
    if not loops or any(len(P) < 3 or not np.all(np.isfinite(P))
                        or np.abs(P[:, :2]).max() > 1.0 + 0.3
                        or np.any(P[:, 2] != 0.05) for P in loops):
        raise AssertionError("multi-scale curves")
    # Clean Panel Edge: no wing past the panel, and only the edge
    # tiles are split by it
    for edge in (False, True):
        T, cols, rows = multiscale_tiles(3, 3, 0.5, 0, clean_edge=edge)
        reach = max(max(-x, -y, x + s - cols, y + s - rows) + s / 3
                    for x, y, s, _d in T)
        if edge and reach > 0.5 ** 3 / 3 + 1e-9:
            raise AssertionError("clean edge: a wing reaches past")
        if not edge and abs(sum(s * s for *_r, s, _d in T) - 9) > 1e-9:
            raise AssertionError("random panel coverage")
    # Size from Shape: the tiles are smaller inside the disc than out
    T, cols, rows = multiscale_tiles(6, 4, 0.0, 1, 'SIZE', 'DISC',
                                     blur=0.04, wings=False)
    r = [np.hypot(x + s / 2 - 3, y + s / 2 - 3) for x, y, s, _d in T]
    inner = [s for (x, y, s, _d), q in zip(T, r) if q < 1.5]
    outer = [s for (x, y, s, _d), q in zip(T, r) if q > 2.9]
    if not inner or not outer or max(inner) >= min(outer):
        raise AssertionError("size from shape: not finer inside")
    # a grayscale ramp grades the size continuously: the mean level
    # rises steadily from the light side to the dark
    ramp = np.tile(np.linspace(1.0, 0.0, 64), (64, 1))
    T, cols, rows = multiscale_tiles(8, 4, 0.0, 3, 'SIZE', 'PICTURE',
                                     picture=ramp, wings=False)
    lv = [np.mean([d for x, _y, s, d in T if a <= x + s / 2 < a + 2])
          for a in (0, 2, 4, 6)]
    if not all(b > a for a, b in zip(lv, lv[1:])) or lv[0] > 1 or \
            lv[-1] < 2.5:
        raise AssertionError(f"grayscale ramp levels {lv}")


def _selftest():
    import time
    t0 = time.time()
    built = 0
    # every plane tiling builds with every tile set, in both outputs
    for key, _label, _d in TILING_ITEMS:
        cx = build_complex('PLANE', key, 3, 0, 0, 0, 0, 0)
        V = cx.V
        if np.abs(V).max() > 1.0 + 1e-9:
            raise AssertionError(f"{key} patch exceeds the 2 m cube")
        for ts in ('CORNERS', 'ALL', 'NO_RETURN'):
            k = even_points(cx, 1)
            tr = Truchet(cx, k, ts)
            tr.assemble('RANDOM', seed=3)
            lines = strand_polylines(tr, 6, 'CIRCULAR', KAPPA, 0.0, 0.0)
            if not lines:
                raise AssertionError(f"{key}/{ts}: no strands")
            Vr, Fr, Mr, ok = region_mesh(tr, 6, 'CIRCULAR', KAPPA, 0.02,
                                         0.01, True)
            if not ok:
                raise AssertionError(f"{key}/{ts}: a plane patch must "
                                     f"2-colour")
            if not np.all(np.isfinite(Vr)) or len(Fr) != len(Mr):
                raise AssertionError(f"{key}/{ts}: bad region mesh")
            built += 1
    # curved surfaces: torus (odd and even), sphere; skin triangulates
    for surf, kw in (('TORUS', dict(torus_cells=12, tube_ratio=0.4)),
                     ('TORUS', dict(torus_cells=11, tube_ratio=0.4)),
                     ('TORUS', dict(torus_cells=16, tube_ratio=0.5,
                                    even=True)),
                     ('SPHERE', dict(sphere_grid=3, spherify=True))):
        args = dict(tiling='SQUARE', size=1, torus_cells=12,
                    tube_ratio=0.4, conformal=True, sphere_grid=1,
                    spherify=True)
        args.update(kw)
        cx = build_complex(surf, **args)
        tr = Truchet(cx, 1, 'CORNERS')
        tr.assemble('ONE_LOOP', seed=2)
        Vr, Fr, Mr, ok = region_mesh(tr, 6, 'CIRCULAR', KAPPA, 0, 0, False)
        if surf == 'SPHERE' and not ok:
            raise AssertionError("sphere must 2-colour")
        if kw.get('even') and not ok:
            raise AssertionError("even torus must 2-colour")
        if np.abs(Vr).max() > 1.0 + 1e-6:
            raise AssertionError(f"{surf} exceeds the 2 m cube")
    # crossing tiles bridge; bands build on the plane
    cx = build_complex('PLANE', 'SQUARE', 4, 0, 0, 0, 0, 0)
    tr = Truchet(cx, 1, 'CROSSING')
    tr.assemble('RANDOM', seed=1)
    lines = strand_polylines(tr, 9, 'CIRCULAR', KAPPA, 0.0, 0.05)
    if not any(np.ptp(P[:, 2]) > 0.04 for P, _c, _s in lines):
        raise AssertionError("crossing strands do not bridge")
    tr = Truchet(cx, 1, 'CORNERS')
    tr.assemble('WORDS', word_a="0110", word_b="01")
    V, F = band_mesh(strand_polylines(tr, 9, 'BEZIER', KAPPA, 0, 0),
                     0.05, 0.02, 0.0)
    if not len(F):
        raise AssertionError("bands failed")
    # the picture, text and multi-scale arrangements build
    for kind in ('BALL', 'RINGS', 'GRADIENT'):
        f = picture_function(kind)
        tr = Truchet(build_complex('PLANE', 'SQUARE', 5, 0, 0, 0, 0, 0),
                     1, 'CORNERS')
        tr.assemble('IMAGE', image=f)
        Vr, Fr, Mr, ok = region_mesh(tr, 6, 'CIRCULAR', KAPPA, 0.02,
                                     0.01, True)
        if not ok or not len(Fr):
            raise AssertionError(f"picture {kind} failed")
    img = picture_function('IMAGE', np.linspace(0, 1, 12)[None, :]
                           .repeat(8, 0))
    if not (img(0.0, 0.5) < img(0.99, 0.5)):
        raise AssertionError("image sampling")
    # Swap Colors: the same field with the flip set is its exact colour
    # inverse, region by region (the Rowe-Zucker twin)
    cx = build_complex('PLANE', 'SQUARE', 4, 0, 0, 0, 0, 0)
    mats = []
    for swap in (0, 1):
        tr = Truchet(cx, 1, 'CORNERS')
        tr.assemble('RANDOM', seed=5)
        tr.flip ^= swap
        _V, _F, M, ok = region_mesh(tr, 6, 'CIRCULAR', KAPPA, 0.02, 0.01,
                                    True)
        mats.append(np.asarray(M))
    if not ok or len(mats[0]) != len(mats[1]) or             not np.all(mats[0] + mats[1] == 1):
        raise AssertionError("swapped colours are not the inverse")
    tr = Truchet(text_complex("Hi!"), 1, 'CORNERS')
    tr.assemble('TEXT', quiet=False, seed=2)
    Vr, Fr, Mr, ok = region_mesh(tr, 6, 'CIRCULAR', KAPPA, 0.02, 0.01,
                                 True)
    if not ok or np.abs(Vr[:, :2]).max() > 1.0 + 1e-9 or 2 not in Mr:
        raise AssertionError("text panel")
    Vm, Fm, Mm, _T = multiscale_mesh(2, 2, 0.6, 'ALL', 1, 12, 0.002)
    if len(Fm) != len(Mm) or not np.all(np.isfinite(Vm)):
        raise AssertionError("multi-scale mesh")
    _selftest_multiscale_shapes()
    tri = _triangulate(np.array([(0, 0), (2, 0), (2, 2), (1, 0.5),
                                 (0, 2)], float))
    if len(tri) != 3:
        raise AssertionError("ear clipping of a concave pentagon")
    print(f"truchet_generator: {built} tiling x tile-set builds, torus "
          f"and sphere skins, bridges, bands ({time.time() - t0:.1f} s)")
    print("RESULT: OK")
