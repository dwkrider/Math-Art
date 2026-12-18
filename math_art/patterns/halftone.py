# Image halftone for tilings: every tile shrunk about its centre by the
# brightness of an image beneath it.
#
# Part of the Math Art Pattern Engine (`math_art/patterns/`).  The maths
# is Python + numpy only; the Blender pieces (image loading and the
# shared operator properties) are behind the `bpy` guard.
#
# A halftone prints a grey by the size of a dot: large dots read dark,
# small ones light.  Here the dot is a tile.  The image is laid over the
# patch, scaled so it covers the patch and centred on it; each tile
# samples the image's brightness L (0 black, 1 white) at its area
# centroid and is scaled about that centroid by
#
#     s = s_min + (s_max - s_min) * (1 - L) ** gamma
#
# so dark regions keep big tiles and light regions keep small ones
# (Invert swaps the two).  Gamma bends the response: above 1 it spends
# the size range on the darks, below 1 on the lights.
#
# Shrinking a tile about a point keeps it inside its own footprint
# exactly when every point of the tile can be seen from that point: the
# point must lie in the tile's KERNEL, the region on the inner side of
# every edge line.  A convex tile is its own kernel.  The hat, turtle and
# spectre are not convex and their centroids can fall outside the
# kernel, so a tile is shrunk about its centroid when that lies in the
# kernel and otherwise about the centroid of the kernel itself.  Every
# tile in this add-on is star-shaped (its kernel is not empty), so the
# tiles never touch and the result can be cut out directly; the self-
# test checks the footprint on every aperiodic kind.
#
# References:
# - Izzy Snyder, "Rendering Grayscale Images with Square and Hexagonal
#   Generalized Truchet Tiles", Bridges 2024, 467-470 -- greyscale
#   images rendered by tiles.
# - Kaufman, "Aperiodic Craig", JMM 2027 Art Exhibition -- hat tiles
#   scaled by an image's brightness and laser cut.

import numpy as np

SOURCE_ITEMS = [
    ('NONE', "None", "Keep every tile at full size"),
    ('IMAGE', "Image File",
     "Shrink each tile by the brightness of an image under it"),
    ('RADIAL', "Radial Fade",
     "A built-in image: dark in the middle, fading out to the edge"),
    ('LINEAR', "Linear Fade",
     "A built-in image: dark on the left, fading to light on the right"),
]


def polygon_centroid(p):
    """Area centroid of a simple polygon (vertex mean if degenerate)."""
    p = np.asarray(p, float)
    x, y = p[:, 0], p[:, 1]
    xs, ys = np.roll(x, -1), np.roll(y, -1)
    cross = x * ys - xs * y
    a = cross.sum() / 2.0
    if abs(a) < 1e-12:
        return p.mean(axis=0)
    return np.array([((x + xs) * cross).sum(), ((y + ys) * cross).sum()]
                    ) / (6.0 * a)


class Picture:
    """A greyscale image as a brightness function on [0,1]^2 (u right,
    v up), sampled bilinearly."""

    def __init__(self, lum):
        self.lum = np.clip(np.asarray(lum, float), 0.0, 1.0)  # rows: v
        self.h, self.w = self.lum.shape
        self.aspect = self.w / float(self.h)

    def __call__(self, u, v):
        x = np.clip(u, 0.0, 1.0) * (self.w - 1)
        y = np.clip(v, 0.0, 1.0) * (self.h - 1)
        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        x1 = np.minimum(x0 + 1, self.w - 1)
        y1 = np.minimum(y0 + 1, self.h - 1)
        fx, fy = x - x0, y - y0
        L = self.lum
        return ((L[y0, x0] * (1 - fx) + L[y0, x1] * fx) * (1 - fy) +
                (L[y1, x0] * (1 - fx) + L[y1, x1] * fx) * fy)


def procedural(kind, size=256):
    """The built-in pictures: RADIAL and LINEAR."""
    t = np.linspace(0.0, 1.0, size)
    U, V = np.meshgrid(t, t)
    if kind == 'RADIAL':
        lum = np.clip(np.hypot(U - 0.5, V - 0.5) / 0.5, 0.0, 1.0)
    elif kind == 'LINEAR':
        lum = U
    else:
        raise ValueError("unknown built-in picture %r" % kind)
    return Picture(lum)


def fit_uv(points, extent, aspect):
    """(u, v) of 2-D points for a picture of the given aspect fitted to
    cover the bounding box of `extent` (more points), centred, keeping
    its aspect ratio."""
    points = np.asarray(points, float)
    ext = np.asarray(extent, float)
    lo, hi = ext.min(axis=0), ext.max(axis=0)
    size = np.maximum(hi - lo, 1e-9)
    mid = (lo + hi) / 2.0
    # cover: the image's shorter side spans the patch's matching side
    span = max(size[0] / aspect, size[1])             # image height
    return ((points[:, 0] - mid[0]) / (span * aspect) + 0.5,
            (points[:, 1] - mid[1]) / span + 0.5)


def ink(picture, u, v, gamma=1.0, invert=False):
    """The halftone's ink in [0, 1] at (u, v): 1 under black (0 under
    white with invert), bent by gamma."""
    L = picture(u, v)
    k = L if invert else 1.0 - L
    return np.clip(k, 0.0, 1.0) ** float(gamma)


def tile_scales(polys, picture, min_scale=0.15, max_scale=1.0,
                gamma=1.0, invert=False):
    """One scale per tile, from the picture's brightness at the tile's
    centroid.  The picture is fitted to cover the patch's bounding box,
    centred, keeping its aspect ratio."""
    cents = np.array([polygon_centroid(p) for p in polys])
    pts = np.vstack([np.asarray(p, float) for p in polys])
    u, v = fit_uv(cents, pts, picture.aspect)
    k = ink(picture, u, v, gamma, invert)
    return list(min_scale + (max_scale - min_scale) * k)


def _ccw(p):
    x, y = p[:, 0], p[:, 1]
    a = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return p if a >= 0 else p[::-1]


def kernel(poly, eps=1e-12):
    """The kernel of a simple polygon (a convex polygon, as an array),
    or None when it is empty: the bounding box clipped to the inner
    side of every edge line."""
    p = _ccw(np.asarray(poly, float))
    lo, hi = p.min(axis=0) - 1.0, p.max(axis=0) + 1.0
    K = [np.array([lo[0], lo[1]]), np.array([hi[0], lo[1]]),
         np.array([hi[0], hi[1]]), np.array([lo[0], hi[1]])]
    n = len(p)
    for i in range(n):
        a, d = p[i], p[(i + 1) % n] - p[i]
        side = [d[0] * (q[1] - a[1]) - d[1] * (q[0] - a[0]) for q in K]
        out = []
        for j in range(len(K)):
            k = (j + 1) % len(K)
            if side[j] >= -eps:
                out.append(K[j])
            if (side[j] >= -eps) != (side[k] >= -eps):
                t = side[j] / (side[j] - side[k])
                out.append(K[j] + (K[k] - K[j]) * t)
        K = out
        if len(K) < 3:
            return None
    return np.array(K)


def shrink_centre(poly):
    """The point a tile is shrunk about: its centroid if the whole tile
    can be seen from there, else the centroid of its kernel."""
    p = _ccw(np.asarray(poly, float))
    c = polygon_centroid(p)
    d = np.roll(p, -1, axis=0) - p
    side = d[:, 0] * (c[1] - p[:, 1]) - d[:, 1] * (c[0] - p[:, 0])
    if np.all(side >= -1e-12):
        return c
    K = kernel(p)
    return c if K is None else polygon_centroid(K)


def shrink(polys, scales):
    """Each polygon scaled about its shrink centre."""
    out = []
    for p, s in zip(polys, scales):
        p = np.asarray(p, float)
        c = shrink_centre(p)
        out.append(c + (p - c) * float(s))
    return out


def _inside(pt, poly, tol=1e-9):
    """Point in polygon (even-odd), counting the boundary as inside."""
    x, y = pt
    n = len(poly)
    inside = False
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        # on the edge?
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        if L2 > 0:
            t = ((x - x1) * dx + (y - y1) * dy) / L2
            if -tol <= t <= 1 + tol:
                px, py = x1 + t * dx, y1 + t * dy
                if (px - x) ** 2 + (py - y) ** 2 < tol * tol * 100:
                    return True
        if (y1 > y) != (y2 > y):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xc > x:
                inside = not inside
    return inside


def leaves_footprint(original, shrunk):
    """Whether any vertex or edge midpoint of the shrunk tile lies
    outside the original tile."""
    q = np.asarray(shrunk, float)
    mids = (q + np.roll(q, -1, axis=0)) / 2.0
    return any(not _inside(pt, original) for pt in np.vstack([q, mids]))


def maker(source, image=None, min_scale=0.15, max_scale=1.0, gamma=1.0,
          invert=False):
    """A function polys -> scales for cells_from_polys, or None."""
    if source == 'NONE':
        return None
    pic = image if source == 'IMAGE' else procedural(source)
    if pic is None:
        raise ValueError("pick an image file for the halftone")
    lo, hi = sorted((float(min_scale), float(max_scale)))

    def scales(polys):
        return tile_scales(polys, pic, lo, hi, gamma, invert)
    return scales


try:
    import bpy
    from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                           StringProperty)
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


def load_picture(path):
    """A Picture from an image file, read through Blender."""
    import os
    path = bpy.path.abspath(path) if _IN_BLENDER else path
    if not path or not os.path.isfile(path):
        raise ValueError("halftone image not found: %r" % path)
    img = bpy.data.images.load(path, check_existing=True)
    w, h = img.size
    if w == 0 or h == 0:
        raise ValueError("could not read the halftone image")
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)                    # Blender rows run upward
    lum = 0.2126 * px[..., 0] + 0.7152 * px[..., 1] + 0.0722 * px[..., 2]
    return Picture(lum)


if _IN_BLENDER:

    class HalftoneProps:
        """Operator properties shared by every tiling with a halftone."""
        halftone: EnumProperty(
            name="Halftone", items=SOURCE_ITEMS, default='NONE',
            description="Shrink every tile by the brightness of a "
                        "picture under it, so the tiling draws the "
                        "picture: dark areas keep big tiles, light "
                        "areas small ones")
        halftone_image: StringProperty(
            name="Image", subtype='FILE_PATH', default="",
            description="Picture to draw with the tiles")
        halftone_min: FloatProperty(
            name="Smallest Tile", default=0.15, min=0.0, max=1.0,
            subtype='FACTOR',
            description="Size of a tile under white, as a fraction of "
                        "its full size")
        halftone_max: FloatProperty(
            name="Largest Tile", default=1.0, min=0.0, max=1.0,
            subtype='FACTOR',
            description="Size of a tile under black, as a fraction of "
                        "its full size (below 1 leaves gaps even in the "
                        "darkest areas)")
        halftone_gamma: FloatProperty(
            name="Contrast", default=1.0, min=0.2, max=5.0,
            description="Response curve: above 1 spends the size range "
                        "on the dark tones, below 1 on the light tones")
        halftone_invert: BoolProperty(
            name="Invert", default=False,
            description="Big tiles in the light areas instead of the "
                        "dark ones")

        def halftone_scales(self):
            """The scale function for cells_from_polys, or None."""
            pic = None
            if self.halftone == 'IMAGE':
                pic = load_picture(self.halftone_image)
            return maker(self.halftone, pic, self.halftone_min,
                         self.halftone_max, self.halftone_gamma,
                         self.halftone_invert)

        def draw_halftone(self, layout):
            layout.prop(self, 'halftone')
            if self.halftone == 'NONE':
                return
            if self.halftone == 'IMAGE':
                layout.prop(self, 'halftone_image')
            for p in ('halftone_min', 'halftone_max', 'halftone_gamma',
                      'halftone_invert'):
                layout.prop(self, p)


def _selftest():
    ok = True

    # 1. A left-dark, right-light gradient gives tile sizes that never
    #    grow from left to right, spanning the requested range.
    xs = np.linspace(-3, 3, 13)
    polys = [np.array([[x, 0], [x + 0.4, 0], [x + 0.4, 0.4], [x, 0.4]])
             for x in xs]
    s = tile_scales(polys, procedural('LINEAR'), 0.2, 1.0)
    good = (all(a >= b - 1e-12 for a, b in zip(s, s[1:])) and
            s[0] > 0.8 and s[-1] < 0.4)
    si = tile_scales(polys, procedural('LINEAR'), 0.2, 1.0, invert=True)
    good &= all(a <= b + 1e-12 for a, b in zip(si, si[1:]))
    sg = tile_scales(polys, procedural('LINEAR'), 0.2, 1.0, gamma=3.0)
    good &= all(a <= b + 1e-12 for a, b in zip(sg, s))   # gamma > 1
    ok &= good
    print(f"halftone: gradient gives monotone sizes, invert reverses, "
          f"gamma bends {'OK' if good else 'FAIL'}")

    # 2. The image is fitted with its aspect kept: a wide picture over a
    #    square patch samples its middle, not its ends.
    pic = Picture(np.tile(np.linspace(0, 1, 400), (100, 1)))   # 4:1
    sq = [np.array([[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]])
          for x in range(4) for y in range(4)]
    s = tile_scales(sq, pic, 0.0, 1.0)
    good = 0.3 < min(s) and max(s) < 0.7       # middle quarter only
    ok &= good
    print(f"halftone: aspect kept, picture covers the patch "
          f"{'OK' if good else 'FAIL'}")

    # 3. No tile leaves its footprint, on every aperiodic kind (the hat,
    #    spectre and dart are not convex) and on a uniform tiling.
    try:
        from .. import aperiodic_generator as ag
        from .. import tiling_generator as tg
    except ImportError:
        import aperiodic_generator as ag
        import tiling_generator as tg
    bad = []
    for kind, gen, kw in (('PENROSE_P2', 3, {}), ('PENROSE_P3', 3, {}),
                          ('AMMANN_BEENKER', 3, {}), ('HAT', 2, {}),
                          ('SPECTRE', 2, {}),
                          ('SPECTRE', 2, {'spectre_curved': False}),
                          ('PINWHEEL', 3, {}), ('TURTLE', 2, {}),
                          ('COMET', 2, {}), ('CHEVRON', 2, {})):
        polys, _t = ag.aperiodic_patch(kind, gen, **kw)
        sc = tile_scales(polys, procedural('RADIAL'), 0.1, 1.0)
        for p, q in zip(polys, shrink(polys, sc)):
            if leaves_footprint(p, q):
                bad.append(kind)
                break
    good = not bad
    ok &= good
    print(f"halftone: shrunk tiles stay inside their footprints "
          f"{'OK' if good else 'FAIL ' + ' '.join(bad)}")

    # 4. Through cells_from_polys: tile areas follow the scales squared.
    polys = [np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float),
             np.array([[2, 0], [3, 0], [3, 1], [2, 1]], float)]
    cells = tg.cells_from_polys(lambda a, b: (polys, [0, 0]), 1, 1,
                                'TYPE', halftone=lambda ps: [1.0, 0.5])
    areas = []
    for cv, cf, _cm in cells:
        v = np.array(cv)[:, :2]
        areas.append(abs(0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1) -
                                      np.roll(v[:, 0], -1) * v[:, 1])))
    good = len(areas) == 2 and abs(areas[0] - 1) < 1e-9 and \
        abs(areas[1] - 0.25) < 1e-9
    ok &= good
    print(f"halftone: cells_from_polys applies the scales "
          f"{'OK' if good else 'FAIL'}")

    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("halftone self-test failed")
