# Parquet Deformation Generator for Blender
#
# A parquet deformation is a tiling that changes shape as it goes: read
# from one end to the other, plain tiles slowly turn into interlocking
# ones, like the frames of an animation laid side by side.  William Huff
# set them as exercises in his basic-design studio from the early 1960s;
# Douglas Hofstadter brought them to a wide audience.
#
# Every tile here is one of the isohedral prototiles of
# `isohedral_generator`, so its edges come in pairs linked by a symmetry
# of the tiling.  That generator bends every edge with the same `shape`
# value.  Here each edge is bent by its own value instead: a "time"
# t in [0, 1] read off a ramp at the midpoint of that edge (Kaplan's
# "parameter space").  The two tiles that share an edge both evaluate it
# at the same midpoint, with the same source profile carried across by
# the same isometry, so they build the same curve -- the tiles change
# shape along the strip and still fit with no gaps or overlaps.  When the
# ramp is constant the result is the isohedral tiling itself.
#
# Two ways for an edge to evolve with t:
#
#   WIGGLE  the smooth sine-series profile of the isohedral generator,
#           blended from a start amplitude to an end amplitude (and, with
#           Variation, from one profile to another).
#   FRACTAL Kaplan's iterated-function-system scheme: the eight-segment
#           rule (0,0) (1/4,0) (1/4,1/4) (1/2,1/4) (1/2,0) (1/2,-1/4)
#           (3/4,-1/4) (3/4,0) (1,0) is applied generation after
#           generation, the generations are spaced evenly in t, and the
#           edge is the linear blend of the two generations either side.
#           Every generation-k point is the start of a segment that the
#           next generation replaces with a copy of the rule, so sampling
#           each generation at the finest resolution makes the blend
#           match point to point.
#
# The ramp runs left to right across the strip (Linear, a Tent peaking in
# the middle, Smooth, or Steps for Huff's stage-by-stage look).  On a
# Band the strip is wrapped round a cylinder along its first lattice
# direction -- an isometric wrap, so tiles keep their shape -- and the
# ramp runs out and back so that the two ends meet.
#
# References:
# - Douglas R. Hofstadter, "Metamagical Themas: Questing for the Essence
#   of Mind and Pattern", Bantam Books, 1986, Chapter 10 -- William
#   Huff's parquet deformations.
# - Craig S. Kaplan, "Curve Evolution Schemes for Parquet Deformations",
#   Bridges 2010, pp. 95-102 -- per-edge time parameters, and the
#   iterated-function-system curve evolution.
# - Craig S. Kaplan, "Metamorphosis in Escher's Art", Bridges 2008,
#   pp. 39-46 -- parquet deformations as isohedral tilings.
# - Werner Van Hoeydonck, "William Huff's Parquet Deformations: Two
#   Viennese Experiments", Bridges 2020, pp. 383-386 -- Huff's studio
#   rules: one tile shape, no gaps, no overlaps.
# - Branko Grunbaum & G. C. Shephard, "Tilings and Patterns" (W. H.
#   Freeman, 1987) -- the isohedral tiling types.

bl_info = {
    "name": "Parquet Deformation",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Math Art > Patterns",
    "description": "Isohedral tilings whose tiles change shape along a "
                   "strip, in the manner of Huff's parquet deformations",
    "category": "Add Mesh",
}

from math import pi, hypot
import numpy as np

try:
    from . import isohedral_generator as iso
    from . import tiling_generator as tg
    from .patterns import common as pc
except Exception:
    import isohedral_generator as iso
    import tiling_generator as tg
    from patterns import common as pc


# the kaleidoscopes have every edge on a mirror: nothing can deform
RIGID = {'P4M', 'P6M', 'P3M1'}
TILING_ITEMS = [it for it in iso.TILING_ITEMS if it[0] not in RIGID]

EVOLUTION_ITEMS = [
    ('WIGGLE', "Smooth Wiggle",
     "Each edge bends in a smooth wave whose size grows along the strip"),
    ('FRACTAL', "Fractal Path",
     "Each edge grows through the generations of a self-similar "
     "square-wave path (Kaplan's iterated function system)"),
]

RAMP_ITEMS = [
    ('LINEAR', "Linear", "Straight edges at one end, full shape at the "
                         "other"),
    ('TENT', "Tent", "Straight at both ends, full shape in the middle"),
    ('SMOOTH', "Smooth", "Linear, eased in and out"),
    ('STEPS', "Steps", "Discrete stages, like a hand-drawn parquet"),
]

SURFACE_ITEMS = [
    ('PLANE', "Plane", "A flat strip"),
    ('BAND', "Band", "The strip wrapped round a cylinder; the change "
                     "runs out and back so the ends meet"),
]

# Kaplan, Bridges 2010, Figure 6: eight equal segments from (0,0) to (1,0)
FRACTAL_RULE = np.array([(0.0, 0.0), (0.25, 0.0), (0.25, 0.25),
                         (0.5, 0.25), (0.5, 0.0), (0.5, -0.25),
                         (0.75, -0.25), (0.75, 0.0), (1.0, 0.0)])


# --------------------------------------------------------------------
# Curve evolution
# --------------------------------------------------------------------

def fractal_generation(k):
    """Generation k of the rule: (8^k + 1, 2) points, (0,0) to (1,0)."""
    P = np.array([(0.0, 0.0), (1.0, 0.0)])
    R = FRACTAL_RULE
    for _ in range(k):
        out = [P[:1]]
        for a, b in zip(P[:-1], P[1:]):
            d = b - a
            rot = np.array([[d[0], -d[1]], [d[1], d[0]]])
            out.append(a + R[1:] @ rot.T)
        P = np.vstack(out)
    return P


def _resample(P, n):
    """Split every segment of P into n equal parts."""
    if n == 1:
        return P
    s = np.linspace(0.0, 1.0, n + 1)[:-1]
    out = [(a + s[:, None] * (b - a)) for a, b in zip(P[:-1], P[1:])]
    return np.vstack(out + [P[-1:]])


_GEN_CACHE = {}


def fractal_profile(t, generations):
    """The evolving path at time t: generation g = t * generations,
    blended linearly between the whole generations either side, all
    sampled at the finest one so the points correspond."""
    G = max(1, int(generations))
    key = G
    if key not in _GEN_CACHE:
        _GEN_CACHE[key] = [_resample(fractal_generation(k), 8 ** (G - k))
                           for k in range(G + 1)]
    gens = _GEN_CACHE[key]
    g = min(max(float(t), 0.0), 1.0) * G
    k = min(int(g), G - 1)
    f = g - k
    return (1.0 - f) * gens[k] + f * gens[k + 1]


def edge_curve(a, b, seed, t, evolution='WIGGLE', start=0.0, end=0.5,
               variation=0, generations=2, samples=6):
    """The deformed edge from a to b at time t, as a polyline that starts
    exactly at a and ends exactly at b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = b - a
    L = hypot(d[0], d[1])
    if L < 1e-12:
        return np.array([a, b])
    nrm = np.array([-d[1], d[0]]) / L
    if evolution == 'FRACTAL':
        uv = fractal_profile(t, generations)
        u, v = uv[:, 0], uv[:, 1] * end
    else:
        u = np.linspace(0.0, 1.0, samples + 1)
        v0 = iso._bump(u, seed)
        v1 = iso._bump(u, seed + 7919 * int(variation)) if variation \
            else v0
        v = (1.0 - t) * start * v0 + t * end * v1
    pts = a[None, :] + u[:, None] * d[None, :] + (v * L)[:, None] * nrm
    pts[0], pts[-1] = a, b
    return pts


# --------------------------------------------------------------------
# Ramps ("parameter space")
# --------------------------------------------------------------------

def ramp_value(u, ramp='LINEAR', steps=6):
    """Time t in [0, 1] for strip position u in [0, 1]."""
    u = min(max(float(u), 0.0), 1.0)
    if ramp == 'TENT':
        return 1.0 - abs(2.0 * u - 1.0)
    if ramp == 'SMOOTH':
        return u * u * (3.0 - 2.0 * u)
    if ramp == 'STEPS':
        n = max(2, int(steps))
        return min(int(u * n), n - 1) / (n - 1.0)
    return u


class StripRamp:
    """Time along x between x0 and x1 (a flat strip)."""

    def __init__(self, x0, x1, ramp='LINEAR', steps=6):
        self.x0, self.x1 = float(x0), float(x1)
        self.ramp, self.steps = ramp, steps

    def __call__(self, p):
        u = (p[0] - self.x0) / max(self.x1 - self.x0, 1e-12)
        return ramp_value(u, self.ramp, self.steps)


class BandRamp:
    """Time round a band of circumference `length` along direction `e`:
    out and back, so it is periodic and the band closes."""

    def __init__(self, e, length, origin, ramp='LINEAR', steps=6):
        self.e = np.asarray(e, float) / np.linalg.norm(e)
        self.length, self.origin = float(length), np.asarray(origin, float)
        self.ramp, self.steps = ramp, steps

    def __call__(self, p):
        u = ((np.asarray(p) - self.origin) @ self.e) / self.length
        u = u - np.floor(u)
        return ramp_value(1.0 - abs(2.0 * u - 1.0), self.ramp, self.steps)


class BandSurface(pc.Surface):
    """The plane rolled into a cylinder round direction `e`, isometric:
    circumference `length`, so p and p + length e meet."""

    def __init__(self, e, length, origin=(0.0, 0.0)):
        self.e = np.asarray(e, float) / np.linalg.norm(e)
        self.n = np.array([-self.e[1], self.e[0]])
        self.length = float(length)
        self.R = self.length / (2.0 * pi)
        self.origin = np.asarray(origin, float)

    def at(self, pts):
        P = np.asarray(pts, float).reshape(-1, 2) - self.origin
        th = 2.0 * pi * (P @ self.e) / self.length
        h = P @ self.n
        c, s = np.cos(th), np.sin(th)
        pos = np.column_stack([self.R * c, self.R * s, h])
        nrm = np.column_stack([c, s, np.zeros(len(c))])
        return pos, nrm


# --------------------------------------------------------------------
# Tiling
# --------------------------------------------------------------------

def _edge_sources(name):
    """For each prototile edge k: None (straight) or (l, M, mode), the
    source edge l whose profile it carries and the isometry M taking
    source to k ('src' for a source edge itself, 'self' for an edge
    paired with itself)."""
    label, note, b1, b2, cosets, proto = iso._DEFS[name]()
    cands = iso._neighbours(b1, b2, cosets)
    pairs, mirrors, _ = iso._pairings(proto, cands)
    src = [None] * len(proto)
    for mode, k, l, M in pairs:
        if k == l:
            src[k] = (l, M, 'self')
        else:
            src[l] = (l, None, 'src')
            src[k] = (l, M, mode)
    return (b1, b2, cosets, proto), src


def _tile(Mt, proto, src, timer, evo):
    """One placed tile: its edges deformed at their own midpoint times.
    Returns (ring, edges) where edges[k] is the polyline of edge k."""
    n = len(proto)
    edges = []
    for k in range(n):
        a, b = proto[k], proto[(k + 1) % n]
        if src[k] is None:
            u = np.linspace(0.0, 1.0, 7)[:, None]       # as isohedral
            edges.append(pc.apply(Mt, a + u * (b - a)))
            continue
        mid = pc.apply(Mt, [0.5 * (a + b)])[0]
        t = timer(mid)
        l, M, mode = src[k]
        dp = edge_curve(proto[l], proto[(l + 1) % n], l + 1, t, **evo)
        if mode == 'self':
            dp = 0.5 * (dp + pc.apply(M, dp)[::-1])
        elif mode == 'rev':
            dp = pc.apply(M, dp)[::-1]
        elif mode == 'fwd':
            dp = pc.apply(M, dp)
        edges.append(pc.apply(Mt, dp))
    ring = np.vstack([e[:-1] for e in edges])
    return ring, edges


def _block(b1, b2, cosets, cells):
    """(M, gi, i, j) for every copy T(i b1 + j b2) cosets[gi], (i, j) in
    `cells`."""
    out = []
    for i, j in cells:
        t = pc.T(i * b1[0] + j * b2[0], i * b1[1] + j * b2[1])
        for gi, c in enumerate(cosets):
            out.append((t @ c, gi, i, j))
    return out


def build_parquet(name, nx, ny, timer, evo, coloring=None,
                  with_edges=False, cells=None):
    """(polys, types, times[, edges]) for an nx x ny lattice block (or the
    lattice `cells` given as (i, j) pairs), every edge deformed at the
    time `timer` gives its midpoint.  `types` is the
    tile's coset index, or its colour under `coloring`; `times` is the
    tile's own time (at its centroid), for colouring by stage."""
    (b1, b2, cosets, proto), src = _edge_sources(name)
    polys, types, times, alledges = [], [], [], []
    if cells is None:
        cells = [(i, j) for i in range(nx) for j in range(ny)]
    for Mt, gi, i, j in _block(b1, b2, cosets, cells):
        ring, edges = _tile(Mt, proto, src, timer, evo)
        polys.append(ring)
        types.append(coloring.colour(i, j, gi) if coloring is not None
                     else gi)
        times.append(timer(pc.apply(Mt, [proto.mean(axis=0)])[0]))
        alledges.append(edges)
    if with_edges:
        return polys, types, times, alledges
    return polys, types, times


def straight_patch(name, nx, ny):
    """Corner polygons of the undeformed tiles."""
    (b1, b2, cosets, proto), _src = _edge_sources(name)
    return [pc.apply(Mt, proto)
            for Mt, _g, _i, _j in iso._lattice(b1, b2, cosets, nx, ny)]


def tile_side(name):
    """Side of a square with the area of one tile."""
    _l, _n, b1, b2, cosets, _p = iso._DEFS[name]()
    return (abs(float(b1[0] * b2[1] - b1[1] * b2[0])) / len(cosets)) ** 0.5


def strip_rect(name, nx, ny):
    """The strip as a rectangle (x0, y0, x1, y1), about nx tiles long and
    ny tiles wide whatever the tiling."""
    side = tile_side(name)
    return (0.0, 0.0, nx * side, ny * side)


def band_cells(name, nx, ny):
    """Lattice cells for a band about nx tiles round and ny across: a
    whole number m of periods along b1, so the band closes."""
    b1, b2 = lattice(name)
    side = tile_side(name)
    L1 = float(np.linalg.norm(b1))
    across = abs(float(b1[0] * b2[1] - b1[1] * b2[0])) / L1
    m = max(2, int(round(nx * side / L1)))
    n = max(1, int(round(ny * side / across)))
    return m, n


def covering_cells(name, rect, pad=2):
    """The lattice cells (i, j) whose tiles can reach `rect`."""
    b1, b2 = lattice(name)
    inv = np.linalg.inv(np.array([b1, b2]).T)
    x0, y0, x1, y1 = rect
    st = np.array([(x0, y0), (x1, y0), (x0, y1), (x1, y1)]) @ inv.T
    lo = np.floor(st.min(axis=0)).astype(int) - pad
    hi = np.ceil(st.max(axis=0)).astype(int) + pad
    return [(i, j) for i in range(lo[0], hi[0] + 1)
            for j in range(lo[1], hi[1] + 1)]


def simplify_ring(P, tol=1e-9):
    """Drop repeated points and points in line with their neighbours.
    They add nothing flat, and long runs of them upset the polygon
    triangulation of a non-convex tile."""
    P = np.asarray(P, float)
    D = [P[0]]
    for p in P[1:]:
        if np.linalg.norm(p - D[-1]) > tol:
            D.append(p)
    while len(D) > 1 and np.linalg.norm(D[0] - D[-1]) <= tol:
        D.pop()
    keep = []
    n = len(D)
    for i in range(n):
        a, b, c = D[i - 1], D[i], D[(i + 1) % n]
        u, v = b - a, c - b
        if (abs(u[0] * v[1] - u[1] * v[0]) < tol * np.linalg.norm(u)
                * np.linalg.norm(v) and np.dot(u, v) > 0):
            continue
        keep.append(b)
    return np.array(keep) if len(keep) >= 3 else P


def lattice(name):
    _l, _n, b1, b2, _c, _p = iso._DEFS[name]()
    return np.asarray(b1, float), np.asarray(b2, float)


def parquet_polys(name, nx, ny, evo, ramp='LINEAR', steps=6,
                  surface='PLANE', coloring=None, trim=True):
    """(polys, types, times, surf): the tile outlines in the plane and
    the surface to lay them on (None for the plane)."""
    b1, b2 = lattice(name)
    if surface == 'BAND':
        m, n = band_cells(name, nx, ny)
        length = float(np.linalg.norm(b1)) * m
        timer = BandRamp(b1, length, (0.0, 0.0), ramp, steps)
        polys, types, times = build_parquet(name, m, n, timer, evo,
                                            coloring)
        surf = BandSurface(b1, length)
    else:
        surf = None
        if trim:
            rect = strip_rect(name, nx, ny)
            timer = StripRamp(rect[0], rect[2], ramp, steps)
            polys, types, times = build_parquet(
                name, nx, ny, timer, evo, coloring,
                cells=covering_cells(name, rect))
            keep = []
            for p, ty, tm in zip(polys, types, times):
                p = np.asarray(p, float)
                lo, hi = p.min(axis=0), p.max(axis=0)
                if (hi[0] <= rect[0] or lo[0] >= rect[2]
                        or hi[1] <= rect[1] or lo[1] >= rect[3]):
                    continue
                q = tg._clip_rect(p, rect)
                if len(q) >= 3 and abs(_signed_area(q)) > 1e-9:
                    keep.append((q, ty, tm))
            polys = [k[0] for k in keep]
            types = [k[1] for k in keep]
            times = [k[2] for k in keep]
        else:
            allv = np.vstack(straight_patch(name, nx, ny))
            timer = StripRamp(allv[:, 0].min(), allv[:, 0].max(), ramp,
                              steps)
            polys, types, times = build_parquet(name, nx, ny, timer, evo,
                                                coloring)
    if surf is None:
        polys = [simplify_ring(p) for p in polys]
    return polys, types, times, surf


def parquet_cells(name, nx, ny, evo, ramp='LINEAR', steps=6,
                  surface='PLANE', color_by='TYPE', coloring=None,
                  stages=4, margin=0.0, height=0.0, trim=True):
    """Cells (verts, faces, mats) ready for `emit`."""
    polys, types, times, surf = parquet_polys(
        name, nx, ny, evo, ramp, steps, surface, coloring, trim)
    if color_by == 'STAGE':
        n = max(2, int(stages))
        types = [min(int(tm * n), n - 1) for tm in times]
        mode = 'TYPE'
    else:
        mode = color_by
    cells = tg.cells_from_polys(lambda a, b: (polys, types), nx, ny,
                                mode, margin, height, False)
    if surf is not None:
        cells = pc.warp_cells(cells, surf)
    return cells


def parquet_lines(name, nx, ny, evo, ramp='LINEAR', steps=6,
                  surface='PLANE', trim=True, span=2.0):
    """Every tile outline as a closed (N, 3) polyline, centred and
    scaled to `span` -- the line-drawing form of Huff's originals."""
    polys, _ty, _tm, surf = parquet_polys(name, nx, ny, evo, ramp, steps,
                                          surface, None, trim)
    rings = []
    for p in polys:
        p = np.asarray(p, float)
        if surf is None:
            rings.append(np.column_stack([p, np.zeros(len(p))]))
        else:
            rings.append(surf.at(p)[0])
    allp = np.vstack(rings)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    c = 0.5 * (lo + hi)
    k = span / max(float((hi - lo).max()), 1e-9)
    return [(r - c) * k for r in rings]


# --------------------------------------------------------------------
# Blender operator
# --------------------------------------------------------------------

try:
    import bpy
    from bpy.props import (IntProperty, FloatProperty, EnumProperty,
                           BoolProperty)
    from bpy_extras.object_utils import AddObjectHelper
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


if _IN_BLENDER:

    class MESH_OT_parquet_deformation_add(bpy.types.Operator,
                                          AddObjectHelper):
        """Add a parquet deformation: a tiling whose tiles change shape
        along a strip"""
        bl_idname = "mesh.parquet_deformation_add"
        bl_label = "Parquet Deformation"
        bl_options = {'REGISTER', 'UNDO'}

        tiling: EnumProperty(
            name="Tiling", items=TILING_ITEMS, default='P4',
            description="The isohedral tiling whose edges evolve")
        nx: IntProperty(
            name="Length", default=18, min=2, max=120,
            description="About how many tiles long the strip is, in "
                        "the direction the tiles change. A band rounds "
                        "this to whole repeats of the tiling so it "
                        "closes")
        ny: IntProperty(
            name="Width", default=4, min=1, max=60,
            description="About how many tiles wide the strip is")
        evolution: EnumProperty(
            name="Evolution", items=EVOLUTION_ITEMS, default='WIGGLE',
            description="How each edge changes along the strip")
        start_shape: FloatProperty(
            name="Start Shape", default=0.0, min=-1.0, max=1.0,
            description="Edge bend at the start of the ramp; 0 is "
                        "straight")
        end_shape: FloatProperty(
            name="End Shape", default=0.6, min=-1.0, max=1.0,
            description="Edge bend at the end of the ramp. For the "
                        "fractal path, its height: 1 is the rule as "
                        "drawn, negative flips it")
        variation: IntProperty(
            name="Variation", default=0, min=0, max=99,
            description="0 grows one wave shape; any other value "
                        "blends into a different wave on the way")
        generations: IntProperty(
            name="Generations", default=2, min=1, max=3,
            description="Fractal path: how many generations the edges "
                        "pass through along the strip")
        ramp: EnumProperty(
            name="Ramp", items=RAMP_ITEMS, default='LINEAR',
            description="How the change is spread along the strip")
        steps: IntProperty(
            name="Steps", default=6, min=2, max=30,
            description="Number of stages for the Steps ramp")
        surface: EnumProperty(
            name="Surface", items=SURFACE_ITEMS, default='PLANE',
            description="A flat strip, or a band round a cylinder")
        color_by: EnumProperty(
            name="Color By",
            items=[('TYPE', "By Tile Type",
                    "Material per symmetry orbit in the unit cell"),
                   ('STAGE', "By Stage",
                    "Material by how far along the ramp the tile is"),
                   ('SYMMETRY', "Perfect Coloring",
                    "Colors that every symmetry of the undeformed "
                    "tiling permutes"),
                   ('UNIFORM', "Uniform", "A single material")],
            default='TYPE',
            description="How the tiles are colored")
        stages: IntProperty(
            name="Stages", default=4, min=2, max=12,
            description="Colors used by the By Stage coloring")
        colors: IntProperty(
            name="Colors", default=2, min=2, max=12,
            description="How many colors the perfect coloring uses")
        coloring: IntProperty(
            name="Coloring", default=1, min=1, max=99,
            description="Which of the tiling's perfect colorings to use")
        output: EnumProperty(
            name="Output",
            items=[('TILES', "Tiles", "Filled tiles as a mesh"),
                   ('LINES', "Lines",
                    "Every tile outline as a curve, like Huff's line "
                    "drawings")],
            default='TILES',
            description="Filled tiles, or their outlines")
        line_width: FloatProperty(
            name="Line Width", default=0.008, min=0.0005, max=0.1,
            description="Thickness of the outline curves")
        margin: FloatProperty(
            name="Margin", default=0.0, min=0.0, max=0.45,
            description="Shrink each tile toward its centroid, leaving "
                        "grout lines. Neat on convex tiles; interlocking "
                        "ones overlap their neighbours, so use Lines "
                        "output for outlines instead")
        height: FloatProperty(
            name="Relief Height", default=0.0, min=0.0, max=2.0,
            description="0 = flat mesh; > 0 extrudes each tile")
        trim: BoolProperty(
            name="Trim Boundary", default=True,
            description="Clip the strip to a clean rectangle")
        separate: BoolProperty(
            name="Separate Tiles", default=False,
            description="Output each tile as its own mesh object")

        def execute(self, context):
            evo = dict(evolution=self.evolution, start=self.start_shape,
                       end=self.end_shape, variation=self.variation,
                       generations=self.generations)
            coloring, note = None, None
            if self.color_by == 'SYMMETRY':
                coloring, count = iso.perfect_coloring(
                    self.tiling, self.colors, self.coloring - 1)
                if coloring is None:
                    self.report({'WARNING'},
                                "%s has no perfect coloring with %d "
                                "colors; colored by tile type" %
                                (iso._label(self.tiling), self.colors))
                else:
                    note = iso.coloring_label(self.tiling, coloring,
                                              self.coloring - 1, count)
            if self.output == 'LINES':
                return self._lines(context, evo)
            color_by = 'TYPE' if self.color_by == 'SYMMETRY' \
                else self.color_by
            cells = parquet_cells(
                self.tiling, self.nx, self.ny, evo, self.ramp, self.steps,
                self.surface, color_by, coloring, self.stages,
                self.margin, self.height, self.trim)
            obj = pc.emit(context, "Parquet Deformation", cells,
                          self.separate, fit=True, operator=self)
            if obj is None:
                self.report({'ERROR'}, "no tiling generated")
                return {'CANCELLED'}
            obj["math_art_pattern"] = True
            if note:
                self.report({'INFO'}, note)
            return {'FINISHED'}

        def _lines(self, context, evo):
            from bpy_extras import object_utils
            rings = parquet_lines(self.tiling, self.nx, self.ny, evo,
                                  self.ramp, self.steps, self.surface,
                                  self.trim)
            cu = bpy.data.curves.new("Parquet Deformation", 'CURVE')
            cu.dimensions = '3D'
            cu.bevel_depth = 0.5 * self.line_width
            cu.bevel_resolution = 2
            cu.fill_mode = 'FULL'
            for r in rings:
                sp = cu.splines.new('POLY')
                sp.points.add(len(r) - 1)
                co = np.column_stack([r, np.ones(len(r))]).ravel()
                sp.points.foreach_set('co', co.tolist())
                sp.use_cyclic_u = True
            obj = object_utils.object_data_add(context, cu, operator=self)
            obj["math_art_pattern"] = True
            self.report({'INFO'}, "%d tile outlines" % len(rings))
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            for p in ('tiling', 'nx', 'ny', 'evolution'):
                lay.prop(self, p)
            col = lay.column(align=True)
            if self.evolution == 'FRACTAL':
                col.prop(self, 'generations')
                col.prop(self, 'end_shape', text="Path Height")
            else:
                col.prop(self, 'start_shape')
                col.prop(self, 'end_shape')
                col.prop(self, 'variation')
            lay.prop(self, 'ramp')
            if self.ramp == 'STEPS':
                lay.prop(self, 'steps')
            lay.prop(self, 'surface')
            if self.surface == 'PLANE':
                lay.prop(self, 'trim')
            lay.prop(self, 'output')
            if self.output == 'LINES':
                lay.prop(self, 'line_width')
                lay.prop(self, 'align')
                return
            lay.prop(self, 'color_by')
            if self.color_by == 'STAGE':
                lay.prop(self, 'stages')
            elif self.color_by == 'SYMMETRY':
                lay.prop(self, 'colors')
                lay.prop(self, 'coloring')
            for p in ('margin', 'height'):
                lay.prop(self, p)
            lay.prop(self, 'separate')
            lay.prop(self, 'align')

    def _menu_func(self, context):
        self.layout.operator("mesh.parquet_deformation_add",
                             icon='MOD_UVPROJECT')

    ADD_MENU = True   # the Math Art extension menu sets this False

    def register():
        bpy.utils.register_class(MESH_OT_parquet_deformation_add)
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.append(_menu_func)

    def unregister():
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.remove(_menu_func)
        bpy.utils.unregister_class(MESH_OT_parquet_deformation_add)


# --------------------------------------------------------------------
# Self-test (pure Python)
# --------------------------------------------------------------------

def _signed_area(P):
    P = np.asarray(P, float)
    return 0.5 * float(np.dot(P[:, 0], np.roll(P[:, 1], -1))
                       - np.dot(np.roll(P[:, 0], -1), P[:, 1]))


def _key(p):
    return (round(float(p[0]), 6), round(float(p[1]), 6))


def _selftest():
    bad = []
    names = [k for k, _, _ in TILING_ITEMS]
    evos = [dict(evolution='WIGGLE', start=-0.2, end=0.5, variation=3),
            dict(evolution='FRACTAL', end=0.8, generations=2)]
    for name in names:
        # 1. a constant ramp reproduces the isohedral tiling exactly
        s = 0.35
        flat = lambda p: 1.0
        polys, _t, _tm = build_parquet(
            name, 4, 4, flat, dict(evolution='WIGGLE', start=s, end=s))
        ref, _ = iso.build_patch(name, 4, 4, s)
        if len(polys) != len(ref) or any(
                p.shape != q.shape or not np.allclose(p, q, atol=1e-9)
                for p, q in zip(polys, ref)):
            bad.append("%s constant ramp != isohedral" % name)
        allv = np.vstack(straight_patch(name, 6, 5))
        timer = StripRamp(allv[:, 0].min(), allv[:, 0].max())
        for evo in evos:
            polys, _t, _tm, edges = build_parquet(name, 6, 5, timer, evo,
                                                  with_edges=True)
            # 2. every edge belongs to one tile (boundary) or exactly two,
            #    and the two read the same curve
            seen = {}
            for tile in edges:
                for e in tile:
                    k = frozenset((_key(e[0]), _key(e[-1])))
                    seen.setdefault(k, []).append(e)
            boundary = []
            for k, es in seen.items():
                if len(es) > 2:
                    bad.append("%s %s edge in %d tiles"
                               % (name, evo['evolution'], len(es)))
                elif len(es) == 2:
                    a, b = es
                    if a.shape != b.shape or not (
                            np.allclose(a, b[::-1], atol=1e-7)
                            or np.allclose(a, b, atol=1e-7)):
                        bad.append("%s %s shared edge differs"
                                   % (name, evo['evolution']))
                        break
                else:
                    boundary.append(es[0])
            # 3. areas: the tiles sum to the straight patch plus exactly
            #    what the boundary edges bulge out -- interior bulges
            #    cancel pairwise
            straight = straight_patch(name, 6, 5)
            sign = [np.sign(_signed_area(p)) for p in straight]
            got = sum(sg * _signed_area(p) for sg, p in zip(sign, polys))
            want = sum(abs(_signed_area(p)) for p in straight)
            bnd = {}
            for ti, tile in enumerate(edges):
                for e in tile:
                    k = frozenset((_key(e[0]), _key(e[-1])))
                    if len(seen[k]) == 1:
                        want += sign[ti] * _signed_area(e)
            if abs(got - want) > 1e-7 * max(1.0, want):
                bad.append("%s %s area %.9f != %.9f"
                           % (name, evo['evolution'], got, want))
        # 4. no gaps or overlaps in the interior
        polys, _t, _tm = build_parquet(name, 6, 6, timer, evos[0])
        d = iso._defects(polys, n=24, half=1.2)
        if d:
            bad.append("%s %d coverage defects" % (name, d))
    # a trimmed strip covers its rectangle exactly, skew lattices too
    for name in ('P2', 'P6', 'P31M'):
        cells = parquet_cells(name, 8, 3, evos[0], margin=0.0)
        area = sum(abs(_signed_area(np.asarray(cv)[:, :2]))
                   for cv, _f, _m in cells)
        x0, y0, x1, y1 = strip_rect(name, 8, 3)
        if abs(area - (x1 - x0) * (y1 - y0)) > 1e-6 * area:
            bad.append("%s trimmed strip area %.6f != %.6f"
                       % (name, area, (x1 - x0) * (y1 - y0)))
    # line output: one closed outline per tile, inside the 2 m cube
    for surface in ('PLANE', 'BAND'):
        rings = parquet_lines('P4', 10, 3, evos[1], surface=surface)
        ext = np.abs(np.vstack(rings)).max()
        if not rings or ext > 1.0 + 1e-9:
            bad.append("%s lines extent %.3f" % (surface, ext))
    # the fractal rule at t = 1 with one generation is Kaplan's path
    P = fractal_profile(1.0, 1)
    if not np.allclose(P, FRACTAL_RULE):
        bad.append("fractal rule")
    if len(fractal_generation(2)) != 65:
        bad.append("generation 2 length")
    # the band ramp is periodic and the band surface isometric
    br = BandRamp((1.0, 0.0), 10.0, (0.0, 0.0))
    if abs(br((0.3, 0.0)) - br((10.3, 0.0))) > 1e-12:
        bad.append("band ramp not periodic")
    bs = BandSurface((1.0, 0.0), 10.0)
    p0, _ = bs.at([(0.0, 0.0), (10.0, 0.0)])
    if not np.allclose(p0[0], p0[1]):
        bad.append("band does not close")
    p1, _ = bs.at([(0.0, 0.0), (1e-4, 0.0)])
    if abs(np.linalg.norm(p1[1] - p1[0]) - 1e-4) > 1e-9:
        bad.append("band not isometric")
    print("parquet: %d tilings x 2 evolutions; constant ramp = isohedral, "
          "edges shared by two tiles, areas balance" % len(names))
    print("RESULT:", "OK" if not bad else "BAD %s" % bad)
    assert not bad
