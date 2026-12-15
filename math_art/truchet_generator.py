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
# merge that threads a whole field onto one closed path.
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

from math import pi, sin

import numpy as np

try:
    from .patterns.truchet import (TILESET_ITEMS, KAPPA, Truchet,
                                   conformal_ratio, cube_sphere, homology,
                                   mean_edge, plane_complex, torus_complex,
                                   Complex)
    from .patterns.ribbon import miter_ribbon, band_ribbon_faces
    from .tiling_generator import TILING_ITEMS, substrate_faces
except ImportError:                       # flat import outside the package
    from patterns.truchet import (TILESET_ITEMS, KAPPA, Truchet,
                                  conformal_ratio, cube_sphere, homology,
                                  mean_edge, plane_complex, torus_complex,
                                  Complex)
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
]


def build_complex(surface, tiling, size, torus_cells, tube_ratio,
                  conformal, sphere_grid, spherify):
    """The face complex for a surface choice (not the active object)."""
    if surface == 'PLANE':
        return plane_complex(substrate_faces(tiling, size, size))
    if surface == 'TORUS':
        R = 1.0 / (1.0 + tube_ratio)
        r = tube_ratio * R
        n = max(torus_cells, 3)
        m = max(1, int(round(n * conformal_ratio(R, r))))
        return torus_complex(R, r, m, n, conformal=conformal)
    if surface == 'SPHERE':
        return cube_sphere(sphere_grid, 1.0, spherify)
    raise ValueError(surface)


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
            loc = tr.curve(fi, (a, b), samples, style, curvature)
            fr = tr.frames[fi]
            P = fr.to3d(loc)
            h = np.full(len(loc), lift)
            if bridge and over.get((fi, tuple(sorted((a, b))))):
                h = h + bridge * np.sin(np.linspace(0, pi, len(loc)))
            if np.any(h):
                P = P + h[:, None] * fr.normal(loc)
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
    for fi, bit, poly in tr.regions(samples, style, curvature):
        c = (colour[fi] ^ bit) if ok else 0
        if flat:
            top = base + (relief if c else 0.0)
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
                    "Plane: flat inlaid bands of constant width")],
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
                                 self.spherify)

        def execute(self, context):
            try:
                cx = self._complex(context)
                k = even_points(cx, self.points)
                tr = Truchet(cx, k, self.tile_set)
                tr.assemble(self.assembly, self.seed, self.word_a,
                            self.word_b, self.bias)
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            notes = []
            if k != self.points:
                notes.append(f"{k} points per edge (odd faces need an "
                             f"even count)")
            if tr.fallback:
                notes.append("odd faces use every non-crossing tile")
            flat = self.surface == 'PLANE'
            L = mean_edge(cx)
            width = self.width * L
            crossing = self.tile_set == 'CROSSING'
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
                lift = 0.0
                if self.output == 'BOTH' and not band:
                    lift = 0.5 * width
                bridge = width * 1.2 if crossing else 0.0
                lines = strand_polylines(tr, self.samples, self.arc_style,
                                         self.curvature, lift, bridge)
                if flat and not band:
                    for P, _c, _s in lines:
                        P[:, 2] += top
                obj = (self._bands(context, lines, width, L, top) if band
                       else self._tubes(context, cx, tr, lines, width))
                if region_obj is not None:
                    obj.parent = region_obj
                made.append(obj)

            cursor = context.scene.cursor.location
            if self.surface != 'ACTIVE_OBJECT':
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
                             "stay open; on a torus or sphere the field "
                             "closes into one loop")
            if notes:
                msg += "; " + "; ".join(notes)
            self.report({'INFO'}, msg)
            return {'FINISHED'}

        def _tubes(self, context, cx, tr, lines, width):
            cu = bpy.data.curves.new("Truchet Strands", 'CURVE')
            cu.dimensions = '3D'
            cu.bevel_depth = 0.5 * width
            cu.bevel_resolution = 3
            cu.use_fill_caps = True
            idx = [0] * len(lines)
            if self.color_by == 'LOOP':
                idx = list(range(len(lines)))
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
            lay.prop(self, 'surface')
            s = self.surface
            col = lay.column(align=True)
            if s == 'PLANE':
                col.prop(self, 'tiling')
                col.prop(self, 'size')
            elif s == 'TORUS':
                col.prop(self, 'torus_cells')
                col.prop(self, 'tube_ratio')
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
            col = lay.column(align=True)
            col.prop(self, 'arc_style')
            if self.arc_style == 'BEZIER':
                col.prop(self, 'curvature')
            col.prop(self, 'samples')
            lay.prop(self, 'output')
            if self.output != 'STRANDS' and s == 'PLANE':
                col = lay.column(align=True)
                col.prop(self, 'relief')
                col.prop(self, 'base')
            if self.output != 'DUOTONE':
                col = lay.column(align=True)
                if s == 'PLANE':
                    col.prop(self, 'strand_style')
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
    tri = _triangulate(np.array([(0, 0), (2, 0), (2, 2), (1, 0.5),
                                 (0, 2)], float))
    if len(tri) != 3:
        raise AssertionError("ear clipping of a concave pentagon")
    print(f"truchet_generator: {built} tiling x tile-set builds, torus "
          f"and sphere skins, bridges, bands ({time.time() - t0:.1f} s)")
    print("RESULT: OK")
