# Voronoi Openwork operator for Blender: perforate the active
# mesh with organic Voronoi-cell holes -- inspired by Primoz
# Gabrijelcic's "voronoizer" (github.com/gabr42/voronoizer),
# reworked as an in-Blender operator that runs on arbitrary
# surfaces, including open ones (minimal surfaces, TPMS patches).
#
# Construction (boolean-free):
#   1. triangulate + subdivide the source surface;
#   2. farthest-point sample N seed vertices using GRAPH-GEODESIC
#      distances (Dijkstra over the edge graph) -- crucial for
#      minimal surfaces, where two sheets can be close in space
#      but far apart on the surface;
#   3. label every vertex with its nearest seed (multi-source
#      Dijkstra), giving a geodesic Voronoi tessellation;
#   4. build the distance field to the nearest CELL BOUNDARY and
#      keep only the material within strut-half-width of it,
#      clipping triangles at the interpolated iso-contour (the
#      same field-clipping used by the stereographic shells), so
#      the hole rims are smooth;
#   5. a live Solidify modifier gives the shell its thickness.
#
# The mesh's own boundary (if open) can be kept as a solid frame.
#
# Halftone: an image laid over the surface -- projected straight
# down, from the front or the side, or through the mesh's own UV
# map -- sets each cell's strut width from the image's darkness
# averaged over the cell, so dark areas keep thick struts and
# small holes (or none) and light areas open up: the perforated
# panel draws the picture, as Kaufman's laser-cut hat tiles do
# with tile size.  It shares its image handling with the tiling
# halftone (patterns/halftone.py).
#
# References:
#   - Voronoi diagram: Georgy F. Voronoi (1908); the equivalent
#     Dirichlet tessellation, Lejeune Dirichlet (1850); the dual
#     Delaunay triangulation, Boris N. Delaunay (1934).
#   - E. W. Dijkstra, "A Note on Two Problems in Connexion with
#     Graphs", Numerische Mathematik 1 (1959) -- the shortest-path
#     algorithm used here for the graph-geodesic distances.
#   - Primoz Gabrijelcic, "voronoizer"
#     (https://github.com/gabr42/voronoizer) -- the Voronoi-
#     perforation idea this operator reworks.
#   - Izzy Snyder, "Rendering Grayscale Images with Square and
#     Hexagonal Generalized Truchet Tiles", Bridges 2024, 467-470
#     -- greyscale images rendered by tiles.
#   - Kaufman, "Aperiodic Craig", JMM 2027 Art Exhibition -- tiles
#     sized by an image's brightness and laser cut.

bl_info = {
    "name": "Voronoi Openwork",
    "author": "Math Art project (after gabr42/voronoizer)",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Mesh > Styles > Voronoi Openwork",
    "description": "Perforate the active mesh with geodesic "
                   "Voronoi holes",
    "category": "Object",
}

import heapq
import random

import numpy as np

try:
    from .patterns import halftone as ht
except ImportError:                       # flat import outside the package
    from patterns import halftone as ht

try:
    import bpy
    import bmesh
    from bpy.props import (IntProperty, FloatProperty,
                           BoolProperty, EnumProperty, StringProperty)
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


HALFTONE_ITEMS = [
    ('NONE', "None", "Every strut the same width"),
    ('IMAGE', "Image File",
     "Set each cell's strut width from an image laid over the surface"),
    ('RADIAL', "Radial Fade",
     "A built-in image: dark in the middle, fading out to the edge"),
    ('LINEAR', "Linear Fade",
     "A built-in image: dark on the left, fading to light on the right"),
]

PROJECTION_ITEMS = [
    ('TOP', "From Above", "The image seen straight down the Z axis"),
    ('FRONT', "From the Front", "The image seen along the Y axis"),
    ('SIDE', "From the Side", "The image seen along the X axis"),
    ('UV', "UV Map", "The image placed by the mesh's active UV map"),
]


def _dijkstra(adj, sources):
    """Multi-source Dijkstra over adjacency lists
    {v: [(u, w), ...]}; sources is {vertex: start_dist} or an
    iterable (start 0).  Returns (dist, label) with label[v] the
    source that reached v first."""
    if not isinstance(sources, dict):
        sources = {s: 0.0 for s in sources}
    dist = {}
    label = {}
    heap = []
    for s, d0 in sources.items():
        heapq.heappush(heap, (d0, s, s))
    while heap:
        d, v, src = heapq.heappop(heap)
        if v in dist:
            continue
        dist[v] = d
        label[v] = src
        for u, w in adj[v]:
            if u not in dist:
                heapq.heappush(heap, (d + w, u, src))
    return dist, label


def farthest_point_sample(adj, verts, n, rng):
    """n seed vertices spread by farthest-point sampling with
    graph-geodesic distances."""
    seeds = [rng.choice(verts)]
    dist, _ = _dijkstra(adj, seeds)
    for _ in range(n - 1):
        far = max(verts, key=lambda v: dist.get(v, 0.0))
        seeds.append(far)
        d2, _ = _dijkstra(adj, [far])
        for v in verts:
            dv = d2.get(v, 0.0)
            if dv < dist.get(v, 0.0):
                dist[v] = dv
    return seeds


def project_points(co, projection):
    """2-D image-plane coordinates of 3-D points for a projection."""
    P = np.asarray(co, float)
    return {'TOP': P[:, [0, 1]], 'FRONT': P[:, [0, 2]],
            'SIDE': P[:, [1, 2]]}[projection]


def vertex_ink(picture, co=None, uv=None, projection='TOP', gamma=1.0,
               invert=False):
    """The halftone's ink (0 white .. 1 black) at every vertex: from its
    UV coordinates, or from its projected position with the picture
    fitted to cover the surface's silhouette, centred."""
    if projection == 'UV':
        if uv is None:
            raise ValueError("the mesh has no UV map")
        uv = np.asarray(uv, float)
        return ht.ink(picture, uv[:, 0], uv[:, 1], gamma, invert)
    xy = project_points(co, projection)
    u, v = ht.fit_uv(xy, xy, picture.aspect)
    return ht.ink(picture, u, v, gamma, invert)


def perforate(co, faces, holes=40, strut=0.35, keep_frame=True,
              rand_seed=1, ink=None, thin=0.2, thick=0.9):
    """Cut geodesic Voronoi holes into a triangulated surface.

    co: [(x, y, z)]; faces: [[a, b, c]].  Without `ink` every strut
    has half-width `strut` times the mean cell radius; with `ink` (one
    value per vertex in [0, 1]) each cell's half-width runs from `thin`
    (ink 0) to `thick` (ink 1) times that radius, from the ink averaged
    over the cell, while the boundary frame keeps `strut`, so a cut
    panel holds together however light the picture is.  Returns (verts, faces, cells, strut_of_cell) with
    strut_of_cell {seed vertex: half-width fraction}."""
    co = [tuple(map(float, p)) for p in co]
    adj = {i: [] for i in range(len(co))}
    count = {}
    for f in faces:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            key = (a, b) if a < b else (b, a)
            count[key] = count.get(key, 0) + 1
    for a, b in count:
        w = sum((p - q) ** 2 for p, q in zip(co[a], co[b])) ** 0.5
        adj[a].append((b, w))
        adj[b].append((a, w))
    verts = [v for v in adj if adj[v]]
    if len(verts) < 4:
        raise ValueError("mesh has no usable faces")

    rng = random.Random(rand_seed)
    n = min(holes, max(2, len(verts) // 8))
    seeds = farthest_point_sample(adj, verts, n, rng)
    dist_seed, label = _dijkstra(adj, seeds)

    # boundary of the tessellation: edge midpoints whose ends belong
    # to different cells (start half an edge in); optionally the
    # mesh's own open boundary
    sources, rim = {}, {}
    for (a, b), c in count.items():
        if label.get(a) != label.get(b):
            w = sum((p - q) ** 2 for p, q in zip(co[a], co[b])) ** 0.5
            sources[a] = min(sources.get(a, 1e30), w / 2)
            sources[b] = min(sources.get(b, 1e30), w / 2)
        elif keep_frame and c == 1:
            rim[a] = 0.0
            rim[b] = 0.0
    if not sources and not rim:
        raise ValueError("no cell boundaries found")
    dist_b, _ = _dijkstra(adj, sources) if sources else ({}, None)
    dist_f, _ = _dijkstra(adj, rim) if rim else ({}, None)

    mean_rad = sum(dist_seed.values()) / max(1, len(dist_seed))
    frac = {s: strut for s in seeds}
    if ink is not None:
        ink = np.asarray(ink, float)
        tot, num = {}, {}
        for v in verts:
            s = label.get(v)
            tot[s] = tot.get(s, 0.0) + ink[v]
            num[s] = num.get(s, 0) + 1
        frac = {s: thin + (thick - thin) * tot.get(s, 0.0)
                / max(num.get(s, 1), 1) for s in seeds}

    # clip triangles keeping the strut side (g < 0); the graph metric
    # wiggles, so relax the field a little first for smooth hole rims
    g = {v: min(dist_b.get(v, 1e30)
                - frac.get(label.get(v), strut) * mean_rad,
                dist_f.get(v, 1e30) - strut * mean_rad)
         for v in adj}
    for _ in range(3):
        g = {v: (0.5 * g[v]
                 + 0.5 * (sum(g[u] for u, _w in adj[v]) / len(adj[v])))
             if adj[v] else g[v] for v in g}
    for v in g:
        if g[v] == 0.0:
            g[v] = 1e-12
    out_verts, out_faces = [], []
    vid, xing = {}, {}

    def corner(i):
        if i not in vid:
            vid[i] = len(out_verts)
            out_verts.append(co[i])
        return vid[i]

    def crossing(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in xing:
            t = g[a] / (g[a] - g[b])
            xing[key] = len(out_verts)
            out_verts.append(tuple(p + t * (q - p)
                                   for p, q in zip(co[a], co[b])))
        return xing[key]

    for cs in faces:
        gs = [g[c] for c in cs]
        if all(x < 0 for x in gs):
            out_faces.append([corner(c) for c in cs])
            continue
        if not any(x < 0 for x in gs):
            continue
        poly = []
        m = len(cs)
        for k in range(m):
            if gs[k] < 0:
                poly.append(corner(cs[k]))
            if (gs[k] < 0) != (gs[(k + 1) % m] < 0):
                poly.append(crossing(cs[k], cs[(k + 1) % m]))
        if len(poly) >= 3:
            out_faces.append(poly)
    return out_verts, out_faces, n, frac


if _IN_BLENDER:

    class OBJECT_OT_voronoi_openwork(bpy.types.Operator):
        """Perforate the active mesh with organic geodesic-Voronoi
        holes (after gabr42's voronoizer); works on open surfaces
        such as minimal surfaces"""
        bl_idname = "object.voronoi_openwork_add"
        bl_label = "Voronoi Openwork"
        bl_options = {'REGISTER', 'UNDO'}

        holes: IntProperty(
            name="Holes", default=40, min=2, max=400,
            description="Number of Voronoi cells (one hole each)")
        strut: FloatProperty(
            name="Strut Width", default=0.35, min=0.02, max=0.95,
            description="Strut width as a fraction of the mean "
                        "cell radius; with a halftone, the width of "
                        "the boundary frame")
        subdiv: IntProperty(
            name="Subdivisions", default=2, min=0, max=4,
            description="Refinement of the surface before "
                        "clipping (smoother hole rims)")
        thickness: FloatProperty(
            name="Thickness", default=0.03, min=0.0, max=1.0,
            description="Solidify modifier thickness (0 = raw "
                        "surface)")
        keep_frame: BoolProperty(
            name="Keep Boundary Frame", default=True,
            description="Treat the mesh's own open boundary as "
                        "strut material, keeping a solid frame "
                        "around open surfaces")
        rand_seed: IntProperty(name="Random Seed", default=1,
                               min=0,
                               description="Seed for the random seed "
                                           "placement (vary for a "
                                           "different hole layout)")
        smooth: BoolProperty(name="Smooth Shading", default=True,
                             description="Smooth-shade the perforated "
                                         "surface")
        halftone: EnumProperty(
            name="Halftone", items=HALFTONE_ITEMS, default='NONE',
            description="Set each cell's strut width from a picture "
                        "laid over the surface, so the holes draw it: "
                        "dark areas keep thick struts and small holes, "
                        "light areas open up")
        halftone_image: StringProperty(
            name="Image", subtype='FILE_PATH', default="",
            description="Picture to draw with the holes")
        halftone_projection: EnumProperty(
            name="Projection", items=PROJECTION_ITEMS, default='TOP',
            description="How the picture is laid over the surface")
        halftone_thin: FloatProperty(
            name="Thinnest Strut", default=0.2, min=0.02, max=1.0,
            description="Strut width under white, as a fraction of the "
                        "mean cell radius")
        halftone_thick: FloatProperty(
            name="Thickest Strut", default=0.9, min=0.02, max=1.2,
            description="Strut width under black, as a fraction of the "
                        "mean cell radius (near 1 the hole closes)")
        halftone_gamma: FloatProperty(
            name="Contrast", default=1.0, min=0.2, max=5.0,
            description="Response curve: above 1 spends the width range "
                        "on the dark tones, below 1 on the light tones")
        halftone_invert: BoolProperty(
            name="Invert", default=False,
            description="Thick struts in the light areas instead of the "
                        "dark ones")

        @classmethod
        def poll(cls, context):
            ob = context.active_object
            return (ob is not None and ob.type == 'MESH'
                    and context.mode == 'OBJECT')

        def _ink(self, bm, src):
            """Per-vertex ink of the halftone, or None."""
            if self.halftone == 'NONE':
                return None
            pic = (ht.load_picture(self.halftone_image)
                   if self.halftone == 'IMAGE'
                   else ht.procedural(self.halftone))
            if self.halftone_projection == 'UV':
                layer = bm.loops.layers.uv.active
                if layer is None:
                    raise ValueError("the mesh has no UV map; pick a "
                                     "projection instead")
                uv = np.zeros((len(bm.verts), 2))
                num = np.zeros(len(bm.verts))
                for f in bm.faces:
                    for lp in f.loops:
                        uv[lp.vert.index] += lp[layer].uv
                        num[lp.vert.index] += 1
                uv /= np.maximum(num, 1)[:, None]
                return vertex_ink(pic, uv=uv, projection='UV',
                                  gamma=self.halftone_gamma,
                                  invert=self.halftone_invert)
            M = np.array(src.matrix_world)
            co = np.array([v.co for v in bm.verts], float)
            co = co @ M[:3, :3].T + M[:3, 3]
            return vertex_ink(pic, co=co,
                              projection=self.halftone_projection,
                              gamma=self.halftone_gamma,
                              invert=self.halftone_invert)

        def execute(self, context):
            src = context.active_object
            deps = context.evaluated_depsgraph_get()
            bm = bmesh.new()
            bm.from_object(src.evaluated_get(deps), deps)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            for _ in range(self.subdiv):
                bmesh.ops.subdivide_edges(
                    bm, edges=bm.edges[:], cuts=1,
                    use_grid_fill=True)
                bmesh.ops.triangulate(bm, faces=bm.faces[:])
            bm.verts.ensure_lookup_table()
            bm.verts.index_update()
            try:
                ink = self._ink(bm, src)
                co = [tuple(v.co) for v in bm.verts]
                faces = [[v.index for v in f.verts] for f in bm.faces]
                out_verts, out_faces, n, frac = perforate(
                    co, faces, self.holes, self.strut, self.keep_frame,
                    self.rand_seed, ink, self.halftone_thin,
                    self.halftone_thick)
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            finally:
                bm.free()
            if not out_faces:
                self.report({'ERROR'},
                            "strut width too small: nothing left")
                return {'CANCELLED'}

            me = bpy.data.meshes.new(f"{src.name} Openwork")
            me.from_pydata(out_verts, [], out_faces)
            me.validate(clean_customdata=True)
            me.polygons.foreach_set(
                'use_smooth', [self.smooth] * len(me.polygons))
            me.update()
            obj = bpy.data.objects.new(f"{src.name} Openwork", me)
            context.collection.objects.link(obj)
            obj.matrix_world = src.matrix_world.copy()
            if self.thickness > 0:
                mod = obj.modifiers.new("Solidify", 'SOLIDIFY')
                mod.thickness = self.thickness
                mod.offset = 0.0
            for o in context.selected_objects:
                o.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            msg = f"{n} cells, V={len(me.vertices)} F={len(me.polygons)}"
            if ink is not None:
                closed = sum(1 for f in frac.values() if f >= 1.0)
                msg += (f"; struts {min(frac.values()):.2f} to "
                        f"{max(frac.values()):.2f} of the cell radius")
                if closed:
                    msg += f", {closed} hole(s) closed"
            self.report({'INFO'}, msg)
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            for k in ('holes', 'subdiv', 'thickness', 'keep_frame',
                      'rand_seed', 'smooth'):
                lay.prop(self, k)
            lay.prop(self, 'halftone')
            if self.halftone == 'NONE' or self.keep_frame:
                lay.prop(self, 'strut')
            if self.halftone == 'NONE':
                return
            col = lay.column(align=True)
            if self.halftone == 'IMAGE':
                col.prop(self, 'halftone_image')
            col.prop(self, 'halftone_projection')
            col.prop(self, 'halftone_thin')
            col.prop(self, 'halftone_thick')
            col.prop(self, 'halftone_gamma')
            col.prop(self, 'halftone_invert')

    def _menu_func(self, context):
        self.layout.operator("object.voronoi_openwork_add",
                             icon='MOD_REMESH')

    ADD_MENU = True   # the Math Art extension menu sets this False

    def register():
        bpy.utils.register_class(OBJECT_OT_voronoi_openwork)
        if ADD_MENU:
            bpy.types.VIEW3D_MT_object.append(_menu_func)

    def unregister():
        if ADD_MENU:
            bpy.types.VIEW3D_MT_object.remove(_menu_func)
        bpy.utils.unregister_class(OBJECT_OT_voronoi_openwork)


def _grid(n, size=2.0):
    """A flat n x n square sheet, triangulated: (co, faces)."""
    co = [(size * (i / n - 0.5), size * (j / n - 0.5), 0.0)
          for j in range(n + 1) for i in range(n + 1)]
    faces = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            faces += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
    return co, faces


def _area(verts, faces, keep):
    tot = 0.0
    for f in faces:
        P = np.array([verts[k] for k in f])
        if not keep(P.mean(0)):
            continue
        for k in range(1, len(P) - 1):
            tot += 0.5 * np.linalg.norm(np.cross(P[k] - P[0],
                                                 P[k + 1] - P[0]))
    return tot


def _selftest():
    # pure-python check of the graph machinery on a ring graph
    n = 12
    adj = {i: [((i + 1) % n, 1.0), ((i - 1) % n, 1.0)]
           for i in range(n)}
    rng = random.Random(1)
    seeds = farthest_point_sample(adj, list(range(n)), 3, rng)
    dist, label = _dijkstra(adj, seeds)
    assert len(set(seeds)) == 3
    assert max(dist.values()) <= n / 2
    assert set(label.values()) == set(seeds)
    # a flat sheet with uniform struts: holes everywhere, material left
    co, faces = _grid(40)
    V, F, cells, frac = perforate(co, faces, 30, 0.35, True, 1)
    whole = _area(V, F, lambda c: True)
    if not 0.2 < whole / 4.0 < 0.95 or set(frac.values()) != {0.35}:
        raise AssertionError(f"uniform openwork: {whole / 4:.2f} kept")
    # halftone, dark on the left (Linear Fade): more material is kept on
    # the left than the right, and the strut widths follow the ink
    pic = ht.procedural('LINEAR')
    ink = vertex_ink(pic, co=co, projection='TOP')
    if not (ink[0] > 0.95 and ink[40] < 0.05):
        raise AssertionError("projected ink does not run dark to light")
    V, F, cells, frac = perforate(co, faces, 30, 0.35, True, 1, ink,
                                  0.1, 0.9)
    # the frame keeps the plain strut width under the lightest tones:
    # every boundary vertex of the sheet is kept
    kept = {tuple(np.round(p, 9)) for f in F for p in (V[k] for k in f)}
    edge = [p for p in co if max(abs(p[0]), abs(p[1])) > 1 - 1e-9]
    if any(tuple(np.round(p, 9)) not in kept for p in edge):
        raise AssertionError("halftone frame broken")
    left = _area(V, F, lambda c: c[0] < -1 / 3)
    right = _area(V, F, lambda c: c[0] > 1 / 3)
    if not left > 1.3 * right:
        raise AssertionError(f"halftone openwork: left {left:.3f} vs "
                             f"right {right:.3f}")
    xs = {s: co[s][0] for s in frac}
    order = sorted(frac, key=lambda s: xs[s])
    if not frac[order[0]] > frac[order[-1]] or \
            min(frac.values()) < 0.1 - 1e-9 or max(frac.values()) > 0.9:
        raise AssertionError("strut widths do not follow the ink")
    # Invert puts the material on the right instead
    inv = vertex_ink(pic, co=co, projection='TOP', invert=True)
    V, F, _c, _f = perforate(co, faces, 30, 0.35, True, 1, inv, 0.1, 0.9)
    if not _area(V, F, lambda c: c[0] > 1 / 3) > \
            1.3 * _area(V, F, lambda c: c[0] < -1 / 3):
        raise AssertionError("inverted halftone")
    # UV placement reads the coordinates directly
    uv = np.array([[0.0, 0.5], [1.0, 0.5]])
    k = vertex_ink(pic, uv=uv, projection='UV')
    if not (k[0] > 0.99 and k[1] < 0.01):
        raise AssertionError("UV ink")
    print(f"voronoi openwork: graph tests and halftone passed "
          f"(material left {left:.2f}, right {right:.2f})")
