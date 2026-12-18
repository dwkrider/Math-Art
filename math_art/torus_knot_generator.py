
# Torus Knot generator for Blender: the (p, q) torus knots and
# links as rope curves, with the same output styles as the Prime
# Knots generator (bezier / poly / NURBS curve or swept tube
# mesh).
#
# The curve winds p times around the torus axis while looping q
# times through the hole, on a torus of configurable major/minor
# radius.  When gcd(p, q) = d > 1 the result is a torus LINK of d
# components (e.g. (2,2) is the Hopf link, (2,4) Solomon's link,
# (3,3) three fibres of the Hopf fibration), emitted as d splines
# (or merged tube meshes) with optional per-component coloring.
# Optionally the carrier torus itself is added as a transparent
# mesh, parented to the knot, to show the surface it winds on.
#
# References:
# - Torus knots and links T(p,q): a classical construction of knot
#   theory (see e.g. Dale Rolfsen, "Knots and Links", 1976).
# - The Hopf fibration of S^3, whose fibres are (1,1) torus circles:
#   Heinz Hopf, "Ueber die Abbildungen der dreidimensionalen Sphaere
#   auf die Kugelflaeche", Math. Ann. 104, 1931.

bl_info = {
    "name": "Torus Knots & Links",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Curve > Torus Knot",
    "description": "(p, q) torus knots and links as curves or "
                   "tube meshes",
    "category": "Add Curve",
}

import math
from math import gcd, pi

try:
    from .knots import torus_link_components as _shared_torus_link
except ImportError:
    from knots import torus_link_components as _shared_torus_link

try:
    import bpy
    from bpy.props import (IntProperty, FloatProperty, EnumProperty,
                           BoolProperty)
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


# The (p, q) torus link curve is shared with link_generator; both had
# their own copy of the same construction.  It lives in `knots.curves`
# now.  This generator's radii (major 0.7, minor 0.3) differ from the
# link generator's, so they are passed explicitly rather than baked in.

def torus_link_components(p, q, samples, major=0.7, minor=0.3):
    """List of closed polylines, one per link component -- see
    `knots.curves.torus_link_components`."""
    return _shared_torus_link(p, q, samples, R=major, r=minor)


def torus_mesh(major=0.7, minor=0.3, n_major=96, n_minor=32):
    """Vertices and quad faces of the torus the knot lies on: axis z,
    centre-line radius `major`, tube radius `minor` -- the same
    surface `torus_link_components` samples."""
    verts = []
    for i in range(n_major):
        u = 2.0 * pi * i / n_major
        cu, su = math.cos(u), math.sin(u)
        for j in range(n_minor):
            v = 2.0 * pi * j / n_minor
            rho = major + minor * math.cos(v)
            verts.append((rho * cu, rho * su, minor * math.sin(v)))
    faces = []
    for i in range(n_major):
        i1 = (i + 1) % n_major
        for j in range(n_minor):
            j1 = (j + 1) % n_minor
            faces.append((i * n_minor + j, i1 * n_minor + j,
                          i1 * n_minor + j1, i * n_minor + j1))
    return verts, faces


if _IN_BLENDER:

    class CURVE_OT_torus_knot_add(bpy.types.Operator):
        """Add a (p, q) torus knot -- or, when gcd(p, q) > 1, a
        torus link of gcd(p, q) components -- as a curve or tube
        mesh"""
        bl_idname = "curve.torus_knot_add"
        bl_label = "Torus Knot"
        bl_options = {'REGISTER', 'UNDO'}

        p: IntProperty(
            name="p", default=2, min=1, max=16,
            description="Windings around the torus axis")
        q: IntProperty(
            name="q", default=3, min=1, max=16,
            description="Loops through the torus hole; "
                        "gcd(p, q) > 1 gives a link with that "
                        "many components")
        major_radius: FloatProperty(
            name="Major Radius", default=0.7, min=0.05, max=10.0,
            description="Torus centre-line radius")
        minor_radius: FloatProperty(
            name="Minor Radius", default=0.3, min=0.01, max=10.0,
            description="Torus tube radius the knot lies on")
        samples: IntProperty(
            name="Samples", default=192, min=24, max=2048,
            description="Points per component")
        output: EnumProperty(
            name="Output",
            description="Curve type, or a swept tube mesh, to create",
            items=[('BEZIER', "Bezier Curve", "auto-smoothed"),
                   ('POLY', "Poly Curve", ""),
                   ('NURBS', "NURBS Curve", ""),
                   ('MESH', "Mesh Tube", "swept tube mesh")],
            default='BEZIER')
        radius: FloatProperty(
            name="Tube Radius", default=0.08, min=0.0, max=1.0,
            step=1, precision=3,
            description="Curve bevel depth / tube radius")
        resolution: IntProperty(name="Bevel Resolution", default=6,
                                min=1, max=16,
                                description="Roundness of the tube "
                                            "cross-section")
        tube_sides: IntProperty(name="Tube Sides", default=12,
                                min=3, max=32,
                                description="Number of sides around the "
                                            "mesh-tube cross-section")
        color_components: BoolProperty(
            name="Color Components", default=True,
            description="One material with a distinct color per "
                        "link component (links only)")
        scale: FloatProperty(name="Scale", default=1.0, min=0.01,
                             max=100.0,
                             description="Overall size of the result")
        show_torus: BoolProperty(
            name="Show Torus", default=False,
            description="Also add the torus the knot winds around, "
                        "as a transparent mesh parented to the knot")
        torus_opacity: FloatProperty(
            name="Torus Opacity", default=0.2, min=0.0, max=1.0,
            subtype='FACTOR',
            description="Opacity of the torus surface: 0 is fully "
                        "clear, 1 fully opaque")

        def execute(self, context):
            import numpy as np
            comps = torus_link_components(
                self.p, self.q, self.samples,
                self.major_radius, self.minor_radius)
            comps = [np.asarray(c) * self.scale for c in comps]
            d = len(comps)
            name = (f"Torus Knot ({self.p},{self.q})" if d == 1
                    else f"Torus Link ({self.p},{self.q})")
            color = self.color_components and d > 1
            if self.output == 'MESH':
                try:
                    from .knots import closed_tube as tube
                except ImportError:
                    from knots import closed_tube as tube
                verts = []
                faces = []
                midx = []
                for k, P in enumerate(comps):
                    v, f = tube(P, self.radius, self.tube_sides)
                    base = len(verts)
                    verts.extend(v)
                    faces.extend([[base + i for i in face]
                                  for face in f])
                    midx.extend([k] * len(f))
                me = bpy.data.meshes.new(name)
                me.from_pydata(verts, [], faces)
                me.validate(clean_customdata=True)
                me.polygons.foreach_set(
                    'use_smooth', [True] * len(me.polygons))
                if color and len(me.polygons) == len(midx):
                    me.polygons.foreach_set('material_index', midx)
                me.update()
                obj = bpy.data.objects.new(name, me)
            else:
                cu = bpy.data.curves.new(name, 'CURVE')
                cu.dimensions = '3D'
                for P in comps:
                    if self.output == 'BEZIER':
                        sp = cu.splines.new('BEZIER')
                        sp.bezier_points.add(len(P) - 1)
                        for i, pnt in enumerate(P):
                            bp = sp.bezier_points[i]
                            bp.co = pnt
                            bp.handle_left_type = 'AUTO'
                            bp.handle_right_type = 'AUTO'
                    else:
                        sp = cu.splines.new(self.output)
                        sp.points.add(len(P) - 1)
                        for i, pnt in enumerate(P):
                            sp.points[i].co = (pnt[0], pnt[1],
                                               pnt[2], 1.0)
                        if self.output == 'NURBS':
                            sp.order_u = 4
                    sp.use_cyclic_u = True
                cu.bevel_depth = self.radius
                cu.bevel_resolution = self.resolution
                obj = bpy.data.objects.new(name, cu)
            if color:
                import colorsys
                for k in range(d):
                    rgb = colorsys.hsv_to_rgb(k / d, 0.72, 0.9)
                    mat = bpy.data.materials.new(
                        f"{name} C{k + 1}")
                    mat.diffuse_color = (*rgb, 1.0)
                    mat.use_nodes = True
                    node = mat.node_tree.nodes.get(
                        "Principled BSDF")
                    if node:
                        node.inputs["Base Color"].default_value \
                            = (*rgb, 1.0)
                    obj.data.materials.append(mat)
                if self.output != 'MESH':
                    # spline.material_index is clamped to the
                    # material count at assignment time, so set it
                    # only now that the materials exist
                    for k, sp in enumerate(obj.data.splines):
                        sp.material_index = k
            context.collection.objects.link(obj)
            obj.location = context.scene.cursor.location
            for o in context.selected_objects:
                o.select_set(False)
            if self.show_torus:
                self._add_torus(context, obj, name)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            self.report({'INFO'},
                        f"{name}: {d} component(s), "
                        f"{self.samples} samples each")
            return {'FINISHED'}

        def _add_torus(self, context, parent, name):
            """Add the carrier torus as a transparent, non-selectable
            child of the knot object, so it moves with the knot."""
            n_major = max(48, min(256, self.samples // 2))
            verts, faces = torus_mesh(
                self.major_radius * self.scale,
                self.minor_radius * self.scale,
                n_major=n_major, n_minor=32)
            me = bpy.data.meshes.new(f"{name} Torus")
            me.from_pydata(verts, [], faces)
            me.polygons.foreach_set(
                'use_smooth', [True] * len(me.polygons))
            me.update()
            alpha = self.torus_opacity
            mat = bpy.data.materials.new(f"{name} Torus")
            # diffuse_color drives Solid-mode shading, including its alpha
            mat.diffuse_color = (0.75, 0.82, 0.9, alpha)
            mat.use_nodes = True
            node = mat.node_tree.nodes.get("Principled BSDF")
            if node:
                node.inputs["Base Color"].default_value = (
                    0.75, 0.82, 0.9, 1.0)
                if "Alpha" in node.inputs:
                    node.inputs["Alpha"].default_value = alpha
            if hasattr(mat, 'surface_render_method'):
                mat.surface_render_method = 'BLENDED'
            elif hasattr(mat, 'blend_method'):
                mat.blend_method = 'BLEND'
            if hasattr(mat, 'use_backface_culling'):
                mat.use_backface_culling = False
            me.materials.append(mat)
            tor = bpy.data.objects.new(f"{name} Torus", me)
            context.collection.objects.link(tor)
            tor.parent = parent
            tor.hide_select = True   # clicks go to the knot, not the torus
            return tor

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            for k in ('p', 'q', 'major_radius', 'minor_radius',
                      'samples', 'output', 'radius'):
                lay.prop(self, k)
            if self.output == 'MESH':
                lay.prop(self, 'tube_sides')
            elif self.radius > 0:
                lay.prop(self, 'resolution')
            if gcd(self.p, self.q) > 1:
                lay.prop(self, 'color_components')
            lay.prop(self, 'scale')
            lay.prop(self, 'show_torus')
            if self.show_torus:
                lay.prop(self, 'torus_opacity')

    def _menu_func(self, context):
        self.layout.operator("curve.torus_knot_add",
                             icon='FORCE_VORTEX')

    ADD_MENU = True   # the Math Art extension menu sets this False

    def register():
        bpy.utils.register_class(CURVE_OT_torus_knot_add)
        if ADD_MENU:
            bpy.types.VIEW3D_MT_curve_add.append(_menu_func)

    def unregister():
        if ADD_MENU:
            bpy.types.VIEW3D_MT_curve_add.remove(_menu_func)
        bpy.utils.unregister_class(CURVE_OT_torus_knot_add)


def _selftest():
    import numpy as np
    ok_all = True
    for p, q in ((2, 3), (3, 5), (2, 2), (2, 4), (3, 3),
                 (4, 6)):
        comps = torus_link_components(p, q, 200)
        d = gcd(p, q)
        # every point on the torus (R=0.7, r=0.3)
        dev = max(
            abs(np.hypot(np.hypot(P[:, 0], P[:, 1]) - 0.7,
                         P[:, 2]) - 0.3).max()
            for P in comps)
        # components pairwise disjoint
        mind = min(
            np.linalg.norm(A[:, None, :] - B[None, :, :],
                           axis=-1).min()
            for i, A in enumerate(comps)
            for B in comps[i + 1:]) if d > 1 else 1.0
        ok = len(comps) == d and dev < 1e-12 and mind > 1e-3
        ok_all = ok_all and ok
        print(f"({p},{q}): components={len(comps)} (want {d}) "
              f"on-torus dev={dev:.1e} min-sep={mind:.3f} "
              f"{'OK' if ok else 'BAD'}")
    # carrier torus mesh: every vertex on the same torus, closed quads
    verts, faces = torus_mesh(0.7, 0.3, 40, 16)
    V = np.asarray(verts)
    tdev = abs(np.hypot(np.hypot(V[:, 0], V[:, 1]) - 0.7,
                        V[:, 2]) - 0.3).max()
    edges = {}
    for fc in faces:
        for a, b in zip(fc, fc[1:] + fc[:1]):
            k = (min(a, b), max(a, b))
            edges[k] = edges.get(k, 0) + 1
    closed = all(c == 2 for c in edges.values())
    euler = len(V) - len(edges) + len(faces)
    ok = (len(V) == 640 and len(faces) == 640 and tdev < 1e-12
          and closed and euler == 0)
    ok_all = ok_all and ok
    print(f"torus mesh: verts={len(V)} faces={len(faces)} "
          f"dev={tdev:.1e} closed={closed} chi={euler} "
          f"{'OK' if ok else 'BAD'}")
    assert ok_all
    print("torus knot standalone tests passed")
