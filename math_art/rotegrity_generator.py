
# Rotegrity Generator for Blender
#
# Rotegrity ("nexorade") sphere models, after Antiprism's `rotegrity`:
# each edge of a spherical polyhedron becomes a curved strap on the
# sphere, turned about its midpoint by the twist angle.  Each strap ends
# exactly where it rests on its neighbour round the vertex, so the
# twist alone fixes every strap length, and the straps are layered so
# that each sits on the one it rests on instead of passing through it.
# The seed is a Platonic solid (with geodesic subdivision) or any
# Conway polyhedron.  The older free construction, with an extension
# slider and every strap on one sphere, is kept as a mode.  The
# mathematics is in `weaving/rotegrity.py`.
#
# References:
# - Adrian Rossiter, Antiprism and its `rotegrity` program
#   (https://www.antiprism.com) -- the reference implementation.
# - The term "rotegrity" was introduced by Richard (Dick) Boyt,
#   "Rotegrity" (1970); modern strap-sphere models by Dick
#   Fischbeck.
# - "Tensegrity" is Buckminster Fuller's term for the floating-
#   compression structures of Kenneth Snelson.
# - "Nexorade" / reciprocal-frame terminology after Olivier
#   Baverel et al., "Nexorades" (mutually supporting members).

bl_info = {
    "name": "Rotegrity Generator",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Mesh > Rotegrity",
    "description": "Rotegrity / nexorade strap-sphere models",
    "category": "Add Mesh",
}

try:                                  # inside the math_art package
    from .polyhedra.fit import fit_cube as _fit_cube
    from .weaving.rotegrity import (build_rotegrity, contact_report,
                                    sphere_seed, strap_layout)
except ImportError:                   # flat import (test runner)
    from polyhedra.fit import fit_cube as _fit_cube
    from weaving.rotegrity import (build_rotegrity, contact_report,
                                   sphere_seed, strap_layout)

import math

try:
    import bpy
    from bpy.props import (IntProperty, FloatProperty, EnumProperty,
                           StringProperty, BoolProperty)
    from bpy_extras.object_utils import AddObjectHelper, object_data_add
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


SEED_ITEMS = [('ICOSA', "Icosahedron", "Geodesic sphere from the "
               "icosahedron"),
              ('OCTA', "Octahedron", "Geodesic sphere from the "
               "octahedron"),
              ('TETRA', "Tetrahedron", "Geodesic sphere from the "
               "tetrahedron"),
              ('CUBE', "Cube", "Twelve straps"),
              ('DODECA', "Dodecahedron", "Thirty straps"),
              ('CONWAY', "Conway Word",
               "Any polyhedron in Conway notation, projected onto the "
               "sphere")]


if _IN_BLENDER:

    class MESH_OT_rotegrity_add(bpy.types.Operator, AddObjectHelper):
        """Add a rotegrity (nexorade) strap-sphere"""
        bl_idname = "mesh.rotegrity_add"
        bl_label = "Rotegrity"
        bl_options = {'REGISTER', 'UNDO'}

        kind: EnumProperty(
            name="Seed", items=SEED_ITEMS, default='ICOSA',
            description="Spherical polyhedron whose edges become straps")
        word: StringProperty(
            name="Conway Word", default="aD",
            description="Conway notation for the seed, e.g. aD "
                        "(icosidodecahedron), tI, sC, kD; triangular "
                        "seeds also take the geodesic frequency")
        freq: IntProperty(
            name="Geodesic Frequency", default=2, min=1, max=8,
            description="Subdivision of triangular seeds")
        mode: EnumProperty(
            name="Construction",
            items=[('EXACT', "Resting Ends",
                    "Each strap ends exactly where it rests on its "
                    "neighbour: the twist sets every strap length"),
                   ('FREE', "Free Extension",
                    "The older construction: every strap lengthened by "
                    "the Extension slider, all on one sphere")],
            default='EXACT',
            description="How the strap ends are found")
        twist: FloatProperty(
            name="Twist", default=18.0, min=-60.0, max=60.0,
            description="Rotation of each strap about its midpoint "
                        "(degrees); the sign picks the handedness")
        overhang: FloatProperty(
            name="Overhang", default=0.04, min=0.0, max=0.3,
            description="How far each strap runs on past the point "
                        "where it rests, as a fraction of its length")
        layered: BoolProperty(
            name="Layered", default=True,
            description="Stack the straps where they touch, each one "
                        "riding on the strap it rests on; off puts every "
                        "strap on one sphere, where crossing straps merge")
        extension: FloatProperty(
            name="Extension", default=0.35, min=0.0, max=1.0,
            description="Free construction: lengthening of each strap "
                        "beyond its edge")
        width: FloatProperty(name="Strap Width", default=0.06,
                             min=0.005, max=0.4,
                             description="Width of each strap")
        thickness: FloatProperty(name="Strap Thickness", default=0.025,
                                 min=0.002, max=0.2,
                                 description="Thickness of each strap")
        segments: IntProperty(name="Segments", default=24, min=4, max=96,
                              description="Lengthwise subdivisions along "
                                          "each strap")
        coloring: EnumProperty(
            name="Coloring",
            description="How straps are assigned materials",
            items=[('LENGTH', "By Strap Length",
                    "One material per strap length class -- geodesic "
                    "breakdowns give a few distinct lengths, colored "
                    "as in physical rotegrity kits (view with "
                    "Material Preview or Solid shading set to "
                    "Material color)"),
                   ('STRAP', "Per Strap",
                    "Cycle the palette strap by strap"),
                   ('NONE', "None", "No materials")],
            default='LENGTH')
        scale: FloatProperty(name="Radius", default=1.0, min=0.01,
                             max=100.0,
                             description="Overall radius of the sphere")

        _PALETTE = [(0.90, 0.36, 0.23), (0.27, 0.52, 0.79),
                    (0.95, 0.77, 0.29), (0.30, 0.69, 0.42),
                    (0.62, 0.40, 0.75), (0.25, 0.72, 0.72),
                    (0.91, 0.56, 0.71), (0.55, 0.60, 0.29),
                    (0.45, 0.45, 0.85), (0.80, 0.50, 0.30)]

        @classmethod
        def _material_for(cls, i, kind="Strap"):
            name = f"Rotegrity {kind} {i + 1}"
            mat = bpy.data.materials.get(name)
            if mat is None:
                mat = bpy.data.materials.new(name)
                rgb = cls._PALETTE[i % len(cls._PALETTE)]
                mat.diffuse_color = (*rgb, 1.0)
                mat.use_nodes = True
                bsdf = mat.node_tree.nodes.get("Principled BSDF")
                if bsdf is not None:
                    bsdf.inputs["Base Color"].default_value = (*rgb,
                                                               1.0)
                    bsdf.inputs["Roughness"].default_value = 0.45
            return mat

        def _seed(self):
            return self.word.strip() if self.kind == 'CONWAY' \
                else self.kind

        def execute(self, context):
            seed = self._seed()
            try:
                verts, faces, ne, face_strap, strap_len = build_rotegrity(
                    seed, self.freq, self.twist, self.extension,
                    self.width, self.thickness, self.segments, 1.0,
                    self.mode, self.overhang, self.layered)
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            # the strap thickness pushes the hull a little past the
            # nominal radius, so fit the bounding box rather than trust it
            verts = _fit_cube(verts, 2.0 * self.scale)
            me = bpy.data.meshes.new("Rotegrity")
            me.from_pydata(verts, [], faces)
            me.validate(clean_customdata=True)
            me.polygons.foreach_set('use_smooth',
                                    [True] * len(me.polygons))
            classes = sorted(set(round(l, 6) for l in strap_len))
            if len(me.polygons) == len(face_strap):
                strap_cls = [classes.index(round(l, 6))
                             for l in strap_len]
                attr = me.attributes.new("strap_index", 'INT', 'FACE')
                attr.data.foreach_set('value', face_strap)
                attr = me.attributes.new("length_class", 'INT',
                                         'FACE')
                attr.data.foreach_set(
                    'value', [strap_cls[s] for s in face_strap])
                if self.coloring == 'LENGTH':
                    for i in range(len(classes)):
                        me.materials.append(
                            self._material_for(i, "Length"))
                    me.polygons.foreach_set(
                        'material_index',
                        [strap_cls[s] for s in face_strap])
                elif self.coloring == 'STRAP':
                    nmat = min(ne, len(self._PALETTE))
                    for i in range(nmat):
                        me.materials.append(self._material_for(i))
                    me.polygons.foreach_set(
                        'material_index',
                        [s % nmat for s in face_strap])
            me.update()
            object_data_add(context, me, operator=self)
            msg = "%d straps, %d length%s" % (
                ne, len(classes), "" if len(classes) == 1 else "s")
            level = {'INFO'}
            if self.mode == 'EXACT' and self.layered:
                V, F = sphere_seed(seed, self.freq)
                _w, closest = contact_report(
                    strap_layout(V, F, math.radians(self.twist)),
                    self.thickness)
                if closest < 1.0:
                    msg += ("; some straps pass through one another at "
                            "this twist -- try a smaller one")
                    level = {'WARNING'}
                else:
                    msg += "; every strap end rests on its neighbour"
            self.report(level, msg)
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            lay.prop(self, 'kind')
            if self.kind == 'CONWAY':
                lay.prop(self, 'word')
            if self.kind not in ('CUBE', 'DODECA'):
                lay.prop(self, 'freq')
            lay.prop(self, 'mode')
            lay.prop(self, 'twist')
            if self.mode == 'EXACT':
                lay.prop(self, 'overhang')
                lay.prop(self, 'layered')
            else:
                lay.prop(self, 'extension')
            for k in ('width', 'thickness', 'segments', 'coloring',
                      'scale', 'align'):
                lay.prop(self, k)

    def _menu_func(self, context):
        self.layout.operator("mesh.rotegrity_add", icon='SPHERE')

    ADD_MENU = True   # the Math Art extension menu sets this False

    def register():
        bpy.utils.register_class(MESH_OT_rotegrity_add)
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.append(_menu_func)

    def unregister():
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.remove(_menu_func)
        bpy.utils.unregister_class(MESH_OT_rotegrity_add)


def _selftest():
    """The construction itself is tested in `weaving.rotegrity`; here,
    every seed the operator offers builds a mesh with one strap per
    edge, in both constructions."""
    bad = []
    for kind, freq, edges in (('ICOSA', 1, 30), ('ICOSA', 2, 120),
                              ('OCTA', 2, 48), ('TETRA', 2, 24),
                              ('CUBE', 1, 12), ('DODECA', 1, 30),
                              ('aD', 1, 60), ('tI', 1, 90)):
        for mode in ('EXACT', 'FREE'):
            v, f, ne, fs, sl = build_rotegrity(kind, freq, mode=mode)
            if ne != edges or len(fs) != len(f) or not v:
                bad.append("%s f%d %s: %d straps" % (kind, freq, mode, ne))
    print("rotegrity generator: every seed builds in both constructions")
    print("RESULT:", "OK" if not bad else "BAD %s" % bad)
    assert not bad
