# Batwing Truchet tiles: a three-dimensional Truchet tiling.
#
# A block of small cubes, each holding one eighth of Alan Schoen's batwing
# minimal surface in one of its four distinct orientations (Lord and
# Ranganathan's 3-D Truchet tile).  Every lattice plane of the block is a
# mirror join or a translation join, chosen per axis by a binary word;
# each cube's orientation follows from the mirror planes crossed to reach
# it.  All mirrors rebuilds Schoen's periodic surface exactly; translation
# joins only nearly match (Brakke; all translations is close to his
# "pseudobatwing"), and are snapped shut.  The mathematics
# lives in patterns/truchet3d.py.
#
# References:
# - E. A. Lord and A. L. Mackay, "Periodic minimal surfaces of cubic
#   symmetry", Current Science 85(3) (2003), 346-362.
# - E. A. Lord and S. Ranganathan, "Truchet Tilings and their
#   Generalisations", Resonance 11(6) (2006), 42-50.
# - Kenneth A. Brakke, "Triply Periodic Minimal Surfaces - Batwing
#   Family", Surface Evolver examples,
#   https://kenbrakke.com/evolver/examples/periodic/batwing.html

bl_info = {
    "name": "Batwing Truchet Tiles",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Mesh > Math Art > Patterns",
    "description": "A 3-D Truchet tiling by cubes of Schoen's batwing "
                   "minimal surface",
    "category": "Add Mesh",
}

import numpy as np

try:
    from .patterns.truchet3d import (block, face_loops, parse_word,
                                     polygons, random_words, weld)
except ImportError:                       # flat import outside the package
    from patterns.truchet3d import (block, face_loops, parse_word,
                                    polygons, random_words, weld)

try:
    from . import rim_curve as _rim
except ImportError:
    import rim_curve as _rim

try:
    import bpy
    from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                           IntProperty, StringProperty)
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


_PALETTE = ((0.85, 0.32, 0.18), (0.25, 0.55, 0.85), (0.95, 0.75, 0.25),
            (0.40, 0.70, 0.40))


def batwing_words(mode, n, seed, chance, wx, wy, wz):
    """The three plane words for an arrangement."""
    if mode == 'SCHOEN':
        return [[1] * (k - 1) for k in n]
    if mode == 'TRANSLATE':
        return [[0] * (k - 1) for k in n]
    if mode == 'RANDOM':
        return random_words(n, seed, chance)
    return [parse_word(w, k - 1) for w, k in zip((wx, wy, wz), n)]


def outer_faces(V, tol=1e-6):
    """(n, 6) mask: is each vertex on the block's low / high face along
    x, y, z.  The rim keeps an open edge only within one face."""
    V = np.asarray(V, dtype=float)
    lo, hi = V.min(axis=0), V.max(axis=0)
    return np.hstack([np.abs(V - lo) < tol, np.abs(V - hi) < tol])


def batwing_mesh(n, words, res, snap):
    """(verts, faces, orientation per face, info) centred in the 2 m
    cube."""
    B = block(n, words, res, snap)
    V, F = B['V'], B['faces']
    V, F, orient = weld(V, F, keep=B['orient'])
    s = 2.0 / max(n)
    V = (V - 0.5 * np.array(n, float)) * s
    return V, F, orient, B


if _IN_BLENDER:

    def _material(name, rgb, rough=0.45):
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

    class MESH_OT_truchet_3d_add(bpy.types.Operator):
        """Add batwing Truchet tiles: cubes of Schoen's batwing minimal
        surface in four orientations, joined across every lattice plane by
        a mirror or a translation"""
        bl_idname = "mesh.truchet_3d_add"
        bl_label = "Batwing Truchet Tiles"
        bl_options = {'REGISTER', 'UNDO'}

        cells_x: IntProperty(
            name="Cubes X", default=5, min=1, max=8,
            description="Tiles along X")
        cells_y: IntProperty(
            name="Cubes Y", default=5, min=1, max=8,
            description="Tiles along Y")
        cells_z: IntProperty(
            name="Cubes Z", default=5, min=1, max=8,
            description="Tiles along Z")
        arrangement: EnumProperty(
            name="Joins",
            items=[('RANDOM', "Random",
                    "Each lattice plane a mirror or a translation at "
                    "random"),
                   ('SCHOEN', "All Mirrors",
                    "Every plane a mirror: Schoen's batwing surface "
                    "itself"),
                   ('TRANSLATE', "All Translations",
                    "Every plane a translation: a stack of identical "
                    "cubes, seams snapped"),
                   ('WORDS', "Words",
                    "One word per axis: 1 (or M) a mirror plane, 0 (or T) "
                    "a translation")],
            default='RANDOM',
            description="How neighbouring cubes are joined")
        seed: IntProperty(
            name="Seed", default=1, min=0,
            description="Random: which arrangement")
        chance: FloatProperty(
            name="Mirror Chance", default=0.5, min=0.0, max=1.0,
            description="Random: the chance that a plane is a mirror")
        word_x: StringProperty(
            name="Word X", default="10",
            description="Words: joins between the cubes along X")
        word_y: StringProperty(
            name="Word Y", default="01",
            description="Words: joins between the cubes along Y")
        word_z: StringProperty(
            name="Word Z", default="1",
            description="Words: joins between the cubes along Z")
        resolution: IntProperty(
            name="Resolution", default=20, min=8, max=32,
            description="Mesh detail of each cube")
        snap: BoolProperty(
            name="Close Translation Seams", default=True,
            description="Move the two sides of every translation join "
                        "together (they only nearly match), fading the "
                        "move out over a third of a cube")
        thickness: FloatProperty(
            name="Thickness", default=0.0, min=0.0, max=0.2,
            description="Thicken the surface into a solid shell (0 leaves "
                        "it a surface)")
        smooth_shading: BoolProperty(
            name="Smooth Shading", default=True,
            description="Shade the surface smooth; off shows the mesh "
                        "facets")
        color_tiles: BoolProperty(
            name="Color by Orientation", default=True,
            description="Give each of the four tile orientations its own "
                        "color")
        rim: _rim.rim_prop(default=True)
        rim_thickness: _rim.rim_thickness_prop()
        rim_smooth: _rim.rim_smooth_prop()
        rim_profile: _rim.rim_profile_prop()
        rim_twist: _rim.rim_twist_prop()
        rim_reeds: _rim.rim_reeds_prop()

        def execute(self, context):
            n = (self.cells_x, self.cells_y, self.cells_z)
            words = batwing_words(self.arrangement, n, self.seed,
                                  self.chance, self.word_x, self.word_y,
                                  self.word_z)
            V, F, orient, info = batwing_mesh(n, words, self.resolution,
                                              self.snap)
            # bulk arrays rather than from_pydata: at 5 x 5 x 5 the block
            # is ~900k faces, and per-face Python lists cost seconds
            loops, start, total = face_loops(F)
            me = bpy.data.meshes.new("Batwing Truchet")
            me.vertices.add(len(V))
            me.vertices.foreach_set('co', V.astype(np.float32).ravel())
            me.loops.add(len(loops))
            me.loops.foreach_set('vertex_index', loops.astype(np.int32))
            me.polygons.add(len(start))
            me.polygons.foreach_set('loop_start', start.astype(np.int32))
            me.update(calc_edges=True)
            if self.color_tiles:
                for i, rgb in enumerate(_PALETTE):
                    me.materials.append(_material(f"Batwing Tile {i + 1}",
                                                  rgb))
                if len(me.polygons) == len(orient):
                    me.polygons.foreach_set(
                        'material_index', np.asarray(orient, np.int32))
            else:
                me.materials.append(_material("Batwing", _PALETTE[0]))
            # no normal recalculation: the tile is wound consistently once
            # and every reflected copy reverses, so the block already is
            if self.smooth_shading:
                me.shade_smooth()
            else:
                me.shade_flat()
            me.update()
            obj = bpy.data.objects.new("Batwing Truchet", me)
            context.collection.objects.link(obj)
            obj.location = context.scene.cursor.location
            if self.thickness > 0:
                mod = obj.modifiers.new("Thickness", 'SOLIDIFY')
                mod.thickness = self.thickness
                mod.offset = 0.0
            if self.rim:
                # the block's outside only: snapping narrows the
                # translation seams but leaves them open, so the mesh's
                # open edge also runs between tiles -- keep the runs that
                # lie in one of the block's six outer faces
                # Only the faces touching the outside go to the rim: it
                # needs their open edges and neighbours, and handing it
                # the whole block costs seconds for the same answer.
                mask = outer_faces(V)
                touch = mask.any(axis=1)[F].any(axis=1)
                Fs = F[touch]
                used = np.unique(Fs)
                sub = np.full(len(V), -1, dtype=np.int64)
                sub[used] = np.arange(len(used))
                before = set(obj.children)
                _rim.add_rim_curve(
                    context, obj, obj.name, V[used], polygons(sub[Fs]),
                    self.rim_thickness, self.rim_smooth, self.rim_profile,
                    'RELAXED', self.rim_twist, self.rim_reeds,
                    keep=mask[used])
                black = _material("Batwing Rim", (0.0, 0.0, 0.0), 0.5)
                for rim_ob in set(obj.children) - before:
                    data = getattr(rim_ob, 'data', None)
                    if data is not None and hasattr(data, 'materials'):
                        data.materials.clear()
                        data.materials.append(black)
            for o in context.selected_objects:
                o.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            w = ["".join(map(str, x)) or "-" for x in info['words']]
            msg = (f"{n[0]}x{n[1]}x{n[2]} cubes, plane words "
                   f"X {w[0]} Y {w[1]} Z {w[2]} (1 mirror, 0 translation)")
            if info['seams']:
                msg += (f"; translation seams gapped "
                        f"{info['gap_before']:.3f}")
                if self.snap:
                    msg += f", closed to {info['gap_after']:.3f}"
                msg += " (cube side 1)"
            self.report({'INFO'}, msg)
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            col = lay.column(align=True)
            col.prop(self, 'cells_x')
            col.prop(self, 'cells_y')
            col.prop(self, 'cells_z')
            col = lay.column(align=True)
            col.prop(self, 'arrangement')
            if self.arrangement == 'RANDOM':
                col.prop(self, 'seed')
                col.prop(self, 'chance')
            elif self.arrangement == 'WORDS':
                col.prop(self, 'word_x')
                col.prop(self, 'word_y')
                col.prop(self, 'word_z')
            col = lay.column(align=True)
            col.prop(self, 'resolution')
            col.prop(self, 'snap')
            col.prop(self, 'thickness')
            col.prop(self, 'smooth_shading')
            col.prop(self, 'color_tiles')
            _rim.draw_rim(lay.column(align=True), self)

    def _menu_func(self, context):
        self.layout.operator("mesh.truchet_3d_add", icon='MESH_CUBE')

    _classes = (MESH_OT_truchet_3d_add,)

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
    for mode in ('SCHOEN', 'TRANSLATE', 'RANDOM', 'WORDS'):
        n = (2, 3, 2)
        words = batwing_words(mode, n, 3, 0.5, "1", "0M", "T")
        if [len(w) for w in words] != [1, 2, 1]:
            raise AssertionError(f"{mode}: word lengths")
        V, F, orient, info = batwing_mesh(n, words, 8, True)
        if np.abs(V).max() > 1.0 + 1e-9:
            raise AssertionError(f"{mode}: leaves the 2 m cube")
        if len(orient) != len(F) or not all(0 <= o < 4 for o in orient):
            raise AssertionError(f"{mode}: orientation classes")
        if mode == 'SCHOEN' and info['seams']:
            raise AssertionError("all mirrors has no translation seams")
        if mode == 'TRANSLATE' and info['gap_after'] >= info['gap_before']:
            raise AssertionError("snapping did not close the seams")
        # the rim: the open edge restricted to the block's outer faces.
        # It must exist, stay on the outside, and -- where seams are
        # welded (all mirrors) -- be the whole open edge.
        mask = outer_faces(V)
        raw = _rim.boundary_index_loops(polygons(F))
        kept = _rim.restrict_chains(raw, mask)
        if not kept:
            raise AssertionError(f"{mode}: no outer edge for the rim")
        for idx, _closed in kept:
            if not mask[np.asarray(idx)].any(axis=1).all():
                raise AssertionError(f"{mode}: rim point inside the block")
        if mode == 'SCHOEN':
            n_raw = sum(len(i) - (0 if c else 1) for i, c in raw)
            n_kept = sum(len(i) - (0 if c else 1) for i, c in kept)
            if n_kept != n_raw:
                raise AssertionError("welded block: rim dropped outer edges")
    print("truchet3d_generator: four arrangements build inside the 2 m cube, "
          "rim on the outside only")
    print("RESULT: OK")
