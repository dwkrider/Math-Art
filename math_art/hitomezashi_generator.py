# Hitomezashi generator for Blender.
#
# Hitomezashi sashiko is Japanese running-stitch embroidery on a square
# grid.  Each line of stitching alternates above and below the cloth, so
# a whole design is fixed by two binary words: one bit per vertical line
# (does it start above or below?) and one per horizontal line.  The
# visible stitches then join into closed loops and edge-to-edge paths,
# and the regions between them can always be coloured in two colours.
#
# The generator builds the 2-coloured regions as a terraced relief with
# the stitches as raised thread along the cliffs between them, flat or
# wrapped onto a torus, and reports the design's symmetries as read
# from its words.
#
# The mathematics is in `patterns/hitomezashi.py` (NumPy only, no bpy);
# this module is the Blender layer over it.
#
# References:
# - Antara Sen and Megan Martinez, "Attainable Symmetry in Generalized
#   Hitomezashi Patterns", Bridges 2024, 227-234 -- the two-word
#   encoding and the symmetry criteria reported here.
# - David A. Reimann, "Connections between Hitomezashi Patterns and
#   Truchet Tiling", Bridges 2023.
# - Colin Defant and Noah Kravitz, "Loops and Regions in Hitomezashi
#   Patterns", arXiv:2201.03461 (2022),
#   https://arxiv.org/abs/2201.03461 -- the loop structure; every
#   closed loop has length 4 mod 8.
# - Megan Martinez, "Hitomezashi Wallpaper Triptych", JMM 2027 Art
#   Exhibition -- the wallpaper symmetries of two-word designs, stitched.

bl_info = {
    "name": "Hitomezashi",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Mesh > Math Art > Patterns > Hitomezashi",
    "description": "Sashiko running-stitch patterns from two binary "
                   "words, as a two-colour relief with raised thread",
    "category": "Add Mesh",
}

import numpy as np

try:
    from .patterns.hitomezashi import (SYMMETRY_LABELS, components, cyclic,
                                       parse_word, random_word, region_mesh,
                                       stitch_polylines, stitches,
                                       symmetries, torus_two_colorable)
except ImportError:                       # flat import outside the package
    from patterns.hitomezashi import (SYMMETRY_LABELS, components, cyclic,
                                      parse_word, random_word, region_mesh,
                                      stitch_polylines, stitches,
                                      symmetries, torus_two_colorable)

try:
    import bpy
    from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                           IntProperty, StringProperty)
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


# Indigo cloth in two shades, a slate base, white thread -- the classic
# sashiko palette -- and a loop palette for telling the curves apart.
_CLOTH = ((0.035, 0.06, 0.20), (0.11, 0.20, 0.45), (0.10, 0.10, 0.12))
_THREAD = (0.92, 0.90, 0.85)
_LOOP_PALETTE = ((0.90, 0.30, 0.25), (0.95, 0.65, 0.20), (0.92, 0.85, 0.30),
                 (0.40, 0.75, 0.35), (0.25, 0.70, 0.80), (0.55, 0.45, 0.85),
                 (0.90, 0.45, 0.70), (0.92, 0.90, 0.85))


def build_words(source, word_columns, word_rows, columns, rows, seed,
                density):
    """The two words, each cycled or drawn to its line count."""
    if source == 'RANDOM':
        x = random_word(columns, seed, density)
        y = random_word(rows, seed + 7919, density)
    else:
        x = cyclic(parse_word(word_columns), columns)
        y = cyclic(parse_word(word_rows), rows)
    return x, y


def describe_symmetry(x, y):
    names = symmetries(x, y)
    if not names:
        return "no symmetry"
    return ", ".join(SYMMETRY_LABELS[n] for n in names)


if _IN_BLENDER:

    def _material(name, rgb, rough=0.7):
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

    class MESH_OT_hitomezashi_add(bpy.types.Operator):
        """Add a hitomezashi sashiko pattern from two binary words: a
        two-colour relief with the running stitches raised along it"""
        bl_idname = "mesh.hitomezashi_add"
        bl_label = "Hitomezashi"
        bl_options = {'REGISTER', 'UNDO'}

        source: EnumProperty(
            name="Words",
            items=[('WORDS', "Typed", "Use the two words below, repeated "
                    "to fill the grid"),
                   ('RANDOM', "Random", "Draw both words at random")],
            default='WORDS',
            description="Where the two binary words come from")
        word_columns: StringProperty(
            name="Column Word", default="0110",
            description="One bit per vertical line, left to right, "
                        "repeated to fill the grid: 1 starts the line's "
                        "stitching above the cloth, 0 below")
        word_rows: StringProperty(
            name="Row Word", default="0110",
            description="One bit per horizontal line, bottom to top, "
                        "repeated to fill the grid")
        columns: IntProperty(
            name="Columns", default=24, min=2, max=300,
            description="Number of vertical stitch lines")
        rows: IntProperty(
            name="Rows", default=24, min=2, max=300,
            description="Number of horizontal stitch lines")
        seed: IntProperty(
            name="Seed", default=1, min=0,
            description="Random words: which random pair")
        density: FloatProperty(
            name="Density", default=0.5, min=0.0, max=1.0,
            description="Random words: the chance of each bit being 1")
        surface: EnumProperty(
            name="Surface",
            items=[('FLAT', "Flat", "A square panel"),
                   ('TORUS', "Torus",
                    "Wrap the grid around a torus, so every stitch line "
                    "closes into a circle. Needs even line counts")],
            default='FLAT',
            description="Lay the pattern flat or wrap it onto a torus")
        torus_ratio: FloatProperty(
            name="Tube Ratio", default=0.4, min=0.1, max=0.9,
            description="Torus: tube radius as a fraction of the ring "
                        "radius")
        output: EnumProperty(
            name="Output",
            items=[('BOTH', "Regions and Stitches",
                    "The two-colour relief with the thread on top"),
                   ('REGIONS', "Regions", "Only the two-colour relief"),
                   ('STITCHES', "Stitches", "Only the thread, as tubes")],
            default='BOTH',
            description="Which parts of the pattern to build")
        relief: FloatProperty(
            name="Relief Height", default=0.05, min=0.0, max=0.3,
            description="How far one colour's regions stand above the "
                        "other's (0 for a flat two-colour panel)")
        base: FloatProperty(
            name="Base Thickness", default=0.04, min=0.0, max=0.3,
            description="Flat panels: solid material under the low "
                        "regions, making a closed, printable slab")
        stitch_radius: FloatProperty(
            name="Thread Radius", default=0.01, min=0.001, max=0.1,
            description="Radius of the stitch tubes")
        color_loops: BoolProperty(
            name="Color Each Loop", default=False,
            description="Give every closed loop and path its own colour "
                        "instead of white thread")

        def execute(self, context):
            try:
                x, y = build_words(self.source, self.word_columns,
                                   self.word_rows, self.columns, self.rows,
                                   self.seed, self.density)
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            torus = self.surface == 'TORUS'
            if torus and (len(x) % 2 or len(y) % 2):
                x = x + [1 - x[-1]] if len(x) % 2 else x
                y = y + [1 - y[-1]] if len(y) % 2 else y
                self.report({'WARNING'}, "A torus needs even line counts; "
                                         "added one line")
            relief = self.relief
            if torus and not torus_two_colorable(x, y):
                relief = 0.0
                self.report({'WARNING'},
                            "On a torus the regions can be 2-coloured "
                            "only when each word has an even number of "
                            "1s; showing one colour")
            names = []
            region_obj = None
            if self.output in ('BOTH', 'REGIONS'):
                V, F, col = region_mesh(x, y, torus=torus, relief=relief,
                                        base=0.0 if torus else self.base,
                                        ratio=self.torus_ratio)
                if torus and relief == 0.0 and \
                        not torus_two_colorable(x, y):
                    col = [0] * len(col)
                me = bpy.data.meshes.new("Hitomezashi")
                me.from_pydata(V.tolist(), [], F)
                me.validate(clean_customdata=True)
                for i, nm in enumerate(("Hitomezashi Dark",
                                        "Hitomezashi Light",
                                        "Hitomezashi Base")):
                    me.materials.append(_material(nm, _CLOTH[i]))
                if len(me.polygons) == len(F):
                    me.polygons.foreach_set('material_index', col)
                me.update()
                region_obj = bpy.data.objects.new("Hitomezashi", me)
                context.collection.objects.link(region_obj)
                region_obj.location = context.scene.cursor.location
                names.append(region_obj)

            curves = []
            if self.output in ('BOTH', 'STITCHES'):
                # ride along the top edge of each cliff, so the thread
                # reads as lying on the cloth, not buried in the wall
                lift = (relief + 0.5 * self.stitch_radius
                        if self.output == 'BOTH' else 0.0)
                lines = stitch_polylines(x, y, torus=torus, lift=lift,
                                         ratio=self.torus_ratio,
                                         relief=relief)
                cu = bpy.data.curves.new("Hitomezashi Stitches", 'CURVE')
                cu.dimensions = '3D'
                cu.bevel_depth = self.stitch_radius
                cu.bevel_resolution = 3
                cu.use_fill_caps = True
                if self.color_loops:
                    for i, rgb in enumerate(_LOOP_PALETTE):
                        cu.materials.append(
                            _material(f"Hitomezashi Loop {i + 1}", rgb, 0.5))
                else:
                    cu.materials.append(
                        _material("Hitomezashi Thread", _THREAD, 0.5))
                for k, (P, closed, _) in enumerate(lines):
                    sp = cu.splines.new('POLY')
                    sp.points.add(len(P) - 1)
                    sp.points.foreach_set(
                        'co', np.column_stack([P, np.ones(len(P))])
                        .ravel().tolist())
                    sp.use_cyclic_u = bool(closed)
                    if self.color_loops:
                        sp.material_index = k % len(_LOOP_PALETTE)
                    curves.append(closed)
                cobj = bpy.data.objects.new("Hitomezashi Stitches", cu)
                context.collection.objects.link(cobj)
                if region_obj is not None:
                    cobj.parent = region_obj
                else:
                    cobj.location = context.scene.cursor.location
                names.append(cobj)

            for o in context.selected_objects:
                o.select_set(False)
            for o in names:
                o.select_set(True)
            context.view_layer.objects.active = names[0]

            loops = sum(1 for c in curves if c)
            paths = len(curves) - loops
            msg = f"{len(x)} x {len(y)} lines"
            if curves:
                msg += f"; {loops} loops, {paths} edge-to-edge paths"
            if not torus:
                msg += f"; symmetry: {describe_symmetry(x, y)}"
            self.report({'INFO'}, msg)
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            lay.prop(self, 'source')
            if self.source == 'WORDS':
                lay.prop(self, 'word_columns')
                lay.prop(self, 'word_rows')
            else:
                lay.prop(self, 'seed')
                lay.prop(self, 'density')
            col = lay.column(align=True)
            col.prop(self, 'columns')
            col.prop(self, 'rows')
            lay.prop(self, 'surface')
            if self.surface == 'TORUS':
                lay.prop(self, 'torus_ratio')
            lay.prop(self, 'output')
            if self.output != 'STITCHES':
                lay.prop(self, 'relief')
                if self.surface == 'FLAT':
                    lay.prop(self, 'base')
            if self.output != 'REGIONS':
                lay.prop(self, 'stitch_radius')
                lay.prop(self, 'color_loops')

    def _menu_func(self, context):
        self.layout.operator("mesh.hitomezashi_add", icon='MESH_GRID')

    _classes = (MESH_OT_hitomezashi_add,)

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
    # the operator's defaults build, are symmetric as Theorem 5 says
    x, y = build_words('WORDS', "0110", "0110", 24, 24, 1, 0.5)
    sym = symmetries(x, y)
    if sorted(sym) != sorted(SYMMETRY_LABELS):
        raise AssertionError(f"default 0110/0110 x 24 should have the "
                             f"full square symmetry, got {sym}")
    V, F, col = region_mesh(x, y, relief=0.05, base=0.04)
    if not len(F) or not np.all(np.isfinite(V)):
        raise AssertionError("default region mesh failed")
    lines = stitch_polylines(x, y, lift=0.025)
    if not lines:
        raise AssertionError("default design has no stitches")
    # torus defaults: the even-count, even-ones words colour cleanly
    if not torus_two_colorable(x, y):
        raise AssertionError("0110 x 24 should 2-colour on a torus")
    xr, yr = build_words('RANDOM', "", "", 30, 20, 5, 0.5)
    if len(xr) != 30 or len(yr) != 20:
        raise AssertionError("random words have the wrong length")
    print(f"hitomezashi defaults: {len(V)} verts, {len(lines)} curves, "
          f"symmetry: {describe_symmetry(x, y)}")
    print("RESULT: OK")
