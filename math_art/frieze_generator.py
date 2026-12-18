
# Frieze Group Generator for Blender
#
# The 7 frieze groups: strip patterns that repeat in ONE direction.
# A frieze group is a wallpaper group restricted to a single
# translation axis, so every symmetry combination of translation,
# glide, 180 rotation, and vertical/horizontal mirror collapses into
# exactly 7 types (hop, step, sidle, jump, spinning hop/sidle/jump).
#
# Same machinery as the wallpaper generator: a chiral motif (or the
# active mesh) is replicated along the strip, colored so the symmetry
# is evident, optionally extruded into a relief.  Part of the Pattern
# Engine (see the `patterns` package).
#
# Perfect colorings work as for the wallpaper groups: every symmetry of
# the strip permutes the colors, and the copies are colored by the
# cosets of a subgroup with as many cosets as colors
# (patterns.colour_symmetry, on the rank-1 lattice).
#
# References:
# - The 7 frieze (strip) groups -- classical crystallographic result.
# - John H. Conway, Heidi Burgiel & Chaim Goodman-Strauss, "The
#   Symmetries of Things" (2008) -- the orbifold signature notation
#   (and the hop/step/sidle/jump naming).
# - Branko Grunbaum and G. C. Shephard, "Tilings and Patterns",
#   W. H. Freeman, 1987, chapter 8 -- perfect colourings of plane
#   patterns, strip patterns included.
# - Ma. Louise Antonette N. De Las Penas, "On the Construction of
#   Colored Plane Crystallographic Patterns", Bridges 2001, pp. 181-191
#   -- colourings from the cosets of a subgroup of index k.

bl_info = {
    "name": "Frieze Group",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Math Art > Patterns",
    "description": "The 7 frieze (strip) groups as colored motif "
                   "patterns",
    "category": "Add Mesh",
}

import numpy as np

try:
    from .patterns import common as pc
    from .patterns import colour_symmetry as csym
except Exception:
    from patterns import common as pc
    from patterns import colour_symmetry as csym


def perfect_coloring(group, colors, index):
    """The index-th (0-based, clamped) perfect coloring of a frieze
    group with `colors` colors, and how many there are; (None, 0) when
    there is none."""
    cols = csym.frieze_colourings(group, int(colors))
    if not cols:
        return None, 0
    return cols[max(0, min(int(index), len(cols) - 1))], len(cols)


_KEY_OF = {v[1]: k for k, v in pc.FRIEZE_NAMES.items()}


def coloring_label(group, col, index, count):
    """One line naming a perfect coloring and its subgroup."""
    sub = col.signature
    return ("%s: coloring %d of %d with %d colors -- the colors are kept "
            "by a %s (%s) subgroup" % (group, min(index, count - 1) + 1,
                                       count, col.k,
                                       _KEY_OF.get(sub, sub), sub))


def _copy_kind(color_by, coloring, M, g, i, gi):
    """Material index of copy T(i) g_gi."""
    if color_by == 'SYMMETRY' and coloring is not None:
        return coloring.colour(i, 0, gi)
    return pc.kind_of(color_by, M, g, i, gi)


def build(group='p2mm', motif_kind='ARROW', reps=6, color_by='COPY',
          height=0.0, margin=0.0, coloring=None):
    """Merged (verts, faces, mats) for a frieze strip of `reps` cells.
    color_by 'SYMMETRY' takes `coloring`, from perfect_coloring."""
    return pc.merge_cells(build_cells(group, motif_kind, reps,
                                      color_by, height, margin,
                                      coloring=coloring))


def build_cells(group='p2mm', motif_kind='ARROW', reps=6,
                color_by='COPY', height=0.0, margin=0.0, coloring=None):
    """One cell per replicated motif copy along the strip."""
    cosets = pc.frieze_group(group)
    polys = pc.motif(motif_kind)
    if margin > 0.0:
        f = 1.0 / (1.0 + margin)
        polys = [0.5 + (p - 0.5) * f for p in polys]
    cells = []
    for i in range(reps):
        base = pc.T(float(i), 0.0)
        for gi, g in enumerate(cosets):
            M = base @ g
            kind = _copy_kind(color_by, coloring, M, g, i, gi)
            cv, cf, cm = [], [], []
            for p in polys:
                q = pc.apply(M, p)
                if height > 0.0:
                    pc.prisms(cv, cf, cm, [q], height, 0.0, kind)
                else:
                    b0 = len(cv)
                    for x, y in q:
                        cv.append((float(x), float(y), 0.0))
                    cf.append(tuple(range(b0, b0 + len(q))))
                    cm.append(kind)
            cells.append((cv, cf, cm))
    return cells


def build_active(group, verts3, faces, reps=6, color_by='COPY',
                 margin=0.0, coloring=None):
    """Merged active mesh tiled along the frieze strip."""
    return pc.merge_cells(build_active_cells(
        group, verts3, faces, reps, color_by, margin, coloring))


def build_active_cells(group, verts3, faces, reps=6, color_by='COPY',
                       margin=0.0, coloring=None):
    """One cell per copy of the active mesh along the strip at its
    ORIGINAL size; frieze operations are axis-aligned, so a rectangular
    mesh tiles flush along x."""
    V = np.asarray(verts3, dtype=float)
    lo = V[:, :2].min(axis=0)
    wx, wy = np.maximum(V[:, :2].max(axis=0) - lo, 1e-6)
    sx, sy = wx * (1.0 + margin), wy
    U = np.column_stack([(V[:, 0] - lo[0]) / sx, (V[:, 1] - lo[1]) / sy])
    cosets = pc.frieze_group(group)
    cells = []
    for i in range(reps):
        base = pc.T(float(i), 0.0)
        for gi, g in enumerate(cosets):
            M = base @ g
            kind = _copy_kind(color_by, coloring, M, g, i, gi)
            uxy = pc.apply(M, U)
            cv = [(uxy[k, 0] * sx, uxy[k, 1] * sy, float(V[k, 2]))
                  for k in range(len(U))]
            cells.append((cv, [tuple(f) for f in faces],
                          [kind] * len(faces)))
    return cells


try:
    import bpy
    from bpy.props import (IntProperty, FloatProperty, EnumProperty,
                           BoolProperty, StringProperty)
    from bpy_extras.object_utils import AddObjectHelper
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


if _IN_BLENDER:

    class MESH_OT_frieze_add(bpy.types.Operator, AddObjectHelper):
        """Add a frieze (strip) pattern"""
        bl_idname = "mesh.frieze_add"
        bl_label = "Frieze Group"
        bl_options = {'REGISTER', 'UNDO'}

        group: EnumProperty(
            name="Group",
            items=[(k, "%s  (%s)" % (pc.FRIEZE_NAMES[k][0], k),
                    "Frieze %s, orbifold %s" %
                    (k, pc.FRIEZE_NAMES[k][1]))
                   for k in pc.FRIEZE_ORDER],
            default='p2mm',
            description="Which of the 7 frieze (strip) groups to repeat with")
        motif_kind: EnumProperty(
            name="Motif",
            description="Shape replicated along the strip",
            items=[('ARROW', "Arrow", "Arrow with unequal barbs"),
                   ('F', "F", "Asymmetric F"),
                   ('L', "L", "L-tromino"),
                   ('COMMA', "Comma", "Chiral paisley"),
                   ('ZIG', "Zig", "Z / zigzag"),
                   ('TRIANGLE', "Triangle", "Scalene triangle"),
                   # The identifier stays 'ACTIVE' although the label is
                   # now "Object": it is what saved presets and the
                   # extension smoke tests already pass.
                   ('ACTIVE', "Object",
                    "Use another object's mesh as the unit. Pick it below; "
                    "with nothing picked the active or selected mesh is "
                    "used, and failing that the default motif")],
            default='ARROW')
        source: StringProperty(
            name="Object",
            description="Object whose mesh is used as the motif. Leave "
                        "empty to use the active or selected mesh")
        reps: IntProperty(name="Repeats", default=6, min=1, max=60,
                          description="Number of times the cell repeats "
                                      "along the strip")
        color_by: EnumProperty(
            name="Color By",
            description="How the replicated faces are colored",
            items=[('COPY', "Symmetry Copy",
                    "Each frieze copy a distinct color"),
                   ('OP', "Operation Type",
                    "Identity / rotation / reflection / glide"),
                   ('HAND', "Handedness",
                    "Direct vs. mirrored copies"),
                   ('CELL', "Repeat",
                    "One color per repeat along the strip"),
                   ('SYMMETRY', "Perfect Coloring",
                    "Colors that every symmetry of the strip permutes: "
                    "the copies are colored by the cosets of a subgroup "
                    "with as many cosets as colors")],
            default='COPY')
        colors: IntProperty(
            name="Colors", default=2, min=2, max=csym.MAX_COLOURS,
            description="How many colors the perfect coloring uses")
        coloring: IntProperty(
            name="Coloring", default=1, min=1, max=99,
            description="Which of the group's perfect colorings to use, "
                        "one per way of placing the color-keeping "
                        "subgroup; the report names that subgroup")
        margin: FloatProperty(
            name="Margin", default=0.0, min=0.0, max=3.0,
            description="Spacing around each unit, as a fraction of "
                        "its size (0 = flush)")
        height: FloatProperty(
            name="Relief Height", default=0.0, min=0.0, max=1.0,
            description="0 = flat 2D mesh; > 0 extrudes into a relief")
        separate: BoolProperty(
            name="Separate Cells", default=False,
            description="Output each unit as its own mesh object "
                        "(parented to an empty) so cells can be edited "
                        "individually")

        def invoke(self, context, event):
            # Start from whatever is active, so choosing "Object" does
            # something immediately rather than needing a pick first.
            if not self.source and context.active_object is not None:
                src = pc.source_mesh(context, "")
                if src is not None:
                    self.source = src.name
            return self.execute(context)

        def execute(self, context):
            src = None
            if self.motif_kind == 'ACTIVE':
                src = pc.source_mesh(context, self.source)
                if src is None and self.source:
                    self.report({'WARNING'},
                                "%r is not a usable mesh; using the default "
                                "motif" % self.source)
            coloring, note = None, None
            if self.color_by == 'SYMMETRY':
                coloring, count = perfect_coloring(
                    self.group, self.colors, self.coloring - 1)
                if coloring is None:
                    self.report({'WARNING'},
                                "%s has no perfect coloring with %d "
                                "colors; colored by symmetry copy" %
                                (self.group, self.colors))
                else:
                    note = coloring_label(self.group, coloring,
                                          self.coloring - 1, count)
            fit = True
            if self.motif_kind == 'ACTIVE' and src is not None:
                v3 = [(vv.co.x, vv.co.y, vv.co.z)
                      for vv in src.data.vertices]
                fc = [tuple(p.vertices) for p in src.data.polygons]
                cells = build_active_cells(
                    self.group, v3, fc, self.reps, self.color_by,
                    self.margin, coloring)
                fit = False
            else:
                kind = 'ARROW' if self.motif_kind == 'ACTIVE' \
                    else self.motif_kind
                cells = build_cells(
                    self.group, kind, self.reps, self.color_by,
                    self.height, self.margin, coloring=coloring)
            obj = pc.emit(context, "Frieze %s" % self.group, cells,
                          self.separate, fit=fit, operator=self)
            if obj is None:
                self.report({'ERROR'}, "no pattern generated")
                return {'CANCELLED'}
            obj["math_art_pattern"] = True
            if note:
                self.report({'INFO'}, note)
            elif obj.type == 'MESH':
                self.report({'INFO'}, "%s  V=%d F=%d" %
                            (self.group, len(obj.data.vertices),
                             len(obj.data.polygons)))
            else:
                self.report({'INFO'}, "%s  %d cells" %
                            (self.group, len(obj.children)))
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            for p in ('group', 'motif_kind', 'reps', 'color_by'):
                lay.prop(self, p)
            if self.color_by == 'SYMMETRY':
                lay.prop(self, 'colors')
                lay.prop(self, 'coloring')
            lay.prop(self, 'margin')
            if self.motif_kind == 'ACTIVE':
                lay.prop_search(self, 'source', bpy.data, 'objects')
            if self.motif_kind != 'ACTIVE':
                lay.prop(self, 'height')
            lay.prop(self, 'separate')
            lay.prop(self, 'align')

    def _menu_func(self, context):
        self.layout.operator("mesh.frieze_add", icon='MOD_ARRAY')

    ADD_MENU = True

    def register():
        bpy.utils.register_class(MESH_OT_frieze_add)
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.append(_menu_func)

    def unregister():
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.remove(_menu_func)
        bpy.utils.unregister_class(MESH_OT_frieze_add)


def _selftest():
    bad = []
    for g in pc.FRIEZE_ORDER:
        v, f, m = build(g, 'ARROW', 4)
        z0 = all(abs(vt[2]) < 1e-12 for vt in v)
        ok = len(f) > 0 and len(m) == len(f) and z0
        print("%-5s V=%d F=%d copies=%d %s" %
              (g, len(v), len(f), max(m) + 1, "OK" if ok else "BAD"))
        if not ok:
            bad.append(g)
    sq_v = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0.3)]
    sq_f = [(0, 1, 2, 3)]
    v, f, m = build_active('p2mg', sq_v, sq_f, 3)
    print("active p2mg V=%d F=%d %s" %
          (len(v), len(f), "OK" if f else "BAD"))
    # perfect colorings: k colors used on the strip, and p2mm's seven
    # 2-colorings include the jump (o*) and spinning sidle (2*o) ones
    for grp, k in (('p2mm', 2), ('p2mg', 3), ('p11g', 2), ('p1m1', 4)):
        col, n = perfect_coloring(grp, k, 0)
        v, f, m = build(grp, 'F', 8, color_by='SYMMETRY', coloring=col)
        good = col is not None and len(set(m)) == k
        print("perfect %s k=%d: %d colorings, %d used %s" %
              (grp, k, n, len(set(m)), "OK" if good else "BAD"))
        if not good:
            bad.append("perfect %s" % grp)
    subs = [c.signature for c in csym.frieze_colourings('p2mm', 2)]
    if not {'o*', '2*o'} <= set(subs):
        bad.append("p2mm 2-colorings %s" % subs)
    print("RESULT:", "OK" if not bad else "BAD %s" % bad)
    assert not bad
