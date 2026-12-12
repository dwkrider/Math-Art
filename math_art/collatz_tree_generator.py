# Collatz tree generator for Blender.
#
# The Collatz (3x+1) map sends an even n to n/2 and an odd n to 3n+1.
# The conjecture -- still open -- is that every starting value falls
# to 1.  Run backwards from 1, the map grows a tree: every n has the
# parent-in-reverse 2n, and also (n-1)/3 whenever that is an odd whole
# number greater than 1.  Depth in the tree is the number of steps a
# value takes to reach 1.
#
# The tree is drawn the way Edmund Harriss draws it: walk out from 1,
# turning one way by a small angle at each even number and the other
# way by a larger angle at each odd one.  Long runs of doubling curl
# into fronds; every odd branch-off kinks the line, and the whole tree
# comes out as seaweed.  A twist turns the plane of turning at every
# step and lifts the drawing into 3-D, and an optional wave adds a
# sine of the depth to every turn.  Branches are swept as tubes that
# taper with depth.
#
# Depth is counted from the root 1 at depth 0, without the 4 -> 1 back
# edge of the 1-4-2 cycle; with that convention the tree has 3,518
# numbers through depth 30.
#
# References:
# - Jeffrey C. Lagarias, "The 3x+1 Problem and Its Generalizations",
#   American Mathematical Monthly 92 (1985), 3-23 -- the standard
#   survey; the problem is due to Lothar Collatz (1937).
# - Edmund Harriss and Alex Bellos, "Visions of the Universe", Michael
#   O'Mara Books, 2016 -- the even/odd turning drawing of the Collatz
#   tree; see also Harriss, "Collatz Seaweed",
#   https://edmund.mathematicians.org.uk/projects/collatz-seaweed/
# - Sujata Dhiman, "Not Yet Ripe", JMM 2027 Art Exhibition -- the
#   Collatz tree to depth 30 as an organic, warped drawing.

bl_info = {
    "name": "Collatz Tree",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Curve > Math Art > Fractals > Collatz Tree",
    "description": "The inverse 3x+1 tree grown from 1, bent like "
                   "seaweed and swept as tapering tubes",
    "category": "Add Curve",
}

import math

import numpy as np

try:
    import bpy
    from bpy.props import EnumProperty, FloatProperty, IntProperty
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


MAX_NODES = 250_000


def collatz_step(n):
    """The forward map: n/2 for even n, 3n+1 for odd n."""
    return n // 2 if n % 2 == 0 else 3 * n + 1


def _odd_parent(n):
    """(n-1)/3 when it is an odd whole number greater than 1, else 0."""
    if (n - 1) % 3:
        return 0
    m = (n - 1) // 3
    return m if m > 1 and m % 2 == 1 else 0


def build_tree(depth, max_nodes=MAX_NODES):
    """Breadth-first inverse Collatz tree from 1.

    Returns parallel lists (values, parent, level), parent[0] = -1.
    Children of node i are its double first, then its odd preimage.
    Stops early (returning what it has) past max_nodes."""
    values, parent, level = [1], [-1], [0]
    frontier = [0]
    for d in range(1, depth + 1):
        nxt = []
        for i in frontier:
            n = values[i]
            for c in (2 * n, _odd_parent(n)):
                if c:
                    values.append(c)
                    parent.append(i)
                    level.append(d)
                    nxt.append(len(values) - 1)
        frontier = nxt
        if len(values) > max_nodes:
            break
    return values, parent, level


def _rotate(v, axis, ang):
    """Rodrigues rotation of v about the unit axis by ang."""
    c, s = math.cos(ang), math.sin(ang)
    return v * c + np.cross(axis, v) * s + axis * (axis @ v) * (1 - c)


def layout(values, parent, level, even_turn=8.0, odd_turn=16.0,
           length_decay=0.98, twist=0.0, wave=0.0, wave_period=12.0):
    """Node positions.  Angles in degrees.

    Each edge parent -> child is a step in the current heading, after
    turning by +even_turn (child even) or -odd_turn (child odd), plus
    wave * sin(2 pi depth / wave_period).  The turning axis is rolled
    about the heading by `twist` every step, so twist 0 stays planar
    (in the XZ plane, growing up from the origin)."""
    N = len(values)
    P = np.zeros((N, 3))
    H = np.zeros((N, 3))          # heading
    A = np.zeros((N, 3))          # turning axis, perpendicular to H
    H[0] = (0.0, 0.0, 1.0)
    A[0] = (0.0, 1.0, 0.0)
    ev, od = math.radians(even_turn), math.radians(odd_turn)
    tw, wv = math.radians(twist), math.radians(wave)
    for i in range(1, N):
        p = parent[i]
        d = level[i]
        ang = (ev if values[i] % 2 == 0 else -od)
        if wv:
            ang += wv * math.sin(2 * math.pi * d / max(wave_period, 1e-9))
        axis = A[p]
        if tw:
            axis = _rotate(axis, H[p], tw)
        h = _rotate(H[p], axis, ang)
        h /= np.linalg.norm(h)
        axis = axis - (axis @ h) * h
        axis /= np.linalg.norm(axis)
        H[i], A[i] = h, axis
        P[i] = P[p] + h * (length_decay ** d)
    return P


def chains(parent):
    """Split the tree into polylines: each continues through a node's
    first child (its double), and every other child starts a new chain
    that begins at the branching node.  Every edge is in exactly one
    chain.  Returns a list of node-index lists."""
    N = len(parent)
    kids = [[] for _ in range(N)]
    for i in range(1, N):
        kids[parent[i]].append(i)
    out = []
    stack = [[0]]
    while stack:
        chain = stack.pop()
        i = chain[-1]
        while kids[i]:
            for k in kids[i][1:]:
                stack.append([i, k])
            i = kids[i][0]
            chain.append(i)
        if len(chain) > 1:
            out.append(chain)
    return out


def fit(P, size=2.0):
    """Centre on the origin and scale the longest side to `size`."""
    lo, hi = P.min(axis=0), P.max(axis=0)
    ext = float(np.max(hi - lo)) or 1.0
    s = size / ext
    return (P - 0.5 * (lo + hi)) * s, s


def odd_steps(values, parent):
    """How many odd branch-offs lie on each node's path from 1."""
    out = [0] * len(values)
    for i in range(1, len(values)):
        out[i] = out[parent[i]] + (values[i] % 2)
    return out


if _IN_BLENDER:

    # kelp: deep olive through sea-green to pale tips
    _PALETTE = ((0.10, 0.22, 0.08), (0.18, 0.35, 0.10), (0.30, 0.48, 0.14),
                (0.20, 0.50, 0.38), (0.30, 0.62, 0.55), (0.62, 0.78, 0.48),
                (0.85, 0.80, 0.42))

    def _material(name, rgb):
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name)
            mat.diffuse_color = (*rgb, 1.0)
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.55
        return mat

    class CURVE_OT_collatz_tree_add(bpy.types.Operator):
        """Add the Collatz (3x+1) tree grown backwards from 1, turning
        one way at even numbers and the other at odd ones"""
        bl_idname = "curve.collatz_tree_add"
        bl_label = "Collatz Tree"
        bl_options = {'REGISTER', 'UNDO'}

        depth: IntProperty(
            name="Depth", default=30, min=1, max=60,
            description="Steps from 1: every number that reaches 1 in "
                        "at most this many Collatz steps is drawn")
        even_turn: FloatProperty(
            name="Even Turn", default=8.0, min=-90.0, max=90.0,
            description="Degrees turned at each even number")
        odd_turn: FloatProperty(
            name="Odd Turn", default=18.0, min=-90.0, max=90.0,
            description="Degrees turned the other way at each odd "
                        "number, where a branch splits off")
        length_decay: FloatProperty(
            name="Length Decay", default=0.98, min=0.8, max=1.0,
            description="Each step is this fraction of the one before, "
                        "so deep branches shorten into fine fronds")
        twist: FloatProperty(
            name="Twist", default=0.0, min=-90.0, max=90.0,
            description="Degrees the plane of turning rolls at every "
                        "step; 0 keeps the tree flat")
        wave: FloatProperty(
            name="Wave", default=0.0, min=0.0, max=45.0,
            description="Degrees of extra turning that rise and fall "
                        "with depth, warping the fronds")
        wave_period: FloatProperty(
            name="Wave Period", default=12.0, min=2.0, max=60.0,
            description="Depth steps per cycle of the wave")
        radius: FloatProperty(
            name="Stem Radius", default=0.02, min=0.0, max=0.2,
            description="Tube radius at the root; 0 for bare curves")
        taper: FloatProperty(
            name="Taper", default=0.95, min=0.8, max=1.0,
            description="Tube radius shrinks by this factor per step, "
                        "down to a fifth of the stem")
        color_by: EnumProperty(
            name="Color",
            items=[('ODD', "Odd Branchings",
                    "Shade each frond by how many odd branch-offs lead "
                    "to it"),
                   ('DEPTH', "Depth", "Shade by the depth where each "
                    "frond starts"),
                   ('SINGLE', "Single", "One colour")],
            default='ODD',
            description="How the fronds are coloured")

        def execute(self, context):
            values, parent, level = build_tree(self.depth)
            if len(values) > MAX_NODES:
                self.report({'WARNING'}, f"Stopped at depth {level[-1]}: "
                            f"over {MAX_NODES:,} numbers")
            P = layout(values, parent, level, self.even_turn, self.odd_turn,
                       self.length_decay, self.twist, self.wave,
                       self.wave_period)
            P, s = fit(P)
            odd = odd_steps(values, parent)
            cu = bpy.data.curves.new("Collatz Tree", 'CURVE')
            cu.dimensions = '3D'
            cu.bevel_resolution = 2
            cu.use_fill_caps = True
            cu.bevel_depth = self.radius
            ncol = 1 if self.color_by == 'SINGLE' else len(_PALETTE)
            for k in range(ncol):
                cu.materials.append(_material(f"Collatz {k + 1}",
                                              _PALETTE[k if ncol > 1 else 2]))
            floor = 0.2
            for ch in chains(parent):
                sp = cu.splines.new('POLY')
                sp.points.add(len(ch) - 1)
                co = np.column_stack([P[ch], np.ones(len(ch))])
                sp.points.foreach_set('co', co.ravel().tolist())
                rad = [max(floor, self.taper ** level[i]) for i in ch]
                sp.points.foreach_set('radius', rad)
                if self.color_by == 'ODD':
                    sp.material_index = min(odd[ch[1]], ncol - 1)
                elif self.color_by == 'DEPTH':
                    sp.material_index = min(
                        level[ch[0]] * ncol // max(self.depth, 1), ncol - 1)
            obj = bpy.data.objects.new("Collatz Tree", cu)
            context.collection.objects.link(obj)
            obj.location = context.scene.cursor.location
            for o in context.selected_objects:
                o.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            self.report({'INFO'}, f"{len(values):,} numbers to depth "
                        f"{level[-1]}; largest {max(values):,}")
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            lay.prop(self, 'depth')
            col = lay.column(align=True)
            col.prop(self, 'even_turn')
            col.prop(self, 'odd_turn')
            lay.prop(self, 'length_decay')
            lay.prop(self, 'twist')
            col = lay.column(align=True)
            col.prop(self, 'wave')
            if self.wave:
                col.prop(self, 'wave_period')
            col = lay.column(align=True)
            col.prop(self, 'radius')
            col.prop(self, 'taper')
            lay.prop(self, 'color_by')

    def _menu_func(self, context):
        self.layout.operator("curve.collatz_tree_add", icon='GRAPH')

    _classes = (CURVE_OT_collatz_tree_add,)

    ADD_MENU = True   # the Math Art extension menu sets this False

    def register():
        for c in _classes:
            bpy.utils.register_class(c)
        if ADD_MENU:
            bpy.types.VIEW3D_MT_curve_add.append(_menu_func)

    def unregister():
        if ADD_MENU:
            bpy.types.VIEW3D_MT_curve_add.remove(_menu_func)
        for c in reversed(_classes):
            bpy.utils.unregister_class(c)


def _selftest():
    values, parent, level = build_tree(30)
    if len(values) != 3518:
        raise AssertionError(f"depth 30 should hold 3518 numbers, got "
                             f"{len(values)}")
    if len(set(values)) != len(values):
        raise AssertionError("a number appears twice in the tree")
    # every node falls to its parent in one forward step
    for i in range(1, len(values)):
        if collatz_step(values[i]) != values[parent[i]]:
            raise AssertionError(f"{values[i]} does not map to its parent")
        if level[i] != level[parent[i]] + 1:
            raise AssertionError("level is not parent level + 1")
    # depth = forward steps to 1, checked directly on a sample
    for i in range(0, len(values), 37):
        n, steps = values[i], 0
        while n != 1:
            n, steps = collatz_step(n), steps + 1
        if steps != level[i]:
            raise AssertionError(f"{values[i]} takes {steps} steps, "
                                 f"tree says {level[i]}")
    # the chains cover every edge exactly once
    ch = chains(parent)
    edges = sorted((c[j], c[j + 1]) for c in ch for j in range(len(c) - 1))
    want = sorted((parent[i], i) for i in range(1, len(values)))
    if edges != want:
        raise AssertionError("chains do not partition the tree's edges")
    # planar without twist, finite and fitted
    P = layout(values, parent, level)
    if np.abs(P[:, 1]).max() > 1e-9:
        raise AssertionError("twist 0 should stay in the XZ plane")
    Pt = layout(values, parent, level, twist=20.0, wave=10.0)
    if np.abs(Pt[:, 1]).max() < 1e-3 or not np.all(np.isfinite(Pt)):
        raise AssertionError("twisted layout is planar or not finite")
    F, _ = fit(Pt)
    if abs(float(np.max(F.max(axis=0) - F.min(axis=0))) - 2.0) > 1e-9:
        raise AssertionError("fit does not reach a 2 m extent")
    print(f"collatz: {len(values)} numbers to depth 30, {len(ch)} chains")
    print("RESULT: OK")
