# Recursive rectangle dissection generator for Blender.
#
# Some rectangles cut exactly into smaller copies of themselves.  This
# generator recursively cuts one, then raises every piece as a block,
# so the pattern made by the sizes and orientations shows up as relief.
#
#   GOLDEN    -- McKenna's sqrt(phi) x 1 rectangle, r = sqrt(phi).  It
#                splits into three similar copies of three different
#                sizes, with no piece left over (unlike the familiar
#                golden rectangle, which sheds a square at every cut).
#                Scaled to r^5 x r^4 the copies are A = r^3 x r^4,
#                B = r x r^2 and C = r x 1.  Both side lengths add up
#                by the identity phi^2 = phi + 1, so the areas sum exactly.
#                Each copy can be laid in four ways (which of its corners
#                plays the parent's origin), so there are 4^3 = 64
#                distinct dissections, named like "A3 B3 C3"; n levels give
#                3^n tiles.
#                The lagged variant cuts by area instead of by level
#                (A, B and C lose one, three and four powers of phi), and
#                leaves only four tile sizes.  Their counts are
#                Fibonacci-flavoured: phi^18 = 714 phi^3 + 442 phi^2 +
#                714 phi + 441.
#   A_SPIRAL  -- the sqrt(2) x 1 rectangle of A-series paper, which
#                halves into two copies of itself.  Halving again only
#                one half at a time leaves the sheets A1, A2, A3, ...;
#                when each half is turned a quarter turn (rather than
#                mirrored), they wind into a spiral.
#
# Corner convention (McKenna, Fig. 3): a rectangle's corners are labelled
# 0-3 so that 0 -> 1 runs along its long side and 0 -> 2 along its short
# side.  Choosing corner k for a piece maps the parent's own frame onto
# the piece with its origin at corner k.
#
# References:
# - Douglas M. McKenna, "On a Better Golden Rectangle (That Is Not
#   61.8033...% Useless!)", Bridges 2018, 187-194 -- the sqrt(phi)
#   rectangle, its 64 subdivision symmetries and lagged subdivision.
# - Douglas M. McKenna, "Golden Escalante", JMM 2027 Art Exhibition --
#   the dissection built as a stepped relief.
# - Branko Grunbaum and G. C. Shephard, "Tilings and Patterns",
#   W. H. Freeman, 1987 -- Ammann's golden-bee tile, which the
#   sqrt(phi) rectangle contains.
# - ISO 216 -- the A-series paper sizes, whose sqrt(2) ratio survives
#   halving.

bl_info = {
    "name": "Rectangle Dissection",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Mesh > Math Art > Fractals > "
                "Rectangle Dissection",
    "description": "Rectangles cut recursively into similar copies of "
                   "themselves, raised as stepped blocks",
    "category": "Add Mesh",
}

import math

import numpy as np

try:
    import bpy
    from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                           IntProperty)
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


PHI = (1 + 5 ** 0.5) / 2
R_GOLD = PHI ** 0.5
R_A = 2 ** 0.5
MAX_TILES = 200_000


def golden_pieces():
    """McKenna's three pieces of the r x 1 rectangle (r = sqrt(phi)), as
    (corner0, corner1, corner2, area exponent in phi, name).  Corner 1 is
    along the piece's long side from corner 0, corner 2 along its short
    side.  Positions follow his Fig. 3 scaled by 1/r^4: A fills the left,
    B the upper right and C the lower right."""
    r = R_GOLD
    return [
        ((0.0, 1.0), (0.0, 0.0), (1 / r, 1.0), 1, "A"),
        ((r, r ** -4), (r, 1.0), (1 / r, r ** -4), 3, "B"),
        ((1 / r, 0.0), (r, 0.0), (1 / r, r ** -4), 4, "C"),
    ]


def a_series_pieces():
    """The two halves of the sqrt(2) x 1 rectangle (area exponent in
    2, which is 1 for each)."""
    h = R_A / 2
    return [
        ((0.0, 0.0), (0.0, 1.0), (h, 0.0), 1, "1"),
        ((h, 0.0), (h, 1.0), (R_A, 0.0), 1, "2"),
    ]


def piece_map(piece, k, R):
    """The affine map (M, t) of the parent's frame [0,R] x [0,1] onto
    `piece`, with the origin at the piece's corner k."""
    p = [np.asarray(c, float) for c in piece[:3]]
    p.append(p[1] + p[2] - p[0])
    o = p[k]
    X = (p[k ^ 1] - o) / R
    Y = p[k ^ 2] - o
    return np.column_stack([X, Y]), o


def dissect(mode='GOLDEN', depth=6, corners=(0, 0, 0), lag=False,
            max_tiles=MAX_TILES):
    """Leaf tiles of the dissection.

    Returns (R, tiles); each tile is (M, t, level, size, piece) with the
    tile = M [0,R]x[0,1] + t, level its depth in the tree, size its area
    exponent (area = R * base^-size, base phi or 2), piece the name of
    the last cut that made it.  GOLDEN with lag cuts until the area
    budget `depth` is spent; otherwise every branch goes `depth` levels
    (A_SPIRAL continues only in the second half)."""
    if mode == 'GOLDEN':
        R, pieces = R_GOLD, golden_pieces()
    else:
        R, pieces = R_A, a_series_pieces()
    local = [piece_map(pc, corners[i] % 4, R) for i, pc in enumerate(pieces)]
    tiles = []
    stack = [(np.eye(2), np.zeros(2), 0, 0, "")]
    while stack:
        M, t, lev, size, name = stack.pop()
        if lag and mode == 'GOLDEN':
            leaf = size >= depth
        else:
            leaf = lev >= depth
        if mode == 'A_SPIRAL' and name == "1":
            leaf = True
        if leaf:
            tiles.append((M, t, lev, size, name))
            if len(tiles) > max_tiles:
                raise ValueError(f"over {max_tiles:,} tiles; lower the depth")
            continue
        for (Ml, tl), pc in zip(local, pieces):
            stack.append((M @ Ml, M @ tl + t, lev + 1, size + pc[3], pc[4]))
    return R, tiles


def tile_corners(R, M, t):
    """The tile's four corners, counter-clockwise."""
    C = np.array([(0, 0), (R, 0), (R, 1), (0, 1)], float)
    P = C @ M.T + t
    # orientation-reversing maps flip the winding
    if np.linalg.det(M) < 0:
        P = P[::-1]
    return P


def symmetry_name(corners):
    """McKenna's name for a layout, e.g. "A0 B1 C3"."""
    return " ".join(f"{n}{c % 4}" for n, c in zip("ABC", corners))


def block_mesh(R, tiles, height='SIZE', relief=0.1, block=0.03, gap=0.004,
               base=0.0, size=2.0):
    """Every tile as a closed box, the whole fitted to `size` and
    centred.  Returns (V, faces, tile_index_per_face).  Heights:
    SIZE -- larger tiles stand taller; DEPTH -- deeper tiles taller;
    FLAT -- all the same."""
    quads = np.array([tile_corners(R, M, t) for M, t, *_ in tiles])
    lo = quads.reshape(-1, 2).min(axis=0)
    hi = quads.reshape(-1, 2).max(axis=0)
    s = size / float(np.max(hi - lo))
    quads = (quads - 0.5 * (lo + hi)) * s
    # inset each tile by the gap (at most a quarter of its short side)
    out_q = []
    for q in quads:
        c = q.mean(axis=0)
        e1, e2 = q[1] - q[0], q[3] - q[0]
        a, b = np.linalg.norm(e1), np.linalg.norm(e2)
        g = min(gap, 0.25 * min(a, b))
        u, v = e1 / a, e2 / b
        half_a, half_b = 0.5 * a - g, 0.5 * b - g
        out_q.append(np.array([c - half_a * u - half_b * v,
                               c + half_a * u - half_b * v,
                               c + half_a * u + half_b * v,
                               c - half_a * u + half_b * v]))
    if height == 'SIZE':
        key = np.array([-tl[3] for tl in tiles], float)
    elif height == 'DEPTH':
        key = np.array([tl[2] for tl in tiles], float)
    else:
        key = np.zeros(len(tiles))
    span = key.max() - key.min()
    z = block + relief * ((key - key.min()) / span if span > 0 else 0 * key)
    V, F, owner = [], [], []
    for i, (q, h) in enumerate(zip(out_q, z)):
        b0 = len(V)
        for p in q:
            V.append((p[0], p[1], 0.0))
        for p in q:
            V.append((p[0], p[1], h))
        F.append((b0 + 3, b0 + 2, b0 + 1, b0))          # bottom
        F.append((b0 + 4, b0 + 5, b0 + 6, b0 + 7))      # top
        for j in range(4):
            jn = (j + 1) % 4
            F.append((b0 + j, b0 + jn, b0 + 4 + jn, b0 + 4 + j))
        owner.extend([i] * 6)
    if base > 0:
        b0 = len(V)
        w = 0.5 * (hi - lo) * s
        rect = [(-w[0], -w[1]), (w[0], -w[1]), (w[0], w[1]), (-w[0], w[1])]
        for x, y in rect:
            V.append((x, y, -base))
        for x, y in rect:
            V.append((x, y, 0.0))
        F.append((b0 + 3, b0 + 2, b0 + 1, b0))
        F.append((b0 + 4, b0 + 5, b0 + 6, b0 + 7))
        for j in range(4):
            jn = (j + 1) % 4
            F.append((b0 + j, b0 + jn, b0 + 4 + jn, b0 + 4 + j))
        owner.extend([-1] * 6)
    return np.array(V), F, owner


if _IN_BLENDER:

    # warm ochres and terracottas, an escalante palette; slate base
    _PALETTE = ((0.95, 0.75, 0.30), (0.85, 0.50, 0.20), (0.60, 0.28, 0.15),
                (0.35, 0.45, 0.55), (0.75, 0.70, 0.60), (0.45, 0.25, 0.35))
    _BASE = (0.15, 0.15, 0.17)

    def _material(name, rgb):
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name)
            mat.diffuse_color = (*rgb, 1.0)
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.6
        return mat

    class MESH_OT_rectangle_dissection_add(bpy.types.Operator):
        """Add a rectangle cut recursively into smaller similar copies
        of itself -- McKenna's golden rectangle or A-series paper --
        raised as stepped blocks"""
        bl_idname = "mesh.rectangle_dissection_add"
        bl_label = "Rectangle Dissection"
        bl_options = {'REGISTER', 'UNDO'}

        mode: EnumProperty(
            name="Rectangle",
            items=[('GOLDEN', "Root-Phi (Three Copies)",
                    "McKenna's sqrt(phi) x 1 rectangle, which splits into "
                    "three similar copies of three different sizes"),
                   ('A_SPIRAL', "A-Series Spiral",
                    "A-series paper (sqrt(2) x 1) halved, then one half "
                    "halved again, and so on, so the sheets wind into a "
                    "spiral")],
            default='GOLDEN',
            description="Which self-similar rectangle to cut")
        depth: IntProperty(
            name="Levels", default=6, min=0, max=16,
            description="How many times each piece is cut again")
        lag: BoolProperty(
            name="Equalize Sizes", default=False,
            description="Root-phi: cut each piece until its area falls "
                        "below a common size instead of a fixed number of "
                        "times, leaving only four sizes of tile (McKenna's "
                        "lagged subdivision)")
        corner_a: IntProperty(
            name="Large Piece Corner", default=0, min=0, max=3,
            description="Root-phi: which corner of the largest piece "
                        "takes the parent's origin (one of four layouts)")
        corner_b: IntProperty(
            name="Middle Piece Corner", default=1, min=0, max=3,
            description="Root-phi: which corner of the middle piece "
                        "takes the parent's origin")
        corner_c: IntProperty(
            name="Small Piece Corner", default=3, min=0, max=3,
            description="Root-phi: which corner of the smallest piece "
                        "takes the parent's origin")
        corner_h2: IntProperty(
            name="Half Corner", default=1, min=0, max=3,
            description="A-series: which corner of the half that is cut "
                        "again takes the parent's origin.  1 and 2 turn it "
                        "a quarter turn and wind a spiral; 0 and 3 mirror "
                        "it, and the sheets march off to one side")
        height: EnumProperty(
            name="Height",
            items=[('SIZE', "By Size", "Larger tiles stand taller"),
                   ('DEPTH', "By Depth",
                    "Tiles cut more times stand taller, a staircase"),
                   ('FLAT', "Flat", "All tiles the same height")],
            default='SIZE',
            description="What sets each block's height")
        relief: FloatProperty(
            name="Relief Height", default=0.12, min=0.0, max=1.0,
            description="Height difference between the lowest and "
                        "tallest blocks")
        block: FloatProperty(
            name="Block Height", default=0.03, min=0.001, max=0.5,
            description="Height of the lowest blocks")
        gap: FloatProperty(
            name="Gap", default=0.004, min=0.0, max=0.05,
            description="Inset of each block from its neighbours")
        base: FloatProperty(
            name="Base Thickness", default=0.02, min=0.0, max=0.2,
            description="Slab under all the blocks (0 for loose blocks)")
        color_by: EnumProperty(
            name="Color",
            items=[('PIECE', "Piece",
                    "By which piece of its parent each tile is (largest "
                    "lightest)"),
                   ('ORIENTATION', "Orientation",
                    "By whether each tile lies lengthwise or crosswise, "
                    "and whether it is mirrored"),
                   ('SIZE', "Size", "By tile size")],
            default='ORIENTATION',
            description="How the blocks are coloured")

        def _corners(self):
            if self.mode == 'GOLDEN':
                return (self.corner_a, self.corner_b, self.corner_c)
            return (self.corner_h2, self.corner_h2)

        def execute(self, context):
            corners = self._corners()
            depth = self.depth
            if self.mode == 'GOLDEN' and self.lag:
                depth = 2 * self.depth + 3     # area budget in powers of phi
            try:
                R, tiles = dissect(self.mode, depth, corners,
                                   self.lag and self.mode == 'GOLDEN')
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            V, F, owner = block_mesh(R, tiles, self.height, self.relief,
                                     self.block, self.gap, self.base)
            if self.color_by == 'PIECE':
                names = sorted({tl[4] for tl in tiles})
                cls = [names.index(tl[4]) for tl in tiles]
            elif self.color_by == 'SIZE':
                sizes = sorted({tl[3] for tl in tiles})
                cls = [sizes.index(tl[3]) for tl in tiles]
            else:
                cls = []
                for M, *_ in tiles:
                    along = abs(M[0, 0]) > abs(M[1, 0])
                    cls.append(2 * int(along) + int(np.linalg.det(M) < 0))
            ncls = max(cls) + 1 if cls else 1
            me = bpy.data.meshes.new("Rectangle Dissection")
            me.from_pydata(V.tolist(), [], F)
            for k in range(ncls):
                me.materials.append(_material(
                    f"Dissection {k + 1}", _PALETTE[k % len(_PALETTE)]))
            me.materials.append(_material("Dissection Base", _BASE))
            mat_idx = [cls[o] % ncls if o >= 0 else ncls for o in owner]
            me.polygons.foreach_set('material_index', mat_idx)
            me.update()
            obj = bpy.data.objects.new("Rectangle Dissection", me)
            context.collection.objects.link(obj)
            obj.location = context.scene.cursor.location
            for o in context.selected_objects:
                o.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            msg = f"{len(tiles):,} tiles"
            if self.mode == 'GOLDEN':
                msg += f"; layout {symmetry_name(corners)}"
            if self.mode == 'GOLDEN' and self.lag:
                counts = {}
                for tl in tiles:
                    counts[tl[3]] = counts.get(tl[3], 0) + 1
                msg += "; sizes " + " + ".join(
                    str(counts[k]) for k in sorted(counts))
            self.report({'INFO'}, msg)
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            lay.prop(self, 'mode')
            lay.prop(self, 'depth')
            col = lay.column(align=True)
            if self.mode == 'GOLDEN':
                lay.prop(self, 'lag')
                col = lay.column(align=True)
                col.prop(self, 'corner_a')
                col.prop(self, 'corner_b')
                col.prop(self, 'corner_c')
            else:
                col.prop(self, 'corner_h2')
            lay.prop(self, 'height')
            col = lay.column(align=True)
            col.prop(self, 'relief')
            col.prop(self, 'block')
            col.prop(self, 'gap')
            col.prop(self, 'base')
            lay.prop(self, 'color_by')

    def _menu_func(self, context):
        self.layout.operator("mesh.rectangle_dissection_add",
                             icon='MESH_PLANE')

    _classes = (MESH_OT_rectangle_dissection_add,)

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


def _area(R, M):
    return R * abs(np.linalg.det(M))


def _selftest():
    r = R_GOLD
    # the defining identities
    if abs(r ** 4 - r ** 2 - 1) > 1e-12 or abs(r ** 5 - r ** 3 - r) > 1e-12:
        raise AssertionError("r^4 = r^2 + 1 fails")
    # every child is similar to its parent, and the pieces tile it
    for mode, R in (('GOLDEN', R_GOLD), ('A_SERIES', R_A)):
        pieces = golden_pieces() if mode == 'GOLDEN' else a_series_pieces()
        for pc in pieces:
            for k in range(4):
                M, t = piece_map(pc, k, R)
                # M = s * orthogonal: columns orthogonal, equal norms
                sv = np.linalg.svd(M, compute_uv=False)
                if abs(sv[0] - sv[1]) > 1e-12 or abs(M[:, 0] @ M[:, 1]) > 1e-12:
                    raise AssertionError(f"{mode} piece {pc[4]} frame {k} "
                                         "is not a similarity")
                base = PHI if mode == 'GOLDEN' else 2.0
                want = base ** -pc[3]
                if abs(abs(np.linalg.det(M)) - want) > 1e-12:
                    raise AssertionError(f"{mode} piece {pc[4]} has the "
                                         "wrong area")
        total = sum(base ** -pc[3] for pc in pieces)
        if abs(total - 1) > 1e-12:
            raise AssertionError(f"{mode} piece areas sum to {total}")
    # n levels: 3^n tiles whose areas sum to the whole, inside the parent,
    # with no overlaps (point sampling)
    for corners in ((0, 0, 0), (3, 3, 3), (0, 1, 3), (2, 1, 3)):
        R, tiles = dissect('GOLDEN', 5, corners)
        if len(tiles) != 3 ** 5:
            raise AssertionError("wrong tile count")
        area = sum(_area(R, M) for M, *_ in tiles)
        if abs(area - R) > 1e-9:
            raise AssertionError(f"areas sum to {area}, not {R}")
        rng = np.random.default_rng(1)
        pts = rng.random((400, 2)) * (R, 1)
        hits = np.zeros(len(pts), int)
        for M, t, *_ in tiles:
            uv = np.linalg.solve(M, (pts - t).T).T
            hits += ((uv[:, 0] > -1e-12) & (uv[:, 0] < R + 1e-12) &
                     (uv[:, 1] > -1e-12) & (uv[:, 1] < 1 + 1e-12))
        if not np.all(hits == 1):
            raise AssertionError(f"layout {corners}: tiles overlap or leave "
                                 "gaps")
    # McKenna's lagged count: phi^18 = 714 phi^3 + 442 phi^2 + 714 phi + 441
    R, tiles = dissect('GOLDEN', 15, (0, 2, 3), lag=True)
    counts = {}
    for tl in tiles:
        counts[tl[3]] = counts.get(tl[3], 0) + 1
    got = [counts[k] for k in sorted(counts)]
    if got != [714, 442, 714, 441]:
        raise AssertionError(f"lagged sizes {got}, McKenna has "
                             "714 + 442 + 714 + 441")
    # A-series spiral: n + 1 sheets, areas summing to the whole, and with
    # a quarter-turn corner the cut half turns, so successive sheets
    # alternate lengthwise and crosswise
    R, tiles = dissect('A_SPIRAL', 8, (1, 1))
    if len(tiles) != 9:
        raise AssertionError("the A-series spiral should have 9 sheets")
    if abs(sum(_area(R, M) for M, *_ in tiles) - R) > 1e-9:
        raise AssertionError("spiral sheet areas do not sum to the whole")
    for M, *_ in tiles:
        if np.linalg.det(M) < 0:
            raise AssertionError("quarter-turn spiral contains a mirror")
    V, F, owner = block_mesh(R, tiles, 'DEPTH', base=0.02)
    if abs(np.ptp(V[:, 0]) - 2.0) > 1e-9 or not np.all(np.isfinite(V)):
        raise AssertionError("block mesh is not fitted to 2 m")
    print("rectangle dissection: identities, similarity, tiling, "
          "McKenna's 714+442+714+441")
    print("RESULT: OK")
