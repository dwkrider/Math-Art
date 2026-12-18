
# Algebraic Surface Generator for Blender
#
# Classical algebraic surfaces -- celebrated cubics, quartics,
# quintics and sextics -- built as implicit level sets f(x,y,z) = 0
# and meshed with the marching-tetrahedra extractor from the sibling
# Minimal Surface Toolkit module.
#
#   Clebsch diagonal cubic   (all 27 lines are real)
#   Cayley nodal cubic       (4 nodes -- the maximum for a cubic)
#   Kummer quartic           (16 nodes at the generic parameter)
#   Barth sextic             (65 nodes -- the maximum for a sextic)
#   Togliatti quintic        (31 nodes -- the maximum for a quintic)
#   Taubin heart, Ding-dong, Chmutov sextic, Tangle cube
#   Monkey saddle           (n-fold: z = Re((x+iy)^n), n = 3 classic)
#
# plus the sixty-three named surfaces of Herwig Hauser's gallery --
# Zitrus, Seepferdchen, Kreuz, Himmel und Hoelle and the rest -- which
# are chosen for their shapes rather than their theorems and several of
# which are deliberately singular (Kreuz is xyz = 0, three planes).
# A Family dropdown picks the group; the Preset list is filtered to it,
# because one flat enum of eighty entries is unusable.
#
# For the polynomial presets the generator can also analyse the
# surface's singularities, using numerical algebraic geometry. It finds
# every complex solution of grad f = 0 by homotopy continuation, then
# keeps the real ones and sorts them by their Hessian into nodes,
# isolated points and cusps; paths that end at a singular solution are
# finished by the Cauchy endgame. Singular curves, such as the Whitney
# umbrella's handle, are excluded from the count, and for the presets
# they are traced through slices of the singular set. The nodes are
# rebuilt as exact cone apices. Optional markers can be placed on them.
# The real pieces between the nodes are labelled, so they can be coloured
# by piece, by look-alike class or by bounded versus clipped. Real
# curves and isolated points too thin to mesh are drawn as curves and
# spheres. An optional completeness check solves the Fritz John
# critical-point system of the distance from a centre. It yields a
# witness point on every real piece, which is checked against the mesh.
# Ball-clipped presets are cut exactly at the sphere, and Solidify
# switches to its non-manifold mode at the nodes.
#
# Materials are a plain palette; rendering is left to Blender.
#
# References:
# - Clebsch diagonal cubic: A. Clebsch (1871). Cayley nodal cubic:
#   A. Cayley (1869). Kummer quartic: E. E. Kummer (1864).
# - Barth sextic (65 nodes): W. Barth (1996). Togliatti quintic
#   (31 nodes): E. G. Togliatti (1940). Chmutov surfaces:
#   S. V. Chmutov. Heart surface after G. Taubin (1994).
# - N-fold monkey saddles z = rho^n cos(n*phi) = Re((x+iy)^n) are the
#   graphs of the degree-n harmonic polynomials (real parts of the
#   holomorphic w^n); n = 2 is the ordinary saddle, n = 3 the
#   classic monkey saddle z = x^3 - 3xy^2. Ceramic renditions of
#   these saddle sheets recur in Robert Fathauer's mathematical
#   ceramics (his n-fold saddle forms).
# - The Hauser family: H. Hauser, "Bildergalerie algebraischer
#   Flaechen", Universitaet Wien -- equations transcribed from the
#   gallery captions; see the _HAUSER block in
#   math_art/surfaces/algebraic.py for the per-row provenance and
#   for the four surfaces the gallery names but gives no equation.
# - Singular points and real pieces: D. J. Bates, J. D. Hauenstein,
#   A. J. Sommese and C. W. Wampler, "Numerically Solving Polynomial
#   Systems with Bertini", SIAM (2013); A. J. Sommese and C. W.
#   Wampler, "The Numerical Solution of Systems of Polynomials Arising
#   in Engineering and Science", World Scientific (2005);
#   J. D. Hauenstein, "Numerically computing real points on algebraic
#   sets", Acta Appl. Math. 125 (2013) 105-119; D. A. Brake et al.,
#   "Algorithm 976: Bertini_real", ACM TOMS 44(1) (2017). See
#   math_art/surfaces/singular_points.py.
# - Singular endpoints and singular curves: A. P. Morgan, A. J. Sommese
#   and C. W. Wampler, "Computing singular solutions to nonlinear
#   analytic systems", Numer. Math. 58 (1991) 669-684 (the Cauchy
#   endgame); A. J. Sommese, J. Verschelde and C. W. Wampler,
#   "Numerical decomposition of the solution sets of polynomial systems
#   into irreducible components", SIAM J. Numer. Anal. 38(6) (2001)
#   2022-2046. See math_art/surfaces/singular_curves.py.
# - Barth decic (345 nodes; 300 in the affine chart): W. Barth (1996),
#   as cut at radius 2 by S. Amethyst's "Candygem Barth Decic".

bl_info = {
    "name": "Algebraic Surface Generator",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Mesh > Algebraic Surface",
    "description": "Classical algebraic surfaces (Clebsch, Cayley, "
                   "Kummer, Barth, Togliatti, ...) as implicit level "
                   "sets meshed by marching tetrahedra, with exact "
                   "nodes, singular-point markers and piece colouring",
    "category": "Add Mesh",
}
import numpy as np

try:
    from . import rim_curve as _rim
except ImportError:  # flat import outside the package
    import rim_curve as _rim

# The mathematics lives in the sibling `surfaces` engine package;
# this module is the Blender layer over it.
try:
    from .surfaces.algebraic import (
        PRESETS, build_algebraic, build_algebraic_analysed,
        boundary_loops, FAMILIES,
        SURFACE_FAMILY, HAUSER_EQUATION, FAMILY_RESOLUTION,
        FAMILY_RESOLUTION_DEFAULT, preset_params)
except ImportError:  # flat import outside the package
    from surfaces.algebraic import (
        PRESETS, build_algebraic, build_algebraic_analysed,
        boundary_loops, FAMILIES,
        SURFACE_FAMILY, HAUSER_EQUATION, FAMILY_RESOLUTION,
        FAMILY_RESOLUTION_DEFAULT, preset_params)


def _icosphere(subdiv=2):
    """Unit icosphere (verts, tris) for the singular-point markers."""
    t = (1.0 + 5 ** 0.5) / 2.0
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
         (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
         (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
         (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(subdiv):
        mid = {}
        F2 = []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = V[a] + V[b]
                V.append(p / np.linalg.norm(p))
                mid[k] = len(V) - 1
            return mid[k]
        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    return np.array(V), np.array(F, np.int64)


def _marker_mesh(points, radii, subdiv=2):
    """One mesh holding a sphere at each point, with its own radius."""
    sv, sf = _icosphere(subdiv)
    P = np.asarray(points, float).reshape(-1, 3)
    R = np.broadcast_to(np.asarray(radii, float), (len(P),))
    V = (P[:, None, :] + R[:, None, None] * sv[None]).reshape(-1, 3)
    F = (sf[None] + (np.arange(len(P)) * len(sv))[:, None, None]) \
        .reshape(-1, 3)
    return V, F








# ==========================================================================
# Implicit fields
# ==========================================================================
# Each field takes numpy sample grids x, y, z plus the Kummer
# parameter mu (ignored by every preset except the Kummer quartic)
# and returns f on the grid; the surface is the zero level set.

























# ==========================================================================
# Blender layer
# ==========================================================================

try:
    import bpy
    from bpy.props import (IntProperty, FloatProperty, EnumProperty,
                           BoolProperty)
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


if _IN_BLENDER:

    def _new_object(context, name, verts, faces, smooth=True):
        me = bpy.data.meshes.new(name)
        F = np.asarray(faces)
        if F.ndim == 2 and F.shape[1] == 3 and F.dtype.kind in 'iu':
            # all-triangle numpy fast path: foreach_set builds the mesh
            # in bulk.  from_pydata converts every vertex and face
            # through a Python tuple, which at the triangle counts the
            # adaptive extractor produces (millions) took longer than
            # extracting the surface itself.
            V = np.ascontiguousarray(np.asarray(verts, dtype=np.float64))
            me.vertices.add(len(V))
            me.vertices.foreach_set('co', V.ravel())
            me.loops.add(F.size)
            me.loops.foreach_set('vertex_index',
                                 np.ascontiguousarray(F, dtype=np.int32)
                                 .ravel())
            me.polygons.add(len(F))
            me.polygons.foreach_set(
                'loop_start', np.arange(0, F.size, 3, dtype=np.int32))
            me.polygons.foreach_set(
                'loop_total', np.full(len(F), 3, dtype=np.int32))
            me.update(calc_edges=True)
        else:
            me.from_pydata([tuple(v) for v in np.asarray(verts)], [],
                           [tuple(int(i) for i in f) for f in faces])
        me.validate(clean_customdata=True)
        me.polygons.foreach_set('use_smooth',
                                [smooth] * len(me.polygons))
        me.update()
        obj = bpy.data.objects.new(name, me)
        context.collection.objects.link(obj)
        obj.location = context.scene.cursor.location
        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return obj

    def _set_surface_normals(me, normals):
        """Shade with the surface's exact normals (grad F) instead of the
        ones Blender averages from the triangles, which at a node mix
        the two nappes of the cone into a dark smear across its fan.
        Corners whose vertex has no normal (a node's apex: zero vector)
        take their own face's.  Skipped if the mesh no longer matches
        the vertex list (validation dropped something)."""
        N = np.asarray(normals, dtype=np.float64)
        if N.ndim != 2 or len(N) != len(me.vertices) or not len(N):
            return
        nl = len(me.loops)
        vi = np.empty(nl, dtype=np.int32)
        me.loops.foreach_get('vertex_index', vi)
        L = N[vi]
        bad = ~np.any(L != 0.0, axis=1)
        if bad.any():
            pn = np.empty(3 * len(me.polygons))
            me.polygons.foreach_get('normal', pn)
            pn = pn.reshape(-1, 3)
            ls = np.empty(len(me.polygons), dtype=np.int32)
            me.polygons.foreach_get('loop_start', ls)
            tot = np.empty(len(me.polygons), dtype=np.int32)
            me.polygons.foreach_get('loop_total', tot)
            poly_of = np.repeat(np.arange(len(me.polygons)), tot)
            L[bad] = pn[poly_of[bad]]
        me.normals_split_custom_set(L)

    def _split_by_material(context, obj, smooth):
        """Split a triangle mesh into one object per material in use.
        `obj` keeps the faces of the first; each other material gets a
        new object parented to `obj` (so a live rebuild replaces it with
        the rest of the group), carrying its faces, that one material
        and its corner normals.  Returns the new objects."""
        me = obj.data
        nf = len(me.polygons)
        mat_i = np.empty(nf, dtype=np.int32)
        me.polygons.foreach_get('material_index', mat_i)
        used = np.unique(mat_i)
        if len(used) < 2:
            return []
        V = np.empty(3 * len(me.vertices))
        me.vertices.foreach_get('co', V)
        V = V.reshape(-1, 3)
        vi = np.empty(len(me.loops), dtype=np.int32)
        me.loops.foreach_get('vertex_index', vi)
        if len(vi) != 3 * nf:
            return []                       # not all triangles
        T = vi.reshape(-1, 3)
        CN = None
        if smooth and me.has_custom_normals:
            CN = np.empty(3 * len(me.loops))
            me.corner_normals.foreach_get('vector', CN)
            CN = CN.reshape(-1, 3, 3)
        mats = list(me.materials)

        def build(k, name):
            sel = mat_i == k
            Tk = T[sel]
            keep, Tn = np.unique(Tk, return_inverse=True)
            ob = _new_object(context, name, V[keep], Tn.reshape(-1, 3),
                             smooth=smooth)
            mk = ob.data
            if mats[k] is not None:
                mk.materials.append(mats[k])
            if CN is not None and len(mk.loops) == 3 * len(Tk):
                mk.normals_split_custom_set(CN[sel].reshape(-1, 3))
            return ob

        made = []
        for k in used[1:]:
            name = mats[k].name if mats[k] is not None else                 "%s %d" % (obj.name, k + 1)
            ob = build(int(k), name)
            ob.parent = obj
            ob.location = (0.0, 0.0, 0.0)
            made.append(ob)
        # the root keeps the first color: swap in a mesh of its faces
        first = build(int(used[0]), obj.name + " tmp")
        old = obj.data
        name = old.name
        obj.data = first.data
        bpy.data.objects.remove(first)
        bpy.data.meshes.remove(old)
        obj.data.name = name
        return made

    def _principled(name, rgb, metallic=0.0, roughness=0.5):
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*rgb, 1.0)
        mat.use_nodes = True
        node = mat.node_tree.nodes.get("Principled BSDF")
        if node:
            node.inputs["Base Color"].default_value = (*rgb, 1.0)
            node.inputs["Metallic"].default_value = metallic
            node.inputs["Roughness"].default_value = roughness
        return mat

    def _add_palette(obj, label, n, names=None):
        """n evenly spread hues as material slots 0..n-1."""
        import colorsys
        for k in range(n):
            rgb = colorsys.hsv_to_rgb((k * 0.61803398875) % 1.0, 0.65,
                                      0.92)
            tag = names[k] if names and k < len(names) else "P%d" % (k + 1)
            obj.data.materials.append(
                _principled("%s %s" % (label, tag), rgb))

    def _gold_material():
        mat = bpy.data.materials.get("Math Art Node Gold")
        if mat is None:
            mat = _principled("Math Art Node Gold", (1.0, 0.766, 0.336),
                              metallic=1.0, roughness=0.25)
        return mat

    def _add_real_curves(context, parent, label, segments, radius):
        """The surface's real curves as one poly-curve object, beveled
        into a thin tube and parented to the surface."""
        cu = bpy.data.curves.new(label + " Real Curves", 'CURVE')
        cu.dimensions = '3D'
        cu.bevel_depth = radius
        cu.bevel_resolution = 3
        for seg in segments:
            sp = cu.splines.new('POLY')
            sp.points.add(len(seg) - 1)
            for k, p in enumerate(seg):
                sp.points[k].co = (float(p[0]), float(p[1]),
                                   float(p[2]), 1.0)
        ob = bpy.data.objects.new(label + " Real Curves", cu)
        context.collection.objects.link(ob)
        ob.parent = parent
        ob.data.materials.append(_gold_material())
        return ob

    # Preset lists, built once: the full union and one list per family.
    # An enum whose items come from a callback cannot carry a static
    # default, so CLEBSCH stays the effective default by being first in
    # PRESETS -- keep it there.
    _PRESET_ITEMS_ALL = [
        (k, v[0], HAUSER_EQUATION.get(k, v[0])) for k, v in PRESETS.items()]
    _PRESET_ITEMS_FAM = {}
    for _k, _v in PRESETS.items():
        _PRESET_ITEMS_FAM.setdefault(
            SURFACE_FAMILY.get(_k, 'CLASSICAL'), []).append(
                (_k, _v[0], HAUSER_EQUATION.get(_k, _v[0])))
    _FAMILY_ITEMS = [
        (f, lab, "%s (%d surfaces)" % (lab, len(_PRESET_ITEMS_FAM.get(f, ()))))
        for f, lab in FAMILIES if _PRESET_ITEMS_FAM.get(f)]

    def _preset_items(self, context):
        # Fall back to the FULL union whenever there is no UI area
        # (context None, or a background/scripted call).  Scripted use
        # -- mesh.algebraic_surface_add(preset='KREUZ') -- and the
        # headless icon/doc renders must not be filtered out by the
        # family, and the stored enum index has to map against the same
        # list on both set and get.
        if context is None or getattr(context, 'area', None) is None:
            return _PRESET_ITEMS_ALL
        return _PRESET_ITEMS_FAM.get(self.family, _PRESET_ITEMS_ALL)

    def _family_default(fam):
        """First preset of a family, and the resolution it wants."""
        items = _PRESET_ITEMS_FAM.get(fam) or _PRESET_ITEMS_ALL
        return items[0][0], FAMILY_RESOLUTION.get(
            fam, FAMILY_RESOLUTION_DEFAULT)

    def _sync_params(op, key):
        """Load a preset's declared defaults into the shared slots.

        Without this, switching from one member of a family to another
        would leave the previous member's coefficients in place and
        silently build a surface that is neither.
        """
        for attr, _lab, kind, dflt, _lo, _hi, _d in preset_params(key):
            v = int(dflt) if kind == 'INT' else float(dflt)
            if getattr(op, attr, None) != v:
                setattr(op, attr, v)

    def _on_preset_change(self, context):
        _sync_params(self, self.preset)

    def _on_family_change(self, context):
        """Switching family must move `preset` with it.

        A dynamic enum stores an INDEX into whatever list the items
        callback last returned, so after the list is swapped the old
        index either points at an unrelated surface or at nothing --
        which is how `PRESETS[self.preset]` came to raise a KeyError on
        an empty string.  Landing on the family's first entry is both
        the fix and the obvious behaviour.

        The resolution moves with it, to whatever the incoming family
        asks for -- overwriting a hand-set value, which is the intent,
        since a family switch is a change of subject.  Every family
        wants the same 120 today, so this is currently a no-op; it stays
        because the per-family override is the right place to put a
        surface that turns out to need more.
        """
        key, res = _family_default(self.family)
        if self.preset != key:
            self.preset = key
        if self.resolution != res:
            self.resolution = res
        _sync_params(self, key)


    class MESH_OT_algebraic_surface_add(bpy.types.Operator):
        """Add a classical algebraic surface (implicit level set
        meshed by marching tetrahedra). Pick a Family, then a Preset
        within it."""
        bl_idname = "mesh.algebraic_surface_add"
        bl_label = "Algebraic Surface"
        bl_options = {'REGISTER', 'UNDO'}

        family: EnumProperty(
            name="Family",
            items=_FAMILY_ITEMS,
            default='CLASSICAL',
            update=_on_family_change,
            description="Which group of surfaces to choose from; "
                        "filters the Preset list")
        preset: EnumProperty(
            name="Preset",
            items=_preset_items,
            update=_on_preset_change,
            description="The surface to build; the tooltip gives its "
                        "defining equation where one is printed")
        resolution: IntProperty(
            name="Resolution", default=FAMILY_RESOLUTION_DEFAULT,
            min=16, max=256,
            description="Base sample grid per axis -- it decides what "
                        "the extractor FINDS, so thin sheets or small "
                        "components need it raised. How finely the "
                        "surface is then meshed is Refinement's job: "
                        "cells near the surface are subdivided that "
                        "many times beyond this grid")
        refine: IntProperty(
            name="Refinement", default=1, min=0, max=3,
            description="Extra subdivision rounds applied only to the "
                        "cells the surface passes near, each doubling "
                        "the effective resolution there at a cost that "
                        "grows with surface area, not volume. Nodes "
                        "and cusps sharpen accordingly; triangle "
                        "count roughly quadruples per step")
        thin_layers: BoolProperty(
            name="Thin Layers", default=False,
            description="Also mesh sheets that run closer together "
                        "than a sampling cell, which the plain sampling "
                        "cannot see -- such as between the flat nodes of "
                        "the van Straten octics, where whole patches "
                        "otherwise go missing. Meshing takes typically "
                        "one and a half to two and a half times as long")
        scale: FloatProperty(
            name="Scale", default=1.0, min=0.01, max=100.0,
            description="Overall size of the result")
        # The parameterised presets declare what they take in
        # `PRESET_PARAMS`, and these are the slots that carry it.  The
        # LABEL each is drawn under is the declaring row's, so adding a
        # parameterised surface is a table row rather than another
        # branch here.  The RANGE is not: a property's limits are fixed
        # at registration and cannot be retuned per preset, so each slot
        # carries the widest range any family that uses it needs, and
        # the table's own lo/hi document the intent rather than binding
        # the widget.  `mu` and `fold` keep their own names because they
        # were already public API for scripted calls.
        mu: FloatProperty(
            name="Node Sharpness", default=1.3, min=1.05, max=2.0,
            description="Kummer quartic parameter (node sharpness)")
        fold: IntProperty(
            name="Folds", default=3, min=2, max=8,
            description="Saddle fold count: 2 = ordinary saddle, "
                        "3 = monkey saddle, higher = n-fold saddles")
        k0: FloatProperty(name="k", default=0.0, min=-40.0, max=40.0,
                          step=10, description="Family coefficient")
        k1: FloatProperty(name="k'", default=0.0, min=-40.0, max=40.0,
                          step=10, description="Family coefficient")
        k2: FloatProperty(name="k''", default=0.0, min=-100.0,
                          max=100.0, step=10,
                          description="Family coefficient")
        k3: FloatProperty(name="k'''", default=0.0, min=-200.0,
                          max=200.0, step=10,
                          description="Family coefficient")
        size: FloatProperty(
            name="Size", default=1.0, min=0.05, max=10.0,
            description="The length the family's coefficients are "
                        "measured against; it changes how much of the "
                        "surface the clip ball shows, not the size of "
                        "the finished object")
        # Slots for presets whose parameters do NOT fit the shared
        # k0..k3 / size / mu / fold pool, because their builder takes
        # them under its own keyword names.
        #
        # WHY THESE HAD TO BE ADDED.  `_sync_params` calls
        # `setattr(op, attr, ...)` and `draw` calls `lay.prop(self,
        # attr)` for every row a preset declares, so a `PRESET_PARAMS`
        # attr that is not a registered property here is not a
        # "parameter that falls back to its default" -- it is a preset
        # that cannot be drawn and cannot be driven.  Four presets
        # shipped in exactly that state (Endrass family, the septic
        # with 16 triple points, the Fresnel wave surface, the Darboux
        # cyclide); the module self-test missed it because it calls the
        # builder directly and never goes through the operator, and the
        # database's drive stage is what caught it.
        #
        # So the rule when adding a parameterised preset is: reuse a
        # shared slot if the builder can take the parameter under that
        # slot's name, and otherwise declare the slot HERE as well as in
        # the table. Declaring it in only one of the two places is the
        # bug.
        a: FloatProperty(name="Coefficient a", default=0.0,
                         min=-8.0, max=8.0, step=10,
                         description="Family coefficient")
        b: FloatProperty(name="Coefficient b", default=0.0,
                         min=-8.0, max=8.0, step=10,
                         description="Family coefficient")
        c: FloatProperty(name="Coefficient c", default=0.0,
                         min=-8.0, max=8.0, step=10,
                         description="Family coefficient")
        d: FloatProperty(name="Coefficient d", default=0.0,
                         min=-8.0, max=8.0, step=10,
                         description="Family coefficient")
        e: FloatProperty(name="Coefficient e", default=0.0,
                         min=-8.0, max=8.0, step=10,
                         description="Family coefficient")
        vd: IntProperty(
            name="Degree d", default=7, min=5, max=9,
            description="Degree of van Straten's D_d-symmetric nodal "
                        "surface (regular d-gon polynomial plus a "
                        "scaled Chebyshev in z); d = 7 has 84 affine "
                        "nodes, d = 8 has 120 plus 4 at infinity")
        ratio: FloatProperty(name="Family Ratio", default=2.0,
                             min=1.1, max=6.0,
                             description="Pencil parameter")
        axis_b: FloatProperty(name="Middle Semi-axis", default=1.2,
                              min=1.02, max=1.48,
                              description="Middle semi-axis")
        axis_c: FloatProperty(name="Long Semi-axis", default=1.5,
                              min=1.5, max=3.0,
                              description="Long semi-axis")
        skew: FloatProperty(name="Skew", default=0.9, min=-1.2, max=1.2,
                            description="Cubic-term coefficient of x")
        lean: FloatProperty(name="Lean", default=0.0, min=-1.2, max=1.2,
                            description="Cubic-term coefficient of y")
        rise: FloatProperty(name="Rise", default=0.0, min=-1.2, max=1.2,
                            description="Cubic-term coefficient of z")
        ring: FloatProperty(name="Ring Radius", default=1.0,
                            min=0.4, max=1.2,
                            description="Radius of the carrying circle")
        tube: FloatProperty(name="Tube Radius", default=0.45,
                            min=0.05, max=0.7,
                            description="Radius of the tube")
        clip: FloatProperty(
            name="Clip Override", default=0.0, min=0.0, max=20.0,
            description="Clip ball radius / box half-extent; "
                        "0 uses the preset default")
        thickness: FloatProperty(
            name="Thickness", default=0.0, min=0.0, max=1.0,
            description="If > 0, add a Solidify modifier with this "
                        "thickness")
        smooth: BoolProperty(
            name="Smooth Shading", default=True,
            description="Shade the surface smooth")
        # ---- singular points and pieces --------------------------------
        exact_nodes: BoolProperty(
            name="Exact Nodes", default=True,
            description="Find every singular point of the surface by "
                        "homotopy continuation and rebuild the mesh so "
                        "the sheets meet at one exact vertex there, "
                        "instead of stopping a grid cell short of the "
                        "cone tip. Polynomial presets only; others are "
                        "left as meshed")
        node_markers: BoolProperty(
            name="Node Markers", default=False,
            description="Add a separate object with a gold sphere at "
                        "every singular point inside the clip region")
        marker_radius: FloatProperty(
            name="Marker Radius", default=0.02, min=0.001, max=0.5,
            description="Radius of the node marker spheres, in the "
                        "same units as the fitted surface (which spans "
                        "2 before Scale)")
        coloring: EnumProperty(
            name="Piece Colors",
            items=[('NONE', "None", "One material for the whole surface"),
                   ('PIECE', "Each Piece",
                    "A distinct color for every piece the singular "
                    "points cut the surface into"),
                   ('CLASS', "Look-Alike Pieces",
                    "One color per class of pieces that match in size "
                    "and placement, which shows the surface's "
                    "symmetry"),
                   ('OPEN', "Bounded vs Clipped",
                    "One color for pieces that close up inside the "
                    "clip region and another for pieces cut off by "
                    "it")],
            default='NONE',
            description="Color the surface by the pieces its singular "
                        "points separate it into. Needs Exact Nodes, "
                        "which is what makes the sheets part at a node")
        separate_colors: BoolProperty(
            name="Separate by Color", default=False,
            description="Make each piece color its own object, parented "
                        "to the first, so the pieces can be moved, "
                        "hidden, edited or exported one at a time")
        real_curves: BoolProperty(
            name="Real Curves and Points", default=False,
            description="Add the parts of the surface a mesh cannot "
                        "show: singular curves with no sheet through "
                        "them (umbrella handles) and isolated real "
                        "points, as a thin tube and small spheres. The "
                        "curves are traced anywhere for the presets at "
                        "their defaults; with edited parameters only "
                        "those along the coordinate axes are found")
        check_pieces: BoolProperty(
            name="Check Pieces", default=False,
            description="Verify that the mesh contains every connected "
                        "piece of the surface inside the clip ball, by "
                        "solving for a point on each one. Reports any "
                        "piece the sampling grid stepped over. Slow for "
                        "high degrees; ball-clipped presets only")
        reinforce_nodes: BoolProperty(
            name="Reinforce Nodes", default=True,
            description="With Thickness above zero, thicken in the "
                        "Solidify modifier's complex mode, which handles "
                        "the vertex where sheets meet, and add a sphere "
                        "at each node at least as thick as the shell, "
                        "so a 3D print does not break at its thinnest "
                        "joints")
        rim: _rim.rim_prop()
        rim_thickness: _rim.rim_thickness_prop()
        rim_smooth: _rim.rim_smooth_prop()
        rim_profile: _rim.rim_profile_prop()
        rim_twist: _rim.rim_twist_prop()
        rim_reeds: _rim.rim_reeds_prop()

        def execute(self, context):
            # belt and braces against a stale enum index: the
            # update callback above keeps preset and family in
            # step, but a re-run from an old redo state (or a
            # scripted call naming a preset that has since gone)
            # must not crash the operator.
            key = self.preset
            if key not in PRESETS:
                key = _family_default(self.family)[0]
            label = PRESETS[key][0]
            extra = {attr: (int(getattr(self, attr)) if kind == 'INT'
                            else float(getattr(self, attr)))
                     for attr, _l, kind, _d, _lo, _hi, _dsc
                     in preset_params(key)}
            # `mu` and `fold` stay NAMED arguments of build_algebraic:
            # they were public before this table existed and scripted
            # calls pass them by name.  So they must be dropped from the
            # forwarded set -- leaving either in gives the builder two
            # values for the same keyword, which is a TypeError, and is
            # exactly what the extension gate caught on the monkey
            # saddle.  Their VALUES still come from the operator's own
            # properties just below, so nothing is lost.
            for _shared in ('mu', 'fold'):
                extra.pop(_shared, None)
            want = (self.exact_nodes or self.node_markers
                    or self.coloring != 'NONE' or self.real_curves
                    or self.check_pieces
                    or (self.thickness > 0 and self.reinforce_nodes))
            res = None
            if want:
                try:
                    res = build_algebraic_analysed(
                        key, self.resolution, mu=self.mu,
                        clip=self.clip, scale=self.scale, fold=self.fold,
                        refine=self.refine,
                        exact_nodes=(self.exact_nodes
                                     or self.coloring != 'NONE'),
                        check_pieces=self.check_pieces,
                        with_pieces=self.coloring != 'NONE',
                        with_curves=self.real_curves,
                        thin_layers=self.thin_layers, **extra)
                except Exception as exc:          # pragma: no cover
                    # the analysis is an enhancement; never lose the
                    # surface itself to it
                    self.report({'WARNING'},
                                "Singular-point analysis failed (%s); "
                                "plain mesh built" % exc)
                    res = None
            if res is not None:
                verts, tris = res['verts'], res['tris']
                normals = res['normals']
            else:
                verts, tris, normals = build_algebraic(
                    key, self.resolution, mu=self.mu,
                    clip=self.clip, scale=self.scale, fold=self.fold,
                    refine=self.refine, thin_layers=self.thin_layers,
                    with_normals=True, **extra)
            if len(tris) == 0:
                self.report({'ERROR'}, "Empty level set")
                return {'CANCELLED'}
            obj = _new_object(context, label, verts, tris,
                              smooth=self.smooth)
            me = obj.data
            if self.smooth:
                _set_surface_normals(me, normals)
            notes = []
            sing = None
            if res is not None:
                sing = self._decorate(context, obj, label, res, notes)
            parts = [obj]
            if self.separate_colors and len(me.materials) > 1:
                parts += _split_by_material(context, obj, self.smooth)
                me = obj.data
                notes.append("%d objects, one per color" % len(parts))
            for part in parts if self.thickness > 0 else ():
                mod = part.modifiers.new("Solidify", 'SOLIDIFY')
                mod.thickness = self.thickness
                mod.offset = 0.0
                if (self.reinforce_nodes and res is not None
                        and any(a >= 0 for a in res['apex'])):
                    # the rebuilt nodes are non-manifold vertices, which
                    # the simple mode offsets into crossed, flipped
                    # shells; the complex mode is built for them
                    mod.solidify_mode = 'NON_MANIFOLD'
                    mod.nonmanifold_thickness_mode = 'CONSTRAINTS'
            nrim = 0
            if self.rim:
                nrim = _rim.add_rim_curve(
                    context, obj, label, verts, tris,
                    self.rim_thickness, self.rim_smooth,
                    self.rim_profile, twist=self.rim_twist,
                        reeds=self.rim_reeds)
            # leave the surface itself active and selected
            for o in context.selected_objects:
                o.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            nverts = sum(len(o.data.vertices) for o in parts)
            nfaces = sum(len(o.data.polygons) for o in parts)
            self.report({'WARNING'} if any(n.startswith('!') for n in notes)
                        else {'INFO'},
                        f"{label}: {nverts} verts, "
                        f"{nfaces} faces"
                        + (f", rim {nrim} loop(s)" if self.rim else "")
                        + "".join("; " + n.lstrip('!') for n in notes))
            return {'FINISHED'}

        def _decorate(self, context, obj, label, res, notes):
            """Markers, piece colors and real curves from the analysis,
            and the summary that goes into the report."""
            info = res['info']
            types = res['singular_types']
            P = res['singular']
            if not info['supported']:
                if info['degree'] and info['paths']:
                    notes.append("singular points not analysed (degree "
                                 "%d needs %d paths, too slow to run "
                                 "here)" % (info['degree'], info['paths']))
                else:
                    notes.append("singular points not analysed (not a "
                                 "polynomial surface)")
            else:
                counts = {}
                for t in types:
                    counts[t] = counts.get(t, 0) + 1
                names = {'node': "node", 'isolated': "isolated point",
                         'cusp': "cusp", 'degenerate': "degenerate point"}
                parts = ["%d %s%s" % (n, names[t], "" if n == 1 else "s")
                         for t, n in counts.items()]
                notes.append(", ".join(parts) if parts
                             else "no singular points")
                if res['singular_curves']:
                    notes.append("singular along a curve")
                # Unresolved stalls are a caveat, not an error the user
                # can act on: a note, not a warning, now that the
                # analysis runs by default.
                if info['stalled'] and not res['singular_curves']:
                    notes.append("%d solver path(s) unresolved, so the "
                                 "list may be incomplete"
                                 % info['stalled'])
            # piece colors
            lab = res['pieces']
            if (self.coloring != 'NONE' and len(lab)
                    and len(lab) != len(obj.data.polygons)):
                # labels are per input triangle; if the mesh lost faces
                # they no longer line up, and colouring would scatter
                self.report({'WARNING'}, "Piece colors skipped: the mesh "
                            "lost %d faces in validation"
                            % (len(lab) - len(obj.data.polygons)))
                lab = lab[:0]
            if self.coloring != 'NONE' and len(lab):
                if self.coloring == 'PIECE':
                    key = lab
                elif self.coloring == 'CLASS':
                    key = res['piece_class'][lab]
                else:
                    key = res['piece_open'][lab].astype(int)
                nkey = int(key.max()) + 1
                _add_palette(obj, label, nkey,
                             names=(("Bounded", "Clipped")
                                    if self.coloring == 'OPEN' else None))
                obj.data.polygons.foreach_set(
                    'material_index', key.astype(np.int32))
                obj.data.update()
                npc = int(lab.max()) + 1
                nopen = int(np.sum(res['piece_open']))
                notes.append("%d pieces (%d bounded, %d clipped)"
                             % (npc, npc - nopen, nopen))
                if self.coloring == 'CLASS':
                    notes.append("%d look-alike classes" % nkey)
            # markers: requested, isolated points shown as real points,
            # and reinforcement for a thickened print
            pts, rad = [], []
            r0 = self.marker_radius * self.scale
            reinforce = (self.thickness > 0 and self.reinforce_nodes)
            for p, t in zip(P, types):
                r = 0.0
                if self.node_markers:
                    r = r0
                elif t == 'isolated' and self.real_curves:
                    r = r0
                if reinforce and t != 'isolated':
                    r = max(r, 0.75 * self.thickness, r0)
                if r > 0:
                    pts.append(p)
                    rad.append(r)
            if pts:
                mv, mf = _marker_mesh(pts, rad)
                mk = _new_object(context, label + " Nodes", mv, mf,
                                 smooth=True)
                mk.location = (0.0, 0.0, 0.0)
                mk.parent = obj
                mk.data.materials.append(_gold_material())
            # real curves the mesh cannot carry
            if self.real_curves and res['real_curves']:
                _add_real_curves(context, obj, label, res['real_curves'],
                                 max(0.4 * r0, 1e-4))
                notes.append("%d real curve(s) off the mesh"
                             % len(res['real_curves']))
            if info['pieces_checked']:
                miss = res['missing']
                if len(miss):
                    notes.append("!%d piece(s) of the surface are not in "
                                 "the mesh -- raise Resolution"
                                 % len(miss))
                else:
                    notes.append("every piece found")
                if info['witness_stalled']:
                    notes.append("!%d piece check path(s) stalled"
                                 % info['witness_stalled'])
            elif self.check_pieces:
                notes.append("piece check unavailable for this preset")
            return P

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            lay.prop(self, 'family')
            lay.prop(self, 'preset')
            eq = HAUSER_EQUATION.get(self.preset)
            if eq:
                row = lay.row()
                row.enabled = False
                row.label(text=eq)
            lay.prop(self, 'resolution')
            lay.prop(self, 'refine')
            lay.prop(self, 'thin_layers')
            # exactly the parameters this preset declares, under the
            # names its own family gives them
            for attr, lab, _k, _d, _lo, _hi, _dsc in preset_params(
                    self.preset):
                lay.prop(self, attr, text=lab)
            for k in ('clip', 'scale', 'thickness', 'smooth'):
                lay.prop(self, k)
            box = lay.box()
            box.label(text="Singular Points and Pieces")
            box.prop(self, 'exact_nodes')
            box.prop(self, 'node_markers')
            if self.node_markers or self.real_curves:
                box.prop(self, 'marker_radius')
            box.prop(self, 'coloring')
            if self.coloring != 'NONE':
                box.prop(self, 'separate_colors')
            box.prop(self, 'real_curves')
            box.prop(self, 'check_pieces')
            if self.thickness > 0:
                box.prop(self, 'reinforce_nodes')
            _rim.draw_rim(lay, self)

    def _menu_func(self, context):
        self.layout.operator("mesh.algebraic_surface_add",
                             icon='SURFACE_NSPHERE')

    _classes = (MESH_OT_algebraic_surface_add,)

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
    """Two gates: every preset meshes, and every PARAMETERISED preset
    survives the exact call the operator makes.

    The second exists because the first cannot see the bug it catches.
    `PRESET_PARAMS` forwards a preset's declared parameters as keyword
    arguments, but `mu` and `fold` are ALSO named arguments of
    `build_algebraic` -- they were public before the table existed --
    so a row declaring either sends the builder two values for one
    keyword and raises.  That shipped, and only the (slow, Blender-only)
    extension test caught it, on the monkey saddle.  This reproduces the
    operator's forwarding exactly, headlessly, over every row.
    """
    ok = True
    bad = []
    for kind in PRESETS:
        V, T = build_algebraic(kind, 40)
        if len(T) < 100 or not np.all(np.isfinite(V)):
            bad.append('%s:%d tris' % (kind, len(T)))
    ok &= not bad
    print("algebraic_generator: %d presets mesh %s"
          % (len(PRESETS), 'OK' if not bad else 'FAIL ' + ','.join(bad)))

    # THIRD GATE: every parameter a preset declares must be a property
    # the operator actually registers.
    #
    # `_sync_params` does setattr(op, attr, ...) and `draw` does
    # lay.prop(self, attr), so a declared attr with no property behind
    # it is not a parameter that quietly falls back to its default --
    # it is a preset that cannot be drawn and cannot be driven from a
    # script.  Four presets shipped that way and neither gate above saw
    # it, because both call the builder directly and never go through
    # the operator.  Read the property names out of this module's own
    # source so the check runs headlessly, without bpy.
    import os
    import re
    with open(os.path.abspath(__file__), encoding="utf-8") as _fh:
        _src = _fh.read()
    declared = set(re.findall(
        r"^\s{4,}([A-Za-z_]\w*)\s*:\s*(?:Float|Int|Bool|Enum|String)"
        r"Property\b", _src, re.M))
    # the rim block registers its properties through helpers, and `mu`
    # and `fold` are named arguments of the builder rather than slots
    declared |= {"mu", "fold"}
    missing = sorted(
        "%s.%s" % (k, a)
        for k in PRESETS
        for a, _l, _t, _d, _lo, _hi, _ds in preset_params(k)
        if a not in declared)
    ok &= not missing
    print("algebraic_generator: every declared parameter has a property "
          "%s" % ('OK' if not missing else 'FAIL ' + ','.join(missing)))

    # exactly what `execute` builds and forwards, for every row that
    # declares anything -- including the shared-name drop
    def _call(kind, rows, factor):
        """Build as the operator does, with each declared parameter at
        its default (factor 0) or moved off it (factor > 0)."""
        extra, mu, fold = {}, 1.3, 3
        for attr, _l, knd, dflt, lo, hi, _d in rows:
            v = float(dflt) + factor * (float(hi) - float(dflt))
            v = int(round(v)) if knd == 'INT' else v
            extra[attr] = v
            if attr == 'mu':
                mu = float(v)
            elif attr == 'fold':
                fold = int(v)
        for shared in ('mu', 'fold'):
            extra.pop(shared, None)
        return build_algebraic(kind, 40, mu=mu, clip=0.0, scale=1.0,
                               fold=fold, **extra)

    # At the DECLARED DEFAULTS the row must reproduce its own surface,
    # so geometry is required.  Away from them it must not RAISE -- but
    # geometry is not required and must not be asserted: a family is
    # continuous in its coefficients and most of that space has no real
    # points inside the clip ball at all.  The operator reports "Empty
    # level set" and cancels, which is correct.  Demanding geometry here
    # instead was this test's own first bug, and it failed 15 rows that
    # were behaving exactly as designed.
    bad = []
    for kind in PRESETS:
        rows = preset_params(kind)
        if not rows:
            continue
        try:
            V, T = _call(kind, rows, 0.0)
        except Exception as exc:                     # pragma: no cover
            bad.append('%s@default:%s' % (kind, exc))
            continue
        if len(T) < 100 or not np.all(np.isfinite(V)):
            bad.append('%s@default:%d tris' % (kind, len(T)))
        for factor in (0.02, 0.5):
            try:
                V, _T = _call(kind, rows, factor)
            except Exception as exc:                 # pragma: no cover
                bad.append('%s@%.2f:%s' % (kind, factor, exc))
                continue
            if len(V) and not np.all(np.isfinite(V)):
                bad.append('%s@%.2f:non-finite' % (kind, factor))
    n = sum(1 for k in PRESETS if preset_params(k))
    ok &= not bad
    print("algebraic_generator: %d parameterised presets survive the "
          "operator's own call %s"
          % (n, 'OK' if not bad else 'FAIL ' + ','.join(bad)))

    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("algebraic generator self-test failed")
