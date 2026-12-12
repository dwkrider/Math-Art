# Complex Landscape generator for Blender.
#
# A function of a complex variable cannot be drawn as an ordinary graph:
# input and output are both two-dimensional.  The classical way round
# this is to split the output.  The modulus |f(z)| becomes height, so the
# function stands up as terrain over the complex plane -- zeros are pits
# that touch the floor, poles are spikes cut off at a ceiling -- and the
# phase arg f(z) becomes colour on the colour wheel, so every zero or
# pole shows as a point around which the whole spectrum turns.
#
# The same split turns the dynamics of complex maps into terrain.  Run
# Newton's method from every point and colour each point by the root it
# reaches: the basins appear with their fractal borders, and height
# records how long each point took.  Iterate z -> g(z) + c and the
# escape time rises to a plateau over the Mandelbrot or Julia set.
#
# The mathematics is in the sibling `cplx` engine package (NumPy only,
# no bpy); this module is the Blender layer over it.
#
# References:
# - Eugen Jahnke and Fritz Emde, "Funktionentafeln mit Formeln und
#   Kurven", Teubner, Leipzig, 1909 -- the relief landscapes of
#   |Gamma(z)| and other functions over the complex plane.
# - Elias Wegert, "Visual Complex Functions: An Introduction with Phase
#   Portraits", Birkhäuser, 2012 -- phase portraits, and the enhanced
#   portraits with modulus and phase contour lines.
# - Bernhard Riemann, "Ueber die Anzahl der Primzahlen unter einer
#   gegebenen Grösse", Monatsberichte der Berliner Akademie, 1859 --
#   the zeta function's continuation and functional equation.
# - Peter Borwein, "An efficient algorithm for the Riemann zeta
#   function", CMS Conference Proceedings 27, 2000, 29-34 -- the
#   accelerated series used to evaluate zeta.
# - Cornelius Lanczos, "A precision approximation of the gamma
#   function", SIAM Journal on Numerical Analysis, Series B, 1, 1964,
#   86-96.
# - Arthur Cayley, "The Newton-Fourier imaginary problem", American
#   Journal of Mathematics 2, 1879, 97 -- Newton's method on the complex
#   plane and its basins of attraction.
# - Adrien Douady and John H. Hubbard, "Itération des polynômes
#   quadratiques complexes", Comptes Rendus de l'Académie des Sciences
#   Paris 294, 1982, 123-126 -- the Mandelbrot set and its Julia sets.
# - Robert L. Devaney, "An Introduction to Chaotic Dynamical Systems",
#   Benjamin/Cummings, 1986 -- dynamics of entire maps such as the sine
#   family.
# - Caroline Bowen, "Cut Colored Paper Sculptures of 3D Contour Plots of
#   the Real and Imaginary Parts of Complex Functions", Bridges 2017,
#   375-378 -- complex-function height fields as physical sculpture.
# - Luke Edholm, "Samael, Before the Fall" and "Sinus Occasus", JMM 2027
#   Art Exhibition -- the relaxed-Newton twelve-cycle and the sine-family
#   parameter plane reproduced by two of the presets.

bl_info = {
    "name": "Complex Landscape",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Mesh > Math Art > Surfaces > "
                "Complex Landscape",
    "description": "Complex functions as terrain coloured by phase: "
                   "modulus landscapes, Newton basins and escape-time "
                   "fractals",
    "category": "Add Mesh",
}

import numpy as np

try:
    from .cplx.landscape import (FAMILY_ITEMS, FUNCTION_ITEMS, PRESETS,
                                 PRESET_ITEMS, build_landscape)
    from .cplx.expr import ExprError
except ImportError:                       # flat import outside the package
    from cplx.landscape import (FAMILY_ITEMS, FUNCTION_ITEMS, PRESETS,
                                PRESET_ITEMS, build_landscape)
    from cplx.expr import ExprError

try:
    import bpy
    from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                           IntProperty, StringProperty)
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


_ATTR = "phase_color"
_MAT = "Complex Phase"
_BASE_MAT = "Complex Landscape Base"

# The properties a preset may set.  Copied onto the operator by the
# preset's update callback.
_PRESET_KEYS = ('mode', 'function', 'expression', 'degree', 'family',
                'plane', 'constant_re', 'constant_im', 'relax_re',
                'relax_im', 'center_re', 'center_im', 'extent_re',
                'extent_im', 'height_mode', 'height_limit', 'dyn_height',
                'iterations', 'coloring', 'smoothing')

# Values a preset leaves unset fall back to these, so switching presets
# never inherits a stale setting from the previous one.
_PRESET_DEFAULTS = dict(
    mode='LANDSCAPE', function='GAMMA', expression="z^3 - 1", degree=3,
    family='QUADRATIC', plane='PARAMETER', constant_re=0.0,
    constant_im=0.0, relax_re=1.0, relax_im=0.0, center_re=0.0,
    center_im=0.0, extent_re=4.0, extent_im=4.0, height_mode='MODULUS',
    height_limit=4.0, dyn_height='TIME', iterations=100,
    coloring='ENHANCED', smoothing=0)


def preset_settings(key):
    """The full settings dict a preset applies (defaults filled in)."""
    s = dict(_PRESET_DEFAULTS)
    s.update({k: v for k, v in PRESETS[key].items()
              if k in _PRESET_KEYS})
    return s


if _IN_BLENDER:

    def _ensure_phase_material():
        """A material showing the phase colour attribute.

        A colour attribute alone shades flat grey in the viewport; this
        wires Attribute -> Base Color as `curvature_color` does."""
        mat = bpy.data.materials.get(_MAT)
        if mat is None:
            mat = bpy.data.materials.new(_MAT)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = attr = out = None
        for node in nt.nodes:
            if node.type == 'BSDF_PRINCIPLED' and bsdf is None:
                bsdf = node
            elif node.type == 'ATTRIBUTE' and attr is None:
                attr = node
            elif node.type == 'OUTPUT_MATERIAL' and out is None:
                out = node
        if out is None:
            out = nt.nodes.new('ShaderNodeOutputMaterial')
        if bsdf is None:
            bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
            bsdf.location = (out.location.x - 280, out.location.y)
        if not any(lk.to_node == out and lk.from_node == bsdf
                   for lk in nt.links):
            nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
        if attr is None:
            attr = nt.nodes.new('ShaderNodeAttribute')
            attr.location = (bsdf.location.x - 280, bsdf.location.y)
        attr.attribute_type = 'GEOMETRY'
        attr.attribute_name = _ATTR
        if not any(lk.from_node == attr and lk.to_node == bsdf
                   for lk in nt.links):
            nt.links.new(attr.outputs['Color'], bsdf.inputs['Base Color'])
        rough = bsdf.inputs.get('Roughness')
        if rough is not None:
            rough.default_value = 0.5
        return mat

    def _ensure_base_material():
        mat = bpy.data.materials.get(_BASE_MAT)
        if mat is None:
            mat = bpy.data.materials.new(_BASE_MAT)
            mat.diffuse_color = (0.18, 0.18, 0.2, 1.0)
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = (0.18, 0.18, 0.2,
                                                           1.0)
                bsdf.inputs["Roughness"].default_value = 0.6
        return mat

    def _apply_preset(self, context):
        for k, v in preset_settings(self.preset).items():
            setattr(self, k, v)

    _MODE_ITEMS = [
        ('LANDSCAPE', "Landscape",
         "Height from the value of f(z), colour from its phase"),
        ('NEWTON', "Newton Basins",
         "Run Newton's method on f from every point: colour by where it "
         "ends, height by how long it takes"),
        ('ESCAPE', "Escape Time",
         "Iterate z -> g(z) + c from every point: Mandelbrot and Julia "
         "sets and their relatives"),
    ]
    _HEIGHT_ITEMS = [
        ('MODULUS', "Modulus",
         "Height is |f|: zeros touch the floor, poles are cut flat at the "
         "height limit"),
        ('LOG_MODULUS', "Log Modulus",
         "Height is log|f|: zeros sink and poles rise symmetrically, and "
         "slow growth stays visible"),
        ('REAL', "Real Part", "Height is Re f"),
        ('IMAG', "Imaginary Part", "Height is Im f"),
        ('FLAT', "Flat", "No relief: a flat phase portrait"),
    ]
    _DYN_HEIGHT_ITEMS = [
        ('TIME', "Iteration Time",
         "Height is the smoothed number of steps each point takes to "
         "settle or escape"),
        ('PHASE', "Final Phase",
         "Height is the phase of where each orbit ends, as terraces: a "
         "staircase with one step per root or cycle point"),
        ('FLAT', "Flat", "No relief"),
    ]
    _COLOR_ITEMS = [
        ('ENHANCED', "Enhanced Phase",
         "Phase on the colour wheel, with modulus contours and phase "
         "lines (landscapes) or shading by iteration time (dynamics)"),
        ('PHASE', "Phase", "Phase on the colour wheel only"),
        ('HEIGHT', "Height", "A colour ramp by height"),
        ('NONE', "None", "Leave the surface uncoloured"),
    ]

    class MESH_OT_complex_landscape_add(bpy.types.Operator):
        """Add a complex function as terrain coloured by phase: modulus
        landscapes, Newton basins and escape-time fractals"""
        bl_idname = "mesh.complex_landscape_add"
        bl_label = "Complex Landscape"
        bl_options = {'REGISTER', 'UNDO'}

        preset: EnumProperty(
            name="Preset", items=PRESET_ITEMS, default='GAMMA',
            update=_apply_preset,
            description="Load a complete configuration; every setting "
                        "below can then be changed")
        mode: EnumProperty(
            name="Mode", items=_MODE_ITEMS, default='LANDSCAPE',
            description="What the terrain shows: the function itself, "
                        "Newton's method on it, or an escape-time family")
        function: EnumProperty(
            name="Function", items=FUNCTION_ITEMS, default='GAMMA',
            description="The function f(z) to show or to solve")
        expression: StringProperty(
            name="Expression", default="z^3 - 1",
            description="Custom formula in z (and c for an escape-time "
                        "family). Operators + - * / ^, implicit products "
                        "such as 2z, constants i pi e, and the functions "
                        "sin cos tan sinh cosh tanh exp log sqrt conj abs "
                        "re im arg gamma zeta")
        degree: IntProperty(
            name="Degree", default=3, min=2, max=12,
            description="Power n in z^n - 1 (Roots of Unity) or z^n + c "
                        "(Power family)")
        family: EnumProperty(
            name="Family", items=FAMILY_ITEMS, default='QUADRATIC',
            description="The map g(z) + c to iterate")
        plane: EnumProperty(
            name="Plane",
            items=[('PARAMETER', "Parameter",
                    "Each point is a value of c; orbits start from the "
                    "constant below (Mandelbrot-type picture)"),
                   ('DYNAMICAL', "Dynamical",
                    "Each point is a starting value; c is the constant "
                    "below (Julia-type picture)")],
            default='PARAMETER',
            description="Whether the plane is the space of parameters or "
                        "of starting points")
        constant_re: FloatProperty(
            name="Constant (Real)", default=0.0, soft_min=-4.0,
            soft_max=4.0, step=1, precision=4,
            description="Real part of the fixed value: the starting point "
                        "on the parameter plane, or c on the dynamical "
                        "plane")
        constant_im: FloatProperty(
            name="Constant (Imaginary)", default=0.0, soft_min=-4.0,
            soft_max=4.0, step=1, precision=4,
            description="Imaginary part of the fixed value")
        relax_re: FloatProperty(
            name="Step Factor (Real)", default=1.0, soft_min=-3.0,
            soft_max=3.0, step=1, precision=4,
            description="Real part of the factor a in z -> z - a f/f'. "
                        "1 is plain Newton; other values, including "
                        "complex ones, can make the roots repel")
        relax_im: FloatProperty(
            name="Step Factor (Imaginary)", default=0.0, soft_min=-3.0,
            soft_max=3.0, step=1, precision=4,
            description="Imaginary part of the step factor")
        center_re: FloatProperty(
            name="Center (Real)", default=-0.5, step=10, precision=4,
            description="Real part of the point at the middle of the view")
        center_im: FloatProperty(
            name="Center (Imaginary)", default=0.0, step=10, precision=4,
            description="Imaginary part of the point at the middle of "
                        "the view")
        extent_re: FloatProperty(
            name="Real Span", default=9.0, min=1e-6, soft_max=50.0,
            step=10, precision=4,
            description="Width of the view along the real axis")
        extent_im: FloatProperty(
            name="Imaginary Span", default=6.0, min=1e-6, soft_max=50.0,
            step=10, precision=4,
            description="Height of the view along the imaginary axis")
        resolution: IntProperty(
            name="Resolution", default=256, min=16, max=1536,
            description="Samples along the longer side of the view; the "
                        "mesh has roughly this many squared vertices")
        height_mode: EnumProperty(
            name="Height From", items=_HEIGHT_ITEMS, default='MODULUS',
            description="Which real quantity of f(z) becomes height")
        height_limit: FloatProperty(
            name="Height Limit", default=6.0, min=1e-3, soft_max=100.0,
            description="Values beyond this are cut flat, so poles become "
                        "plateaus instead of infinite spikes (log units "
                        "for Log Modulus)")
        dyn_height: EnumProperty(
            name="Height From", items=_DYN_HEIGHT_ITEMS, default='TIME',
            description="What becomes height for Newton and escape-time "
                        "pictures")
        iterations: IntProperty(
            name="Iterations", default=100, min=1, max=5000,
            description="Maximum steps of the iteration per point")
        coloring: EnumProperty(
            name="Coloring", items=_COLOR_ITEMS, default='ENHANCED',
            description="How the surface is painted")
        phase_lines: IntProperty(
            name="Phase Lines", default=12, min=0, max=48,
            description="Enhanced landscapes: darkened rays every 1/n of "
                        "a turn of the phase (0 for none)")
        height_scale: FloatProperty(
            name="Relief Depth", default=0.6, min=0.0, max=1.5,
            description="Height of the tallest relief, in the same units "
                        "as the 2-unit footprint")
        smoothing: IntProperty(
            name="Smoothing", default=0, min=0, max=20,
            description="Passes of a 3 x 3 blur on the heights; softens "
                        "the stepped look of iteration counts")
        invert: BoolProperty(
            name="Invert", default=False,
            description="Turn the relief upside down (pits become peaks)")
        base: FloatProperty(
            name="Base Thickness", default=0.0, min=0.0, max=0.5,
            description="If > 0, close the terrain into a solid slab with "
                        "this much material under its lowest point, ready "
                        "to print or carve")
        shade_smooth: BoolProperty(
            name="Smooth Shading", default=True,
            description="Shade the terrain smooth")

        def execute(self, context):
            try:
                out = build_landscape(
                    mode=self.mode, function=self.function,
                    expression=self.expression, degree=self.degree,
                    family=self.family, plane=self.plane,
                    constant=complex(self.constant_re, self.constant_im),
                    center=complex(self.center_re, self.center_im),
                    extent_re=self.extent_re, extent_im=self.extent_im,
                    resolution=self.resolution,
                    height_mode=self.height_mode,
                    height_limit=self.height_limit,
                    dyn_height=self.dyn_height,
                    relax=complex(self.relax_re, self.relax_im),
                    iterations=self.iterations, coloring=self.coloring,
                    phase_lines=self.phase_lines,
                    height_scale=self.height_scale,
                    smoothing=self.smoothing, invert=self.invert,
                    base=self.base)
            except ExprError as exc:
                self.report({'ERROR'}, f"Expression: {exc}")
                return {'CANCELLED'}

            verts, faces = out['verts'], out['faces']
            name = PRESETS[self.preset]['label'] \
                if self.preset in PRESETS else "Complex Landscape"
            me = bpy.data.meshes.new(name)
            me.from_pydata(verts.tolist(), [], faces)
            me.validate(clean_customdata=True)
            mats = out['face_material']
            if len(me.polygons) == len(faces):
                me.polygons.foreach_set(
                    'use_smooth',
                    [self.shade_smooth and m == 0 for m in mats])
            if self.coloring != 'NONE':
                col = me.color_attributes.new(name=_ATTR,
                                              type='FLOAT_COLOR',
                                              domain='POINT')
                rgba = np.ones((len(me.vertices), 4))
                rgba[:, :3] = out['colors'][:len(me.vertices)]
                col.data.foreach_set('color', rgba.ravel().tolist())
                me.color_attributes.active_color = col
                me.materials.append(_ensure_phase_material())
            else:
                me.materials.append(_ensure_base_material())
            if self.base > 0:
                me.materials.append(_ensure_base_material())
                if len(me.polygons) == len(faces):
                    me.polygons.foreach_set('material_index', mats)
            me.update()

            obj = bpy.data.objects.new(name, me)
            context.collection.objects.link(obj)
            obj.location = context.scene.cursor.location
            for o in context.selected_objects:
                o.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            self.report({'INFO'}, f"{name}: {len(me.vertices)} verts; "
                                  f"{out['report']}")
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            lay.prop(self, 'preset')
            lay.prop(self, 'mode')
            if self.mode == 'ESCAPE':
                lay.prop(self, 'family')
                if self.family == 'QUADRATIC':
                    lay.prop(self, 'degree')
                elif self.family == 'CUSTOM':
                    lay.prop(self, 'expression')
                lay.prop(self, 'plane')
                col = lay.column(align=True)
                col.prop(self, 'constant_re')
                col.prop(self, 'constant_im')
            else:
                lay.prop(self, 'function')
                if self.function == 'POWER':
                    lay.prop(self, 'degree')
                elif self.function == 'CUSTOM':
                    lay.prop(self, 'expression')
                if self.mode == 'NEWTON':
                    col = lay.column(align=True)
                    col.prop(self, 'relax_re')
                    col.prop(self, 'relax_im')

            box = lay.box()
            box.use_property_split = True
            col = box.column(align=True)
            col.prop(self, 'center_re')
            col.prop(self, 'center_im')
            col = box.column(align=True)
            col.prop(self, 'extent_re')
            col.prop(self, 'extent_im')
            box.prop(self, 'resolution')

            if self.mode == 'LANDSCAPE':
                lay.prop(self, 'height_mode')
                if self.height_mode != 'FLAT':
                    lay.prop(self, 'height_limit')
            else:
                lay.prop(self, 'dyn_height')
                lay.prop(self, 'iterations')
            lay.prop(self, 'height_scale')
            lay.prop(self, 'smoothing')
            lay.prop(self, 'invert')
            lay.prop(self, 'coloring')
            if self.mode == 'LANDSCAPE' and self.coloring == 'ENHANCED':
                lay.prop(self, 'phase_lines')
            lay.prop(self, 'base')
            lay.prop(self, 'shade_smooth')

    def _menu_func(self, context):
        self.layout.operator("mesh.complex_landscape_add",
                             icon='SURFACE_NSURFACE')

    _classes = (MESH_OT_complex_landscape_add,)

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
    # every preset's settings resolve to known enum keys and build
    func_keys = {k for k, _, _ in FUNCTION_ITEMS}
    fam_keys = {k for k, _, _ in FAMILY_ITEMS}
    for key in PRESETS:
        s = preset_settings(key)
        if s['function'] not in func_keys or s['family'] not in fam_keys:
            raise AssertionError(f"preset {key} names an unknown function")
        out = build_landscape(
            mode=s['mode'], function=s['function'],
            expression=s['expression'], degree=s['degree'],
            family=s['family'], plane=s['plane'],
            constant=complex(s['constant_re'], s['constant_im']),
            center=complex(s['center_re'], s['center_im']),
            extent_re=s['extent_re'], extent_im=s['extent_im'],
            resolution=32, height_mode=s['height_mode'],
            height_limit=s['height_limit'], dyn_height=s['dyn_height'],
            relax=complex(s['relax_re'], s['relax_im']),
            iterations=min(s['iterations'], 80), coloring=s['coloring'],
            smoothing=s['smoothing'])
        if not np.all(np.isfinite(out['verts'])):
            raise AssertionError(f"preset {key} gave non-finite vertices")
        print(f"preset {key:13s}: {len(out['verts'])} verts "
              f"[{out['report']}]")
    # the operator's bare defaults equal the default preset, so the first
    # click shows the Gamma landscape without the update callback running
    s = preset_settings('GAMMA')
    want = dict(function='GAMMA', center_re=-0.5, extent_re=9.0,
                extent_im=6.0, height_limit=6.0, coloring='ENHANCED')
    for k, v in want.items():
        if s[k] != v:
            raise AssertionError(f"GAMMA preset {k} = {s[k]}, operator "
                                 f"default is {v}")
    print("RESULT: OK")
