# Hitomezashi generator for Blender.
#
# Hitomezashi sashiko is Japanese running-stitch embroidery on a square
# grid.  Each line of stitching alternates above and below the cloth, so
# a whole design is fixed by two binary words: one bit per vertical line
# (does it start above or below?) and one per horizontal line.  The
# visible stitches then join into closed loops and edge-to-edge paths,
# and the regions between them can be coloured in two colours.
#
# The generator builds the 2-coloured regions as a terraced relief with
# the stitches as raised thread along the cliffs between them -- flat,
# wrapped onto a torus, or on a sphere -- and reports the design's
# symmetries as read from its words.
#
# Words can be typed as bits, as digits (counted odd or even, so the
# digits of pi go straight in) or as text (vowels 1, consonants 0), or
# taken from presets: periodic classics and the Thue-Morse, Fibonacci,
# prime and pi / e / phi sequences.
#
# The sphere is a cube of hitomezashi grids inflated to a ball.  The
# stitch lines sit between the cube's edges, so each closes into a belt
# around the cube, and a third word sets the third family of belts.
# Every loop then cuts the sphere in two, so a sphere design always
# 2-colours, with exactly one more region than loops.
#
# The mathematics is in `patterns/hitomezashi.py` and
# `patterns/hitomezashi_sphere.py` (NumPy only, no bpy); this module is
# the Blender layer over them.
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
# - Jean-Paul Allouche and Jeffrey Shallit, "Automatic Sequences",
#   Cambridge University Press, 2003 -- the Thue-Morse and Fibonacci
#   words used as presets.

bl_info = {
    "name": "Hitomezashi",
    "author": "Math Art project",
    "version": (1, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Mesh > Math Art > Patterns > Hitomezashi",
    "description": "Sashiko running-stitch patterns from binary words, "
                   "as a two-colour relief with raised thread, flat, on "
                   "a torus or on a sphere",
    "category": "Add Mesh",
}

from math import isqrt

import numpy as np

try:
    from .patterns.hitomezashi import (SYMMETRY_LABELS, cyclic, parse_word,
                                       random_word, region_mesh,
                                       stitch_polylines, symmetries,
                                       torus_two_colorable)
    from .patterns.hitomezashi_sphere import (SphereDesign, sphere_mesh,
                                              sphere_polylines)
except ImportError:                       # flat import outside the package
    from patterns.hitomezashi import (SYMMETRY_LABELS, cyclic, parse_word,
                                      random_word, region_mesh,
                                      stitch_polylines, symmetries,
                                      torus_two_colorable)
    from patterns.hitomezashi_sphere import (SphereDesign, sphere_mesh,
                                             sphere_polylines)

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


# ---------------------------------------------------------------------------
# Word presets
# ---------------------------------------------------------------------------

def thue_morse(n):
    """t_i = parity of the number of 1s in i: 0110100110010110..."""
    return "".join(str(bin(i).count("1") % 2) for i in range(n))


def fibonacci_word(n):
    """The limit of 0, 01, 010, 01001, ...: aperiodic but highly ordered."""
    a, b = "0", "01"
    while len(b) < n:
        a, b = b, b + a
    return b[:n]


def prime_word(n):
    """1 where the index (from 0) is prime."""
    out = []
    for i in range(n):
        p = i > 1 and all(i % d for d in range(2, isqrt(i) + 1))
        out.append("1" if p else "0")
    return "".join(out)


def _arctan_inv(x, unity):
    """arctan(1/x) * unity, in integers."""
    total = term = unity // x
    x2, k, sign = x * x, 3, -1
    while term:
        term //= x2
        total += sign * (term // k)
        sign, k = -sign, k + 2
    return total


def pi_digits(n):
    """The first n digits of pi (3141...), by Machin's formula."""
    unity = 10 ** (n + 10)
    pi = 4 * (4 * _arctan_inv(5, unity) - _arctan_inv(239, unity))
    return str(pi)[:n]


def e_digits(n):
    """The first n digits of e (2718...), from the series sum 1/k!."""
    unity = 10 ** (n + 10)
    total, term, k = 0, unity, 0
    while term:
        total += term
        k += 1
        term //= k
    return str(total)[:n]


def phi_digits(n):
    """The first n digits of the golden ratio (1618...)."""
    unity = 10 ** (n + 10)
    return str((isqrt(5 * unity * unity) + unity) // 2)[:n]


# name, label, description, (columns, rows, third) -- each a string or a
# function of the length wanted
WORD_PRESETS = (
    ('CROSSES', "Crosses", "0110 both ways: crosses and small squares",
     ("0110", "0110", "0110")),
    ('SQUARES', "Little Squares", "0 both ways: a lattice of small squares",
     ("0", "0", "0")),
    ('STAIRCASE', "Staircase", "01 both ways: diagonal staircases",
     ("01", "01", "01")),
    ('ZIGZAG', "Zigzag", "01 against 0011: vertical zigzags",
     ("01", "0011", "001")),
    ('OFFSET', "Offset Crosses", "0011 both ways: crosses in staggered rows",
     ("0011", "0011", "0011")),
    ('RINGS', "Crosses and Rings", "001 against 011",
     ("001", "011", "001")),
    ('THUE_MORSE', "Nested Diamonds",
     "The Thue-Morse word both ways: diamonds nested within diamonds",
     (thue_morse, thue_morse, thue_morse)),
    ('FIBONACCI', "Fibonacci",
     "The Fibonacci word both ways: ordered but never repeating",
     (fibonacci_word, fibonacci_word, fibonacci_word)),
    ('PRIMES', "Primes", "1 at every prime position",
     (prime_word, prime_word, prime_word)),
    ('CONSTANTS', "Pi, e and Phi",
     "The digits of pi, e and the golden ratio, odd or even",
     (pi_digits, e_digits, phi_digits)),
    ('VOWELS', "Vowels",
     "Text, vowels as 1 and consonants as 0 -- type your own name",
     ("hitomezashi sashiko", "running stitch", "one stitch")),
)


def preset_words(key, length):
    """The (columns, rows, third) word strings of a preset."""
    for k, _label, _desc, words in WORD_PRESETS:
        if k == key:
            return tuple(w(length) if callable(w) else w for w in words)
    raise KeyError(key)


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


def build_sphere_words(source, words, n, seed, density):
    """Three words of length n, one per cube axis."""
    if source == 'RANDOM':
        return [random_word(n, seed + 7919 * k, density) for k in range(3)]
    return [cyclic(parse_word(w), n) for w in words]


def describe_symmetry(x, y):
    names = symmetries(x, y)
    if not names:
        return "no symmetry"
    return ", ".join(SYMMETRY_LABELS[n] for n in names)


if _IN_BLENDER:

    _applying_preset = [False]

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

    def _preset_update(self, context):
        if self.preset == 'CUSTOM':
            return
        length = max(self.columns, self.rows, self.sphere_lines)
        cw, rw, tw = preset_words(self.preset, length)
        _applying_preset[0] = True
        try:
            self.word_columns, self.word_rows, self.word_third = cw, rw, tw
        finally:
            _applying_preset[0] = False

    def _word_update(self, context):
        if not _applying_preset[0] and self.preset != 'CUSTOM':
            self.preset = 'CUSTOM'

    class MESH_OT_hitomezashi_add(bpy.types.Operator):
        """Add a hitomezashi sashiko pattern from binary words: a
        two-colour relief with the running stitches raised along it,
        flat, on a torus or on a sphere"""
        bl_idname = "mesh.hitomezashi_add"
        bl_label = "Hitomezashi"
        bl_options = {'REGISTER', 'UNDO'}

        source: EnumProperty(
            name="Words",
            items=[('WORDS', "Typed", "Use the words below, repeated "
                    "to fill the grid"),
                   ('RANDOM', "Random", "Draw the words at random")],
            default='WORDS',
            description="Where the binary words come from")
        preset: EnumProperty(
            name="Preset",
            items=[('CUSTOM', "Custom", "The words as typed")] +
                  [(k, label, desc) for k, label, desc, _ in WORD_PRESETS],
            default='CROSSES', update=_preset_update,
            description="Fill the words from a named design")
        word_columns: StringProperty(
            name="Column Word", default="0110", update=_word_update,
            description="One bit per vertical line, left to right, "
                        "repeated to fill the grid: 1 starts the line's "
                        "stitching above the cloth, 0 below.  Digits count "
                        "odd as 1 and even as 0; letters count vowels as "
                        "1 and consonants as 0")
        word_rows: StringProperty(
            name="Row Word", default="0110", update=_word_update,
            description="One bit per horizontal line, bottom to top, "
                        "repeated to fill the grid")
        word_third: StringProperty(
            name="Third Word", default="0110", update=_word_update,
            description="Sphere: the bits for the third family of stitch "
                        "lines (the column and row words set the other "
                        "two)")
        columns: IntProperty(
            name="Columns", default=24, min=2, max=300,
            description="Number of vertical stitch lines")
        rows: IntProperty(
            name="Rows", default=24, min=2, max=300,
            description="Number of horizontal stitch lines")
        sphere_lines: IntProperty(
            name="Lines per Direction", default=10, min=2, max=30,
            description="Sphere: stitch lines across each face of the "
                        "underlying cube, in each direction")
        smoothness: IntProperty(
            name="Smoothness", default=2, min=1, max=4,
            description="Sphere: mesh steps per half stitch; higher is "
                        "rounder but heavier")
        seed: IntProperty(
            name="Seed", default=1, min=0,
            description="Random words: which random set")
        density: FloatProperty(
            name="Density", default=0.5, min=0.0, max=1.0,
            description="Random words: the chance of each bit being 1")
        surface: EnumProperty(
            name="Surface",
            items=[('FLAT', "Flat", "A square panel"),
                   ('TORUS', "Torus",
                    "Wrap the grid around a torus, so every stitch line "
                    "closes into a circle. Needs even line counts"),
                   ('SPHERE', "Sphere",
                    "A cube of grids inflated to a ball; every stitch "
                    "line closes into a belt around it, and every design "
                    "2-colours")],
            default='FLAT',
            description="Lay the pattern flat or wrap it onto a torus or "
                        "a sphere")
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
                        "other's (0 for a smooth two-colour surface)")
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

        # -- geometry for each surface ----------------------------------
        def _words(self, length):
            """The three typed words; a chosen preset is regenerated at
            the length needed, so its sequences never repeat early."""
            if self.preset != 'CUSTOM':
                return preset_words(self.preset, length)
            return self.word_columns, self.word_rows, self.word_third

        def _planar(self, relief):
            cw, rw, _ = self._words(max(self.columns, self.rows))
            x, y = build_words(self.source, cw, rw, self.columns,
                               self.rows, self.seed, self.density)
            torus = self.surface == 'TORUS'
            if torus and (len(x) % 2 or len(y) % 2):
                x = x + [1 - x[-1]] if len(x) % 2 else x
                y = y + [1 - y[-1]] if len(y) % 2 else y
                self.report({'WARNING'}, "A torus needs even line counts; "
                                         "added one line")
            one_colour = torus and not torus_two_colorable(x, y)
            if one_colour:
                relief = 0.0
                self.report({'WARNING'},
                            "On a torus the regions can be 2-coloured "
                            "only when each word has an even number of "
                            "1s; showing one colour")
            regions = lines = None
            if self.output in ('BOTH', 'REGIONS'):
                V, F, col = region_mesh(x, y, torus=torus, relief=relief,
                                        base=0.0 if torus else self.base,
                                        ratio=self.torus_ratio)
                if one_colour:
                    col = [0] * len(col)
                regions = (V, F, col)
            if self.output in ('BOTH', 'STITCHES'):
                # ride along the top edge of each cliff, so the thread
                # reads as lying on the cloth, not buried in the wall
                lift = (relief + 0.5 * self.stitch_radius
                        if self.output == 'BOTH' else 0.0)
                lines = stitch_polylines(x, y, torus=torus, lift=lift,
                                         ratio=self.torus_ratio,
                                         relief=relief)
            msg = f"{len(x)} x {len(y)} lines"
            if lines is not None:
                loops = sum(1 for _, c, _ in lines if c)
                msg += f"; {loops} loops, {len(lines) - loops} " \
                       f"edge-to-edge paths"
            if not torus:
                msg += f"; symmetry: {describe_symmetry(x, y)}"
            return regions, lines, msg

        def _sphere(self, relief):
            words = build_sphere_words(
                self.source, self._words(self.sphere_lines),
                self.sphere_lines, self.seed, self.density)
            design = SphereDesign(words, refine=self.smoothness)
            regions = lines = None
            if self.output in ('BOTH', 'REGIONS'):
                regions = sphere_mesh(design, relief=relief, radius=1.0)
            if self.output in ('BOTH', 'STITCHES'):
                lift = (1.0 + 0.5 * self.stitch_radius
                        if self.output == 'BOTH' else 1.0)
                lines = sphere_polylines(design, lift)
            msg = (f"{self.sphere_lines} lines per direction; "
                   f"{design.n_regions - 1} loops, {design.n_regions} "
                   f"regions")
            return regions, lines, msg

        def execute(self, context):
            try:
                if self.surface == 'SPHERE':
                    regions, lines, msg = self._sphere(self.relief)
                else:
                    regions, lines, msg = self._planar(self.relief)
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            made = []
            region_obj = None
            if regions is not None:
                V, F, col = regions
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
                made.append(region_obj)

            if lines is not None:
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
                cobj = bpy.data.objects.new("Hitomezashi Stitches", cu)
                context.collection.objects.link(cobj)
                if region_obj is not None:
                    cobj.parent = region_obj
                else:
                    cobj.location = context.scene.cursor.location
                made.append(cobj)

            for o in context.selected_objects:
                o.select_set(False)
            for o in made:
                o.select_set(True)
            context.view_layer.objects.active = made[0]
            self.report({'INFO'}, msg)
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            sphere = self.surface == 'SPHERE'
            lay.prop(self, 'surface')
            lay.prop(self, 'source')
            if self.source == 'WORDS':
                lay.prop(self, 'preset')
                col = lay.column(align=True)
                col.prop(self, 'word_columns')
                col.prop(self, 'word_rows')
                if sphere:
                    col.prop(self, 'word_third')
            else:
                lay.prop(self, 'seed')
                lay.prop(self, 'density')
            col = lay.column(align=True)
            if sphere:
                col.prop(self, 'sphere_lines')
                col.prop(self, 'smoothness')
            else:
                col.prop(self, 'columns')
                col.prop(self, 'rows')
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
    if not torus_two_colorable(x, y):
        raise AssertionError("0110 x 24 should 2-colour on a torus")
    xr, yr = build_words('RANDOM', "", "", 30, 20, 5, 0.5)
    if len(xr) != 30 or len(yr) != 20:
        raise AssertionError("random words have the wrong length")
    # the constants, checked against their known leading digits
    if pi_digits(30) != "314159265358979323846264338327":
        raise AssertionError("pi digits wrong")
    if e_digits(30) != "271828182845904523536028747135":
        raise AssertionError("e digits wrong")
    if phi_digits(30) != "161803398874989484820458683436":
        raise AssertionError("phi digits wrong")
    if thue_morse(16) != "0110100110010110":
        raise AssertionError("Thue-Morse word wrong")
    if fibonacci_word(13) != "0100101001001":
        raise AssertionError("Fibonacci word wrong")
    if prime_word(12) != "001101010001":
        raise AssertionError("prime word wrong")
    # every preset parses at any length, flat and on the sphere
    for key, *_ in WORD_PRESETS:
        words = preset_words(key, 40)
        for w in words:
            parse_word(w)
        sw = build_sphere_words('WORDS', words, 6, 1, 0.5)
        d = SphereDesign(sw, refine=1)
        if not d.consistent or d.n_regions != len(d.loops()) + 1:
            raise AssertionError(f"preset {key} fails on the sphere")
    print(f"hitomezashi defaults: {len(V)} verts, {len(lines)} curves, "
          f"symmetry: {describe_symmetry(x, y)}; {len(WORD_PRESETS)} "
          f"presets parse and 2-colour on the sphere")
    print("RESULT: OK")
