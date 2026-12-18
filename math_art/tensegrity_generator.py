# Tensegrity Generator for Blender
#
# A tensegrity holds its shape with rigid struts that never touch one
# another, pushed apart by a web of cables in tension: the struts float.
# Kenneth Snelson built the first ones in 1948; R. Buckminster Fuller,
# his teacher, named them ("tensional integrity").
#
# Form-finding.  Each strut is a stiff spring at its own length and each
# cable an elastic cord with a rest length that pulls only when it is
# stretched -- exactly how a model is built, by cutting the strings a
# little short.  The shape is where the stored energy
#
#     E = sum_cables k/2 (l - l0)^2  +  sum_struts K/2 (l - L)^2
#
# is least, found by a damped Newton iteration.  At that point every
# cable pulls with force density q = k (l - l0) / l and every strut
# pushes back with the force density its Lagrange multiplier gives, and
# the node equations are exactly the equilibrium equations of the force
# density method: sum_j q_ij (x_j - x_i) = 0 at every node.  The cable
# rest lengths are the design input (Tension shortens them all); the
# force densities, and with them the final shape, come out of the
# physics, so the structure finds the one prestressed form its strings
# allow.
#
# Three families:
#
#   PRISM       Snelson's twisted prism: n struts between two n-gons of
#               cables, with n more cables running up the side.  It is in
#               equilibrium only when the top polygon is turned
#               90 + 180/n degrees against the bottom one (measured
#               strut-end to strut-end); the solver finds this twist, it
#               is not imposed.
#   OCTAHEDRON  Fuller's expanded octahedron: six struts in three
#               parallel pairs, 24 cables, every node meeting four
#               cables.  At equilibrium all cables are equal and a strut
#               is sqrt(8/3) times a cable -- not the regular
#               icosahedron's golden ratio, which it is often drawn as.
#   POLYHEDRON  Draghicescu's tensegrity models of polyhedra: one strut
#               per edge, and at each corner of each face a cord from
#               the end of one edge's strut to the middle of the next
#               edge's strut round that face.  Each strut end carries
#               one cord and each strut middle two, so the struts form a
#               chiral loop round every face and every vertex; dual
#               polyhedra give the same model.  Balance slides the
#               middle attachments toward or away from the vertex, which
#               enlarges the face loops and shrinks the vertex loops
#               (closer to the polyhedron) or the reverse (closer to its
#               dual).  The cords are modelled as Draghicescu's bungee
#               cord: stretched far past its rest length, so it pulls in
#               proportion to its length (rest length 0).  Cut-to-length
#               cords would not do: these models have enough freedom to
#               turn every strut until each cord just goes slack, a
#               state with no prestress at all.  A bar here takes its
#               load at the middle as well as the ends, so some bars end
#               up pulled rather than pushed; the model still balances.
#               A polyhedron whose struts settle through one another has
#               no sound model with straight rigid struts (the square
#               pyramid is one); the operator warns when that happens.
#
# References:
# - Kenneth Snelson, "Continuous tension, discontinuous compression
#   structures", US Patent 3,169,611, 1965.
# - R. Buckminster Fuller, "Tensile-integrity structures", US Patent
#   3,063,521, 1962.
# - H.-J. Schek, "The force density method for form finding and
#   computation of general networks", Computer Methods in Applied
#   Mechanics and Engineering 3(1), 1974, 115-134.
# - A. G. Tibert and S. Pellegrino, "Review of form-finding methods for
#   tensegrity structures", International Journal of Space Structures
#   18(4), 2003 (doi:10.1260/026635103322987940).
# - Mircea Draghicescu, "Tensegrity Polyhedra Models", Bridges 2022,
#   pp. 481-488 -- the polyhedron models and their duality.

bl_info = {
    "name": "Tensegrity",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Math Art > Odds & Ends",
    "description": "Tensegrity structures found by form-finding: "
                   "Snelson prisms, Fuller's expanded octahedron and "
                   "Draghicescu's polyhedron models",
    "category": "Add Mesh",
}

import math
import numpy as np

try:
    from .polyhedra.conway import apply_conway
except Exception:
    from polyhedra.conway import apply_conway


FAMILY_ITEMS = [
    ('PRISM', "Twisted Prism",
     "Snelson's prism: struts between two cable polygons, twisted into "
     "equilibrium"),
    ('OCTAHEDRON', "Expanded Octahedron",
     "Fuller's six-strut tensegrity, three parallel pairs of struts"),
    ('POLYHEDRON', "Polyhedron Model",
     "Draghicescu's model of a polyhedron: one strut per edge, cords "
     "from strut ends to strut middles"),
]

POLY_ITEMS = [
    ('T', "Tetrahedron", "6 struts"),
    ('C', "Cube / Octahedron", "12 struts; the cube and the octahedron "
                               "give the same model"),
    ('D', "Dodecahedron / Icosahedron", "30 struts"),
    ('P3', "Triangular Prism", "9 struts"),
    ('P5', "Pentagonal Prism", "15 struts"),
    ('A4', "Square Antiprism", "16 struts"),
    ('tT', "Truncated Tetrahedron", "18 struts"),
    ('tC', "Truncated Cube", "36 struts"),
    ('aC', "Cuboctahedron", "24 struts"),
    ('tI', "Truncated Icosahedron", "90 struts"),
    ('CUSTOM', "Conway Word", "Any Conway polyhedron word, e.g. tO, "
                              "kC, A5"),
]

STRUT_STIFFNESS = 1e4          # relative to the cables' 1


# --------------------------------------------------------------------
# The structure and its form-finding
# --------------------------------------------------------------------

class Structure:
    """Struts are node pairs (2b, 2b+1); a cable joins two attachment
    points, each a dict {node: weight} -- a strut end {i: 1}, or a point
    along a strut {i: 1 - t, j: t}."""

    def __init__(self, X, lengths, cables, rest):
        self.X = np.asarray(X, float)
        self.L = np.asarray(lengths, float)
        self.cables = list(cables)
        self.rest = np.asarray(rest, float)
        self.iterations = 0
        self.residual = float('inf')

    @property
    def m(self):
        return len(self.L)

    def _elements(self):
        """(rows, k, rest, slack): every strut and cable as a spring
        between two attachment points, row = attachment difference."""
        els = []
        for b in range(self.m):
            els.append(({2 * b: 1.0, 2 * b + 1: -1.0}, STRUT_STIFFNESS,
                        self.L[b], False))
        for (pa, pb), r in zip(self.cables, self.rest):
            g = dict(pa)
            for k, c in pb.items():
                g[k] = g.get(k, 0.0) - c
            els.append((g, 1.0, r, True))
        return els

    def relax(self, iterations=400, tol=1e-10):
        """Damped Newton on the spring energy; X is updated in place."""
        els = self._elements()
        n = len(self.X)
        idx = [np.array(list(g.keys())) for g, *_ in els]
        cof = [np.array(list(g.values())) for g, *_ in els]
        k = np.array([e[1] for e in els])
        L0 = np.array([e[2] for e in els])
        slack = np.array([e[3] for e in els])
        G = np.zeros((len(els), n))
        for e, (ii, cc) in enumerate(zip(idx, cof)):
            G[e, ii] = cc

        def state(X):
            v = G @ X
            l = np.linalg.norm(v, axis=1)
            s = l - L0
            act = ~(slack & (s < 0.0))
            return v, l, np.where(act, s, 0.0), act

        def energy(X):
            _v, _l, s, _a = state(X)
            return 0.5 * float(np.sum(k * s * s))

        X = self.X.copy()
        mu = 1e-6
        I3 = np.eye(3)
        g = None
        for it in range(iterations):
            v, l, s, act = state(X)
            u = v / np.maximum(l, 1e-15)[:, None]
            f = k * s
            grad = G.T @ (f[:, None] * u)
            g = grad.ravel()
            self.residual = float(np.abs(g).max())
            self.iterations = it
            if self.residual < tol:
                break
            H = np.zeros((3 * n, 3 * n))
            for e in np.nonzero(act)[0]:
                uu = np.outer(u[e], u[e])
                r = max(1.0 - L0[e] / l[e], 0.0)
                He = k[e] * (uu + r * (I3 - uu))
                ii, cc = idx[e], cof[e]
                for a, ca in zip(ii, cc):
                    for b, cb in zip(ii, cc):
                        H[3 * a:3 * a + 3, 3 * b:3 * b + 3] += ca * cb * He
            E0 = energy(X)
            while True:
                dx = np.linalg.solve(H + mu * np.eye(3 * n), -g)
                Xn = X + dx.reshape(n, 3)
                if energy(Xn) <= E0:
                    X, mu = Xn, max(mu / 3.0, 1e-12)
                    break
                mu *= 10.0
                if mu > 1e8:
                    break
            if mu > 1e8:
                break
        self.X = X - X.mean(axis=0)
        return self

    # -- reading the result -------------------------------------------

    def point(self, att):
        return sum(c * self.X[k] for k, c in att.items())

    def cable_forces(self):
        """(Pa, Pb, tension) per cable; tension 0 when slack."""
        out = []
        for (pa, pb), r in zip(self.cables, self.rest):
            A, B = self.point(pa), self.point(pb)
            l = float(np.linalg.norm(B - A))
            out.append((A, B, max(l - r, 0.0)))
        return out

    def equilibrium(self):
        """Largest out-of-balance force or moment on any strut, as a
        fraction of the largest cable tension.  A strut is a rigid body:
        the cables on it must cancel in total force and in moment."""
        F = np.zeros((self.m, 3))
        M = np.zeros((self.m, 3))
        Tmax = 1e-15
        C = 0.5 * (self.X[0::2] + self.X[1::2])
        for (pa, pb), (A, B, T) in zip(self.cables, self.cable_forces()):
            Tmax = max(Tmax, T)
            d = B - A
            u = d / max(np.linalg.norm(d), 1e-15)
            for att, P, sgn in ((pa, A, 1.0), (pb, B, -1.0)):
                b = next(iter(att)) // 2
                f = sgn * T * u
                F[b] += f
                M[b] += np.cross(P - C[b], f)
        span = float(np.ptp(self.X, axis=0).max())
        return max(np.abs(F).max(), np.abs(M).max() / span) / Tmax

    def compressed(self):
        """Every strut shorter than its own length: all in compression."""
        l = np.linalg.norm(self.X[0::2] - self.X[1::2], axis=1)
        return bool(np.all(l < self.L))

    def slack_cables(self):
        return sum(1 for _a, _b, T in self.cable_forces() if T <= 0.0)

    def closest_struts(self):
        """Smallest distance between two struts, over strut length."""
        P, Q = self.X[0::2], self.X[1::2]
        best = float('inf')
        for i in range(self.m):
            for j in range(i + 1, self.m):
                best = min(best, _segment_distance(P[i], Q[i], P[j], Q[j]))
        return best / float(self.L.mean())


def _segment_distance(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0.0, 1.0) if den > 1e-14 else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return float(np.linalg.norm((p1 + s * d1) - (p2 + t * d2)))


def _rest_from(X, cables, tension):
    """Rest lengths: each cable a fraction (1 - tension) of its length in
    the starting shape."""
    out = []
    for pa, pb in cables:
        A = sum(c * X[k] for k, c in pa.items())
        B = sum(c * X[k] for k, c in pb.items())
        out.append((1.0 - tension) * float(np.linalg.norm(B - A)))
    return out


# --------------------------------------------------------------------
# Families
# --------------------------------------------------------------------

def prism(n=3, height=1.4, tension=0.2):
    """Snelson's n-prism.  Strut i joins bottom node i to top node i;
    the side cable joins bottom i to top i - 1.  Started at the
    equilibrium twist with rest lengths from that shape, so it settles
    symmetric; the twist test then checks the solver, not the start."""
    X = []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        b = a + math.pi / 2.0 + math.pi / n
        X += [(math.cos(a), math.sin(a), 0.0),
              (math.cos(b), math.sin(b), height)]
    X = np.array(X)
    cables = []
    for i in range(n):
        j = (i + 1) % n
        cables.append(({2 * i: 1.0}, {2 * j: 1.0}))              # bottom
        cables.append(({2 * i + 1: 1.0}, {2 * j + 1: 1.0}))      # top
        cables.append(({2 * i: 1.0}, {2 * ((i - 1) % n) + 1: 1.0}))  # side
    L = np.linalg.norm(X[0::2] - X[1::2], axis=1)
    return Structure(X, L, cables, _rest_from(X, cables, tension))


def prism_twist(st):
    """Twist (degrees) of each strut: the angle from its bottom end to
    its top end, round the prism's axis."""
    B, T = st.X[0::2], st.X[1::2]
    cb, ct = B.mean(axis=0), T.mean(axis=0)
    ax = (ct - cb) / np.linalg.norm(ct - cb)

    def flat(p, c):
        v = p - c
        return v - (v @ ax) * ax

    e1 = flat(B[0], cb)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)

    def ang(v):
        return math.degrees(math.atan2(v @ e2, v @ e1))

    return [(ang(flat(T[i], ct)) - ang(flat(B[i], cb))) % 360.0
            for i in range(len(B))]


def expanded_octahedron(tension=0.2):
    """Fuller's expanded octahedron, started from the regular
    icosahedron's vertices: the six long diagonals parallel to the axes
    are struts, and the 24 icosahedron edges that do not join two
    parallel struts are cables."""
    phi = (1.0 + 5.0 ** 0.5) / 2.0
    V = []
    for a in (-1.0, 1.0):
        for b in (-phi, phi):
            V += [(0.0, a, b), (a, b, 0.0), (b, 0.0, a)]
    V = np.array(V)
    struts = []
    for i in range(12):
        for j in range(i + 1, 12):
            d = V[i] - V[j]
            if (abs(np.linalg.norm(d) - 2.0 * phi) < 1e-9
                    and np.count_nonzero(np.abs(d) > 1e-9) == 1):
                struts.append((i, j))
    order = [k for s in struts for k in s]
    node = {v: k for k, v in enumerate(order)}
    axis = {v: int(np.argmax(np.abs(V[s[0]] - V[s[1]])))
            for s in struts for v in s}
    cables = []
    for i in range(12):
        for j in range(i + 1, 12):
            if (abs(np.linalg.norm(V[i] - V[j]) - 2.0) < 1e-9
                    and axis[i] != axis[j]):
                cables.append(({node[i]: 1.0}, {node[j]: 1.0}))
    X = V[order]
    L = np.full(6, 2.0 * phi)
    return Structure(X, L, cables, _rest_from(X, cables, tension))


def polyhedron_model(word='T', balance=0.0, twist=0.4):
    """Draghicescu's model of the polyhedron named by a Conway word.

    Every edge becomes a strut of one common length, started on its edge
    and turned by `twist` radians about the outward normal at the edge's
    midpoint (the sense the cords will pull it, which keeps the struts
    clear of one another).  Round every face, taken counterclockwise
    from outside, the strut of edge (u, v) sends a cord from its v end
    to the middle of the strut of the next edge (v, w).  `balance`
    moves that middle point toward v (> 0: face loops grow, vertex loops
    shrink) or away from it."""
    V, F = apply_conway(word)
    V = np.asarray(V, float)
    V = V - V.mean(axis=0)
    V /= np.linalg.norm(V, axis=1).mean()
    edges = {}
    for f in F:
        for i in range(len(f)):
            key = frozenset((f[i], f[(i + 1) % len(f)]))
            if key not in edges:
                edges[key] = len(edges)
    E = len(edges)
    ends = {i: tuple(e) for e, i in edges.items()}
    length = float(np.mean([np.linalg.norm(V[a] - V[b])
                            for a, b in ends.values()]))
    X = np.zeros((2 * E, 3))
    node = {}
    c, s = math.cos(twist), math.sin(twist)
    for i in range(E):
        a, b = ends[i]
        mid = 0.5 * (V[a] + V[b])
        nrm = mid / max(np.linalg.norm(mid), 1e-12)
        d = (V[b] - V[a])
        d = 0.5 * length * d / np.linalg.norm(d)
        d = d * c + np.cross(nrm, d) * s
        X[2 * i], X[2 * i + 1] = mid - d, mid + d
        node[(i, a)], node[(i, b)] = 2 * i, 2 * i + 1
    t = 0.5 - float(balance)
    cables = []
    for f in F:
        k = len(f)
        for j in range(k):
            u, v, w = f[j], f[(j + 1) % k], f[(j + 2) % k]
            e1 = edges[frozenset((u, v))]
            e2 = edges[frozenset((v, w))]
            cables.append(({node[(e1, v)]: 1.0},
                           {node[(e2, v)]: t, node[(e2, w)]: 1.0 - t}))
    L = np.full(E, length)
    # elastic cords of rest length 0 (see the module header)
    return Structure(X, L, cables, [0.0] * len(cables))


def build(family='PRISM', sides=3, height=1.4, word='T', tension=0.2,
          balance=0.0, twist=0.4):
    if family == 'OCTAHEDRON':
        st = expanded_octahedron(tension)
    elif family == 'POLYHEDRON':
        st = polyhedron_model(word, balance, twist)
    else:
        st = prism(sides, height, tension)
    return st.relax()


# --------------------------------------------------------------------
# Mesh
# --------------------------------------------------------------------

def tube(verts, faces, mats, p, q, r, sides, mat, caps):
    """Append a closed or open cylinder from p to q."""
    d = q - p
    l = float(np.linalg.norm(d))
    if l < 1e-12 or r <= 0.0:
        return
    w = d / l
    a = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 \
        else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(w, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(w, e1)
    ang = 2.0 * math.pi * np.arange(sides) / sides
    ring = r * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
    base = len(verts)
    verts.extend(map(tuple, p + ring))
    verts.extend(map(tuple, q + ring))
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((base + i, base + j, base + sides + j, base + sides + i))
        mats.append(mat)
    if caps:
        faces.append(tuple(base + i for i in reversed(range(sides))))
        faces.append(tuple(base + sides + i for i in range(sides)))
        mats += [mat, mat]


def structure_mesh(st, strut_thickness=0.035, cable_thickness=0.014,
                   size=2.0, strut_sides=12, cable_sides=6):
    """(verts, faces, mats) fitted to a `size` cube: struts material 0
    (capped), cables material 1.  Thicknesses are diameters as fractions
    of the strut length."""
    X = st.X
    lo, hi = X.min(axis=0), X.max(axis=0)
    k = size / max(float((hi - lo).max()), 1e-12)
    ctr = 0.5 * (lo + hi)
    Lm = float(st.L.mean()) * k
    verts, faces, mats = [], [], []
    for b in range(st.m):
        tube(verts, faces, mats, (X[2 * b] - ctr) * k,
             (X[2 * b + 1] - ctr) * k, 0.5 * strut_thickness * Lm,
             strut_sides, 0, True)
    for A, B, T in st.cable_forces():
        tube(verts, faces, mats, (A - ctr) * k, (B - ctr) * k,
             0.5 * cable_thickness * Lm, cable_sides, 1, False)
    return verts, faces, mats


# --------------------------------------------------------------------
# Blender operator
# --------------------------------------------------------------------

try:
    import bpy
    from bpy.props import (IntProperty, FloatProperty, EnumProperty,
                           StringProperty, BoolProperty)
    from bpy_extras.object_utils import AddObjectHelper, object_data_add
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


if _IN_BLENDER:

    def _material(name, rgb, rough):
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

    class MESH_OT_tensegrity_add(bpy.types.Operator, AddObjectHelper):
        """Add a tensegrity: floating struts held apart by cables in
        tension, its shape found by form-finding"""
        bl_idname = "mesh.tensegrity_add"
        bl_label = "Tensegrity"
        bl_options = {'REGISTER', 'UNDO'}

        family: EnumProperty(
            name="Structure", items=FAMILY_ITEMS, default='PRISM',
            description="Which tensegrity to build")
        sides: IntProperty(
            name="Sides", default=3, min=3, max=12,
            description="Number of struts in the prism")
        height: FloatProperty(
            name="Height", default=1.4, min=0.3, max=4.0,
            description="Starting height of the prism against its "
                        "radius; the strut length follows from it")
        polyhedron: EnumProperty(
            name="Polyhedron", items=POLY_ITEMS, default='C',
            description="The polyhedron the model is of")
        word: StringProperty(
            name="Conway Word", default="tO",
            description="Conway notation for the polyhedron, e.g. tO, "
                        "kC, A5, Y5")
        balance: FloatProperty(
            name="Balance", default=0.0, min=-0.4, max=0.4,
            description="Slide the cords on each strut's middle: "
                        "positive opens the face loops (looks more like "
                        "the polyhedron), negative the vertex loops "
                        "(more like its dual)")
        twist: FloatProperty(
            name="Start Twist", default=23.0, min=0.0, max=60.0,
            description="Degrees each strut is turned off its edge "
                        "before the cords are tightened; another value "
                        "can settle into another shape")
        tension: FloatProperty(
            name="Tension", default=0.2, min=0.02, max=0.6,
            description="How much shorter each cable is cut than its "
                        "starting length: more tension, a tauter and "
                        "more compact structure. Polyhedron models use "
                        "elastic cords instead")
        strut_thickness: FloatProperty(
            name="Strut Thickness", default=0.035, min=0.005, max=0.3,
            description="Strut diameter as a fraction of strut length")
        cable_thickness: FloatProperty(
            name="Cable Thickness", default=0.014, min=0.001, max=0.1,
            description="Cable diameter as a fraction of strut length")

        def execute(self, context):
            word = self.word if self.polyhedron == 'CUSTOM' \
                else self.polyhedron
            try:
                st = build(self.family, self.sides, self.height, word,
                           self.tension, self.balance,
                           math.radians(self.twist))
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            verts, faces, mats = structure_mesh(
                st, self.strut_thickness, self.cable_thickness)
            me = bpy.data.meshes.new("Tensegrity")
            me.from_pydata(verts, [], faces)
            me.materials.append(_material("Tensegrity Strut",
                                          (0.62, 0.42, 0.22), 0.45))
            me.materials.append(_material("Tensegrity Cable",
                                          (0.05, 0.05, 0.06), 0.35))
            me.polygons.foreach_set('material_index', mats)
            me.validate()
            me.update()
            obj = object_data_add(context, me, operator=self)
            res = st.equilibrium()
            msg = ("Tensegrity: %d struts, %d cables; out of balance "
                   "%.1e, closest struts %.2f strut lengths apart"
                   % (st.m, len(st.cables), res, st.closest_struts()))
            slack = st.slack_cables()
            if slack:
                msg += "; %d cables slack" % slack
            clash = st.closest_struts() < self.strut_thickness
            if clash:
                msg += ("; struts pass through one another -- try "
                        "another Start Twist or Balance")
            self.report({'WARNING'} if res > 1e-4 or slack or clash
                        else {'INFO'}, msg)
            return {'FINISHED'}

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            lay.prop(self, 'family')
            if self.family == 'PRISM':
                lay.prop(self, 'sides')
                lay.prop(self, 'height')
            elif self.family == 'POLYHEDRON':
                lay.prop(self, 'polyhedron')
                if self.polyhedron == 'CUSTOM':
                    lay.prop(self, 'word')
                lay.prop(self, 'balance')
                lay.prop(self, 'twist')
            else:
                lay.prop(self, 'tension')
            col = lay.column(align=True)
            col.prop(self, 'strut_thickness')
            col.prop(self, 'cable_thickness')
            lay.prop(self, 'align')

    def _menu_func(self, context):
        self.layout.operator("mesh.tensegrity_add", icon='MOD_WIREFRAME')

    ADD_MENU = True   # the Math Art extension menu sets this False

    def register():
        bpy.utils.register_class(MESH_OT_tensegrity_add)
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.append(_menu_func)

    def unregister():
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.remove(_menu_func)
        bpy.utils.unregister_class(MESH_OT_tensegrity_add)


# --------------------------------------------------------------------
# Self-test (pure Python)
# --------------------------------------------------------------------

def _selftest():
    bad = []

    def sound(name, st, gap=0.05, pushed=True):
        """In balance, struts all pushing (a classical tensegrity), no
        slack cable, struts clear of one another."""
        res = st.equilibrium()
        if res > 1e-6:
            bad.append("%s out of balance %.1e" % (name, res))
        if pushed and not st.compressed():
            bad.append("%s strut not in compression" % name)
        if st.slack_cables():
            bad.append("%s %d slack cables" % (name, st.slack_cables()))
        if st.closest_struts() < gap:
            bad.append("%s struts touch (%.3f)" % (name,
                                                   st.closest_struts()))

    # the prism twists to 90 + 180/n, whatever its height and tension,
    # even from a disturbed start
    for n in (3, 4, 5, 6, 8):
        for h, tension in ((1.4, 0.2), (0.8, 0.35)):
            st = prism(n, h, tension)
            st.X = st.X + np.random.default_rng(n).normal(0, 0.03,
                                                          st.X.shape)
            st.relax()
            sound("prism %d" % n, st)
            tw = prism_twist(st)
            want = 90.0 + 180.0 / n
            if max(abs(t - want) for t in tw) > 1e-4:
                bad.append("prism %d twist %s, want %.4f"
                           % (n, np.round(tw, 5), want))
    # the expanded octahedron: 24 equal cables, struts sqrt(8/3) times
    # as long, from a disturbed start
    st = expanded_octahedron(0.25)
    st.X = st.X + np.random.default_rng(1).normal(0, 0.05, st.X.shape)
    st.relax()
    sound("expanded octahedron", st)
    cl = [np.linalg.norm(B - A) for A, B, _T in st.cable_forces()]
    sl = np.linalg.norm(st.X[0::2] - st.X[1::2], axis=1)
    if len(cl) != 24 or np.ptp(cl) > 1e-6 * np.mean(cl):
        bad.append("expanded octahedron cables unequal")
    if abs(sl.mean() / np.mean(cl) - math.sqrt(8.0 / 3.0)) > 1e-4:
        bad.append("expanded octahedron ratio %.6f"
                   % (sl.mean() / np.mean(cl)))
    # Draghicescu models: one strut per edge, two cords per strut, in
    # balance with every cord pulling and the struts apart
    shapes = {}
    for word, E in (('T', 6), ('C', 12), ('O', 12), ('P3', 9),
                    ('A4', 16), ('tT', 18), ('aC', 24)):
        st = polyhedron_model(word).relax()
        if st.m != E or len(st.cables) != 2 * E:
            bad.append("%s model %d struts %d cords" % (word, st.m,
                                                        len(st.cables)))
        sound("model %s" % word, st, pushed=False)
        P = st.X / st.L.mean()
        D = np.linalg.norm(P[:, None] - P[None], axis=2)
        shapes[word] = np.sort(D.ravel())
        per = np.zeros(2 * E)
        for pa, pb in st.cables:
            for k in pa:
                per[k] += 1
        if not np.all(per == 1):
            bad.append("%s: a strut end without exactly one cord" % word)
    # ...and a polyhedron and its dual give the same model (Draghicescu):
    # the cube's and the octahedron's are congruent, up to strut length
    if np.abs(shapes['C'] - shapes['O']).max() > 1e-5:
        bad.append("cube and octahedron models differ by %.2e"
                   % np.abs(shapes['C'] - shapes['O']).max())
    # mesh: struts and cables, fitted to the 2 m cube
    V, F, M = structure_mesh(prism(3).relax())
    if not F or set(M) != {0, 1} or np.abs(np.array(V)).max() > 1.2:
        bad.append("mesh")
    print("tensegrity: prisms twist to 90+180/n, expanded octahedron "
          "ratio sqrt(8/3), Draghicescu models in balance")
    print("RESULT:", "OK" if not bad else "BAD %s" % bad)
    assert not bad
