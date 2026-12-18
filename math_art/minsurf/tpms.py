# Triply-periodic minimal surfaces (nodal approximations).
#
# Part of the Math Art minimal-surface engine (`math_art/minsurf/`), split
# out of the former single-file `minimal_surface_toolkit.py`.  Numpy only --
# no `bpy` -- so the whole engine imports and self-tests headlessly; the
# registered Blender operators stay in the flat `minimal_surface_toolkit.py`
# front-end.
#
# Triply-periodic minimal surfaces via their standard nodal (level-set)
# approximations, meshed by marching tetrahedra.
#
# References:
#   H. A. Schwarz (P, D; Gesammelte Mathematische Abhandlungen, 1890).
#   A. H. Schoen, "Infinite periodic minimal surfaces without
#       self-intersections", NASA TN D-5541 (1970) -- gyroid, I-WP, F-RD.
#   E. R. Neovius (1883).  Inventory and nodal equations after Ken
#       Brakke's periodic-surface pages (kenbrakke.com/evolver); the
#       tier-2 sources are documented at the expansion block below.

import math
import numpy as np

try:
    from .. import geom_cache as _geom_cache
except ImportError:  # flat import outside the package
    import geom_cache as _geom_cache

TAU = 2.0 * math.pi


# ==========================================================================
# 2. Triply-periodic minimal surfaces (nodal approximations)
# ==========================================================================

def _f_p(x, y, z):
    return np.cos(x) + np.cos(y) + np.cos(z)

def _f_d(x, y, z):
    return (np.sin(x) * np.sin(y) * np.sin(z)
            + np.sin(x) * np.cos(y) * np.cos(z)
            + np.cos(x) * np.sin(y) * np.cos(z)
            + np.cos(x) * np.cos(y) * np.sin(z))

def _f_g(x, y, z):
    return (np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z)
            + np.sin(z) * np.cos(x))

def _f_neovius(x, y, z):
    return (3 * (np.cos(x) + np.cos(y) + np.cos(z))
            + 4 * np.cos(x) * np.cos(y) * np.cos(z))

def _f_iwp(x, y, z):
    return (2 * (np.cos(x) * np.cos(y) + np.cos(y) * np.cos(z)
                 + np.cos(z) * np.cos(x))
            - (np.cos(2 * x) + np.cos(2 * y) + np.cos(2 * z)))

def _f_frd(x, y, z):
    return (4 * np.cos(x) * np.cos(y) * np.cos(z)
            - (np.cos(2 * x) * np.cos(2 * y) + np.cos(2 * y) * np.cos(2 * z)
               + np.cos(2 * z) * np.cos(2 * x)))

def _f_lidinoid(x, y, z):
    return (0.5 * (np.sin(2 * x) * np.cos(y) * np.sin(z)
                   + np.sin(2 * y) * np.cos(z) * np.sin(x)
                   + np.sin(2 * z) * np.cos(x) * np.sin(y)
                   - np.cos(2 * x) * np.cos(2 * y)
                   - np.cos(2 * y) * np.cos(2 * z)
                   - np.cos(2 * z) * np.cos(2 * x)) + 0.15)

def _f_splitp(x, y, z):
    return (1.1 * (np.sin(2 * x) * np.sin(z) * np.cos(y)
                   + np.sin(2 * y) * np.sin(x) * np.cos(z)
                   + np.sin(2 * z) * np.sin(y) * np.cos(x))
            - 0.2 * (np.cos(2 * x) * np.cos(2 * y)
                     + np.cos(2 * y) * np.cos(2 * z)
                     + np.cos(2 * z) * np.cos(2 * x))
            - 0.4 * (np.cos(2 * x) + np.cos(2 * y) + np.cos(2 * z)))

def _f_scherk_tower(x, y, z):
    return np.sin(z) - np.sinh(x) * np.sinh(y)

TPMS = {
    'P': ("Schwarz P", _f_p, True),
    'D': ("Schwarz D", _f_d, True),
    'G': ("Gyroid", _f_g, True),
    'NEOVIUS': ("Neovius", _f_neovius, True),
    'IWP': ("Schoen I-WP", _f_iwp, True),
    'FRD': ("Schoen F-RD", _f_frd, True),
    'LIDINOID': ("Lidinoid", _f_lidinoid, True),
    'SPLITP': ("Split P", _f_splitp, True),
    'SCHERKT': ("Scherk Tower (singly periodic)", _f_scherk_tower, False),
}

# ==========================================================================
# Tier-2 nodal TPMS expansion
# ==========================================================================
# Additional published nodal (Fourier level-set) approximations of triply
# periodic minimal surfaces, plus infrastructure for non-cubic unit cells
# and a level-offset parameter (the constant c in F(x,y,z) = c, which
# sweeps each field's offset family of companion surfaces).
#
# Every field below transcribes a PUBLISHED nodal formula; none are
# invented here.  The equations are taken from the peer-reviewed
# compilation by Fisher et al. (2023), which normalized the forms first
# derived in the primary sources cited per surface.
#
# References:
#   H. G. von Schnering and R. Nesper, "Nodal surfaces of Fourier
#       series: fundamental invariants of structured matter",
#       Z. Phys. B Condensed Matter 83 (1991) 407-412.
#       doi:10.1007/BF01313411  [C(D), C(Y), +-Y, C(+-Y), S nodal forms]
#   H. G. von Schnering, M. Oehme, G. Rudolf, "Three-dimensional
#       periodic nodal surfaces which envelope the threefold and
#       fourfold cubic rod packings", Acta Chem. Scand. 45 (1991)
#       873-876.  doi:10.3891/acta.chem.scand.45-0873  [C(I2-Y**)]
#   M. Wohlgemuth, N. Yufa, J. Hoffman, E. L. Thomas, "Triply periodic
#       bicontinuous cubic microdomain morphologies by symmetries",
#       Macromolecules 34 (2001) 6083-6089.  doi:10.1021/ma0019499
#       [O,C-TO (OCTO), G', F-RD variant]
#   D. A. Hoffman, J. T. Hoffman, M. Weber, et al., "Table of
#       Surfaces", The Scientific Graphics Project, MSRI (2003).
#       [D' and further G'/OCTO forms]
#   J. W. Fisher, S. W. Miller, J. Bartolai, T. W. Simpson,
#       M. A. Yukish, "Catalog of triply periodic minimal surfaces,
#       equation-based lattice structures, and their homogenized
#       property data", Data in Brief 49 (2023) 109311.
#       doi:10.1016/j.dib.2023.109311  [equation compilation; K, Q*,
#       Triplane/F recommendations]
#   W. Fischer and E. Koch, "On 3-periodic minimal surfaces",
#       Z. Kristallogr. 179 (1987) 31-52, and E. Koch, W. Fischer,
#       "On 3-periodic minimal surfaces with non-cubic symmetry",
#       Z. Kristallogr. 183 (1988) 129-152.
#       doi:10.1524/zkri.1988.183.14.129  [the S, C(S), Y families]
#   E. Koch and W. Fischer, "Triply periodic minimal balance surfaces:
#       a correction", Acta Crystallogr. A 49 (1993) 209-210.
#       doi:10.1107/S0108767392007591  [C(S) = P and Y = D as minimal
#       surfaces; the nodal geometries remain distinct]
#   A. H. Schoen, "Infinite periodic minimal surfaces without
#       self-intersections", NASA TN D-5541 (1970).  [O,C-TO]
#   H. Karcher, "The triply periodic minimal surfaces of Alan Schoen
#       and their constant mean curvature companions", Manuscripta
#       Math. 64 (1989) 291-357.  doi:10.1007/BF01165824  [K surface]
#   E. A. Lord and A. L. Mackay, "Periodic minimal surfaces of cubic
#       symmetry", Current Science 85 (2003) 346-362.  [Triplane / F
#       family context; survey]
#
# Shorthand used in the comments below: Ci = cos(i), Si = sin(i),
# C2x = cos(2x), etc., with coordinates in radians (period 2*pi).


def _tpms2_f_octo(x, y, z):
    # Schoen O,C-TO: 0.6(CxCy+CyCz+CzCx) - 0.4(Cx+Cy+Cz) + 0.25
    # (Wohlgemuth et al. 2001 form, level constant per Fisher et al.)
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    return 0.6 * (cx * cy + cy * cz + cz * cx) - 0.4 * (cx + cy + cz) + 0.25


def _tpms2_f_fk_s(x, y, z):
    # Fischer-Koch S: C2x Sy Cz + Cx C2y Sz + Sx Cy C2z
    # (von Schnering & Nesper 1991)
    return (np.cos(2 * x) * np.sin(y) * np.cos(z)
            + np.cos(x) * np.cos(2 * y) * np.sin(z)
            + np.sin(x) * np.cos(y) * np.cos(2 * z))


def _tpms2_f_fk_cs(x, y, z):
    # Fischer-Koch C(S): (C2x+C2y+C2z) + 2(S3x S2y Cz + Cx S3y S2z
    #   + S2x Cy S3z) + 2(S2x C3y Sz + Sx S2y C3z + C3x Sy S2z)
    # (Koch & Fischer 1988 surface; nodal form per Fisher et al. 2023)
    return (np.cos(2 * x) + np.cos(2 * y) + np.cos(2 * z)
            + 2 * (np.sin(3 * x) * np.sin(2 * y) * np.cos(z)
                   + np.cos(x) * np.sin(3 * y) * np.sin(2 * z)
                   + np.sin(2 * x) * np.cos(y) * np.sin(3 * z))
            + 2 * (np.sin(2 * x) * np.cos(3 * y) * np.sin(z)
                   + np.sin(x) * np.sin(2 * y) * np.cos(3 * z)
                   + np.cos(3 * x) * np.sin(y) * np.sin(2 * z)))


def _tpms2_f_fk_y(x, y, z):
    # Fischer-Koch Y: CxCyCz + SxSySz + (S2xSy + S2ySz + SxS2z)
    #   + (CxS2y + CyS2z + S2xCz)   (Koch & Fischer 1988)
    return (np.cos(x) * np.cos(y) * np.cos(z)
            + np.sin(x) * np.sin(y) * np.sin(z)
            + np.sin(2 * x) * np.sin(y) + np.sin(2 * y) * np.sin(z)
            + np.sin(x) * np.sin(2 * z)
            + np.cos(x) * np.sin(2 * y) + np.cos(y) * np.sin(2 * z)
            + np.sin(2 * x) * np.cos(z))


def _tpms2_f_fk_pmy(x, y, z):
    # Fischer-Koch +-Y (PMY): 2 CxCyCz + S2xSy + S2ySz + SxS2z
    # (von Schnering & Nesper 1991)
    return (2 * np.cos(x) * np.cos(y) * np.cos(z)
            + np.sin(2 * x) * np.sin(y) + np.sin(2 * y) * np.sin(z)
            + np.sin(x) * np.sin(2 * z))


def _tpms2_f_fk_cpmy(x, y, z):
    # Fischer-Koch C(+-Y): -2 CxCyCz + S2xSy + S2ySz + SxS2z
    # (von Schnering & Nesper 1991)
    return (-2 * np.cos(x) * np.cos(y) * np.cos(z)
            + np.sin(2 * x) * np.sin(y) + np.sin(2 * y) * np.sin(z)
            + np.sin(x) * np.sin(2 * z))


def _tpms2_f_fk_cy(x, y, z):
    # Fischer-Koch C(Y): -SxSySz + S2xSy + S2ySz + SxS2z - CxCyCz
    #   + S2xCz + CxS2y + CyS2z   (von Schnering & Nesper 1991)
    return (-np.sin(x) * np.sin(y) * np.sin(z)
            + np.sin(2 * x) * np.sin(y) + np.sin(2 * y) * np.sin(z)
            + np.sin(x) * np.sin(2 * z)
            - np.cos(x) * np.cos(y) * np.cos(z)
            + np.sin(2 * x) * np.cos(z) + np.cos(x) * np.sin(2 * y)
            + np.cos(y) * np.sin(2 * z))


def _tpms2_f_cd(x, y, z):
    # Complementary D, C(D): cos(3x+y)Cz - sin(3x-y)Sz + cos(x+3y)Cz
    #   + sin(x-3y)Sz + cos(x-y)C3z - sin(x+y)S3z
    # (von Schnering & Nesper 1991)
    return (np.cos(3 * x + y) * np.cos(z) - np.sin(3 * x - y) * np.sin(z)
            + np.cos(x + 3 * y) * np.cos(z) + np.sin(x - 3 * y) * np.sin(z)
            + np.cos(x - y) * np.cos(3 * z) - np.sin(x + y) * np.sin(3 * z))


def _tpms2_f_cg(x, y, z):
    # Complementary Gyroid C(G) (a.k.a. C(Y**)): 3(SxCy + SyCz + CxSz)
    #   + 2(S3xCy + S3yCz + CxS3z) - 2(SxC3y + SyC3z + C3xSz)
    # (Fisher et al. 2023 compilation)
    return (3 * (np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z)
                 + np.cos(x) * np.sin(z))
            + 2 * (np.sin(3 * x) * np.cos(y) + np.sin(3 * y) * np.cos(z)
                   + np.cos(x) * np.sin(3 * z))
            - 2 * (np.sin(x) * np.cos(3 * y) + np.sin(y) * np.cos(3 * z)
                   + np.cos(3 * x) * np.sin(z)))


def _tpms2_f_gprime(x, y, z):
    # G' (alternating-gyroid family): S2x Cy Sz + Sx S2y Cz
    #   + Cx Sy S2z + 0.32   (Wohlgemuth et al. 2001)
    return (np.sin(2 * x) * np.cos(y) * np.sin(z)
            + np.sin(x) * np.sin(2 * y) * np.cos(z)
            + np.cos(x) * np.sin(y) * np.sin(2 * z) + 0.32)


def _tpms2_f_dprime(x, y, z):
    # D': 1/2(CxCyCz + CxSySz + SxCySz + SxSyCz)
    #   - 1/2(S2xS2y + S2yS2z + S2zS2x) - 0.2
    # (Hoffman et al. 2003, MSRI Scientific Graphics Project)
    return (0.5 * (np.cos(x) * np.cos(y) * np.cos(z)
                   + np.cos(x) * np.sin(y) * np.sin(z)
                   + np.sin(x) * np.cos(y) * np.sin(z)
                   + np.sin(x) * np.sin(y) * np.cos(z))
            - 0.5 * (np.sin(2 * x) * np.sin(2 * y)
                     + np.sin(2 * y) * np.sin(2 * z)
                     + np.sin(2 * z) * np.sin(2 * x)) - 0.2)


def _tpms2_f_k(x, y, z):
    # Karcher K: 0.3(Cx+Cy+Cz) + 0.3(CxCy+CyCz+CzCx)
    #   - 0.4(C2x+C2y+C2z) + 0.2
    # (surface: Karcher 1989; nodal fit per Fisher et al. 2023)
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    return (0.3 * (cx + cy + cz) + 0.3 * (cx * cy + cy * cz + cz * cx)
            - 0.4 * (np.cos(2 * x) + np.cos(2 * y) + np.cos(2 * z)) + 0.2)


def _tpms2_f_ci2y(x, y, z):
    # C(I2-Y**) rod-packing nodal surface: 2(S2x Cy Sz + Sx S2y Cz
    #   + Cx Sy S2z) + C2xC2y + C2yC2z + C2xC2z
    # (von Schnering, Oehme & Rudolf 1991)
    return (2 * (np.sin(2 * x) * np.cos(y) * np.sin(z)
                 + np.sin(x) * np.sin(2 * y) * np.cos(z)
                 + np.cos(x) * np.sin(y) * np.sin(2 * z))
            + np.cos(2 * x) * np.cos(2 * y)
            + np.cos(2 * y) * np.cos(2 * z)
            + np.cos(2 * x) * np.cos(2 * z))


def _tpms2_f_frd2(x, y, z):
    # Schoen F-RD, Wohlgemuth variant: 8 CxCyCz + C2xC2yC2z
    #   - (C2xC2y + C2yC2z + C2zC2x)   (Wohlgemuth et al. 2001)
    c2x, c2y, c2z = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)
    return (8 * np.cos(x) * np.cos(y) * np.cos(z) + c2x * c2y * c2z
            - (c2x * c2y + c2y * c2z + c2z * c2x))


TPMS.update({
    'OCTO': ("Schoen O,C-TO (nodal approximation)", _tpms2_f_octo, True),
    'FK_S': ("Fischer-Koch S (nodal approximation)", _tpms2_f_fk_s, True),
    'FK_CS': ("Fischer-Koch C(S) (nodal approximation)",
              _tpms2_f_fk_cs, True),
    'FK_Y': ("Fischer-Koch Y (nodal approximation)", _tpms2_f_fk_y, True),
    'FK_PMY': ("Fischer-Koch +-Y (nodal approximation)",
               _tpms2_f_fk_pmy, True),
    'FK_CPMY': ("Fischer-Koch C(+-Y) (nodal approximation)",
                _tpms2_f_fk_cpmy, True),
    'FK_CY': ("Fischer-Koch C(Y) (nodal approximation)",
              _tpms2_f_fk_cy, True),
    'CD': ("Complementary D (nodal approximation)", _tpms2_f_cd, True),
    'CG': ("Complementary Gyroid (nodal approximation)",
           _tpms2_f_cg, True),
    'GPRIME': ("G' Alternating Gyroid (nodal approximation)",
               _tpms2_f_gprime, True),
    'DPRIME': ("D' (nodal approximation)", _tpms2_f_dprime, True),
    'KSURF': ("Karcher K (nodal approximation)", _tpms2_f_k, True),
    'CI2Y': ("C(I2-Y**) Rod Packing (nodal approximation)",
             _tpms2_f_ci2y, True),
    'FRD2': ("Schoen F-RD (Wohlgemuth variant, nodal)",
             _tpms2_f_frd2, True),
})

# Considered but DEFERRED (verified unsound as zero level sets, so they
# do not ship -- see BACKLOG):
#   Q* / ST1  ((Cx - 2Cy)Cz - sqrt3 Sz (Cx-y - Cx) + Cx-y Cz): the zero
#       set has genuine critical points (at the origin every sine factor
#       vanishes), i.e. a cone singularity -- not embedded at c = 0.
#   Triplane / F  (CxCyCz = c): c = 0 degenerates to three orthogonal
#       plane sets; every c > 0 yields an array of DISCONNECTED closed
#       bubbles (Fisher et al. note the equation misses the tunnels of
#       Brakke's true Triplane TPMS).
#   W, G'2, Slotted-P, P+C(P), double G/D/P, tubular G/D/P: singular at
#       c = 0, unclear provenance, or not single/minimal surfaces.
#   Schwarz H, CLP, Schoen H'-T, S'-S'', I6, C(H): genuine TPMS but NO
#       published nodal formula exists (the Fisher et al. 2023 catalog,
#       which collects every known nodal fit, omits them); their exact
#       Weierstrass data lives in research/msblog_harvest.

# Built-in level offsets: rows whose PUBLISHED canonical member sits at
# a nonzero level of the field (the operator's Level Offset adds on
# top).  Currently none ship, but the mechanism is load-bearing for the
# offset-family UI and future rows.
tpms2_DEFAULT_OFFSET = {}

# Per-row lattice matrices for non-cubic unit cells: a 3x3 matrix mapping
# fractional cell coordinates (each 2*pi-periodic) to Cartesian space, in
# units of one cubic period.  Rows absent here use the identity (cubic).
# A hexagonal cell (for H-family fields defined on hexagonal axes) is
# M = [[1, -1/2, 0], [0, sqrt(3)/2, 0], [0, 0, c/a]].  No shipped row
# needs one yet -- kept as infrastructure (exercised by the self-test).
tpms2_LATTICE = {}

TPMS2_HEX_LATTICE = (
    (1.0, -0.5, 0.0),
    (0.0, math.sqrt(3.0) / 2.0, 0.0),
    (0.0, 0.0, 1.0),
)


def tpms2_cell_matrix(kind, aspect=1.0):
    """Cell matrix for `kind` with the z column scaled by `aspect`
    (the tetragonal c/a ratio).  Returns None when the cell is the
    plain cubic one (identity, aspect 1) so the caller can skip the
    transform entirely."""
    base = tpms2_LATTICE.get(kind)
    if base is None and abs(aspect - 1.0) < 1e-12:
        return None
    M = np.array(base if base is not None else np.eye(3), dtype=float)
    M[:, 2] *= float(aspect)
    return M

# ===================== end tier-2 nodal TPMS expansion ====================


# cube corners (i,j,k offsets) and a 6-tetrahedra decomposition sharing
# the 0-6 diagonal
_CUBE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
         (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
_TETS = [(0, 5, 1, 6), (0, 1, 2, 6), (0, 2, 3, 6),
         (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6)]
# sign-pattern cases for one tetrahedron: bit set = corner value < 0
_ONE = {1: (0, (1, 2, 3)), 2: (1, (0, 2, 3)),
        4: (2, (0, 1, 3)), 8: (3, (0, 1, 2)),
        14: (0, (1, 2, 3)), 13: (1, (0, 2, 3)),
        11: (2, (0, 1, 3)), 7: (3, (0, 1, 2))}
_TWO = {3: ((0, 1), (2, 3)), 5: ((0, 2), (1, 3)), 9: ((0, 3), (1, 2)),
        6: ((1, 2), (0, 3)), 10: ((1, 3), (0, 2)), 12: ((2, 3), (0, 1))}


def _orientation_flags():
    """Whether each (tet, sign-case) emits triangles wound against
    the field gradient. Calibrated on an exact linear field, where
    the crossing polygon is exactly perpendicular to the gradient --
    so the flags are combinatorial and immune to sliver triangles."""
    flags = {}
    cube = np.array(_CUBE, dtype=float)
    for ti, tet in enumerate(_TETS):
        P = cube[list(tet)]                       # (4,3) corners
        M = P[1:] - P[0]                          # for gradient solve
        for cd in list(_ONE) + list(_TWO):
            f = np.where([cd >> i & 1 for i in range(4)], -1.0, 1.0)
            g = np.linalg.solve(M, f[1:] - f[0])  # exact gradient

            def x(ci, cj):
                t = f[ci] / (f[ci] - f[cj])
                return P[ci] + t * (P[cj] - P[ci])

            if cd in _ONE:
                lone, (o0, o1, o2) = _ONE[cd]
                p0, p1, p2 = x(lone, o0), x(lone, o1), x(lone, o2)
            else:
                (n0, n1), (q0, q1) = _TWO[cd]
                p0, p1, p2 = x(n0, q0), x(n0, q1), x(n1, q1)
            n = np.cross(p1 - p0, p2 - p0)
            flags[(ti, cd)] = float(np.dot(n, g)) < 0.0
    return flags


_ORIENT = None


def _empty():
    """Fresh empty result.  Deliberately not a shared module-level
    constant: callers own what they are handed and some edit it in
    place, so handing out the same two arrays twice would let one
    caller's edit surface in another's result."""
    return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)

# Grid points per slab (see marching_tets).  The whole extraction is
# driven slab-wise so that peak memory is O(nx*ny*slab) rather than
# O(nx*ny*nz); a grid below this size is a single slab and takes exactly
# the same code path, so there is no separate "small" case to get wrong.
_SLAB_POINTS = 4_000_000

_BIG = 1e30             # stand-in for a non-finite sample


def marching_tets(field, box_min, box_max, res, nudge=1e-9):
    """Extract the zero level set of `field` on a res[0]xres[1]xres[2]
    sample grid over the box. Returns (verts (n,3), tris (m,3)) with
    triangle winding oriented along the field gradient.

    `field` is either a callable f(X, Y, Z) -> values, or an already
    sampled (nx, ny, nz) array of values on exactly that grid.  The
    array form exists so an expensive field is not re-evaluated: the
    orbital builder marches several level sets of ONE LCAO field, and
    the IFS density builders already hold their grid.

    Samples landing exactly on the surface -- Schwarz P at its lattice
    points, say -- give degenerate crossings, so they are displaced by
    `nudge`.  That is an ABSOLUTE value, deliberately: making it
    relative to the field's amplitude would make the result depend on
    how the grid was split into slabs.  A field working at a very small
    amplitude (everywhere below `nudge`) would collapse to an empty
    mesh, so such a caller must scale this down to match.
    """
    nx, ny, nz = (r + 1 for r in res)
    xs = np.linspace(box_min[0], box_max[0], nx)
    ys = np.linspace(box_min[1], box_max[1], ny)
    zs = np.linspace(box_min[2], box_max[2], nz)
    npt = nx * ny * nz          # grid points; also the edge-key radix

    grid = None
    if not callable(field):
        grid = np.asarray(field, dtype=float)
        if grid.shape != (nx, ny, nz):
            raise ValueError('sampled field has shape %r, expected %r'
                             % (grid.shape, (nx, ny, nz)))

    global _ORIENT
    if _ORIENT is None:
        _ORIENT = _orientation_flags()

    layers = max(1, min(nz - 1, int(_SLAB_POINTS // max(nx * ny, 1))))

    key_blocks, pos_blocks, tri_blocks = [], [], []
    nvert = 0
    prev = None            # last plane already evaluated, carried forward
    for k0 in range(0, nz - 1, layers):
        k1 = min(k0 + layers, nz - 1)          # cell layers [k0, k1)
        # planes k0..k1 inclusive bound those cells; the shared plane is
        # CARRIED from the previous slab, never re-evaluated, so every
        # sample is computed exactly once and the crossings on that
        # plane come out bitwise identical in both slabs
        first = k0 if prev is None else k0 + 1
        sub = _sample(field, grid, xs, ys, zs, first, k1 + 1, nudge)
        if prev is not None:
            sub = np.concatenate([prev[:, :, None], sub], axis=2)
        prev = sub[:, :, -1].copy()

        keys = _slab_tris(sub, k0, ny, nz, npt)
        if keys is None:
            continue
        uniq, inv = np.unique(keys.ravel(), return_inverse=True)
        key_blocks.append(uniq)
        pos_blocks.append(_edge_points(uniq, npt, sub, k0,
                                       xs, ys, zs, ny, nz))
        tri_blocks.append(inv.reshape(-1, 3).astype(np.int64) + nvert)
        nvert += len(uniq)

    if not key_blocks:
        return _empty()

    # one global weld across slabs: an edge lying in a shared plane is
    # emitted by both neighbours, with the same key and the same
    # position, so it collapses here
    allkeys = np.concatenate(key_blocks)
    verts = np.concatenate(pos_blocks, axis=0)
    tris = np.concatenate(tri_blocks, axis=0)
    _, keep, back = np.unique(allkeys, return_index=True,
                              return_inverse=True)
    verts = verts[keep]
    tris = back.ravel()[tris]

    # Second, COSMETIC weld: distinct lattice edges can still produce
    # crossings at (nearly) the same point -- systematically so for the
    # TPMS fields whose zero set passes exactly through lattice points,
    # where the nudge below puts t ~ 1e-9 and a whole fan of edges
    # around one grid point collapses to it.  Merging those and dropping
    # the resulting degenerate triangles is what the old quantized weld
    # did; keeping it avoids regressing the shipped TPMS meshes with
    # zero-area slivers.
    #
    # This pass CANNOT reopen the surface the way welding on position
    # alone could: watertightness is already guaranteed one layer down
    # by the edge keys, so a quantization bin boundary that separates
    # two near-coincident vertices merely leaves them separate.  It also
    # runs over the unique crossings (~nverts) rather than over every
    # triangle corner (3*ntri), which is ~6x less work.
    eps = max(np.max(box_max) - np.min(box_min), 1.0) * 1e-6
    q = np.round(verts / eps).astype(np.int64)
    _, first, back = np.unique(q, axis=0, return_index=True,
                               return_inverse=True)
    verts = verts[first]
    tris = back.ravel()[tris]
    good = ((tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2])
            & (tris[:, 0] != tris[:, 2]))
    return verts, tris[good]


def _sample(field, grid, xs, ys, zs, k0, k1, nudge):
    """Field values on planes z[k0:k1], as an array we own.

    Never writes into the caller's grid, and never leaves a non-finite
    value in play: NaN reads as "outside" (+_BIG) and +-inf keeps its
    sign, so a blown-up field yields empty or clipped geometry instead
    of NaN vertices."""
    if grid is not None:
        sub = grid[:, :, k0:k1]
    else:
        X, Y, Z = np.meshgrid(xs, ys, zs[k0:k1], indexing='ij')
        sub = np.asarray(field(X, Y, Z), dtype=float)
    bad = ~np.isfinite(sub)
    if bad.any():
        sub = np.where(bad, np.where(sub < 0.0, -_BIG, _BIG), sub)
    # np.where allocates, so this also decouples us from `grid`
    return np.where(np.abs(sub) < nudge, nudge, sub)


def _slab_tris(sub, k0, ny, nz, npt):
    """Triangles of one z-slab, as (ntri, 3) GLOBAL lattice-edge keys.

    Returns None when the slab holds no crossing at all."""
    snx, sny, snz = sub.shape
    cx, cy, cz = snx - 1, sny - 1, snz - 1

    # ---- active-cell compression -------------------------------------
    # A cube whose 8 corners share a sign emits nothing: codes 0 and 15
    # appear in neither _ONE nor _TWO.  Finding those up front, from 8
    # strided boolean VIEWS of the sign grid (no index arrays, no
    # copies), makes every downstream array O(surface) instead of
    # O(volume) -- typically 1-15% of the cells.  The corner offsets
    # collapse to scalars because the flat index is affine in (i,j,k):
    #   flat(i+oi, j+oj, k+ok) = flat(i,j,k) + flat(oi,oj,ok).
    neg = sub < 0.0
    any_neg = np.zeros((cx, cy, cz), dtype=bool)
    all_neg = np.ones((cx, cy, cz), dtype=bool)
    for oi, oj, ok in _CUBE:
        c = neg[oi:oi + cx, oj:oj + cy, ok:ok + cz]
        any_neg |= c
        all_neg &= c
    active = np.flatnonzero(any_neg & ~all_neg)
    del neg, any_neg, all_neg
    if active.size == 0:
        return None

    ai, rem = np.divmod(active, cy * cz)
    aj, ak = np.divmod(rem, cz)
    del active, rem
    # local index addresses this slab's samples; global index addresses
    # the whole grid and is what the edge keys are built from, so keys
    # agree across slab boundaries
    loc = (ai * sny + aj) * snz + ak
    glo = (ai * ny + aj) * nz + (ak + k0)
    del ai, aj, ak
    lcorner = [loc + (o[0] * sny + o[1]) * snz + o[2] for o in _CUBE]
    gcorner = [glo + (o[0] * ny + o[1]) * nz + o[2] for o in _CUBE]

    flat = sub.ravel()
    out = []
    for ti, (a, b, c, d) in enumerate(_TETS):
        fa = flat[lcorner[a]]
        fb = flat[lcorner[b]]
        fc = flat[lcorner[c]]
        fd = flat[lcorner[d]]
        code = ((fa < 0).astype(np.int8) | ((fb < 0) << 1)
                | ((fc < 0) << 2) | ((fd < 0) << 3))
        tet = (gcorner[a], gcorner[b], gcorner[c], gcorner[d])
        # one pass tells us which of the 14 cases are actually present,
        # instead of 14 full comparisons against the active set
        present = np.bincount(code.ravel(), minlength=16)

        def edge(sel, ci, cj):
            """Identify a crossing by the LATTICE EDGE it lies on, as the
            packed key min*npt + max.  Welding on this rather than on a
            quantized position makes the mesh watertight by
            construction: the same crossing reached from two different
            tetrahedra yields the same key, whereas interpolating it as
            a->b in one and b->a in the other gives t and 1-t -- equal in
            exact arithmetic but NOT bitwise, so a pair straddling a
            quantization bin used to weld apart and open the surface."""
            ia, ib = tet[ci][sel], tet[cj][sel]
            return np.minimum(ia, ib) * npt + np.maximum(ia, ib)

        for cd, (lone, others) in _ONE.items():
            if not present[cd]:
                continue
            sel = np.nonzero(code == cd)[0]
            p0 = edge(sel, lone, others[0])
            p1 = edge(sel, lone, others[1])
            p2 = edge(sel, lone, others[2])
            if _ORIENT[(ti, cd)]:
                p1, p2 = p2, p1
            out.append(np.stack([p0, p1, p2], axis=1))
        for cd, ((n0, n1), (pp0, pp1)) in _TWO.items():
            if not present[cd]:
                continue
            sel = np.nonzero(code == cd)[0]
            q0 = edge(sel, n0, pp0)
            q1 = edge(sel, n0, pp1)
            q2 = edge(sel, n1, pp1)
            q3 = edge(sel, n1, pp0)
            if _ORIENT[(ti, cd)]:
                q1, q3 = q3, q1
            out.append(np.stack([q0, q1, q2], axis=1))
            out.append(np.stack([q0, q2, q3], axis=1))

    return np.concatenate(out, axis=0) if out else None


def _edge_points(keys, npt, sub, k0, xs, ys, zs, ny, nz):
    """Interpolate ONE crossing per unique lattice edge.

    Doing this after the weld rather than before is the second half of
    the edge-keying win: a crossing is shared by ~6 triangles, so the
    interpolation and its gathers run ~6x less often.  Endpoint
    coordinates come from index arithmetic, which is why no (npt, 3)
    position array is ever built."""
    sny, snz = sub.shape[1], sub.shape[2]
    flat = sub.ravel()

    def where(idx):
        i, rem = np.divmod(idx, ny * nz)
        j, k = np.divmod(rem, nz)
        # every point an edge of this slab touches lies inside the slab
        return i, j, k, (i * sny + j) * snz + (k - k0)

    mn, mx = np.divmod(keys, npt)
    ia, ja, ka, la = where(mn)
    ib, jb, kb, lb = where(mx)
    va, vb = flat[la], flat[lb]
    t = va / (va - vb)
    pa = np.stack([xs[ia], ys[ja], zs[ka]], axis=-1)
    pb = np.stack([xs[ib], ys[jb], zs[kb]], axis=-1)
    return pa + t[:, None] * (pb - pa)


def clip_to_sphere(verts, faces, radius):
    """Clip a mesh to the ball of radius `radius` about the origin.

    Sutherland-Hodgman against the sphere, one face at a time: corners
    inside are kept, and where an edge crosses, the crossing point is
    solved for exactly (|a + t(b - a)| = r is a quadratic in t) rather
    than approximated.  So the cut edge lies ON the sphere and comes out
    smooth, instead of following the face boundaries in a staircase the
    way dropping whole faces would.

    A clipped surface has an open edge where it had none, which is
    exactly what the rim curve is for -- sweeping a tube along it gives
    the wire-rimmed sphere of TPMS that this option exists to make.

    Returns (verts, faces); faces may be triangles or larger polygons.
    """
    V = np.asarray(verts, dtype=float)
    r = float(radius)
    if r <= 0.0 or not len(V):
        return verts, faces
    d = np.linalg.norm(V, axis=1) - r          # <= 0 is inside

    out_v = [tuple(p) for p in V]
    cache = {}

    def cross(i, j):
        """Where segment i->j meets the sphere, cached per edge."""
        key = (i, j) if i < j else (j, i)
        hit = cache.get(key)
        if hit is not None:
            return hit
        a_, b_ = V[key[0]], V[key[1]]
        e = b_ - a_
        qa = float(e @ e)
        qb = 2.0 * float(a_ @ e)
        qc = float(a_ @ a_) - r * r
        t = 0.5
        if abs(qa) > 1e-30:
            disc = qb * qb - 4.0 * qa * qc
            if disc >= 0.0:
                sq = math.sqrt(disc)
                for cand in ((-qb - sq) / (2.0 * qa),
                             (-qb + sq) / (2.0 * qa)):
                    if -1e-9 <= cand <= 1.0 + 1e-9:
                        t = min(1.0, max(0.0, cand))
                        break
        out_v.append(tuple(a_ + t * e))
        idx = len(out_v) - 1
        cache[key] = idx
        return idx

    out_f = []
    for f in faces:
        n = len(f)
        if n < 3:
            continue
        idx = [int(k) for k in f]
        if all(d[k] <= 0.0 for k in idx):
            out_f.append(tuple(idx))
            continue
        if all(d[k] > 0.0 for k in idx):
            continue
        poly = []
        for k in range(n):
            a_i, b_i = idx[k], idx[(k + 1) % n]
            ain, bin_ = d[a_i] <= 0.0, d[b_i] <= 0.0
            if ain:
                poly.append(a_i)
            if ain != bin_:
                poly.append(cross(a_i, b_i))
        # drop repeats the clip can produce when a corner sits on the
        # sphere; a polygon needs three distinct corners to be a face
        clean = []
        for k in poly:
            if not clean or k != clean[-1]:
                clean.append(k)
        if len(clean) > 1 and clean[0] == clean[-1]:
            clean.pop()
        if len(clean) >= 3:
            out_f.append(tuple(clean))

    used = sorted({k for f in out_f for k in f})
    remap = {k: i for i, k in enumerate(used)}
    return ([out_v[k] for k in used],
            [tuple(remap[k] for k in f) for f in out_f])


# One extracted unit cell, kept so that changing only the cell counts
# does not re-extract it.  Small and bounded: a cell at the default
# resolution is ~35k vertices, and eight of them is a few megabytes.
_CELL_CACHE = {}
_CELL_CACHE_MAX = 8


def _cached_cell(kind, f, res, key):
    """Extract one unit cell, or hand back the one already extracted.

    Keyed on everything the cell depends on -- the row, the sample
    resolution, and the level offset -- and NOT on the cell counts,
    which is the point: dragging Cells X/Y/Z re-tiles a cell that is
    already in hand instead of marching the field again.

    Copies are returned rather than the cached arrays themselves.
    Callers here own and edit what they are handed (`_empty` says so
    for the same reason), and handing out the cached arrays would let
    one caller's edit turn up in the next call's result.
    """
    hit = _CELL_CACHE.get(key)
    if hit is None:
        half = TAU / 2.0
        hit = marching_tets(f, (-half, -half, -half),
                            (half, half, half), res)
        if len(_CELL_CACHE) >= _CELL_CACHE_MAX:
            _CELL_CACHE.pop(next(iter(_CELL_CACHE)))
        _CELL_CACHE[key] = hit
    return hit[0].copy(), hit[1].copy()


def _tile_cells(verts, tris, cx, cy, cz):
    """Repeat one extracted unit cell over a cx x cy x cz block.

    Offsets are whole periods, so copies meet exactly on the shared cell
    faces and the seam welds; the weld is by rounded position over the
    joined vertex set, which is what removes the duplicated boundary
    ring rather than leaving two coincident copies of it.
    """
    V = np.asarray(verts, dtype=float)
    T = np.asarray(tris, dtype=np.int64)
    i, j, k = np.meshgrid(np.arange(cx), np.arange(cy), np.arange(cz),
                          indexing='ij')
    off = (np.stack([i, j, k], axis=-1).reshape(-1, 3).astype(float)
           - 0.5 * np.array([cx - 1, cy - 1, cz - 1])) * TAU
    Vt = (V[None, :, :] + off[:, None, :]).reshape(-1, 3)
    base = (np.arange(len(off)) * len(V))[:, None, None]
    Tt = (T[None, :, :] + base).reshape(-1, 3)

    # Weld the seams -- and ONLY the seams.  The shared face of two
    # neighbouring cells carries the same crossing points twice, but
    # that is a thin shell of the block: running unique over all of the
    # vertices costs more than the extraction it was meant to save
    # (1.4 s of a 1.5 s build at 5x5x5).  A vertex can only be
    # duplicated if it lies on a cell boundary plane, which is a
    # coordinate test, so the sort runs over those alone.
    # The weld bin has to be far coarser than round-off but far finer
    # than the sample spacing.  At 1e-9 of the span it was comparable
    # to round-off itself, so pairs that straddled a bin boundary
    # survived as duplicates -- about 1250 of them on a 2x2x2 gyroid --
    # and a duplicated seam vertex splits the surface there, which is
    # the whole thing this weld exists to prevent.  The grid spacing is
    # TAU / res, so 1e-6 of the span sits orders of magnitude below any
    # two distinct crossings.
    span = float(np.max(Vt.max(0) - Vt.min(0))) or 1.0
    tol = span * 1e-6
    # Where the boundary planes fall depends on the PARITY of the cell
    # count.  The block is centred, so an odd count puts cell centres on
    # whole periods and boundaries on half periods, and an even count
    # puts them the other way about.  Testing only one of the two
    # misses every seam for the other parity -- which left ~1250
    # duplicated vertices on a 2x2x2 block, and a duplicated seam vertex
    # splits the surface there.  Testing 2V/TAU against an integer
    # covers both at once.
    d = 2.0 * Vt / TAU
    on_seam = np.any(np.abs(d - np.round(d)) < 1e-7, axis=1)
    idx = np.flatnonzero(on_seam)
    remap = np.arange(len(Vt), dtype=np.int64)
    if len(idx):
        q = np.round(Vt[idx] / tol).astype(np.int64)
        _, first, back = np.unique(q, axis=0, return_index=True,
                                   return_inverse=True)
        remap[idx] = idx[first][back.ravel()]
    # Compact by a marked prefix sum rather than np.unique.  Dropping
    # the merged duplicates only needs to know WHICH vertices survive,
    # which is a boolean mark and a cumulative sum -- linear -- where
    # unique sorts several million entries to rediscover the same thing.
    Tt = remap[Tt]
    live = np.zeros(len(Vt), dtype=bool)
    live[Tt.ravel()] = True
    order = np.cumsum(live) - 1
    Vt = Vt[live]
    Tt = order[Tt]
    good = ((Tt[:, 0] != Tt[:, 1]) & (Tt[:, 1] != Tt[:, 2])
            & (Tt[:, 0] != Tt[:, 2]))
    return Vt, Tt[good]


def _cells_xyz(cells):
    """Coerce a cell count to a (cx, cy, cz) triple.  A plain int means a
    symmetric cx = cy = cz block (kept for internal callers/tests); a tuple
    or list gives independent per-axis counts."""
    if isinstance(cells, (tuple, list)):
        vals = [int(max(1, c)) for c in cells]
        while len(vals) < 3:
            vals.append(1)
        return vals[0], vals[1], vals[2]
    c = int(max(1, cells))
    return c, c, c


# NOT cached at this level, deliberately.  A whole nodal block is the
# largest thing this add-on makes -- a 5x5x5 gyroid is ~300 MB -- and
# caching it bought about 0.4 s of a 3.5 s rebuild, because marching the
# field is no longer the cost: handing the mesh to Blender is.  Paying
# most of the memory budget for a tenth of the wait is a bad trade, and
# it would evict the surfaces where a cache genuinely pays.
#
# The cache that DOES pay here is a layer down: `_cached_cell` keeps the
# single extracted unit cell, which is small (~35k vertices) and is what
# makes tiling a large block cheap in the first place.
def build_tpms(kind, cells, res_per_cell, scale, offset=0.0, aspect=1.0):
    """Nodal TPMS mesh.  `cells` is an int (symmetric block) or a
    (cx, cy, cz) triple: the block spans cx x cy x cz unit cells, one
    independent count per lattice axis.  For the singly periodic Scherk
    tower only the z count repeats (x/y are clipped).

    `offset` is the level constant c in F(x,y,z) = c, added on top of
    the row's built-in default (tpms2_DEFAULT_OFFSET): 0 keeps the
    published canonical member, nonzero sweeps the offset companion
    family.  `aspect` is the tetragonal c/a cell ratio; together with a
    per-row lattice matrix (tpms2_LATTICE) it generalizes the tiling to
    non-cubic unit cells: the field is marched in fractional (2*pi-
    periodic) coordinates and the mesh mapped through the cell matrix,
    so copies tile seamlessly at the true aspect ratio."""
    label, field, triply = TPMS[kind]
    cx, cy, cz = _cells_xyz(cells)
    off = tpms2_DEFAULT_OFFSET.get(kind, 0.0) + float(offset)
    f = field if off == 0.0 else (
        lambda X, Y, Z: field(X, Y, Z) - off)
    if triply:
        M = tpms2_cell_matrix(kind, aspect)
        # sample density follows the true (post-matrix) axis lengths
        ln = ((1.0, 1.0, 1.0) if M is None
              else tuple(np.linalg.norm(M[:, i]) for i in range(3)))
        # EXTRACT ONE CELL AND TILE IT.
        #
        # These fields are exactly 2*pi-periodic, so the level set in
        # every cell is a translate of the level set in the first --
        # this is an identity, not an approximation, and the sample
        # grids line up exactly because one cell at `res_per_cell` and
        # a c-cell block at `c * res_per_cell` have the same spacing
        # and share their boundary planes.
        #
        # Marching the whole block instead costs c^3 times the work for
        # the same answer: a 5x5x5 gyroid at 50 per cell means a 250^3
        # grid, 15.6M samples.  Measured, extracting once and tiling
        # takes 0.11 s against 5.47 s, a 48x saving.
        #
        # The tiling has to be done with array operations to be worth
        # anything.  Building the face list in a Python loop instead
        # made it SLOWER than the full extraction (5.97 s), because at
        # this size the cost is in touching 8.6M faces, not in the
        # field.
        per = tuple(max(4, int(round(res_per_cell * l))) for l in ln)
        verts, tris = _cached_cell(kind, f, per,
                                   (kind, per, round(off, 12)))
        if (cx, cy, cz) != (1, 1, 1) and len(verts):
            verts, tris = _tile_cells(verts, tris, cx, cy, cz)
        if M is not None:
            verts = verts @ M.T
    else:  # Scherk tower: periodic in z only, clip x/y
        w = 2.2
        box_min = (-w, -w, -cz * math.pi)
        box_max = (w, w, cz * math.pi)
        rxy = int(res_per_cell * 1.4)
        res = (rxy, rxy, cz * res_per_cell)
        verts, tris = marching_tets(f, box_min, box_max, res)
    s = scale / TAU  # one period -> `scale` Blender units
    return verts * s, tris


# --- exact Weierstrass P / Gyroid / D (Bonnet angle) ---------------------
# The nodal TPMS above (marching-tets level sets) have NO associate
# parameter -- you cannot morph P <-> Gyroid <-> D in the nodal
# representation.  The exact genus-3 Enneper-Weierstrass immersion in
# weierstrass.pgd_build does: a single Bonnet angle theta continuously
# sweeps the whole classical family (P at 0, Gyroid at ~38.0148 deg, D at
# 90 deg).  It is exposed under the periodic generator's Triply Periodic
# list as its own entry (a preset for P / Gyroid / D plus an independent
# associate-angle slider), separate from and leaving unchanged the nodal TPMS
# set.  At the two reflective members it reassembles a watertight FILLED unit
# cell by the Schwarz reflection principle -- Schwarz P from coordinate-plane
# reflections, Schwarz D from 2-fold rotations about its straight edges -- and
# `cells` arrays that cell on the verified cubic period.  The chiral gyroid and
# every generic intermediate angle instead keep the exact fundamental surface
# piece (the honest choice: only P / Gyroid / D are truly periodic, and the
# gyroid cell has no drift-free reflection assembly).  See the pgd_build /
# _pgd_tile_cell docstrings in weierstrass.

from . import weierstrass as _we_pgd
from . import hexagonal as _we_hex
from . import plateau as _pl

# key -> (menu label, builder(cells, res_per_cell, scale, theta))
# Rows that offer named assemblies, and the names they offer.
TPMS_EXACT_ARRANGEMENTS = {'CLP': _we_hex.CLP_ARRANGEMENTS}

# Exact rows whose builder takes the Cells X/Y/Z counts DIRECTLY, as a
# (cx, cy, cz) tuple, and arrays the assembled cell on its own true
# lattice.  For these the operator must NOT run `tile_periodic`
# afterwards: the builder's lattice is exact (solved wall spacings, or
# H's derived hexagonal basis) where `tile_periodic`'s bounding-box
# period is polluted by the corner overhang and its weld tolerance
# collapses the graded grids.  Rows outside this set still get the
# `tile_periodic` attempt, which now probes EVERY requested axis and
# clamps the ones that do not join -- the trigroup rows and R-II tile
# fully that way, CLP along z only (its bbox is half the true period
# in x and y; see BACKLOG).
# PGD is NOT here, deliberately: its P/D "unit cell" mesh spans 1.49a
# along y and 0.98a along x/z against its own period a, so translated
# copies neither touch nor weld -- a pre-existing defect in
# `_pgd_tile_cell`'s assembly, recorded in the backlog rather than
# half-fixed here.
TPMS_EXACT_CELL_ROWS = frozenset({
    'H', 'FRD_EXACT', 'FRDR',
    'BOX_1001', 'BOX_1010', 'BOX_1011', 'SIMOES_BATISTA',
    # The Lidinoid closes its cell (rotoreflection + translation) and
    # `spec_build` arrays it on Weber's own [v1, v2, v3] -- an hR
    # lattice whose in-plane vectors meet at 60 degrees, so the
    # operator's bbox tiling (`tile_periodic`) could never lay it out;
    # without this entry the Cells X/Y/Z counts were silently inert on
    # exactly the row that finally had a cell to array.  Neighbouring
    # units abut along their boundary curves but are not vertex-welded
    # across cells (the seam rows sit ~eps^(1/3) off the shared curve on
    # opposite sides; see `lidinoid_assembly` on why only an index merge
    # can close such a seam, which across cells would need the S6-power
    # bookkeeping extended to the neighbour's copies).
    'LIDINOID',
    # The hexagonal and trigonal word cells: their lattice is not
    # axis-aligned (60-degree in-plane vectors), so the bbox tiling
    # could never lay them out and they shipped as one cell whatever
    # the counts said.  `spec_word_tile` lays the block through the
    # symmetry group instead -- R-II too, whose steps are long products
    # of half-turns.
    'CH', 'H2R', 'HT', 'TR', 'RII',
    # Closed on declared walls (see their specs in `hexagonal`).
    'TRIPLY_COSTA', 'TRIPLY_HORGAN', 'WEI_G4',
    # The conjugate-Plateau rows tile through their mirror group
    # (`plateau.conjugate_block`); the bbox tiling reached only two of
    # GW's and T-Wp's three axes.
    'GW_CONJ', 'TWP_CONJ', 'HT_HR_CONJ', 'TR_HT_CONJ', 'HR_TR_CONJ'})

TPMS_EXACT = {
    'PGD': ("Schwarz P-Gyroid-D (exact, Bonnet angle)", _we_pgd.pgd_build),
    # Schwarz H has no published nodal formula at all -- it is the one
    # row here that could not have been reached any other way, so it is
    # exact-Weierstrass or nothing.
    'H': ("Schwarz H (exact, hexagonal)", _we_hex.h_build),
    # CLP is the other D1 entry with no published nodal formula.  It
    # builds the exact fundamental piece rather than a filled cell --
    # see the note above _SPECS in hexagonal.py for why its four
    # boundary curves cannot close it.
    'CLP': (_we_hex._SPECS['CLP']['label'],
            lambda cells, res, scale, theta, arrangement='UNIT':
                _we_hex.spec_build('CLP', cells, res, scale, theta,
                                   arrangement)),
    # The three rows that the generalised quadrature grading unblocked.
    # See the note above `_SPECS` in hexagonal.py for what each can do:
    # CLP with a handle ships its exact fundamental piece, rPD closes
    # its hexagonal-prism cell by reflection words, and the Lidinoid
    # closes its cell by rotoreflection + translation (`lidinoid_assembly`
    # in hexagonal.py) -- reflection cannot reach it, because at its
    # associate angle no boundary curve is a symmetry element.
    'CLP_HANDLE': (_we_hex._SPECS['CLP_HANDLE']['label'],
                   lambda cells, res, scale, theta:
                       _we_hex.spec_build('CLP_HANDLE', cells, res,
                                          scale, theta)),
    'LIDINOID': (_we_hex._SPECS['LIDINOID']['label'],
                 lambda cells, res, scale, theta:
                     _we_hex.spec_build('LIDINOID', cells, res, scale,
                                        theta)),
    'RPD': (_we_hex._SPECS['RPD']['label'],
            lambda cells, res, scale, theta:
                _we_hex.spec_build('RPD', cells, res, scale, theta)),
    # Weber's triply periodic Horgan surface (ch263): the a = 1/4
    # member, tau re-derived from the notebook's own period test; ships
    # a growing fundamental piece (its boundary mirrors classify, the
    # full cell word does not close yet).
    'TRIPLY_HORGAN': (_we_hex._SPECS['TRIPLY_HORGAN']['label'],
                      lambda cells, res, scale, theta:
                          _we_hex.spec_build('TRIPLY_HORGAN', cells, res,
                                             scale, theta)),
    # Wei's genus-4 family, the (a, b) = (0.1, 0.3) member -- the label
    # says which member because the family is two-parameter and no
    # canonical member is pinned by the notebook (the F-RD lesson).
    'WEI_G4': (_we_hex._SPECS['WEI_G4']['label'],
               lambda cells, res, scale, theta:
                   _we_hex.spec_build('WEI_G4', cells, res, scale,
                                      theta)),
    # Schoen H'-T.  Unlike the three rows above it assembles into a full
    # watertight cell rather than shipping the fundamental piece: its
    # boundary curves all classify as mirrors, the reflection group
    # closes, and the period lattice it derives is hexagonal.  Like
    # Schwarz H it is a surface with no published nodal formula, so this
    # route is the only one that reaches it.
    'HT': (_we_hex._SPECS['HT']['label'],
           lambda cells, res, scale, theta:
               _we_hex.spec_build('HT', cells, res, scale, theta)),
    # The rest of the Euclidean-triangle-group series (see the block
    # above `_trigroup` in hexagonal).  These three ship the exact
    # fundamental PIECE rather than an assembled cell: some of their
    # boundary curves classify as neither a straight line nor a planar
    # geodesic, so there is no reflection generator to find and
    # `_assemble` is right to decline -- the same contract the Lidinoid
    # and rPD rows already ship under.  None of the three has a
    # published nodal formula either, so this is the only route to them.
    'SS': (_we_hex._SPECS['SS']['label'],
           lambda cells, res, scale, theta:
               _we_hex.spec_build('SS', cells, res, scale, theta)),
    'H2R': (_we_hex._SPECS['H2R']['label'],
            lambda cells, res, scale, theta:
                _we_hex.spec_build('H2R', cells, res, scale, theta)),
    'TR': (_we_hex._SPECS['TR']['label'],
           lambda cells, res, scale, theta:
               _we_hex.spec_build('TR', cells, res, scale, theta)),
    # Rows whose period problem Weber solved and tabulated; the
    # constants are transcribed from his notebooks.  See the block above
    # `_prod_spec` in hexagonal.
    'STESSMANN': (_we_hex._SPECS['STESSMANN']['label'],
                  lambda cells, res, scale, theta:
                      _we_hex.spec_build('STESSMANN', cells, res, scale,
                                         theta)),
    'RII': (_we_hex._SPECS['RII']['label'],
            lambda cells, res, scale, theta:
                _we_hex.spec_build('RII', cells, res, scale, theta)),
    'CH': (_we_hex._SPECS['CH']['label'],
           lambda cells, res, scale, theta:
               _we_hex.spec_build('CH', cells, res, scale, theta)),
    'I6': (_we_hex._SPECS['I6']['label'],
           lambda cells, res, scale, theta:
               _we_hex.spec_build('I6', cells, res, scale, theta)),
    'FRD_EXACT': (_we_hex._SPECS['FRD_EXACT']['label'],
                  lambda cells, res, scale, theta:
                      _we_hex.spec_build('FRD_EXACT', cells, res, scale,
                                         theta)),
    'FRDR': (_we_hex._SPECS['FRDR']['label'],
             lambda cells, res, scale, theta:
                 _we_hex.spec_build('FRDR', cells, res, scale, theta)),
    # The box-symmetry series: one template, selected by a sign vector.
    'BOX_1001': (_we_hex._SPECS['BOX_1001']['label'],
                 lambda cells, res, scale, theta:
                     _we_hex.spec_build('BOX_1001', cells, res, scale,
                                        theta)),
    'BOX_1010': (_we_hex._SPECS['BOX_1010']['label'],
                 lambda cells, res, scale, theta:
                     _we_hex.spec_build('BOX_1010', cells, res, scale,
                                        theta)),
    'BOX_1011': (_we_hex._SPECS['BOX_1011']['label'],
                 lambda cells, res, scale, theta:
                     _we_hex.spec_build('BOX_1011', cells, res, scale,
                                        theta)),
    'TRIPLY_COSTA': (_we_hex._SPECS['TRIPLY_COSTA']['label'],
                     lambda cells, res, scale, theta:
                         _we_hex.spec_build('TRIPLY_COSTA', cells, res,
                                            scale, theta)),
    'SIMOES_BATISTA': (_we_hex._SPECS['SIMOES_BATISTA']['label'],
                       lambda cells, res, scale, theta:
                           _we_hex.spec_build('SIMOES_BATISTA', cells,
                                              res, scale, theta)),
    # Schoen R-III, by RELAXATION rather than by integrating an exact
    # Weierstrass representation -- see the block above `RING_SURFACES`
    # in plateau.  It is the only route that reaches this surface:
    # Karcher records that R-III "is not cut by planar symmetry lines
    # into simply connected pieces", so the conjugate-Plateau method his
    # own paper uses for the rest of the family does not apply, and no
    # notebook for it exists in Weber's archive either.  The fidelity
    # claim is correspondingly weaker and the row says so in its label.
    'R3_RING': (_pl.RING_SURFACES['R3'][0] + " (relaxed)",
                lambda cells, res, scale, theta:
                    _pl.ring_build('R3', cells, res, scale, theta)),
    # Schoen's I-8 and I-9, by the same route and for the same reason:
    # neither has a notebook in Weber's archive, and both are stated by
    # Brakke's datafiles as pinned-boundary Plateau problems over
    # rosette contours.  I-6 is deliberately NOT offered here -- it
    # already ships as an exact Weierstrass row, and two routes to one
    # surface would be two rows for one thing; it stays in
    # RING_SURFACES as a cross-check between the routes.
    'I8_RING': (_pl.RING_SURFACES['I8'][0] + " (relaxed)",
                lambda cells, res, scale, theta:
                    _pl.ring_build('I8', cells, res, scale, theta)),
    'I9_RING': (_pl.RING_SURFACES['I9'][0] + " (relaxed)",
                lambda cells, res, scale, theta:
                    _pl.ring_build('I9', cells, res, scale, theta)),
    # Conjugate-Plateau rows.  These come by a THIRD route: solve a
    # pinned Plateau problem, take its conjugate, then reflect in the
    # planes the conjugate's boundary lands in (see the block above
    # `CONJUGATE_SURFACES` in plateau).  It is the route Brakke's
    # `*adj.fe` datafiles state, and unlike the exact Weierstrass rows it
    # needs no theta-function data -- which is what makes it reach
    # surfaces with no known closed form.
    #
    # The three hybrids are one contour separated by one constant, and
    # Brakke's value for it is quoted to 17 digits in `plateau` because
    # the period condition is what pins it.  Their patch areas come out
    # 0.9645 / 0.9338 / 1.4064, so they are genuinely three surfaces and
    # not one row entered three times.
    'GW_CONJ': (_pl.CONJUGATE_SURFACES['GW']['name'] + " (relaxed)",
                lambda cells, res, scale, theta:
                    _pl.conjugate_build('GW', cells, res, scale, theta)),
    'HT_HR_CONJ': (_pl.CONJUGATE_SURFACES['HT_HR']['name'] + " (relaxed)",
                   lambda cells, res, scale, theta:
                       _pl.conjugate_build('HT_HR', cells, res, scale, theta)),
    'TR_HT_CONJ': (_pl.CONJUGATE_SURFACES['TR_HT']['name'] + " (relaxed)",
                   lambda cells, res, scale, theta:
                       _pl.conjugate_build('TR_HT', cells, res, scale, theta)),
    'HR_TR_CONJ': (_pl.CONJUGATE_SURFACES['HR_TR']['name'] + " (relaxed)",
                   lambda cells, res, scale, theta:
                       _pl.conjugate_build('HR_TR', cells, res, scale, theta)),
    # Karcher's T-Wp, the hexagonal-cell analog of I-WP (3DXM's "A
    # Schoen TW Family") -- the alpha = beta = 60-degree member of the
    # two-angle conjugate-contour family whose 45-degree member is
    # I-WP.  Not in the NASA catalogue ("made in his spirit"); the
    # contour was measured off an Evolver run of Brakke's IWP.fe and
    # transposed, and both members are gated on folded Euler
    # characteristic (-8 at 60, genus 5; -12 at 45).  See the block
    # above `twp_poly` in plateau.
    'TWP_CONJ': (_pl.CONJUGATE_SURFACES['TWP']['name'] + " (relaxed)",
                 lambda cells, res, scale, theta:
                     _pl.conjugate_build('TWP', cells, res, scale, theta)),
}

# Rows read straight out of Ken Brakke's Evolver datafiles.  The contour,
# the symmetry generators and the cell word all come from the `.fe`
# itself (see `minsurf.fedata`, and `minsurf.fecells` for the baked
# table), so there is no transcription step to get wrong -- which is what
# went wrong repeatedly when these were done by hand.
from .fecells import FE_CELLS as _FE_CELLS      # noqa: E402


def _fe_row(key):
    return (_FE_CELLS[key]['title'] + " (Evolver cell)",
            lambda cells, res, scale, theta, _k=key:
                _pl.fe_cell_build(_k, cells, res, scale, theta))


# Only the cells for surfaces with no generator of their own become rows.
# Schoen's GW, H'-T and the rest already ship from exact Weierstrass
# rows, and for those the datafile cell is DEFINITION DATA for the
# record -- what the surface is, in Brakke's own numbers -- not a second
# way to draw the same surface in the Add menu.
for _k in sorted(_FE_CELLS):
    if _FE_CELLS[_k].get('new_row', True):
        TPMS_EXACT.setdefault(_k, _fe_row(_k))
del _k

# The Evolver-cell rows, for callers that must know which TPMS_EXACT
# rows take a PER-AXIS CELL COUNT triple as `cells`.  On every other
# exact row `cells` is a reflection/word depth -- a small scalar whose
# cost is bounded by the builder -- but an fe row TILES by it, so a
# depth-like default of 4 handed to one of these builds a 4x4x4
# 64-cell block (Neovius N14: 22.6 million triangles) where the
# caller meant "grow the cell fully".
TPMS_FE_ROWS = frozenset(_FE_CELLS)

# named-preset -> Bonnet angle (radians).  P and D reassemble a filled cell;
# the gyroid angle builds the fundamental piece.  CUSTOM (absent here) means
# "use the raw Associate Angle slider".
_PGD_PRESET_ANGLE = {
    'P': 0.0,
    'GYROID': 0.6635246,          # 38.0148 deg -- Schoen's gyroid
    'D': math.pi / 2.0,
}


def build_tpms_exact(kind, cells, res_per_cell, scale, theta,
                     arrangement=None):
    """Build an exact-Weierstrass row.  `arrangement` selects among a
    row's pre-defined assemblies where it has them; rows that do not
    take one simply ignore it."""
    label, builder = TPMS_EXACT[kind]
    if arrangement is None:
        return builder(cells, res_per_cell, scale, theta)
    try:
        return builder(cells, res_per_cell, scale, theta, arrangement)
    except TypeError:
        return builder(cells, res_per_cell, scale, theta)


def _selftest():
    ok = True

    # marching_tets against a closed surface of known area: the unit sphere.
    # A watertight extraction has every edge shared by exactly two triangles
    # and Euler characteristic 2.
    def sphere(x, y, z):
        return x * x + y * y + z * z - 1.0

    V, T = marching_tets(sphere, (-1.5, -1.5, -1.5), (1.5, 1.5, 1.5),
                         (40, 40, 40))
    e = {}
    for t in T:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            e[(a, b) if a < b else (b, a)] = e.get((a, b) if a < b
                                                   else (b, a), 0) + 1
    boundary = sum(1 for c in e.values() if c != 2)
    chi = len(V) - len(e) + len(T)
    P = V[T]
    area = float(np.sum(np.linalg.norm(
        np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)) * 0.5)
    radial = float(np.max(np.abs(np.linalg.norm(V, axis=1) - 1.0)))
    good = (boundary == 0 and chi == 2 and radial < 0.02
            and abs(area - 4.0 * math.pi) < 0.05)
    ok &= good
    print(f"tpms: sphere V={len(V)} T={len(T)} chi={chi} nonmanifold={boundary}"
          f" area={area:.4f} (exp {4*math.pi:.4f}) max|r-1|={radial:.4f} "
          f"{'OK' if good else 'FAIL'}")

    # The extraction runs slab-wise to cap peak memory.  The slab size must
    # be invisible in the output: the shared plane between two slabs is
    # carried, not re-evaluated, and the lattice-edge keys are global, so a
    # crossing on that plane welds across the seam.  Splitting the grid into
    # single-cell layers is the harshest version of that test.
    def _sig(v, t):
        order = np.lexsort((v[:, 2], v[:, 1], v[:, 0]))
        p = v[t]
        a = float(np.sum(np.linalg.norm(
            np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)) * 0.5)
        return v[order], len(t), a

    global _SLAB_POINTS
    keep_slab = _SLAB_POINTS
    devs = []
    for sp in (1, 3000):
        _SLAB_POINTS = sp
        Vc, Tc = marching_tets(sphere, (-1.5,) * 3, (1.5,) * 3, (40,) * 3)
        s0, s1 = _sig(V, T), _sig(Vc, Tc)
        devs.append(s0[1] == s1[1] and s0[0].shape == s1[0].shape
                    and float(np.max(np.abs(s0[0] - s1[0]))) == 0.0
                    and abs(s0[2] - s1[2]) < 1e-12)
    _SLAB_POINTS = keep_slab
    good = all(devs)
    ok &= good
    print(f"tpms: slab size invisible in output (1, 3000 pts/slab) "
          f"{'OK' if good else 'FAIL'}")

    # Handing in an already-sampled grid must be identical to letting the
    # extractor call the field -- that is the whole point of the array form
    # (orbital marches several level sets of one expensive field).
    ax = np.linspace(-1.5, 1.5, 41)
    Xg, Yg, Zg = np.meshgrid(ax, ax, ax, indexing='ij')
    Vg, Tg = marching_tets(sphere(Xg, Yg, Zg), (-1.5,) * 3, (1.5,) * 3,
                           (40,) * 3)
    good = (Vg.shape == V.shape and np.array_equal(Tg, T)
            and float(np.max(np.abs(Vg - V))) == 0.0)
    ok &= good
    print(f"tpms: sampled-grid input matches callable input "
          f"{'OK' if good else 'FAIL'}")

    # A field that blows up must not leak NaN into the mesh: NaN reads as
    # outside, +-inf keeps its sign.
    def nasty(x, y, z):
        v = sphere(x, y, z)
        v = np.where(np.abs(x - 0.45) < 1e-12, np.nan, v)
        return np.where(y > 1.4, np.inf, v)

    Vn, Tn = marching_tets(nasty, (-1.5,) * 3, (1.5,) * 3, (24,) * 3)
    good = len(Tn) > 50 and bool(np.all(np.isfinite(Vn)))
    ok &= good
    print(f"tpms: non-finite samples give finite verts (V={len(Vn)}) "
          f"{'OK' if good else 'FAIL'}")

    # The nodal fields are triply periodic with period 2*pi -- a sign slip or
    # a wrong harmonic breaks this immediately.
    rng = np.random.default_rng(12345)
    p = rng.uniform(-3.0, 3.0, size=(3, 200))
    bad = []
    for key, (label, f, _periodic) in TPMS.items():
        if key == 'SCHERKT':
            continue                       # singly periodic (sinh), not 2*pi
        d = float(np.max(np.abs(f(p[0] + TAU, p[1], p[2]) - f(*p))))
        d = max(d, float(np.max(np.abs(f(p[0], p[1] + TAU, p[2]) - f(*p)))))
        if d > 1e-9:
            bad.append(f"{key}:{d:.1e}")
    good = not bad
    ok &= good
    print(f"tpms: {len(TPMS) - 1} nodal fields 2pi-periodic "
          f"{'OK' if good else 'FAIL ' + ','.join(bad)}")

    # Schwarz P and D pass through the origin-centred cell symmetrically:
    # F(-x) = F(x) for P, and the gyroid is the chiral one (F(-x) != F(x)).
    even_p = float(np.max(np.abs(_f_p(-p[0], -p[1], -p[2]) - _f_p(*p))))
    chiral_g = float(np.max(np.abs(_f_g(-p[0], -p[1], -p[2]) - _f_g(*p))))
    good = even_p < 1e-12 and chiral_g > 1e-3
    ok &= good
    print(f"tpms: P even (res={even_p:.1e}), gyroid chiral (dev={chiral_g:.3f})"
          f" {'OK' if good else 'FAIL'}")

    # Every registered nodal surface meshes to a non-trivial, finite patch.
    for key in TPMS:
        Vv, Tt = build_tpms(key, 1, 12, 1.0)
        g = len(Vv) > 50 and len(Tt) > 50 and bool(np.all(np.isfinite(Vv)))
        ok &= g
        if not g:
            print(f"tpms: build {key:10s} V={len(Vv)} T={len(Tt)} FAIL")
    print(f"tpms: built {len(TPMS)} nodal surfaces "
          f"{'OK' if ok else 'FAIL'}")

    # Tiling one extracted cell must give the SAME surface as marching
    # the whole block.  It is an optimisation, so the only thing that
    # makes it safe is that it changes nothing: same area, same vertex
    # set, same face count.  (It is exact because these fields are
    # 2*pi-periodic and the two sample grids share their spacing and
    # their boundary planes -- but "it should be exact" is the claim
    # under test, not the evidence.)
    fld = TPMS['G'][1]
    n = 2
    r = 24
    half = TAU / 2.0
    Vt, Tt = build_tpms('G', n, r, TAU)          # tiled path
    Vf, Tf = marching_tets(fld, (-n * half,) * 3, (n * half,) * 3,
                           (n * r,) * 3)         # whole block

    def _area(V, T):
        P = np.asarray(V, float)[np.asarray(T, np.int64)]
        return float(np.sum(np.linalg.norm(
            np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)) * 0.5)

    at, af = _area(Vt, Tt), _area(Vf, Tf)
    da = abs(at - af) / max(af, 1e-30)

    def _used(V, T):
        """The vertices a mesh actually references, sorted.

        Compared on the USED vertices, because the two paths legitimately
        differ on unused ones: the tiling compacts, so it drops any
        vertex no face mentions, while the direct extraction keeps it.
        That is where the counts differ by exactly one here -- and it is
        also why the direct mesh appears to have two components and the
        tiled one has one.  The extra "component" is a single loose
        vertex, not a second piece of surface.
        """
        V = np.asarray(V, float)
        live = np.zeros(len(V), dtype=bool)
        live[np.asarray(T, np.int64).ravel()] = True
        return np.unique(np.round(V[live], 6), axis=0)

    st, sf = _used(Vt, Tt), _used(Vf, Tf)
    same = (len(st) == len(sf)
            and float(np.max(np.abs(st - sf))) < 1e-6)
    good = da < 1e-9 and len(Tt) == len(Tf) and same
    ok &= good
    print("tpms: tiling one cell reproduces the %dx%dx%d block -- area "
          "%.6f vs %.6f (rel %.1e), faces %d vs %d, %d used vertices %s %s"
          % (n, n, n, at, af, da, len(Tt), len(Tf), len(st),
             'identical' if same else 'DIFFER', 'OK' if good else 'FAIL'))

    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("tpms self-test failed")
