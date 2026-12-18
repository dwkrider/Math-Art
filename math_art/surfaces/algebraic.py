# Algebraic surfaces: the zero sets of polynomials in three variables.
#
# Part of the Math Art surfaces engine (`math_art/surfaces/`).  Python + numpy
# only -- no `bpy` -- so the engine imports and self-tests headlessly;
# the registered operators stay in their flat generator modules.
#
# Cayley's nodal cubic, the Clebsch diagonal surface with its 27 real
# lines, Kummer's quartic with sixteen nodes, Barth's sextic and decic
# -- the classical surfaces, each the zero set of one polynomial and
# each famous for the singularities it achieves.  Contoured by marching
# tetrahedra, which cannot produce the ambiguous cases marching cubes
# can -- via `surfaces.adaptive_iso`, which concentrates the samples
# near the level set and pins every vertex onto F = 0 by a bracketed
# root solve (see that module's header for why a uniform grid with
# linear interpolation was not good enough for these surfaces' nodes).
#
# Ball-clipped presets are cut exactly at the sphere, with the rim
# vertices on both F = 0 and |x| = r. `build_algebraic_analysed` adds
# results from `surfaces.singular_points`: the real singular points,
# found by homotopy continuation on grad F = 0 and sorted by their
# Hessian. The nodes are rebuilt as exact cone apices, and the real
# pieces between the nodes are labelled and grouped into look-alike
# classes. Real curves too thin to mesh are returned as well. The
# Fritz John witness check confirms that no real piece was missed.
#
# References:
# - A. Cayley, "A Memoir on Cubic Surfaces", Phil. Trans. 159, 1869.
# - A. Clebsch, "Ueber die Flachen vierter Ordnung...", Journal fur die
#   reine und angewandte Mathematik 69, 1868 -- the diagonal surface.
# - W. Barth, "Two projective surfaces with many nodes admitting the
#   symmetries of the icosahedron", J. Algebraic Geometry 5, 1996.
# - H. Hauser, "Bildergalerie algebraischer Flaechen", Universitaet
#   Wien -- the named gallery surfaces in the _HAUSER block below.
# - St. Endrass, "A Projective Surface of Degree Eight with 168
#   Nodes", J. Algebraic Geom. 6 (1997) 325-334 -- also the source of
#   the five-parameter D8 x Z2 octic family; the 160- and 165-nodal
#   parameter values are published on O. Labs's Algebraic Surface
#   Homepage, algebraicsurface.net (octics pages).
# - D. van Straten, D_d-symmetric surfaces of degree d with many real
#   nodes, per O. Labs, algebraicsurface.net -- the 124-nodal octic is
#   transcribed verbatim from that page; cf. S. Breske, O. Labs and
#   D. van Straten, "Real Line Arrangements and Surfaces with Many
#   Real Nodes", arXiv:math/0507234 (2005).
# - S. V. Chmutov's series of nodal surfaces, per V. I. Arnold et al.,
#   Singularities of Differentiable Maps II, Birkhaeuser (1988),
#   p. 419; the modified (all-real-nodes) octic member is from
#   O. Labs, algebraicsurface.net, advent calendar 2002 No. 6.
# - S. Endrass, U. Persson and J. Stevens, "Surfaces with triple
#   points", arXiv:math/0010163 (2000), Theorem 5.1 -- the septic
#   with sixteen ordinary triple points.
# - A. Fresnel (1821), the wave surface of birefringent optics, per
#   R. Ferreol, "Encyclopedie des formes mathematiques remarquables",
#   mathcurve.com, chapter "Fresnel's wave surface".
# - R. Ferreol, mathcurve.com, chapters "Moebius surface" and "Sine
#   surface" -- the ruled half-twist cubic and A. Gray's sextic
#   (Modern Differential Geometry of Curves and Surfaces, 1997).

import hashlib
import math
import os
import numpy as np

try:
    from .. import geom_cache as _geom_cache
except ImportError:  # flat import outside the package
    import geom_cache as _geom_cache


_PHI = (1.0 + math.sqrt(5.0)) / 2.0          # golden ratio


_SQRT2 = math.sqrt(2.0)


def _f_clebsch(x, y, z, mu):
    # 81(x^3+y^3+z^3) - 189(sum of x^2 y terms) + 54xyz
    #   + 126(xy+xz+yz) - 9(x^2+y^2+z^2) - 9(x+y+z) + 1 = 0
    # Future option: overlay the famous 27 real lines of this cubic
    # as curve objects (not implemented).
    x2, y2, z2 = x * x, y * y, z * z
    return (81.0 * (x2 * x + y2 * y + z2 * z)
            - 189.0 * (x2 * y + x2 * z + y2 * x + y2 * z
                       + z2 * x + z2 * y)
            + 54.0 * x * y * z
            + 126.0 * (x * y + x * z + y * z)
            - 9.0 * (x2 + y2 + z2)
            - 9.0 * (x + y + z) + 1.0)


def _f_cayley(x, y, z, mu):
    # 4(x^2+y^2+z^2) + 16xyz - 1 = 0 -- four conical nodes, the
    # maximum possible on a cubic surface
    return 4.0 * (x * x + y * y + z * z) + 16.0 * x * y * z - 1.0


def _f_kummer(x, y, z, mu):
    # (x^2+y^2+z^2 - mu^2)^2 - lambda p q r s = 0 with the four
    # tetrahedral tangent planes p, q, r, s; 16 nodes for generic mu
    mu2 = mu * mu
    lam = (3.0 * mu2 - 1.0) / (3.0 - mu2)
    p = 1.0 - z - _SQRT2 * x
    q = 1.0 - z + _SQRT2 * x
    r = 1.0 + z + _SQRT2 * y
    s = 1.0 + z - _SQRT2 * y
    core = x * x + y * y + z * z - mu2
    return core * core - lam * p * q * r * s


def _f_barth(x, y, z, mu):
    # 4(phi^2 x^2 - y^2)(phi^2 y^2 - z^2)(phi^2 z^2 - x^2)
    #   - (1+2 phi)(x^2+y^2+z^2-1)^2 = 0, phi the golden ratio
    p2 = _PHI * _PHI
    x2, y2, z2 = x * x, y * y, z * z
    w = x2 + y2 + z2 - 1.0
    return (4.0 * (p2 * x2 - y2) * (p2 * y2 - z2) * (p2 * z2 - x2)
            - (1.0 + 2.0 * _PHI) * w * w)


def _f_togliatti(x, y, z, mu):
    # 64(x-1)(x^4 - 4x^3 - 10x^2 y^2 - 4x^2 + 16x - 20x y^2
    #   + 5y^4 + 16 - 20y^2)
    #   - 5 a (2z - a)(4(x^2+y^2-z^2) + (1+3 sqrt5))^2 = 0,
    # a = sqrt(5 - sqrt5)
    a = math.sqrt(5.0 - math.sqrt(5.0))
    x2, y2 = x * x, y * y
    quart = (x2 * x2 - 4.0 * x2 * x - 10.0 * x2 * y2 - 4.0 * x2
             + 16.0 * x - 20.0 * x * y2 + 5.0 * y2 * y2
             + 16.0 - 20.0 * y2)
    q = 4.0 * (x2 + y2 - z * z) + (1.0 + 3.0 * math.sqrt(5.0))
    return (64.0 * (x - 1.0) * quart
            - 5.0 * a * (2.0 * z - a) * q * q)


def _f_heart(x, y, z, mu):
    # Taubin's heart (z up, lobes on top):
    # (x^2 + 9/4 y^2 + z^2 - 1)^3 - x^2 z^3 - 9/80 y^2 z^3 = 0
    z3 = z * z * z
    w = x * x + 2.25 * y * y + z * z - 1.0
    return w * w * w - x * x * z3 - 0.1125 * y * y * z3


def _f_dingdong(x, y, z, mu):
    # x^2 + y^2 - (1 - z) z^2 = 0 -- a droplet sitting on a cone
    return x * x + y * y - (1.0 - z) * z * z


def _f_chmutov(x, y, z, mu):
    # T6(x) + T6(y) + T6(z) = 0 with the degree-6 Chebyshev
    # polynomial T6(t) = 32t^6 - 48t^4 + 18t^2 - 1
    def t6(t):
        t2 = t * t
        return ((32.0 * t2 - 48.0) * t2 + 18.0) * t2 - 1.0
    return t6(x) + t6(y) + t6(z)


def _f_tangle(x, y, z, mu):
    # tangle cube: x^4 - 5x^2 + y^4 - 5y^2 + z^4 - 5z^2 + 11.8 = 0
    x2, y2, z2 = x * x, y * y, z * z
    return (x2 * x2 - 5.0 * x2 + y2 * y2 - 5.0 * y2
            + z2 * z2 - 5.0 * z2 + 11.8)


def _f_monkey(x, y, z, mu, n=3):
    # n-fold monkey saddle: z = Re((x+iy)^n) = rho^n cos(n*phi), the
    # graph of the degree-n harmonic polynomial (real part of the
    # holomorphic w^n).  n = 2 is the ordinary saddle z = x^2 - y^2,
    # n = 3 the classic monkey saddle z = x^3 - 3xy^2 (two legs and a
    # tail), n >= 4 the higher-fold saddles -- forms Robert Fathauer
    # renders as ceramic saddle sheets.  Scaling: inside the unit clip
    # ball rho <= 1 the height obeys |Re w^n| <= rho^n <= 1, so the
    # unit-coefficient polynomial already sits in frame; the spherical
    # clip trims the sheet to a rim that waves up and down n times.
    return z - ((x + 1j * y) ** int(n)).real


# Each preset stores its own clip region framing the interesting part
# of the (usually unbounded) surface: 'BALL' with radius r, or 'BOX'
# with half-extent r.
PRESETS = {
    'CLEBSCH': ("Clebsch Diagonal Cubic", _f_clebsch, 'BALL', 3.0),
    'CAYLEY': ("Cayley Nodal Cubic", _f_cayley, 'BALL', 1.4),
    'KUMMER': ("Kummer Quartic", _f_kummer, 'BALL', 2.2),
    'BARTH': ("Barth Sextic", _f_barth, 'BALL', 2.0),
    'TOGLIATTI': ("Togliatti Quintic", _f_togliatti, 'BALL', 5.0),
    'HEART': ("Taubin Heart", _f_heart, 'BOX', 1.5),
    'DINGDONG': ("Ding-dong", _f_dingdong, 'BALL', 1.5),
    'CHMUTOV': ("Chmutov Sextic", _f_chmutov, 'BOX', 1.1),
    'TANGLE': ("Tangle Cube", _f_tangle, 'BOX', 2.4),
    'MONKEY': ("Monkey Saddle (n-fold)", _f_monkey, 'BALL', 1.0),
}


# ======================================================================
# Herwig Hauser's gallery of algebraic surfaces
# ======================================================================
# Sixty-three surfaces from Hauser's "Bildergalerie algebraischer
# Flaechen", each the zero set of one low-degree polynomial and each
# named for what it looks like rather than for a theorem -- Zitrus,
# Seepferdchen, Schneeflocke, Himmel und Hoelle.  Several are singular
# by construction (Kreuz is xyz = 0, three coordinate planes; Kegel and
# Diabolo are cones), so unlike the classical surfaces above they are
# NOT expected to mesh watertight, and the rim where they leave the
# clip box is a real boundary rather than a defect.
#
# Every row carries the equation AS PRINTED in the gallery caption
# alongside the lambda.  That is not decoration: `_selftest` parses the
# printed form back into an expression and checks it agrees with the
# lambda numerically.  Both are written from the same caption, so this
# does not validate the source -- it stops the two copies drifting
# apart later, which is the failure mode that would otherwise ship a
# plausible-looking wrong surface without erroring.
#
# Deliberately NOT transcribed:
#   Quaste, Croissant, Wendel, Moebius -- the gallery names these but
#       prints no equation for them (image-only cells).
#   Zweiloch -- the gallery prints xyz + yz + 2z^5 = 0 for BOTH
#       Zeppelin and Zweiloch.  One of the two is wrong at the source
#       and there is no way to tell which, so only Zeppelin ships.
#   Torus, Sphaere, Zylinder, Cylinder -- trivial; already primitives.
#   Dingdong -- already shipped above as DINGDONG.
#
# Six captions are wrong as printed, and those rows carry the equation
# Hauser actually rendered instead: Eve (the "5x^2", "5z^2" are a
# misread 1/2), Leopold (coefficient 1000, not 1 -- with 1 it is just
# the Dattel ellipsoid), Seepferdchen (2.5, not the 2 of (x^2-y^3)^2,
# which splits the surface into two halves meeting on a curve), Stern
# (400 on the quartic part, not 100 on the cube), Subway and Zitrus
# (sign of the cubic term; as captioned Zitrus is two open cones, not
# the lemon of its picture).  Each was decided by rendering both forms
# beside Hauser's own image; the corrected forms are the ones Amethyst
# decomposed and printed (her Bertini_real input files, below).  Xano
# keeps its caption: Amethyst prints x^3 there, but only the caption's
# x^4 produces the whisker -- the bare y-axis for y < 0 -- that
# Hauser's picture shows.
#
# The clip extent on each row was chosen by measurement rather than by
# eye: a sweep over BOX/BALL and several radii, keeping the smallest
# that yields a solid patch whose bounding box is not a degenerate slab.
#
# References:
# - H. Hauser, "Bildergalerie algebraischer Flaechen", Universitaet
#   Wien.  https://homepage.univie.ac.at/herwig.hauser/bildergalerie/
# - S. Amethyst, 3D-printed renderings of the same gallery,
#   https://silviana.org/gallery/hauser/
#
# Row layout: (key, label, equation as printed, clip shape, clip, F)
_HAUSER = (
    ('CALYX', "Calyx",
     "x^2+y^2z^3 = z^4",
     'BALL', 2.5,
     lambda x, y, z, mu: (x**2 + y**2 * z**3) - (z**4)),
    ('CALYPSO', "Calypso",
     "x^2+y^2z = z^2",
     'BOX', 1.2,
     lambda x, y, z, mu: (x**2 + y**2 * z) - (z**2)),
    ('COLUMPIUS', "Columpius",
     "x^3y+xz^3+y^3z+z^3+7z^2+5z=0",
     'BALL', 8.0,
     lambda x, y, z, mu:
         x**3 * y + x * z**3 + y**3 * z + z**3 + 7 * z**2 + 5 * z),
    ('CUBE', "Cube",
     "x^6+y^6+z^6=1",
     'BOX', 1.2,
     lambda x, y, z, mu: (x**6 + y**6 + z**6) - (1)),
    ('DATTEL', "Dattel",
     "3x^2+3y^2+z^2=1",
     'BOX', 1.2,
     lambda x, y, z, mu: (3 * x**2 + 3 * y**2 + z**2) - (1)),
    ('DAISY', "Daisy",
     "(x^2 - y^3)^2=(z^2-y^2)^3",
     'BOX', 1.2,
     lambda x, y, z, mu: ((x**2 - y**3)**2) - ((z**2 - y**2)**3)),
    ('DISTEL', "Distel",
     "x^2+y^2+z^2+1000 (x^2+y^2)(x^2+z^2)(y^2+z^2)=1",
     'BALL', 2.5,
     lambda x, y, z, mu:
         (x**2 + y**2 + z**2 + 1000 * (x**2 + y**2) * (x**2 + z**2)
         * (y**2 + z**2)) - (1)),
    ('DURCHBLICK', "Durchblick",
     "x^3y+xz^3+y^3z+z^3+5z = 0",
     'BALL', 5.0,
     lambda x, y, z, mu: x**3 * y + x * z**3 + y**3 * z + z**3 + 5 * z),
    ('EISTUETE', "Eistuete",
     "(x^2+y^2)^3 = 4x^2y^2(z^2+1)",
     'BOX', 1.2,
     lambda x, y, z, mu:
         ((x**2 + y**2)**3) - (4 * x**2 * y**2 * (z**2 + 1))),
    ('EVE', "Eve",
     "1/2x^2 + 2xz^2 + 5y^6 + 15y^4 + 1/2z^2 = 15y^5 + 5y^3",
     'BALL', 1.5,
     lambda x, y, z, mu:
         (0.5 * x**2 + 2 * x * z**2 + 5 * y**6 + 15 * y**4 + 0.5 *
         z**2) - (15 * y**5 + 5 * y**3)),
    ('FLIRT', "Flirt",
     "x^2-x^3+y^2+y^4+z^3-10z^4=0",
     'BALL', 2.5,
     lambda x, y, z, mu: x**2 - x**3 + y**2 + y**4 + z**3 - 10 * z**4),
    ('GEISHA', "Geisha",
     "x^2yz + x^2z^2 = y^3z + y^3",
     'BALL', 4.0,
     lambda x, y, z, mu:
         (x**2 * y * z + x**2 * z**2) - (y**3 * z + y**3)),
    ('HARLEKIN', "Harlekin",
     "x^3z + 10x^2y + xy^2 + yz^2 = z^3",
     'BALL', 4.0,
     lambda x, y, z, mu:
         (x**3 * z + 10 * x**2 * y + x * y**2 + y * z**2) - (z**3)),
    ('HELIX', "Helix",
     "6x^2 - 2x^4 = y^2z^2",
     'BALL', 4.0,
     lambda x, y, z, mu: (6 * x**2 - 2 * x**4) - (y**2 * z**2)),
    ('HERZ', "Herz",
     "y^2+z^3-z^4-x^2z^2 = 0",
     'BALL', 2.5,
     lambda x, y, z, mu: y**2 + z**3 - z**4 - x**2 * z**2),
    ('HIMMEL_UND_HOELLE', "Himmel und Hoelle",
     "x^2-y^2z^2=0",
     'BALL', 4.0,
     lambda x, y, z, mu: x**2 - y**2 * z**2),
    ('KOLIBRI', "Kolibri",
     "x^3 + x^2z^2 - y^2",
     'BALL', 2.5,
     lambda x, y, z, mu: x**3 + x**2 * z**2 - y**2),
    ('LEOPOLD', "Leopold",
     "1000x^2y^2z^2+3x^2+3y^2+z^2=1",
     'BOX', 1.05,
     lambda x, y, z, mu:
         (1000 * x**2 * y**2 * z**2 + 3 * x**2 + 3 * y**2 + z**2) - (1)),
    ('OCTDONG', "Octdong",
     "x^2 + y^2 + z^4 = z^2",
     'BOX', 1.2,
     lambda x, y, z, mu: (x**2 + y**2 + z**4) - (z**2)),
    ('PLOP', "Plop",
     "x^2 + (z+y^2)^3 = 0",
     'BALL', 2.5,
     lambda x, y, z, mu: x**2 + (z + y**2)**3),
    ('SEEPFERDCHEN', "Seepferdchen",
     "x^4 - 2.5x^2y^3 + y^6 = xz^3 + y^2z^3",
     'BALL', 4.0,
     lambda x, y, z, mu:
         (x**4 - 2.5 * x**2 * y**3 + y**6) - (x * z**3 + y**2 * z**3)),
    ('SOFA', "Sofa",
     "x^2+y^3+z^5 = 0",
     'BOX', 1.2,
     lambda x, y, z, mu: x**2 + y**3 + z**5),
    ('SOLITUDE', "Solitude",
     "x^2yz +xy^2+y^3+y^3z=x^2z^2",
     'BALL', 2.5,
     lambda x, y, z, mu:
         (x**2 * y * z + x * y**2 + y**3 + y**3 * z) - (x**2 *
         z**2)),
    ('SUESS', "Suess",
     "(x^2+9/4y^2+z^2-1)^3 - x^2z^3-9/80y^2z^3=0",
     'BALL', 2.5,
     lambda x, y, z, mu:
         (x**2 + 9 / 4 * y**2 + z**2 - 1)**3 - x**2 * z**3 - 9 / 80
         * y**2 * z**3),
    ('TANZ', "Tanz",
     "x^4-x^2-y^2z^2=0",
     'BALL', 8.0,
     lambda x, y, z, mu: x**4 - x**2 - y**2 * z**2),
    ('TAUBE', "Taube",
     "256z^3-128x^2z^2+16x^4z+144xy^2z - 4x^3y^2-27y^4 =0",
     'BALL', 4.0,
     lambda x, y, z, mu:
         256 * z**3 - 128 * x**2 * z**2 + 16 * x**4 * z + 144 * x *
         y**2 * z - 4 * x**3 * y**2 - 27 * y**4),
    ('SPITZ', "Spitz",
     "(y^3-x^2-z^2)^3 = 27x^2y^3z^2",
     'BOX', 1.2,
     lambda x, y, z, mu:
         ((y**3 - x**2 - z**2)**3) - (27 * x**2 * y**3 * z**2)),
    ('TOBEL', "Tobel",
     "x^3 z + x^2 + yz^3 + z^4 = 3xyz",
     'BALL', 16.0,
     lambda x, y, z, mu:
         (x**3 * z + x**2 + y * z**3 + z**4) - (3 * x * y * z)),
    ('VIS_A_VIS', "Vis a vis",
     "x^2-x^3+y^2+y^4+z^3-z^4=0",
     'BALL', 2.5,
     lambda x, y, z, mu: x**2 - x**3 + y**2 + y**4 + z**3 - z**4),
    ('WEDELN', "Wedeln",
     "x^3 = y (1-z^2)^2",
     'BALL', 5.0,
     lambda x, y, z, mu: (x**3) - (y * (1 - z**2)**2)),
    ('WINDKANAL', "Windkanal",
     "- x^2 + y^4 + z^4 - xyz = 100",
     'BALL', 16.0,
     lambda x, y, z, mu: (-x**2 + y**4 + z**4 - x * y * z) - (100)),
    ('XANO', "Xano",
     "x^4 +z^3 = yz^2",
     'BOX', 1.2,
     lambda x, y, z, mu: (x**4 + z**3) - (y * z**2)),
    ('ZITRUS', "Zitrus",
     "x^2+z^2 + y^3(y-1)^3 = 0",
     'BOX', 1.05,
     lambda x, y, z, mu: x**2 + z**2 + y**3 * (y - 1)**3),
    ('DROMEDAR', "Dromedar",
     "x^4 - 3x^2 + y^2+z^3 = 0",
     'BALL', 2.5,
     lambda x, y, z, mu: x**4 - 3 * x**2 + y**2 + z**3),
    ('ZEPPELIN', "Zeppelin",
     "xyz+yz+2z^5= 0",
     'BALL', 2.5,
     lambda x, y, z, mu: x * y * z + y * z + 2 * z**5),
    ('MICHELANGELO', "Michelangelo",
     "x^2+y^4+y^3z^2=0",
     'BALL', 8.0,
     lambda x, y, z, mu: x**2 + y**4 + y**3 * z**2),
    ('STERN', "Stern",
     "400(x^2y^2 + y^2z^2 + x^2z^2) + (x^2 + y^2 + z^2 - 1)^3 = 0",
     'BOX', 1.05,
     lambda x, y, z, mu:
         400 * (x**2 * y**2 + y**2 * z**2 + x**2 * z**2) + (x**2 +
         y**2 + z**2 - 1)**3),
    ('LIMAO', "Limao",
     "x^2-y^3z^3 = 0",
     'BALL', 2.5,
     lambda x, y, z, mu: x**2 - y**3 * z**3),
    ('WHITNEY', "Whitney",
     "x^2-y^2z=0",
     'BALL', 2.5,
     lambda x, y, z, mu: x**2 - y**2 * z),
    ('BUGGLE', "Buggle",
     "x^4y^2+y^4x^2-x^2y^2+z^6=0",
     'BOX', 1.2,
     lambda x, y, z, mu: x**4 * y**2 + y**4 * x**2 - x**2 * y**2 + z**6),
    ('DIABOLO', "Diabolo",
     "x^2 = (y^2+ z^2)^2",
     'BALL', 2.5,
     lambda x, y, z, mu: (x**2) - ((y**2 + z**2)**2)),
    ('DULLO', "Dullo",
     "(x^2+y^2+z^2)^2-(x^2+y^2) = 0",
     'BOX', 1.2,
     lambda x, y, z, mu: (x**2 + y**2 + z**2)**2 - (x**2 + y**2)),
    ('MIAU', "Miau",
     "x^2yz + x^2z^2 + 2 y^3z + 3 y^3 = 0",
     'BALL', 5.0,
     lambda x, y, z, mu:
         x**2 * y * z + x**2 * z**2 + 2 * y**3 * z + 3 * y**3),
    ('TRICHTER', "Trichter",
     "x^2 + z^3 = y^2z^2",
     'BALL', 2.5,
     lambda x, y, z, mu: (x**2 + z**3) - (y**2 * z**2)),
    ('NEPALI', "Nepali",
     "(xy-z^3-1)^2 + (x^2+y^2-1)^3 = 0",
     'BOX', 1.2,
     lambda x, y, z, mu: (x * y - z**3 - 1)**2 + (x**2 + y**2 - 1)**3),
    ('PILZCHEN', "Pilzchen",
     "(z^3 - 1)^2 + (x^2+y^2-1)^3=0",
     'BALL', 2.5,
     lambda x, y, z, mu: (z**3 - 1)**2 + (x**2 + y**2 - 1)**3),
    ('SUBWAY', "Subway",
     "x^2y^2 + (z^2-1)^3 = 0",
     'BALL', 2.5,
     lambda x, y, z, mu: x**2 * y**2 + (z**2 - 1)**3),
    ('POLSTERZIPF', "Polsterzipf",
     "(x^3-1)^2 + (y^3-1)^2+ (z^2-1)^3 = 0",
     'BALL', 2.5,
     lambda x, y, z, mu: (x**3 - 1)**2 + (y**3 - 1)**2 + (z**2 - 1)**3),
    ('CRIXXI', "Crixxi",
     "(y^2+z^2-1)^2 +(x^2+y^2-1)^3 = 0",
     'BALL', 2.5,
     lambda x, y, z, mu: (y**2 + z**2 - 1)**2 + (x**2 + y**2 - 1)**3),
    ('BERG', "Berg",
     "x^2+y^2z^2+z^3 = 0",
     'BALL', 4.0,
     lambda x, y, z, mu: x**2 + y**2 * z**2 + z**3),
    ('GUPF', "Gupf",
     "x^2+y^2+z=0",
     'BOX', 1.2,
     lambda x, y, z, mu: x**2 + y**2 + z),
    ('KEGEL', "Kegel",
     "x^2+y^2-z^2=0",
     'BOX', 1.2,
     lambda x, y, z, mu: x**2 + y**2 - z**2),
    ('WIGWAM', "Wigwam",
     "x^2+y^2z^3=0",
     'BALL', 4.0,
     lambda x, y, z, mu: x**2 + y**2 * z**3),
    ('TUELLE', "Tuelle",
     "yz(x^2+y-z) = 0",
     'BALL', 2.5,
     lambda x, y, z, mu: y * z * (x**2 + y - z)),
    ('PIPE', "Pipe",
     "x^2-z=0",
     'BOX', 1.2,
     lambda x, y, z, mu: x**2 - z),
    ('FANFARE', "Fanfare",
     "-x^3+z^2+y^2=0",
     'BALL', 4.0,
     lambda x, y, z, mu: -x**3 + z**2 + y**2),
    ('KREUZ', "Kreuz",
     "xyz=0",
     'BOX', 1.2,
     lambda x, y, z, mu: x * y * z),
    ('SPINDEL', "Spindel",
     "x^2+y^2-z^2= 1",
     'BALL', 2.5,
     lambda x, y, z, mu: (x**2 + y**2 - z**2) - (1)),
    ('TWILIGHT', "Twilight",
     "(z^3-2)^2 +(x^2+y^2-3)^3 =0",
     'BALL', 2.5,
     lambda x, y, z, mu: (z**3 - 2)**2 + (x**2 + y**2 - 3)**3),
    ('UFO', "Ufo",
     "z^2-x^2-y^2 = 1",
     'BALL', 4.0,
     lambda x, y, z, mu: (z**2 - x**2 - y**2) - (1)),
    ('ZECK', "Zeck",
     "x^2+y^2-z^3(1-z) = 0",
     'BOX', 1.2,
     lambda x, y, z, mu: x**2 + y**2 - z**3 * (1 - z)),
    ('SATTEL', "Sattel",
     "x^2+y^2z+z^3=0",
     'BALL', 2.5,
     lambda x, y, z, mu: x**2 + y**2 * z + z**3),
    ('SCHNEEFLOCKE', "Schneeflocke",
     "x^3+y^2z^3+yz^4=0",
     'BALL', 4.0,
     lambda x, y, z, mu: x**3 + y**2 * z**3 + y * z**4),
)

for _key, _label, _eq, _shape, _clip, _fn in _HAUSER:
    PRESETS[_key] = (_label, _fn, _shape, _clip)

HAUSER_EQUATION = {k: eq for (k, _l, eq, _s, _c, _f) in _HAUSER}


# Caption-parsing patterns for _printed_expr (module level so the
# backslashes live in exactly one place).
POW = r'\^(\d+)'
NUMVAR = r'(\d)(?=[xyz(])'
VARVAR = r'([xyz)])(?=[xyz(])'
PARNUM = r'(\))(?=\d)'


def _printed_expr(eq):
    """Parse a printed gallery equation into a Python expression.

    Handles the two things the captions do that Python does not:
    superscripts (x^2) and implicit multiplication (xyz, 3x, 9/4y^2,
    ")("), and folds "lhs = rhs" into "lhs - rhs".  Only `_selftest`
    uses this -- it is the cross-check against each row's lambda, not
    a runtime path."""
    import re

    def side(s):
        s = s.replace(' ', '')
        # x^2 -> x**2
        s = re.sub(POW, lambda m: '**' + m.group(1), s)
        # 3x -> 3*x,  xy -> x*y,  )2 -> )*2
        for pat in (NUMVAR, VARVAR, PARNUM):
            s = re.sub(pat, lambda m: m.group(1) + '*', s)
        return s

    if '=' in eq:
        lhs, rhs = eq.split('=', 1)
        return '(%s) - (%s)' % (side(lhs), side(rhs))
    return side(eq)


# ======================================================================
# Record nodal surfaces
# ======================================================================
# The surfaces carrying the largest known number of ordinary double
# points for their degree.  Together with the Barth sextic already in
# the classical set above (65 nodes, the maximum for a sextic), these
# are the headline objects of the subject:
#
#   degree  7   Labs septic      99 nodes   (max known; bound is 104)
#   degree  8   Endrass octic   168 nodes   (max known; bound is 174)
#   degree 10   Barth decic     345 nodes   (45 of them at infinity)
#   degree 12   Sarti dodecic   600 nodes   -- NOT SHIPPED, see below
#
# Plus the record one step up the singularity hierarchy: the largest
# known number of ordinary TRIPLE points on a septic (16; the spectrum
# bound allows at most 17).  A triple point is not a node -- the surface
# passes through it three times, locally a cone over a smooth plane
# cubic -- and unlike nodes, triple points change the surface's
# classification invariants, which is why the EPS paper is organised
# around them.
#
#   degree  7   EPS septic   16 ordinary triple points  (max known;
#               bound is 17)
#
# Also deliberately NOT here: O. Labs's sextic with 35 cusps
# (arXiv:math/0502520).  Its parameter s is a root of
# 884736 s^6 - 8640 s^3 + 25 (eq. (3) of the paper), which has NO real
# roots -- the paper itself notes "the coefficients of the surface
# S_35 are not real".  A complex surface has no real zero set to mesh,
# so it cannot ship in a real gallery.  The real member of that family
# with 30 real cusps and 10 real nodes (the paper's Theorem 3) IS
# shipped, as LABS_30_CUSPS in the cuspidal-record block below.
#
# A wrong coefficient in any of these does NOT raise -- it produces a
# surface that renders perfectly well and simply has the wrong number of
# nodes, destroying the one property that makes the object interesting.
# So `_selftest` counts the nodes numerically rather than trusting the
# transcription, calibrated on the shipped Barth sextic (65).
#
# References:
# - O. Labs, "A Septic with 99 real Nodes", arXiv:math/0409348 (2004);
#   Rend. Sem. Mat. Univ. Padova 116 (2006) 299-313.
# - S. Endrass, "A Projective Surface of Degree Eight with 168 Nodes",
#   arXiv:alg-geom/9507011 (1995); J. Algebraic Geom. 6 (1997) 325-334.
# - W. Barth, "Two projective surfaces with many nodes admitting the
#   symmetries of the icosahedron", J. Algebraic Geom. 5 (1996) 173-186
#   -- the decic.  Barth's paper is not freely available; the equation
#   used here is the one published in Wolfram MathWorld ("Barth Decic")
#   and in the AMS Visual Insight entry of 2016-07-01, which agree.
# - A. Sarti, "Pencils of symmetric surfaces in P_3",
#   arXiv:math/0106080; J. Algebra 246 (2001) 429-452 -- the dodecic is
#   the member of the degree-12 pencil at lambda = -22/243.
# - S. Endrass, U. Persson and J. Stevens, "Surfaces with triple
#   points", arXiv:math/0010163 (2000) -- Theorem 5.1 gives the
#   one-parameter family of S4-symmetric septics with 16 ordinary
#   triple points: the orbit of length four at the coordinate
#   tetrahedron's vertices plus an orbit of twelve generated by
#   (-nu : mu : nu : nu).
# Converted copies of the freely available papers, with the
# constructions written out, are in research/papers/algebraic-surfaces/.


# The septic's parameters are algebraic, not rational: they are
# polynomials in the real root of 7a^3 + 7a + 1 (Labs eq. 10).  Solving
# for it beats hard-coding the paper's printed 8 digits.
def _labs_alpha():
    r = np.roots([7.0, 0.0, 7.0, 1.0])
    real = r[np.abs(r.imag) < 1e-12].real
    return float(real[np.argmin(np.abs(real))])


_LABS_ALPHA = _labs_alpha()


def _labs_params():
    """(a1..a5) of Labs section 4, evaluated at the real alpha."""
    a = _LABS_ALPHA
    a2 = a * a
    return (a ** 7 + 7 * a ** 5 - a ** 4 + 7 * a ** 3 - 2 * a2 - 7 * a - 1,
            (a2 + 1) * (3 * a ** 5 + 14 * a ** 3 - 3 * a2 + 7 * a - 3),
            (a2 + 1) ** 2 * (3 * a ** 3 + 7 * a - 3),
            (a * (1 + a2) - 1) * (1 + a2) ** 2,
            -a2 / (1 + a2))


_LABS_A = _labs_params()


def _f_labs(x, y, z, mu):
    # S = P - U in the affine chart w = 1, with a6 = a7 = 1.
    a1, a2, a3, a4, a5 = _LABS_A
    r2 = x * x + y * y
    P = (x * (x ** 6 - 21.0 * x ** 4 * y ** 2 + 35.0 * x ** 2 * y ** 4
              - 7.0 * y ** 6)
         + 7.0 * z * (r2 ** 3 - 8.0 * z ** 2 * r2 ** 2
                      + 16.0 * z ** 4 * r2)
         - 64.0 * z ** 7)
    U = (z + a5) * (a1 * z ** 3 + a2 * z ** 2 + a3 * z + a4
                    + (z + 1.0) * r2) ** 2
    return P - U


def _f_endrass(x, y, z, mu):
    # F = P - Q in the chart w = 1, with c = f = h = 0 and e = -1 (the
    # first two of Endrass's three steps) and the step-3 parameters.
    s2 = _SQRT2
    a = -0.25 * (1.0 + s2)
    b = 0.5 * (2.0 + s2)
    d = (2.0 + 7.0 * s2) / 8.0
    g = 0.5 * (1.0 - 2.0 * s2)
    i = -(1.0 + 12.0 * s2) / 16.0
    r2 = x * x + y * y
    P = (0.25 * (x * x - 1.0) * (y * y - 1.0)
         * ((x + y) ** 2 - 2.0) * ((x - y) ** 2 - 2.0))
    Q = (a * r2 * r2 + r2 * (b * z * z + d)
         - z ** 4 + g * z * z + i) ** 2
    return P - Q


def _f_barth_decic(x, y, z, mu):
    # Chart w = 1.  Phi is the golden ratio; 45 of the 345 nodes lie at
    # infinity, so only 300 are visible here.
    #
    # The second term is (3 + 5 phi)(q - w^2)^2 (q - (2 - phi) w^2)^2 w^2:
    # the WHOLE second bracket is squared.  An earlier transcription
    # squared (2 - phi) instead, which keeps every symmetry (so the
    # symmetry gate passed) but leaves a surface with only 90 real
    # nodes.  The self-test now counts the 300 by homotopy continuation.
    p = _PHI
    p4 = p ** 4
    x2, y2, z2 = x * x, y * y, z * z
    q = x2 + y2 + z2
    return (8.0 * (x2 - p4 * y2) * (y2 - p4 * z2) * (z2 - p4 * x2)
            * (x2 * x2 + y2 * y2 + z2 * z2
               - 2.0 * x2 * y2 - 2.0 * x2 * z2 - 2.0 * y2 * z2)
            + (3.0 + 5.0 * p) * (q - 1.0) ** 2
            * (q - (2.0 - p)) ** 2)


def _f_septic_triple(x, y, z, mu, ratio=2.0):
    # EPS Theorem 5.1 in the affine chart w = 1, with (mu : nu) taken
    # as (1 : ratio).  Written in the elementary symmetric polynomials
    # sigma_1..sigma_4 of (x, y, z, w) exactly as the theorem prints it:
    #
    #   (mu-nu)^3 nu (s1^2 s2 s3 - s1 s3^2 - s1^3 s4)
    #   - (mu+nu) nu^3 s1 s2^3 - (mu+nu)(mu^3-nu^3) s2^2 s3
    #   + (mu+nu)(mu-nu)^2 (mu+2nu) s1 s2 s4
    #   + (mu+nu)(mu-nu)^3 s3 s4  =  0
    #
    # The 16 ordinary triple points are the S4-orbit of the coordinate
    # tetrahedron's vertices (length 4; only (0:0:0:1) is affine) plus
    # the orbit of length 12 generated by (-nu : mu : nu : nu) -- all
    # real, 13 of them visible in this chart.  Degenerate parameters
    # (nu = 0, mu = +-nu) are outside the ratio slider's range.
    m = 1.0
    n = float(ratio)
    w = 1.0
    s1 = x + y + z + w
    s2 = x * y + x * z + x * w + y * z + y * w + z * w
    s3 = x * y * z + x * y * w + x * z * w + y * z * w
    s4 = x * y * z * w
    return ((m - n) ** 3 * n * (s1 ** 2 * s2 * s3 - s1 * s3 ** 2
                                - s1 ** 3 * s4)
            - (m + n) * n ** 3 * s1 * s2 ** 3
            - (m + n) * (m ** 3 - n ** 3) * s2 ** 2 * s3
            + (m + n) * (m - n) ** 2 * (m + 2.0 * n) * s1 * s2 * s4
            + (m + n) * (m - n) ** 3 * s3 * s4)


def _f_sarti(x, y, z, mu):
    """Sarti's degree-12 surface with 600 nodes, chart w = 1.

    X12 = 243 S12 - 22 Q12, in Sarti's five bipolyhedral building
    blocks.  Transcribed from MathWorld's Sarti Dodecic page, which
    prints S12 in the l1..l5 basis with every term defined --
    including the s^+/- pairs that Sarti's own "sums over all the
    indices" notation leaves to the reader.  An earlier version of
    this function reconstructed those sums from the paper's notation
    and got a DIFFERENT polynomial; it never verified, and its
    failure was recorded here for a long time as the surface being
    unbuildable.  It was the transcription that was wrong.
    """
    del mu                                    # fixed member, no knob
    w = 1.0
    l1 = x ** 4 + y ** 4 + z ** 4 + w ** 4
    l2 = x ** 2 * y ** 2 + z ** 2 * w ** 2
    l3 = x ** 2 * z ** 2 + y ** 2 * w ** 2
    l4 = x ** 2 * w ** 2 + y ** 2 * z ** 2
    l5 = x * y * z * w
    # s^-_{ij} = li^2 lj - li lj^2 and s^+_{ij} = li^2 lj + li lj^2,
    # cyclically over (2,3), (3,4), (4,2).  The antisymmetric sum is
    # the one the sqrt(5) rides on: it is what breaks the surface's
    # symmetry down from the signed permutations to the bipolyhedral
    # group, and getting its sign convention wrong loses the 600 nodes
    # while leaving something that still looks plausible.
    sm = ((l2 ** 2 * l3 - l2 * l3 ** 2) + (l3 ** 2 * l4 - l3 * l4 ** 2)
          + (l4 ** 2 * l2 - l4 * l2 ** 2))
    sp = ((l2 ** 2 * l3 + l2 * l3 ** 2) + (l3 ** 2 * l4 + l3 * l4 ** 2)
          + (l4 ** 2 * l2 + l4 * l2 ** 2))
    S12 = (33.0 * math.sqrt(5.0) * sm
           + 19.0 * sp
           + 10.0 * (l2 ** 3 + l3 ** 3 + l4 ** 3)
           - 14.0 * l1 * (l2 * l3 + l2 * l4 + l3 * l4)
           + 2.0 * l1 ** 2 * (l2 + l3 + l4)
           - 6.0 * l1 * (l2 ** 2 + l3 ** 2 + l4 ** 2)
           - 352.0 * l5 ** 2 * (l2 + l3 + l4)
           + 336.0 * l5 ** 2 * l1
           + 48.0 * l2 * l3 * l4)
    Q12 = (x * x + y * y + z * z + w * w) ** 6
    return 243.0 * S12 - 22.0 * Q12


_RECORD = (
    ('LABS', "Labs Septic (99 nodes)", 'BALL', 2.6, _f_labs),
    ('ENDRASS', "Endrass Octic (168 nodes)", 'BALL', 2.6, _f_endrass),
    ('BARTH_DECIC', "Barth Decic (345 nodes)", 'BALL', 2.0,
     _f_barth_decic),
    ('SEPTIC_TRIPLE', "Septic with 16 Triple Points", 'BALL', 4.0,
     _f_septic_triple),
    # Sarti's 600-node dodecic.  Its nodes sit at icosahedral
    # coordinates -- (3-sqrt5)/4, (sqrt5-1)/4, (sqrt5-2)/2 and
    # (3-sqrt5)/2 -- and the selftest checks four of them in exact
    # arithmetic, where X12 and all four partials vanish identically.
    ('SARTI_DODECIC', "Sarti Dodecic (600 nodes)", 'BALL', 2.6,
     _f_sarti),
)

for _key, _label, _shape, _clip, _fn in _RECORD:
    PRESETS[_key] = (_label, _fn, _shape, _clip)


# ======================================================================
# Many-nodal octics: the D8 x Z2 family and its relatives
# ======================================================================
# The record octic above is one member of St. Endrass's five-parameter
# family
#
#   1/4 (x^2-w^2)(y^2-w^2)((x+y)^2-2w^2)((x-y)^2-2w^2)
#     - ( a(x^2+y^2)^2 + (b z^2 + c w^2)(x^2+y^2)
#         - z^4 + d z^2 w^2 + e w^4 )^2  =  0
#
# (Endrass 1997; the affine chart w = 1 is meshed).  A generic member
# has 112 nodes -- the 28 pairwise intersection lines of the eight
# planes, each meeting the doubled quartic in 4 points -- and special
# parameter choices push the count up:
#
#   generic c              120 nodes      (per the octics pages)
#   generic b              128
#   generic d              136
#   Endrass's b = 4 row    160            (his second record, 1996)
#   van Straten's b = 1    165
#   the Step 3 values      168            (the ENDRASS preset above)
#
# The 160/165 rows use Endrass's closed-form parameters in b from the
# octics pages of O. Labs's Algebraic Surface Homepage, transcribed
# verbatim; the counts are over P^3(C), so only a subset is visible as
# real affine double points (the self-test counts those exactly -- see
# `_selftest`).  Alongside the family sit two other octics with MANY
# REAL nodes:
#
#   van Straten's D8-symmetric octic with 124 nodes, from his variant
#       of Chmutov's construction using regular d-gons; the equation is
#       transcribed verbatim from the vstrconstr page.  96 of its nodes
#       are real and affine, at closed-form octagon-trigonometric
#       positions the self-test verifies point by point.
#   the modified Chmutov octic T4(x)^2 + T4(y)^2 + T4(z)^2 = 1 (advent
#       calendar No. 6), whose 144 nodes are ALL real: each choice of
#       one coordinate at a critical point of T4 with value +-1 and two
#       at roots of T4 is singular, and 3 * 3 * 4 * 4 = 144.  The
#       self-test constructs all 144 and checks each one.
#
# One 128-nodal octic deliberately NOT here: M. Kuehnel's
# (arXiv:math/0210440, 2002).  It is a genuinely DIFFERENT construction
# from the family's generic-b 128-node member above -- his octic is the
# discriminant of a quadratic form on a non-split rank-2 bundle over
# P^3 built by the Serre construction from a degree-8 elliptic curve,
# with no dihedral symmetry imposed and node counts forced to
# multiples of 4 (his own remark notes only 124 and 156 would be NEW
# counts; 128 was already realised by this family) -- but the paper is
# an existence proof: no polynomial is printed, and the MACAULAY runs
# it cites operate on the abstract ideal, never producing an equation.
# Reconstructing one would mean redoing the unpublished Serre-extension
# computation and choosing a generic section, whose nodes carry no
# reality guarantee -- a surface the author never wrote down cannot be
# transcribed, only invented, so it stays out.
#
# References:
# - St. Endrass, "A Projective Surface of Degree Eight with 168
#   Nodes", J. Algebraic Geom. 6 (1997) 325-334 -- the family and the
#   112-node count of its generic member.
# - O. Labs, Algebraic Surface Homepage, algebraicsurface.net, octics
#   pages (endroctconstr, stephan160, duco165, stephan120128136,
#   vstrconstr) and advent calendar 2002 No. 6 -- the printed family,
#   the 160-/165-nodal parameter values, the 124-nodal equation and
#   the modified Chmutov octic.  Mirrored locally under
#   references/websites/algsurf/.
# - S. Breske, O. Labs and D. van Straten, "Real Line Arrangements and
#   Surfaces with Many Real Nodes", arXiv:math/0507234 (2005) -- why
#   real nodes are the rendering-relevant count.
# - V. I. Arnold, S. M. Gusein-Zade and A. N. Varchenko, Singularities
#   of Differentiable Maps II, Birkhaeuser (1988), p. 419 -- Chmutov's
#   original series.
# - M. Kuehnel, "A note on octic hypersurfaces with many nodes",
#   arXiv:math/0210440 (2002) -- the bundle-theoretic 128-nodal
#   existence result discussed (and not transcribed) above.


#: Endrass's Step 3 values (the 168-node record), and his closed-form
#: b-parameterisation from the stephan160 page, which yields the
#: 160-node octic at b = 4 and van Straten's 165-node octic at b = 1.
_ENDRASS_PARAMS_168 = (-0.25 * (1.0 + _SQRT2), 0.5 * (2.0 + _SQRT2),
                       (2.0 + 7.0 * _SQRT2) / 8.0,
                       0.5 * (1.0 - 2.0 * _SQRT2),
                       -(1.0 + 12.0 * _SQRT2) / 16.0)


def _endrass_b_params(b):
    """(a, b, c, d, e) as printed on the stephan160 page:
    a = -1/8 (2b^2-1),  c = -1/28 (2-3 sqrt2)(7b^2+1-2 sqrt2),
    d = 1/(14b) (2-3 sqrt2)(7b^2-5-4 sqrt2),
    e = -1/(392 b^2) (11-6 sqrt2)(7b^2+(4+6 sqrt2)b+5+4 sqrt2)
                                 (7b^2-(4+6 sqrt2)b+5+4 sqrt2)."""
    s2 = _SQRT2
    a = -0.125 * (2.0 * b * b - 1.0)
    c = -(2.0 - 3.0 * s2) * (7.0 * b * b + 1.0 - 2.0 * s2) / 28.0
    d = (2.0 - 3.0 * s2) * (7.0 * b * b - 5.0 - 4.0 * s2) / (14.0 * b)
    e = -(11.0 - 6.0 * s2) \
        * (7.0 * b * b + (4.0 + 6.0 * s2) * b + 5.0 + 4.0 * s2) \
        * (7.0 * b * b - (4.0 + 6.0 * s2) * b + 5.0 + 4.0 * s2) \
        / (392.0 * b * b)
    return a, b, c, d, e


_ENDRASS_PARAMS_160 = _endrass_b_params(4.0)
_ENDRASS_PARAMS_165 = _endrass_b_params(1.0)


def _f_endrass_family(x, y, z, mu, a=None, b=None, c=None, d=None,
                      e=None):
    # The five-parameter family in the chart w = 1.  Defaults are the
    # 168-node Step 3 values, so the bare preset is the record surface
    # and dragging any coefficient walks the family (generic values of
    # c/b/d give 120/128/136 nodes per the octics pages).
    a0, b0, c0, d0, e0 = _ENDRASS_PARAMS_168
    a = a0 if a is None else float(a)
    b = b0 if b is None else float(b)
    c = c0 if c is None else float(c)
    d = d0 if d is None else float(d)
    e = e0 if e is None else float(e)
    r2 = x * x + y * y
    P = (0.25 * (x * x - 1.0) * (y * y - 1.0)
         * ((x + y) ** 2 - 2.0) * ((x - y) ** 2 - 2.0))
    Q = (a * r2 * r2 + (b * z * z + c) * r2
         - z ** 4 + d * z * z + e) ** 2
    return P - Q


def _f_endrass_160(x, y, z, mu):
    return _f_endrass_family(x, y, z, mu, *_ENDRASS_PARAMS_160)


def _f_van_straten_165(x, y, z, mu):
    return _f_endrass_family(x, y, z, mu, *_ENDRASS_PARAMS_165)


def _f_van_straten_124(x, y, z, mu):
    # Verbatim from the vstrconstr page ("the equation used to produce
    # the ... image of the 124-nodal octic").  Its D8 symmetry is not
    # obvious in this expansion, but it decomposes exactly as
    # -w8/32 + A(x^2+y^2, z^2) with w8 = Re((x+iy)^8), which the
    # self-test relies on: all real singular points then lie on the
    # sixteen rays theta = k pi/8.
    x2, y2, z2 = x * x, y * y, z * z
    return (x2 ** 3 * y2 - 2.0 * x2 ** 2 * y2 ** 2 + x2 * y2 ** 3
            - x2 ** 3 * z2 - 3.0 * x2 ** 2 * y2 * z2
            - 3.0 * x2 * y2 ** 2 * z2 - y2 ** 3 * z2
            + 5.0 * x2 ** 2 * z2 ** 2 + 10.0 * x2 * y2 * z2 ** 2
            + 5.0 * y2 ** 2 * z2 ** 2
            - 8.0 * x2 * z2 ** 3 - 8.0 * y2 * z2 ** 3
            - 508.0 * z2 ** 4 + 1024.0 * z2 ** 3 - 640.0 * z2 ** 2
            + 128.0 * z2 - 8.0)


def _t4(t):
    # Chebyshev T4 with critical values +-1: 8t^4 - 8t^2 + 1
    t2 = t * t
    return (8.0 * t2 - 8.0) * t2 + 1.0


def _f_mod_chmutov(x, y, z, mu):
    # (T4(x))^2 + (T4(y))^2 + (T4(z))^2 = 1: the j = 1, d = 8, n = 3
    # member of the modified Chmutov series, an octic with 144 nodes,
    # all real.
    return _t4(x) ** 2 + _t4(y) ** 2 + _t4(z) ** 2 - 1.0


_OCTIC = (
    ('ENDRASS_FAMILY', "Endrass Octic Family", 'BALL', 2.6,
     _f_endrass_family),
    ('ENDRASS_160', "Endrass Octic (160 nodes)", 'BALL', 2.6,
     _f_endrass_160),
    ('VAN_STRATEN_165', "Van Straten Octic (165 nodes)", 'BALL', 2.6,
     _f_van_straten_165),
    ('VAN_STRATEN_124', "Van Straten Octic (124 nodes)", 'BALL', 2.9,
     _f_van_straten_124),
    ('MOD_CHMUTOV', "Modified Chmutov Octic (144 nodes)", 'BOX', 1.1,
     _f_mod_chmutov),
)

for _key, _label, _shape, _clip, _fn in _OCTIC:
    PRESETS[_key] = (_label, _fn, _shape, _clip)


# ======================================================================
# Cusps and higher A_j: the cuspidal record surfaces
# ======================================================================
# Three surfaces whose defining property sits one step (or four) up the
# A_k hierarchy from the node: A2 cusps on a sextic, A5 points on a
# dodecic, and a classical envelope singular along a cuspidal CURVE.
#
#   LABS_30_CUSPS   O. Labs's sextic with 30 real cusps and 10 real
#       nodes (Theorem 3 of the 35-cusp paper): the D5-symmetric family
#       f = p - q^3 -- p the product of z and the five planes of a
#       regular pentagon through the axis, q a D5-invariant quadric --
#       at the parameters s0 = 5^(1/3)/12, t0 = 4 s0, u = 0 picked out
#       by the prime component sl_{f,1} of the family's discriminant.
#       ONE REAL-FORM CHOICE: the paper normalises v := 1 via w ->
#       lambda w, valid over C for ANY lambda != 0 (its eq. (2)); with
#       v = +1 the quadric s0(x^2+y^2) + t0 z^2 + w^2 is positive
#       definite and every cusp has complex coordinates.  Undoing that
#       with lambda = i gives the real form v = -1 -- the SAME surface
#       over C -- whose quadric cuts the chart w = 1 in an ellipsoid,
#       and the 15 pairwise intersection lines of the six planes pierce
#       it in exactly 2 * 15 = 30 REAL points: the cusps, at closed
#       form.  The 10 nodes lie in the plane at infinity, at the D5
#       orbit of the directions (1 : 0 : (3 +- sqrt5)/8 : 0).  All
#       forty singularities are checked one by one in `_selftest`,
#       cusps as F = grad F = 0 with Hessian rank EXACTLY 2 and the
#       cubic term alive (the A2 signature), nodes at rank 3.
#
#   LABS_132_A5   the degree-12, j = 5 member of O. Labs's dessins
#       d'enfants series, construction (4) of the paper:
#       F^{A2}_d(x, y) + (T(z) + 1)/2 = 0 with F^{A2}_d Chmutov's real
#       folding polynomial of the root lattice A2 and T a j-Belyi
#       polynomial.  The paper proves the T exist via their plane trees
#       but prints no coefficients (they are in general genuinely
#       algebraic numbers -- its Example 3).  The member behind the
#       132 = 12 * 11 count of its Table 1 is Theorem 7's maximising
#       polynomial: floor(12/6) = 2 critical points of multiplicity 5
#       sharing the SAME critical value -1.  That plane tree is the
#       mirror-symmetric chain of two 6-edge bouquets, and for it the
#       Belyi conditions degenerate to closed form:
#       MT^5_12(z) = 2 (z^2 - 1)^6 - 1, so the surface is simply
#
#           F^{A2}_12(x, y) + (z^2 - 1)^6  =  0
#
#       with integer coefficients once expanded.  Every critical point
#       of F^{A2}_12 is real and Morse: 66 = C(12,2) with value 0,
#       36 = 12*9/3 with value -1, 19 with value 8 -- 121 = 11^2 in
#       all, the counts the paper states.  Each value-0 critical point
#       meets the two multiplicity-5 critical points z = +-1 in an A5
#       point (locally x^2 + y^2 + z^6), giving 132 = 66 * 2 REAL
#       A5-singularities -- the Table 1 record row, rendered as advent
#       calendar No. 1 -- plus 36 real A1 nodes in the plane z = 0
#       where the value -1 critical points meet the simple critical
#       point of MT at value +1.  `_selftest` recounts the 121 critical
#       points from scratch and verifies all 132 + 36 singular points.
#
#   HYDE   E. W. Hyde's sextic of 1901: the surface touched by the
#       axes of all screws reciprocal to three given screws.  Hyde's
#       paper is print-gated and the equation shown on O. Labs's page
#       was W. Barth's private communication, so the equation here is
#       DERIVED from the classical definition and gated on every
#       property the page states.  The screws reciprocal to three
#       principal screws of pitches (a, b, c) on the coordinate axes
#       (R. S. Ball's canonical form of a three-system) are
#       (omega ; -(a wx, b wy, c wz)); eliminating omega from the
#       three linear axis conditions -- the determinant of
#       [[h+a, -z, y], [z, h+b, -x], [-y, x, h+c]] -- shows the axes
#       of the pitch-h members sweep Ball's pitch quadric
#
#           (h+a)(h+b)(h+c) + (h+a)x^2 + (h+b)y^2 + (h+c)z^2 = 0,
#
#       and the surface touched by ALL the axes is the envelope of the
#       pitch quadrics over h: the DISCRIMINANT of that monic cubic in
#       h, whose coefficients are quadrics in (x, y, z).  It is a
#       sextic with leading form -4 (x^2+y^2+z^2)^3, hence compact and
#       nonsingular at infinity.  Its singular locus is exactly what
#       the source describes: a cuspidal double curve where the cubic
#       acquires a TRIPLE root (the sphere rho^2 = p^2/3 - q(0) cut by
#       a quadric), and the 6 points where that sphere and quadric are
#       tangent -- on axis i at coordinate^2 = -(p_i - p_j)(p_i - p_k),
#       real exactly on the middle-pitch axis: 2 real of 6, matching
#       the page's "only 2 can be seen in the real image".
#       CROSS-CHECK: at pitches (-3, -1, 4) the discriminant is
#       exactly MINUS MathWorld's Hunt sextic, so the shipped HUNT row
#       is a member of this screw family -- two independent
#       transcriptions meeting, which `_selftest` verifies, along with
#       the tangency of the axes themselves.
#
# References:
# - O. Labs, "A Sextic with 35 Cusps", arXiv:math/0502520 (2005) --
#   the D5 family (1) and Theorem 3, the real member with 30 cusps
#   and 10 nodes shipped here.
# - O. Labs, "Dessins d'Enfants and Hypersurfaces with Many
#   A_j-Singularities", J. London Math. Soc. (2) 74 (2006) 607-622;
#   arXiv:math/0505022 -- construction (4), the folding-polynomial
#   critical counts, Theorem 7 and the 132 = 12*11 row of Table 1.
# - S. V. Chmutov, "Examples of Projective Surfaces with Many
#   Singularities", J. Algebraic Geom. 1 (1992) 191-196 -- the nodal
#   construction the A_j series modifies.
# - E. W. Hyde, "On a Surface of the Sixth Order Which Is Touched by
#   the Axes of All Screws Reciprocal to Three Given Screws", Ann. of
#   Math. (2) 2 (1901) 179-188 -- the surface the HYDE row rebuilds
#   from its classical definition.
# - R. S. Ball, "A Treatise on the Theory of Screws", Cambridge
#   University Press (1900) -- the pitch quadric and the canonical
#   form of a three-system used in the derivation.
# - O. Labs, Algebraic Surface Homepage, algebraicsurface.net, advent
#   calendar 2002 Nos. 1 and 17 -- the descriptions the dodecic and
#   Hyde rows are verified against.  Mirrored locally under
#   references/websites/algsurf/.


_LABS35_S0 = 5.0 ** (1.0 / 3.0) / 12.0
_LABS35_T0 = 4.0 * _LABS35_S0


def _f_labs_cusps(x, y, z, mu):
    # f = p - q^3 in the chart w = 1 of the real form v = -1 (see the
    # section comment): p is z times the five pentagon planes, q the
    # D5-invariant quadric at Theorem 3's parameters.
    prod = 1.0
    for j in range(5):
        a = 2.0 * math.pi * j / 5.0
        prod = prod * (math.cos(a) * x + math.sin(a) * y - z)
    q = _LABS35_S0 * (x * x + y * y) + _LABS35_T0 * z * z - 1.0
    return z * prod - q ** 3


def _a2_powsum(d, s1, s2):
    """Power sum q_d of three numbers with elementary symmetric
    functions (s1, s2, 1), and its partials in s1 and s2, via Newton's
    recursion q_k = s1 q_{k-1} - s2 q_{k-2} + q_{k-3}."""
    q0, q1, q2 = 3.0 + 0.0 * s1, s1, s1 * s1 - 2.0 * s2
    a0, a1, a2 = 0.0 * s1, 1.0 + 0.0 * s1, 2.0 * s1
    b0, b1, b2 = 0.0 * s1, 0.0 * s1, -2.0 + 0.0 * s1
    for _ in range(int(d) - 2):
        qn = s1 * q2 - s2 * q1 + q0
        an = q2 + s1 * a2 - s2 * a1 + a0
        bn = s1 * b2 - q1 - s2 * b1 + b0
        q0, q1, q2 = q1, q2, qn
        a0, a1, a2 = a1, a2, an
        b0, b1, b2 = b1, b2, bn
    return q2, a2, b2


def _a2_fold(d, x, y):
    """Chmutov's real folding polynomial F^{A2}_d of the root lattice
    A2, normalised to critical values {0, -1, 8}.

    With s1 = x + iy the elementary symmetric functions of
    (e^{iu}, e^{iv}, e^{-i(u+v)}) are (s1, conj s1, 1), so the power
    sum q_d is a polynomial in (s1, conj s1) by Newton's identity and
    F(x, y) := 2 + q_d + conj q_d satisfies, on the image of
    phi(u, v) = (cos u + cos v + cos(u+v), sin u + sin v - sin(u+v)),
    the folding identity F(phi(u, v)) = 2 + 2 (cos du + cos dv
    + cos d(u+v)) -- which pins its critical values to 8 and to the
    Chmutov pair {0, -1}.  The identity and the critical counts are
    gated in `_selftest`."""
    s1 = x + 1j * y
    q, _da, _db = _a2_powsum(d, s1, x - 1j * y)
    return 2.0 + 2.0 * np.real(q)


def _a2_fold_grad(d, x, y):
    """Exact gradient of `_a2_fold` (the conjugate-pair sum defeats
    complex-step differentiation, so the recursion carries partials)."""
    _q, da, db = _a2_powsum(d, x + 1j * y, x - 1j * y)
    return (2.0 * np.real(da + db), 2.0 * np.imag(db - da))


def _f_labs_dodecic(x, y, z, mu):
    # F^{A2}_12(x, y) + (z^2 - 1)^6 = 0: construction (4) at j = 5,
    # d = 12 with Theorem 7's MT^5_12(z) = 2(z^2-1)^6 - 1, i.e.
    # (MT + 1)/2 = (z^2 - 1)^6.  132 real A5 points and 36 real nodes.
    return _a2_fold(12, x, y) + (z * z - 1.0) ** 6


def _f_hyde(x, y, z, mu, a=-1.0, b=0.5, c=2.0):
    # The discriminant in h of the pitch-quadric cubic
    # (h+a)(h+b)(h+c) + (h+a)x^2 + (h+b)y^2 + (h+c)z^2, written as
    # h^3 + p h^2 + q h + r with p constant and q, r quadrics.
    p = a + b + c
    q = a * b + b * c + c * a + x * x + y * y + z * z
    r = a * b * c + a * x * x + b * y * y + c * z * z
    return (18.0 * p * q * r - 4.0 * p ** 3 * r + p * p * q * q
            - 4.0 * q ** 3 - 27.0 * r * r)


_CUSPIDAL = (
    ('LABS_30_CUSPS', "Labs Sextic (30 cusps)", 'BALL', 3.4,
     _f_labs_cusps),
    ('LABS_132_A5', "Labs Dodecic (132 A5 points)", 'BALL', 3.3,
     _f_labs_dodecic),
    ('HYDE', "Hyde Sextic", 'BALL', 2.1, _f_hyde),
)

for _key, _label, _shape, _clip, _fn in _CUSPIDAL:
    PRESETS[_key] = (_label, _fn, _shape, _clip)


# ======================================================================
# Named implicit surfaces from the 3D-XplorMath / Virtual Math Museum
# ======================================================================
# Compact level sets chosen for their TOPOLOGY: each is a thickened tube
# around a curve or a union of curves, so the genus is the point of the
# surface rather than a by-product.  Unlike everything above they are
# levels f = ff, not zero sets, so `ff` is a real parameter -- pushing
# it up eventually fattens the tube until the holes close and the genus
# collapses.
#
# `_selftest` measures the genus of every row from the meshed Euler
# characteristic and compares it against the value the source documents.
# That is a much sharper gate than "it meshed": it is the defining
# property of these surfaces, it is sensitive to both the formula and
# the level, and it is what would break first if either were wrong.
#
# References:
# - 3DXM Consortium, "Functions with compact levels in 3D-XplorMath",
#   virtualmathmuseum.org/docs/ImplicitCompact.pdf -- the formulas and
#   the default parameters used here.  A converted copy is in
#   research/papers/algebraic-surfaces/vmm-implicit-surfaces-compact/.
# - H. Karcher and R. Palais, 3D-XplorMath / Virtual Math Museum
#   surface gallery, virtualmathmuseum.org/Surface/.
#
# One correction to the source, deliberate: the reference calls
# Orthocircles "a genus 5 tube around three intersecting orthogonal
# circles".  It is genus 7.  Three unit circles, one per coordinate
# plane, meet pairwise in 2 points, so the graph they form has V = 6 and
# E = 12 (each circle carries 4 of the points and is cut into 4 arcs),
# giving first Betti number E - V + 1 = 7; a tube around it has that
# genus.  The mesh measures 7, so the gate below expects 7 and the
# source's 5 is taken to be a slip.


def _f_vmm_pretzel(x, y, z, mu):
    # f := h^2 + (1+cc) z^2,  h the quotient of the two circle factors
    cc = 1.0
    num = ((x - cc) ** 2 + y * y - 1.0) * ((x + cc) ** 2 + y * y - 1.0)
    h = num / (1.0 + (1.0 + cc) * (x * x + y * y))
    return h * h + (1.0 + cc) * z * z - 0.05


def _f_vmm_bretzel2(x, y, z, mu):
    # genus 2 tube around a figure eight; genus 0 for large ff
    bb = 1.0
    num = ((1.0 - x * x) * x * x - y * y) ** 2 + z * z / 2.0
    return num / (1.0 + bb * (x * x + y * y + z * z)) - 0.025


def _f_vmm_bretzel5(x, y, z, mu):
    # genus 5 tube around two intersecting ellipses
    return (((x * x + y * y / 4.0 - 1.0)
             * (x * x / 4.0 + y * y - 1.0)) ** 2
            + z * z / 2.0 - 0.075)


def _f_vmm_pilz(x, y, z, mu):
    # genus 3 tube around a circle and an orthogonal ellipse
    aa, bb, cc, dd = 1.0, 1.0, 0.03, 0.28
    return (((x * x + y * y - 1.0) ** 2 + (z - 0.5) ** 2)
            * ((y * y / (aa * aa) + (z + cc) ** 2 - 1.0) ** 2 + x * x)
            - dd * dd * (1.0 + bb * (z - 0.5) ** 2))


def _f_vmm_orthocircles(x, y, z, mu):
    # tube around the three unit circles of the coordinate planes
    aa, ff = 1.0, 0.05
    return (((x * x / aa + y * y - 1.0) ** 2 + z * z)
            * ((y * y / aa + z * z - 1.0) ** 2 + x * x)
            * ((z * z / aa + x * x - 1.0) ** 2 + y * y) - ff)


def _f_vmm_decocube(x, y, z, mu):
    # tube around six circles of radius cc on the faces of a cube
    cc, ff = 0.8, 0.02
    c2 = cc * cc
    return (((x * x + y * y - c2) ** 2 + (z * z - 1.0) ** 2)
            * ((y * y + z * z - c2) ** 2 + (x * x - 1.0) ** 2)
            * ((z * z + x * x - c2) ** 2 + (y * y - 1.0) ** 2) - ff)


def _f_deco_tetrahedron(x, y, z, mu):
    # Tetrahedral sibling of the Deco-Cube: the level set of the
    # product of squared distances from the FOUR circles circumscribing
    # the faces of a regular tetrahedron (the Deco-Cube uses the six
    # face-inscribed circles of a cube).  Each factor
    # (rho - r)^2 + zc^2 is the squared distance to one circle in its
    # own plane; the product dips below the threshold ff in a tube
    # around each circle, and the four tubes link tetrahedrally.
    # Symmetry: invariant under the order-12 rotation group of the
    # tetrahedron acting on (x, y, z) -- gated in the self-test to
    # ~2e-13, which a wrong circle centre or normal destroys.
    V = _DECO_TET_V
    prod = np.ones_like(np.asarray(x, dtype=float)
                        + np.asarray(y, dtype=float)
                        + np.asarray(z, dtype=float))
    for (cx, cy, cz), (nx, ny, nz), r in _DECO_TET_CIRCLES:
        dx, dy, dz = x - cx, y - cy, z - cz
        zc = dx * nx + dy * ny + dz * nz
        px, py, pz = dx - zc * nx, dy - zc * ny, dz - zc * nz
        rho = np.sqrt(px * px + py * py + pz * pz)
        prod = prod * ((rho - r) ** 2 + zc * zc)
    return prod - 0.06


def _deco_tet_circles():
    V = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0],
                  [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    V = V / np.linalg.norm(V[0])
    out = []
    for f in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)):
        pts = V[list(f)]
        c = pts.mean(0)
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        n = n / np.linalg.norm(n)
        r = float(np.linalg.norm(pts[0] - c))
        out.append((tuple(c), tuple(n), r))
    return V, out


_DECO_TET_V, _DECO_TET_CIRCLES = _deco_tet_circles()


def _f_vmm_join2tori(x, y, z, mu):
    # two tori joined by a handle; below ff ~ 0.1 they come apart again
    aa, bb, cc, ff = 1.0, 0.35, 1.1, 0.2
    r2 = y * y + z * z
    tor_r = ((x - cc) ** 2 + r2 - aa * aa - bb * bb) ** 2 \
        + 4.0 * aa * aa * (z * z - bb * bb)
    tor_l = ((x + cc) ** 2 + r2 - aa * aa - bb * bb) ** 2 \
        + 4.0 * aa * aa * (z * z - bb * bb)
    den = 1.0 + (x - cc) ** 2 + (x + cc) ** 2 + y * y + z * z / 2.0
    return tor_r * tor_l / den - ff


# (key, label, documented genus, clip shape, clip, F)
_NAMED = (
    ('VMM_PRETZEL', "Pretzel", 2, 'BOX', 3.0, _f_vmm_pretzel),
    ('VMM_BRETZEL2', "Bretzel2", 2, 'BOX', 1.6, _f_vmm_bretzel2),
    ('VMM_BRETZEL5', "Bretzel5", 5, 'BOX', 2.6, _f_vmm_bretzel5),
    ('VMM_PILZ', "Pilz Surface", 3, 'BOX', 2.0, _f_vmm_pilz),
    ('VMM_ORTHOCIRCLES', "Orthocircles", 7, 'BOX', 1.6,
     _f_vmm_orthocircles),
    ('VMM_DECOCUBE', "Deco-Cube", 13, 'BOX', 1.6, _f_vmm_decocube),
    ('DECO_TETRAHEDRON', "Deco-Tetrahedron", None, 'BALL', 1.5,
     _f_deco_tetrahedron),
    ('VMM_JOIN2TORI', "Join of Two Tori", 2, 'BOX', 3.0,
     _f_vmm_join2tori),
)

NAMED_GENUS = {k: g for (k, _l, g, _s, _c, _f) in _NAMED}

for _key, _label, _g, _shape, _clip, _fn in _NAMED:
    PRESETS[_key] = (_label, _fn, _shape, _clip)


# ======================================================================
# Named surfaces from Ferreol's Encyclopedie des formes mathematiques
# ======================================================================
# Four classical implicit surfaces, each carrying a property that is
# exactly checkable and that IS the reason the surface has a name.  The
# self-test gates on that property rather than on "it meshed", because a
# mistyped exponent moves the zero set without raising anything:
#
#   Cartan's umbrella   an ISOLATED LINE.  Every point of Oz satisfies
#       z(x^2+y^2) = x^3, yet no neighbourhood of a point of Oz other
#       than the origin meets the rest of the surface -- the handle of
#       the umbrella.  Gated by evaluating on Oz and by confirming the
#       canopy is the cone over an Agnesi cubic.
#   Cassini surface     its LEVEL CURVES ARE CASSINI OVALS.  The level
#       z is the oval with parameter b = z, so the section y = 0 splits
#       into the circle x^2+z^2 = a^2 and the conjugate hyperbola
#       x^2-z^2 = a^2.  Both are gated exactly.
#   Cassini of revolution   the BIFOCAL equation r r' = b^2 with foci at
#       (+-a, 0, 0).  Gated by measuring the two distances.
#   Titeica's surface   the affine sphere xyz = a^3: the Gauss curvature
#       at M is proportional to the fourth power of the distance from a
#       fixed centre to the tangent plane at M.  Gated by computing K
#       and d from the graph z = a^3/(xy) and confirming d^4/K = 27a^6
#       is genuinely constant.  (The source prints 26a^6, which does not
#       follow from the K and d it prints on the same line; 27 does, and
#       27 is what the surface has.)
#   Fresnel's wave surface   the FOUR CONICAL POINTS where the outer
#       shell meets the inner one -- the optic axes of birefringence.
#       The chapter prints their closed form
#       (+-c sqrt((b^2-a^2)/(c^2-a^2)), 0, +-a sqrt((c^2-b^2)/(c^2-a^2)))
#       for 0 < a < b < c, and the gate checks F and grad F vanish
#       there.
#   Moebius surface   a RULED CUBIC swept by a line that makes a half
#       twist per revolution -- the algebraic carrier of the Moebius
#       strip.  Gated by the chapter's parametrisation
#       ((a + u cos v/2) cos v, (a + u cos v/2) sin v, u sin v/2)
#       satisfying the cubic, by the printed quartic form equalling
#       y times the cubic, and by the self-intersection line
#       x = -a, y = z lying on it.
#   Sine surface   the sextic carrying the parametrisation
#       (a sin u, a sin v, a sin(u+v)), a union of ellipses three ways
#       with the symmetries of the cube.  Gated by the parametrisation
#       and by the chapter's two printed cartesian forms agreeing.
#
# References:
# - R. Ferreol, "Encyclopedie des formes mathematiques remarquables",
#   mathcurve.com -- the chapters "parapluie de Cartan", "surface de
#   Cassini", "surface de Titeica".  A converted copy of the whole
#   encyclopedia is in research/books/
#   mathcurve_encyclopedie_formes_mathematiques/.
# - H. Cartan and H. Whitney, 1957 -- the umbrella; cf. Whitney's own
#   umbrella x^2 = y^2 z, already in the Hauser block above.
# - G. D. Cassini, the ovals of 1680; the surface is the classical
#   three-dimensional generalisation of them.
# - G. Titeica, "Sur une nouvelle classe de surfaces", Rend. Circ. Mat.
#   Palermo 25 (1908) 180-187 -- the affine spheres of 1907.
# - A. Fresnel (1821) -- the wave surface; the chapter "Fresnel's wave
#   surface" prints the quartic and its four singular points.
# - A. Gray, "Modern Differential Geometry of Curves and Surfaces with
#   Mathematica", 2nd ed., CRC Press (1997) -- named the sine surface.
# - G. Darboux, "Sur une classe remarquable de courbes et de surfaces
#   algebriques", Annales scientifiques de l'ENS (1872) -- the cyclides;
#   the chapter "Cyclide" prints the general Darboux cyclide as
#   (x^2+y^2+z^2)^2 + (x^2+y^2+z^2)(ax+by+cz) + P_2(x,y,z) = 0.
# - H. Pottmann, L. Shi and M. Skopenkov, "Darboux cyclides and webs
#   from circles", Computer Aided Geometric Design 29 (2012) 77-97 --
#   the modern architectural-geometry account of the several families
#   of circles such a surface carries.


def _f_cartan(x, y, z, mu):
    # z(x^2+y^2) = x^3.  The cone over an Agnesi cubic, with the whole
    # of Oz in the zero set but isolated from the canopy.
    return z * (x * x + y * y) - x * x * x


def _f_cassini(x, y, z, mu):
    # ((x+a)^2+y^2)((x-a)^2+y^2) = z^4: the surface whose horizontal
    # sections are the Cassini ovals of parameter b = z.
    a = 1.0
    return (((x + a) ** 2 + y * y) * ((x - a) ** 2 + y * y) - z ** 4)


def _f_cassini_rev(x, y, z, mu):
    # (x^2+y^2+z^2+a^2)^2 = b^4 + 4a^2 x^2: a Cassini oval revolved
    # about its long axis.  b is taken in the window a < b < a sqrt2,
    # where the surface is a single peanut rather than two lobes.
    a, b = 1.0, 1.2
    return (x * x + y * y + z * z + a * a) ** 2 - b ** 4 - 4.0 * a * a * x * x


def _f_titeica(x, y, z, mu):
    # xyz = a^3, the cubic affine sphere.
    a = 1.0
    return x * y * z - a ** 3


# Three more from the encyclopedia.  A fourth chapter, the BISPHERICAL
# surfaces, is deliberately not here: it names a CLASS -- those whose
# leading terms are divisible by (x^2+y^2+z^2)^2 -- rather than a
# surface, and its quartic members are the Darboux cyclides, of which
# this project already builds the Dupin ones.
def _f_henrici(x, y, z, mu):
    # xyz = k (x + y + z - a)^3, Henrici's cubic of 1869.  A cubic
    # surface written as the coordinate planes against a plane cubed,
    # so its shape is governed by the single ratio k.
    a, k = 1.0, 0.10
    return x * y * z - k * (x + y + z - a) ** 3


def _f_cushion(x, y, z, mu):
    # Bouligand's pillow (1928), x^2 y^2 + a^4 = a^2(x^2 + y^2 + 2z^2).
    # The equivalent form a sqrt2 z = +- sqrt((a^2-x^2)(a^2-y^2)) shows
    # why it is a pillow: over the square |x|, |y| <= a the height is a
    # product of two arches, so it bulges in the middle and creases to
    # nothing along all four edges.
    a = 1.0
    return (x * x * y * y + a ** 4
            - a * a * (x * x + y * y + 2.0 * z * z))


def _f_cassini_3d(x, y, z, mu):
    # The Cassinian surface with n poles: the locus where the GEOMETRIC
    # MEAN of the distances to n points is constant, product MA_i = b^n.
    # The poles are put on a circle in the z = 0 plane, so mu turns a
    # peanut (n = 2) into a ring of lobes that fuse as b grows.
    n, b = 3, 1.15
    prod = 1.0
    for i in range(n):
        t = 2.0 * math.pi * i / n
        prod = prod * ((x - math.cos(t)) ** 2 + (y - math.sin(t)) ** 2
                       + z * z)
    return prod - b ** (2 * n)


def _f_fresnel(x, y, z, mu, axis_b=1.2, axis_c=1.5):
    # (x^2+y^2+z^2)(a^2 x^2 + b^2 y^2 + c^2 z^2)
    #   - (b^2+c^2) a^2 x^2 - (a^2+c^2) b^2 y^2 - (a^2+b^2) c^2 z^2
    #   + a^2 b^2 c^2 = 0,
    # the wave surface of the ellipsoid with semi-axes a < b < c
    # (a = 1 here): the locus of the section semi-axes of the ellipsoid
    # marked along each central plane's normal.  Two shells that meet
    # in four conical points -- the optic axes.
    a2 = 1.0
    b2 = float(axis_b) ** 2
    c2 = float(axis_c) ** 2
    r2 = x * x + y * y + z * z
    return (r2 * (a2 * x * x + b2 * y * y + c2 * z * z)
            - (b2 + c2) * a2 * x * x - (a2 + c2) * b2 * y * y
            - (a2 + b2) * c2 * z * z + a2 * b2 * c2)


def _f_mobius_surface(x, y, z, mu):
    # y^3 - 2zy^2 + (x^2+z^2-a^2) y - 2xz(x+a) = 0 with a = 1: the
    # ruled cubic swept by a line rotating at half the speed of the
    # plane carrying it.  The strip |u| <= b <= a of its ruling is a
    # Moebius band.
    a = 1.0
    return (y ** 3 - 2.0 * z * y * y + (x * x + z * z - a * a) * y
            - 2.0 * x * z * (x + a))


def _f_sine_surface(x, y, z, mu):
    # a^2 (x^2+y^2-z^2)^2 = 4 x^2 y^2 (a^2 - z^2) with a = 1: the
    # sextic swept by (a sin u, a sin v, a sin(u+v)).
    a2 = 1.0
    w = x * x + y * y - z * z
    return a2 * w * w - 4.0 * x * x * y * y * (a2 - z * z)


def _f_darboux_cyclide(x, y, z, mu, skew=0.9, lean=0.0, rise=0.0,
                       ring=1.0, tube=0.45):
    # The general Darboux cyclide, exactly as the Encyclopedia prints it:
    #
    #   (x^2+y^2+z^2)^2 + (x^2+y^2+z^2)(a x + b y + c z) + P_2(x,y,z) = 0
    #
    # -- the quartic anallagmatic surfaces: envelopes of a family of
    # spheres whose centres run on a quadric, with a fixed point of
    # constant power with respect to every sphere.  Darboux, 1872.
    #
    # WHY THE LEADING TERM MATTERS.  (x^2+y^2+z^2)^2 grows like |X|^4
    # while the cubic term grows like |X|^3, so F > 0 far from the
    # origin whatever (a, b, c) are: EVERY member of this family is
    # compact.  That is not a normalisation choice, it is the shape of
    # the equation, and it is why the clip radius below can be fixed.
    #
    # P_2 is taken diagonal, p x^2 + q y^2 + s z^2 + g, and its four
    # coefficients are derived from a ring rather than exposed raw --
    # seven independent sliders is not an instrument anyone can play.
    # The derivation is the point of the parameterisation, because it
    # gives the family a checkable member: with a = b = c = 0 the
    # surface is EXACTLY the torus of radii (R, r).  Expanding
    # (x^2+y^2+z^2+R^2-r^2)^2 = 4R^2(x^2+y^2) and writing K = R^2-r^2,
    #
    #   p = q = 2K - 4R^2,   s = 2K,   g = K^2,
    #
    # so the self-test can gate this function against the independently
    # written torus equation and catch a mistyped coefficient, which no
    # amount of looking at the mesh would do.  Turning the skew up bends
    # that torus into a cyclide that is no longer a surface of
    # revolution, which is the whole interest of the family.
    R = float(ring)
    r = float(tube)
    K = R * R - r * r
    p = q = 2.0 * K - 4.0 * R * R
    s = 2.0 * K
    g = K * K
    Q = x * x + y * y + z * z
    return (Q * Q + Q * (float(skew) * x + float(lean) * y
                         + float(rise) * z)
            + p * x * x + q * y * y + s * z * z + g)


_MATHCURVE = (
    ('CARTAN', "Cartan's Umbrella", 'BOX', 1.4, _f_cartan),
    ('HENRICI', "Henrici Cubic", 'BOX', 2.2, _f_henrici),
    ('CUSHION', "Bouligand's Pillow", 'BOX', 1.6, _f_cushion),
    ('CASSINI_3D', "Cassinian Surface (3 poles)", 'BOX', 2.0,
     _f_cassini_3d),
    ('CASSINI', "Cassini Surface", 'BOX', 1.7, _f_cassini),
    ('CASSINI_REV', "Cassini Surface of Revolution", 'BOX', 1.2,
     _f_cassini_rev),
    ('TITEICA', "Titeica Surface", 'BOX', 2.6, _f_titeica),
    ('FRESNEL', "Fresnel Wave Surface", 'BALL', 1.6, _f_fresnel),
    ('MOBIUS_SURFACE', "Moebius Surface", 'BOX', 1.6,
     _f_mobius_surface),
    ('SINE_SURFACE', "Sine Surface", 'BOX', 1.1, _f_sine_surface),
    ('DARBOUX_CYCLIDE', "Darboux Cyclide", 'BOX', 3.2,
     _f_darboux_cyclide),
)

for _key, _label, _shape, _clip, _fn in _MATHCURVE:
    PRESETS[_key] = (_label, _fn, _shape, _clip)


# ======================================================================
# MathWorld's gallery of named algebraic surfaces
# ======================================================================
# Ten surfaces from E. W. Weisstein's MathWorld "Algebraic Surfaces"
# enumeration, each transcribed verbatim from its page and each gated
# on whatever exact property that page prints:
#
#   Peano surface   z = (2x^2-y)(y-x^2), the classical counterexample:
#       restricted to EVERY line through the origin it has a strict
#       local maximum at 0, yet the origin is not a local maximum (the
#       surface is positive between the two parabolas).  Both halves of
#       that sentence are gated exactly.
#   Chair surface   (x^2+y^2+z^2-ak^2)^2 - b[(z-k)^2-2x^2][(z+k)^2-2y^2]
#       with the page's illustrated k = 5, a = 0.95, b = 0.8.  Gated on
#       its symmetry (x,y,z) -> (y,x,-z) and the two sign flips.
#   Crossed trough   z = x^2 y^2.  The page prints its Gaussian
#       curvature K = -12x^2y^2 / (1+4x^4y^2+4x^2y^4)^2, which the gate
#       re-derives from the graph's second fundamental form.
#   Handkerchief surface   z = x^3/3 + xy^2 + 2(x^2-y^2).  Gated the
#       same way against the page's printed K, and on its two
#       stationary points (0,0) and (-4,0).
#   Hunt's surface   4(x^2+y^2+z^2-13)^3 + 27(3x^2+y^2-4z^2-12)^2 = 0.
#       Gated on its three coordinate sign symmetries.
#   Kiss surface   x^2+y^2 = (1-z)z^4, the quintic of revolution next
#       to the ding-dong above.  NOTE a source inconsistency: the
#       page's parametrisation carries an extra 1/2 (it satisfies
#       x^2+y^2 = (1-v)v^4/2, not eq. (1)), so its printed fundamental
#       forms and curvatures describe that OTHER surface, and its
#       "implicit" K(x,y,z) additionally flips the sign of its own
#       K(v).  The implicit equation (1) is what ships; the gate uses
#       the corrected parametrisation (v^2 sqrt(1-v) cos u, ..., v).
#   Menn's surface   z = a x^4 + x^2 y - y^2 (a = 1 here) -- the page
#       prints the equation and nothing else checkable, so it is gated
#       only structurally (a graph always meshes).
#   Miter surface   4x^2(x^2+y^2+z^2) - y^2(1-y^2-z^2) = 0.  Gated on
#       its sign symmetries.
#   Nordstrand's weird surface   the quartic
#       25[x^3(y+z)+y^3(x+z)+z^3(x+y)] + 50(x^2y^2+x^2z^2+y^2z^2)
#       - 125(x^2yz+y^2xz+z^2xy) + 60xyz - 4(xy+xz+yz) = 0.  The page
#       prints the coordinates of all ELEVEN ordinary double points
#       ((2/5,0,0), (2/15,2/15,-2/15), the origin, ...), and the gate
#       checks F and grad F vanish at every one.
#   Tooth surface   x^4+y^4+z^4 = x^2+y^2+z^2, "the pillow/tooth
#       object" (Nordstrand 1997).  The page notes it is Goursat's
#       surface with (a,b,c) = (0,-1,0), and the gate checks it against
#       this module's own Goursat octahedral family -- two independent
#       transcriptions meeting.
#
# Absent, deliberately: the Burkhardt quartic (a quartic THREEFOLD in
# P^4 -- no 3-space model is printed, and choosing a hyperplane section
# would be invention), the desmic surface and the symmetroid (both
# pages define a CLASS and print no member's equation), and Cayley's
# ruled surface (the page body is empty).
#
# References:
# - E. W. Weisstein, "Peano Surface", "Chair", "Crossed Trough",
#   "Handkerchief Surface", "Hunt's Surface", "Kiss Surface", "Menn's
#   Surface", "Miter Surface", "Nordstrand's Weird Surface", "Tooth
#   Surface", MathWorld -- A Wolfram Web Resource,
#   mathworld.wolfram.com.
# - T. Nordstrand, "Weird Cube" and the tooth/pillow object, per the
#   MathWorld pages (Nordstrand 1997).
# - G. Peano's 1899 counterexample; cf. the MathWorld page's history
#   of the criterion it defeated.


def _f_norm_one(x, y, z, mu):
    # The unit sphere of the p-norm on R^3 (equal-exponent Lame /
    # superellipsoid family): |x|^p + |y|^p + |z|^p = 1.  p = 1 is the
    # octahedron, p = 2 the exact round sphere, p -> infinity the cube;
    # convex for p >= 1.  `mu` carries the exponent p.  Identities
    # gated in the self-test: the p = 2 member is the exact unit sphere
    # (|F| = 0 on it), and every member is invariant under the full
    # order-48 octahedral group (coordinate permutations and sign
    # flips) -- an exact symmetry of |x|^p + |y|^p + |z|^p.
    p = float(mu)
    return (np.abs(x) ** p + np.abs(y) ** p + np.abs(z) ** p) - 1.0


def _f_peano(x, y, z, mu):
    return z - (2.0 * x * x - y) * (y - x * x)


def _f_chair(x, y, z, mu):
    a, b, k = 0.95, 0.8, 5.0
    w = x * x + y * y + z * z - a * k * k
    return (w * w - b * (((z - k) ** 2 - 2.0 * x * x)
                         * ((z + k) ** 2 - 2.0 * y * y)))


def _f_crossed_trough(x, y, z, mu):
    return z - x * x * y * y


def _f_handkerchief(x, y, z, mu):
    return z - (x ** 3 / 3.0 + x * y * y + 2.0 * (x * x - y * y))


def _f_hunt(x, y, z, mu):
    w = x * x + y * y + z * z - 13.0
    q = 3.0 * x * x + y * y - 4.0 * z * z - 12.0
    return 4.0 * w ** 3 + 27.0 * q * q


def _f_kiss(x, y, z, mu):
    return x * x + y * y - (1.0 - z) * z ** 4


def _f_menn(x, y, z, mu):
    a = 1.0
    return z - (a * x ** 4 + x * x * y - y * y)


def _f_miter(x, y, z, mu):
    return (4.0 * x * x * (x * x + y * y + z * z)
            - y * y * (1.0 - y * y - z * z))


def _f_nordstrand_weird(x, y, z, mu):
    return (25.0 * (x ** 3 * (y + z) + y ** 3 * (x + z)
                    + z ** 3 * (x + y))
            + 50.0 * (x * x * y * y + x * x * z * z + y * y * z * z)
            - 125.0 * (x * x * y * z + y * y * x * z + z * z * x * y)
            + 60.0 * x * y * z
            - 4.0 * (x * y + x * z + y * z))


def _f_tooth(x, y, z, mu):
    return (x ** 4 + y ** 4 + z ** 4
            - (x * x + y * y + z * z))


# ----------------------------------------------------------------
# Batch of named classical/catalogue surfaces added with per-row
# POLYNOMIAL identities in `_selftest` -- each check tests something
# the equation claims (exact singular points, exact line containment,
# discriminant structure, symmetry), not merely that a mesher ran.
# ----------------------------------------------------------------

def _f_swallowtail(x, y, z, mu):
    # Discriminant of t^4 + x t^2 + y t + z: the swallowtail of
    # singularity theory (one of Thom's elementary catastrophes; Labs
    # Advent calendar No. 9 names it, the discriminant defines it).
    # Identity: for ANY (t0, x), the quartic with a double root at t0
    # has y = -4 t0^3 - 2 x t0, z = 3 t0^4 + x t0^2, and this
    # polynomial vanishes there EXACTLY.
    return (256.0 * z ** 3 - 128.0 * x * x * z * z
            + 144.0 * x * y * y * z - 27.0 * y ** 4
            + 16.0 * x ** 4 * z - 4.0 * x ** 3 * y * y)


def _f_cayley_ruled(x, y, z, mu):
    # Cayley's ruled cubic in its affine normal form z = x y - x^3/3
    # (MathWorld "Cayley surface"; the homogeneous-space cubic of
    # Eastwood-Ezhov).  Ruled: every x = c slice is a straight line.
    # Identity: invariant under the exact 1-parameter affine flow
    # T_a: (x, y, z) -> (x+a, y + a x + a^2/2, z + a y + a^2 x / 2
    # + a^3/6), which satisfies f(T_a p) = f(p) identically.
    return x * y - x ** 3 / 3.0 - z


def _f_schur_quartic(x, y, z, mu):
    # Schur's quartic x^4 - x y^3 = z^4 - z w^3 in the chart w = 1:
    # the surface attaining B. Segre's bound of 64 lines on a smooth
    # quartic (Segre 1943; Labs Advent calendar No. 24 shows it).
    # Identities: the real lines {x = z, y = 1} and {x = -z, y = -1}
    # lie on it exactly, and the REAL locus is smooth (grad never
    # vanishes on it) -- the point of the surface is the line count,
    # not singularities.
    return x ** 4 - x * y ** 3 - z ** 4 + z


def _f_desmic(x, y, z, mu):
    # A desmic quartic: member a Delta_1 + b Delta_2 with
    # Delta_1 = (x^2 - w^2)(y^2 - z^2), Delta_2 = (y^2 - w^2)(z^2 - x^2),
    # Delta_3 = (z^2 - w^2)(x^2 - y^2), which satisfy the desmic
    # identity Delta_1 + Delta_2 + Delta_3 = 0 (so any two span the
    # pencil).  THE SHIPPED MEMBER IS (a, b) = (1, 2), chart w = 1 --
    # a pencil member, not "the" desmic surface, and the record says
    # so.  Its 12 nodes are EXACT rational points: the 4 coordinate
    # points and the 8 points (1 : +-1 : +-1 : +-1), i.e. the vertices
    # of the three desmic tetrahedra; the self-test checks f and grad f
    # vanish at every one of them (affine ones directly, the rest in a
    # second chart).
    w = 1.0
    d1 = (x * x - w * w) * (y * y - z * z)
    d2 = (y * y - w * w) * (z * z - x * x)
    return d1 + 2.0 * d2


def _f_burkhardt_section(x, y, z, mu):
    # The Burkhardt quartic y0^4 - y0 (y1^3+y2^3+y3^3+y4^3)
    # + 3 y1 y2 y3 y4 = 0 lives in P^4 (45 nodes as a THREEFOLD;
    # MathWorld / Hunt 1996) -- a 3D picture is necessarily a SECTION,
    # so the member is pinned and named: the hyperplane
    # y0 = (y1+y2+y3+y4)/4, which contains ALL SEVEN of the
    # threefold's real rational nodes (the six (0 : e_i - e_j) points
    # and (1:1:1:1:1)); a node of the threefold lying in the section
    # hyperplane is automatically a singular point of the section
    # (grad F = 0 there).  Chart y4 = 1: four of the seven are affine,
    # at (1, 1, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1), and the
    # self-test checks f = grad f = 0 at each exactly, plus the S3
    # permutation symmetry of the chart.
    y4 = 1.0
    y0 = 0.25 * (x + y + z + y4)
    return (y0 ** 4 - y0 * (x ** 3 + y ** 3 + z ** 3 + y4 ** 3)
            + 3.0 * x * y * z * y4)


# van Straten's D_d-symmetric nodal series (Labs,
# algebraicsurface.net/octics/vstrconstr): replace the folding
# polynomial in Chmutov's construction by the regular d-gon polynomial
#     R_d(x, y) = prod_j (cos(2 pi j / d) x + sin(2 pi j / d) y - 1),
# and set  f = R_d + lambda_d * That_d(z),  with That_d the Chebyshev
# polynomial normalised to critical values {0, 1} and lambda_d MINUS
# the saddle critical value of R_d.  Then the affine nodes are exactly
#     (line-line crossings of R_d) x (That = 0 interior critica)
#   + (the d outer saddles of R_d) x (That = 1 interior critica),
# which reproduces the page's published counts: d = 7 -> 84, and
# d = 8 -> 120 affine + 4 at infinity (the even-d parallel edge pairs)
# = 124.  The self-test counts them numerically for d = 7 and 8 and
# requires exactly 84 and 120.
_VSTR_LAMBDA = {}


def _vstr_lambda(d):
    """-1 times the outer-saddle critical value of R_d, solved
    numerically once per d and cached."""
    d = int(d)
    if d in _VSTR_LAMBDA:
        return _VSTR_LAMBDA[d]
    # the d outer saddles sit ON the edge-normal rays theta = 2 pi j/d
    # (measured: d = 7 at r = 1.2361, d = 8 at r = 1.1547), and each
    # ray is a mirror line of R_d, so the saddle is a 1-D critical
    # point of R_d(r, 0) beyond the first crossing -- a plain 1-D
    # Newton in r
    r = 1.0 / math.cos(math.pi / d) + 0.05
    for _ in range(200):
        h = 1e-6
        g1 = (_vstr_R(d, r + h, 0.0) - _vstr_R(d, r - h, 0.0)) / (2 * h)
        g2 = (_vstr_R(d, r + h, 0.0) - 2.0 * _vstr_R(d, r, 0.0)
              + _vstr_R(d, r - h, 0.0)) / (h * h)
        if abs(g2) < 1e-30:
            break
        st = -g1 / g2
        st = max(-0.2, min(0.2, st))
        r += st
        if abs(st) < 1e-13:
            break
    _VSTR_LAMBDA[d] = -float(_vstr_R(d, r, 0.0))
    return _VSTR_LAMBDA[d]


def _vstr_R(d, x, y):
    v = 1.0
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        # follow the inputs' dtype: complex points must stay complex
        # (the singular-point solver probes the field off the reals)
        v = np.ones_like(np.asarray(x) * 1.0 + np.asarray(y) * 1.0)
    for j in range(int(d)):
        a = 2.0 * math.pi * j / d
        v = v * (math.cos(a) * x + math.sin(a) * y - 1.0)
    return v


def _vstr_That(d, z):
    """Chebyshev T_d normalised to critical values {0, 1}."""
    z = np.asarray(z) * 1.0        # float, or complex if z is
    t0, t1 = np.ones_like(z), z
    for _ in range(int(d) - 1):
        t0, t1 = t1, 2.0 * z * t1 - t0
    return 0.5 * (t1 + 1.0)


def _f_van_straten_d(x, y, z, mu, vd=7):
    return (_vstr_R(vd, x, y)
            + _vstr_lambda(vd) * _vstr_That(vd, z))


def _f_sextic9(x, y, z, mu):
    # Endrass-Persson-Stevens sextic with NINE ordinary triple points
    # (arXiv:math/0010163, Prop. 4.12 + the paper's own particular
    # example): the (c1, c2, c3) = (4, 4, 4) K3 normal form
    #     q1 q2 q3 + q^3 = 0
    # with the pinned member a_i = -1, b_i = 0:
    #     q1 = z^2 - y w,  q2 = x^2 - z w,  q3 = y^2 - x w,
    #     q  = -w^2 - w (x+y+z) - (xy + yz + zx),
    # chart w = 1.  Its nine triple points are the three cone vertices
    # (1:0:0:0), (0:1:0:0), (0:0:1:0) and the six points
    # (eta^{4i} : eta^{2i} : eta^i : 1), eta a primitive 7th root of
    # unity -- all off the real affine chart, like most of the Segre
    # quartic's 64 lines, so the real picture shows the smooth K3 body.
    # The self-test verifies F, grad F and the full Hessian vanish at
    # ALL NINE points in complex homogeneous arithmetic, with the
    # third-order term alive (multiplicity exactly three).
    q1 = z * z - y
    q2 = x * x - z
    q3 = y * y - x
    q = -1.0 - (x + y + z) - (x * y + y * z + z * x)
    return q1 * q2 * q3 + q ** 3


# ----------------------------------------------------------------
# Humbert's sextic (1896), from equation (9) of the paper itself
# ----------------------------------------------------------------
# G. Humbert, JMPA (5) 2 (1896) 263-293, display (9) p. 279 (the paper
# is on disk, converted, at research/papers/algebraic-surfaces/
# humbert-1896-...):
#     S6 = K(x) H(x)^2 - K(alpha) P(x)^2,
# with K a Kummer quartic, alpha the triple point O, P the FIRST polar
# of alpha (cubic) and H the THIRD polar (the polar plane, linear):
# P = (alpha.grad) K, 6H = (alpha.grad)^3 K.  S6 inherits K's sixteen
# nodes and has a triple point at alpha -- both gated below.  THE
# SHIPPED MEMBER: K = the module's own Kummer quartic at its mu, and
# alpha = (1:1:1:1), the point the Labs page names.
#
# The polars are evaluated by EXACT finite differences along alpha:
# K(x + t alpha) is a quartic polynomial in t, so the 5-point stencils
# for d/dt and d^3/dt^3 are exact up to roundoff (their error terms
# involve the vanishing 5th derivative) -- no symbolic algebra needed
# and no truncation error, with h = 1/2 to keep roundoff small.

def _kummer4(x, y, z, w, mu):
    mu2 = mu * mu
    lam = (3.0 * mu2 - 1.0) / (3.0 - mu2)
    pq = ((w - z - _SQRT2 * x) * (w - z + _SQRT2 * x)
          * (w + z + _SQRT2 * y) * (w + z - _SQRT2 * y))
    core = x * x + y * y + z * z - mu2 * w * w
    return core * core - lam * pq


def _f_humbert(x, y, z, mu):
    w = 1.0
    h = 0.5

    def Kt(t):
        return _kummer4(x + t, y + t, z + t, w + t, mu)
    k0 = Kt(0.0)
    kp1, km1, kp2, km2 = Kt(h), Kt(-h), Kt(2 * h), Kt(-2 * h)
    # exact for quartics: first and third t-derivatives at 0
    P = (-kp2 + 8.0 * kp1 - 8.0 * km1 + km2) / (12.0 * h)
    H = ((kp2 - 2.0 * kp1 + 2.0 * km1 - km2) / (2.0 * h ** 3)) / 6.0
    Ka = _kummer4(1.0, 1.0, 1.0, 1.0, mu)
    return k0 * H * H - Ka * P * P


# ----------------------------------------------------------------
# The Craighero-Gattazzo Enriques quintic (4 tacnodes)
# ----------------------------------------------------------------
# Craighero & Gattazzo, Rend. Sem. Mat. Univ. Padova 91 (1994),
# section 3 (on disk, converted): the pencil
#   F5 = lambda [X^2(Y+Z) + Y^2(X+Z) + Z^2(X+Y) + XYZ
#                + (XY+XZ+YZ) T + (X+Y) T^2] (XY+XZ+YZ)
#        + mu (Z-T)^2 (X+Y) T^2
# whose generic member has exactly four Dd-points (isolated tacnodes)
# and an Enriques surface as its non-singular model -- the open-access
# completion of Stagnaro's program, shipped for the
# stagnaro-enriques-quintic record with the pencil member named.
#
# A TYPO IN THE PAPER'S TEXT, found by testing its own claims: the
# text places the fourth Dd-point at P(1, 0, 0, 1), but the printed
# cubic does not even pass through that point (F3 = 1 there).  With
# P = (0, 0, 1, 1) every claim verifies at machine precision: the
# pencil is singular at all four points (1e-12), the cubic meets the
# cone Q = {XY+XZ+YZ = 0} tangentially there (grad F3 = (3,3,0,0)
# parallel to grad Q = (1,1,0,0)), and the Hessian at each point has
# rank EXACTLY 1 (ratio < 3e-9) -- the uniplanar Dd structure -- with
# the tacnodal plane at P equal to Q's tangent plane X + Y = 0.  So
# the display is right and the text's P is the misprint.  All of this
# is gated below.  SHIPPED MEMBER: (lambda : mu) = (1 : 1), chart
# T = 1 (P is the one affine Dd-point).

def _f_cg_quintic(x, y, z, mu):
    T = 1.0
    cub = (x * x * (y + z) + y * y * (x + z) + z * z * (x + y)
           + x * y * z + (x * y + x * z + y * z) * T
           + (x + y) * T * T)
    return (cub * (x * y + x * z + y * z)
            + (z - T) ** 2 * (x + y) * T * T)


# ----------------------------------------------------------------
# A ten-nodal quartic symmetroid, member pinned
# ----------------------------------------------------------------
# "The" symmetroid is a generic construction (det of a web of quadrics)
# rather than a surface, so a row must pin a member: THE SHIPPED ROW is
# det(x M0 + y M1 + z M2 + w M3) = 0 for the four INTEGER symmetric
# matrices below (chosen by search for a member with many real nodes;
# stated in the record).  Its nodes are the rank-2 points of the web;
# a generic symmetroid has ten, and THIS member shows SIX real ones
# (the other four are complex), each verified by the self-test as
# det = grad det = 0 with the matrix rank EXACTLY 2 there.
_SYM_MS = (
    ((4, 6, 3, 1), (6, 6, 4, -1), (3, 4, -4, 0), (1, -1, 0, -4)),
    ((2, 2, 1, 3), (2, 6, -3, 3), (1, -3, -6, 5), (3, 3, 5, -2)),
    ((4, 4, 0, 1), (4, -4, 1, 2), (0, 1, -2, 0), (1, 2, 0, -6)),
    ((0, 2, 3, -2), (2, 0, -2, 3), (3, -2, -4, -1), (-2, 3, -1, 2)),
)
_SYM_NODES = (
    (-5.018936992085, 3.869573231838, 5.458583668614),
    (-1.341139096499, 0.793714107937, 0.944716933740),
    (-0.232213878137, 0.260205952469, -0.116267502746),
    (0.093796165720, -1.040766587424, -0.952819472715),
    (2.848939064083, -0.388603638513, -1.554989770342),
    (7.566504884823, -2.899114150568, -5.747306983342),
)


def _f_symmetroid(x, y, z, mu):
    # dtype follows the inputs: complex points must stay complex (the
    # singular-point solver probes the field off the reals)
    dt = np.result_type(np.asarray(x), np.asarray(y), np.asarray(z), float)
    xs = np.asarray(x, dtype=dt)
    A0, A1, A2, A3 = (np.asarray(A, dtype=float) for A in _SYM_MS)
    if xs.shape:
        M = (np.multiply.outer(np.asarray(x, dt), A0)
             + np.multiply.outer(np.asarray(y, dt), A1)
             + np.multiply.outer(np.asarray(z, dt), A2)
             + np.multiply.outer(np.ones_like(xs), A3))
        return np.linalg.det(M)
    d = np.linalg.det(x * A0 + y * A1 + z * A2 + A3)
    return complex(d) if np.iscomplexobj(d) else float(d)


_MATHWORLD = (
    ('NORM_ONE', "p-Norm Unit Sphere (superellipsoid, p knob)", 'BOX',
     1.3, _f_norm_one),
    ('SEXTIC_9_TRIPLE',
     "Sextic with 9 Triple Points (EPS (4,4,4) member)", 'BALL', 2.4,
     _f_sextic9),
    ('HUMBERT', "Humbert Sextic (O = (1:1:1:1) member)", 'BALL', 2.4,
     _f_humbert),
    ('CG_QUINTIC',
     "Enriques Quintic, 4 Tacnodes (Craighero-Gattazzo (1:1) member)",
     'BALL', 3.5, _f_cg_quintic),
    ('SYMMETROID', "Quartic Symmetroid (pinned integer web)", 'BALL',
     3.5, _f_symmetroid),
    ('SWALLOWTAIL', "Swallowtail (quartic discriminant)", 'BOX', 2.2,
     _f_swallowtail),
    ('CAYLEY_RULED', "Cayley Ruled Cubic", 'BOX', 1.8, _f_cayley_ruled),
    ('SCHUR_QUARTIC', "Schur Quartic (64 lines)", 'BALL', 2.2,
     _f_schur_quartic),
    ('DESMIC', "Desmic Quartic (12 nodes, (1,2) member)", 'BALL', 2.6,
     _f_desmic),
    ('BURKHARDT_SECTION',
     "Burkhardt Quartic Section (y0 = sum/4 slice)", 'BALL', 3.0,
     _f_burkhardt_section),
    ('PEANO', "Peano Surface", 'BOX', 1.3, _f_peano),
    ('CHAIR', "Chair Surface", 'BALL', 8.0, _f_chair),
    ('CROSSED_TROUGH', "Crossed Trough", 'BOX', 1.3, _f_crossed_trough),
    ('HANDKERCHIEF', "Handkerchief Surface", 'BOX', 2.0,
     _f_handkerchief),
    ('HUNT', "Hunt's Surface", 'BALL', 4.2, _f_hunt),
    ('KISS', "Kiss Surface", 'BOX', 1.2, _f_kiss),
    ('MENN', "Menn's Surface", 'BOX', 1.4, _f_menn),
    ('MITER', "Miter Surface", 'BOX', 1.1, _f_miter),
    ('NORDSTRAND_WEIRD', "Nordstrand's Weird Surface", 'BOX', 0.75,
     _f_nordstrand_weird),
    ('TOOTH', "Tooth Surface", 'BOX', 1.4, _f_tooth),
)

PRESETS['VAN_STRATEN_D'] = (
    "Van Straten D_d Nodal Series", _f_van_straten_d, 'BOX', 1.6)

for _key, _label, _shape, _clip, _fn in _MATHWORLD:
    PRESETS[_key] = (_label, _fn, _shape, _clip)


# ======================================================================
# Goursat's surfaces: a Platonic symmetry group, at each degree
# ======================================================================
# These arrived as an operator of their own and were folded in here,
# because they are the same kind of object as everything above -- the
# zero set of one polynomial, meshed by the same marching tetrahedra,
# clipped and rimmed by the same controls -- and because keeping them
# apart HID three duplicates.  Goursat's tetrahedral cubic at k = 4,
# rescaled by 4a, is exactly the Cayley preset above; his k' = 0 member
# is exactly the Titeica one; and his dodecahedral (0, 5/4, -5/2, 5/4)
# is Barth's sextic in a different frame.  In one catalogue those read
# as the same surface reached two ways, which is true and is the
# interesting part; across two operators they just looked like padding.
#
# They differ from every other row here in ONE way: they are FAMILIES,
# continuous in their coefficients, so the interest is partly in
# dragging them.  That is what `PRESET_PARAMS` below is for.
#
# The mathematics, the coefficient tables and the gates stay in
# `math_art/surfaces/goursat.py`.


def _goursat():
    try:
        from . import goursat as g
    except ImportError:                  # flat import outside the package
        import goursat as g
    return g


def _goursat_field(family, defaults):
    """A field for one Goursat row, with its coefficients LIVE.

    The row's own tuple is the default; the operator may override any of
    them.  Written as a closure per row rather than a branch in
    `build_algebraic` so that a Goursat preset is an ordinary row of
    `PRESETS` and nothing downstream has to know it is special.
    """
    n = len(defaults)

    def field(x, y, z, mu, k0=None, k1=None, k2=None, k3=None, size=1.0):
        ks = (k0, k1, k2, k3)
        co = tuple(defaults[i] if ks[i] is None else float(ks[i])
                   for i in range(n))
        return _goursat().FAMILY_FIELD[family](x, y, z, co, float(size))

    return field


#: Goursat family key -> (algebraic family key, label)
_GOURSAT_FAMILY = {
    'OCT4': ('GOURSAT_OCT', "Goursat (Octahedral)"),
    'TET3': ('GOURSAT_TET', "Goursat (Tetrahedral)"),
    'TET4': ('GOURSAT_TET', "Goursat (Tetrahedral)"),
    'DODEC6': ('GOURSAT_DODEC', "Goursat (Dodecahedral)"),
}

#: what each Goursat family calls its coefficients, in order
GOURSAT_COEFF_NAMES = {
    'OCT4': ("k", "k'", "k''"),
    'TET3': ("k", "k'"),
    'TET4': (),
    'DODEC6': ("k", "k'", "k''", "k'''"),
}

GOURSAT_PRESETS = {}


def _load_goursat():
    """Fold every Goursat row into PRESETS.  Done in a function so the
    import stays lazy and this module still loads if the engine is
    absent (the flat-import fallbacks elsewhere rely on that)."""
    g = _goursat()
    rows = {}
    for key in g.PRESET_ORDER:
        label, fam, co, clip, desc = g.PRESETS[key]
        afam, _flabel = _GOURSAT_FAMILY[fam]
        PRESETS[key] = (label, _goursat_field(fam, co), 'BALL', clip)
        SURFACE_FAMILY[key] = afam
        rows[key] = (fam, co, desc)
    return rows


# Which family each preset belongs to.  The operator turns this into a
# Family dropdown that filters the Surface list: an 80-entry flat enum
# is unusable, and the families are how the sources group them anyway.
FAMILIES = (
    ('CLASSICAL', "Classical"),
    ('HAUSER', "Hauser Gallery"),
    ('RECORD', "Record Nodal Surfaces"),
    ('OCTIC', "Many-Nodal Octics"),
    ('NAMED', "Named Implicit Surfaces"),
    ('MATHCURVE', "Encyclopedia Surfaces"),
    ('MATHWORLD', "MathWorld Gallery"),
    ('GOURSAT_OCT', "Goursat (Octahedral)"),
    ('GOURSAT_TET', "Goursat (Tetrahedral)"),
    ('GOURSAT_DODEC', "Goursat (Dodecahedral)"),
)

# Sampling resolution each family wants by default.
#
# 120 throughout.  It was 80 in general and 120 only for the record nodal
# surfaces, on the grounds that those are degree 7 to 10 with hundreds of
# double points packed into a small region and turn to mush at 80.  That
# reasoning was sound but too narrow: the Hauser gallery is full of
# surfaces with cusps, self-intersections and thin sheets that 80 also
# blurs, and a surface whose whole interest is a singularity is the rule
# in this table rather than the exception.  Per-family overrides stay
# available for anything that later turns out to want more.
FAMILY_RESOLUTION_DEFAULT = 120
FAMILY_RESOLUTION = {}


SURFACE_FAMILY = {k: 'CLASSICAL' for k in
                  ('CLEBSCH', 'CAYLEY', 'KUMMER', 'BARTH', 'TOGLIATTI',
                   'HEART', 'DINGDONG', 'CHMUTOV', 'TANGLE', 'MONKEY')}
SURFACE_FAMILY.update({k: 'HAUSER' for (k, _l, _e, _s, _c, _f) in _HAUSER})
SURFACE_FAMILY.update({k: 'RECORD' for (k, _l, _s, _c, _f) in _RECORD})
SURFACE_FAMILY.update({k: 'OCTIC' for (k, _l, _s, _c, _f) in _OCTIC})
SURFACE_FAMILY.update({k: 'NAMED' for (k, _l, _g, _s, _c, _f) in _NAMED})
SURFACE_FAMILY.update({k: 'MATHCURVE' for (k, _l, _s, _c, _f)
                       in _MATHCURVE})
SURFACE_FAMILY.update({k: 'MATHWORLD' for (k, _l, _s, _c, _f)
                       in _MATHWORLD})
SURFACE_FAMILY['VAN_STRATEN_D'] = 'OCTIC'
# the cuspidal records sit with the nodal ones; Hyde's classical
# screw envelope sits with the other 19th/early-20th-century surfaces
SURFACE_FAMILY.update({'LABS_30_CUSPS': 'RECORD',
                       'LABS_132_A5': 'RECORD',
                       'HYDE': 'CLASSICAL'})

GOURSAT_PRESETS.update(_load_goursat())


# ======================================================================
# per-preset parameters
# ======================================================================
# Almost every preset here is a fixed zero set and takes nothing.  A few
# are families with live parameters, and each declares what it takes
# rather than the operator carrying a hard-coded branch per such preset.
#
# That is not new machinery for Goursat's sake -- it RETIRES the two
# branches that were already there, the Kummer quartic's node-sharpness
# and the monkey saddle's fold count, which the operator drew and passed
# by name.  The operator now draws exactly what a row declares and
# forwards it, so the next parameterised surface costs a table row.
#
# Row: (attribute, label, kind, default, lo, hi, description)
PRESET_PARAMS = {
    'NORM_ONE': (
        ('mu', "Exponent p", 'FLOAT', 4.0, 0.4, 12.0,
         "Exponent of the p-norm |x|^p + |y|^p + |z|^p = 1: p = 1 "
         "octahedron, p = 2 sphere, large p approaches the cube, "
         "p < 1 the concave astroid-like star"),),
    'VAN_STRATEN_D': (
        ('vd', "Degree d", 'INT', 7, 5, 9,
         "Degree of van Straten's D_d-symmetric nodal surface: the "
         "regular d-gon polynomial plus a scaled Chebyshev in z.  "
         "d = 7 has 84 affine nodes, d = 8 has 120 (plus 4 at "
         "infinity, giving the published 124)"),),
    'KUMMER': (
        ('mu', "Node Sharpness", 'FLOAT', 1.3, 1.05, 2.0,
         "Kummer quartic parameter; it moves the sixteen nodes"),),
    'MONKEY': (
        ('fold', "Folds", 'INT', 3, 2, 8,
         "Saddle fold count: 2 is the ordinary saddle, 3 the monkey "
         "saddle, higher the n-fold saddles"),),
    'ENDRASS_FAMILY': (
        ('a', "Coefficient a", 'FLOAT', _ENDRASS_PARAMS_168[0],
         -6.0, 6.0,
         "Weight of the (x^2+y^2)^2 term of the doubled quartic; the "
         "defaults are Endrass's 168-node values, and moving any "
         "coefficient walks the family of generically 112-nodal "
         "octics"),
        ('b', "Coefficient b", 'FLOAT', _ENDRASS_PARAMS_168[1],
         -6.0, 6.0,
         "Weight of the z^2 (x^2+y^2) term; a generic value gives a "
         "128-nodal octic"),
        ('c', "Coefficient c", 'FLOAT', _ENDRASS_PARAMS_168[2],
         -6.0, 6.0,
         "Constant weight of the x^2+y^2 term; a generic value gives "
         "a 120-nodal octic"),
        ('d', "Coefficient d", 'FLOAT', _ENDRASS_PARAMS_168[3],
         -8.0, 8.0,
         "Weight of the z^2 term; a generic value gives a 136-nodal "
         "octic"),
        ('e', "Coefficient e", 'FLOAT', _ENDRASS_PARAMS_168[4],
         -8.0, 8.0,
         "Constant term of the doubled quartic"),),
    'SEPTIC_TRIPLE': (
        ('ratio', "Family Ratio", 'FLOAT', 2.0, 1.1, 6.0,
         "The pencil parameter nu with mu = 1; the sixteen triple "
         "points sit at the vertices of the coordinate tetrahedron "
         "and the S4 orbit of (-nu : 1 : nu : nu), so the ratio "
         "spreads that orbit"),),
    'DARBOUX_CYCLIDE': (
        ('skew', "Skew", 'FLOAT', 0.9, -1.2, 1.2,
         "Coefficient of x in the cubic term. At zero the surface is "
         "exactly a torus; turning it up pushes one side of the ring "
         "out and pulls the other in, which is what stops a cyclide "
         "being a surface of revolution"),
        ('lean', "Lean", 'FLOAT', 0.0, -1.2, 1.2,
         "Coefficient of y in the cubic term; the same bend across the "
         "ring instead of along it"),
        ('rise', "Rise", 'FLOAT', 0.0, -1.2, 1.2,
         "Coefficient of z in the cubic term; bends the ring out of "
         "its own plane"),
        ('ring', "Ring Radius", 'FLOAT', 1.0, 0.4, 1.2,
         "Radius of the circle the tube is carried around"),
        ('tube', "Tube Radius", 'FLOAT', 0.45, 0.05, 0.7,
         "Radius of the tube. Above the ring radius the hole closes "
         "and the ring cyclide becomes a spindle"),),
    'HYDE': (
        ('a', "First Pitch", 'FLOAT', -1.0, -4.0, 4.0,
         "Pitch of the first principal screw. The surface is the "
         "envelope of the axes of every screw reciprocal to the three "
         "principal screws, so the pitches steer the whole shape"),
        ('b', "Middle Pitch", 'FLOAT', 0.5, -4.0, 4.0,
         "Pitch of the second principal screw; the two real pinch "
         "points sit on the axis of the middle pitch"),
        ('c', "Third Pitch", 'FLOAT', 2.0, -4.0, 4.0,
         "Pitch of the third principal screw; spreading the pitches "
         "apart spreads the cuspidal edge"),),
    'FRESNEL': (
        ('axis_b', "Middle Semi-axis", 'FLOAT', 1.2, 1.02, 1.48,
         "Middle semi-axis b of the generating ellipsoid (a = 1 is "
         "fixed); with the long semi-axis it steers the four conical "
         "points where the two shells meet"),
        ('axis_c', "Long Semi-axis", 'FLOAT', 1.5, 1.5, 3.0,
         "Long semi-axis c of the generating ellipsoid; further from "
         "the middle semi-axis the shells separate more strongly"),),
}

_GOURSAT_LIMITS = ((-40.0, 40.0), (-40.0, 40.0),
                   (-100.0, 100.0), (-200.0, 200.0))

for _k, (_fam, _co, _desc) in GOURSAT_PRESETS.items():
    _rows = []
    for _i, _nm in enumerate(GOURSAT_COEFF_NAMES[_fam]):
        _lo, _hi = _GOURSAT_LIMITS[_i]
        _rows.append(('k%d' % _i, _nm, 'FLOAT', float(_co[_i]), _lo, _hi,
                      "Coefficient %s of the family; the surface is "
                      "continuous in it, so dragging it walks the "
                      "family through its transitions" % _nm))
    _rows.append(
        ('size', "Size", 'FLOAT', 1.0, 0.05, 10.0,
         "The length a the coefficients are measured against. It "
         "rescales the surface inside the clip ball rather than the "
         "finished object, so it changes how much is shown"))
    PRESET_PARAMS[_k] = tuple(_rows)


def preset_params(kind):
    """The parameter rows a preset declares, or ()."""
    return PRESET_PARAMS.get(kind, ())


def boundary_loops(verts, tris, smooth=2):
    """Ordered polylines along the open edge -- see math_art/rim_curve.

    Kept as a name here because this module's `_selftest` gates on it
    and several callers import it from the engine, but the
    implementation is shared with every other generator that offers a
    rim so the behaviour cannot drift between them.
    """
    try:
        from .. import rim_curve
    except ImportError:
        import rim_curve
    return rim_curve.boundary_loops(verts, tris, smooth=smooth)


def _adaptive():
    """The sibling adaptive extractor.  Relative import when installed
    as part of the Math Art package, flat when this file runs
    standalone next to it (the same shape as _goursat above)."""
    try:
        from . import adaptive_iso
    except ImportError:                  # flat import outside the package
        import adaptive_iso
    return adaptive_iso


def _singular():
    """The sibling singular-point engine (same import shape as above)."""
    try:
        from . import singular_points
    except ImportError:                  # flat import outside the package
        import singular_points
    return singular_points


def _curves():
    """The sibling singular-curve tracer."""
    try:
        from . import singular_curves
    except ImportError:                  # flat import outside the package
        import singular_curves
    return singular_curves


def _field_of(kind, mu=1.3, fold=3, **params):
    """The preset's implicit function as a closure f(X, Y, Z)."""
    fn = PRESETS[kind][1]
    if kind == 'MONKEY':
        n = max(2, int(round(params.get('fold', fold))))
        return lambda X, Y, Z: fn(X, Y, Z, mu, n)
    if params:
        return lambda X, Y, Z: fn(X, Y, Z, mu, **params)
    return lambda X, Y, Z: fn(X, Y, Z, mu)


def _clip_of(kind, clip=0.0, **params):
    """(shape, radius) of the region a preset is shown in.  A row that
    declares a `size` measures its clip radius in units of it, so the
    window follows the surface instead of cropping it."""
    _label, _fn, shape, clip_default = PRESETS[kind]
    r = clip if clip > 0.0 else clip_default
    return shape, r * float(params.get('size', 1.0))


# Thin-layer remesh factor for the extractor (adaptive_iso.contour's
# `thin`).  Two sheets closer together than a fine cell -- as around the
# flat nodes of van Straten's octics, where the gap stays under a third
# of a cell for half a unit around each node -- give no sign change to
# sample, so without it whole patches between the nodes go missing.
# 4 resolves gaps down to a quarter of a fine cell; 8 halves that again
# at about three times the triangles in the remeshed patches.
THIN_REMESH = 4


@_geom_cache.memoise(version=6)
def _raw_algebraic(kind, res, mu, clip, fold, refine, thin_layers=False,
                   **params):
    """The clipped level set in the preset's own coordinates.
    `thin_layers` runs the extractor's thin-layer pass (THIN_REMESH);
    off, meshing is faster but misses sheets closer than a cell."""
    shape, r = _clip_of(kind, clip, **params)
    field = _field_of(kind, mu, fold, **params)
    verts, tris = _adaptive().contour(
        field, (-r, -r, -r), (r, r, r), (res, res, res),
        depth=max(0, int(refine)),
        thin=THIN_REMESH if thin_layers else 0)
    if shape == 'BALL' and len(tris):
        verts, tris = _singular().clip_to_ball(verts, tris, r, field)
    return verts, tris


def _fit_cube(verts):
    """Centre on the origin and fit within a 2 m cube: (verts, centre,
    factor), so other geometry can be carried along the same way."""
    if not len(verts):
        return verts, np.zeros(3), 1.0
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ext = float((hi - lo).max())
    f = 2.0 / ext if ext > 1e-9 else 1.0
    c = 0.5 * (lo + hi)
    return (verts - c) * f, c, f


def build_algebraic(kind, res, mu=1.3, clip=0.0, scale=1.0, fold=3,
                    refine=1, thin_layers=False, with_normals=False,
                    **params):
    """Mesh the zero level set of a preset. Returns (verts, tris).

    `res` is the BASE sample grid, deciding what gets FOUND; `refine`
    doublings of the cells near the level set (adaptive_iso.contour)
    then decide how finely it is meshed, at a cost proportional to
    surface area rather than volume, and every vertex is pinned onto
    F = 0 by a bracketed root solve along its lattice edge.  `refine=0`
    still differs from the pre-adaptive extractor in that one way -- exact
    vertices instead of linear interpolation.

    The extractor simply leaves the level set open where it crosses
    the sample box, which for the BOX presets is exactly the wanted
    clip. BALL presets sample the bounding cube of the ball and are then
    cut EXACTLY at the sphere: triangles crossing it are split and every
    rim vertex is solved onto F = 0 and |x| = r together, so the rim is
    the true intersection curve, as in Bertini_real's sphere curve
    (an earlier centroid cull left a sawtooth of whole triangles).
    `fold` is the monkey-saddle fold count n (MONKEY preset only).
    `thin_layers` also meshes sheets closer together than a cell (see
    adaptive_iso's thin pass), at some cost in speed.  With
    `with_normals` a third array is returned: `surface_normals`."""
    verts, tris = _raw_algebraic(kind, res, mu, clip, fold, refine,
                                 bool(thin_layers), **params)
    N = (surface_normals(_field_of(kind, mu, fold, **params), verts)
         if with_normals else None)
    verts, _c, _f = _fit_cube(verts)
    if with_normals:
        return verts * scale, tris, N
    return verts * scale, tris


def surface_normals(field, V):
    """Unit normals of the level set at mesh vertices V (preset frame):
    the direction of grad F, which the extractor's triangle winding
    follows, so they agree with the faces.  Exact rather than averaged
    from the triangles: at a node every face meeting the apex averages
    two nappes of a cone into nonsense that smears across the fan, and
    near a node the triangles are slivers whose normals scatter.  A
    vertex where the gradient vanishes (a node's apex, where there is
    no one normal) gets the zero vector, meaning "use the face's".
    Uniform scaling and translation (the fit to the 2 m cube) leave the
    directions unchanged."""
    V = np.asarray(V, float).reshape(-1, 3)
    if not len(V):
        return np.zeros((0, 3))
    h = 1e-6 * max(1.0, float(np.abs(V).max()))
    E = np.eye(3)
    G = np.empty_like(V)
    with np.errstate(all='ignore'):
        for a in range(3):
            fp = np.asarray(field(*(V + h * E[a]).T), float)
            fm = np.asarray(field(*(V - h * E[a]).T), float)
            G[:, a] = (fp - fm) / (2.0 * h)
        n = np.linalg.norm(G, axis=1)
        ok = np.isfinite(n) & (n > 0.0)
        if ok.any():
            ok &= n > 1e-9 * float(np.median(n[ok]))
        N = np.zeros_like(V)
        N[ok] = G[ok] / n[ok, None]
    return N


# Singular-point type codes, as stored by `singular_analysis`.
SINGULAR_TYPES = ('node', 'isolated', 'cusp', 'degenerate')

# Path budget for the singular-point solve: degree <= 11.  The decic
# (729 paths) takes a few seconds; degree 12 would take most of a minute.
ANALYSIS_MAX_PATHS = 1000


# ----------------------------------------------------------------------
# Baked analyses.  The solve depends only on the preset's equation and
# clip region, not on the mesh, so the results for every preset at its
# operator defaults are computed once by tools/bake_singular_points.py
# and shipped in data/singular_points.npz.  They are looked up by a
# FINGERPRINT of the field -- its values at fixed sample points, plus
# the clip region -- not by the arguments.  That has two effects:
#   * a float the operator rounded to 32 bits still finds its entry,
#     because the bake used the same rounded value;
#   * an edited equation no longer matches, so it is solved live, and
#     the self-test names the stale preset instead of serving old nodes.
# The table is also stamped with a fingerprint of the SOLVER's source.
# A changed solver does not stop entries matching -- they are still
# served -- but the self-test reports every entry stale until the
# table is re-baked, so a solver fix cannot ship with old answers.
# ----------------------------------------------------------------------

_BAKED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'data', 'singular_points.npz')
_baked = None
_baked_solver = ''


def solver_fingerprint():
    """Digest of the code that produces an analysis: singular_points.py,
    singular_curves.py and the _solve_singular / _solve_curves drivers
    (line endings normalised, so a checkout's CRLF conversion does not
    count as a change)."""
    import inspect
    src = b''
    for mod in (_singular(), _curves()):
        with open(mod.__file__, 'rb') as fh:
            src += fh.read()
    src += inspect.getsource(_solve_singular).encode('utf-8')
    src += inspect.getsource(_solve_curves).encode('utf-8')
    return hashlib.sha1(src.replace(b'\r\n', b'\n')).hexdigest()[:20]


def field_fingerprint(kind, mu=1.3, fold=3, **params):
    """A short stable digest of a preset's field and clip region."""
    field = _field_of(kind, mu, fold, **params)
    shape, r = _clip_of(kind, 0.0, **params)
    S = np.random.default_rng(20261212).uniform(-1.0, 1.0, (24, 3))
    S = S * (r if np.isfinite(r) else 1.0)
    with np.errstate(all='ignore'):
        v = np.asarray(field(S[:, 0], S[:, 1], S[:, 2]), float).ravel()
    text = '%s|%s|%.9g|%s' % (kind, shape, r,
                              ','.join('%.9g' % x for x in v))
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:20]


def operator_defaults(kind):
    """(mu, fold, params) as the operator passes them for a freshly
    chosen preset: declared defaults, floats rounded to 32 bits the way
    a Blender FloatProperty stores them."""
    mu, fold, params = 1.3, 3, {}
    for attr, _l, ptype, default, _lo, _hi, _d in preset_params(kind):
        val = int(default) if ptype == 'INT' \
            else float(np.float32(default))
        if attr == 'mu':
            mu = val
        elif attr == 'fold':
            fold = val
        else:
            params[attr] = val
    return float(np.float32(mu)), int(fold), params


def baked_analyses():
    """{fingerprint: (kind, points, codes, curve points, info, lines)}.
    `lines` is the traced singular curves as packed by `_solve_curves`,
    or None for a table baked before curves were traced."""
    global _baked, _baked_solver
    if _baked is None:
        _baked, _baked_solver = {}, ''
        try:
            with np.load(_BAKED_FILE, allow_pickle=False) as z:
                if 'solver' in z.files:
                    _baked_solver = str(z['solver'])
                po, co = z['p_off'], z['c_off']
                lo = z['l_off'] if 'l_off' in z.files else None
                for i, fp in enumerate(z['fp']):
                    _baked[str(fp)] = (
                        str(z['kind'][i]),
                        z['points'][po[i]:po[i + 1]].copy(),
                        z['codes'][po[i]:po[i + 1]].copy(),
                        z['curves'][co[i]:co[i + 1]].copy(),
                        z['info'][i].copy(),
                        None if lo is None
                        else z['lines'][lo[i]:lo[i + 1]].copy())
        except (OSError, KeyError, ValueError):
            pass                        # no bake: everything is live
    return _baked


def write_baked(entries, path=None):
    """Write [(kind, fingerprint, analysis tuple)] as the baked table.
    The analysis is (points, codes, curve points, info) plus, optionally,
    the traced lines from `_solve_curves`."""
    path = path or _BAKED_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pts, cds, crv, info, lns = [], [], [], [], []
    p_off, c_off, l_off = [0], [0], [0]
    for _k, _fp, res in entries:
        P, C, Q, I = res[:4]
        L = res[4] if len(res) > 4 and res[4] is not None \
            else np.zeros((0, 4))
        pts.append(np.asarray(P, float).reshape(-1, 3))
        cds.append(np.asarray(C, np.int64))
        crv.append(np.asarray(Q, float).reshape(-1, 3))
        info.append(np.asarray(I, np.int64))
        lns.append(np.asarray(L, float).reshape(-1, 4))
        p_off.append(p_off[-1] + len(pts[-1]))
        c_off.append(c_off[-1] + len(crv[-1]))
        l_off.append(l_off[-1] + len(lns[-1]))
    with open(path, 'wb') as fh:
        np.savez_compressed(
            fh, kind=np.array([e[0] for e in entries]),
            fp=np.array([e[1] for e in entries]),
            points=np.concatenate(pts) if pts else np.zeros((0, 3)),
            codes=np.concatenate(cds) if cds else np.zeros(0, np.int64),
            curves=np.concatenate(crv) if crv else np.zeros((0, 3)),
            info=np.array(info, np.int64).reshape(-1, 4),
            p_off=np.array(p_off, np.int64),
            c_off=np.array(c_off, np.int64),
            lines=np.concatenate(lns) if lns else np.zeros((0, 4)),
            l_off=np.array(l_off, np.int64),
            solver=np.array(solver_fingerprint()))
    global _baked
    _baked = None


def stale_baked():
    """Polynomial presets the solver can handle whose baked entry is
    missing or no longer matches the field: ([missing], [stale]).
    Every entry is stale when the table was baked by another version
    of the solver."""
    sp_mod = _singular()
    have = {v[0]: fp for fp, v in baked_analyses().items()}
    if _baked_solver != solver_fingerprint():
        have = {k: None for k in have}
    missing, stale = [], []
    for kind in PRESETS:
        mu, fold, params = operator_defaults(kind)
        deg = sp_mod.poly_degree(_field_of(kind, mu, fold, **params))
        if not deg or (deg - 1) ** 3 > sp_mod.MAX_PATHS:
            continue
        if kind not in have:
            missing.append(kind)
        elif have[kind] != field_fingerprint(kind, mu, fold, **params):
            stale.append(kind)
    return missing, stale


@_geom_cache.memoise(version=2)
def singular_analysis(kind, mu=1.3, fold=3, **params):
    """Real singular points of a preset, in its own coordinates.

    Returns (points (K,3), type codes (K,) indexing SINGULAR_TYPES,
    points on singular CURVES (C,3), info) with info = [degree, paths,
    stalled paths near the region, supported (0/1)].  Unsupported
    presets -- not polynomial, or too many paths -- report supported 0
    and no points.  Independent of resolution, so one solve serves
    every mesh of the same surface.  Served from the baked table when
    the field matches an entry there; solved live otherwise."""
    hit = baked_analyses().get(field_fingerprint(kind, mu, fold,
                                                 **params))
    if hit is not None:
        return hit[1:5]
    return _solve_singular(kind, mu, fold, ANALYSIS_MAX_PATHS, **params)


def singular_lines(kind, mu=1.3, fold=3, **params):
    """The traced real singular curves of a preset, from the baked table:
    an (N,4) array of rows (x, y, z, naked), one polyline after another
    with a row of NaN between them -- or None when the table has none
    for this field (tracing is a bake-time job; it takes too long to run
    inside Blender)."""
    hit = baked_analyses().get(field_fingerprint(kind, mu, fold,
                                                 **params))
    return None if hit is None else hit[5]


def _solve_curves(kind, mu, fold, **params):
    """Trace a preset's real singular curves (surfaces.singular_curves)
    in its default clip region, packed as `singular_lines` returns."""
    field = _field_of(kind, mu, fold, **params)
    deg = _singular().poly_degree(field)
    if not deg:
        return np.zeros((0, 4))
    shape, r = _clip_of(kind, 0.0, **params)
    rows = []
    for poly, naked in _curves().real_singular_curves(field, deg, shape,
                                                      r, slices=12):
        if rows:
            rows.append(np.full((1, 4), np.nan))
        rows.append(np.column_stack([poly, naked.astype(float)]))
    return np.vstack(rows) if rows else np.zeros((0, 4))


def _unpack_lines(L):
    """Packed rows -> list of ((K,3) points, (K,) naked flags)."""
    L = np.asarray(L, float).reshape(-1, 4)
    out, cur = [], []
    for row in L:
        if np.isnan(row[0]):
            if cur:
                out.append(np.array(cur))
            cur = []
        else:
            cur.append(row)
    if cur:
        out.append(np.array(cur))
    return [(a[:, :3], a[:, 3] > 0.5) for a in out]


def _naked_runs(L, shape, r):
    """The naked stretches of the traced curves inside the clip region,
    as polylines: what the mesh cannot show and must be drawn."""
    if shape == 'BALL':
        inside = lambda X: np.linalg.norm(X, axis=-1) <= r
    else:
        inside = lambda X: np.abs(X).max(axis=-1) <= r
    runs = []
    for P, naked in _unpack_lines(L):
        keep = naked & inside(P)
        i = 0
        while i < len(P):
            if not keep[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(P) and keep[j + 1]:
                j += 1
            seg = [P[k] for k in range(i, j + 1)]
            # extend each end to the clip boundary where it leaves there
            for end, nxt in ((i, i - 1), (j, j + 1)):
                if 0 <= nxt < len(P) and naked[nxt] and not inside(P[nxt]):
                    a, b = P[end], P[nxt]
                    lo, hi = 0.0, 1.0
                    for _ in range(40):
                        m = 0.5 * (lo + hi)
                        if inside(a + m * (b - a)):
                            lo = m
                        else:
                            hi = m
                    q = a + lo * (b - a)
                    if end == i:
                        seg.insert(0, q)
                    else:
                        seg.append(q)
            if len(seg) >= 2:
                runs.append(np.array(seg))
            i = j + 1
    return runs


def _solve_singular(kind, mu, fold, max_paths, **params):
    """The live solve behind `singular_analysis`, with a path budget."""
    sp_mod = _singular()
    field = _field_of(kind, mu, fold, **params)
    _shape, r = _clip_of(kind, 0.0, **params)
    deg = sp_mod.poly_degree(field)
    # The operator runs this on every new preset, so it must not stall
    # Blender: (d-1)^3 paths at degree 12 (Sarti) take most of a minute.
    if deg and (deg - 1) ** 3 > max_paths:
        return (np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 3)),
                np.array([deg, (deg - 1) ** 3, 0, 0], np.int64))
    sp = sp_mod.singular_points(field, deg, radius=2.0 * r) \
        if deg else None
    if sp is None:
        return (np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 3)),
                np.array([deg or 0, 0, 0, 0], np.int64))
    codes = np.array([SINGULAR_TYPES.index(t) for t in sp['types']],
                     np.int64)
    return (sp['points'], codes, sp['curve_points'],
            np.array([sp['degree'], sp['paths'], sp['failed'], 1],
                     np.int64))


@_geom_cache.memoise(version=1)
def piece_witnesses(kind, mu=1.3, fold=3, clip=0.0, **params):
    """A point on every connected piece of the surface inside a BALL
    preset's clip ball (critical points of distance; see
    singular_points.component_witnesses).  Returns (points (K,3),
    [stalled, supported]) in the preset's own coordinates."""
    sp_mod = _singular()
    shape, r = _clip_of(kind, clip, **params)
    field = _field_of(kind, mu, fold, **params)
    deg = sp_mod.poly_degree(field)
    res = sp_mod.component_witnesses(field, deg, radius=r) if deg else None
    if res is None:
        return np.zeros((0, 3)), np.array([0, 0], np.int64)
    return res[0], np.array([res[1], 1], np.int64)


def _in_region(P, shape, r, margin=0.0):
    P = np.asarray(P, float).reshape(-1, 3)
    if shape == 'BALL':
        return np.linalg.norm(P, axis=1) <= r * (1.0 - margin)
    return np.all(np.abs(P) <= r * (1.0 - margin), axis=1)


def build_algebraic_analysed(kind, res, mu=1.3, clip=0.0, scale=1.0,
                             fold=3, refine=1, exact_nodes=True,
                             check_pieces=False, with_pieces=True,
                             with_curves=True, thin_layers=False,
                             **params):
    """`build_algebraic` plus everything the singular-point engine adds.

    Returns a dict, all geometry in the same fitted, scaled frame as the
    mesh:
      verts, tris        the mesh; with `exact_nodes`, every node and
                         cusp inside the region is ONE exact vertex at
                         which its sheets meet
      singular           (K,3) singular points inside the region
      singular_types     their types ('node', 'isolated', 'cusp',
                         'degenerate')
      apex               mesh vertex index of each, or -1
      singular_curves    count of points found on curves of singularities
      pieces, piece_class, piece_open
                         per-triangle piece label, per-piece look-alike
                         class, per-piece "reaches the clip boundary"
      real_curves        list of (K,3) polylines: naked singular curves,
                         on the surface with no sheet through them
                         (umbrella handles), which the mesh cannot show --
                         traced anywhere when the preset's curves are
                         baked, else found along the coordinate axes
      missing            (M,3) points of pieces the mesh does not contain
                         (only with `check_pieces`, BALL presets)
      normals            (N,3) unit surface normals at the verts
                         (`surface_normals`); zero at a node's apex
      info               dict: degree, paths, stalled, supported,
                         pieces_checked, witness_stalled
    `thin_layers` also meshes sheets closer together than a cell.
    """
    (V, T, P, codes, apex, ncurve, lab, cls, open_, real_curves,
     missing, info) = _analysed_core(kind, res, mu, clip, fold, refine,
                                     bool(exact_nodes), bool(check_pieces),
                                     bool(with_pieces), bool(with_curves),
                                     bool(thin_layers), **params)
    types = [SINGULAR_TYPES[int(c)] for c in codes]
    N = surface_normals(_field_of(kind, mu, fold, **params), V)
    ap = np.asarray(apex, np.int64)
    N[ap[ap >= 0]] = 0.0            # an apex has no single normal
    V, c, f = _fit_cube(V)
    s = float(scale)
    tf = lambda X: (np.asarray(X, float).reshape(-1, 3) - c) * f * s
    return {
        'verts': V * s, 'tris': T, 'normals': N,
        'singular': tf(P), 'singular_types': types,
        'apex': [int(a) for a in apex],
        'singular_curves': int(ncurve),
        'pieces': lab, 'piece_class': cls, 'piece_open': open_,
        'real_curves': [tf(seg) for seg
                        in _split_nan(np.asarray(real_curves, float))],
        'missing': tf(missing),
        'info': {'degree': int(info[0]), 'paths': int(info[1]),
                 'stalled': int(info[2]), 'supported': bool(info[3]),
                 'pieces_checked': bool(info[4]),
                 'witness_stalled': int(info[5])},
    }


# The analysed mesh in the preset's own frame, as a tuple of arrays so
# the geometry cache can keep it on disk: a repeat of the same surface
# and settings, in this session or a later one, is a load, not a solve.
@_geom_cache.memoise(version=10)
def _analysed_core(kind, res, mu, clip, fold, refine, exact_nodes,
                   check_pieces, with_pieces, with_curves,
                   thin_layers=False, **params):
    sp_mod = _singular()
    shape, r = _clip_of(kind, clip, **params)
    field = _field_of(kind, mu, fold, **params)
    V, T = _raw_algebraic(kind, res, mu, clip, fold, refine,
                          bool(thin_layers), **params)
    P, codes, curve_pts, info = singular_analysis(kind, mu, fold,
                                                  **params)
    inside = _in_region(P, shape, r, margin=1e-6)
    P, codes = P[inside], codes[inside]
    # A point lying on a traced singular curve is a point OF the curve,
    # not an isolated singularity: on curves along which F is very flat
    # the solver's local tests cannot always tell, but the baked curves
    # can (measured: such points sit within 0.008 of a curve, genuine
    # isolated points 0.13 or more away, in clip radii of 1 to 4).
    lines = singular_lines(kind, mu, fold, **params)
    r0 = _clip_of(kind, 0.0, **params)[1]
    if lines is not None and len(lines) and len(P):
        polys = [q for q, _n in _unpack_lines(lines) if len(q) > 1]
        if polys:
            near = np.zeros(len(P), dtype=bool)
            for q in polys:
                near |= _curves()._seg_dist(P, q[:-1], q[1:]) <= 0.02 * r0
            if np.any(near):
                curve_pts = np.vstack([np.asarray(curve_pts, float)
                                       .reshape(-1, 3), P[near]])
                P, codes = P[~near], codes[~near]
    types = [SINGULAR_TYPES[int(c)] for c in codes]
    cell = 2.0 * r / (max(int(res), 1) * 2 ** max(0, int(refine)))
    apex = [-1] * len(P)
    if exact_nodes and len(P) and len(T):
        sharp = [i for i, t in enumerate(types) if t != 'isolated']
        # A node is a double cone: cutting it opens one loop per nappe.
        # Near the clip rim one nappe may be clipped away, so ask less.
        if shape == 'BALL':
            gap = r - np.linalg.norm(P[sharp], axis=1)
        else:
            gap = r - np.abs(P[sharp]).max(axis=1) if len(sharp) \
                else np.zeros(0)
        loops = [2 if types[i] == 'node' and g > 6.0 * cell else 1
                 for i, g in zip(sharp, gap)]
        # ... and a flat cone must be cut far enough out that the mesher
        # had its two nappes apart
        node_i = [k for k, i in enumerate(sharp) if types[i] == 'node']
        reach = np.zeros(len(sharp))
        if node_i:
            reach[node_i] = sp_mod.cone_reach(
                field, int(info[0]), P[[sharp[k] for k in node_i]])
        V, T, ap = sp_mod.sharpen_points(V, T, P[sharp], cell, loops,
                                         reach)
        for i, a in zip(sharp, ap):
            apex[i] = a
    # pieces: edge-connected, so sheets meeting only at an apex separate
    # Pieces and real curves are only for colouring and drawing; the
    # default (Exact Nodes alone) skips them, as they cost more than the
    # node rebuild itself on a million-triangle mesh.
    # Degenerate and repeated triangles: Blender's mesh validation
    # deletes them, which would shift every per-face label after the
    # first one onto the wrong face.  Drop them here, before labelling.
    if len(T):
        T = np.asarray(T, np.int64)
        ok = ((T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2])
              & (T[:, 0] != T[:, 2]))
        T = T[ok]
        _u, first = np.unique(np.sort(T, axis=1), axis=0,
                              return_index=True)
        T = T[np.sort(first)]
    lab = (sp_mod.pieces(T) if len(T) and with_pieces
           else np.zeros(0, np.int64))
    # slivers the mesher leaves along a singular curve, or around a
    # higher-order point such as a triple point, are not pieces
    if len(lab) and (len(curve_pts) or 'degenerate' in types):
        lab = sp_mod.absorb_fragments(V, T, lab, field, cell)
    npc = int(lab.max()) + 1 if len(lab) else 0
    tol = 1e-6 * r
    if shape == 'BALL':
        on_rim = np.abs(np.linalg.norm(V, axis=1) - r) <= tol
    else:
        on_rim = np.any(np.abs(np.abs(V) - r) <= 1e-3 * r, axis=1)
    open_ = np.zeros(npc, dtype=bool)
    if npc:
        tri_open = on_rim[T].any(axis=1)
        np.logical_or.at(open_, lab, tri_open)
    cls, _area = (sp_mod.piece_classes(V, T, lab, open_) if npc
                  else (np.zeros(0, int), None))
    real_curves = []
    if with_curves:
        L = singular_lines(kind, mu, fold, **params)
        # the bake traced the default region with 15% to spare
        if L is not None and r <= 1.15 * _clip_of(kind, 0.0, **params)[1]:
            # traced by the bake: every naked singular curve, anywhere
            real_curves = _naked_runs(L, shape, r)
        else:
            # live: naked curves along the coordinate axes only
            real_curves = sp_mod.axis_real_curves(field, r, shape)
            if shape == 'BALL':
                real_curves = [_clip_segment_to_ball(s, r)
                               for s in real_curves]
                real_curves = [s for s in real_curves if s is not None]
    missing = np.zeros((0, 3))
    wstall, checked = 0, False
    if check_pieces and shape == 'BALL':
        W, winfo = piece_witnesses(kind, mu, fold, clip, **params)
        if winfo[1]:
            checked = True
            wstall = int(winfo[0])
            W = np.vstack([W, P]) if len(P) else W
            missing = sp_mod.missing_witnesses(W, V, 3.0 * cell)
    # carry everything into the fitted frame
    # polylines packed one after another, a NaN row between them
    rc = np.zeros((0, 3))
    for k, seg in enumerate(real_curves):
        seg = np.asarray(seg, float).reshape(-1, 3)
        rc = np.vstack([rc, np.full((1, 3), np.nan), seg] if k else
                       [rc, seg])
    return (V, T, P, codes, np.asarray(apex, np.int64), int(len(curve_pts)),
            lab, np.asarray(cls, np.int64), open_, rc,
            np.asarray(missing, float).reshape(-1, 3),
            np.array([int(info[0]), int(info[1]), int(info[2]),
                      int(info[3]), int(checked), int(wstall)], np.int64))



def _split_nan(A):
    """Rows separated by NaN rows -> list of arrays."""
    A = np.asarray(A, float).reshape(-1, 3)
    out, cur = [], []
    for row in A:
        if np.isnan(row[0]):
            if cur:
                out.append(np.array(cur))
            cur = []
        else:
            cur.append(row)
    if cur:
        out.append(np.array(cur))
    return out


def _clip_segment_to_ball(seg, r):
    """The part of segment seg (2,3) inside |x| <= r, or None."""
    a, b = np.asarray(seg, float)
    d = b - a
    A, B, C = d @ d, 2 * a @ d, a @ a - r * r
    disc = B * B - 4 * A * C
    if A <= 0 or disc <= 0:
        return None
    s0 = max(0.0, (-B - np.sqrt(disc)) / (2 * A))
    s1 = min(1.0, (-B + np.sqrt(disc)) / (2 * A))
    if s1 - s0 <= 1e-9:
        return None
    return np.array([a + s0 * d, a + s1 * d])


def _selftest():
    """Three gates, in increasing cost.

    1. Every Hauser lambda agrees with the caption printed beside it.
       Both are written from the same gallery cell, so this does not
       validate the source -- it stops the two copies drifting apart,
       which is the failure that would otherwise ship a wrong surface
       silently (a mistyped exponent raises nothing; it just moves the
       zero set).
    2. Every preset is reachable from exactly one family.
    3. Every preset meshes to a solid, finite, well-proportioned patch
       inside the 2 m cube.  Aspect ratio is checked because a bad clip
       collapses a surface to a slab while leaving the face count
       healthy -- topology alone would not notice.
    """
    ok = True
    rng = np.random.default_rng(20260820)
    pts = rng.uniform(-1.1, 1.1, size=(3, 400))

    bad = []
    for key, label, eq, _shape, _clip, fn in _HAUSER:
        expr = _printed_expr(eq)
        try:
            ref = eval('lambda x, y, z: ' + expr,
                       {"__builtins__": {}}, {})
            a = np.asarray(fn(pts[0], pts[1], pts[2], 1.3), dtype=float)
            b = np.asarray(ref(pts[0], pts[1], pts[2]), dtype=float)
            scale = max(1.0, float(np.max(np.abs(b))))
            dev = float(np.max(np.abs(a - b))) / scale
            if not np.isfinite(dev) or dev > 1e-12:
                bad.append('%s:%.1e' % (key, dev))
        except Exception as exc:                     # pragma: no cover
            bad.append('%s:%s' % (key, exc))
    ok &= not bad
    print("algebraic: %d Hauser lambdas match their printed equation %s"
          % (len(_HAUSER), 'OK' if not bad else 'FAIL ' + ','.join(bad)))

    # The record surfaces are defined by symmetry, and their published
    # node counts depend on every coefficient being exact.  A node count
    # is the ideal gate but is not reliable to compute numerically; the
    # SYMMETRY is, and it is an exact algebraic identity that almost any
    # coefficient typo destroys.  The septic's 7-fold invariance, for
    # instance, only holds if the expansion 21/35/7/8/16/64 of its
    # product of seven planes is right.
    def _rot(fn, n, px, py, pz):
        t = 2.0 * math.pi / n
        return fn(px * math.cos(t) - py * math.sin(t),
                  px * math.sin(t) + py * math.cos(t), pz, 1.3)

    qx, qy, qz = rng.uniform(-1.5, 1.5, size=(3, 300))

    def _dev(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        sc = max(float(np.max(np.abs(a))), 1e-30)
        return float(np.max(np.abs(a - b))) / sc

    # ------------------------------------------------------------
    # Batch-6 rows: per-row POLYNOMIAL identities.  Each tests what
    # the equation CLAIMS -- exact singular points, exact line
    # containment, discriminant structure, published node counts --
    # not that a mesher produced triangles.
    # ------------------------------------------------------------
    b6 = []
    # swallowtail: any quartic with a double root lies on it exactly
    t0 = rng.uniform(-1.2, 1.2, 200)
    xx = rng.uniform(-1.5, 1.5, 200)
    yy = -4.0 * t0 ** 3 - 2.0 * xx * t0
    zz = 3.0 * t0 ** 4 + xx * t0 ** 2
    r_sw = float(np.max(np.abs(_f_swallowtail(xx, yy, zz, 1.3)))
                 / max(1.0, float(np.max(np.abs(zz)) ** 3)))
    b6.append(("swallowtail double-root locus", r_sw, 1e-9))
    # Cayley ruled: the exact affine flow preserves f, and the rulings
    # lie on it identically
    px, py = rng.uniform(-1.5, 1.5, (2, 100))
    pz = px * py - px ** 3 / 3.0
    aa = rng.uniform(-1.0, 1.0, 100)
    r_cr = float(np.max(np.abs(_f_cayley_ruled(
        px + aa, py + aa * px + aa * aa / 2.0,
        pz + aa * py + aa * aa * px / 2.0 + aa ** 3 / 6.0, 1.3))))
    cc, tt = rng.uniform(-1.5, 1.5, (2, 100))
    r_cr = max(r_cr, float(np.max(np.abs(_f_cayley_ruled(
        cc, tt, cc * tt - cc ** 3 / 3.0, 1.3)))))
    b6.append(("Cayley ruled flow + rulings", r_cr, 1e-10))
    # Schur quartic: two explicit real lines lie on it exactly, and
    # the real locus is smooth (the claim IS smooth-with-64-lines)
    tl = rng.uniform(-2.0, 2.0, 200)
    r_sq = float(np.max(np.abs(_f_schur_quartic(tl, 1.0 + 0.0 * tl,
                                                tl, 1.3))))
    r_sq = max(r_sq, float(np.max(np.abs(_f_schur_quartic(
        tl, -1.0 + 0.0 * tl, -tl, 1.3)))))
    b6.append(("Schur quartic real lines", r_sq, 1e-10))
    gx3, gy3, gz3 = rng.uniform(-2.0, 2.0, (3, 4000))
    fv = _f_schur_quartic(gx3, gy3, gz3, 1.3)
    band = np.abs(fv) < 0.05
    if band.sum() > 50:
        h_ = 1e-5
        gxv = (_f_schur_quartic(gx3[band] + h_, gy3[band], gz3[band],
                                1.3)
               - _f_schur_quartic(gx3[band] - h_, gy3[band], gz3[band],
                                  1.3)) / (2 * h_)
        gyv = (_f_schur_quartic(gx3[band], gy3[band] + h_, gz3[band],
                                1.3)
               - _f_schur_quartic(gx3[band], gy3[band] - h_, gz3[band],
                                  1.3)) / (2 * h_)
        gzv = (_f_schur_quartic(gx3[band], gy3[band], gz3[band] + h_,
                                1.3)
               - _f_schur_quartic(gx3[band], gy3[band], gz3[band] - h_,
                                  1.3)) / (2 * h_)
        gm = float(np.min(np.sqrt(gxv ** 2 + gyv ** 2 + gzv ** 2)))
        b6.append(("Schur quartic real locus smooth (min |grad|)",
                   0.05 - min(gm, 0.05), 0.049))
    # desmic member (1, 2): all 12 nodes exact, in homogeneous form

    def _desF(q):
        xq, yq, zq, wq = q
        return ((xq * xq - wq * wq) * (yq * yq - zq * zq)
                + 2.0 * (yq * yq - wq * wq) * (zq * zq - xq * xq))

    def _desG(q):
        h2 = 1e-6
        g_ = []
        for i_ in range(4):
            q1 = list(q)
            q2 = list(q)
            q1[i_] += h2
            q2[i_] -= h2
            g_.append((_desF(q1) - _desF(q2)) / (2 * h2))
        return max(abs(v) for v in g_)
    import itertools as _it
    nodes12 = ([tuple(1.0 if j == i_ else 0.0 for j in range(4))
                for i_ in range(4)]
               + [(1.0, s1, s2, s3) for s1 in (1.0, -1.0)
                  for s2 in (1.0, -1.0) for s3 in (1.0, -1.0)])
    r_dm = max(max(abs(_desF(q)) for q in nodes12),
               max(_desG(q) for q in nodes12))
    b6.append(("desmic 12 nodes exact", r_dm, 1e-8))
    # Burkhardt section: the four affine rational nodes, exact; plus
    # the chart's S3 symmetry

    def _bsec(q):
        return float(_f_burkhardt_section(q[0], q[1], q[2], 1.3))
    r_bk = 0.0
    for q in ((1.0, 1.0, 1.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0),
              (0.0, 0.0, -1.0)):
        r_bk = max(r_bk, abs(_bsec(q)))
        h2 = 1e-6
        for i_ in range(3):
            q1 = list(q)
            q2 = list(q)
            q1[i_] += h2
            q2[i_] -= h2
            r_bk = max(r_bk, abs((_bsec(q1) - _bsec(q2)) / (2 * h2)))
    r_bk = max(r_bk, _dev(
        _f_burkhardt_section(qx, qy, qz, 1.3),
        _f_burkhardt_section(qy, qz, qx, 1.3)))
    b6.append(("Burkhardt section nodes + S3", r_bk, 1e-8))
    # van Straten series: the PUBLISHED affine node counts, each node
    # verified as a singular point of the actual polynomial
    for d_, want in ((7, 84), (8, 120)):
        lam = _vstr_lambda(d_)
        angs = [2.0 * math.pi * j_ / d_ for j_ in range(d_)]
        pts2 = []
        for i_ in range(d_):
            for j_ in range(i_ + 1, d_):
                A_ = np.array([[math.cos(angs[i_]), math.sin(angs[i_])],
                               [math.cos(angs[j_]), math.sin(angs[j_])]])
                if abs(np.linalg.det(A_)) < 1e-9:
                    continue
                pts2.append(tuple(np.linalg.solve(A_, [1.0, 1.0])))
        sad = []
        rs = 1.0 / math.cos(math.pi / d_)
        rsad = None
        # recover the saddle radius from the cached lambda solve
        rr = rs + 0.05
        for _ in range(200):
            h2 = 1e-6
            g1 = (_vstr_R(d_, rr + h2, 0.0)
                  - _vstr_R(d_, rr - h2, 0.0)) / (2 * h2)
            g2 = (_vstr_R(d_, rr + h2, 0.0) - 2 * _vstr_R(d_, rr, 0.0)
                  + _vstr_R(d_, rr - h2, 0.0)) / (h2 * h2)
            st = -g1 / g2
            st = max(-0.2, min(0.2, st))
            rr += st
            if abs(st) < 1e-13:
                break
        rsad = rr
        for j_ in range(d_):
            sad.append((rsad * math.cos(angs[j_]),
                        rsad * math.sin(angs[j_])))
        zc = [math.cos(k_ * math.pi / d_) for k_ in range(1, d_)]
        z0s = [z_ for z_ in zc
               if abs(float(_vstr_That(d_, z_))) < 1e-9]
        z1s = [z_ for z_ in zc
               if abs(float(_vstr_That(d_, z_)) - 1.0) < 1e-9]
        cand = ([(px_, py_, z_) for (px_, py_) in pts2 for z_ in z0s]
                + [(px_, py_, z_) for (px_, py_) in sad for z_ in z1s])
        nn_ = 0
        worst = 0.0
        for (px_, py_, pz_) in cand:
            fv_ = float(_f_van_straten_d(px_, py_, pz_, 1.3, vd=d_))
            h2 = 1e-5
            gv_ = max(
                abs(float(_f_van_straten_d(px_ + h2, py_, pz_, 1.3,
                                           vd=d_))
                    - float(_f_van_straten_d(px_ - h2, py_, pz_, 1.3,
                                             vd=d_))),
                abs(float(_f_van_straten_d(px_, py_ + h2, pz_, 1.3,
                                           vd=d_))
                    - float(_f_van_straten_d(px_, py_ - h2, pz_, 1.3,
                                             vd=d_))),
                abs(float(_f_van_straten_d(px_, py_, pz_ + h2, 1.3,
                                           vd=d_))
                    - float(_f_van_straten_d(px_, py_, pz_ - h2, 1.3,
                                             vd=d_)))) / (2 * h2)
            worst = max(worst, abs(fv_), gv_ * h2)
            if abs(fv_) < 1e-7 and gv_ < 1e-4:
                nn_ += 1
        okd = (nn_ == want)
        ok &= okd
        print("algebraic: van Straten d=%d affine nodes %d (want %d), "
              "worst residual %.1e %s"
              % (d_, nn_, want, worst, 'OK' if okd else 'FAIL'))
    # EPS sextic: all nine triple points in complex homogeneous
    # arithmetic -- F, grad F and Hessian vanish, third order alive
    import cmath as _cm

    def _s9F(p4):
        x4, y4, z4, w4 = p4
        return ((z4 * z4 - y4 * w4) * (x4 * x4 - z4 * w4)
                * (y4 * y4 - x4 * w4)
                + (-w4 * w4 - w4 * (x4 + y4 + z4)
                   - (x4 * y4 + y4 * z4 + z4 * x4)) ** 3)
    _eta = _cm.exp(2j * _cm.pi / 7)
    _p9 = ([(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0)]
           + [(_eta ** (4 * i_), _eta ** (2 * i_), _eta ** i_, 1)
              for i_ in range(1, 7)])
    r_s9 = 0.0
    third9 = True
    _dird = np.array([0.31, -0.7, 0.52, 0.11], dtype=complex)
    for p4 in _p9:
        p4 = np.array(p4, dtype=complex)
        r_s9 = max(r_s9, abs(_s9F(p4)))
        h9 = 1e-5
        for i_ in range(4):
            e_ = np.zeros(4)
            e_[i_] = h9
            r_s9 = max(r_s9, abs((_s9F(p4 + e_) - _s9F(p4 - e_))
                                 / (2 * h9)))
            for j_ in range(i_, 4):
                e2_ = np.zeros(4)
                e2_[j_] = h9
                r_s9 = max(r_s9, abs(
                    (_s9F(p4 + e_ + e2_) - _s9F(p4 + e_ - e2_)
                     - _s9F(p4 - e_ + e2_) + _s9F(p4 - e_ - e2_))
                    / (4 * h9 * h9)))
        third9 &= abs(_s9F(p4 + 1e-2 * _dird)) > 1e-9
    b6.append(("EPS sextic nine triple points", r_s9, 1e-7))
    b6.append(("EPS sextic multiplicity exactly 3",
               0.0 if third9 else 1.0, 0.5))
    # Sarti dodecic: four of its 600 nodes, at the icosahedral
    # coordinates the bipolyhedral symmetry forces.  These are not
    # polished seeds -- X12 and all four partials vanish at them
    # IDENTICALLY in exact sqrt(5) arithmetic, so the tolerance here
    # is float64 roundoff and nothing else.  The check is worth its
    # place because the surface shipped as unbuildable for a long
    # time on a transcription that got these sums wrong: a wrong
    # coefficient anywhere in S12 moves every one of these points.
    _r5 = math.sqrt(5.0)
    _sa, _sb = (3.0 - _r5) / 4.0, (_r5 - 1.0) / 4.0
    _sc, _sd = (_r5 - 2.0) / 2.0, (3.0 - _r5) / 2.0
    _SARTI_NODES = ((-_sa, -_sb, _sc), (_sd, 0.0, 0.0),
                    (_sb, -_sc, _sa), (-_sc, -_sa, -_sb))
    r_sar = 0.0
    hs = 1e-5
    ordinary = True
    for _p in _SARTI_NODES:
        r_sar = max(r_sar, abs(_f_sarti(*_p, 0.0)))
        H = np.zeros((3, 3))
        for i_ in range(3):
            e_ = np.zeros(3)
            e_[i_] = hs
            q0 = np.array(_p)
            r_sar = max(r_sar, abs(
                (_f_sarti(*(q0 + e_), 0.0) - _f_sarti(*(q0 - e_), 0.0))
                / (2 * hs)))
            for j_ in range(3):
                e2_ = np.zeros(3)
                e2_[j_] = hs
                H[i_, j_] = (
                    _f_sarti(*(q0 + e_ + e2_), 0.0)
                    - _f_sarti(*(q0 + e_ - e2_), 0.0)
                    - _f_sarti(*(q0 - e_ + e2_), 0.0)
                    + _f_sarti(*(q0 - e_ - e2_), 0.0)) / (4 * hs * hs)
        # an ORDINARY double point: the quadratic term is a genuine
        # cone, so the Hessian must be nonsingular, not merely nonzero
        ordinary &= abs(float(np.linalg.det(H))) > 1e-6
    b6.append(("Sarti dodecic nodes (value and gradient)", r_sar, 2e-7))
    b6.append(("Sarti dodecic nodes are ordinary",
               0.0 if ordinary else 1.0, 0.5))

    # Humbert sextic: the 16 inherited Kummer nodes (re-polished from
    # stored seeds, mu = 1.3) and the triple point at alpha = (1,1,1)
    _K16 = (
        (-1.122437974333, -0.291775588041, -0.587367006224),
        (-1.122437974333, 0.291775588041, -0.587367006224),
        (-0.830662386292, 0.0, -1.0),
        (-0.487903679170, 0.0, -0.345),
        (-0.291775588041, -1.122437974333, 0.587367006224),
        (-0.291775588041, 1.122437974333, 0.587367006224),
        (0.0, -0.830662386292, 1.0),
        (0.0, -0.487903679, 0.345),
        (0.0, 0.487903679, 0.345),
        (0.0, 0.830662386292, 1.0),
        (0.291775588041, -1.122437974333, 0.587367006224),
        (0.291775588041, 1.122437974333, 0.587367006224),
        (0.487903679, 0.0, -0.345),
        (0.830662386292, 0.0, -1.0),
        (1.122437974333, -0.291775588041, -0.587367006224),
        (1.122437974333, 0.291775588041, -0.587367006224))
    r_hu = 0.0
    h8 = 1e-5
    for nd in _K16:
        r_hu = max(r_hu, abs(float(_f_humbert(nd[0], nd[1], nd[2],
                                              1.3))))
        for i_ in range(3):
            q1 = list(nd)
            q2 = list(nd)
            q1[i_] += h8
            q2[i_] -= h8
            r_hu = max(r_hu, abs(
                float(_f_humbert(*q1, 1.3))
                - float(_f_humbert(*q2, 1.3))) / (2 * h8))
    # triple point: f, grad, Hessian vanish at (1,1,1); 3rd order alive
    r_tp = abs(float(_f_humbert(1.0, 1.0, 1.0, 1.3)))
    for i_ in range(3):
        q1 = [1.0, 1.0, 1.0]
        q2 = [1.0, 1.0, 1.0]
        q1[i_] += h8
        q2[i_] -= h8
        r_tp = max(r_tp, abs(float(_f_humbert(*q1, 1.3))
                             - float(_f_humbert(*q2, 1.3))) / (2 * h8))
    # multiplicity exactly 3 by directional scaling (a fixed-h Hessian
    # would only measure the live third-order term times h): along a
    # random direction v, f(alpha + t v) must fall like t^3 -- ratio to
    # t^2 -> 0, ratio to t^3 -> a nonzero constant
    _vv = np.array([0.37, -0.61, 0.52])
    r2a, r2b = [], []
    for t_ in (0.08, 0.04, 0.02):
        fv = abs(float(_f_humbert(1.0 + t_ * _vv[0], 1.0 + t_ * _vv[1],
                                  1.0 + t_ * _vv[2], 1.3)))
        r2a.append(fv / t_ ** 2)
        r2b.append(fv / t_ ** 3)
    tp_ok = (r_tp < 5e-4 and r2a[2] < 0.4 * r2a[0]
             and 0.7 < r2b[2] / max(r2b[0], 1e-30) < 1.4
             and r2b[2] > 1e-6)
    b6.append(("Humbert 16 Kummer nodes", r_hu, 5e-4))
    b6.append(("Humbert triple point (grad 0, f ~ t^3)",
               0.0 if tp_ok else 1.0, 0.5))
    # Craighero-Gattazzo quintic: the four Dd-points on the pencil in
    # HOMOGENEOUS form (three at infinity in the shipped chart), each
    # with Hessian rank exactly 1 -- the uniplanar tacnode structure,
    # and the P-typo resolution this row rests on

    def _cgF(p4):
        X4, Y4, Z4, T4 = p4
        cub = (X4 * X4 * (Y4 + Z4) + Y4 * Y4 * (X4 + Z4)
               + Z4 * Z4 * (X4 + Y4) + X4 * Y4 * Z4
               + (X4 * Y4 + X4 * Z4 + Y4 * Z4) * T4
               + (X4 + Y4) * T4 * T4)
        return (cub * (X4 * Y4 + X4 * Z4 + Y4 * Z4)
                + (Z4 - T4) ** 2 * (X4 + Y4) * T4 * T4)
    r_cg = 0.0
    rank_ok = True
    for q4, chart in (((1.0, 0, 0, 0), (1, 2, 3)),
                      ((0, 1.0, 0, 0), (0, 2, 3)),
                      ((0, 0, 1.0, 0), (0, 1, 3)),
                      ((0, 0, 1.0, 1.0), (0, 1, 3))):
        q4 = np.asarray(q4, dtype=float)
        r_cg = max(r_cg, abs(_cgF(q4)))
        for i_ in range(4):
            e_ = np.zeros(4)
            e_[i_] = h8
            r_cg = max(r_cg, abs(_cgF(q4 + e_) - _cgF(q4 - e_))
                       / (2 * h8))
        Hm = np.zeros((3, 3))
        hh = 1e-3
        for a_ in range(3):
            for b_ in range(3):
                ea = np.zeros(4)
                eb = np.zeros(4)
                ea[chart[a_]] = hh
                eb[chart[b_]] = hh
                Hm[a_, b_] = (_cgF(q4 + ea + eb) - _cgF(q4 + ea - eb)
                              - _cgF(q4 - ea + eb)
                              + _cgF(q4 - ea - eb)) / (4 * hh * hh)
        sv = np.linalg.svd(Hm, compute_uv=False)
        rank_ok &= sv[1] / max(sv[0], 1e-30) < 1e-5
    b6.append(("C-G quintic four Dd-points", r_cg, 1e-8))
    b6.append(("C-G quintic Hessian rank 1 (tacnodes)",
               0.0 if rank_ok else 1.0, 0.5))
    # symmetroid: each stored real node re-verified -- det and grad
    # vanish and the matrix has rank exactly 2 there
    # each stored node re-polished by a few Newton steps (the table
    # carries ~1e-6 rounding), then gated: det = grad det = 0 and the
    # web matrix has rank EXACTLY 2 there
    Msym = [np.asarray(A, dtype=float) for A in _SYM_MS]

    def _symdet(p3):
        return float(np.linalg.det(p3[0] * Msym[0] + p3[1] * Msym[1]
                                   + p3[2] * Msym[2] + Msym[3]))

    def _symg(p3, hh_=1e-6):
        g = np.zeros(3)
        for i_ in range(3):
            e = np.zeros(3)
            e[i_] = hh_
            g[i_] = (_symdet(p3 + e) - _symdet(p3 - e)) / (2 * hh_)
        return g
    r_sy = 0.0
    rank2_ok = True
    for nd0 in _SYM_NODES:
        p3 = np.asarray(nd0, dtype=float)
        for _ in range(12):
            F = np.array([_symdet(p3), _symg(p3)[0], _symg(p3)[1]])
            J = np.zeros((3, 3))
            hj = 1e-5
            for j_ in range(3):
                e = np.zeros(3)
                e[j_] = hj
                F2 = np.array([_symdet(p3 + e), _symg(p3 + e)[0],
                               _symg(p3 + e)[1]])
                J[:, j_] = (F2 - F) / hj
            try:
                d = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                break
            p3 = p3 + d
            if np.linalg.norm(d) < 1e-13:
                break
        Mn = (p3[0] * Msym[0] + p3[1] * Msym[1] + p3[2] * Msym[2]
              + Msym[3])
        sv = np.linalg.svd(Mn, compute_uv=False)
        rank2_ok &= sv[2] / max(sv[0], 1e-30) < 1e-6
        r_sy = max(r_sy, abs(_symdet(p3)),
                   float(np.linalg.norm(_symg(p3))))
    b6.append(("symmetroid 6 real nodes (det + grad)", r_sy, 1e-6))
    b6.append(("symmetroid nodes rank 2", 0.0 if rank2_ok else 1.0,
               0.5))
    # norm-one: p = 2 member is the exact unit sphere; every member
    # is octahedrally symmetric (order 48)
    import itertools as _itt
    thb = rng.uniform(0.0, math.pi, 60)
    phb = rng.uniform(0.0, 2 * math.pi, 60)
    xs_ = np.sin(thb) * np.cos(phb)
    ys_ = np.sin(thb) * np.sin(phb)
    zs_ = np.cos(thb)
    r_sph = float(np.max(np.abs(_f_norm_one(xs_, ys_, zs_, 2.0))))
    Pn = rng.uniform(-1.0, 1.0, (3, 40))
    r_oct = 0.0
    base = _f_norm_one(Pn[0], Pn[1], Pn[2], 3.5)
    for perm in _itt.permutations(range(3)):
        for sg in _itt.product((1.0, -1.0), repeat=3):
            Pp = [sg[i] * Pn[perm[i]] for i in range(3)]
            r_oct = max(r_oct, float(np.max(np.abs(
                base - _f_norm_one(Pp[0], Pp[1], Pp[2], 3.5)))))
    b6.append(("norm-one p=2 is the unit sphere", r_sph, 1e-12))
    b6.append(("norm-one octahedral (48) invariance", r_oct, 1e-12))
    # deco-tetrahedron: invariant under the tetrahedral rotation group
    # (order 12) acting on the mesh coordinates
    Vt = _DECO_TET_V

    def _tet_rots():
        rr = []
        for perm in _itt.permutations(range(4)):
            M = np.linalg.lstsq(Vt, Vt[list(perm)], rcond=None)[0].T
            if (np.allclose(M @ M.T, np.eye(3), atol=1e-9)
                    and np.linalg.det(M) > 0):
                rr.append(M)
        return rr
    Rt = _tet_rots()
    Qd = rng.uniform(-1.5, 1.5, (30, 3))
    r_tet = 0.0
    for M in Rt:
        for q in Qd:
            mq = M @ q
            r_tet = max(r_tet, abs(
                float(_f_deco_tetrahedron(q[0], q[1], q[2], 1.3))
                - float(_f_deco_tetrahedron(mq[0], mq[1], mq[2], 1.3))))
    b6.append(("deco-tetrahedron rotation group order 12",
               0.0 if len(Rt) == 12 else 1.0, 0.5))
    b6.append(("deco-tetrahedron tetrahedral invariance", r_tet, 1e-9))
    bad6 = ['%s:%.1e' % (nm, rv) for (nm, rv, tol) in b6 if rv > tol]
    ok &= not bad6
    print("algebraic: batch-6 polynomial identities (%d) %s"
          % (len(b6), 'OK' if not bad6 else 'FAIL ' + ','.join(bad6)))

    checks = [
        ("Labs septic D7", _dev(_f_labs(qx, qy, qz, 1.3),
                                _rot(_f_labs, 7, qx, qy, qz))),
        ("Labs septic mirror", _dev(_f_labs(qx, qy, qz, 1.3),
                                    _f_labs(qx, -qy, qz, 1.3))),
        ("Endrass octic D8", _dev(_f_endrass(qx, qy, qz, 1.3),
                                  _rot(_f_endrass, 8, qx, qy, qz))),
        ("Endrass octic mirror", _dev(_f_endrass(qx, qy, qz, 1.3),
                                      _f_endrass(qx, -qy, qz, 1.3))),
        ("Barth decic 3-cycle", _dev(_f_barth_decic(qx, qy, qz, 1.3),
                                     _f_barth_decic(qy, qz, qx, 1.3))),
        ("Barth sextic 3-cycle", _dev(_f_barth(qx, qy, qz, 1.3),
                                      _f_barth(qy, qz, qx, 1.3))),
    ]

    # The new octics obey the same dihedral identities, and the family
    # is checked AWAY from its defaults so the invariance is a property
    # of the transcription, not of one parameter choice.
    def _fam(px, py, pz, mu):
        return _f_endrass_family(px, py, pz, mu,
                                 a=-0.31, b=1.15, c=0.42, d=-0.27,
                                 e=-0.53)

    # S4 acts projectively on the septic: permutations of (x, y, z) stay
    # affine, and the transposition z <-> w becomes the birational map
    # p -> (x/z, y/z, 1/z) times z^7 in the chart w = 1.
    qznz = qz + 0.25 * np.sign(qz)         # keep 1/z well-conditioned
    sep = _f_septic_triple(qx, qy, qznz, 1.3)
    checks += [
        ("Endrass family D8", _dev(_fam(qx, qy, qz, 1.3),
                                   _rot(_fam, 8, qx, qy, qz))),
        ("Endrass 160 D8", _dev(_f_endrass_160(qx, qy, qz, 1.3),
                                _rot(_f_endrass_160, 8, qx, qy, qz))),
        ("Endrass 160 mirror", _dev(_f_endrass_160(qx, qy, qz, 1.3),
                                    _f_endrass_160(qx, -qy, qz, 1.3))),
        ("van Straten 165 D8",
         _dev(_f_van_straten_165(qx, qy, qz, 1.3),
              _rot(_f_van_straten_165, 8, qx, qy, qz))),
        ("van Straten 124 D8",
         _dev(_f_van_straten_124(qx, qy, qz, 1.3),
              _rot(_f_van_straten_124, 8, qx, qy, qz))),
        ("van Straten 124 mirror",
         _dev(_f_van_straten_124(qx, qy, qz, 1.3),
              _f_van_straten_124(qx, qy, -qz, 1.3))),
        ("mod-Chmutov octahedral",
         _dev(_f_mod_chmutov(qx, qy, qz, 1.3),
              _f_mod_chmutov(qy, qz, qx, 1.3))
         + _dev(_f_mod_chmutov(qx, qy, qz, 1.3),
                _f_mod_chmutov(-qx, qy, qz, 1.3))),
        ("septic S3 permutations",
         _dev(_f_septic_triple(qx, qy, qznz, 1.3),
              _f_septic_triple(qy, qznz, qx, 1.3))),
        ("septic z<->w swap",
         _dev(sep, qznz ** 7
              * _f_septic_triple(qx / qznz, qy / qznz, 1.0 / qznz,
                                 1.3))),
        # the family at Endrass's Step 3 values IS the shipped record
        # octic: two independent transcriptions (his 1997 paper vs the
        # octics web pages) agreeing coefficient for coefficient.
        ("Endrass family at 168 values == record octic",
         _dev(_f_endrass(qx, qy, qz, 1.3),
              _f_endrass_family(qx, qy, qz, 1.3))),
        # two exact arithmetic identities of the printed b-formulas:
        # a(4) = -31/8, and e(1) = -1 because
        # (11-6 sqrt2)(16+10 sqrt2)(8-2 sqrt2) = 392.
        ("printed b-formulas: a(4) = -31/8",
         abs(_ENDRASS_PARAMS_160[0] + 31.0 / 8.0)),
        ("printed b-formulas: e(1) = -1",
         abs(_ENDRASS_PARAMS_165[4] + 1.0)),
    ]
    worst = [f"{n}:{d:.1e}" for n, d in checks if not (d < 1e-12)]
    ok &= not worst
    print("algebraic: %d record-surface symmetry identities hold %s"
          % (len(checks), 'OK' if not worst else 'FAIL ' + ','.join(worst)))

    # ------------------------------------------------------------------
    # Real singular points, verified point by point.  A wrong
    # coefficient in any of these octics still renders a plausible
    # surface; what it destroys is the singular set, so the gate checks
    # the singular set itself.  The COUNTS below were established by
    # exact elimination (D8-invariance confines every real singular
    # point to the rays theta = k pi/8, reducing grad F = 0 to
    # two-variable resultants solved over the coefficient field):
    #
    #   ENDRASS          144 real affine nodes  (of the 168 in P^3(C);
    #                    16 more real ones lie in the plane at infinity)
    #   ENDRASS_160      104 real affine nodes  (of 160)
    #   VAN_STRATEN_165  137 real affine nodes  (of 165; one of them is
    #                    the origin, because e(b=1) = -1 exactly)
    #   VAN_STRATEN_124   96 real affine nodes  (of 124), all at
    #                    closed-form octagon positions
    #   MOD_CHMUTOV      144 real nodes -- ALL of them: one coordinate
    #                    at a critical point of T4 (value +-1), the
    #                    other two at roots of T4, 3 * 3 * 4^2 = 144
    #
    # Each tabulated point is checked to be ON the surface with ZERO
    # gradient (complex-step derivatives, exact to machine precision),
    # so the gate fails if any coefficient of the transcription moves.
    def _grad_cs(fn, P):
        h = 1e-20
        return np.array([
            np.imag(fn(P[0] + 1j * h, P[1], P[2], 1.3)) / h,
            np.imag(fn(P[0], P[1] + 1j * h, P[2], 1.3)) / h,
            np.imag(fn(P[0], P[1], P[2] + 1j * h, 1.3)) / h])

    def _lift_rays(ray0, ray0_z0, ray1, ray1_z0, axis=()):
        """Orbit points from (rho, |z|) representatives on the two
        ray types (theta = 0 and theta = pi/8, mod pi/4)."""
        pts = []
        for k in range(8):
            for t, pairs, zeros in ((k * math.pi / 4.0, ray0, ray0_z0),
                                    (k * math.pi / 4.0 + math.pi / 8.0,
                                     ray1, ray1_z0)):
                ct, st = math.cos(t), math.sin(t)
                for (r, za) in pairs:
                    pts.append((r * ct, r * st, za))
                    pts.append((r * ct, r * st, -za))
                for r in zeros:
                    pts.append((r * ct, r * st, 0.0))
        pts.extend(axis)
        return np.array(pts).T

    _SQ2 = math.sqrt(2.0)
    _C8, _S8 = math.cos(math.pi / 8.0), math.sin(math.pi / 8.0)
    # Radii recurring below are octagon numbers: 2 sin(pi/8),
    # 2 sqrt2 sin(pi/8), 2 sqrt2 cos(pi/8) and sqrt(2 sqrt2 - 2); the
    # remaining coordinates are polished to full float64 precision.
    _R1, _R2 = 2.0 * _S8, 2.0 * _SQ2 * _S8
    _R3, _R4 = 2.0 * _SQ2 * _C8, math.sqrt(2.0 * _SQ2 - 2.0)
    node_tables = {
        'ENDRASS': (_lift_rays(
            [(_R4, 0.5), (_SQ2, 0.5), (_SQ2, 1.5)],
            [1.0 / _SQ2],
            [(_R1, 0.5 * (_SQ2 - 1.0)), (_R2, 0.5),
             (_R2, _SQ2 - 0.5), (_R3, 1.5), (_R3, _SQ2 + 1.5)],
            [_SQ2 * _C8]), 144),
        'ENDRASS_160': (_lift_rays(
            [(_SQ2, 0.9852652741921981), (_SQ2, 1.723585698632081)],
            [],
            [(_R2, 0.14491443069338308), (_R2, 0.7789651018178652),
             (_R3, 2.916553028227289), (_R3, 3.840432560738312)],
            [1.1081581644259173]), 104),
        'VAN_STRATEN_165': (_lift_rays(
            [(_R4, 2.0 ** -0.25), (_SQ2, 0.5 / _C8),
             (_SQ2, 1.5142302396972045)], [],
            [(_R1, _R1), (_R2, _R1), (_R2, _R2), (_R3, _R1),
             (_R3, _R3)],
            [1.6817928305074294], axis=[(0.0, 0.0, 0.0)]), 137),
        # all 96 in closed form: rho and |z| are octagon trigonometry
        'VAN_STRATEN_124': (_lift_rays(
            [(0.5 / _C8, _S8), (_SQ2 * _C8, _C8)], [],
            [(1.0, _S8), (1.0, _C8), (_SQ2 - 1.0, _S8),
             (_SQ2 + 1.0, _C8)],
            []), 96),
    }
    t4_roots = [math.cos((2 * k + 1) * math.pi / 8.0) for k in range(4)]
    t4_crits = [0.0, 1.0 / _SQ2, -1.0 / _SQ2]
    chm = []
    for pos in range(3):
        for cv in t4_crits:
            for r1 in t4_roots:
                for r2 in t4_roots:
                    p = [r1, r2]
                    p.insert(pos, cv)
                    chm.append(p)
    node_tables['MOD_CHMUTOV'] = (np.array(chm).T, 144)

    bad = []
    for key, (P, want) in node_tables.items():
        fn = PRESETS[key][1]
        n_distinct = len({tuple(q) for q in np.round(P.T, 6)})
        F = np.abs(np.asarray(fn(P[0], P[1], P[2], 1.3), dtype=float))
        G = np.max(np.abs(_grad_cs(fn, P)), axis=0)
        fsc = max(1.0, float(np.max(np.abs(
            fn(P[0] + 0.3, P[1] + 0.2, P[2] + 0.1, 1.3)))))
        if (P.shape[1] != want or n_distinct != want
                or float(F.max()) > 1e-9 * fsc
                or float(G.max()) > 1e-9 * fsc):
            bad.append('%s:%d/%d f=%.1e g=%.1e'
                       % (key, n_distinct, want, F.max(), G.max()))
    ok &= not bad
    print("algebraic: real nodes of the 5 nodal octics verified point "
          "by point %s" % ('OK' if not bad else 'FAIL ' + ','.join(bad)))

    # The septic's 16 ordinary triple points (EPS theorem 5.1): the
    # tetrahedron-vertex orbit contributes one affine point (the
    # origin) and the orbit of (-nu : mu : nu : nu) all twelve, so 13
    # are visible in the chart.  At an ordinary triple point F, grad F
    # AND the whole Hessian vanish; a node would keep a rank-3 Hessian,
    # so the Hessian norm is what separates the two -- measured against
    # a generic surface point, where it is O(10^2).
    ratio = 2.0
    vals = (-ratio, 1.0, ratio, ratio)
    from itertools import permutations as _perms
    tri = {(0.0, 0.0, 0.0)}
    for perm in set(_perms(vals)):
        tri.add((perm[0] / perm[3], perm[1] / perm[3],
                 perm[2] / perm[3]))
    P = np.array(sorted(tri)).T

    def _hess_max(fn, P, d=1e-4):
        hmax = np.zeros(P.shape[1])
        for i in range(3):
            Pp = P.copy()
            Pm = P.copy()
            Pp[i] += d
            Pm[i] -= d
            Hi = (_grad_cs(fn, Pp) - _grad_cs(fn, Pm)) / (2.0 * d)
            hmax = np.maximum(hmax, np.max(np.abs(Hi), axis=0))
        return hmax

    fn = _f_septic_triple
    F = np.abs(np.asarray(fn(P[0], P[1], P[2], 1.3), dtype=float))
    G = np.max(np.abs(_grad_cs(fn, P)), axis=0)
    H = _hess_max(fn, P)
    Href = float(_hess_max(fn, np.array([[0.7], [-1.3], [0.4]]))[0])
    good = (P.shape[1] == 13 and float(F.max()) < 1e-9
            and float(G.max()) < 1e-8
            and float(H.max()) < 1e-3 * Href)
    ok &= good
    print("algebraic: septic's 13 affine triple points have F, grad F "
          "and Hessian all zero %s (|H| %.1e vs %.1e at a generic "
          "point)" % ('OK' if good else 'FAIL', H.max(), Href))

    # The septic's parameters are polynomials in the real root of
    # 7a^3+7a+1; Labs prints it as -0.14010685, so a solver that drifted
    # would show up here.
    good = abs(_LABS_ALPHA - (-0.14010685)) < 5e-9
    ok &= good
    print("algebraic: Labs alpha = %.10f vs published -0.14010685 %s"
          % (_LABS_ALPHA, 'OK' if good else 'FAIL'))

    # ------------------------------------------------------------------
    # The cuspidal record surfaces: singular sets counted and TYPED.
    # An A2 cusp and a node render almost identically at mesh
    # resolution, so each singular point is classified by its Hessian
    # rank and surviving low-order term, not merely located.
    # ------------------------------------------------------------------
    b7 = []

    def _hess33(fn, P3, d=1e-5):
        H = np.zeros((3, 3))
        for i in range(3):
            Pp = np.array(P3, float).reshape(3, 1)
            Pm = Pp.copy()
            Pp[i, 0] += d
            Pm[i, 0] -= d
            H[:, i] = (_grad_cs(fn, Pp) - _grad_cs(fn, Pm))[:, 0] / (2 * d)
        return 0.5 * (H + H.T)

    # Labs 30-cusp sextic.  The fifteen pairwise intersection lines of
    # the six planes pierce the ellipsoid q = 0 in exactly 30 real
    # points, all in closed form; each must be an A2 cusp: F and grad F
    # zero, Hessian rank EXACTLY 2, cubic term alive along the null
    # direction.
    from itertools import combinations as _combs
    _pentn = [np.array([math.cos(2.0 * math.pi * j / 5.0),
                        math.sin(2.0 * math.pi * j / 5.0), -1.0])
              for j in range(5)]
    _lines = [np.array([-n[1], n[0], 0.0]) for n in _pentn]
    _lines += [np.cross(n1, n2) for n1, n2 in _combs(_pentn, 2)]
    cusps = []
    for dvec in _lines:
        t_ = 1.0 / math.sqrt(_LABS35_S0 * (dvec[0] ** 2 + dvec[1] ** 2)
                             + _LABS35_T0 * dvec[2] ** 2)
        cusps += [t_ * dvec, -t_ * dvec]
    P30 = np.array(cusps).T
    r_lc = max(float(np.max(np.abs(
        _f_labs_cusps(P30[0], P30[1], P30[2], 1.3)))),
        float(np.max(np.abs(_grad_cs(_f_labs_cusps, P30)))))
    n_a2 = 0
    for P3 in cusps:
        H = _hess33(_f_labs_cusps, P3)
        ev, Vv = np.linalg.eigh(H)
        evs = np.sort(np.abs(ev))[::-1]
        rank = int(np.sum(np.abs(ev) > 1e-5 * evs[0]))
        null = Vv[:, int(np.argmin(np.abs(ev)))]
        tt = 1e-2
        vals = [float(_f_labs_cusps(*(np.array(P3) + s_ * tt * null),
                                    1.3)) for s_ in (-2, -1, 1, 2)]
        d3 = (vals[3] - 2.0 * vals[2] + 2.0 * vals[1] - vals[0]) \
            / (2.0 * tt ** 3)
        if rank == 2 and abs(d3) > 1e-3:
            n_a2 += 1
    b7.append(("Labs sextic: 30 closed-form cusps on it, singular",
               r_lc, 1e-9))
    b7.append(("Labs sextic: all 30 are A2 (rank 2, cubic alive)",
               0.0 if n_a2 == 30 else 1.0, 0.5))

    # ... and its 10 nodes in the plane at infinity, at the D5 orbit
    # of (1 : 0 : (3 +- sqrt5)/8 : 0), each with homogeneous Hessian
    # rank 3 (the fourth null direction is Euler's).
    def _labsF4(x4, y4, z4, w4):
        prod = 1.0
        for j in range(5):
            aj = 2.0 * math.pi * j / 5.0
            prod = prod * (math.cos(aj) * x4 + math.sin(aj) * y4 - z4)
        return (z4 * prod - (_LABS35_S0 * (x4 * x4 + y4 * y4)
                             + _LABS35_T0 * z4 * z4 - w4 * w4) ** 3)

    def _labsG4(Q):
        g4 = np.zeros(4)
        for i in range(4):
            Qc = np.array(Q, complex)
            Qc[i] += 1j * 1e-20
            g4[i] = np.imag(_labsF4(*Qc)) / 1e-20
        return g4

    r_inf = 0.0
    n_rank3 = 0
    _SQ5 = math.sqrt(5.0)
    for zdir in ((3.0 + _SQ5) / 8.0, (3.0 - _SQ5) / 8.0):
        for k in range(5):
            aj = 2.0 * math.pi * k / 5.0
            Q = np.array([math.cos(aj), math.sin(aj), zdir, 0.0])
            r_inf = max(r_inf, abs(_labsF4(*Q)),
                        float(np.max(np.abs(_labsG4(Q)))))
            H4 = np.zeros((4, 4))
            for i in range(4):
                Qp = Q.copy()
                Qm = Q.copy()
                Qp[i] += 1e-5
                Qm[i] -= 1e-5
                H4[:, i] = (_labsG4(Qp) - _labsG4(Qm)) / 2e-5
            ev4 = np.sort(np.abs(np.linalg.eigvalsh(
                0.5 * (H4 + H4.T))))[::-1]
            if int(np.sum(ev4 > 1e-5 * ev4[0])) == 3:
                n_rank3 += 1
    b7.append(("Labs sextic: 10 nodes at infinity, singular", r_inf,
               1e-9))
    b7.append(("Labs sextic: infinity nodes have rank 3 (A1)",
               0.0 if n_rank3 == 10 else 1.0, 0.5))

    # Labs dodecic.  First the folding identity that pins F^{A2}_12 --
    # a wrong recursion coefficient shifts the critical values and
    # silently changes every count downstream.
    uu = rng.uniform(0.0, 2.0 * math.pi, 120)
    vv = rng.uniform(0.0, 2.0 * math.pi, 120)
    fx = np.cos(uu) + np.cos(vv) + np.cos(uu + vv)
    fy = np.sin(uu) + np.sin(vv) - np.sin(uu + vv)
    r_id = float(np.max(np.abs(
        _a2_fold(12, fx, fy)
        - (2.0 + 2.0 * (np.cos(12.0 * uu) + np.cos(12.0 * vv)
                        + np.cos(12.0 * (uu + vv)))))))
    b7.append(("dodecic: folding identity F(phi) = 2 + 2 tau_12",
               r_id, 1e-8))
    gxa, gya = _a2_fold_grad(12, fx[:20], fy[:20])
    hfd = 1e-6
    r_gr = max(
        float(np.max(np.abs(gxa - (_a2_fold(12, fx[:20] + hfd, fy[:20])
                                   - _a2_fold(12, fx[:20] - hfd,
                                              fy[:20])) / (2 * hfd)))),
        float(np.max(np.abs(gya - (_a2_fold(12, fx[:20], fy[:20] + hfd)
                                   - _a2_fold(12, fx[:20],
                                              fy[:20] - hfd))
                            / (2 * hfd)))))
    b7.append(("dodecic: analytic fold gradient matches differences",
               r_gr, 1e-4))

    # The critical point census, re-derived from scratch: the images of
    # the torus lattice points carry all of them (121 = 11^2, all
    # real), but the images landing ON the fold lines are not critical
    # points of F itself, so the exact gradient filters them.
    def _fold_newton(px_, py_):
        for _ in range(4):
            gx_, gy_ = _a2_fold_grad(12, px_, py_)
            dd = 1e-6
            g1 = _a2_fold_grad(12, px_ + dd, py_)
            g2 = _a2_fold_grad(12, px_ - dd, py_)
            g3 = _a2_fold_grad(12, px_, py_ + dd)
            g4 = _a2_fold_grad(12, px_, py_ - dd)
            H = np.array([[(g1[0] - g2[0]), (g3[0] - g4[0])],
                          [(g1[1] - g2[1]), (g3[1] - g4[1])]]) / (2 * dd)
            try:
                st = np.linalg.solve(0.5 * (H + H.T), [-gx_, -gy_])
            except np.linalg.LinAlgError:
                break
            px_, py_ = px_ + st[0], py_ + st[1]
            if st[0] ** 2 + st[1] ** 2 < 1e-26:
                break
        return px_, py_

    def _true_crit(cands):
        out = []
        for (px_, py_) in cands:
            gx_, gy_ = _a2_fold_grad(12, px_, py_)
            if math.hypot(gx_, gy_) > 1e-6:
                continue                     # fold-line image
            px_, py_ = _fold_newton(px_, py_)
            if any((px_ - q0_) ** 2 + (py_ - q1_) ** 2 < 1e-8
                   for q0_, q1_ in out):
                continue
            out.append((px_, py_))
        return out

    cand0, cand1 = [], []
    for a_ in range(24):
        for b_ in range(24):
            if a_ % 2 == 0 and b_ % 2 == 0:
                continue                     # tau = 3 -> value 8
            u_ = math.pi * a_ / 12.0
            v_ = math.pi * b_ / 12.0
            cand0.append((math.cos(u_) + math.cos(v_) + math.cos(u_ + v_),
                          math.sin(u_) + math.sin(v_) - math.sin(u_ + v_)))
    for a_ in range(36):
        for b_ in range(36):
            u_ = math.pi * a_ / 18.0
            v_ = math.pi * b_ / 18.0
            if (abs(math.sin(12 * u_) + math.sin(12 * (u_ + v_))) > 1e-9
                    or abs(math.sin(12 * v_)
                           + math.sin(12 * (u_ + v_))) > 1e-9):
                continue
            if abs(math.cos(12 * u_) + math.cos(12 * v_)
                   + math.cos(12 * (u_ + v_)) + 1.5) > 1e-9:
                continue                     # want tau = -3/2 -> value -1
            cand1.append((math.cos(u_) + math.cos(v_) + math.cos(u_ + v_),
                          math.sin(u_) + math.sin(v_) - math.sin(u_ + v_)))
    c0 = _true_crit(cand0)
    c1 = _true_crit(cand1)
    r_v0 = max([abs(_a2_fold(12, px_, py_)) for px_, py_ in c0] + [0.0])
    r_v1 = max([abs(_a2_fold(12, px_, py_) + 1.0)
                for px_, py_ in c1] + [0.0])
    b7.append(("dodecic: 66 critical points with value 0",
               0.0 if len(c0) == 66 else 1.0, 0.5))
    b7.append(("dodecic: 36 critical points with value -1",
               0.0 if len(c1) == 36 else 1.0, 0.5))
    b7.append(("dodecic: critical values exact", max(r_v0, r_v1), 1e-9))

    # The surface separates variables, so its Hessian is the fold's
    # 2 x 2 block plus g''(z) with g = (z^2-1)^6, and g'' vanishes
    # EXACTLY at z = +-1: an A5 point is a Morse fold point at value 0
    # against the sixth-order well, a node a Morse point at value -1
    # against g(0) = 1 with g''(0) = -12.
    def _fold_hess(px_, py_, dd=1e-6):
        g1 = _a2_fold_grad(12, px_ + dd, py_)
        g2 = _a2_fold_grad(12, px_ - dd, py_)
        g3 = _a2_fold_grad(12, px_, py_ + dd)
        g4 = _a2_fold_grad(12, px_, py_ - dd)
        H = np.array([[(g1[0] - g2[0]), (g3[0] - g4[0])],
                      [(g1[1] - g2[1]), (g3[1] - g4[1])]]) / (2 * dd)
        return 0.5 * (H + H.T)

    n_a5 = 0
    r_a5 = 0.0
    for (px_, py_) in c0:
        gx_, gy_ = _a2_fold_grad(12, px_, py_)
        ev2 = np.abs(np.linalg.eigvalsh(_fold_hess(px_, py_)))
        morse = float(ev2.min()) > 1e-4 * float(ev2.max())
        for zc in (1.0, -1.0):
            r_a5 = max(r_a5, abs(float(_f_labs_dodecic(px_, py_, zc,
                                                       1.3))),
                       abs(gx_), abs(gy_),
                       abs(12.0 * zc * (zc * zc - 1.0) ** 5))
            sixth = float(_f_labs_dodecic(px_, py_, zc * 1.05,
                                          1.3)) / 0.05 ** 6
            if morse and sixth > 1.0:
                n_a5 += 1
    n_a1 = 0
    for (px_, py_) in c1:
        gx_, gy_ = _a2_fold_grad(12, px_, py_)
        ev2 = np.abs(np.linalg.eigvalsh(_fold_hess(px_, py_)))
        r_a5 = max(r_a5, abs(float(_f_labs_dodecic(px_, py_, 0.0, 1.3))),
                   abs(gx_), abs(gy_))
        if float(ev2.min()) > 1e-4 * float(ev2.max()):
            n_a1 += 1                        # + g''(0) = -12 -> rank 3
    b7.append(("dodecic: 132 real A5 points verified",
               0.0 if n_a5 == 132 else 1.0, 0.5))
    b7.append(("dodecic: 36 real nodes in z = 0 verified",
               0.0 if n_a1 == 36 else 1.0, 0.5))
    b7.append(("dodecic: singular points on the surface, grad 0",
               r_a5, 1e-7))

    # Hyde sextic: the defining property IS the gate.  Random screws
    # of the reciprocal three-system: each axis must lie on its pitch
    # quadric, and its two envelope points must lie ON the sextic with
    # the axis direction tangent to it.
    aH, bH, cH = -1.0, 0.5, 2.0
    r_pq = r_tan = 0.0
    n_touch = 0
    for _ in range(40):
        w3 = rng.normal(size=3)
        v3 = -np.array([aH * w3[0], bH * w3[1], cH * w3[2]])
        hp = float(w3 @ v3 / (w3 @ w3))
        cax = np.cross(w3, v3) / (w3 @ w3)
        u3 = w3 / np.linalg.norm(w3)
        for t_ in (-1.7, 0.3, 2.2):
            xq, yq, zq = cax + t_ * u3
            r_pq = max(r_pq, abs(
                (hp + aH) * (hp + bH) * (hp + cH) + (hp + aH) * xq * xq
                + (hp + bH) * yq * yq + (hp + cH) * zq * zq))
        dabc = ((hp + bH) * (hp + cH) + (hp + aH) * (hp + cH)
                + (hp + aH) * (hp + bH))
        bq = 2.0 * float(cax @ u3)
        cq = float(cax @ cax) + dabc
        disc_ = bq * bq - 4.0 * cq
        if disc_ < 0.0:
            continue
        for sgn in (1.0, -1.0):
            Pt = cax + 0.5 * (-bq + sgn * math.sqrt(disc_)) * u3
            sc = max(1.0, abs(_f_hyde(Pt[0] + 0.5, Pt[1] - 0.3,
                                      Pt[2] + 0.4, 1.3)))
            r_pq = max(r_pq, abs(_f_hyde(Pt[0], Pt[1], Pt[2], 1.3)) / sc)
            g3_ = _grad_cs(_f_hyde, Pt.reshape(3, 1))[:, 0]
            gn = float(np.linalg.norm(g3_))
            if gn > 1e-6:
                r_tan = max(r_tan, abs(float(u3 @ g3_)) / gn)
                n_touch += 1
    b7.append(("Hyde: axes on their pitch quadrics, touch points on "
               "the sextic", r_pq, 1e-8))
    b7.append(("Hyde: the axes are TANGENT there", r_tan, 1e-7))
    b7.append(("Hyde: tangency actually sampled",
               0.0 if n_touch >= 30 else 1.0, 0.5))

    # ... its two real pinch points, in closed form on the middle-pitch
    # axis (the other four of the six are complex, matching the
    # source's 'only 2 can be seen in the real image') ...
    yp = math.sqrt((bH - aH) * (cH - bH))
    r_pp = 0.0
    for sy in (1.0, -1.0):
        r_pp = max(r_pp, abs(_f_hyde(0.0, sy * yp, 0.0, 1.3)),
                   float(np.max(np.abs(_grad_cs(
                       _f_hyde, np.array([[0.0], [sy * yp], [0.0]]))))))
    b7.append(("Hyde: 2 real pinch points singular", r_pp, 1e-8))

    # ... its cuspidal double curve (triple root of the pitch cubic:
    # the sphere rho^2 = p^2/3 - q0 cut by the quadric r-condition),
    # sampled and confirmed singular ...
    s1H = aH + bH + cH
    s2H = aH * bH + bH * cH + cH * aH
    s3H = aH * bH * cH
    R2H = s1H * s1H / 3.0 - s2H
    r_cc = 0.0
    n_cc = 0
    for _ in range(8):
        Pc = rng.normal(size=3)
        Pc *= math.sqrt(R2H) / np.linalg.norm(Pc)
        for _ in range(60):
            f1 = float(Pc @ Pc) - R2H
            f2 = (s3H + aH * Pc[0] ** 2 + bH * Pc[1] ** 2
                  + cH * Pc[2] ** 2 - s1H ** 3 / 27.0)
            J2 = np.array([2.0 * Pc, [2.0 * aH * Pc[0], 2.0 * bH * Pc[1],
                                      2.0 * cH * Pc[2]]])
            st, *_ = np.linalg.lstsq(J2, [-f1, -f2], rcond=None)
            Pc = Pc + st
            if float(st @ st) < 1e-26:
                break
        if abs(float(Pc @ Pc) - R2H) > 1e-9:
            continue
        n_cc += 1
        r_cc = max(r_cc, abs(_f_hyde(Pc[0], Pc[1], Pc[2], 1.3)),
                   float(np.max(np.abs(_grad_cs(_f_hyde,
                                                Pc.reshape(3, 1))))))
    b7.append(("Hyde: cuspidal curve sampled and singular", r_cc, 1e-7))
    b7.append(("Hyde: cuspidal curve samples found",
               0.0 if n_cc >= 5 else 1.0, 0.5))

    # ... and the family cross-check: at pitches (-3, -1, 4) the
    # discriminant is exactly MINUS the shipped Hunt sextic -- this
    # module's own MathWorld row -- two transcriptions meeting.
    b7.append(("Hyde at (-3,-1,4) is minus the Hunt sextic",
               _dev(_f_hyde(qx, qy, qz, 1.3, a=-3.0, b=-1.0, c=4.0),
                    -_f_hunt(qx, qy, qz, 1.3)), 1e-12))

    bad7 = ['%s:%.1e' % (nm, rv) for (nm, rv, tol) in b7 if rv > tol]
    ok &= not bad7
    print("algebraic: cuspidal-record singular sets (%d checks: "
          "30 A2 + 10 A1 on the sextic, 132 A5 + 36 A1 on the "
          "dodecic, Hyde's envelope) %s"
          % (len(b7), 'OK' if not bad7 else 'FAIL ' + ','.join(bad7)))

    # These are tubes around curves, so the genus IS the surface.  Check
    # it from the meshed Euler characteristic rather than trusting the
    # level: too large an ff fattens the tube until holes close and the
    # genus silently drops (the source documents exactly that for
    # Bretzel2), which no other gate here would notice.
    def _genus(V, T):
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        e = np.sort(e, axis=1)
        u, cnt = np.unique(e, axis=0, return_counts=True)
        if int((cnt != 2).sum()):
            return None                      # not closed; genus undefined
        parent = list(range(len(V)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a, b in u:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
        comps = len({find(i) for i in range(len(V))})
        chi = len(V) - len(u) + len(T)
        return (2 * comps - chi) // 2

    wrong = []
    # a documented genus of None means the row asserts no genus (the
    # deco-tetrahedron is a thickened link of four circles, not a
    # closed surface of a stated genus); skip those rather than %d a
    # None
    _genus_named = {k: g for k, g in NAMED_GENUS.items() if g is not None}
    for key, want in _genus_named.items():
        Vg, Tg = build_algebraic(key, 96)
        got = _genus(Vg, Tg) if len(Tg) else None
        if got != want:
            wrong.append('%s:%s!=%d' % (key, got, want))
    ok &= not wrong
    print("algebraic: %d named implicit surfaces have their documented "
          "genus %s" % (len(_genus_named),
                        'OK' if not wrong else 'FAIL ' + ','.join(wrong)))

    # The rim curve sweeps the open edge, so it must find exactly the
    # boundary edges and nothing else.  Checked two ways: a closed
    # surface must yield no loops at all, and on an open one the edges
    # of the returned chains must be precisely the once-used edges.
    def _rim_ok(key):
        V, T = build_algebraic(key, 48)
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        e = np.sort(e, axis=1)
        u, c = np.unique(e, axis=0, return_counts=True)
        nb = int((c == 1).sum())
        loops = boundary_loops(V, T, smooth=0)
        got = sum(len(p) if closed else len(p) - 1 for p, closed in loops)
        return nb, got

    bad = []
    for key in ('CLEBSCH', 'KREUZ', 'LABS'):
        nb, got = _rim_ok(key)
        if nb == 0 or got != nb:
            bad.append('%s:%d/%d' % (key, got, nb))
    for key in ('VMM_ORTHOCIRCLES', 'VMM_BRETZEL5'):
        V, T = build_algebraic(key, 48)
        if boundary_loops(V, T):
            bad.append(key + ':closed-surface-has-rim')
    ok &= not bad
    print("algebraic: rim curve spans exactly the open edge %s"
          % ('OK' if not bad else 'FAIL ' + ','.join(bad)))

    # The encyclopedia surfaces are named for a property, not for a
    # shape, so each is gated on its own property.  Every one of these
    # is an exact identity that a mistyped exponent destroys while
    # leaving a perfectly meshable surface behind.
    checks = []

    # Cartan: the whole of Oz lies on it, and the canopy is the cone
    # over the Agnesi cubic -- i.e. the cartesian and the parametric
    # forms agree, (u cos v, u sin v, u cos^3 v).
    zs = rng.uniform(-3.0, 3.0, 200)
    checks.append(("Cartan umbrella contains the isolated line Oz",
                   float(np.max(np.abs(_f_cartan(0.0 * zs, 0.0 * zs, zs,
                                                 1.3))))))
    uu = rng.uniform(0.2, 2.0, 200)
    vv = rng.uniform(0.0, 2.0 * math.pi, 200)
    checks.append(("Cartan umbrella is the cone over an Agnesi cubic",
                   float(np.max(np.abs(_f_cartan(
                       uu * np.cos(vv), uu * np.sin(vv),
                       uu * np.cos(vv) ** 3, 1.3))))))

    # Cassini: the section y = 0 is the circle x^2+z^2 = a^2 united
    # with the conjugate hyperbola x^2-z^2 = a^2 -- both exactly.
    tt = rng.uniform(0.0, 2.0 * math.pi, 200)
    checks.append(("Cassini section y=0 contains the circle x^2+z^2=a^2",
                   float(np.max(np.abs(_f_cassini(np.cos(tt), 0.0 * tt,
                                                  np.sin(tt), 1.3))))))
    tt = rng.uniform(-1.2, 1.2, 200)
    checks.append(("Cassini section y=0 contains x^2-z^2=a^2",
                   float(np.max(np.abs(_f_cassini(np.cosh(tt), 0.0 * tt,
                                                  np.sinh(tt), 1.3))))))
    # and the level curve at height z IS the Cassini oval of parameter
    # b = z: the product of the distances to (+-a, 0) equals z^2.
    px, py = rng.uniform(-2.0, 2.0, (2, 200))
    d1 = np.hypot(px + 1.0, py)
    d2 = np.hypot(px - 1.0, py)
    lvl = np.sqrt(d1 * d2)                   # the height whose oval this is
    checks.append(("Cassini level curves are Cassini ovals rr' = z^2",
                   float(np.max(np.abs(_f_cassini(px, py, lvl, 1.3))))
                   / float(np.max(d1 * d2)) ** 2))

    # Cassini of revolution: the bifocal equation r r' = b^2.
    a_, b_ = 1.0, 1.2
    th = rng.uniform(0.0, math.pi, 300)
    ph = rng.uniform(0.0, 2.0 * math.pi, 300)
    # The polar form about the focal axis Ox is r^4 - 2a^2 r^2 cos2t
    # + a^4 = b^4, so solve it for r on each ray.
    ct = np.cos(th)
    c2t = 2.0 * ct * ct - 1.0                # cos 2t
    disc = b_ ** 4 - a_ ** 4 * (1.0 - c2t * c2t)
    r2 = a_ * a_ * c2t + np.sqrt(np.maximum(disc, 0.0))
    keep = r2 > 1e-9
    r = np.sqrt(r2[keep])
    px = r * ct[keep]
    py = r * np.sin(th[keep]) * np.cos(ph[keep])
    pz = r * np.sin(th[keep]) * np.sin(ph[keep])
    rr = (np.sqrt((px + a_) ** 2 + py * py + pz * pz)
          * np.sqrt((px - a_) ** 2 + py * py + pz * pz))
    checks.append(("Cassini of revolution obeys the bifocal rr' = b^2",
                   float(np.max(np.abs(rr - b_ * b_)))))
    checks.append(("Cassini of revolution: those points are on it",
                   float(np.max(np.abs(_f_cassini_rev(px, py, pz, 1.3))))))

    # Titeica: on the graph z = a^3/(xy) the Gauss curvature K and the
    # distance d from the origin to the tangent plane satisfy
    # d^4 / K = 27 a^6 -- constant, which is the DEFINITION of a
    # Titeica surface (the source prints 26; 27 is what its own K and d
    # give, and what the surface has).
    a_ = 1.0
    px, py = rng.uniform(0.6, 2.2, (2, 300))
    pz = a_ ** 3 / (px * py)
    p_ = -a_ ** 3 / (px ** 2 * py)           # z_x
    q_ = -a_ ** 3 / (px * py ** 2)           # z_y
    r_ = 2.0 * a_ ** 3 / (px ** 3 * py)      # z_xx
    s_ = a_ ** 3 / (px ** 2 * py ** 2)       # z_xy
    t_ = 2.0 * a_ ** 3 / (px * py ** 3)      # z_yy
    Kt = (r_ * t_ - s_ * s_) / (1.0 + p_ * p_ + q_ * q_) ** 2
    dt = np.abs(p_ * px + q_ * py - pz) / np.sqrt(p_ * p_ + q_ * q_ + 1.0)
    ratio = dt ** 4 / Kt
    checks.append(("Titeica surface has d^4/K = 27 a^6 constant",
                   float(np.max(np.abs(ratio - 27.0 * a_ ** 6)))
                   / (27.0 * a_ ** 6)))
    checks.append(("Titeica: those graph points satisfy xyz = a^3",
                   float(np.max(np.abs(_f_titeica(px, py, pz, 1.3))))))

    # Fresnel: the four conical points where the two shells meet, in
    # the closed form the chapter prints for 0 < a < b < c.
    a_, b_, c_ = 1.0, 1.2, 1.5
    den = c_ * c_ - a_ * a_
    xs = c_ * math.sqrt((b_ * b_ - a_ * a_) / den)
    zs = a_ * math.sqrt((c_ * c_ - b_ * b_) / den)
    Pf = np.array([[sx * xs, 0.0, sz * zs]
                   for sx in (1, -1) for sz in (1, -1)]).T
    checks.append(("Fresnel: the four printed conical points lie on it",
                   float(np.max(np.abs(_f_fresnel(Pf[0], Pf[1], Pf[2],
                                                  1.3))))))
    checks.append(("Fresnel: the gradient vanishes at all four",
                   float(np.max(np.abs(_grad_cs(_f_fresnel, Pf))))))

    # Moebius surface: the chapter's ruling parametrisation satisfies
    # the cubic, the printed quartic form is y times the cubic, and the
    # printed self-intersection line x = -a, y = z lies on it.
    us = rng.uniform(-0.8, 0.8, 200)
    vs = rng.uniform(0.0, 2.0 * math.pi, 200)
    rad = 1.0 + us * np.cos(vs / 2.0)
    mx, my, mz = rad * np.cos(vs), rad * np.sin(vs), us * np.sin(vs / 2.0)
    checks.append(("Moebius: ruled parametrisation lies on the cubic",
                   float(np.max(np.abs(_f_mobius_surface(mx, my, mz,
                                                         1.3))))))
    qx2, qy2, qz2 = rng.uniform(-2.0, 2.0, (3, 200))
    quart = ((qx2 * qx2 + qy2 * qy2) * (qy2 - qz2) ** 2
             - (qy2 + qx2 * qz2) ** 2)
    cub = qy2 * _f_mobius_surface(qx2, qy2, qz2, 1.3)
    checks.append(("Moebius: printed quartic equals y times the cubic",
                   float(np.max(np.abs(quart - cub)))
                   / float(np.max(np.abs(quart)))))
    tt = rng.uniform(-2.0, 2.0, 100)
    checks.append(("Moebius: self-intersection line x=-a, y=z is on it",
                   float(np.max(np.abs(_f_mobius_surface(
                       -1.0 + 0.0 * tt, tt, tt, 1.3))))))

    # Sine surface: swept by (sin u, sin v, sin(u+v)), and the two
    # cartesian forms the chapter prints are the same polynomial.
    su = rng.uniform(0.0, 2.0 * math.pi, 300)
    sv = rng.uniform(0.0, 2.0 * math.pi, 300)
    checks.append(("Sine: parametrisation (sin u, sin v, sin(u+v))",
                   float(np.max(np.abs(_f_sine_surface(
                       np.sin(su), np.sin(sv), np.sin(su + sv),
                       1.3))))))
    alt = (qx2 ** 4 + qy2 ** 4 + qz2 ** 4
           - 2.0 * (qx2 * qx2 * qy2 * qy2 + qy2 * qy2 * qz2 * qz2
                    + qz2 * qz2 * qx2 * qx2)
           + 4.0 * qx2 * qx2 * qy2 * qy2 * qz2 * qz2)
    checks.append(("Sine: the two printed cartesian forms agree",
                   float(np.max(np.abs(_f_sine_surface(qx2, qy2, qz2,
                                                       1.3) - alt)))
                   / float(np.max(np.abs(alt)))))

    # Darboux cyclide.  The gate that earns its keep: with the cubic
    # term switched off the quartic must be EXACTLY the torus of the
    # same radii, compared against an independently written torus
    # equation rather than against itself.  A mistyped coefficient in
    # the derivation of (p, q, s, g) still meshes and still looks like
    # a cyclide, so nothing but this identity would catch it.
    for _R, _r in ((1.0, 0.45), (1.3, 0.2), (0.6, 0.55)):
        tor = ((qx2 * qx2 + qy2 * qy2 + qz2 * qz2
                + _R * _R - _r * _r) ** 2
               - 4.0 * _R * _R * (qx2 * qx2 + qy2 * qy2))
        got = _f_darboux_cyclide(qx2, qy2, qz2, 1.3, skew=0.0, lean=0.0,
                                 rise=0.0, ring=_R, tube=_r)
        checks.append(("Cyclide: skew 0 is exactly the torus (%.2f, %.2f)"
                       % (_R, _r),
                       float(np.max(np.abs(got - tor)))
                       / float(np.max(np.abs(tor)))))
    # ... and with the cubic term ON it must NOT be, or the parameter
    # does nothing and the preset is a duplicate torus.
    _bent = _f_darboux_cyclide(qx2, qy2, qz2, 1.3, skew=0.9,
                               ring=1.0, tube=0.45)
    _flat = _f_darboux_cyclide(qx2, qy2, qz2, 1.3, skew=0.0,
                              ring=1.0, tube=0.45)
    checks.append(("Cyclide: the skew actually deforms it",
                   0.0 if float(np.max(np.abs(_bent - _flat))) > 0.1
                   else 1.0))
    # Compactness is a consequence of the quartic leading term, so it
    # is checkable rather than assumed: far out, F must be positive
    # for every member the sliders reach.
    _far = 6.0 * rng.uniform(-1.0, 1.0, (3, 200))
    _far = _far / np.maximum(np.sqrt((_far ** 2).sum(0)), 1e-9) * 6.0
    checks.append(("Cyclide: positive far from the origin, so compact",
                   0.0 if float(np.min(_f_darboux_cyclide(
                       _far[0], _far[1], _far[2], 1.3, skew=1.2,
                       lean=1.2, rise=1.2, ring=1.2,
                       tube=0.05))) > 0.0 else 1.0))

    worst = ['%s:%.1e' % (n, d) for n, d in checks if not (d < 1e-10)]
    ok &= not worst
    print("algebraic: %d encyclopedia-surface properties hold %s"
          % (len(checks), 'OK' if not worst else 'FAIL ' + ','.join(worst)))

    # The MathWorld gallery, gated on exactly what each page prints.
    checks = []
    qx3, qy3, qz3 = rng.uniform(-1.5, 1.5, (3, 250))

    # Peano: along every line through the origin the height
    # h = (2x^2-y)(y-x^2) has a strict local max at 0 ...
    def _peano_h(px, py):
        return -_f_peano(px, py, 0.0 * px, 1.3)

    th = rng.uniform(0.0, 2.0 * math.pi, 128)
    cth, sth = np.cos(th), np.sin(th)
    keep = np.abs(sth) > 1e-3
    cth, sth = cth[keep], sth[keep]
    # t small enough that t < |s| / (2 c^2), where the sign is forced
    tl = 0.35 * np.abs(sth) / (2.0 * cth * cth + np.abs(sth))
    hline = _peano_h(tl * cth, tl * sth)
    haxis = _peano_h(np.array([0.3, -0.3]), np.zeros(2))
    checks.append(("Peano: strict max on every line through 0",
                   0.0 if (np.all(hline < 0) and np.all(haxis < 0))
                   else 1.0))
    # ... yet between the parabolas the height is POSITIVE arbitrarily
    # close to the origin, so 0 is not a local max of the surface.
    xs = rng.uniform(0.01, 0.5, 64)
    hmid = _peano_h(xs, 1.5 * xs * xs)
    checks.append(("Peano: positive between the parabolas",
                   0.0 if np.all(hmid > 0) else 1.0))

    checks += [
        ("Chair symmetry (x,y,z)->(y,x,-z)",
         _dev(_f_chair(qx3, qy3, qz3, 1.3),
              _f_chair(qy3, qx3, -qz3, 1.3))),
        ("Chair sign flips",
         _dev(_f_chair(qx3, qy3, qz3, 1.3),
              _f_chair(-qx3, qy3, qz3, 1.3))
         + _dev(_f_chair(qx3, qy3, qz3, 1.3),
                _f_chair(qx3, -qy3, qz3, 1.3))),
        ("Hunt sign symmetries",
         _dev(_f_hunt(qx3, qy3, qz3, 1.3), _f_hunt(-qx3, qy3, qz3, 1.3))
         + _dev(_f_hunt(qx3, qy3, qz3, 1.3),
                _f_hunt(qx3, -qy3, qz3, 1.3))
         + _dev(_f_hunt(qx3, qy3, qz3, 1.3),
                _f_hunt(qx3, qy3, -qz3, 1.3))),
        ("Miter sign symmetries",
         _dev(_f_miter(qx3, qy3, qz3, 1.3),
              _f_miter(-qx3, qy3, qz3, 1.3))
         + _dev(_f_miter(qx3, qy3, qz3, 1.3),
                _f_miter(qx3, -qy3, qz3, 1.3))
         + _dev(_f_miter(qx3, qy3, qz3, 1.3),
                _f_miter(qx3, qy3, -qz3, 1.3))),
        ("Tooth == Goursat octahedral at (0,-1,0)",
         _dev(_f_tooth(qx3, qy3, qz3, 1.3),
              _goursat().FAMILY_FIELD['OCT4'](qx3, qy3, qz3,
                                              (0.0, -1.0, 0.0), 1.0))),
    ]

    # Crossed trough and handkerchief: the pages print the Gaussian
    # curvature of the graphs, which follows from the second
    # fundamental form -- re-derived here from the graphs' own partial
    # derivatives, so a wrong exponent in either copy breaks it.
    gx, gy = rng.uniform(-1.5, 1.5, (2, 250))
    den = (1.0 + 4.0 * gx ** 2 * gy ** 4 + 4.0 * gx ** 4 * gy ** 2)
    k_graph = ((2.0 * gy * gy) * (2.0 * gx * gx) - (4.0 * gx * gy) ** 2) \
        / den ** 2
    k_print = -12.0 * gx * gx * gy * gy \
        / (1.0 + 4.0 * gx ** 4 * gy ** 2 + 4.0 * gx ** 2 * gy ** 4) ** 2
    checks.append(("Crossed trough printed K matches its graph",
                   float(np.max(np.abs(k_graph - k_print)))))
    zx = gx * gx + gy * gy + 4.0 * gx
    zy = 2.0 * gx * gy - 4.0 * gy
    k_graph = ((2.0 * gx + 4.0) * (2.0 * gx - 4.0) - 4.0 * gy * gy) \
        / (1.0 + zx * zx + zy * zy) ** 2
    k_print = 4.0 * (-4.0 + gx * gx - gy * gy) \
        / (1.0 + 16.0 * gx ** 2 + 8.0 * gx ** 3 + gx ** 4
           + 16.0 * gy ** 2 - 8.0 * gx * gy ** 2
           + 6.0 * gx ** 2 * gy ** 2 + gy ** 4) ** 2
    checks.append(("Handkerchief printed K matches its graph",
                   float(np.max(np.abs(k_graph - k_print)))))
    checks.append(("Handkerchief stationary points (0,0) and (-4,0)",
                   float(np.max(np.abs(_grad_cs(
                       _f_handkerchief,
                       np.array([[0.0, -4.0], [0.0, 0.0],
                                 [0.0, 32.0 / 3.0]]))[:2, :])))))

    # Kiss: the corrected parametrisation (the page's own carries a
    # stray 1/2 -- see the section comment) sweeps the implicit
    # surface.
    kv = rng.uniform(0.05, 0.95, 200)
    ku = rng.uniform(0.0, 2.0 * math.pi, 200)
    kr = kv * kv * np.sqrt(1.0 - kv)
    checks.append(("Kiss: parametrisation sweeps x^2+y^2 = (1-z)z^4",
                   float(np.max(np.abs(_f_kiss(kr * np.cos(ku),
                                               kr * np.sin(ku), kv,
                                               1.3))))))

    # Nordstrand's weird surface: all ELEVEN printed double points.
    nw = np.array([
        (0.4, 0.0, 0.0), (-0.4, 0.0, 0.0),
        (-2.0 / 15, 2.0 / 15, 2.0 / 15),
        (0.0, 0.0, -0.4), (0.0, 0.0, 0.4), (0.0, 0.4, 0.0),
        (0.0, -0.4, 0.0), (0.4, 0.4, 0.4),
        (2.0 / 15, 2.0 / 15, -2.0 / 15),
        (2.0 / 15, -2.0 / 15, 2.0 / 15), (0.0, 0.0, 0.0)]).T
    checks.append(("Nordstrand's 11 double points are on the surface",
                   float(np.max(np.abs(_f_nordstrand_weird(
                       nw[0], nw[1], nw[2], 1.3))))))
    checks.append(("Nordstrand's 11 double points are singular",
                   float(np.max(np.abs(_grad_cs(_f_nordstrand_weird,
                                                nw))))))

    worst = ['%s:%.1e' % (n, d) for n, d in checks if not (d < 1e-10)]
    ok &= not worst
    print("algebraic: %d MathWorld-gallery properties hold %s"
          % (len(checks), 'OK' if not worst else 'FAIL ' + ','.join(worst)))

    orphan = sorted(set(PRESETS) - set(SURFACE_FAMILY))
    fams = {f for f, _ in FAMILIES}
    stray = sorted(f for f in set(SURFACE_FAMILY.values()) if f not in fams)
    good = not orphan and not stray
    ok &= good
    print("algebraic: %d presets all mapped to a declared family %s"
          % (len(PRESETS), 'OK' if good else
             'FAIL orphan=%s stray=%s' % (orphan, stray)))

    thin, empty = [], []
    for key in PRESETS:
        V, T = build_algebraic(key, 40)
        if len(V) < 100 or len(T) < 200 or not np.all(np.isfinite(V)):
            empty.append(key)
            continue
        ext = V.max(axis=0) - V.min(axis=0)
        if float(ext.max()) > 2.0 + 1e-6:
            empty.append(key + '(oversize)')
        elif float(ext.min() / ext.max()) < 0.05:
            thin.append('%s:%.3f' % (key, ext.min() / ext.max()))
    good = not thin and not empty
    ok &= good
    print("algebraic: %d presets mesh solid, finite, in the 2 m cube %s"
          % (len(PRESETS), 'OK' if good else
             'FAIL empty=%s thin=%s' % (empty, thin)))

    # Bouligand's pillow is stated by the source in two forms, an
    # implicit one and an explicit one.  Feeding the explicit height
    # into the implicit equation checks the transcription of both at
    # once -- which no picture of the surface could do.
    a = 1.0
    worst = 0.0
    for x, y in ((0.3, 0.4), (0.8, -0.2), (0.0, 0.9), (-0.55, 0.71)):
        z = math.sqrt((a * a - x * x) * (a * a - y * y)) / (a * math.sqrt(2))
        worst = max(worst, abs(PRESETS['CUSHION'][1](x, y, z, 0.0)))
    assert worst < 1e-12, worst
    print("cushion: the source's implicit and explicit forms agree to "
          "%.0e" % worst)

    # The three new encyclopedia surfaces must actually have a level
    # set inside the box they are clipped to -- an empty one renders as
    # nothing at all and looks like a missing feature.
    for key in ('HENRICI', 'CUSHION', 'CASSINI_3D'):
        _lbl, fn, _shape, clip = PRESETS[key]
        g = np.linspace(-clip, clip, 33)
        X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
        V = fn(X, Y, Z, 0.0)
        assert float(V.min()) < 0.0 < float(V.max()), key
    print("henrici / cushion / cassinian: all three cross zero inside "
          "their clip boxes")

    # Node counts from the singular-point solver, against the published
    # record for each surface.  Only counts the solver has reproduced
    # independently are gated: the Barth sextic's 65 nodes include 15 on
    # the plane at infinity, so 50 lie in the affine chart; the decic's
    # 345 likewise include 45 at infinity.
    want = {'CAYLEY': 4, 'KUMMER': 16, 'BARTH': 50, 'TOGLIATTI': 31,
            'BARTH_DECIC': 300}
    got = {}
    for key, n in want.items():
        if key not in PRESETS:
            continue
        _p, codes, _c, info = singular_analysis(key)
        got[key] = int(np.sum(np.asarray(codes) == 0))
    good = all(got[k] == want[k] for k in got)
    ok &= good
    print("algebraic: real node counts %s %s"
          % (', '.join('%s %d' % kv for kv in got.items()),
             'OK' if good else 'FAIL want %s' % want))

    # The shipped analyses must describe the equations as they now are.
    # A stale entry is harmless at run time (it stops matching and the
    # preset is solved live) but it means the bake was forgotten.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        missing, stale = stale_baked()
    good = not missing and not stale
    ok &= good
    print("algebraic: %d baked singular analyses, all current %s"
          % (len(baked_analyses()), 'OK' if good else
             'FAIL missing=%s stale=%s -- run python '
             'tools/bake_singular_points.py' % (missing, stale)))
    # and the lookup really serves them: a solve that would take most of
    # a minute live comes back at once
    import time as _t
    t0 = _t.time()
    s_mu, s_fold, s_par = operator_defaults('SARTI_DODECIC')
    _p, codes, _c, info = singular_analysis.__wrapped__(
        'SARTI_DODECIC', s_mu, s_fold, **s_par)
    dt = _t.time() - t0
    good = bool(info[3]) and int(np.sum(codes == 0)) > 0 and dt < 5.0
    ok &= good
    print("algebraic: Sarti dodecic served from the bake (%d nodes, %.2fs)"
          " %s" % (int(np.sum(codes == 0)), dt, 'OK' if good else 'FAIL'))

    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("algebraic surfaces self-test failed")

