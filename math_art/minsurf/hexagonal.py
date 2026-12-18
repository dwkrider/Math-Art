# Exact Weierstrass engine for the HEXAGONAL genus-3 triply periodic
# minimal surfaces -- Schwarz's H surface today, with room for CLP and
# the Lidinoid, which share the construction.
#
# These are the TPMS that the repo's nodal machinery cannot reach.  A
# nodal surface is a trigonometric polynomial whose zero set happens to
# sit close to a minimal surface; it is an approximation, and for
# Schwarz H no such approximation has ever been published (the Fisher et
# al. 2023 catalogue, which collects every known nodal fit, omits it).
# The alternative route is to stop approximating and integrate the
# Weierstrass representation of the real surface, which is what this
# module does.
#
#   X = Re Int (phi1, phi2, phi3) dz,
#   phi1 = (1/2)(1/g - g) dh,  phi2 = (i/2)(1/g + g) dh,  phi3 = dh.
#
# The H-surface data lives on the square torus C / (Z + i Z) and is due
# to Schwarz; the presentation followed here -- theta-function Gauss map
# with a flat height differential -- is Weber's:
#
#   tau = i,  a0 = 1/4,  dh = dz,
#   G2(z) = theta11(z - a0, tau) / theta11(z + a0, tau),
#   g(z)  = G2(z)^(2/3),
#   domain  x in [0, a0],  y in [0, Im(tau)/2].
#
# The 2/3 power is the whole character of the surface: it makes g a
# three-sheeted cover, which is what produces the three-fold symmetry of
# the hexagonal cell, and it puts a branch point at the corner z = a0
# where g vanishes.  That point is an ordinary FLAT point of the
# surface, not an end -- the metric (|g| + 1/|g|)|dh| blows up there like
# s^(-2/3), which is integrable, so the point sits at finite distance.
# `_domain_u` handles it by substitution rather than by avoidance.
#
# Nothing about the hexagonal lattice is put in by hand.  The four
# boundary curves of the fundamental patch are measured, classified as
# straight lines or planar geodesics, turned into Schwarz reflections,
# and the period lattice is read off the group they generate.  That it
# comes out hexagonal -- two equal generators at 120 degrees, both
# perpendicular to the third -- is therefore a result and a check, not
# an assumption; `_selftest` gates on it.
#
# References:
# - H. A. Schwarz, "Bestimmung einer speziellen Minimalflaeche",
#   Gesammelte Mathematische Abhandlungen, Springer (1890) -- the H
#   surface and the reflection principle used to extend it.
# - K. Weierstrass (1866) and A. Enneper (1864), the representation
#   formula integrated here.
# - M. Weber, "Schwarz' H surface", minimalsurfaces.blog (Indiana
#   University); the theta-function Gauss map, the modulus tau = i and
#   the branch value a0 = 1/4 are taken from the accompanying notebook.
# - A. H. Schoen, "Infinite periodic minimal surfaces without
#   self-intersections", NASA TN D-5541 (1970) -- H in the wider family.
# - H. G. von Schnering and R. Nesper, "Nodal surfaces of Fourier
#   series", Z. Phys. B 83 (1991) -- the nodal method, for contrast:
#   it is what does NOT reach this surface.
# - A. H. Fisher et al., "A catalogue of nodal approximations to triply
#   periodic minimal surfaces" (2023) -- confirms no published nodal
#   formula exists for H.

import math

import numpy as np

SQRT3 = math.sqrt(3.0)

try:
    from .. import geom_cache as _geom_cache
except ImportError:  # flat import outside the package
    import geom_cache as _geom_cache

# --------------------------------------------------------------------
# Weierstrass data
# --------------------------------------------------------------------
# Torus modulus and the nome.  |q| = e^-pi ~ 0.0432, so the theta series
# converges geometrically and a dozen terms are already at round-off;
# 24 is free and leaves headroom if tau is ever made a parameter.
_TAU = 1j
_Q = np.exp(1j * np.pi * _TAU)
_A0 = 0.25
_Y1 = 0.5                                  # Im(tau) / 2
_TERMS = 24

_N = np.arange(_TERMS)
_COEF = ((-1.0) ** _N) * _Q ** ((_N + 0.5) ** 2)
_K = np.pi * (2 * _N + 1).astype(float)


def _theta11(z, q=None):
    """The odd Jacobi theta function in Weber's normalisation, period 1
    in z:  theta11(z, tau) = 2 sum (-1)^n q^((n+1/2)^2) sin((2n+1) pi z).

    `q` is the nome exp(i pi tau).  It is a PARAMETER, not the module
    constant, because the surfaces on this branch do not share a torus:
    H sits on tau = i, CLP on 2i, and the Lidinoid and rPD on moduli
    fixed by their own period conditions.  Evaluating one surface's
    theta with another's nome silently returns a nearly constant Gauss
    map, and a constant Gauss map is a PLANE -- which passes a mean
    curvature test perfectly while being the wrong surface entirely.
    """
    if q is None:
        coef, k = _COEF, _K
    else:
        n = np.arange(_TERMS)
        coef = ((-1.0) ** n) * q ** ((n + 0.5) ** 2)
        k = np.pi * (2 * n + 1).astype(float)
    ang = np.multiply.outer(np.asarray(z, dtype=complex), k)
    return 2.0 * np.sum(coef * np.sin(ang), axis=-1)


def _log_g2(D, Z):
    """log G2 over the grid, on a CONTINUOUS branch.

    `D` is z - a0, passed in as its own array rather than recomputed
    here as a subtraction.  That is not fussiness: the grid is graded
    into the branch point, so its last samples sit ~1e-19 away from a0,
    and forming (x - a0) in float64 at that distance returns exactly
    zero -- every significant digit is lost to cancellation and the
    Gauss map collapses to 0/0.

    G2 is holomorphic and non-vanishing on the open rectangle (theta11
    vanishes only on the lattice, and the only lattice point in the
    closed domain is the corner z = a0), so a continuous logarithm
    exists.  It is obtained by unwrapping the principal branch up the
    left edge, where G2 = -1 and nothing is near a zero, and then along
    each row from there.
    """
    L = np.log(_theta11(D)) - np.log(_theta11(Z + _A0))
    im = np.imag(L)
    im[0] = np.unwrap(im[0])
    im = np.unwrap(im, axis=0)
    return np.real(L) + 1j * im


def _forms(D, Z, theta):
    """(phi1, phi2, phi3) / dz at every sample, rotated by the associate
    angle.  dh = dz, so the dz is carried by the quadrature."""
    g = np.exp((2.0 / 3.0) * _log_g2(D, Z))
    inv = 1.0 / g
    rot = np.exp(1j * float(theta))
    return (np.stack([0.5 * (inv - g), 0.5j * (inv + g),
                      np.ones_like(g)], axis=-1) * rot)


def _domain_u(nu):
    """The x samples, as the substituted variable u with x = a0 - u^3.

    Near the branch point the integrand of phi2 grows like s^(-2/3) in
    s = a0 - x.  That is integrable -- the surface is perfectly regular
    there -- but a trapezoid rule on uniform x samples converges against
    it at a dismal rate, and the last interval, whose sample sits right
    on the pole, dominates the whole answer: the patch came out with a
    diameter of 36 at one resolution and 5 at another before this was
    fixed.

    Substituting s = u^3 cancels the exponent exactly: the integrand
    times ds/du = 3u^2 behaves like u^(-2) * u^2, which is bounded, so
    the ordinary rule is second-order accurate right up to the corner.
    The quadrature must then run IN u -- putting these nodes into a rule
    over x buys nothing.  u descends so that x ascends; the last sample
    stops a hair above zero because the integrand is genuinely infinite
    at the point even though the integral through it is not.
    """
    u = np.linspace(_A0 ** (1.0 / 3.0), 0.0, int(nu))
    u[-1] = u[0] * 1e-6
    return u


def h_patch(nu=70, nv=140, theta=0.0, refine=4):
    """The fundamental patch: (nu, nv, 3) points.

    Integrated up the left edge first (dz = i dy, no singularity
    anywhere on it) and then outward along each row in u, so the branch
    point is approached only at the very end of the very last row.

    The QUADRATURE grid and the MESH grid are deliberately different.
    Grading into the branch point is what makes the integral converge,
    but it also drives consecutive samples to within 1e-9 of each other
    there, and vertices that close together cannot survive being welded
    to the neighbouring copies of the patch -- the weld has to be loose
    enough to close the seams, so it collapses the cluster instead and
    tears holes in the assembled cell.  So the integration runs on the
    graded grid at `refine` times the density, and the result is
    interpolated onto a mesh grid uniform in x, where every vertex is a
    comfortable distance from its neighbours.
    """
    nu, nv = int(nu), int(nv)
    u = _domain_u(max(8, nu * int(refine)))
    s = u ** 3                                    # a0 - x, exactly
    ys = np.linspace(0.0, _Y1, nv)
    Z = (_A0 - s)[:, None] + 1j * ys[None, :]
    D = (-s[:, None]) + 1j * ys[None, :]
    W = _forms(D, Z, theta)

    F = np.zeros((len(u), nv, 3), dtype=complex)
    dy = ys[1] - ys[0]
    col = W[0]
    F[0, 1:] = np.cumsum(0.5 * (col[:-1] + col[1:]) * (1j * dy), axis=0)
    V = W * (3.0 * u ** 2)[:, None, None]         # integrand * dx/du
    du = -np.diff(u)[:, None, None]               # positive: u descends
    F[1:] = F[0][None, :, :] + np.cumsum(
        0.5 * (V[:-1] + V[1:]) * du, axis=0)
    P = np.real(F)

    xs_int = _A0 - s                              # ascending
    xs_out = np.linspace(0.0, _A0, nu)
    out = np.empty((nu, nv, 3))
    for j in range(nv):
        for k in range(3):
            out[:, j, k] = np.interp(xs_out, xs_int, P[:, j, k])
    return out


# --------------------------------------------------------------------
# Schwarz extension
# --------------------------------------------------------------------
# The reflection principle: a minimal surface continues analytically
# across a straight line lying in it by a half-turn about that line, and
# across a curve along which it meets a plane orthogonally by reflection
# in that plane.  So the symmetry group is not chosen -- it is read off
# the boundary of the patch, once the patch is known.

def _classify(C):
    """Straightness and planarity of a polyline, each as a residual
    divided by the curve's own length so the numbers are scale-free.
    Also returns the best-fit plane normal and the centroid."""
    C = np.asarray(C, float)
    L = float(np.sum(np.linalg.norm(np.diff(C, axis=0), axis=1))) or 1.0
    d = C[-1] - C[0]
    dn = d / max(float(np.linalg.norm(d)), 1e-300)
    straight = float(np.max(np.linalg.norm(
        np.cross(C - C[0], dn), axis=1))) / L
    Q = C - C.mean(0)
    _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    planar = float(np.max(np.abs(Q @ Vt[2]))) / L
    return straight, planar, Vt[2], C.mean(0)


def _mirror(n, d):
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    M = np.eye(4)
    M[:3, :3] = np.eye(3) - 2.0 * np.outer(n, n)
    M[:3, 3] = 2.0 * d * n
    return M


def _halfturn(p, v):
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    R = 2.0 * np.outer(v, v) - np.eye(3)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = np.asarray(p, float) - R @ np.asarray(p, float)
    return M


def _snap_axis(v, step=30.0, tol=1e-2):
    """Snap a direction to the nearest hexagonal axis.

    The measured normals and axis directions come out within 1e-5 of
    multiples of 30 degrees in the xy-plane, or of z.  Snapping them to
    exactly that costs nothing in fidelity -- it is a 1e-5 correction to
    a quantity the surface's own symmetry forces -- and it buys
    everything downstream: the generators become exact, so composing
    them stays exact, and the group closes instead of drifting.

    Only the DIRECTIONS are snapped.  Plane offsets and axis positions
    are genuine measurements of where the surface sits and are left
    alone.
    """
    v = np.asarray(v, float)
    v = v / max(float(np.linalg.norm(v)), 1e-300)
    if abs(v[2]) > 1.0 - tol:
        return np.array([0.0, 0.0, math.copysign(1.0, v[2])])
    if abs(v[2]) > tol:
        return v                                 # not an axis we know
    ang = math.degrees(math.atan2(v[1], v[0]))
    k = round(ang / step)
    if abs(ang - step * k) > step * tol:
        return v
    a = math.radians(step * k)
    return np.array([math.cos(a), math.sin(a), 0.0])


def h_generators(P, tol=1e-3):
    """One Schwarz generator per boundary curve of the patch, with the
    kind of each (for the self-test to report).

    Straightness is tested BEFORE planarity because a straight line is
    trivially planar; the half-turn is the correct continuation.
    """
    gens, kinds = [], []
    edges = (('x=0', P[0, :]), ('x=a0', P[-1, :]),
             ('y=0', P[:, 0]), ('y=y1', P[:, -1]))
    for name, C in edges:
        straight, planar, nrm, cen = _classify(C)
        if straight < tol:
            # least squares over the WHOLE edge, not the two endpoints:
            # the endpoints are the two samples with the most quadrature
            # behind them, and a chord through them misses the fitted
            # line by enough that the half-turn no longer maps the edge
            # onto itself to the precision the weld needs.
            v = _snap_axis(np.linalg.svd(C - C.mean(0),
                                        full_matrices=False)[2][0])
            p = C.mean(0)
            gens.append(_halfturn(p, v))
            kinds.append((name, 'halfturn', straight))
        elif planar < tol:
            n = _snap_axis(nrm)
            gens.append(_mirror(n, float(np.dot(cen, n))))
            kinds.append((name, 'mirror', planar))
        else:
            kinds.append((name, 'neither', min(straight, planar)))
    return gens, kinds


class _Rotations:
    """The point group, discovered and then SNAPPED TO.

    The generators are measured off a numerically integrated patch, so
    each carries an error of order 1e-5 -- the half-turn axis is fitted
    to a polyline, not read from a formula.  Composing them freely
    accumulates that error, and then two words that denote the same
    isometry differ in the tenth decimal and are counted as two.  Left
    alone the closure never closes: the element count doubles with every
    generation and eventually manufactures "translations" of length 3e-4
    that are really the identity plus drift.

    The rotation parts, however, form a FINITE group, so they can be
    collected once and thereafter snapped to.  Every composition
    replaces its rotation by the canonical representative it is nearest
    to, which stops the error compounding and lets the closure terminate.
    (`weierstrass.py` does the same thing for the cubic surfaces, where
    the 48 rotations are known in advance and can simply be listed; here
    they are learned from the generators instead, so that CLP and the
    Lidinoid can reuse this with their own symmetry.)
    """

    def __init__(self, tol=1e-3):
        self.tol = float(tol)
        self.reps = []

    def canon(self, R):
        for i, S in enumerate(self.reps):
            if np.max(np.abs(R - S)) < self.tol:
                return i, S
        self.reps.append(np.array(R))
        return len(self.reps) - 1, self.reps[-1]


def h_group(gens, maxlen=12, box=2.6, cap=6000, tol=1e-3):
    """Isometries reachable in at most `maxlen` generator steps whose
    translation part stays within `box`.  The full group is infinite --
    it contains the period lattice -- so it is only ever explored to a
    finite radius.

    Returns the elements; `maxlen` is an upper bound rather than a
    target, because with the rotations snapped the search closes on its
    own well before reaching it.
    """
    rots = _Rotations(tol)
    I = np.eye(4)
    rots.canon(I[:3, :3])
    seen = {(0, 0.0, 0.0, 0.0): I}
    frontier = [I]
    for _ in range(int(maxlen)):
        nxt = []
        for M in frontier:
            for g in gens:
                N = g @ M
                if np.max(np.abs(N[:3, 3])) > box:
                    continue
                idx, S = rots.canon(N[:3, :3])
                t = N[:3, 3]
                key = (idx, round(float(t[0]), 3), round(float(t[1]), 3),
                       round(float(t[2]), 3))
                if key in seen:
                    continue
                E = np.eye(4)
                E[:3, :3] = S                    # snapped, not drifted
                E[:3, 3] = t
                seen[key] = E
                nxt.append(E)
                if len(seen) >= cap:
                    return list(seen.values())
        frontier = nxt
        if not frontier:
            break
    return list(seen.values())


def h_lattice(elems, tol=1e-5):
    """The period lattice: the three shortest independent PURE
    translations in the group."""
    T = [M[:3, 3] for M in elems
         if np.max(np.abs(M[:3, :3] - np.eye(3))) < tol
         and np.linalg.norm(M[:3, 3]) > tol]
    if not T:
        return None
    T = np.array(T)
    basis = []
    for i in np.argsort(np.linalg.norm(T, axis=1)):
        trial = np.array(basis + [T[i]])
        # RELATIVE rank test.  An absolute tolerance accepts a vector
        # that is the negative of one already in the basis to within the
        # generators' own error -- which produced a "rank 3" basis whose
        # determinant was zero, and a cell that could not tile.
        sv = np.linalg.svd(trial, compute_uv=False)
        if sv[-1] > 1e-3 * sv[0]:
            basis.append(T[i])
            if len(basis) == 3:
                return np.array(basis)
    return None


# --------------------------------------------------------------------
# Meshing
# --------------------------------------------------------------------

def _patch_quads(nu, nv):
    i = np.arange(nu - 1)[:, None]
    j = np.arange(nv - 1)[None, :]
    a = (i * nv + j).ravel()
    b = ((i + 1) * nv + j).ravel()
    c = ((i + 1) * nv + j + 1).ravel()
    d = (i * nv + j + 1).ravel()
    return np.stack([a, b, c, d], axis=1)


def _apply(M, V):
    return V @ M[:3, :3].T + M[:3, 3]


# ====================================================================
# The rest of the theta-function family: CLP, the Lidinoid, rPD
# ====================================================================
# Every Gauss map on this branch of the catalogue is a product of powers
# of theta11 at shifted arguments, so all of them are the SAME object
# written with different exponents:
#
#     log g(z) = const + sum_i  c_i * log theta11(z - p_i).
#
# Writing it that way is what makes one engine serve four surfaces.  It
# also makes the branch tractable: each log theta11 is unwrapped along
# the grid on its own, and a sum of continuous functions is continuous,
# so no separate reasoning is needed per surface about where the cuts
# of a fractional power fall.
#
# The data is Weber's, from the notebooks named against each row.  The
# tau values are his and are not round numbers -- the Lidinoid's is
# fixed by the associate angle that closes its periods (Weyhaupt 2008),
# and rPD's by the rhombohedral cell -- so they are carried verbatim
# rather than re-derived.
#
# WHAT ACTUALLY SHIPS, and why the other two do not.
#
# CLP integrates cleanly: its patch is minimal to 1e-14 and all four of
# its boundary curves classify at machine precision.  It is registered,
# as the exact FUNDAMENTAL PIECE rather than as a filled cell, because
# the four boundary curves generate a group whose translations have rank
# ONE (along z alone).  Weber's own assembly uses axes that are not
# boundary curves at all -- a diagonal through the images of z = 0 and
# z = a, and a mirror plane partway up the patch -- so the generic
# "reflect across the four edges" assembly cannot close it.  Building
# the piece and saying so is the same choice already made for the
# gyroid, whose chiral cell cannot be closed either.
#
# LIDINOID, RPD and CLP_HANDLE were long kept here as data but NOT
# registered, all three blocked on ONE thing, and it is now fixed.
#
# A theta factor puts a singularity of the integrand wherever its theta
# vanishes -- on the lattice, so on the domain boundary and often at a
# corner.  H has exactly one, and it yields to a single substitution in
# one variable (`_domain_u`).  CLP has one in the INTERIOR of an edge,
# which needed the domain split there and each half graded into it.
# Both were hand-declared, one `splits` tuple along one edge.
#
# These three have several at once, and in BOTH variables, which no
# such tuple can express:
#
#   Lidinoid   zeros at z = 0 and 1/2 on y = 0, and again on y = Im(tau)
#   rPD        zeros at z = 0, 1 on y = 0 and at 1/2 + tau/2 on the top
#   CLP_HANDLE poles at THREE corners -- 0, 1/2 and tau/2 -- plus zeros
#              at a and 1/2 + tau/2
#
# So the singular points are no longer declared at all: they are DERIVED
# from the terms and the lattice (`spec_singularities`), each gets its
# own substitution power from its own exponent, and both axes are graded
# toward all of them, including the case the old code could not express
# at all -- a segment with a singular point at EACH end, which is
# graded from both ends into the middle.  With that in place:
#
#           patch diameter           |H| * d, n = 60 -> 140
#   CLP     0.7436 (unchanged)       1.3e-3 -> 2.2e-4     O(h^2)
#   Lidinoid    1.877 -> 1.901       9.7e-2 -> 1.8e-2     O(h^2)
#   CLP+handle  1.055 -> 1.060       9.6e-3 -> 1.3e-3     O(h^2)
#   rPD         3.996 -> 4.173       8.9e-1 -> 1.5e-1     O(h^2)
#
# against diameters that used to GROW without limit as the grid refined
# (Lidinoid 449 -> 297 -> 198, rPD 283 -> 188 -> 125).  Conformality,
# |E - G| / (E + G), falls at the same second-order rate on all four.
#
# A WARNING for whoever measures this next.  The blow-up that first
# suggested these were still broken after the fix was a measurement
# artifact: `np.gradient(P)` with unit index spacing on a GRADED grid
# differentiates against the index, not the parameter, and reports mean
# |H| * d growing from 44 to 1129 on a patch that is in fact converging
# to minimal.  Pass the node arrays -- `np.gradient(P, xs, axis=0)` --
# or the number is meaningless.
#
# What each row can then do differs, and only the first is a full cell:
#
#   CLP_HANDLE  its patch is right -- minimal, conformal, converging --
#       and all FIVE boundary curves classify at n >~ 130.  But the
#       assembled CELL is NOT, and it briefly shipped: `_assemble`
#       closes a group generated by isometries measured off the patch,
#       CLP with a handle's come out at 1e-5 where CLP's are 1e-17, and
#       composing those counts one isometry as several.  Its copy count
#       WANDERS with resolution (37.0 / 30.6 / 20.2) instead of sitting
#       at a group order, and the result is stacked coincident patches:
#       7.7% over-shared edges, 3.4% duplicate faces, rendering as
#       leopard spots.  `_assembly_ok` rejects it and the fundamental
#       piece ships instead.  Resume: snap the TRANSLATION parts of the
#       group the way `_Rotations` snaps the rotational ones, or follow
#       an explicit chain as `clp_assembly` does.  The period problem is
#       already solved -- `_CLP_HANDLE_SOLVED` carries Weber's converged
#       (rho, a) against tau.
#   rPD  NOW ASSEMBLES its hexagonal-prism cell -- see the block next
#       to F-RD(r)'s.  The old story here ("the far edge classifies at
#       2.2e-2, falling like 1/n") was true of a domain that was FOUR
#       chambers wide: one extra torus period, times one internal
#       mirror.  On the quarter domain the walls are declared and the
#       word closes 12 copies.
#   Lidinoid  NOW ASSEMBLES its translational cell -- but NOT by
#       reflection, and the old diagnosis stands as far as it went: its
#       edge residuals plateau at 2.4e-2 because at its associate angle
#       (64.2098 degrees) no boundary curve is a straight line or a
#       planar geodesic, so there is no reflection generator to find
#       and `_assemble` is right to decline.  That is the gyroid
#       situation, and the VMM Lidinoid page states it outright: these
#       two are the only known embedded TPMS not cut by lines or planar
#       symmetry curves into simple pieces.  What the Lidinoid HAS is
#       what Weber's own notebook uses: an order-6 rotoreflection S6
#       about the vertical axis through the image of z = 1/2, and a
#       rank-3 period lattice, both measured off deck transformations
#       of the theta-quotient torus rather than off boundary curves.
#       `lidinoid_assembly` follows that chain -- see its docstring for
#       the identities that verify it.

def _log_theta(D, q):
    """log theta11 over a grid, unwrapped to a continuous branch."""
    L = np.log(_theta11(D, q))
    im = np.imag(L)
    im[0] = np.unwrap(im[0])
    im = np.unwrap(im, axis=0)
    return np.real(L) + 1j * im


# key -> (label, tau, [(shift, exponent), ...], const, xlim, ylim,
#         associate angle, omega sign, notebook)
_SPECS = {
    'CLP': dict(
        label="Schwarz CLP (exact)",
        tau=2.0j, a=0.15,
        terms=lambda a, tau: ((a, -0.5), (-a, 0.5),
                              (a - tau / 2.0, 0.5), (-a - tau / 2.0, -0.5)),
        const=0.5 * 1j * math.pi / 2.0,          # log sqrt(i)
        xlim=(0.0, 0.5), ylim=lambda t: (0.0, np.imag(t) / 4.0),
        # The y = 0 edge runs THROUGH the branch point at x = a, and the
        # two halves are different symmetry elements -- Weber turns each
        # into its own 2-fold axis, StraightLine[fc(0), fc(a)] and
        # StraightLine[fc(.5), fc(a)].  Treating the edge as one curve
        # is what left the group with a rank-1 translation lattice.
        splits=(0.15,), split_edge='y0',
        # Which boundary curve is which symmetry element, and which are
        # not used at all, taken from Weber's assembly rather than
        # inferred.  His fr1..fr3b are: mirror in the plane of the top
        # edge, half-turns about StraightLine[fc(0), fc(a)] and
        # StraightLine[fc(.5), fc(a)] -- the two halves of the bottom
        # edge -- and a half-turn about the left edge.  The right edge
        # is not a generator.
        #
        # Declaring this beats classifying it here.  The patch is
        # integrated from y = eps rather than y = 0, so the bottom edge
        # bends very slightly near the branch point at x = a, and the
        # straightness test fails on curves that are straight in exact
        # arithmetic -- which downgrades two axes to mirrors and leaves
        # the group unable to close.
        elements=(('y=1', 'mirror'),
                  ('y=0#0', 'halfturn'),
                  ('y=0#1', 'halfturn'),
                  ('x=0', 'halfturn')),
        snap_deg=45.0,                           # tetragonal, not hex
        # The periods, taken from Weber's fr5/fr6 rather than searched
        # for.  He translates by 2{1,-1,0}*trans and 2{1,1,0}*trans with
        # trans = fc(.5), and by {0,0,2 y1}.  Deriving them instead
        # found only ONE of the two in-plane vectors -- the reflection
        # group reaches the other only through words longer than the
        # closure explores -- and the search then paired it with its own
        # negative and called that a basis.
        lattice=lambda P, tau: np.array([
            [2.0 * (P[-1, 0] - P[0, 0])[0],
             -2.0 * (P[-1, 0] - P[0, 0])[1], 0.0],
            [2.0 * (P[-1, 0] - P[0, 0])[0],
             2.0 * (P[-1, 0] - P[0, 0])[1], 0.0],
            [0.0, 0.0, float(np.imag(tau))]]),
        # Weber plots CLP from the IMAGINARY part, i.e. the conjugate
        # surface; Im(int w) = Re(int e^{-i pi/2} w), so it is simply
        # the associate at -90 degrees and needs no separate code path.
        theta=-math.pi / 2.0,
        nb="Triply_SchwarzCLP.nb"),
    'LIDINOID': dict(
        label="Lidinoid (exact)",
        tau=1j * math.tan(math.radians(90.0 - 64.2098)),
        a=0.25,
        terms=lambda a, tau: ((0.0, 2.0 / 3.0), (0.5, -2.0 / 3.0)),
        # rho = e^{i pi/2}, chosen by Weber so the g dh and dh/g flat
        # structures are congruent after a translation
        const=(2.0 / 3.0) * (1j * math.pi / 2.0),
        xlim=(0.0, 1.0), ylim=lambda t: (0.0, np.imag(t)),
        theta=math.radians(64.2098),
        # The graded rows hug the S6 seam curves at ~1e-6 of the span,
        # so the shared 1e-4 weld ladder would stitch a copy to its
        # neighbour one row in from the seam -- the same measurement
        # that gave rPD its 1e-7.  The true seams are index-merged in
        # `lidinoid_assembly`, so they close at any tolerance at all.
        weld=1e-7,
        nb="Triply_Lidinoid.nb"),
    # Genus 4: CLP with a handle added.  Six theta factors at half
    # powers instead of CLP's four, and a genuine period problem -- but
    # Weber solved it and tabulated the answers, so `_CLP_HANDLE_SOLVED`
    # carries his (rho, a) against tau rather than re-deriving them.
    # The two ends of that table are named on his page: tau = 4i is near
    # the singly periodic Scherk surface, tau = 0.2i near the doubly
    # periodic one.
    'CLP_HANDLE': dict(
        label="CLP with Handle (exact fundamental piece, genus 4)",
        tau=1.5j, a=0.2423350072589261, rho=0.9999597719688196,
        terms=lambda a, tau: ((a, 0.5), (0.0, -0.5), (-a, 0.5),
                              (0.5, -0.5), (tau / 2.0, -0.5),
                              (0.5 + tau / 2.0, 0.5)),
        # rho * g1 with g1 = (-1 + i)/sqrt(2) = exp(3 i pi / 4)
        const=0j,
        xlim=(0.0, 0.5), ylim=lambda t: (0.0, np.imag(t) / 2.0),
        splits=(0.2423350072589261,), split_edge='y0',
        theta=0.0, snap_deg=45.0,
        nb="CLP( g=4) lines.nb"),
    'RPD': dict(
        label="rPD deformation (exact, rhombohedral)",
        tau=4.0 * 0.3908504810515956j, a=0.5,
        terms=lambda a, tau: ((0.0, -2.0 / 3.0),
                              (a + tau / 2.0, 1.0 / 3.0),
                              (a - tau / 2.0, 1.0 / 3.0)),
        const=0.0,
        xlim=(-0.5, 1.5), ylim=lambda t: (0.0, np.imag(t) / 2.0),
        theta=math.pi / 2.0,
        nb="Triply_Gyroid_AssociateRPD.nb"),
    # rPD's cell is declared AFTER the module's machinery exists --
    # see the block next to F-RD(r)'s, which it follows.
    # Schoen's H'-T, genus 4, the hexagonal-graph/triangle-graph surface
    # of the 1970 NASA catalogue.  This is the FIRST row of the
    # triangle-group series below to be added, and the one that needed no
    # new machinery at all: its four boundary curves classify as mirrors
    # straight off the patch, `_assemble` closes the group, and the
    # period lattice comes out hexagonal as a measured result --
    #     (0, 0, 1)  (-1.2754, 0, 0)  (-0.6377, 1.1046, 0)
    # two equal in-plane generators at 120 degrees (0.6377 = 1.2754/2,
    # 1.1046 = 1.2754 * sqrt(3)/2) perpendicular to the third.  That is
    # the same check Schwarz H gates on, and getting it out rather than
    # putting it in is the evidence the data is right.
    #
    # Both independent sources agree on the constants.  Weber's notebook
    # `H_-T.nb` gives tau = 0.4i, a0 = 1/6 and the exponent 1/2 directly.
    # Fujimori-Weber (2009) Section 3 derives the whole triangle-group
    # family in closed form -- g = (theta(z-p)/theta(z+p))^a with
    # a = (r-1)/r and p = (-r-s+rs)/(2(r-1)s) on the Euclidean triangle
    # group Delta(r,s,t) -- and H'-T is its (2,3,6) member, giving
    # a = 1/2 and p = 1/6.  Identical.
}


# --------------------------------------------------------------------
# The Euclidean-triangle-group series
# --------------------------------------------------------------------
# Weber states outright that P, H, H'-T, H''-R, S'-S'' and T'-R' "share
# enough properties so that a SINGLE PIECE OF CODE can be used to compute
# all of them": each has a reflectional fundamental cell that is a right
# prism over a triangle of type (3,3,3), (2,4,4) or (2,3,6).  This is
# that single piece of code.
#
# Fujimori and Weber (2009), section 3, give the family in closed form.
# On C/<1, tau> with tau in i R+,
#
#     g(z) = (theta11(z - p) / theta11(z + p))^a ,   dh = dz ,
#     a = (r - 1)/r ,   p = (-r - s + r s) / (2 (r - 1) s) ,
#
# where Delta(r,s,t) is the Euclidean triangle group with angles pi/r,
# pi/s, pi/t.  Ten (r,s,t) choices give six distinct surfaces, because
# (r,s,t) and (r,t,s) are the same surface turned upside down.
#
# The formula is checked, not trusted.  It reproduces every constant
# recovered independently from Weber's notebooks -- exponent 1/2 for
# H'-T, 3/4 for S'-S'', 2/3 for H''-R, 5/6 for T'-R', and branch values
# 1/6, 1/6, 1/8, 3/10 -- and it reproduces SCHWARZ H's shipped data
# (a = 2/3, p = 1/4), which this module has been self-testing since long
# before the family was recognised.  Weber's own page gives the branch
# value in the different form p = s / (2(s + t)); the two expressions
# agree on every member (they coincide under 1/r + 1/s + 1/t = 1), which
# is two independent derivations landing on the same numbers.
#
# References:
# - S. Fujimori and M. Weber, "A construction method for triply periodic
#   minimal surfaces", OCAMI Studies 3 (2009) 79-90 -- the closed form
#   and the (r,s,t) table transcribed here.
# - A. H. Schoen, "Infinite periodic minimal surfaces without
#   self-intersections", NASA TN D-5541 (1970) -- H'-T, S'-S'', H''-R and
#   T'-R' as entries of the original catalogue, with their genera.
# - M. Weber, "Alan Schoen's NASA report 1970", minimalsurfaces.blog --
#   the observation that one program computes the whole family.

def _trigroup(label, r, s, t, tau, weld=None, nb=None):
    """One member of the triangle-group series, from (r, s, t).

    `a` in the returned spec is the BRANCH value p of the paper, not its
    exponent -- the spec schema calls the shape parameter `a` and the
    exponent lives inside `terms`.  Mixing those two up silently builds a
    different surface, so both are derived here rather than typed in.
    """
    expo = (r - 1.0) / r
    p = (-r - s + r * s) / (2.0 * (r - 1.0) * s)
    sp = dict(
        label=label,
        tau=complex(tau), a=float(p),
        terms=(lambda a, tau, _e=expo: ((a, _e), (-a, -_e))),
        const=0j,
        xlim=(0.0, 0.5), ylim=lambda tt: (0.0, np.imag(tt) / 2.0),
        # The y = 0 edge runs THROUGH the branch point at x = p, exactly
        # as CLP's does, and the two halves are different symmetry
        # elements.  Read as one curve it contributes one generator
        # instead of two and the group cannot close.
        splits=(float(p),), split_edge='y0',
        theta=0.0,
        trigroup=(r, s, t))
    if weld is not None:
        sp['weld'] = weld
    if nb is not None:
        sp['nb'] = nb
    return sp


_SPECS.update({
    # (2,3,6) -- genus 4.  The one member that ASSEMBLES: its boundary
    # curves all classify as mirrors and the derived lattice is hexagonal.
    'HT': _trigroup("Schoen H'-T (exact, hexagonal, genus 4)",
                    2, 3, 6, 0.4j, weld=3e-5, nb="H_-T.nb"),
    # (4,2,4) -- genus 4, tetragonal.
    'SS': _trigroup("Schoen S'-S'' (exact, tetragonal, genus 4)",
                    4, 2, 4, 0.3j, nb="S_-S_.nb"),
    # (3,2,6) -- genus 5.
    # weld: as for H'-T, the shared 1e-4 default over-merges this patch
    # and leaves two over-shared edges; 3e-5 is clean.
    # tau 0.40, not the 0.15 this row shipped with.  H"-R is a family
    # and 0.15 is a degenerate, flattened member: its cell comes out
    # 2.69 wide per unit height, and assembled it renders as a crinkled
    # sheet rather than Brakke's hexagonal barrel.  The cell is squattest
    # at 0.40 (1.56), and there it IS his barrel -- side tunnels, holes
    # top and bottom.  Same lesson as S'-S'': the member matters as much
    # as the surface.
    'H2R': _trigroup("Schoen H''-R (exact, hexagonal, genus 5)",
                     3, 2, 6, 0.40j, weld=3e-5, nb="H_-R.nb"),
    # (6,3,2) -- genus 6.  Weber's notebook uses this member rather than
    # the (6,2,3) twin, i.e. p = 3/10 rather than 1/5; they are the same
    # surface upside down.
    'TR': _trigroup("Schoen T'-R' (exact, hexagonal, genus 6)",
                    6, 3, 2, 1.0j, nb="T_-R_.nb"),
})

# S'-S" assembles by Brakke's own recipe rather than by classification.
#
# SSadj.fe declares four generators -- a: the x = z mirror, b: x = 0,
# c: y = 0, d: z = 0 -- and its cell is `cube := { transform_expr
# "dcba" }`, sixteen transforms.  Its `d` is a*b*a, a derived mirror he
# lists only because it shortens the word.
#
# His matrices do NOT transfer literally.  Both his patch and ours are
# the (4,4,2)-kaleidoscope prism -- a 45-45-90 triangle times an
# interval, five mirror boundary planes -- but ours sits rotated 45
# degrees in-plane, with the legs on the diagonal planes and the
# hypotenuse axis-aligned where his are the other way round.  The WORD
# transfers; the letters are re-pointed at our own curves:
#
#     a  the hypotenuse mirror      curve y=0#1,  normal (0, 1, 0)
#     b  the leg mirror             curve y=0#0,  normal (1, 1, 0)
#     c  the lid mirror             curve x=0,    normal (0, 0, 1)
#     d  a*b*a, derived
#
# The declared normals also need 45-degree snapping, which `_snap_axis`'s
# default 30-degree grid does not provide -- another reason the
# classified route could not reach this surface.
# The rest of the triangle-group series, by the same recipe.
#
# Their five boundary curves are always two lids plus the three sides of
# the triangle, and MEASURING the normals settles both the exact planes
# and the word without transcribing another datafile.  The three
# verticals meet pairwise at angles that come out of the (r,s,t) data --
#
#   H'-T   (1,0,0) (0,1,0) (1,-sqrt3,0)   90, 30, 60 degrees
#   H"-R   (sqrt3,1,0) (0,1,0) (-1,sqrt3,0)   90, 60, 30
#   T'-R'  (1,sqrt3,0) (0,1,0) (1,0,0)     30, 90, 60
#   S'-S"  (1,1,0) (0,1,0) (1,-1,0)        45, 45, 90
#
# -- and the PAIR at the smallest angle pi/n generates a dihedral group
# of order 2n, which the lid doubles to 4n.  So the cell word is one lid
# letter followed by the two verticals alternating, which is exactly the
# shape of Brakke's own `full := { transform_expr "abcbcbc" }` in
# HTadj.fe, HRadj.fe and TRadj.fe: 30 degrees, n = 6, 24 copies.  S'-S"
# is the odd one at 45 degrees, n = 4, 16 copies, and keeps SSadj's own
# "dcba" spelling of the same group.
#
# The third vertical is never a generator -- it is the wall the word
# reflects the patch AGAINST, not one of the mirrors it reflects IN.
_TRIGROUP_CELLS = {
    'HT': dict(
        tau_range=(0.20, 1.00, 0.40),
        exact_planes={'x=0': (0.0, 0.0, 1.0), 'x=1': (0.0, 0.0, 1.0),
                      'y=1': (1.0, -SQRT3, 0.0), 'y=0#0': (1.0, 0.0, 0.0),
                      'y=0#1': (0.0, 1.0, 0.0)},
        letters={'a': 'x=0', 'b': 'y=1', 'c': 'y=0#1'},
        words=('abcbcbc',)),
    'H2R': dict(
        tau_range=(0.08, 1.00, 0.40),
        exact_planes={'x=0': (0.0, 0.0, 1.0), 'x=1': (0.0, 0.0, 1.0),
                      'y=1': (-1.0, SQRT3, 0.0), 'y=0#0': (SQRT3, 1.0, 0.0),
                      'y=0#1': (0.0, 1.0, 0.0)},
        letters={'a': 'x=0', 'b': 'y=1', 'c': 'y=0#1'},
        words=('abcbcbc',)),
    'TR': dict(
        tau_range=(0.40, 2.00, 1.00),
        exact_planes={'x=0': (0.0, 0.0, 1.0), 'x=1': (0.0, 0.0, 1.0),
                      'y=1': (1.0, 0.0, 0.0), 'y=0#0': (1.0, SQRT3, 0.0),
                      'y=0#1': (0.0, 1.0, 0.0)},
        letters={'a': 'x=0', 'b': 'y=0#0', 'c': 'y=0#1'},
        words=('abcbcbc',)),
}
for _k, _v in _TRIGROUP_CELLS.items():
    _SPECS[_k].update(_v)
del _k, _v



# S'-S" is a FAMILY, and `tau` picks the member: the cell comes out
# 1.781 x 1 at 0.30, falls to a minimum 1.331 at 0.60, and rises again
# (1.336 at 0.65, 1.385 at 0.80).  Brakke's `SSadj.fe` says asize = 2.4
# "gives about the smallest aspect ratio possible", so his published
# figure IS the squattest member -- his 1.287 against our 1.331.  The
# default therefore moved from 0.30 to 0.60, because the point of the
# row is to be the surface he publishes.
_SPECS['SS'].update(
    tau=0.6j,
    tau_range=(0.20, 1.20, 0.60),
    exact_planes={'x=0': (0.0, 0.0, 1.0), 'x=1': (0.0, 0.0, 1.0),
                  'y=1': (1.0, -1.0, 0.0), 'y=0#0': (1.0, 1.0, 0.0),
                  'y=0#1': (0.0, 1.0, 0.0)},
    letters={'a': 'y=0#1', 'b': 'y=0#0', 'c': 'x=0',
             'd': ('derived', 'aba')},
    words=('dcba',),
)



# --------------------------------------------------------------------
# Surfaces with a SOLVED period problem
# --------------------------------------------------------------------
# Beyond the triangle-group series the Gauss map stops being a single
# theta quotient and becomes a product of six, eight or twelve factors
# whose shifts depend on one or two free parameters, fixed by requiring
# a period integral to vanish.  Weber solved those period problems and
# TABULATED the answers against the modulus, so the constants below are
# transcribed from his notebooks rather than re-derived.
#
# Nothing in the spec schema needed widening for this.  `terms` is called
# as terms(a, tau) and `a` carries the primary shape parameter, so any
# further parameters are closed over in the lambda -- which is why these
# rows are data and not new machinery.
#
# The exponents of every product below SUM TO ZERO.  That is not
# decoration: g is exp(sum c_k log theta11(z - s_k)), and a non-zero sum
# makes it multivalued on the torus, so a mistyped exponent shows up
# there first.  `_selftest` checks it for every row.
#
# References:
# - A. H. Schoen, "Infinite periodic minimal surfaces without
#   self-intersections", NASA TN D-5541 (1970) -- R-II (genus 9), I-6
#   (genus 5), C(H) (genus 7) and F-RD (genus 6) as catalogue entries.
# - B. Stessmann, "Periodische Minimalflaechen", Mathematische
#   Zeitschrift 38 (1934) 417-442 -- the surface conjugate to Schoen's
#   I-WP, found forty years before it.
# - M. Weber, "Schoen's R2 surface", "Schoen's I6 surface", "Schoen
#   C(H)", "Stessmann's surface", minimalsurfaces.blog -- the
#   Weierstrass data and the solved parameter tables transcribed here.

def _prod_spec(label, tau, a, terms, const=0j, theta=0.0,
               xlim=(0.0, 0.5), ylim=None, splits=None, weld=None,
               nb=None, note=None):
    """A spec whose Gauss map is a bare theta product, with any extra
    parameters already closed over in `terms`."""
    sp = dict(label=label, tau=complex(tau), a=float(a), terms=terms,
              const=const, theta=theta, xlim=xlim,
              ylim=ylim or (lambda t: (0.0, np.imag(t) / 2.0)))
    if splits is not None:
        sp['splits'] = tuple(splits)
        sp['split_edge'] = 'y0'
    if weld is not None:
        sp['weld'] = weld
    if nb is not None:
        sp['nb'] = nb
    if note is not None:
        sp['note'] = note
    return sp


# Stessmann: tau = i/sqrt(3), a0 = 1/6, b0 = 1/3, every exponent 3/4,
# and a sqrt(i) prefactor.  Weber plots it from the IMAGINARY part, and
# Im(int w) = Re(int e^(-i pi/2) w), so that is the associate at -90
# degrees and needs no separate code path -- the same trick CLP uses.
_STESS_B0 = 1.0 / 3.0
_SPECS['STESSMANN'] = _prod_spec(
    "Stessmann's Surface (exact fundamental piece, conjugate to I-WP)",
    tau=1j / math.sqrt(3.0), a=1.0 / 6.0,
    terms=lambda a, tau, _b=_STESS_B0: (
        (a, 0.75), (-a, -0.75),
        (-_b - tau / 2.0, 0.75), (_b - tau / 2.0, -0.75)),
    const=0.25j * math.pi,          # log sqrt(i)
    theta=-math.pi / 2.0,
    nb="Ste_mann.nb")

# Schoen R-II, genus 9.  Weber's notebook tabulates thirteen (a, tau)
# pairs; this is the eighth, the member his own plots use.
_RII_A, _RII_TAU = 0.5459942955818213, 1.8j
# R-II's Gauss map was transcribed from the WRONG CELL of Weber's
# notebook, and the surface it built was not R-II.
#
# `Schoen_RII.nb` defines G twice.  The evaluated definition (line 87)
# puts the -3/4 branch points on the IMAGINARY axis at +-ia; a second,
# unevaluated variant further down (line 140) puts them on the REAL axis
# at +-a.  The engine took the real-axis one -- while taking its (a, tau)
# from the solutions table at line 399, which the IMAGINARY-axis one
# produced.  So a solution of one period problem was paired with a
# different Gauss map.
#
# That is not a cosmetic difference.  With the old pairing the boundary
# elements are individually genuine but generate two translations along
# x whose lengths are in irrational ratio (1.4735 and 2.3199) -- a
# non-discrete group, so no triply periodic surface exists with those
# symmetries at all.  It also explains why a word over them could pass
# every topology gate: there was nothing periodic for it to be wrong
# about.
#
# Corrected below to the evaluated definition,
#   G = th(z)^-1/2 th(z-ia)^-3/4 th(z+ia)^-3/4
#       th(z-1/2)^1/2 th(z+1/2-ia)^3/4 th(z+1/2+ia)^3/4
# which is what the tabulated (a, tau) = (0.5459942955818213, 1.8i)
# actually solves.
_SPECS['RII'] = _prod_spec(
    "Schoen R-II (exact, tetragonal, genus 9)",
    tau=_RII_TAU, a=_RII_A,
    terms=lambda a, tau: ((0.0, -0.5), (1j * a, -0.75), (-1j * a, -0.75),
                          (0.5, 0.5), (-0.5 + 1j * a, 0.75),
                          (-0.5 - 1j * a, 0.75)),
    nb="Schoen_RII.nb")


# R-II's cell, once the Gauss map above was corrected.
#
# Six elements on four curves, and the vertical edges are why this row
# resisted for so long: each is TWO 2-fold axes meeting at the y = a
# branch point, so read whole it is planar (both axes lie in z = const)
# but not straight -- the classifier calls it a plane and both axes are
# lost.  `vsplits` cuts them at the corner.
#
#     y=0, y=1     the SAME mirror x = 0   (planarity 9e-5 and 2e-9)
#     x=0#0        2-fold axis (1,-1,0) at z = 0     straight to 1e-12
#     x=0#1        2-fold axis (1, 0,0) at z = 0     straight to 5e-16
#     x=1#0        2-fold axis (1,-1,0) at z = 1/2
#     x=1#1        2-fold axis (1, 0,0) at z = 1/2
#
# Mapping onto Brakke's six half-turns: his d and f are our `x=1#0` and
# `x=1#1`, and his e is d conjugated by the diagonal mirror, so it is
# DERIVED as `mdm` rather than measured.  Our patch is HALF of his
# triangular prism unit, cut by the mirror x = 0, so his `layers` word
# needs the mirror appended to double the half-domain:
#
#     his   layers := "fdfedfe"     32 units
#     ours  "fdfedfem"              64 copies of the half-unit
#
# `fdfedfe` alone is REFUSED here, which is the right answer: without
# the mirror the copies tile only half of each unit.
_SPECS['RII'].update(
    vsplits=('x=0', 'x=1'),
    exact_planes={'y=0': (1.0, 0.0, 0.0), 'y=1': (1.0, 0.0, 0.0)},
    exact_axes={'x=0#0': (1.0, -1.0, 0.0), 'x=0#1': (1.0, 0.0, 0.0),
                'x=1#0': (1.0, -1.0, 0.0), 'x=1#1': (1.0, 0.0, 0.0)},
    letters={'m': 'y=0', 'd': 'x=1#0', 'f': 'x=1#1',
             'e': ('derived', 'mdm')},
    words=('fdfedfem',))

# Schoen C(H), genus 7, the complement of Schwarz H.  Nineteen solved
# (tau, ss) pairs in the notebook; this is the tau = 0.9i member.
_CH_SS, _CH_TAU = 0.06956280256134074, 0.9j
_SPECS['CH'] = _prod_spec(
    "Schoen C(H) (exact, trigonal, genus 7)",
    tau=_CH_TAU, a=_CH_SS,
    terms=lambda a, tau: ((0.25 - a, 2.0 / 3.0), (0.25 + a, 2.0 / 3.0),
                          (-(0.25 - a), -2.0 / 3.0),
                          (-(0.25 + a), -2.0 / 3.0),
                          (0.25 + tau / 2.0, -2.0 / 3.0),
                          (-0.25 + tau / 2.0, 2.0 / 3.0)),
    const=1j * math.pi / 6.0,
    nb="Schoen_C_H_.nb")

# Schoen I-6, genus 5.  Nine solved (tau, a) pairs; tau = 0.93i member.
# Note the branch points sit on the IMAGINARY axis (shifts +-a i), the
# pattern Weber calls "completely unexplored".
_I6_A, _I6_TAU = 0.44116403887207395, 0.93j
_SPECS['I6'] = _prod_spec(
    "Schoen I-6 (exact fundamental piece, genus 5)",
    tau=_I6_TAU, a=_I6_A,
    terms=lambda a, tau: ((0.0, -0.5), (1j * a, 0.5), (tau / 2.0, 0.5),
                          (-1j * a, 0.5), (-0.5, 0.5),
                          (-0.5 + 1j * a, -0.5),
                          (-0.5 + tau / 2.0, -0.5),
                          (-0.5 - 1j * a, -0.5)),
    nb="Schoen_I6.nb")



# I-6: cell NOT shipped.  Its patch does carry four clean symmetry
# elements -- two lids and two vertical mirrors at 90 degrees, planar to
# 3e-5 -- and a word over them closes at 8 copies from three different
# spellings, so it looked settled.  Beside Brakke's figure it is not:
# his I-6 is a LAYER, plates stacked with tunnels between them, built by
# `layers := { transform_expr "abc" }` over two TRANSLATIONS and a
# half-turn.  An order-8 mirror group is simply a different group, and
# scanning the family (tau 0.5 to 1.8) leaves the copy count at 8
# throughout, so it is not a wrong member either.
#
# Withdrawn until translation generators exist.  Note also that
# `Schoen_I6.nb` carries TWO eight-factor theta blocks (lines 84 and
# 596) -- the same shape as the trap that made R-II the wrong surface --
# so the Gauss map wants auditing against the evaluated one before any
# more work goes into the assembly.

def spec_period(key, t, n=3000):
    """Re of the period integral whose vanishing fixes a spec's modulus.

    Only rows carrying a `period` entry have one.  That entry names the
    two ends of a straight path in the torus, as functions of (a, tau),
    and both of them are theta ZEROS -- so the integrand diverges like
    s^(-1/2) along the way.  That is integrable, but only with a
    quadrature that clusters into the ends: s = (1 - cos(pi u))/2 makes
    ds vanish at exactly the rate the integrand blows up, leaving a
    bounded transformed integrand.  Sampling the path uniformly instead
    returns nan, because the very first node sits on a zero of theta.
    """
    sp = _SPECS[key]
    a = float(sp['a'])
    tau = 1j * float(t)
    z0, z1 = sp['period'](a, tau)
    q = np.exp(1j * np.pi * tau)
    u = (np.arange(n) + 0.5) / n
    s = 0.5 * (1.0 - np.cos(np.pi * u))
    ds = 0.5 * np.pi * np.sin(np.pi * u) / n
    z = z0 + (z1 - z0) * s
    L = np.full(z.shape, complex(sp['const']), dtype=complex)
    for sh, e in sp['terms'](a, tau):
        L = L + e * np.log(_theta11(z - sh, q))
    g = np.exp(L)
    return float(np.real(np.sum(0.5 * (1.0 / g - g) * (z1 - z0) * ds)))


def solve_spec_tau(key, lo, hi, steps=40):
    """Bisect `spec_period` for the modulus, returning t with tau = i t.

    Used as a GATE rather than at import: each row below stores the
    solved value, and the self-test re-solves from a bracket and checks
    it lands on the stored one.  That makes the stored constant testable
    instead of merely asserted, which is the whole point of keeping the
    solver -- a transcribed number that nothing re-derives is a number
    nobody can check.
    """
    ts = np.linspace(lo, hi, steps)
    vals = [spec_period(key, float(t)) for t in ts]
    for i in range(len(ts) - 1):
        if vals[i] * vals[i + 1] < 0.0:
            a_, b_, fa = float(ts[i]), float(ts[i + 1]), vals[i]
            for _ in range(80):
                m = 0.5 * (a_ + b_)
                fm = spec_period(key, m)
                if fa * fm <= 0.0:
                    b_ = m
                else:
                    a_, fa = m, fm
            return 0.5 * (a_ + b_)
    return None


# Schoen F-RD, genus 6.  Weber: "I neither know an algebraic equation
# for this surface, nor a simple polyhedral approximation."  Its
# conjugate solves the Plateau problem for a quadrilateral in a
# 1 x 1 x sqrt(2) box with angles 90/90/60/45, and was known to
# Stessmann.  Divisor constraints b = (1-2a)/3, c = 1/2 - b, d = 1/2 - a.
#
# The notebook forms Omega1 as (phi2/sqrt(i) - sqrt(i) phi1)/2 rather
# than the standard (phi2 - phi1)/2.  That is not a different formula:
# it is the standard one with G replaced by G e^(i pi/4), i.e. a
# rotation of the Gauss map, so it is folded into `const` here and the
# ordinary combination applies.
#
# (a, tau) below is the SOLVED CUBIC MEMBER, not the notebook's demo
# pair.  `FR-D.nb` says "Choose conformal parameter a between 0.07 and
# .2": its period condition ties tau to a but leaves a itself free, so
# the notebook data is a one-parameter family -- the tetragonal tF-RD
# deformation -- and the demo member a = 0.11 that this row first
# shipped with is a generic member of it, not F-RD.  Built and
# measured, a = 0.11's five boundary mirrors close a 1.074 : 1.074 : 1
# tetragonal cell; worse, with the horizontal edges unsplit only the
# two parallel z lids ever classified, so the shipped reflection group
# was a frieze and the row grew as a column along z.
#
# F-RD is the member whose cell is a CUBE.  Every boundary curve of
# the patch is a planar geodesic -- lids z = 0 and z = 1/2, diagonal
# mirrors x = y and x + y = c_u, and the face mirror x = x_m -- so the
# patch is the chamber of a (4,4,2)-kaleidoscope prism and the cell is
# cubic exactly when the in-plane cube edge matches the z one:
#
#     2 x_m(a) - c_u(a) = 1/2.
#
# Solving that together with the period condition (both as 1D
# theta-product path integrals, `frd_geometry` below -- the meshed
# patch cannot be used for this because its singular corners pollute
# the mirror offsets at O(1/n)) gives
#
#     a   = 0.0930966253175575     tau = 0.39749710165121555 i
#     x_m = 0.1895435558205375     cubic residual 4e-13
#
# and the self-test re-derives all three.  Ground truth agrees: the
# patch area converges to Brakke's FRDadj.fe cell (192 copies, 4.84 per
# unit cell) and the nodal F-RD (4.87), and the assembled cell sits a
# median 1.4% of the edge from the nodal one -- including under the
# face-centring shift (1/2, 1/2, 0), which maps F-RD to itself.
_FRD_A = 0.0930966253175575
_FRD_B = (1.0 - 2.0 * _FRD_A) / 3.0
_FRD_XM = 0.1895435558205375        # the x = x_m face mirror, solved
_SPECS['FRD_EXACT'] = _prod_spec(
    "Schoen F-RD (exact, cubic, genus 6)",
    tau=0.39749710165121555j, a=_FRD_A,
    terms=lambda a, tau, _b=_FRD_B: (
        (a, -0.5), (-a, 0.5), (_b, -0.75), (-_b, 0.75),
        (0.5 - _b + tau / 2.0, 0.75), (-(0.5 - _b) + tau / 2.0, -0.75),
        (0.5 - a + tau / 2.0, 0.5), (-(0.5 - a) + tau / 2.0, -0.5)),
    const=0.25j * math.pi,
    splits=(_FRD_A, _FRD_B),
    nb="FR-D.nb")

# F-RD's cell.  Both horizontal edges of the domain run through TWO
# branch points each -- +-a and +-b sit on y = 0, their tau/2-row
# partners at x = 1/2 - b and 1/2 - a on the top edge -- so each edge
# is THREE symmetry elements, and read whole both classified as
# 'neither'.  That is the whole failure: the in-plane generators were
# never found, the two z lids alone make a frieze, and the "cubic" row
# grew as a column.  Split, the eight arcs land two per in-plane
# mirror (once near each lid) plus the lids themselves:
#
#     x=0, x=1        the lids           z = 0   and  z = 1/2
#     y=0#0, y=1#1    the diagonal       x - y = 0
#     y=0#1, y=1#2    the diagonal       x + y = 2 x_m - 1/2
#     y=0#2, y=1#0    the face           x = x_m
#
# Directions are declared (the polluted arcs cannot be trusted to fit
# their own planes -- same argument as S'-S''), and so are the OFFSETS:
# unlike the trigroup rows, F-RD's quadrature error displaces two whole
# arcs off their true planes by O(1/n) (a bulk shift, not a wobble --
# the arc y=0#1 fits a plane to 4e-8 at n = 121 while sitting 6e-3 from
# the right one), so the median-measured offset would bend the cell.
# All the offsets follow from x_m and the exactly-known z span.
#
# The word is Brakke's dfh(abcabc) idea in this frame: {1,a,b,ab} is
# the 2mm point group at the cube centre's vertical axis, filling the
# mirror-bounded half-cell cube [x_m-1/2, x_m]^2 x [0, 1/2] with 4
# copies; m, n (= ama, the y = x_m face, declared derived exactly as
# S'-S'' derives its d) and e then reflect that cube through three of
# its faces.  32 copies, the conventional cubic cell, edge 1 = twice
# the mirror spacing, which tiles by pure translation.
_SPECS['FRD_EXACT'].update(
    tsplits=(0.5 - _FRD_B, 0.5 - _FRD_A),
    exact_planes={
        'x=0': (0.0, 0.0, 1.0), 'x=1': (0.0, 0.0, 1.0),
        'y=0#0': (1.0, -1.0, 0.0), 'y=0#1': (1.0, 1.0, 0.0),
        'y=0#2': (1.0, 0.0, 0.0),
        'y=1#0': (1.0, 0.0, 0.0), 'y=1#1': (1.0, -1.0, 0.0),
        'y=1#2': (1.0, 1.0, 0.0)},
    exact_offsets={
        'x=0': 0.0, 'x=1': 0.5,
        'y=0#0': 0.0, 'y=1#1': 0.0,
        'y=0#2': _FRD_XM, 'y=1#0': _FRD_XM,
        'y=0#1': (2.0 * _FRD_XM - 0.5) / math.sqrt(2.0),
        'y=1#2': (2.0 * _FRD_XM - 0.5) / math.sqrt(2.0)},
    letters={'e': 'x=1', 'm': 'y=1#0', 'a': 'y=0#0', 'b': 'y=0#1',
             'n': ('derived', 'ama')},
    words=('emnab',),
    cell_basis=(1.0, 1.0, 1.0))


def frd_geometry(a=None, t=None, n=6000):
    """Re-derive F-RD's solved constants from the Weierstrass data.

    Returns (period, x_m, c_u): the period residual `FR-D.nb` bisects
    to zero (Weber's tst -- the y displacement along the diagonal from
    the branch point a to its tau/2-row partner, on the RAW Gauss map,
    with the cos substitution clustering into both singular endpoints),
    and the two in-plane mirror positions as 1D path integrals -- x_m
    up the smooth left edge to the corner tau/2, c_u = x1 + x2 at the
    midpoint of the [a, b] arc, reached through the interior so no
    branch point sits on the path.  1D because the meshed patch cannot
    provide these: its singular corners displace whole boundary arcs
    by O(1/n), which is exactly the pollution that hid the tetragonal
    cell in the first place.

    The cubic member satisfies period = 0 and 2 x_m - c_u = 1/2.
    """
    sp = _SPECS['FRD_EXACT']
    if a is None:
        a = float(sp['a'])
    tau = sp['tau'] if t is None else 1j * float(t)
    q = np.exp(1j * np.pi * tau)
    terms = sp['terms'](a, tau)

    def logA(z):
        L = np.zeros(z.shape, dtype=complex)
        for sh, c in terms:
            lg = np.log(_theta11(z - sh, q))
            L = L + c * (np.real(lg) + 1j * np.unwrap(np.imag(lg)))
        return L

    # Weber's tst: Re int (i/2)(A + 1/A) dz, endpoints both theta zeros
    z0, z1 = complex(a), 0.5 - a + tau / 2.0
    u = (np.arange(n) + 0.5) / n
    s = 0.5 * (1.0 - np.cos(np.pi * u))
    ds = 0.5 * np.pi * np.sin(np.pi * u) / n
    L = logA(z0 + (z1 - z0) * s)
    period = float(np.real(np.sum(
        0.5j * (np.exp(L) + np.exp(-L)) * (z1 - z0) * ds)))

    def leg(zs):
        mids = 0.5 * (zs[:-1] + zs[1:])
        L = logA(mids) + complex(sp['const'])
        g, inv = np.exp(L), np.exp(-L)
        dz = np.diff(zs)
        return (float(np.real(np.sum(0.5 * (inv - g) * dz))),
                float(np.real(np.sum(0.5j * (inv + g) * dz))))

    x_m = leg(np.linspace(0.0, tau / 2.0, n + 1))[0]
    b = (1.0 - 2.0 * a) / 3.0
    zst = 0.5 * (a + b)
    mid = tau / 4.0                       # clear of both singular rows
    p = np.concatenate([np.linspace(0.0, mid, n + 1),
                        np.linspace(mid, zst + mid, n + 1)[1:],
                        np.linspace(zst + mid, zst, n + 1)[1:]])
    dx1, dx2 = leg(p)
    return period, x_m, dx1 + dx2

# Schoen's unnamed surface 12, later named F-RD(r) -- the quarter-twisted
# relative of F-RD, genus 5.  Divisor constraints a + a' = 1/2 = b + b'
# and a + b = 1/4, the last of which is what produces the quarter twist;
# one period condition then fixes tau in terms of a.
#
# tau below is SOLVED, not transcribed: Weber's notebook plots solper(a)
# without printing a value.  `solve_spec_tau('FRDR', 0.10, 0.45)`
# recovers 0.3947862928575998 with a residual of 6e-17, and the
# self-test re-runs that bisection against the stored constant.
#
# a = 0.07 is Weber's own member -- unlike F-RD, where the notebook's
# demo value was a generic member of a family whose distinguished
# (cubic) member had to be solved for, `Unnamed-12.nb` itself sets
# `a = .07` for its plots, and F-RD(r) is a family with no cubic
# member to prefer: it is the quarter-twisted TETRAGONAL relative and
# correctly sits under Non-Cubic.
_FRDR_A = 0.07
_FRDR_B = 0.25 - _FRDR_A
_SPECS['FRDR'] = _prod_spec(
    "Schoen F-RD(r) (exact, quarter-twisted, genus 5)",
    tau=0.3947862928575998j, a=_FRDR_A,
    terms=lambda a, tau, _b=_FRDR_B: (
        (a, 0.5), (_b, 0.5), (-a, -0.5), (-_b, -0.5),
        (0.5 - a - tau / 2.0, -0.5), (0.5 - _b - tau / 2.0, -0.5),
        (-0.5 + a - tau / 2.0, 0.5), (-0.5 + _b - tau / 2.0, 0.5)),
    const=0.25j * math.pi,
    splits=(_FRDR_A, _FRDR_B),
    nb="Unnamed-12.nb")
_SPECS['FRDR']['period'] = (
    lambda a, tau: (complex(a), complex(0.5 - a - tau / 2.0)))

# F-RD(r)'s cell.  The same defect F-RD had, the same cure: both
# horizontal edges run through two branch points (+-a, +-b below;
# their -tau/2-row partners at 1/2 - b, 1/2 - a above), so read whole
# both classified as 'neither', only the two parallel lids survived,
# and the row grew as a z column.  Split, the eight arcs are all
# planar to 1e-7 -- far cleaner than F-RD, every exponent here is
# +-1/2 -- and land on AXIS-ALIGNED mirrors, two parallel pairs plus
# the lids:
#
#     x=0, x=1        the lids       z = 0    and  z = 1/2
#     y=0#0, y=1#1    the wall       x = 0
#     y=0#1, y=1#2    the wall       y = c1
#     y=0#2           the wall       x = c2
#     y=1#0           the wall       y = y0
#
# so the patch is the chamber of a pmm PRISM -- the box
# [0, c2] x [y0, c1] x [0, 1/2] -- and the quarter twist is exactly
# what pairs the two wall families: the surface's S4 element maps
# x = const mirrors to y = const mirrors, which forces the in-plane
# chamber SQUARE, c2 = c1 - y0.  The offsets are solved by the same
# 1D path integrals as F-RD's (`frdr_geometry`):
#
#     y0 = -0.1552897711479544      c2 = 0.23939048974052432
#     c1 = c2 + y0                  c2 - (c1 - y0) = 9e-11
#
# and the square closing to 1e-10 is the twist-consistency check, not
# an assumption -- c1 and c2 are measured independently.  The word
# reflects the chamber through three of its walls: 8 copies, the
# tetragonal translational cell 2 c2 x 2 c2 x 1 (0.479 x 0.479 x 1),
# which tiles by pure translation.  No Evolver datafile or nodal row
# exists for the quarter-twisted variant (FRD2 is Wohlgemuth's
# UNTWISTED F-RD relative), so the cross-checks here are internal:
# the solved offsets against the meshed patch, the square residual,
# the watertightness of the assembled cell -- and the twist itself,
# measured on the finished cell: the rotoreflection by 90 degrees
# about the vertical line (0, c1) with z -> 1/2 - z maps the mesh to
# itself to a median 9e-4 of the edge, while any wrong axis or wrong
# z-map is 40x worse.
_FRDR_Y0 = -0.1552897711479544
_FRDR_C2 = 0.23939048974052432
_SPECS['FRDR'].update(
    tsplits=(0.5 - _FRDR_B, 0.5 - _FRDR_A),
    exact_planes={
        'x=0': (0.0, 0.0, 1.0), 'x=1': (0.0, 0.0, 1.0),
        'y=0#0': (1.0, 0.0, 0.0), 'y=0#1': (0.0, 1.0, 0.0),
        'y=0#2': (1.0, 0.0, 0.0),
        'y=1#0': (0.0, 1.0, 0.0), 'y=1#1': (1.0, 0.0, 0.0),
        'y=1#2': (0.0, 1.0, 0.0)},
    exact_offsets={
        'x=0': 0.0, 'x=1': 0.5,
        'y=0#0': 0.0, 'y=1#1': 0.0,
        'y=0#1': _FRDR_C2 + _FRDR_Y0, 'y=1#2': _FRDR_C2 + _FRDR_Y0,
        'y=0#2': _FRDR_C2, 'y=1#0': _FRDR_Y0},
    letters={'e': 'x=1', 'm': 'y=0#2', 'n': 'y=0#1'},
    words=('emn',),
    cell_basis=(2.0 * _FRDR_C2, 2.0 * _FRDR_C2, 1.0))


def frdr_geometry(n=8000):
    """Re-derive F-RD(r)'s mirror offsets from the Weierstrass data.

    Returns (y0, c1, c2): the y = y0 wall through the top-left corner
    (up the smooth left edge to tau/2), and the y = c1 and x = c2
    walls at midpoints of the [a, b] and [b, 1/2] arcs, reached
    through the interior so no branch point sits on the path.  The
    quarter twist forces c2 = c1 - y0 (the square chamber), which the
    self-test checks rather than assumes.
    """
    sp = _SPECS['FRDR']
    a = float(sp['a'])
    b = 0.25 - a
    tau = sp['tau']
    q = np.exp(1j * np.pi * tau)
    terms = sp['terms'](a, tau)

    def logA(z):
        L = np.zeros(z.shape, dtype=complex)
        for sh, c in terms:
            lg = np.log(_theta11(z - sh, q))
            L = L + c * (np.real(lg) + 1j * np.unwrap(np.imag(lg)))
        return L

    def leg(zs):
        mids = 0.5 * (zs[:-1] + zs[1:])
        L = logA(mids) + complex(sp['const'])
        g, inv = np.exp(L), np.exp(-L)
        dz = np.diff(zs)
        return (float(np.real(np.sum(0.5 * (inv - g) * dz))),
                float(np.real(np.sum(0.5j * (inv + g) * dz))))

    y0 = leg(np.linspace(0.0, tau / 2.0, n + 1))[1]

    def at(zst):
        mid = tau / 4.0
        p = np.concatenate([np.linspace(0.0, mid, n + 1),
                            np.linspace(mid, zst + mid, n + 1)[1:],
                            np.linspace(zst + mid, zst, n + 1)[1:]])
        return leg(p)

    c1 = at(0.5 * (a + b))[1]
    c2 = at(0.5 * (b + 0.5))[0]
    return y0, c1, c2


# --------------------------------------------------------------------
# The box-symmetry series
# --------------------------------------------------------------------
# Thirteen of Weber's notebooks share ONE template, selected by a small
# sign vector.  With {e1,e2,e3,e4} in {-1,+1}^4 and three free branch
# values p1, p2, p3,
#
#   G0 = prod_k theta11(z - p_k)^(e_k/2) theta11(z + p_k)^(-e_k/2)
#        * theta11(z - (d + tau/2))^(e4/2)
#        * theta11(z + (d - tau/2))^(-e4/2),
#
# and G = G0 / G0(0), a Lopez-Ros normalisation folded into `const`.
# The fourth point d is FIXED by Abel's theorem, but its formula
# depends on the SIGN VECTOR -- the divisor sums with the exponents'
# signs -- and each notebook writes its own `qq1`:
#
#   (-1,1, 1,-1)   d = -1/2 - p1 + p2 + p3     Box_Type ... 1_0_0_1
#   (-1,1,-1, 1)   d =        p1 - p2 + p3     Box_Type ... 1_0_1_0
#   (-1,1,-1,-1)   d =  1/2 - p1 + p2 - p3     Box_Type ... 1_0_1_1
#
# This engine originally derived d from the FIRST formula for all
# three rows.  For (+-|+) that is correct; for the other two it put
# the fourth branch point in the wrong place, which is a different
# (non-closing) surface: built and measured, their top-edge mirror
# arcs came out rotated 44.7 and 21.6 degrees against the axis-aligned
# bottom ones -- no discrete group contains both -- while (+-|+)'s
# mirrors formed a perfect box.  So d is now transcribed per row from
# the notebook's own qq1, exactly like every other solved constant.
# Every exponent appears with both signs, so the sum is zero by
# construction rather than by luck.
#
# This is the structure `research/missing-surfaces-catalog.md` D4 hoped
# for -- one row plus a selector rather than thirteen transcriptions --
# found as a fact in the sources rather than imposed on them.
#
# References:
# - M. Weber, "Box type (g=5)" series, minimalsurfaces.blog -- the
#   template, the sign vectors and the solved parameter tables.
# - V. Ramos Batista and collaborators, for the (+++|-) member; see the
#   triply-periodic Costa row.

def _box_spec(label, e, p1, p2, p3, tau, d, nb=None):
    """One member of the box-symmetry series, from its sign vector.

    `d` is REQUIRED, not derived: it is fixed by Abel's theorem, but
    the relation is sign-vector-dependent (see the qq1 table above),
    and deriving it here from one formula is exactly the mistake that
    shipped two wrong surfaces.  Pass the notebook's own expression.
    """
    e1, e2, e3, e4 = (float(x) for x in e)

    def terms(a, tau, _p=(p1, p2, p3), _e=(e1, e2, e3, e4), _d=d):
        q1, q2, q3 = _p
        f1, f2, f3, f4 = _e
        return ((q1, f1 / 2.0), (-q1, -f1 / 2.0),
                (q2, f2 / 2.0), (-q2, -f2 / 2.0),
                (q3, f3 / 2.0), (-q3, -f3 / 2.0),
                (_d + tau / 2.0, f4 / 2.0),
                (-_d + tau / 2.0, -f4 / 2.0))

    # G0(0) is a plain number, so the Lopez-Ros normalisation G/G0(0) is
    # a constant shift of log g -- computed once here rather than left
    # out, because it is what orients the surface in its own cell.
    q = np.exp(1j * np.pi * complex(tau))
    L0 = sum(ex * np.log(_theta11(np.array([0.0 + 0j]) - sh, q))[0]
             for sh, ex in terms(p1, complex(tau)))
    sp = _prod_spec(label, tau=tau, a=p1, terms=terms,
                    const=complex(-L0), nb=nb)
    sp['boxtype'] = tuple(int(x) for x in e)
    return sp


# The (p1, p2, p3, tau) of each row are the notebook's own solved
# member -- (+-|+) states its 4-tuple outright, the other two set
# tau = 0.8i and tabulate (p2, p3) against p1, and the rows below are
# the table entries at p1 = 0.13 and 0.06.  d follows each notebook's
# qq1, per the table above.
_SPECS['BOX_1001'] = _box_spec(
    "Box Type (+-|+) (exact, genus 5)", (-1, 1, 1, -1),
    0.1, 0.2, 0.46802126852411385, 0.42287483495076733j,
    d=-0.5 - 0.1 + 0.2 + 0.46802126852411385,
    nb="Box_Type_g_5_-_1_0_0_1_.nb")
_SPECS['BOX_1010'] = _box_spec(
    "Box Type (+-+|-) (exact, genus 5)", (-1, 1, -1, 1),
    0.13, 0.2540625168102844, 0.40751143412603386, 0.8j,
    d=0.13 - 0.2540625168102844 + 0.40751143412603386,
    nb="Box_Type_g_5_-_1_0_1_0_.nb")
_SPECS['BOX_1011'] = _box_spec(
    "Box Type (+-+|+) (exact, genus 5)", (-1, 1, -1, -1),
    0.06, 0.25007414956744817, 0.43994933834214295, 0.8j,
    d=0.5 - 0.06 + 0.25007414956744817 - 0.43994933834214295,
    nb="Box_Type_g_5_-_1_0_1_1_.nb")

# The box cells.  Same defect as F-RD and F-RD(r), same cure: the
# bottom edge runs through all three branch points +-p1, +-p2, +-p3
# and the top edge through the fourth at d + tau/2, so read whole both
# classified as 'neither', only the lids survived, and all three rows
# grew as z columns.  Split, the eight arcs are planar to 1e-8 and --
# with d corrected -- land on the axis-aligned walls the series is
# named for: the patch is the chamber of a pmm prism over the
# rectangle [xL, xR] x [yT, 0], and reflecting it through three walls
# (word 'emn', 8 copies) closes the ORTHORHOMBIC translational cell
# 2(xR - xL) x 2|yT| x 1, which tiles by pure translation.
#
# Which arc lies on which wall differs per sign vector -- (+-|+) puts
# its second x-wall arc on the bottom edge where the other two put
# both bottom x-arcs on the SAME wall -- so the maps below are per
# row, read off the classified patch.  The wall offsets are SOLVED by
# the same 1D path integrals as F-RD's and F-RD(r)'s (`box_geometry`),
# and the redundancy is the consistency check: two independent arcs
# land on one wall to 1.4e-9 or better, and the y = 0 wall's second
# arc closes to 7e-10, all three rows.  No Evolver datafile or nodal
# row exists for any box type, so the checks are internal, as for
# F-RD(r).  (BOX_1011's cell comes out 0.758817 x 0.758674 x 1 --
# nearly but measurably NOT square: nothing in its symmetry forces
# equality, unlike F-RD(r)'s quarter twist.)
_BOX_WALLS = {
    # key: (xL, xR, yT); yB = 0 exactly (the base corner sits on it)
    'BOX_1001': (-0.0680466833118, 0.1187855301121, -0.2179935317806),
    'BOX_1010': (-0.0767466285526, 0.2905562716677, -0.3867431090808),
    'BOX_1011': (-0.0537367583924, 0.3256717836098, -0.3793368720094),
}
_BOX_TOPMAP = {
    # which wall each TOP arc lies on: (y=1#0, y=1#1)
    'BOX_1001': ('xR', 'yT'),
    'BOX_1010': ('yT', 'xR'),
    'BOX_1011': ('xR', 'yT'),
}
_BOX_BOT3 = {'BOX_1001': 'xR', 'BOX_1010': 'xL', 'BOX_1011': 'xL'}
for _k in ('BOX_1001', 'BOX_1010', 'BOX_1011'):
    _sp = _SPECS[_k]
    _p1 = float(_sp['a'])
    _shifts = [s for s, _c in _sp['terms'](_p1, _sp['tau'])]
    _reals = sorted({round(float(np.real(s)), 12) for s in _shifts
                     if abs(np.imag(s)) < 1e-12 and np.real(s) > 0})
    _dcut = sorted({round(float(np.real(s)), 12) for s in _shifts
                    if abs(np.imag(s)) > 1e-12
                    and 0.0 < np.real(s) < 0.5})[0]
    _xL, _xR, _yT = _BOX_WALLS[_k]
    _off = {'xL': _xL, 'xR': _xR, 'yT': _yT}
    _nrm = {'xL': (1.0, 0.0, 0.0), 'xR': (1.0, 0.0, 0.0),
            'yT': (0.0, 1.0, 0.0)}
    _t0, _t1 = _BOX_TOPMAP[_k]
    _b3 = _BOX_BOT3[_k]
    _sp['splits'] = tuple(_reals)
    _sp['split_edge'] = 'y0'
    _sp.update(
        cell_basis=(2.0 * (_xR - _xL), 2.0 * abs(_yT), 1.0),
        tsplits=(_dcut,),
        exact_planes={
            'x=0': (0.0, 0.0, 1.0), 'x=1': (0.0, 0.0, 1.0),
            'y=0#0': (0.0, 1.0, 0.0), 'y=0#2': (0.0, 1.0, 0.0),
            'y=0#1': (1.0, 0.0, 0.0), 'y=0#3': _nrm[_b3],
            'y=1#0': _nrm[_t0], 'y=1#1': _nrm[_t1]},
        exact_offsets={
            'x=0': 0.0, 'x=1': 0.5,
            'y=0#0': 0.0, 'y=0#2': 0.0,
            'y=0#1': _xL, 'y=0#3': _off[_b3],
            'y=1#0': _off[_t0], 'y=1#1': _off[_t1]},
        letters={'e': 'x=1',
                 'm': ('y=0#3' if _b3 == 'xR'
                       else ('y=1#0' if _t0 == 'xR' else 'y=1#1')),
                 'n': 'y=1#0' if _t0 == 'yT' else 'y=1#1'},
        words=('emn',))
del _k, _sp, _p1, _shifts, _reals, _dcut, _xL, _xR, _yT, _off, _nrm
del _t0, _t1, _b3


def box_geometry(key, n=8000):
    """Re-derive a box row's wall offsets from the Weierstrass data.

    Returns {arc name: (x1, x2)} for one probe point on each of the
    five split arcs (both bottom x-wall arcs, the bottom y = 0 return
    arc, and the two top arcs), by the same interior 1D path integrals
    as `frd_geometry` / `frdr_geometry`.  Probing every arc rather
    than every wall is what makes the redundancy testable: two arcs
    that claim one wall must integrate to the same offset, and the
    y = 0 return arc must come back to zero.
    """
    sp = _SPECS[key]
    p1 = float(sp['a'])
    tau = sp['tau']
    terms = sp['terms'](p1, tau)
    q = np.exp(1j * np.pi * tau)
    shifts = [s for s, _c in terms]
    p1_, p2_, p3_ = sorted({round(float(np.real(s)), 12) for s in shifts
                            if abs(np.imag(s)) < 1e-12
                            and np.real(s) > 0})
    d = sorted({round(float(np.real(s)), 12) for s in shifts
                if abs(np.imag(s)) > 1e-12
                and 0.0 < np.real(s) < 0.5})[0]

    def logA(z):
        L = np.zeros(z.shape, dtype=complex)
        for sh, c in terms:
            lg = np.log(_theta11(z - sh, q))
            L = L + c * (np.real(lg) + 1j * np.unwrap(np.imag(lg)))
        return L

    def at(zst):
        mid = tau / 4.0
        xr = float(np.real(zst))
        p = np.concatenate([np.linspace(0.0, mid, n + 1),
                            np.linspace(mid, xr + mid, n + 1)[1:],
                            np.linspace(xr + mid, zst, n + 1)[1:]])
        mids = 0.5 * (p[:-1] + p[1:])
        L = logA(mids) + complex(sp['const'])
        g, inv = np.exp(L), np.exp(-L)
        dz = np.diff(p)
        return (float(np.real(np.sum(0.5 * (inv - g) * dz))),
                float(np.real(np.sum(0.5j * (inv + g) * dz))))

    return {'y=0#1': at(0.5 * (p1_ + p2_)),
            'y=0#2': at(0.5 * (p2_ + p3_)),
            'y=0#3': at(0.5 * (p3_ + 0.5)),
            'y=1#0': at(0.5 * d + tau / 2.0),
            'y=1#1': at(0.5 * (d + 0.5) + tau / 2.0)}


def _cluster_path(z0, z1, n=2000):
    """Nodes and weights along a straight path whose ENDS are theta
    zeros.  Same substitution as `spec_period`, for the same reason."""
    u = (np.arange(n) + 0.5) / n
    s = 0.5 * (1.0 - np.cos(np.pi * u))
    return z0 + (z1 - z0) * s, 0.5 * np.pi * np.sin(np.pi * u) / n * (z1 - z0)


def _lopez_ros(terms, const, a, tau, z0, z1):
    """Solve for the Lopez-Ros factor rho that makes a surface close.

    Weber's notebooks set rho = sqrt(Int phi2 / conj(Int phi1)) along a
    path between two branch points.  It is a genuine unknown, not a
    cosmetic scale: it is what makes the horizontal period condition
    Int G dh = conj(Int dh/G) hold, and dropping it gives a surface that
    does not close up.
    """
    q = np.exp(1j * np.pi * tau)
    z, w = _cluster_path(complex(z0), complex(z1))
    L = np.full(z.shape, complex(const), dtype=complex)
    for sh, e in terms(a, tau):
        L = L + e * np.log(_theta11(z - sh, q))
    g = np.exp(L)
    i1 = np.sum(g * w)
    i2 = np.sum((1.0 / g) * w)
    return np.sqrt(i2 / np.conj(i1))


# Batista's triply periodic Costa surface, genus 5 -- the (+++|-) box
# type, and the surface Weber also calls a triply periodic
# Costa-Hoffman-Meeks.  Three (tau, a) pairs are tabulated; this is the
# tau = 0.8i member.  Note the DATABASE records `triply-periodic-costa`
# and `horgan-surface` as distinct objects, and they are: the finite
# Horgan surface is proved not to exist, while this one does.
_TPC_A, _TPC_TAU = 0.2723060550713618, 0.8j


def _tpc_terms(a, tau):
    return ((0.0, -0.5), (a, 0.5), (-a, 0.5), (0.5, 0.5),
            (tau / 2.0, -0.5), (0.5 - tau / 2.0, -0.5))


_SPECS['TRIPLY_COSTA'] = _prod_spec(
    "Triply Periodic Costa (Batista, exact fundamental piece, genus 5)",
    tau=_TPC_TAU, a=_TPC_A, terms=_tpc_terms,
    const=0.25j * math.pi,
    nb="Triply_Costa_g_4_straight.nb")
# rho is solved, not guessed -- see `_lopez_ros`.
_SPECS['TRIPLY_COSTA']['const'] = (
    0.25j * math.pi
    + np.log(_lopez_ros(_tpc_terms, 0.25j * math.pi, _TPC_A, _TPC_TAU,
                        0.0, _TPC_A)))

# Its cell, by declared elements.  Classified from the patch, the
# group never closed: the bottom edge carries the branch point at
# x = a and so must be split there (unsplit, the arc reads 'neither'
# and the y wall is lost), and the graded quadrature shifts whole arcs
# off their walls by O(1/n) -- 3% of the span at the operator's
# default resolution -- so near-coincident mirror pairs generate a
# spurious tiny translation instead of a lattice.  The walls are
# SOLVED by `spec_wall_probes` (path integrals, converged to 1e-10;
# the base corner is a branch point, which the probe's graded first
# leg integrates exactly): mirrors x = 0, y = 0 through the base
# corner and x = xR opposite,
# the lid z = 1/2, and the straight line x = y on z = 0 as a half-turn
# axis -- the Costa core's straight line, which carries the x walls
# onto the y walls and so supplies the y period the backlog found
# missing.  `_assemble` then closes the tetragonal cell.
_TPC_X0, _TPC_XR = 0.0, 0.4513306226147177
_SPECS['TRIPLY_COSTA'].update(
    splits=(_TPC_A,),
    exact_planes={'x=1': (0.0, 0.0, 1.0), 'y=0#0': (0.0, 1.0, 0.0),
                  'y=0#1': (1.0, 0.0, 0.0), 'y=1': (1.0, 0.0, 0.0)},
    exact_axes={'x=0': (1.0, 1.0, 0.0)},
    exact_offsets={'x=1': 0.5, 'y=0#0': _TPC_X0, 'y=0#1': _TPC_X0,
                   'y=1': _TPC_XR})
_SPECS['TRIPLY_COSTA']['label'] = (
    "Triply Periodic Costa (Batista, exact, genus 5)")

# The Simoes-Batista surface, genus 7: Batista's triply periodic Costa
# with a handle added.  Twelve theta factors on a rectangular lattice,
# with a two-parameter period problem Weber solved; this is the
# tau = 0.97i member.
_SB_A, _SB_B, _SB_TAU = (0.04631108617540206, 0.19605836826545586, 0.97j)
_SPECS['SIMOES_BATISTA'] = _prod_spec(
    "Simoes-Batista Surface (exact, genus 7)",
    tau=_SB_TAU, a=_SB_A,
    terms=lambda a, tau, _b=_SB_B: (
        (a, -0.5), (-a, 0.5), (0.25, 0.5), (-0.25, -0.5),
        (0.5 - a, -0.5), (-(0.5 - a), 0.5),
        (0.25 - tau / 2.0, -0.5), (-(0.25 + tau / 2.0), 0.5),
        (_b - tau / 2.0, -0.5), (-(_b + tau / 2.0), 0.5),
        (0.5 - _b - tau / 2.0, -0.5), (-(0.5 - _b + tau / 2.0), 0.5)),
    const=0.25j * math.pi,
    nb="Sim-es-Batista-g-7.nb")
_SPECS['SIMOES_BATISTA']['test_res'] = (60, 90)


# --------------------------------------------------------------------
# Triply periodic Horgan surface (Catenoid-Scherk limits), genus 5
# --------------------------------------------------------------------
# Weber's ch263: a 1-parameter family with vertical symmetry planes
# over a square grid and diagonal horizontal lines, limiting in noded
# planes and in doubly periodic Karcher-Scherk surfaces.  Its neck
# configuration is exactly that of the FINITE Horgan surface, which is
# proved NOT to exist -- but this triply periodic relative does, with a
# 1-dimensional period problem Weber solves by an extremal-length
# picture proof.  The database keeps `horgan-surface` (non-existent)
# and `triply-periodic-horgan` (this row) deliberately distinct.
#
# Data transcribed from `Triply_Horgan.nb`: eight theta factors at
# half powers, dh = dz, G normalised to i at cp = 1/4 + tau/4, and the
# a = 1/4 member with tau solved from the notebook's own test
#     Re Int_0^a om1 dz = 0
# re-derived here (bisection over t in (0.2, 1)) to
#     tau = 0.840021463682679 i.
#
# THE IDENTITY THAT VERIFIES THE ROW, measured before it was added and
# gated in the self-test: the period problem is 2-dimensional on its
# face (the notebook's first `tst` has two components) and Weber's
# extremal-length argument says solving the FIRST kills the SECOND.
# Measured: at tau*, the unimposed second component
#     Re Int_0^{1/2 + tau/2} om2 dz = 4.0e-14.
# A wrong exponent, shift or normalisation moves that to O(1e-2).
#
# References:
# - M. Weber, "Catenoid-Scherk Limits -- aka Triply Periodic Horgan
#   Surface", minimalsurfaces.blog (mirror ch263; notebook
#   `Triply_Horgan.nb` -- the data and the period test above).
_TPH_A = 0.25
_TPH_TAU = 0.840021463682679j


def _tph_terms(a, tau):
    return ((0.0, -0.5), (a, 0.5), (-a, 0.5),
            (0.5 - a + tau / 2.0, -0.5), (-(0.5 - a + tau / 2.0), -0.5),
            (0.5, 0.5), (tau / 2.0, -0.5), (0.5 + tau / 2.0, 0.5))


def _norm_const(terms, a, tau, z0, base):
    """log of the constant that normalises exp(sum c log theta) to
    `base` at z0, on principal branches.  A branch slip against the
    patch's unwrapped log only rotates the immersion about the vertical
    axis (G -> e^{i psi} G is an isometry of the piece), so principal
    branches are enough."""
    q = np.exp(1j * np.pi * tau)
    L = complex(np.log(complex(base)))
    for sh, c in terms(a, tau):
        L = L - c * np.log(complex(_theta11(np.asarray(z0 - sh), q)))
    return L


_SPECS['TRIPLY_HORGAN'] = _prod_spec(
    "Triply Periodic Horgan Surface (exact, genus 5)",
    tau=_TPH_TAU, a=_TPH_A, terms=_tph_terms,
    const=_norm_const(_tph_terms, _TPH_A, _TPH_TAU,
                      0.25 + _TPH_TAU / 4.0, 1j),
    splits=(0.25,),
    nb="Triply_Horgan.nb")
_SPECS['TRIPLY_HORGAN']['tsplits'] = (0.25,)
# The same chamber as the triply periodic Costa's (see there): walls
# solved by `spec_wall_probes`, the diagonal line on z = 0 a half-turn
# axis, and `_assemble` closes the tetragonal cell.
_TPH_X0, _TPH_XR = 0.0, 0.5255458875528756
_SPECS['TRIPLY_HORGAN'].update(
    exact_planes={'x=1': (0.0, 0.0, 1.0),
                  'y=0#0': (0.0, 1.0, 0.0), 'y=1#1': (0.0, 1.0, 0.0),
                  'y=0#1': (1.0, 0.0, 0.0), 'y=1#0': (1.0, 0.0, 0.0)},
    exact_axes={'x=0': (1.0, 1.0, 0.0)},
    exact_offsets={'x=1': 0.5, 'y=0#0': _TPH_X0, 'y=1#1': _TPH_X0,
                   'y=0#1': _TPH_X0, 'y=1#0': _TPH_XR})


# --------------------------------------------------------------------
# Wei's triply periodic surface of genus 4 -- the (a, b) = (0.1, 0.3)
# member, and the label says so
# --------------------------------------------------------------------
# Wei's 1992 family is TWO-parameter; his doubly periodic genus-2
# surfaces arise as limits.  `Wei_Genus_4_V1_.nb` does not pin a
# canonical member: it chooses (a, b) = (0.1, 0.3), derives the third
# branch value from the Abel relation c = b - a, and solves the ONE
# remaining period condition
#     Re Int_a^b om2 dz = 0
# for the modulus.  Re-derived here (bisection over t in (0.1, 1.5)):
#     tau = 0.849141499409681 i.
# This row is THAT member -- the F-RD lesson: a generic member of a
# family must not ship under the family's bare name, so the label
# carries (a, b) explicitly and the record's note says the same.
#
# The verifying identity, gated in the self-test: the stored tau is
# re-derived from the notebook's own period integral and must land on
# the stored value to 1e-9; and the Abel relation c = b - a is what
# makes the six theta factors a legal Gauss map divisor on the torus
# (sum of zeros minus poles = 0 mod the lattice), which the re-solve
# exercises through every factor.
#
# References:
# - F. Wei, "Some existence and uniqueness theorems for doubly periodic
#   minimal surfaces", Invent. Math. 109 (1992) 113-136.
# - M. Weber, "Wei's Triply Periodic Surface of Genus 4",
#   minimalsurfaces.blog (mirror ch335; notebook `Wei_Genus_4_V1_.nb`).
_WEI4_A, _WEI4_B = 0.1, 0.3
_WEI4_TAU = 0.849141499409681j


def _wei4_terms(a, tau, _b=_WEI4_B):
    c = _b - a
    return ((a, 0.5), (_b, -0.5), (c + tau / 2.0, 0.5),
            (-a, -0.5), (-_b, 0.5), (-c + tau / 2.0, -0.5))


_SPECS['WEI_G4'] = _prod_spec(
    "Wei Triply Periodic Surface (genus 4, a=0.1 b=0.3 member)",
    tau=_WEI4_TAU, a=_WEI4_A, terms=_wei4_terms,
    const=_norm_const(_wei4_terms, _WEI4_A, _WEI4_TAU, 0.0, 1.0),
    splits=(_WEI4_A, _WEI4_B),
    nb="Wei_Genus_4_V1_.nb")
_SPECS['WEI_G4']['tsplits'] = (_WEI4_B - _WEI4_A,)
# Wei's surface is a box chamber, the same shape as the Box types: its
# seven arcs lie on the lids z = 0 and 1/2 and on four vertical walls,
# y = 0 (two arcs), y = yT, x = xL and x = xR.  Classified from the
# patch, the two y = 0 arcs miss each other by up to 2.4e-4 -- the
# graded quadrature shifts whole arcs off their planes by O(1/n), as
# for F-RD -- and the reflections in two such near-coincident planes
# generate a spurious translation of 5e-4: no discrete group, no cell,
# and the row shipped its bare fundamental piece.  The walls are SOLVED
# here by `spec_wall_probes` (1D path integrals, converged to 1e-9 and
# independent of the sampling: both y = 0 arcs land on 0 to 4e-11),
# and the word 'emn' -- lid, x wall, y wall, 8 copies -- closes the
# orthorhombic cell 2(xR - xL) x 2|yT| x 1, which tiles by translation.
_WEI4_XL, _WEI4_XR = -0.30666527413081246, 0.08223449953868382
_WEI4_YT = -0.4157657486019136
_SPECS['WEI_G4'].update(
    cell_basis=(2.0 * (_WEI4_XR - _WEI4_XL), 2.0 * abs(_WEI4_YT), 1.0),
    exact_planes={
        'x=0': (0.0, 0.0, 1.0), 'x=1': (0.0, 0.0, 1.0),
        'y=0#0': (0.0, 1.0, 0.0), 'y=0#2': (0.0, 1.0, 0.0),
        'y=0#1': (1.0, 0.0, 0.0), 'y=1#0': (1.0, 0.0, 0.0),
        'y=1#1': (0.0, 1.0, 0.0)},
    exact_offsets={
        'x=0': 0.0, 'x=1': 0.5, 'y=0#0': 0.0, 'y=0#2': 0.0,
        'y=0#1': _WEI4_XR, 'y=1#0': _WEI4_XL, 'y=1#1': _WEI4_YT},
    letters={'e': 'x=1', 'm': 'y=0#1', 'n': 'y=1#1'},
    words=('emn',))


# --------------------------------------------------------------------
# Three more cells by the F-RD recipe: rPD, C(H), Simoes-Batista
# --------------------------------------------------------------------
# The closure tell (see the F-RD block) convicted these three of the
# same defect: faces grow with reflection depth while the in-plane
# extent collapses -- a frieze, not a cell.  Split at their branch
# points and probed by the same 1D path integrals (`spec_wall_probes`),
# every boundary arc is a planar geodesic on a small set of walls, so
# each patch is a kaleidoscope prism chamber and a word closes it.
#
#   rPD   was built on a domain TWO torus periods wide, xlim
#       (-0.5, 1.5) -- its Gauss map has x-period 1, so the patch
#       contained a translated copy of itself (both vertical edges
#       probe to the same x1, offset by the pure in-plane translation
#       (0, -1.135, 0)), and every reflection of it partially
#       OVERLAPPED it: 1064 duplicate faces from the very first word
#       tried.  The domain is now halved to one period, (-0.5, 0.5),
#       whose right edge is the midline fixed by z -> 1 - conj(z):
#       probed, it lies in the vertical plane y = c to an exact zero
#       singular value.  The half patch is a true chamber: lids z = 0
#       and z = -Im(tau)/2 on the horizontal edges (theta = pi/2 puts
#       the height on -Im z; no split needed, the branch point on the
#       bottom edge does not break the plane), the -30 degree wall
#       through the base corner (probe residual 8e-17) on x=0, and
#       the y = c wall on x=1 -- normals 120 degrees apart, a (3,3,3)
#       wedge, so the word is a lid times the fan: 12 copies, a
#       hexagonal prism cell.
#   C(H)  is the trigonal twin of the trigroup rows: two hexagonal
#       diagonals plus an x wall bound a (3,3,3) triangle -- probed
#       equilateral to 1e-9, though that is forced by the directions
#       -- and the real consistency checks are the two wall PAIRS:
#       the x wall carries two independent arcs agreeing to 2.6e-10,
#       and the zero-offset diagonal carries two agreeing to 3e-10.
#   Simoes-Batista  is the square pmm box of its F-RD(r) kinship:
#       three arcs on the x = xR wall agree to 9e-10, three on y = 0
#       to 9e-10, and the solved box comes out SQUARE to 3.3e-10
#       (xR - xL = yT), which its S4 symmetry forces -- measured, not
#       assumed, since the three walls are solved independently.
_RPD_C = -0.9710767107707       # the +30 degree wall, solved
_SPECS['RPD'].update(
    # QUARTER of the original domain.  One halving removes the torus
    # period the old two-period domain wrapped (its Gauss map has
    # x-period 1); the second halving removes the internal mirror
    # fixed by z -> -conj(z): the line x = 0 probes onto the +30
    # degree wall with an exactly zero third singular value, so
    # [-0.5, 0] is the true chamber, bounded by the -30 wall through
    # the base corner, the +30 wall at _RPD_C, and the two lids.
    xlim=(-0.5, 0.0),
    # weld: 1e-7, far below the shared ladder's entries.  The graded
    # rows hug the walls so closely here that a 1e-5 weld STITCHES a
    # copy to its mirror image one row in from the arc -- 355 over-
    # shared edges at n = 100, 980 at 160 -- while the true seams are
    # projected-exact and merge at any tolerance at all.
    weld=1e-7,
    exact_planes={
        'y=0': (0.0, 0.0, 1.0), 'y=1': (0.0, 0.0, 1.0),
        'x=0': (SQRT3, -1.0, 0.0), 'x=1': (SQRT3, 1.0, 0.0)},
    exact_offsets={
        'y=0': 0.0, 'y=1': -2.0 * 0.3908504810515956,
        'x=0': 0.0, 'x=1': _RPD_C},
    letters={'a': 'y=0', 'b': 'x=0', 'c': 'x=1'},
    words=('abcbcbc',))

_CH_C1 = 0.3840920157           # the second diagonal wall, solved
_CH_C2 = -0.4221592879          # the x wall, solved (two-arc pair)
_SPECS['CH'].update(
    splits=(0.25 - _CH_SS, 0.25 + _CH_SS), split_edge='y0',
    tsplits=(0.25,),
    exact_planes={
        'x=0': (0.0, 0.0, 1.0), 'x=1': (0.0, 0.0, 1.0),
        'y=0#0': (1.0, SQRT3, 0.0), 'y=1#1': (1.0, SQRT3, 0.0),
        'y=0#1': (1.0, -SQRT3, 0.0),
        'y=0#2': (1.0, 0.0, 0.0), 'y=1#0': (1.0, 0.0, 0.0)},
    exact_offsets={
        'x=0': 0.0, 'x=1': 0.5,
        'y=0#0': 0.0, 'y=1#1': 0.0,
        'y=0#1': _CH_C1,
        'y=0#2': _CH_C2, 'y=1#0': _CH_C2},
    letters={'e': 'x=1', 'b': 'y=0#0', 'c': 'y=0#1'},
    words=('ebcbcbc',))

_SB_XR = 0.0438544112295
_SB_XL = -0.9275193665379
_SB_YT = 0.9713737774419
_SPECS['SIMOES_BATISTA'].update(
    splits=(_SB_A, 0.25, 0.5 - _SB_A), split_edge='y0',
    tsplits=(_SB_B, 0.25, 0.5 - _SB_B),
    exact_planes={
        'x=0': (0.0, 0.0, 1.0), 'x=1': (0.0, 0.0, 1.0),
        'y=0#0': (0.0, 1.0, 0.0), 'y=0#2': (0.0, 1.0, 0.0),
        'y=1#0': (0.0, 1.0, 0.0),
        'y=0#1': (1.0, 0.0, 0.0), 'y=0#3': (1.0, 0.0, 0.0),
        'y=1#3': (1.0, 0.0, 0.0),
        'y=1#1': (1.0, 0.0, 0.0), 'y=1#2': (0.0, 1.0, 0.0)},
    exact_offsets={
        'x=0': 0.0, 'x=1': 0.5,
        'y=0#0': 0.0, 'y=0#2': 0.0, 'y=1#0': 0.0,
        'y=0#1': _SB_XR, 'y=0#3': _SB_XR, 'y=1#3': _SB_XR,
        'y=1#1': _SB_XL, 'y=1#2': _SB_YT},
    letters={'e': 'x=1', 'm': 'y=1#1', 'n': 'y=1#2'},
    words=('emn',),
    cell_basis=(2.0 * (_SB_XR - _SB_XL), 2.0 * _SB_YT, 1.0))


def spec_wall_probes(key, n=8000):
    """One interior 1D path-integral probe per boundary arc.

    The generic form of `frd_geometry` / `frdr_geometry` /
    `box_geometry`'s wall solver: cuts are read off the spec's own
    singularities, the path starts at the patch's true base corner
    (xlim[0], 0), routes through the interior at quarter height, and
    the associate angle is applied -- rPD needs that, its theta of
    pi/2 is what puts the lids on the horizontal edges.  Returns
    {arc name: (x1, x2, x3)}, with 'x=0'/'x=1' probed at mid height.
    """
    sp = _SPECS[key]
    a = float(sp['a'])
    tau = sp['tau']
    terms = sp['terms'](a, tau)
    q = np.exp(1j * np.pi * tau)
    x0, x1l = sp['xlim']
    y1 = sp['ylim'](tau)[1]
    rot = np.exp(1j * float(sp.get('theta', 0.0)))
    sing = spec_singularities(key)
    bot = sorted(px for (px, py) in sing if abs(py) < 1e-9
                 and x0 + 1e-9 < px < x1l - 1e-9)
    top = sorted(px for (px, py) in sing if abs(py - y1) < 1e-9
                 and x0 + 1e-9 < px < x1l - 1e-9)
    corner_sing = any(abs(px - x0) < 1e-9 and abs(py) < 1e-9
                      for (px, py) in sing)

    def logA(z):
        L = np.zeros(z.shape, dtype=complex)
        for sh, c in terms:
            lg = np.log(_theta11(z - sh, q))
            L = L + c * (np.real(lg) + 1j * np.unwrap(np.imag(lg)))
        return L

    def at(zst):
        z00 = complex(x0, 0.0)
        Y = 1j * y1 / 4.0
        xr = float(np.real(zst))
        # A branch point AT the base corner (the triply periodic Costa
        # and Horgan: exponent -1/2) makes the integrand ~ s^-1/2 at
        # the path's start, and uniform steps then miss O(n^-1/2) of it
        # -- a common-mode shift of every probe, 3.7e-4 at n = 8000,
        # halving only as n quadruples.  On that leg z = z00 + Y s^2,
        # which turns the integrand smooth in s (dz = 2 Y s ds cancels
        # the s^-1 of z^-1/2), so the midpoints are taken in s.
        s01 = np.linspace(0.0, 1.0, n + 1)
        legs = [z00 + Y * (s01 * s01 if corner_sing else s01),
                np.linspace(z00 + Y, xr + Y, n + 1)[1:]]
        if abs(float(np.imag(zst)) - float(np.imag(Y))) > 1e-12:
            legs.append(np.linspace(xr + Y, zst, n + 1)[1:])
        p = np.concatenate(legs)
        mids = 0.5 * (p[:-1] + p[1:])
        if corner_sing:
            sm = 0.5 * (s01[:-1] + s01[1:])
            mids[:n] = z00 + Y * sm * sm
        L = logA(mids) + complex(sp['const'])
        g, inv = np.exp(L), np.exp(-L)
        dz = np.diff(p)
        return (float(np.real(np.sum(0.5 * (inv - g) * rot * dz))),
                float(np.real(np.sum(0.5j * (inv + g) * rot * dz))),
                float(np.real(np.sum(rot * dz))))

    out = {}
    cuts_b = [x0] + bot + [x1l]
    for k in range(len(cuts_b) - 1):
        out['y=0#%d' % k] = at(0.5 * (cuts_b[k] + cuts_b[k + 1]))
    cuts_t = [x0] + top + [x1l]
    for k in range(len(cuts_t) - 1):
        out['y=1#%d' % k] = at(0.5 * (cuts_t[k] + cuts_t[k + 1]) + 1j * y1)
    out['x=0'] = at(complex(x0) + 1j * y1 / 2.0)
    out['x=1'] = at(complex(x1l) + 1j * y1 / 2.0)
    return out


# --------------------------------------------------------------------
# Hackman's toroidal 1-noid -- DEFERRED, and exactly why
# --------------------------------------------------------------------
# This is the row that `dh_terms` was built for, and the data is right:
#
#     k = 1/3,   tau = t + 2i,
#     g  = theta11(z + k/2) / theta11(z - k/2),
#     dh = sigma(z - k/2) sigma(z + k/2) / sigma(z)^2
#        = const * theta11(z - k/2) theta11(z + k/2) / theta11(z)^2,
#
# the sigma-to-theta step being exact because the eta-exponentials cancel
# (see the note in `_spec_patch`), with the constant folding into the
# Bonnet phase.  Driven through the spec engine on a domain clear of the
# origin it converges cleanly to minimal -- median |H| * diam
# 6.67e-4 -> 2.29e-4 -> 1.04e-4 over n = 45/75/110, better than an order
# of magnitude under any shipped row.
#
# It does NOT ship, because of what sits at the origin.  The exponents
# there are p = 0 from g and d = -2 from dh, so the integrand goes like
# s^-2: an order-two POLE, which is the catenoid end of the 1-noid, not
# a branch point.  Grading cannot absorb that -- s^-2 is not integrable
# -- and the rectangle domain has no way to excise a puncture at one of
# its own corners.  Truncating the domain to avoid the origin does give
# a minimal patch, but it is a patch with the surface's defining feature
# cut out, which would be a misleading thing to ship under this name.
#
# Resume: the row needs end trimming (a masked puncture, as the zoo's
# disk domains have) plus the screw-motion assembly of 2 pi k per storey,
# and the modulus t solved from the notebook's 1-D FindRoot on
# period(k, tau) with the seed t in [0.15, 0.25].  The Bonnet phase does
# NOT need its transcendental closed form transcribed -- it is the
# associate angle, already a spec field, so it can be solved for by the
# same closure condition rather than typed in.
#
# References:
# - M. Hackman, thesis; toroidal 1-Noids on every conformal type of
#   torus.  Reported at M. Weber, "Hackman surfaces",
#   minimalsurfaces.blog, whose notebook `Hackman-Surfaces.nb` carries
#   the data transcribed above.
_HACKMAN_DEFERRED = dict(
    label="Hackman Surface (toroidal 1-noid)",
    tau=0.2 + 2.0j, a=1.0 / 6.0,          # a = k/2, k = 1/3
    terms=lambda a, tau: ((a, -1.0), (-a, 1.0)),
    dh_terms=lambda a, tau: ((a, 1.0), (-a, 1.0), (0.0, -2.0)),
    const=0j, theta=0.0,
    xlim=(0.0, 0.5), ylim=lambda t: (0.0, np.imag(t) / 2.0),
    nb="Hackman-Surfaces.nb")


def _kink_index(curve, min_turn=30.0):
    """Where a boundary curve turns a corner, or None.

    Used to split an edge that is two symmetry elements meeting at a
    branch point.  This is NOT a fit: on R-II's vertical edges the
    turning angle is 135.000 degrees at exactly one node and 0.000 at
    every other, and the node sits at the same fraction of the edge
    (0.663) at every resolution tried.  A corner that sharp is a
    structural feature of the surface, not a numerical artifact -- and
    the split is gated afterwards by requiring both halves to come out
    straight, so a wrong guess here cannot ship.
    """
    C = np.asarray(curve, dtype=float)
    if len(C) < 5:
        return None
    d = np.diff(C, axis=0)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    u = d / np.maximum(n, 1e-300)
    cosang = np.clip(np.einsum('ij,ij->i', u[:-1], u[1:]), -1.0, 1.0)
    turn = np.degrees(np.arccos(cosang))
    j = int(np.argmax(turn))
    if float(turn[j]) < min_turn:
        return None
    return j + 1


def spec_curves(key, P):
    """The boundary curves of a spec patch, split where the spec says.

    The generic version takes the four edges whole.  That is right when
    each edge is a single symmetry element, and wrong when one runs
    through a branch point: CLP's y = 0 edge is two straight 2-fold axes
    meeting at x = a, and read as one curve it classifies as a single
    plane and contributes one generator instead of two.  With only that
    one, the group's translations come out rank 1 and the surface cannot
    be assembled at all.
    """
    sp = _SPECS[key]
    curves = [('x=0', P[0, :]), ('x=1', P[-1, :])]
    splits = sp.get('splits', ())
    tsplits = sp.get('tsplits', ())
    if not tsplits:
        curves.append(('y=1', P[:, -1]))
    if not splits:
        curves.append(('y=0', P[:, 0]))
        if not tsplits:
            return _split_vertical_edges(key, P, curves)
    xs = _spec_nodes(key, P.shape[0])[0]
    x1 = sp['xlim'][1]

    def _cut(edge, cuts, fmt):
        # Named by SEGMENT INDEX, not by formatted coordinates: the
        # graded nodes put the first one at -2.8e-17 rather than 0,
        # which formats as "-2.78e-17" and silently stopped matching
        # the spec's element list -- dropping a generator and with it
        # the whole assembly.
        lo = 0
        for k, c in enumerate(list(cuts) + [x1]):
            hi = int(np.argmin(np.abs(xs - c)))
            if hi - lo >= 3:
                curves.append((fmt % k, edge[lo:hi + 1]))
            lo = hi

    if splits:
        edge = P[:, 0] if sp.get('split_edge', 'y0') == 'y0' else P[:, -1]
        _cut(edge, splits, 'y=0#%d')
    # A spec may split the TOP edge too.  F-RD needs it: both of its
    # horizontal edges run through two branch points each, so each is
    # three symmetry elements, and read whole both classify as
    # 'neither' -- which is how its in-plane generators got lost.
    if tsplits:
        _cut(P[:, -1], tsplits, 'y=1#%d')
    return curves


def _split_vertical_edges(key, P, curves):
    """Split the x = const edges where they turn a corner.

    R-II needs it: each of its vertical edges is TWO 2-fold axes meeting
    at the y = a branch point, and read whole the pair is planar (it lies
    in z = const) but not straight, so the classifier calls it a plane
    and the two axes are lost.
    """
    names = _SPECS[key].get('vsplits') or ()
    if not names:
        return curves
    out = [(nm, C) for nm, C in curves if nm not in names]
    rows = {'x=0': P[0, :], 'x=1': P[-1, :]}
    for nm in names:
        row = rows.get(nm)
        if row is None:
            continue
        j = _kink_index(row)
        if j is None or j < 3 or len(row) - j < 3:
            out.append((nm, row))
            continue
        out.append((nm + '#0', row[:j + 1]))
        out.append((nm + '#1', row[j:]))
    return out


# Order of the transform set each cell word generates, with WHERE the
# number comes from -- the two are not the same kind of evidence and the
# self-test says which it is printing.
#
# "Evolver" means Brakke's own datafile was run and reported that count.
# "group" means it was derived here from the measured mirror angles: two
# planes meeting at pi/n generate a dihedral group of order 2n, which a
# perpendicular lid doubles.  I-6 is the second kind -- its datafile
# assembles the surface a different way (translations and a half-turn),
# so there is no Evolver count for THIS word to compare against, only
# the group order, which the word reaches from three spellings alike.
_WORD_COPIES = {'SS': (16, 'Evolver'), 'HT': (24, 'Evolver'),
                'H2R': (24, 'Evolver'), 'TR': (24, 'Evolver'),
                'RII': (64, 'Evolver x2'),
                # {1,e}{1,m}{1,n}{1,a,b,ab}: 2mm at the cube centre's
                # vertical axis times three face reflections.  Cross-
                # checked against Brakke: FRDadj.fe fills the same
                # conventional cell with 192 copies of a patch that is
                # a SIXTH of this one (his is 1/192 of the cell, ours
                # 1/32 -- one chamber of the (4,4,2) prism).
                'FRD_EXACT': (32, 'group'),
                # {1,e}{1,m}{1,n}: the pmm prism chamber reflected
                # through three of its walls.  No Evolver datafile
                # exists for the quarter-twisted variant, so the count
                # is group order, not an Evolver run.
                'FRDR': (8, 'group'),
                # The box types are the same chamber-through-three-
                # walls construction; no Evolver datafiles exist.
                'BOX_1001': (8, 'group'),
                'BOX_1010': (8, 'group'),
                'BOX_1011': (8, 'group'),
                # A lid times a (3,3,3) fan: 2 x 6.  rPD's hexagonal
                # prism and C(H)'s are the same shape of word the
                # trigroup rows use, with the fan order falling out of
                # the 60-degree wall pair.
                'RPD': (12, 'group'),
                'CH': (12, 'group'),
                # Simoes-Batista is the square pmm box of its F-RD(r)
                # kinship: chamber through three walls.
                'SIMOES_BATISTA': (8, 'group'),
                # Wei's genus 4: the same box chamber through three
                # of its walls.
                'WEI_G4': (8, 'group')}


def spec_modulus_range(key):
    """(lo, hi, default) for a spec whose family a UI can walk, or None.

    The triangle-group rows are one-parameter families in the torus
    modulus `tau`, and which member you get is a real choice rather than
    an implementation detail -- it is what decides whether the cell is
    squat or elongated, and Brakke's published figures are particular
    members.
    """
    # `.get` on the OUTER lookup too: this is called with any
    # TPMS_EXACT row id, including the relaxation and conjugate-Plateau
    # ones that have no `_SPECS` entry at all.  Indexing directly here
    # raised KeyError and took out R-III, I-8 and I-9.
    sp = _SPECS.get(key)
    r = sp.get('tau_range') if sp else None
    return tuple(r) if r else None


def set_spec_modulus(key, value):
    """Pick the family member, the way `clp_params` picks CLP's.

    The spec table is the only channel a TPMS_EXACT row has for a shape
    parameter.  `_spec_state` already keys the build cache on `tau`, so
    a change here invalidates it correctly.
    """
    rng = spec_modulus_range(key)
    if rng is None:
        return
    lo, hi, _d = rng
    _SPECS[key]['tau'] = complex(0.0, min(max(float(value), lo), hi))


def spec_periods(key, n=20000, base=None):
    """The surface's translation lattice, straight from its Weierstrass
    data rather than inferred from whichever boundary curves classify.

    Re of the integral of phi around a cycle of the torus IS a
    translation of the surface, so integrating along z -> z + 1 and
    z -> z + tau gives two lattice vectors directly.  Returns them as a
    pair of real 3-vectors.

    Gated in `_selftest` on H'-T, whose z period comes out (0, 0, 1) to
    1e-9 and matches the height of the cell the word route assembles.

    This exists for the surfaces the cell-word route cannot reach.  I-6,
    I-8, I-9 and R-III are LAYER surfaces in Brakke's datafiles, built
    from translations and a screw rather than from mirrors, and our
    patches yield only point groups -- no two of their vertical mirrors
    are parallel, so no in-plane translation can be formed from them.
    The lattice has to come from the data, and this is where it comes
    from.  NOTE that having the vectors is not yet enough: adding one as
    a generator letter to I-6 was tried and every word refused, so the
    remaining piece is understanding how the translation and the point
    group share a fundamental domain, not the arithmetic below.
    """
    sp = _SPECS[key]
    tau = sp['tau']
    a = float(sp['a'])
    q = np.exp(1j * np.pi * tau)
    ang = sp.get('theta', 0.0)
    if base is None:
        base = 0.25 + 0.25j * float(np.imag(tau))

    def leg(delta):
        u = (np.arange(int(n)) + 0.5) / float(n)
        z = (base + delta * u)[None, :]
        L = np.full(z.shape, complex(sp.get('const', 0)), dtype=complex)
        for sh, c in sp['terms'](a, tau):
            L = L + c * _log_theta(z - sh, q)
        g = np.exp(L)
        inv = 1.0 / g
        dh = np.ones_like(g)
        if 'dh_terms' in sp:
            Ld = np.zeros(z.shape, dtype=complex)
            for sh, c in sp['dh_terms'](a, tau):
                Ld = Ld + c * _log_theta(z - sh, q)
            dh = np.exp(Ld)
        W = np.stack([0.5 * (inv - g) * dh, 0.5j * (inv + g) * dh, dh],
                     axis=-1) * np.exp(1j * ang)
        return np.real(np.sum(W[0], axis=0) * delta / float(n))

    return leg(1.0 + 0j), leg(complex(tau))


_PROBE_MEMO = {}


def _wall_probes_cached(key):
    """`spec_wall_probes` per (row, shape moduli); {} when it cannot run
    for this row, so the caller falls back to measuring the patch."""
    k = (key, _spec_state(key))
    if k not in _PROBE_MEMO:
        try:
            _PROBE_MEMO[k] = spec_wall_probes(key)
        except Exception:
            _PROBE_MEMO[k] = {}
    return _PROBE_MEMO[k]


def spec_declared_elements(key, P):
    """Exact symmetry elements for a spec that DECLARES them.

    `spec_generators` classifies boundary curves and fits each one.  That
    works where the patch is accurate and fails where it is not: two of
    S'-S"'s five curves miss planarity by 5.8e-3 and 2.6e-3, the miss
    sits at the branch point, and it scales with the Gauss-map exponent
    (r-1)/r across the family -- H'-T (1/2) 2.5e-5 and passes, H"-R (2/3)
    1.9e-3, S'-S" (3/4) 7.1e-3, T'-R' (5/6) 1.4e-2.  It also GROWS with
    resolution, because a finer grid samples nearer the singular corner.
    So the classifier is the messenger: raising its tolerance would admit
    the curves and their polluted fits together.

    Brakke does not classify anything.  Every `.fe` DECLARES its
    generators (`view_transform_generators`) and reads only their
    placement off the surface.  A spec does the same here, through
    either of two keys:

        exact_planes    {curve: normal}   reflection in a plane
        exact_axes      {curve: axis}     half-turn about a line

    The direction is exact; the placement is MEASURED as the median over
    the curve -- median rather than mean because the branch-point end is
    the part that is wrong.  A spec may go further and DECLARE the
    placement too, through `exact_offsets` ({curve: plane offset along
    the unit normal}).  F-RD needs that: its quadrature error displaces
    two whole boundary arcs off their true planes by O(1/n) -- a bulk
    shift the median faithfully reports -- so a measured offset would
    bend the assembled cell, while the true offsets are known exactly
    from the solved cubic geometry.

    Returns `{curve: (kind, direction, reference)}` where `reference` is
    the plane offset for a mirror and a point on the line for a
    half-turn, or None when the spec declares nothing.
    """
    sp = _SPECS[key]
    planes = sp.get('exact_planes') or {}
    axes = sp.get('exact_axes') or {}
    offs = sp.get('exact_offsets') or {}
    if not planes and not axes:
        return None
    curves = dict(spec_curves(key, P))
    probes = None
    out = {}
    for name, raw in planes.items():
        C = curves.get(name)
        if C is None or len(C) < 3:
            return None
        n = np.asarray(raw, dtype=float)
        n = n / np.linalg.norm(n)
        if name in offs:
            r = float(offs[name])
        else:
            # Undeclared placement: the arc's own wall probe, which is
            # converged, before the patch median, which is not.  On
            # the triangle-group rows the median of the split bottom
            # arc sits 3-5% short of the probe and creeps toward it
            # with resolution (T'-R' at tau 0.6: 0.403 at n = 24, 0.434
            # at 50, probe 0.456), so the cell it projected onto was
            # resolution-dependent and the tiler's lattice steps fell
            # off-axis at some n and not others.
            if probes is None:
                probes = _wall_probes_cached(key)
            p = probes.get(name, probes.get(name + '#0'))
            r = (float(np.asarray(p, dtype=float) @ n) if p is not None
                 else float(np.median(np.asarray(C, dtype=float) @ n)))
        out[name] = ('mirror', n, r)
    for name, raw in axes.items():
        C = curves.get(name)
        if C is None or len(C) < 3:
            return None
        v = np.asarray(raw, dtype=float)
        v = v / np.linalg.norm(v)
        # A point ON the axis: the median of the curve, with any
        # component along the axis left free (it does not move the line).
        out[name] = ('halfturn', v,
                     np.median(np.asarray(C, dtype=float), axis=0))
    return out


def spec_declared_planes(key, P):
    """Back-compatible view of `spec_declared_elements`: mirrors only."""
    el = spec_declared_elements(key, P)
    if el is None:
        return None
    return {k: (v, r) for k, (kind, v, r) in el.items() if kind == 'mirror'}


def _element_matrix(kind, vec, ref):
    if kind == 'mirror':
        return _mirror(vec, ref)
    return _halfturn(np.asarray(ref, dtype=float), vec)


def _project_onto_element(pts, kind, vec, ref):
    """Land points exactly on a plane, or exactly on a line."""
    pts = np.asarray(pts, dtype=float)
    if kind == 'mirror':
        return pts - ((pts @ vec) - ref)[:, None] * vec
    d = pts - np.asarray(ref, dtype=float)
    return np.asarray(ref, dtype=float) + (d @ vec)[:, None] * vec


# Which way each boundary curve of the grid faces, for the projection.
_CURVE_ROWS = {'x=0': ('i', 0), 'x=1': ('i', -1), 'y=1': ('j', -1)}


def _curve_indices(key, P):
    """Grid indices of each boundary curve `spec_curves` returns."""
    nu, nv = P.shape[0], P.shape[1]
    sp = _SPECS[key]
    idx = {'x=0': (np.zeros(nv, int), np.arange(nv)),
           'x=1': (np.full(nv, nu - 1), np.arange(nv)),
           'y=1': (np.arange(nu), np.full(nu, nv - 1))}
    splits = sp.get('splits', ())
    tsplits = sp.get('tsplits', ())
    col = 0 if sp.get('split_edge', 'y0') == 'y0' else nv - 1
    for nm in (_SPECS[key].get('vsplits') or ()):
        row = P[0, :] if nm == 'x=0' else P[-1, :]
        j = _kink_index(row)
        i0 = 0 if nm == 'x=0' else nu - 1
        if j is None or j < 3 or len(row) - j < 3:
            continue
        idx.pop(nm, None)
        idx[nm + '#0'] = (np.full(j + 1, i0), np.arange(j + 1))
        idx[nm + '#1'] = (np.full(nv - j, i0), np.arange(j, nv))
    if not splits:
        idx['y=0'] = (np.arange(nu), np.full(nu, col))
        if not tsplits:
            return idx
    xs = _spec_nodes(key, nu)[0]
    x1 = sp['xlim'][1]

    def _cut(cuts, fmt, jcol):
        lo = 0
        for k, c in enumerate(list(cuts) + [x1]):
            hi = int(np.argmin(np.abs(xs - c)))
            if hi - lo >= 3:
                idx[fmt % k] = (np.arange(lo, hi + 1),
                                np.full(hi + 1 - lo, jcol))
            lo = hi

    if splits:
        _cut(splits, 'y=0#%d', col)
    if tsplits:
        idx.pop('y=1', None)
        _cut(tsplits, 'y=1#%d', nv - 1)
    return idx


def spec_project_boundary(key, P, planes, iters=30):
    """Land each boundary curve exactly on its declared plane.

    This is the discrete form of Brakke's `frame`, which pins the
    conjugate's boundary edges to their constraint planes before showing
    any transforms.  It matters more than it looks: reflected copies of a
    boundary that is only ~1e-3 from its mirror do not weld, so the cell
    never closes.  Alternating projection converges the corner nodes,
    which belong to two planes at once, onto their intersection line.
    """
    P = np.asarray(P, dtype=float).copy()
    idx = _curve_indices(key, P)
    for _ in range(int(iters)):
        for name, (kind, vec, ref) in planes.items():
            ii = idx.get(name)
            if ii is None:
                continue
            a, b = ii
            P[a, b] = _project_onto_element(P[a, b], kind, vec, ref)
    return P


def _word_letters(key, planes):
    """The spec's word letters as 4x4 matrices.

    `letters` maps a letter to a curve name, or to `('derived', word)`
    for a mirror Brakke declares as a product of others -- S'-S"'s
    `d` is `a*b*a`, the image of one leg mirror in the diagonal, which he
    lists only because it shortens the word.
    """
    sp = _SPECS[key]
    lets = {}
    for ch, src in sp['letters'].items():
        if not isinstance(src, tuple):
            lets[ch] = _element_matrix(*planes[src])
    for ch, src in sp['letters'].items():
        if isinstance(src, tuple):
            M = np.eye(4)
            for d in src[1]:
                M = M @ lets[d]
            lets[ch] = M
    return lets


def spec_word_transforms(key, planes):
    """The transform set the spec's cell word generates."""
    lets = _word_letters(key, planes)
    return [(w, eval_transform_expr(lets, w))
            for w in _SPECS[key]['words']]


def spec_word_tile(key, P, word, counts):
    """A block of word-assembled cells, laid by the symmetry group.

    For the rows with no solved `cell_basis` -- the hexagonal and
    trigonal cells (H'-T, H"-R, T-R, CH), whose lattice is not
    axis-aligned -- the block comes from the group itself: the word's
    letters PLUS every other declared boundary element (the parallel
    mirror pair that makes the vertical period lives outside the word,
    which assembles a single cell), handed to the Evolver-cell tiler
    `plateau.fe_cell_tile_group`.  It finds the elements carrying the
    cell onto its neighbours, gates each by the weld, and places the
    fundamental patch under them, so every seam is a patch-against-patch
    contact that welds exactly.  Returns `(V, quads)` or None.
    """
    from . import plateau as _pl
    planes = spec_declared_elements(key, P)
    if planes is None:
        return None
    Pp = spec_project_boundary(key, P, planes)
    lets = _word_letters(key, planes)
    for i, el in enumerate(planes.values()):
        lets['_%d' % i] = _element_matrix(*el)
    V0 = Pp.reshape(-1, 3)
    Q0 = [tuple(int(i) for i in q)
          for q in _patch_quads(Pp.shape[0], Pp.shape[1])]
    for tol in (1e-5, 3e-5, 1e-4, 1e-6):
        got = _pl.fe_cell_tile_group(
            None, V0, Q0, counts,
            spec={'letters': lets, 'word': word, 'tol': tol})
        if got is not None:
            W, wf = got
            # mixed triangles and quads: the weld collapses corners
            return np.asarray(W, dtype=float), [tuple(f) for f in wf]
    return None


def eval_transform_expr(gens, word):
    """Evolver's `transform_expr`.

    Each letter g denotes the SET {I, g}, so scanning left to right the
    transform set doubles: S := S union S*g.  The result is every product
    of a SUBSEQUENCE of the word, deduplicated as group elements, which
    is what keeps it small -- `dcba` is 16, not 2^4 by accident but
    because the dedup happens to be trivial there, while `bcbcbc` is 12
    (the dihedral group D6) rather than 2^6 = 64.  Composition runs left
    to right, so the RIGHTMOST letter acts on points first.

    Confirmed against Evolver 2.70 on Brakke's own datafiles.
    """
    S = [np.eye(4)]
    seen = {tuple(np.round(S[0][:3, :].ravel(), 7) + 0.0)}
    for ch in word:
        G = gens[ch]
        for M in list(S):
            N = M @ G
            k = tuple(np.round(N[:3, :].ravel(), 7) + 0.0)
            if k not in seen:
                seen.add(k)
                S.append(N)
    return S


def spec_word_assemble(key, P):
    """Assemble the cell the spec's datafile names, or None.

    Returns `(V, quads, transform_count, word)`.  Weld tolerance runs
    down a LADDER and the first that verifies wins -- the same pattern
    `spec_reflect_tile` uses, and for the same reason: pass/fail is not
    monotone in the tolerance, because too loose merges vertices either
    side of a mirror and too tight leaves the graded grid's clustered
    nodes as separate copies.
    """
    sp = _SPECS[key]
    if not sp.get('words'):
        return None
    planes = spec_declared_elements(key, P)
    if planes is None:
        return None
    Pp = spec_project_boundary(key, P, planes)
    V0 = Pp.reshape(-1, 3)
    Q0 = _patch_quads(Pp.shape[0], Pp.shape[1])
    best = None
    for word, mats in spec_word_transforms(key, planes):
        Vs, Qs, base = [], [], 0
        for M in mats:
            Vs.append(_apply(M, V0))
            q = Q0 + base
            if np.linalg.det(M[:3, :3]) < 0.0:
                q = q[:, ::-1]
            Qs.append(q)
            base += len(V0)
        V = np.concatenate(Vs, 0)
        Q = np.concatenate(Qs, 0)
        span = float(np.max(V.max(0) - V.min(0))) or 1.0
        # The seam weld first: copies meet only along the patch border,
        # and the projected border arcs are exact images of each other,
        # so a distance weld of the border alone at 1e-7 of the span
        # joins every seam without touching the graded corners.  Kept
        # only when it is one clean sheet; otherwise the ladder below
        # runs exactly as before.
        border = np.zeros(Pp.shape[:2], dtype=bool)
        border[0, :] = border[-1, :] = True
        border[:, 0] = border[:, -1] = True
        Vw, Qw = _seam_weld(V, Q, np.tile(border.ravel(), len(mats)),
                            1e-7 * span)
        if _assembly_ok(Vw, Qw) and _clean_sheet(Vw, Qw):
            best = (Vw, np.asarray(Qw), len(mats), word)
            break
        # A spec whose declared weld is FINER than the ladder's first
        # rung gets it tried first.  rPD needs that: its graded rows
        # hug the walls so closely that 1e-5 stitches copies to their
        # mirror images one row in from the arc, while the projected
        # seams themselves merge at any tolerance.  Rows with weld
        # at or above 1e-5 (H'-T's 3e-5) keep the ladder exactly as
        # it was, so nothing already shipped moves.
        ladder = (1e-5, 3e-5, 1e-4, 3e-4, 1e-6)
        if _weld_tol(key) < 1e-5:
            ladder = (_weld_tol(key),) + ladder
        for tol in ladder:
            Vw, Qw = _weld(V, Q, tol * span)
            Qw = np.asarray(Qw)
            if _assembly_ok(Vw, Qw):
                best = (Vw, Qw, len(mats), word)
                break
        if best is not None:
            break
    return best


def spec_generators(key, P, tol=1e-3):
    """Schwarz generators for a spec patch.

    A spec may DECLARE which curve is which element (and which to leave
    out); otherwise each is classified, as it is for H.
    """
    sp = _SPECS[key]
    step = sp.get('snap_deg', 30.0)
    curves = dict(spec_curves(key, P))
    want = sp.get('elements')
    if want is None:
        want = [(nm, None) for nm in curves]
    gens, kinds = [], []
    for name, forced in want:
        C = curves.get(name)
        if C is None or len(C) < 3:
            continue
        straight, planar, nrm, cen = _classify(C)
        kind = forced
        if kind is None:
            kind = ('halfturn' if straight < tol
                    else 'mirror' if planar < tol else None)
        if kind == 'halfturn':
            v = _snap_axis(np.linalg.svd(C - C.mean(0),
                                         full_matrices=False)[2][0], step)
            gens.append(_halfturn(C.mean(0), v))
            kinds.append((name, 'halfturn', straight))
        elif kind == 'mirror':
            n = _snap_axis(nrm, step)
            gens.append(_mirror(n, float(np.dot(cen, n))))
            kinds.append((name, 'mirror', planar))
        else:
            kinds.append((name, 'neither', min(straight, planar)))
    return gens, kinds


# Weber's solved period problem for the genus-4 surface: tau -> (rho, a).
# The pair has to satisfy two period conditions simultaneously and is
# found by a root solve; these are his converged values.
_CLP_HANDLE_SOLVED = {
    4.0: (0.999999999086189, 0.24999702350529662),      # near singly Scherk
    2.0: (0.9999982556507706, 0.24840528944694143),
    1.5: (0.9999597719688196, 0.2423350072589261),
    1.0: (0.9991279448306104, 0.21380383880954626),
    0.5: (0.9922207028102443, 0.11670790344759747),
    0.25: (0.9920496300782162, 0.0543101456973969),
    0.2: (0.992994526285588, 0.042770615365203),        # near doubly Scherk
}


def clp_handle_params(tau_im):
    """Set the genus-4 row to the solved (rho, a) nearest `tau_im`.

    The period problem is not re-solved here.  Interpolating between
    Weber's converged pairs would give a surface that fails to close,
    so the nearest tabulated tau is used and returned, and the caller
    can say which one it got.
    """
    key = min(_CLP_HANDLE_SOLVED, key=lambda k: abs(k - float(tau_im)))
    rho, a = _CLP_HANDLE_SOLVED[key]
    sp = _SPECS['CLP_HANDLE']
    sp['tau'] = complex(0.0, key)
    sp['a'] = a
    sp['rho'] = rho
    sp['splits'] = (a,)
    sp['const'] = complex(np.log(complex(rho)) + 3j * np.pi / 4.0)
    return key, rho, a


def _sing_power(c):
    """Substitution power for an integrand that behaves like s^(-|c|).

    The substitution s = u^m turns s^(-|c|) ds = m u^(m - 1 - m|c|) du,
    which is bounded as soon as m >= 1/(1 - |c|).  So one line covers
    every exponent the family uses: 1/2 wants m = 2, 2/3 wants m = 3,
    1/3 wants m = 2 (1.5 rounded up).  |c| >= 1 would not be integrable
    at all and no substitution would save it; those return 0 and the
    caller leaves the axis uniform rather than pretending.
    """
    c = abs(float(c))
    if c < 1e-12:
        return 1                                # not singular
    if c >= 1.0 - 1e-12:
        return 0                                # not integrable
    return max(2, int(math.ceil(1.0 / (1.0 - c) - 1e-12)))


def spec_singularities(key):
    """Every point of the domain rectangle where the integrand blows up,
    as {(x, y): exponent}.

    This used to be hand-declared, one `splits` tuple per surface along
    one edge, and that is why three of the four rows in `_SPECS` could
    not be shipped: they have singular points at several places at once
    and in BOTH variables, which no single tuple could express.

    They are found rather than declared.  g = exp(sum c_k log theta11(z
    - shift_k)), and theta11 has a simple zero at every point of the
    lattice {m + n tau}, so g behaves like s^(sum c) in the distance s
    to each translate shift_k + m + n tau.  W carries both g and 1/g, so
    the integrand goes like s^(-|sum c|) there whichever way the sign
    falls.  Exponents at a shared point ADD, and a point where they
    cancel is not singular at all -- which is why they are accumulated
    before being turned into a power.
    """
    sp = _SPECS[key]
    tau, a = sp['tau'], sp['a']
    x0, x1 = sp['xlim']
    y0, y1 = sp['ylim'](tau)
    ty = float(np.imag(tau))
    pad = 1e-9
    # g and dh are accumulated SEPARATELY.  With g ~ s^p and dh ~ s^d at
    # a point, the three integrand components go like s^(p+d), s^(d-p)
    # and s^d, so the worst power is d - |p| and the point is singular
    # exactly when that is negative.  With no dh_terms, d = 0 and this
    # reduces to -|p|, which is what the old single-accumulator code
    # computed -- so every existing row grades identically.
    acc = {}
    accd = {}
    for shift, c in sp['terms'](a, tau):
        sx, sy = float(np.real(shift)), float(np.imag(shift))
        # every lattice translate that can land in the rectangle
        for n in range(int(math.floor((y0 - sy) / ty)) - 1,
                       int(math.ceil((y1 - sy) / ty)) + 2):
            py = sy + n * ty
            if not (y0 - pad <= py <= y1 + pad):
                continue
            for m in range(int(math.floor(x0 - sx - n * float(np.real(tau))))
                           - 1,
                           int(math.ceil(x1 - sx - n * float(np.real(tau))))
                           + 2):
                px = sx + m + n * float(np.real(tau))
                if not (x0 - pad <= px <= x1 + pad):
                    continue
                k = (round(px, 12), round(py, 12))
                acc[k] = acc.get(k, 0.0) + float(c)
    for shift, c in (sp['dh_terms'](a, tau) if 'dh_terms' in sp else ()):
        sx, sy = float(np.real(shift)), float(np.imag(shift))
        for n in range(int(math.floor((y0 - sy) / ty)) - 1,
                       int(math.ceil((y1 - sy) / ty)) + 2):
            py = sy + n * ty
            if not (y0 - pad <= py <= y1 + pad):
                continue
            for m in range(int(math.floor(x0 - sx - n * float(np.real(tau))))
                           - 1,
                           int(math.ceil(x1 - sx - n * float(np.real(tau))))
                           + 2):
                px = sx + m + n * float(np.real(tau))
                if not (x0 - pad <= px <= x1 + pad):
                    continue
                k = (round(px, 12), round(py, 12))
                accd[k] = accd.get(k, 0.0) + float(c)
    out = {}
    for k in set(acc) | set(accd):
        eff = accd.get(k, 0.0) - abs(acc.get(k, 0.0))
        if eff < -1e-12:
            out[k] = eff
    return out


def _graded_axis(lo, hi, sing, n, tiny=1e-6):
    """Nodes and dt/du weights on [lo, hi], graded into each singular
    coordinate in `sing` ({coordinate: exponent}).

    Returns (t, w) with t ascending.  The quadrature must then run in
    the substituted variable u -- putting these nodes into a rule over t
    buys nothing, which is the mistake that cost an earlier debugging
    pass on the hexagonal patch.

    Three cases per segment, and the third is the one the old
    single-split code could not express:

      neither end singular   a uniform grid
      one end singular       graded into that end
      BOTH ends singular     split at the midpoint and grade each half
                             into its own end

    Segments with a singular point at each end are the norm for these
    surfaces -- CLP with a handle has its whole left edge between two of
    them -- and grading such a segment into only one end leaves the
    other sampled at its worst.
    """
    lo, hi = float(lo), float(hi)
    cuts = sorted({lo, hi} | {float(p) for p in sing
                              if lo + 1e-12 < float(p) < hi - 1e-12})
    pieces = []
    for i in range(len(cuts) - 1):
        A, B = cuts[i], cuts[i + 1]
        mA = _sing_power(sing.get(_near(A, sing), 0.0))
        mB = _sing_power(sing.get(_near(B, sing), 0.0))
        if mA > 1 and mB > 1:
            mid = 0.5 * (A + B)
            pieces.append((A, mid, mA, 'lo'))
            pieces.append((mid, B, mB, 'hi'))
        elif mA > 1:
            pieces.append((A, B, mA, 'lo'))
        elif mB > 1:
            pieces.append((A, B, mB, 'hi'))
        else:
            pieces.append((A, B, 1, None))

    seg = int(max(4, round(n / max(1, len(pieces)))))
    ts, ws, dus = [], [], []
    for A, B, m, side in pieces:
        h = abs(B - A)
        if m <= 1 or h < 1e-15:
            t = np.linspace(A, B, seg)
            w = np.ones_like(t)
            du = h / max(seg - 1, 1)
        else:
            r = h ** (1.0 / m)
            if side == 'hi':                    # grade into B
                u = np.linspace(r, 0.0, seg)
                u[-1] = r * tiny
                t, w = B - u ** m, m * u ** (m - 1)
            else:                               # grade into A
                u = np.linspace(0.0, r, seg)
                u[0] = r * tiny
                t, w = A + u ** m, m * u ** (m - 1)
            du = r / max(seg - 1, 1)
        order = np.argsort(t)
        ts.append(t[order])
        ws.append(np.abs(w[order]))
        dus.append(du)
    t = np.concatenate(ts)
    w = np.concatenate(ws)
    keep = np.concatenate([[True], np.diff(t) > 1e-14])
    # Where each surviving piece starts and how long it is, so the
    # caller can integrate it in ITS OWN u with that piece's uniform
    # step.  See `_piece_integral` for why that beats one global rule.
    starts = np.cumsum([0] + [len(a) for a in ts])[:-1]
    idx = np.cumsum(keep) - 1
    spans = []
    for p, s in enumerate(starts):
        e = s + len(ts[p])
        sub = keep[s:e]
        if not sub.any():
            continue
        spans.append((int(idx[s + int(np.argmax(sub))]),
                      int(sub.sum()), float(dus[p])))
    return t[keep], w[keep], spans


def _axis_integral(V, t, w, scale=1.0):
    """Cumulative trapezoid of W along axis 0 in the GRADED variable.

    `V` is W already multiplied by the dt/du weights, so the rule is
    taken against a uniform du -- recovered here as the node spacing
    over the average weight.  When the axis is not graded (every weight
    1) this is exactly the plain trapezoid in t.

    A piecewise version of this was tried and reverted, on the theory
    that mixing two substitutions across a piece junction costs an
    order.  It does not pay: integrating each graded piece separately in
    its own u left rPD's right-edge residual NON-MONOTONE in the grid
    (4.2e-3 at n = 60, 2.0e-2 at 100, 1.3e-1 at 160), where this rule
    has it falling steadily (5.0e-2, 3.5e-2, 2.2e-2, 1.5e-2, 1.1e-2 up
    to n = 340).  A rule that gets worse as the grid refines is worse
    than a slow one, whatever its order is on paper.
    """
    sh = (slice(None),) + (None,) * (V.ndim - 1)
    du = np.diff(t) / np.maximum(0.5 * (w[:-1] + w[1:]), 1e-300)
    return np.cumsum(0.5 * (V[:-1] + V[1:]) * (du[sh] * scale), axis=0)


def _near(v, keys, tol=1e-9):
    """The key of `keys` closest to `v`, or `v` itself if none is."""
    best, bd = v, tol
    for k in keys:
        d = abs(float(k) - float(v))
        if d <= bd:
            best, bd = k, d
    return best


def _spec_axes(key, nu, nv):
    """The graded (x nodes, x weights, y nodes, y weights) for a patch.

    Both axes are graded toward every singular coordinate.  The y axis
    matters for two separate reasons, and only the first is obvious:
    the left edge is the column actually integrated in y, so a singular
    point on it must be graded into or that one integral is wrong; but
    the y grid is SHARED by every row, so pulling samples toward a
    singular height also thins the rows that pass close to a singularity
    sitting anywhere else on that height.  rPD is the case that shows
    it -- its right edge classified as no symmetry element at all
    (residual 5e-2, falling only like 1/n) purely because the rows near
    its top corner were sampled too coarsely to integrate accurately.
    """
    sp = _SPECS[key]
    x0, x1 = sp['xlim']
    y0, y1 = sp['ylim'](sp['tau'])
    sing = spec_singularities(key)

    xsing = {}
    for (px, _py), c in sing.items():
        xsing[px] = max(xsing.get(px, 0.0), abs(c))
    # a spec may also FORCE a cut that is not singular, so that a
    # boundary curve splits exactly on a node (CLP's y = 0 edge is two
    # different symmetry elements either side of x = a)
    for c in tuple(sp.get('splits', ())) + tuple(sp.get('tsplits', ())):
        xsing.setdefault(round(float(c), 12), 0.0)

    ysing = {}
    for (_px, py), c in sing.items():
        ysing[py] = max(ysing.get(py, 0.0), abs(c))

    xs, wx, xspan = _graded_axis(x0, x1, xsing, nu)
    ys, wy, yspan = _graded_axis(y0, y1, ysing, nv)
    return xs, wx, xspan, ys, wy, yspan


# The x axes actually USED to build each patch, keyed by spec state and
# node count.  `spec_curves` and `_curve_indices` receive only the
# point grid P, so they used to RE-DERIVE the axis from P.shape[0] --
# but the graded allocator does not return exactly the node count it is
# asked for, so a patch built at nu = 60 has 59 rows, and re-gradings
# at 59 lands on a DIFFERENT grid (F-RD: 51 nodes, 0.11 max
# displacement).  Every split index found against that wrong axis was
# wrong: F-RD's bottom edge lost its last eight rows to no curve at
# all, which left them unprojected and opened slit-shaped seams in the
# assembled cell, and S'-S'' and R-II mis-cut their edges at the
# default resolution 30.  Recording the real axis closes the loop.
_AXES_SEEN = {}


def _record_axes(key, xs, wx):
    _AXES_SEEN.setdefault((key, _spec_state(key)), {})[len(xs)] = (xs, wx)


def _spec_nodes(key, nu):
    """The x nodes and their dx/du weights for a spec patch.

    Prefers the axis a patch of this length was actually BUILT with
    (see `_AXES_SEEN` above); re-grading is only a fallback for the
    cold-cache case, where the old behaviour is the best available.
    """
    rec = _AXES_SEEN.get((key, _spec_state(key)), {}).get(int(nu))
    if rec is not None:
        return rec
    xs, wx, _xspan, _ys, _wy, _yspan = _spec_axes(key, nu, 8)
    return xs, wx


def clp_params(tau_im=2.0, a=0.15):
    """Override CLP's two shape parameters.

    CLP is a two-parameter family -- Weber's notebook is called
    CLP-generic for that reason -- and he publishes renders at
    (tau, a) = (0.4, 0.15), (2.0, 0.15) and (1.0, 0.25).  The last is
    the square case, where the four branch values sit at the vertices of
    a regular octagon and the surface is self-conjugate.  Scale is a
    third parameter and is handled by the caller, not here.
    """
    sp = _SPECS['CLP']
    sp['tau'] = complex(0.0, float(tau_im))
    sp['a'] = float(a)
    sp['splits'] = (float(a),)
    return sp


def _spec_patch(key, nu, nv, theta=None, eps=1e-7):
    """Fundamental patch for one of the theta-family surfaces.

    The branch points all sit on the y = 0 edge of the domain -- they
    are the lattice zeros of the theta factors -- so the grid starts a
    hair above it, exactly as Weber's notebooks do.  That keeps every
    integrand finite without needing a substitution per surface; the
    price is that the patch boundary approximates y = 0 rather than
    reaching it, and the error is O(sqrt(eps)) for a square-root
    factor, which at 1e-7 is well under the tolerance the reflection
    generators are classified with.
    """
    sp = _SPECS[key]
    tau, a = sp['tau'], sp['a']
    x0, x1 = sp['xlim']
    y0, y1 = sp['ylim'](tau)
    ang = sp['theta'] if theta is None else float(theta)

    # Break the x grid at every point the spec says the boundary
    # splits, so the split lands exactly on a node.  Weber does the same
    # thing -- his XR is the union of ranges over Sort[{0, a, .5}] --
    # and it is not cosmetic: the sub-curves either side of a split are
    # different symmetry elements, and a node has to separate them.
    xs, wts, xspan, ys, wys, yspan = _spec_axes(key, nu, nv)
    _record_axes(key, xs, wts)

    # BOTH ends of the y range are held off the edge, not just the
    # bottom.  The theta factors vanish on the lattice, and for the
    # Lidinoid and rPD the domain reaches a second row of lattice points
    # at the top -- offsetting only the bottom left those on the
    # boundary, and the patch diameter then grew without limit as the
    # grid refined instead of converging.  The grading already stops a
    # hair short of any singular end; this pushes the plain ends off
    # too, so no surface can put a sample exactly on a lattice zero.
    ys = np.clip(ys, y0 + eps, y1 - eps)
    Z = xs[:, None] + 1j * ys[None, :]

    q = np.exp(1j * np.pi * tau)
    L = np.full(Z.shape, sp['const'], dtype=complex)
    for shift, c in sp['terms'](a, tau):
        L = L + c * _log_theta(Z - shift, q)
    g = np.exp(L)
    inv = 1.0 / g
    # dh defaults to dz, which is what every row above uses.  A row may
    # instead give `dh_terms`, a second theta product -- Hackman's height
    # differential is sigma(z-k/2) sigma(z+k/2) / sigma(z)^2, and the
    # Weierstrass sigma quotient IS a theta quotient here because the
    # eta-exponentials cancel identically:
    #     sigma(z-a) sigma(z+a) / sigma(z)^2
    #       = const * theta11(z-a) theta11(z+a) / theta11(z)^2,
    # the constant coming out of exp(eta1 * 2a^2 / (2 omega1)), which is
    # independent of z and so folds into the Bonnet phase.
    dh = np.ones_like(g)
    if 'dh_terms' in sp:
        Ld = np.zeros(Z.shape, dtype=complex)
        for shift, c in sp['dh_terms'](a, tau):
            Ld = Ld + c * _log_theta(Z - shift, q)
        dh = np.exp(Ld)
    W = np.stack([0.5 * (inv - g) * dh, 0.5j * (inv + g) * dh,
                  dh], axis=-1) * np.exp(1j * ang)

    F = np.zeros((len(xs), len(ys), 3), dtype=complex)
    # The left-edge column integrates up in y (dz = i dy), then every
    # row integrates outward in x from it.  Both run piecewise in the
    # graded variable -- see `_piece_integral`.
    F[0, 1:] = _axis_integral(W[0] * wys[:, None], ys, wys, scale=1j)
    V = W * wts[:, None, None]
    F[1:] = F[0][None, :, :] + _axis_integral(V, xs, wts)
    return np.real(F)


def clp_assembly(P):
    """The copy set for CLP, following Weber's chain literally.

    Group closure plus reduction modulo a lattice is the wrong tool for
    this one, and the notebook says why:

        fr1  = fr0 u reflect(fr0, plane of the top edge)
        fr2  = fr1 u rotate(fr1, line fc(0)-fc(a))
        fr3  = fr2 u rotate(fr2, line fc(.5)-fc(a))
        fr3b =      rotate(fr3, line fc(0)-fc(i y1))
        fr4  = fr3 u fr3b
        fr5  = fr4 u translate(fr3,  2(1,-1,0)*trans)
                   u translate(fr3b, 2(1, 1,0)*trans)
        fr6  = fr5 u translate(fr5, (0,0,2 y1))

    The step that breaks the generic scheme is fr5: it translates the
    two HALVES by different vectors.  That is not a lattice acting on
    the cell, so reducing copies modulo any lattice identifies copies
    that are not equivalent -- which is what left flat plate where the
    surface should saddle, and made the over-shared edge count wander
    with resolution.

    Every element is measured off the patch, so nothing here depends on
    Weber's choice of origin: the mirror is the plane of the top edge,
    each axis is the chord between two boundary corners, and `trans` is
    the image of z = .5 relative to the image of z = 0.
    """
    def m(*mats):
        out = np.eye(4)
        for M in mats:
            out = M @ out
        return out

    top = P[:, -1]
    _, _, nrm, cen = _classify(top)
    refl = _mirror(_snap_axis(nrm, 45.0), float(np.dot(cen, nrm)))

    bl, br = P[0, 0], P[-1, 0]                   # images of z = 0, z = .5
    xs = _spec_nodes('CLP', P.shape[0])[0]
    ia = int(np.argmin(np.abs(xs - _SPECS['CLP']['a'])))
    ba = P[ia, 0]                                # image of z = a
    tl = P[0, -1]                                # image of z = i y1

    rot1 = _halfturn(bl, _snap_axis(ba - bl, 45.0))
    rot2 = _halfturn(br, _snap_axis(ba - br, 45.0))
    rot3 = _halfturn(bl, _snap_axis(tl - bl, 45.0))

    trans = br - bl
    zext = float(P[..., 2].max() - P[..., 2].min())
    t1 = np.eye(4); t1[:3, 3] = [2.0 * trans[0], -2.0 * trans[1], 0.0]
    t2 = np.eye(4); t2[:3, 3] = [2.0 * trans[0], 2.0 * trans[1], 0.0]
    # 2 * zext, not 4.  The z period was measured off the assembled
    # unit -- translate it and count coinciding vertices -- and peaks at
    # HALF the unit's own height, not at its full height.
    t3 = np.eye(4); t3[:3, 3] = [0.0, 0.0, 2.0 * zext]

    s1 = [np.eye(4)]
    s1 = s1 + [m(x, refl) for x in s1]
    s2 = s1 + [m(x, rot1) for x in s1]
    s3 = s2 + [m(x, rot2) for x in s2]
    s3b = [m(x, rot3) for x in s3]
    s4 = s3 + s3b
    s5 = s4 + [m(x, t1) for x in s3] + [m(x, t2) for x in s3b]
    s6 = s5 + [m(x, t3) for x in s5]
    # the block repeats on these three vectors
    B = np.array([[4.0 * trans[0], 0.0, 0.0],
                  [0.0, 4.0 * trans[1], 0.0],
                  [0.0, 0.0, 8.0 * zext]])
    # Weber exports exactly these three stages (his FR0a / FR0b / FR0c),
    # and they are the useful ones to look at: the piece the mathematics
    # produces, the smallest assembly that reads as the surface, and the
    # block that shows it repeating.
    return {'PATCH': ([np.eye(4)], B),
            'UNIT': (s4, B),
            'BLOCK': (s6, B)}


# Only the two that are VERIFIED CONNECTED.  A triply periodic minimal
# surface is connected, so a build that falls into pieces is wrong
# however plausible it looks, and three of the five did:
#
#   PATCH            1 component   ok
#   UNIT             1 component   ok  (and matches Weber's render)
#   BLOCK            2 components  WRONG
#   CONJUGATE        2 components  WRONG
#   CONJUGATE_BLOCK  3 components  WRONG
#
# The cause is measured, not guessed.  Translate the assembled unit and
# count vertices that coincide with the original: z peaks sharply (673
# hits at half the unit's height, 606 at a quarter), but NO in-plane
# translation scores more than 14 out of 24455.  There is no pure
# translation carrying the unit onto itself sideways -- which fits what
# the notebook does, since its fr5 translates the two HALVES by
# different vectors rather than the assembly by one.  So the in-plane
# repetition is a screw or glide, and treating it as a translation
# leaves the copies not touching.
CLP_ARRANGEMENTS = ('PATCH', 'UNIT', 'CONJ_PATCH', 'CONJUGATE',
                    'CONJUGATE_BLOCK')


# --------------------------------------------------------------------
# The Lidinoid cell -- closed by rotoreflection and translation,
# because reflection cannot reach it
# --------------------------------------------------------------------
# At the Lidinoid's associate angle no boundary curve of the patch is a
# straight line or a planar geodesic (the VMM page: the gyroid and the
# Lidinoid are the only known embedded TPMS not cut by symmetry lines
# or planar curves into simple pieces), so the reflection machinery of
# `_assemble` and the wall/word route both have nothing to work with.
# Weber's `Lidinoid.nb` closes the cell anyway, from the symmetries the
# theta-quotient structure forces regardless of the angle:
#
#   * z -> z + 1 acts on the immersion as a PURE TRANSLATION T1
#     (the theta ratio is invariant), verified here as
#     f(1 + iy) - f(iy) - T1 ~ 7e-9 across the patch height;
#   * z -> z + tau acts as a 120-degree screw rotation (the 2/3 power
#     of the theta ratio picks up a cube root of unity), verified by
#     an affine fit with spread 7e-10 -- its cube is the pure vertical
#     translation (0, 0, c);
#   * the notebook's assembly element is the order-6 ROTOREFLECTION
#     S6 = RotZ(60 deg) o MirrorZ about the vertical axis through
#     p = f(1/2): S6 . f(u) = f(1 - u) on the bottom edge, verified
#     to 9e-9.  Its powers give the 3-fold axis (S6^2) and the point
#     inversion (S6^3), which is why the Lidinoid, unlike the gyroid,
#     is not chiral.
#
# Six copies of the full-torus patch under the S6 powers close Weber's
# fr3 unit, whose seams are the two halves of the bottom edge: copy
# k+1's node at parameter u pairs with copy k's node at 1 - u, an EXACT
# index correspondence because the graded x axis is symmetric under
# x -> 1 - x.  The seams are therefore merged BY INDEX, not by distance
# -- both rows sit ~eps^(1/3) off the true seam curve on opposite
# sides, so no honest weld tolerance can stitch them (and a dishonest
# one collapses the graded rows first; see the spec's weld note).
#
# The unit repeats on Weber's own three vectors v1 = f(1 + tau),
# v2 = (2 p_x, 0, 0), v3 = (p_x, p_y, 4 p_z).  The PRIMITIVE lattice is
# finer: T1 itself is a period the 6-copy unit does not contain, and
# reducing <T1, S6 T1 S6^-1, S6^2 T1 S6^-2> gives an R-centred
# hexagonal lattice with a = 1.71005, c = 1.30523 (c/a = 0.76327,
# rhombohedral angle 104.84 degrees); the 6-copy unit is exactly TWO
# primitive cells (det [v1 v2 v3] = 2 x the primitive volume), and the
# primitive cell carries 3 torus patches: chi = 3*0 - 2*(3-1) = -4 by
# Riemann-Hurwitz across the branched 2/3-power cover, genus 3.
#
# The closure identity that pins the family member: |f(1+tau)| must
# equal |2 f(1/2)_x| with a 60-degree angle between them and no
# vertical component.  Measured at Weyhaupt's angle 64.2098 deg the
# residual is 9.6e-7 (relative), and it grows LINEARLY away from it --
# 5e-3 at +-0.2 deg -- so the identity is the period condition itself,
# sharp in the angle, not a family-wide tautology (the S6 seam identity
# IS family-wide, 8e-9 at every angle tried, so it verifies the
# construction rather than the member).
#
# Independent external check, measured once (2026-09): against the
# shipped NODAL Lidinoid level set (tpms._f_lidinoid, the Fisher et al.
# catalogue form), the exact cell agrees in shape to a median 2.4% of
# the nodal cubic cell after the lattice-matching affine -- but the
# lattices genuinely differ: the nodal ansatz forces the BCC metric
# (rhombohedral angle 109.47 deg, hex c/a = 0.6124), a 20% uniaxial
# strain away from the exact surface's measured 104.84 deg / 0.76327.
# The exact row is the trustworthy metric; the nodal row is a cubic-box
# approximation with a distorted cell, which is worth knowing before
# using it for anything where the lattice matters.
#
# References:
# - S. Lidin, S. Larsson, "Bonnet transformation of infinite periodic
#   minimal surfaces with hexagonal symmetry", J. Chem. Soc. Faraday
#   Trans. 86 (1990) 769-775 -- the L surface.
# - A. G. Weyhaupt, "Deformations of the gyroid and Lidinoid minimal
#   surfaces", Pacific J. Math. 235 (2008) 137-171 -- the associate
#   angle 64.2098 degrees and the rH family.
# - M. Weber, "Lidinoid", minimalsurfaces.blog repository (mirror
#   ch274), and `Lidinoid.nb` -- the assembly chain followed here.

def _lid_W(z, sp, q):
    """The Weierstrass integrand row (om1, om2, om3) at the spec's own
    associate angle, on a continuous log branch along the given
    points (callers keep paths short and singularity-free except at
    declared endpoints)."""
    z = np.asarray(z, dtype=complex)
    L = np.full(z.shape, sp['const'], dtype=complex)
    for shift, c in sp['terms'](sp['a'], sp['tau']):
        L = L + c * np.log(_theta11(z - shift, q))
    g = np.exp(L)
    inv = 1.0 / g
    return np.stack([0.5 * (inv - g), 0.5j * (inv + g),
                     np.ones_like(g)], axis=-1) * np.exp(1j * sp['theta'])


def _lid_seg(sp, q, z0, z1, sing_end=None, n=4000, m=3):
    """Integral of the Weierstrass forms along the straight segment
    z0 -> z1.  `sing_end` names which end (if either) is a lattice zero
    of a theta factor; the t = u^m substitution there makes the
    s^(-2/3) integrand regular in u, so the endpoint is reached exactly
    rather than clipped -- this is what lets the anchors below be
    measured to ~1e-8 where the eps-clipped patch grid stops at
    O(eps^(1/3))."""
    if sing_end is None:
        t = (np.arange(n) + 0.5) / n
        zz = z0 + (z1 - z0) * t
        w = np.full(n, 1.0 / n)
    else:
        u = (np.arange(n) + 0.5) / n
        s = u ** m
        w = m * u ** (m - 1) / n
        if sing_end == 'z0':
            zz = z0 + (z1 - z0) * s
        else:
            zz = z1 + (z0 - z1) * s[::-1]
            w = w[::-1]
    return np.sum(_lid_W(zz, sp, q) * (w[:, None] * (z1 - z0)), axis=0)


_LID_FRAME = {}


def lidinoid_frame():
    """The measured anchors of the Lidinoid assembly, in the frame
    f(0) = 0: (p, v1, T1, delta) with p = f(1/2), v1 = f(1 + tau),
    T1 = f(1), and delta = f(i * 1e-7) -- the position of the eps-
    clipped patch's own origin, so patch coordinates + delta are frame
    coordinates.  All four are 1D path integrals routed through the
    domain interior at half height, graded into their singular
    endpoints."""
    key = _spec_state('LIDINOID')
    if key in _LID_FRAME:
        return _LID_FRAME[key]
    sp = _SPECS['LIDINOID']
    tau = sp['tau']
    ty = float(np.imag(tau))
    q = np.exp(1j * np.pi * tau)
    ym = 0.5 * ty
    i0 = _lid_seg(sp, q, 0.0, 1j * ym, 'z0')
    ih = _lid_seg(sp, q, 1j * ym, 0.5 + 1j * ym)
    i05 = _lid_seg(sp, q, 0.5 + 1j * ym, 0.5, 'z1')
    ir = _lid_seg(sp, q, 0.5 + 1j * ym, 1.0 + 1j * ym)
    i1 = _lid_seg(sp, q, 1.0 + 1j * ym, 1.0, 'z1')
    i1t = _lid_seg(sp, q, 1.0 + 1j * ym, 1.0 + 1j * ty, 'z1')
    p = np.real(i0 + ih + i05)
    v1 = np.real(i0 + ih + ir + i1t)
    v1[2] = 0.0                     # measured ~7e-9; exact by symmetry
    T1 = np.real(i0 + ih + ir + i1)
    delta = np.real(_lid_seg(sp, q, 0.0, 1j * 1e-7, 'z0'))
    out = (p, v1, T1, delta)
    _LID_FRAME[key] = out
    return out


def lidinoid_assembly(P):
    """Weber's fr3 unit for the Lidinoid: the six S6-power copies of the
    full-torus patch, their bottom-edge seams merged BY INDEX (copy k+1
    node u <-> copy k node 1-u; the graded x grid is symmetric under
    x -> 1-x, so the correspondence is exact), welded at the spec's own
    1e-7 tolerance.  Returns (V, quads, B) with B = [v1, v2, v3],
    Weber's own translation vectors for the unit -- note the unit is
    TWO primitive cells; see the block comment above.  Returns None if
    the x grid is not the symmetric one the pairing requires."""
    nx, ny = P.shape[0], P.shape[1]
    xs, _wx = _spec_nodes('LIDINOID', nx)
    if len(xs) != nx or np.max(np.abs(xs[::-1] - (1.0 - xs))) > 1e-9:
        return None
    p, v1, _T1, delta = lidinoid_frame()
    v2 = np.array([2.0 * p[0], 0.0, 0.0])
    v3 = np.array([p[0], p[1], 4.0 * p[2]])
    B = np.array([v1, v2, v3])

    c60, s60 = 0.5, 0.5 * SQRT3
    R60 = np.array([[c60, -s60, 0.0], [s60, c60, 0.0], [0.0, 0.0, 1.0]])
    M = R60 @ np.diag([1.0, 1.0, -1.0])        # S6 linear part
    S6 = np.eye(4)
    S6[:3, :3] = M
    S6[:3, 3] = p - M @ p
    ops = [np.eye(4)]
    for _k in range(5):
        ops.append(S6 @ ops[-1])

    V0 = P.reshape(-1, 3) + delta
    Q0 = _patch_quads(nx, ny)
    Vs, Qs = [], []
    for m, H in enumerate(ops):
        Vs.append(V0 @ H[:3, :3].T + H[:3, 3])
        qq = Q0 + m * len(V0)
        if np.linalg.det(H[:3, :3]) < 0.0:
            qq = qq[:, ::-1]
        Qs.append(qq)
    V = np.concatenate(Vs, axis=0)
    Q = np.concatenate(Qs, axis=0)

    # the seams, by index: union-find, merged position = average
    parent = np.arange(len(V))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    NV = len(V0)
    for m in range(6):
        mm = (m + 1) % 6
        for i in range(nx):
            if xs[i] >= 0.5 - 1e-13:
                a = find(mm * NV + i * ny)
                b = find(m * NV + (nx - 1 - i) * ny)
                if a != b:
                    parent[a] = b
    roots = np.array([find(i) for i in range(len(V))])
    uniq, inv = np.unique(roots, return_inverse=True)
    sums = np.zeros((len(uniq), 3))
    cnt = np.zeros(len(uniq))
    np.add.at(sums, inv, V)
    np.add.at(cnt, inv, 1.0)
    V = sums / cnt[:, None]
    Q = inv[Q]
    span = float(np.max(np.linalg.norm(B, axis=1)))
    V, Q = _weld(V, Q, _weld_tol('LIDINOID') * span)
    Q = _drop_degenerate(V, np.asarray(Q))
    return V, Q, B


def _clp_far_point(nu, nv, x_at, y_to, theta=0.0):
    """Evaluate the Weierstrass integral at a point ABOVE the patch.

    Weber's conjugate assembly needs f(a + tau/2), whose imaginary part
    is twice the patch's own height, so the value does not exist on the
    patch grid.  It is obtained by integrating over a taller rectangle
    that starts from the same corner, which puts it in the same frame as
    the patch rather than in one of its own.
    """
    sp = _SPECS['CLP']
    keep = sp['ylim']
    sp['ylim'] = lambda t, _y=y_to: (0.0, _y)
    try:
        P = _spec_patch('CLP', nu, nv, theta=theta)
    finally:
        sp['ylim'] = keep
    xs = _spec_nodes('CLP', nu)[0]
    return P[int(np.argmin(np.abs(xs - x_at))), -1]


def clp_conjugate(nu, nv, maxlen=6):
    """The CONJUGATE CLP surface: patch, generators and assembly.

    Weber shows this beside the original on every parameter set, and it
    is a genuinely different surface rather than a rotation of the same
    one -- the page calls it "an array of singly periodic Scherk
    surfaces", which is what it looks like, against the original's
    crossed sheets.  Both are triply periodic and of genus 3.

    It is the associate at ninety degrees from the original, so it is
    the SAME Weierstrass data read from the real part instead of the
    imaginary one (theta = 0 against the original's -pi/2).

    Its symmetries have to be re-derived rather than reused, and the
    page says why: the conjugate surfaces "usually lack the horizontal
    straight lines but have vertical symmetry planes instead".  Measured
    on the patch, exactly that happens -- the two halves of the bottom
    edge and the left edge, all three STRAIGHT on the original, come out
    planar here, while the top edge turns from planar to straight.  So
    the conjugate classifies its own boundary rather than being told, as
    the original is.

    Closing a group over its boundary curves does NOT work here -- it
    was tried, and produced a scattered heap of overlapping copies
    (135 over-shared edges, nothing like Weber's render).  His conjugate
    assembly is its own chain and is followed literally, exactly as the
    original's is:

        fr1 = fr0 u rotate(fr0, StraightLine[f(y1 i/2), f(.5+y1 i/2)])
        fr2 = fr1 u reflect(fr1, Plane[{0,0,1}, .5])
        fr3 = fr2 u reflect(fr2, Plane[{1,0,0}, f(a+tau/2)_x])
        fr4 = fr3 u reflect(fr3, Plane[{0,1,0}, f(0)_y])
        fr5 = fr4 u translate(fr4, {disx,0,0})
        fr6 = fr5 u translate(fr5, {0,disy,0})
        fr7 = fr6 u translate(fr6, {0,0,-1})

    with disx = 2(f[a+tau/2] - f[a])_x and disy = 2 f[a+tau/2]_y.  All
    but one element is measured off the patch; f(a+tau/2) sits above it
    and comes from `_clp_far_point`.
    """
    def m(*mats):
        out = np.eye(4)
        for M in mats:
            out = M @ out
        return out

    P = _spec_patch('CLP', nu, nv, theta=0.0)
    tau = _SPECS['CLP']['tau']
    a = _SPECS['CLP']['a']
    xs = _spec_nodes('CLP', P.shape[0])[0]
    ia = int(np.argmin(np.abs(xs - a)))

    top = P[:, -1]                               # z = x + i y1
    v = _snap_axis(np.linalg.svd(top - top.mean(0),
                                 full_matrices=False)[2][0], 45.0)
    rot = _halfturn(top.mean(0), v)

    right = P[-1, :]                             # z = .5 + i y
    _, _, nrm, cen = _classify(right)
    mz = _mirror(_snap_axis(nrm, 45.0), float(np.dot(cen, nrm)))

    # Each further mirror is taken at the CURRENT assembly's own extreme
    # along the axis, not from an evaluated point.
    #
    # Weber's chain names the plane as x = f(a + tau/2), and taking him
    # literally is what broke this: that point sits above the patch and
    # has to be integrated separately, which put it at 0.559 where the
    # assembly's boundary is at 0.620.  A mirror 0.06 inside the piece
    # does not extend it -- it folds a copy back over it, and the result
    # came out in two disconnected halves.
    #
    # The boundary is the thing the reflection principle actually asks
    # for ("extend ACROSS the boundary"), it is measurable off the
    # geometry, and it needs no second quadrature.  Checked step by
    # step, the assembly stays a single connected component all the way:
    # 4 copies, then 8, 16 and 32.
    #
    # Weber's own exported mesh settles that this is the right target:
    # parsed out of his PoVRay sources, the conjugate is ONE component
    # of 49294 vertices.  A build that falls into two is wrong however
    # manifold it looks.
    V0 = P.reshape(-1, 3)

    def _extent(ops, axis):
        lo = hi = None
        for M in ops:
            w = (V0 @ M[:3, :3].T + M[:3, 3])[:, axis]
            lo = w.min() if lo is None else min(lo, w.min())
            hi = w.max() if hi is None else max(hi, w.max())
        return float(lo), float(hi)

    s2 = [np.eye(4)]
    s2 = s2 + [m(x, rot) for x in s2]
    s2 = s2 + [m(x, mz) for x in s2]

    stages = {'CONJ_PATCH': [np.eye(4)], 'CONJUGATE_HALF': list(s2)}
    cur = list(s2)
    for axis in (0, 1, 2):
        n_ = np.zeros(3)
        n_[axis] = 1.0
        cur = cur + [m(x, _mirror(n_, _extent(cur, axis)[1]))
                     for x in cur]
        if axis == 1:
            stages['CONJUGATE'] = list(cur)
    stages['CONJUGATE_BLOCK'] = list(cur)
    # The repeat vectors are the assembled block's own extents, for the
    # same reason the mirrors are: they are measurable, where the
    # notebook's disx / disy come from that same evaluated point.
    B = np.diag([_extent(cur, i)[1] - _extent(cur, i)[0]
                 for i in range(3)])
    return P, stages, B


def _drop_degenerate(V, Q, rel=1e-9):
    """Drop quads whose area has collapsed, and any that a weld has
    turned into a repeated index.  Both come from the graded grid, not
    from the geometry."""
    Q = np.asarray(Q)
    if not len(Q):
        return Q
    P = np.asarray(V)[Q]
    area = 0.5 * np.linalg.norm(
        np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]), axis=-1)
    med = float(np.median(area[area > 0.0])) if (area > 0.0).any() else 1.0
    keep = area > rel * max(med, 1e-30)
    a = Q
    b = np.roll(Q, -1, axis=1)
    keep &= np.all(a != b, axis=1)
    return Q[keep]


def _over_shared(Q):
    """Edges used by more than two faces -- zero on a surface."""
    Q = np.asarray(Q)
    if not len(Q):
        return 0
    a, b = Q, np.roll(Q, -1, axis=1)
    e = np.stack([np.minimum(a, b), np.maximum(a, b)], -1).reshape(-1, 2)
    return int((np.unique(e, axis=0, return_counts=True)[1] > 2).sum())


def _assembly_ok(V, Q, tol=0.005):
    """Is an assembled copy set a surface, or a pile of overlapping ones?

    CONNECTEDNESS IS NOT ENOUGH, and this function exists because that
    was learned the hard way twice.  The first time, three of CLP's five
    arrangements were manifold and looked right rendered but fell into
    two or three pieces, so a component count was added.  The second
    time, CLP with a handle passed that component count -- one piece,
    half a million vertices -- while being a stack of DUPLICATED copies
    of the same patch.  It rendered as leopard spots: coincident sheets
    with opposing normals, which no topological count notices.

    So this measures the two things that actually distinguish a surface
    from a pile:

      over-shared edges   an edge used by more than two faces
      duplicate faces     two faces with the same centroid

    Both are exactly 0.000% on every assembly known to be right (Schwarz
    H, 233792 edges; CLP, 75786) and 7.7% / 3.4% on the bad one, so the
    separation is not marginal and the 0.5% threshold is nowhere near
    either side.

    The cause, for whoever picks this up: `_assemble` closes a group
    generated by isometries MEASURED off the integrated patch.  CLP's
    come out at 1e-17, and its cell is clean.  CLP with a handle's are
    1e-5 (its half-turn axis is fitted to a polyline through a branch
    point), and composing those makes two words for the same isometry
    differ in the tenth decimal and be counted as two copies -- which is
    why its copy count WANDERS with resolution, 37.0 / 30.6 / 20.2,
    instead of sitting at a group order.  `_Rotations` snaps the
    rotational parts for exactly this reason; the translations are not
    snapped.  The real fix is either to snap them too or to follow an
    explicit chain the way `clp_assembly` does for CLP; until then, this
    returns False and the caller ships the fundamental piece, which is
    honest and is what Lidinoid and rPD do anyway.
    """
    V = np.asarray(V)
    Q = np.asarray(Q)
    if not len(Q):
        return False
    a = Q
    b = np.roll(Q, -1, axis=1)
    e = np.stack([np.minimum(a, b), np.maximum(a, b)], axis=-1)
    e = e.reshape(-1, 2)
    _u, cnt = np.unique(e, axis=0, return_counts=True)
    over = int((cnt > 2).sum())
    if over > tol * max(len(cnt), 1):
        return False
    # Degenerate faces are EXCLUDED before the duplicate count.  The
    # graded quadrature grid puts consecutive nodes ~1e-12 apart at each
    # singular end, so the patch carries a column of zero-area slivers
    # there whose centroids coincide with their neighbours'.  Those are
    # a meshing artifact of the grid, not two sheets lying on top of one
    # another, and counting them made this reject the very fallback it
    # exists to fall back TO.  They are welded away separately.
    P = V[Q]
    area = 0.5 * np.linalg.norm(
        np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]), axis=-1)
    live = area > 1e-9 * float(np.median(area[area > 0.0]) or 1.0)
    if not live.any():
        return False
    # The DUPLICATE census additionally ignores faces THINNER than its
    # own dedup cell.  rPD's graded rows hug its walls so closely that
    # a hairline face one row in from the arc and its mirror image
    # are, geometrically, almost the same face -- centroids and
    # vertices within a cell of each other while sharing none -- and
    # no proximity test can tell that apart from a genuinely stacked
    # sheet AT THAT SCALE.  Thickness can, and it is the exact
    # criterion: only a face thinner than the cell can land in its
    # neighbour's cell while merely abutting, while the leopard-spot
    # failure this census exists for is made of FULL-SIZE faces
    # (thickness ~ an edge length, thousands of cells).  The
    # over-share and connectivity checks above still see every face.
    span = float(np.max(V.max(0) - V.min(0))) if len(V) else 1.0
    cellsz = max(span * 1e-5, 1e-12)
    per = (np.linalg.norm(P[:, 1] - P[:, 0], axis=-1)
           + np.linalg.norm(P[:, 2] - P[:, 1], axis=-1)
           + np.linalg.norm(P[:, 3] - P[:, 2], axis=-1)
           + np.linalg.norm(P[:, 0] - P[:, 3], axis=-1))
    thickness = 2.0 * area / np.maximum(per, 1e-300)
    dup_live = live & (thickness > 2.0 * cellsz)
    cen = P[dup_live].mean(axis=1)
    key = np.round(cen / cellsz).astype(np.int64)
    _u, inv, cnt = np.unique(key, axis=0, return_inverse=True,
                             return_counts=True)
    # A shared centroid CELL is not yet a duplicate.  The cell is a fixed
    # fraction of the whole span, while the graded quadrature grid packs
    # nodes exponentially towards each singular end -- so at high
    # resolution two ADJACENT faces there are thin enough that their
    # centroids land in one cell and the raw count reads 4-7.5% duplicate
    # on assemblies that are perfectly clean.  Measured on S'-S'': every
    # such pair shares exactly 2 vertices, i.e. an edge.
    #
    # Coincident sheets -- the thing this test exists to catch, CLP with
    # a handle's leopard spots -- share 0 vertices when they are separate
    # copies, or all 4 once welded.  Never exactly 2.  So requiring
    # NON-ADJACENCY separates the real failure from the meshing artifact
    # without touching the threshold.
    live_idx = np.nonzero(dup_live)[0]
    dup = 0
    for cell in np.nonzero(cnt > 1)[0]:
        fs = live_idx[inv == cell]
        k = len(fs)
        if k > 8:
            # Too many faces in one cell to pair up cheaply, and a real
            # pile is exactly what that looks like.  Count them.
            dup += k - 1
            continue
        sets = [set(int(v) for v in Q[f]) for f in fs]
        for i in range(k):
            for j in range(i + 1, k):
                if len(sets[i] & sets[j]) < 2:
                    dup += 1
    if dup > tol * int(dup_live.sum()):
        return False

    # CONNECTEDNESS.  The docstring above has always said a component
    # count was added after three of CLP's arrangements came out
    # manifold, plausible-looking and in several pieces -- but the check
    # itself was not here, and Schoen H'-T went out through the gap: its
    # assembled cell is TWO pieces that abut without joining, the larger
    # ending at x = -0.318 and a 7020-vertex stray starting at -0.313.
    # The 0.005 gap is 0.4% of the cell span, far too wide for any weld
    # tolerance to close and not a lattice vector either, so it is a
    # misplaced copy rather than a missing generator.
    #
    # A triply periodic minimal surface separates two labyrinths and is
    # connected; a cell that falls apart is wrong however clean its
    # edges are.  Rejecting here makes the caller fall back to the exact
    # fundamental piece, which is what the surfaces that never assembled
    # have always shipped.
    nv = len(V)
    parent = np.arange(nv)

    def _find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for f in Q:
        r0 = _find(int(f[0]))
        for j in range(1, len(f)):
            rj = _find(int(f[j]))
            if rj != r0:
                parent[rj] = r0
    # ESSENTIALLY one piece, not exactly one.  The failures this exists
    # to catch are gross: H'-T's cell was a main body plus a 7020-vertex
    # stray, and three of CLP's arrangements fell into two or three
    # comparable pieces.  What defeats a strict count instead is the
    # graded quadrature grid, which packs nodes ~1e-12 apart at each
    # singular end -- assembled and welded, a dozen of those can end up
    # as isolated specks ON a mirror plane (measured on S'-S'': 12 to 28
    # vertices adrift out of 962440, 0.013%, all sitting at distance
    # 4e-18 from the y = 0 mirror).  Those are quadrature litter, not a
    # broken cell.
    #
    # So the largest component must hold all but `tol` of the faces.
    # That still rejects everything above by a wide margin -- H'-T's
    # stray was a third of its cell -- while ignoring specks.
    from collections import Counter
    sizes = Counter()
    for f in Q:
        sizes[_find(int(f[0]))] += 1
    if not sizes:
        return False
    biggest = max(sizes.values())
    return (len(Q) - biggest) <= tol * len(Q)


def _weld_tol(key):
    """Vertex-weld tolerance for a spec, as a fraction of the cell span.

    1e-4 is right for every row that predates H'-T and stays the default,
    so nothing already shipped moves.  It is NOT right for all of them:
    the weld is a single distance threshold applied to a patch whose
    feature spacing varies per surface, and H'-T packs its copies closer
    than CLP or Schwarz H do.  At 1e-4 it merges vertices either side of
    a symmetry plane and leaves six over-shared edges at z = 0.5 -+ 0.105;
    at 3e-5 there are none.  The failure is quiet -- 0.0036% of edges,
    which sails through `_assembly_ok`'s 0.5% threshold while the rows
    known to be right sit at exactly 0.000%.
    """
    return float(_SPECS[key].get('weld', 1e-4))


def _spec_state(key, *_a, **_k):
    """The shape moduli `spec_build` reads but does not take.

    CLP is a two-parameter family and those parameters live in `_SPECS`,
    set by `clp_params`, so they never appear in the signature.  Without
    them in the key the cache returns the previous surface after the
    modulus changes.
    """
    sp = _SPECS[key]
    # xlim too: rPD's domain was halved to one torus period, which
    # changes the mesh without touching tau/a/const, and a cache keyed
    # only on those would have handed back the old two-period patch.
    return (complex(sp['tau']), float(sp['a']),
            complex(sp.get('const', 0)), tuple(sp.get('xlim', ())))


def _orbit_ok(V, Q):
    """Connected, no duplicate faces, no over-shared edges."""
    if not len(Q):
        return False
    ec = {}
    for f in Q:
        m = len(f)
        for t in range(m):
            a, b = int(f[t]), int(f[(t + 1) % m])
            e = (a, b) if a < b else (b, a)
            ec[e] = ec.get(e, 0) + 1
    if any(c > 2 for c in ec.values()):
        return False
    cen = {}
    for f in Q:
        c = tuple(np.round(V[list(f)].mean(0), 6))
        cen[c] = cen.get(c, 0) + 1
    if any(v > 1 for v in cen.values()):
        return False
    par = list(range(len(V)))

    def _f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for f in Q:
        r0 = _f(int(f[0]))
        for j in range(1, len(f)):
            rj = _f(int(f[j]))
            if rj != r0:
                par[rj] = r0
    return len({_f(int(i)) for f in Q for i in f}) <= 1


def spec_reflect_tile(key, P, depth):
    """Reflect a fundamental patch in the boundary curves that ARE
    symmetry elements, as far as the result stays a surface.

    Most spec rows ship their fundamental piece because `_assemble`
    cannot close their reflection group on a rank-3 lattice -- some
    boundary curve classifies as neither a straight line nor a planar
    geodesic, so there is no generator for it.  But the OTHER edges
    usually do classify, and reflecting in just those already shows a
    recognisable piece of the surface instead of a lone quadrilateral.
    S'-S'' has three such mirrors, H''-R four.

    So this closes the group generated by whatever `spec_generators`
    found, to `depth` words, and keeps the LARGEST orbit that still
    passes `_orbit_ok` -- connected, no duplicate faces, no over-shared
    edges.  It backs off rather than failing, so the worst case is the
    patch itself and there is no way for this to ship a broken mesh.

    It is deliberately NOT presented as the unit cell: it is a partial
    reflection orbit, and for these rows a true cell is not available.

    Three rows get no growth from this and the reasons differ.  R-II and
    Stessmann produce copies that PARTIALLY OVERLAP -- 21 and 70
    duplicate faces at the first step, with the copies connected and in
    one piece, so it is not a placement bug but genuine overlap of the
    reflected sheets -- and they correctly fall back to the patch.  I-6
    grows once and then closes, which is the orbit finishing rather than
    failing.
    """
    V0 = P.reshape(-1, 3)
    Q0 = _patch_quads(P.shape[0], P.shape[1])
    gens = spec_generators(key, P)[0]
    if not gens or depth < 1:
        return V0, Q0
    span = float(np.max(V0.max(0) - V0.min(0))) or 1.0

    # Deduplicate the orbit by the IMAGE, not by the matrix.
    #
    # Two different words can place the patch in exactly the same spot,
    # whenever they differ by an isometry that happens to stabilise the
    # patch, and keying the orbit on the matrix keeps both -- so the
    # weld then reports duplicate faces and `_orbit_ok` rejects an
    # otherwise correct tiling.  That is what made Reflections inert on
    # R-II, H''-R and Stessmann while working on the other nine rows.
    #
    # It is NOT that their generators are degenerate: measured, every one
    # moves the patch (centroid shifts 0.29 to 1.10, point-set overlap
    # 1-7%).  They are fine individually and collide only in
    # composition, which is why filtering the generators does nothing
    # and only the image test catches it.
    def _imgkey(V):
        q = np.round(V / (1e-4 * span)).astype(np.int64)
        return (tuple(q.min(0)), tuple(q.max(0)),
                tuple(np.round(V.mean(0) / (1e-4 * span)).astype(np.int64)))

    # Use the largest generator SUBSET that actually tiles -- chosen at
    # the requested depth, and never allowed to do worse than the full
    # set.
    #
    # Taking all the generators is wrong when two conflict.  R-II tiles
    # cleanly on generators {0, 2} -- 3279 faces against a 1296-face
    # patch -- and Stessmann on {0} alone (2558), while all three
    # together make their copies partially overlap and the orbit is
    # rejected, so refusing everything discards a correct tiling.
    #
    # Two things make this safe, both learned by getting it wrong first.
    # Choosing the subset at DEPTH 1 regressed rows that already worked
    # (C(H) fell from 9471 faces to 2250, F-RD from 8218 to 1816),
    # because the subset that tiles best one step out is not the one
    # that closes best three steps out -- so candidates are scored at
    # the depth actually requested.  And the full set is scored too and
    # wins ties, so this can only add faces, never remove them.
    def _orbit(gs, dep):
        seen = {tuple(np.round(np.eye(4).ravel(), 7)): np.eye(4)}
        frontier = [np.eye(4)]
        out = None
        for _ in range(int(dep)):
            nxt = []
            for M0 in frontier:
                for G in gs:
                    M = np.asarray(G, float) @ M0
                    kk = tuple(np.round(M.ravel(), 7))
                    if kk not in seen:
                        seen[kk] = M
                        nxt.append(M)
            frontier = nxt
            if not frontier:
                break
            Vs, Qs, base, placed = [], [], 0, set()
            for M in seen.values():
                W = V0 @ M[:3, :3].T + M[:3, 3]
                if _imgkey(W) in placed:
                    continue
                placed.add(_imgkey(W))
                Vs.append(W)
                flip = np.linalg.det(M[:3, :3]) < 0.0
                for qq in Q0:
                    ff = tuple(int(i) + base for i in qq)
                    Qs.append(ff[::-1] if flip else ff)
                base += len(V0)
            cand = None
            for tol in (_weld_tol(key), 3e-5, 1e-4, 3e-4):
                Vv, Qq = _weld(np.concatenate(Vs, 0), np.asarray(Qs),
                               tol * span)
                Qq = [tuple(int(i) for i in q) for q in Qq]
                if _orbit_ok(Vv, Qq):
                    cand = (Vv, Qq)
                    break
            if cand is None:
                break
            out = cand
        return out

    if len(gens) > 1:
        import itertools as _it
        best_res = _orbit(gens, depth)
        best_n = len(best_res[1]) if best_res else 0
        for r in range(len(gens) - 1, 0, -1):
            for sub in _it.combinations(range(len(gens)), r):
                cand = _orbit([gens[i] for i in sub], depth)
                if cand is not None and len(cand[1]) > best_n:
                    best_res, best_n = cand, len(cand[1])
        if best_res is not None and best_n > len(Q0):
            return best_res[0], best_res[1]

    best = (V0, Q0)
    seen = {}
    ident = np.eye(4)
    seen[tuple(np.round(ident.ravel(), 7))] = ident
    frontier = [ident]
    for d in range(int(depth)):
        nxt = []
        for M0 in frontier:
            for G in gens:
                M = np.asarray(G, float) @ M0
                k = tuple(np.round(M.ravel(), 7))
                if k not in seen:
                    seen[k] = M
                    nxt.append(M)
        frontier = nxt
        if not frontier:
            break
        Vs, Qs, base, placed = [], [], 0, set()
        for M in seen.values():
            W = V0 @ M[:3, :3].T + M[:3, 3]
            ik = _imgkey(W)
            if ik in placed:            # same placement by a longer word
                continue
            placed.add(ik)
            Vs.append(W)
            flip = np.linalg.det(M[:3, :3]) < 0.0
            for q in Q0:
                f = tuple(int(i) + base for i in q)
                Qs.append(f[::-1] if flip else f)
            base += len(V0)
        # A LADDER of weld tolerances, first that verifies wins.
        #
        # No single tolerance is right here, and that is a measured fact
        # rather than a guess.  H''-R's five-copy orbit fails at 1e-6
        # through 1e-4 and passes at 3e-4 when built at resolution 40,
        # while at resolution 50 it passes at 3e-5, fails at 6e-5, and
        # passes again at 1e-4.  The pass/fail is not monotone in the
        # tolerance because the orbit carries vertices that are nearly
        # but not exactly coincident -- copies that almost meet -- so a
        # single global threshold either leaves a seam or merges across
        # one.
        #
        # The ACCEPTANCE TEST is untouched: every candidate still has to
        # pass `_orbit_ok` in full.  All the ladder does is stop an
        # arbitrary choice of tolerance from being what decides.
        raw = np.concatenate(Vs, 0)
        rawq = np.asarray(Qs)
        got = None
        for tol in (_weld_tol(key), 3e-5, 1e-4, 3e-4):
            Vv, Qq = _weld(raw, rawq, tol * span)
            Qq = [tuple(int(i) for i in q) for q in Qq]
            if _orbit_ok(Vv, Qq):
                got = (Vv, Qq)
                break
        if got is None:
            break
        best = got
    return best[0], best[1]


def _array_cell(V, Q, basis, counts):
    """Array a word-assembled cell on its own solved diagonal lattice.

    The seams are exact -- opposite faces of these cells carry the
    same projected arcs, vertex for vertex, because a reflection
    restricted to its own plane IS the translation between opposite
    faces -- so the weld tolerance is 1e-7 of the span, which merges
    the seams and nothing else.  This is what `tile_periodic` cannot
    do for these meshes: its period is the bbox (off by the corner
    overhang) and its 1e-4 weld collapses the graded grid's clustered
    vertices.  The result is verified: if a seam failed to weld or the
    block is not one piece, the single cell is returned, never a pile.
    """
    cx, cy, cz = (int(max(1, c)) for c in counts)
    B = np.asarray(basis, dtype=float)
    Vs, Qs, base = [], [], 0
    for i in range(cx):
        for j in range(cy):
            for k in range(cz):
                off = np.array([(i - 0.5 * (cx - 1)) * B[0],
                                (j - 0.5 * (cy - 1)) * B[1],
                                (k - 0.5 * (cz - 1)) * B[2]])
                Vs.append(V + off)
                Qs.append(np.asarray(Q) + base)
                base += len(V)
    ncopy = len(Vs)
    if ncopy == 1:
        return V, Q
    Vb = np.concatenate(Vs, 0)
    Qb = np.concatenate(Qs, 0)
    span = float(np.max(Vb.max(0) - Vb.min(0))) or 1.0
    # Cells meet only along their open boundary, so only that is welded,
    # by true distance (`_seam_weld`): rounding to a grid can leave two
    # coincident seam points either side of a grid line.
    Vw, Qw = _seam_weld(Vb, Qb, np.tile(_open_vertices(Q, len(V)), ncopy),
                        1e-7 * span)
    if not _clean_sheet(Vw, Qw):
        Vw, Qw = _weld(Vb, Qb, 1e-7 * span)
    if len(Vw) >= ncopy * len(V):        # nothing welded: refuse
        return V, Q
    par = list(range(len(Vw)))

    def _f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for f in Qw:
        r0 = _f(int(f[0]))
        for x in f[1:]:
            t = _f(int(x))
            if t != r0:
                par[t] = r0
    if len({_f(int(i)) for f in Qw for i in f}) != 1:
        return V, Q                      # not one piece: refuse
    return Vw, Qw


# version 3: split indices are now found against the axis the patch
# was BUILT with (`_AXES_SEEN`), which changes the meshes wherever the
# re-graded axis used to disagree with it.
# version 5: the word ladder honours a sub-1e-5 declared weld and the
# assembly rejector's duplicate census ignores hairline slivers --
# neither enters `_spec_state`, so the version must carry the change.
# version 7: a counts tuple tiles the word-assembled rows with no
# `cell_basis` through the symmetry group (`spec_word_tile`).
# version 8: the group tiler in plateau (`fe_cell_tile_group`: step
# composition for missing cells, region cap) changed what those blocks
# contain.  plateau's code is not in `_spec_state`, so entries written
# by version 7 while it still refused -- TR's 2x2x2 came back as one
# cell -- kept being served from disk.
# version 9: undeclared wall offsets come from the converged wall probes
# instead of the patch median (`spec_declared_elements`).
# version 10: the group tiler's gates count components through shared
# edges, not shared points (plateau `_orbit_defects`, strict), so a
# block of cells touching only at their corners -- R-II's four-block
# cross -- is no longer accepted.
# version 11: that strict count was narrowed to the sublattice and
# region tilings, and a cell whose snapped patch will not tile falls
# back to its recorded loop; blocks written by the version-10 code may
# differ.
# version 12: word-assembled cells and their arrays weld the seams by
# distance (`_seam_weld`) instead of by rounding, which left F-RD's
# cell in 9-33 pieces.
# version 13: a group-tiled block whose cells meet only at their tips
# falls back to the region route (plateau `fe_cell_tile_group`), which
# is what joins R-II's diamond cells through their half-turn images.
@_geom_cache.memoise(version=13, extra=_spec_state)
def spec_build(key, cells, res_per_cell, scale, theta,
               arrangement='UNIT'):
    """Builder for one theta-family row, matching the TPMS_EXACT
    signature.  Falls back to the honest fundamental piece whenever the
    reflection group does not close on a rank-3 period lattice, which is
    the same rule the P/Gyroid/D builder follows for its non-periodic
    angles."""
    # `cells` carries the REFLECTION DEPTH, not a lattice cell count.
    #
    # The two are different operations and conflating them breaks the
    # rows that DO assemble a cell: arraying Schwarz H's or CLP's cell
    # 2x2x2 gives eight disconnected copies (and 4x4x4 gives
    # sixty-four), because a cell tiled by pure translation only joins
    # if its boundary matches its neighbour's, and theirs does not.
    # That path was unreachable from the UI until Reflections was
    # exposed, so exposing it turned a latent problem into a visible one.
    #
    # The lattice count is therefore pinned at 1 and the incoming number
    # is used only as the reflection depth.  Arraying an assembled cell
    # is a separate capability needing its own control and its own seam
    # handling.
    # A TUPLE means lattice cell counts, a SCALAR means reflection
    # depth.  They are different operations and the type says which.
    #
    # Arraying is right for the rows that close a cell (Schwarz H, CLP)
    # and wrong for the rest: tiling an unassembled patch by pure
    # translation gives disconnected copies, and tiling an assembled
    # cell 2x2x2 from the operator's scalar gave eight of them (4x4x4
    # gave sixty-four) once Reflections started feeding that path.
    # Reflection depth is right for the rows that ship a fundamental
    # piece and meaningless for the others.
    if isinstance(cells, (tuple, list)):
        cx, cy, cz = (int(max(1, c)) for c in (list(cells) + [1, 1, 1])[:3])
        depth = 1
    else:
        cx = cy = cz = 1
        depth = max(1, int(cells))
    nu = max(24, int(round(res_per_cell)))
    nv = max(24, int(round(res_per_cell)))
    named = abs(float(theta)) < 1e-9
    P = _spec_patch(key, nu, nv, None if named else float(theta))

    # Brakke's route, where the spec names a cell word: declared mirrors,
    # boundary projected onto them, and the datafile's own
    # `transform_expr`.  Tried BEFORE `_assemble`, whose
    # classify-and-close path cannot reach these surfaces -- it finds 3
    # of S'-S"'s 5 generators, and three mirrors two of which are
    # parallel generate a FRIEZE, so the "cell" came out 1 x 1 x 1.5 and
    # grew along one axis only.
    #
    # It returns straight out rather than handing back a `built` triple,
    # for two reasons.  The group here has no translations at all -- its
    # mirrors share a common point -- so there is no lattice basis to
    # report and the cx/cy/cz array below would have nothing to array.
    # And the assembled path re-welds at `_weld_tol(key) * span`, 1.8e-4
    # here, which is exactly the tolerance measured to break this cell
    # into pieces; `spec_word_assemble` has already welded at the one
    # that verifies.
    if named and _SPECS[key].get('words'):
        wa = spec_word_assemble(key, P)
        if wa is not None:
            Vw, Qw, _ncopy, _word = wa
            Qw = _drop_degenerate(Vw, np.asarray(Qw))
            # Cells X/Y/Z, for the rows whose cell sits on an
            # AXIS-ALIGNED lattice with the periods solved (see
            # `cell_basis`).  This is what `tile_periodic` cannot do
            # for these meshes: its bbox period is off by the corner
            # overhang and its 1e-4 weld collapses the graded grid's
            # clustered vertices.  Here the periods are the DECLARED
            # wall spacings -- and because opposite cell faces carry
            # boundary arcs that are exact translates of each other
            # (a reflection restricted to its own plane is the
            # translation), the seams weld at 1e-7 of the span, far
            # below any real feature.
            basis = _SPECS[key].get('cell_basis')
            if basis is not None and (cx > 1 or cy > 1 or cz > 1):
                Vw, Qw = _array_cell(Vw, np.asarray(Qw), basis,
                                     (cx, cy, cz))
            elif cx > 1 or cy > 1 or cz > 1:
                got = spec_word_tile(key, P, _word, (cx, cy, cz))
                if got is not None:
                    Vw, Qw = got
            return _fit(Vw, [tuple(int(x) for x in q) for q in Qw], scale)

    built = None
    if named and key == 'CLP' and arrangement.startswith('CONJ'):
        P, sets, B = clp_conjugate(nu, nv)
        ops = sets[arrangement]
        V0 = P.reshape(-1, 3)
        Q0 = _patch_quads(P.shape[0], P.shape[1])
        Vs, Qs, base = [], [], 0
        for M in ops:
            Vs.append(_apply(M, V0))
            q = Q0 + base
            if np.linalg.det(M[:3, :3]) < 0.0:
                q = q[:, ::-1]
            Qs.append(q)
            base += len(V0)
        built = (np.concatenate(Vs, 0), np.concatenate(Qs, 0), B)
    elif named and key == 'CLP':
        ops, B = clp_assembly(P)[arrangement]
        V0 = P.reshape(-1, 3)
        Q0 = _patch_quads(P.shape[0], P.shape[1])
        Vs, Qs, base = [], [], 0
        for M in ops:
            Vs.append(_apply(M, V0))
            q = Q0 + base
            if np.linalg.det(M[:3, :3]) < 0.0:
                q = q[:, ::-1]
            Qs.append(q)
            base += len(V0)
        built = (np.concatenate(Vs, 0), np.concatenate(Qs, 0), B)
    elif named and key == 'LIDINOID':
        # No boundary curve is a symmetry element at the Lidinoid's
        # associate angle, so the reflection routes cannot reach it;
        # Weber's rotoreflection + translation chain can -- see
        # `lidinoid_assembly`.  Already welded and seam-merged there,
        # so it is validated here and NOT re-welded below (the shared
        # tail weld runs at the spec's own 1e-7, a no-op on it).
        la = lidinoid_assembly(P)
        if la is not None and _assembly_ok(la[0], np.asarray(la[1])):
            built = la
    elif named:
        # A spec that DECLARES its elements (and names no word) closes
        # on those, its boundary projected onto them first: the
        # classified generators inherit the quadrature's O(1/n) arc
        # shifts, and near-coincident mirrors then generate no discrete
        # group at all (Wei's genus 4, the triply periodic Costa and
        # Horgan).
        decl = (spec_declared_elements(key, P)
                if not _SPECS[key].get('words') else None)
        if decl is not None:
            P = spec_project_boundary(key, P, decl)
            gens = [_element_matrix(*e) for e in decl.values()]
        else:
            gens = spec_generators(key, P)[0]
        built = _assemble(P, gens=gens)
        if built is not None:
            # Validate AFTER the weld, not before.  Duplicated copies of
            # the same patch still carry distinct vertex indices until
            # the weld merges them, so an over-shared edge is invisible
            # at this point: the raw copy set of CLP with a handle reads
            # as perfectly clean and only turns into 7.7% over-shared
            # edges once welded.  Checking the wrong side of the weld is
            # how the bad cell shipped in the first place.
            Vv, Qq, Bb = built
            sp = float(np.max(np.linalg.norm(Bb, axis=1)))
            Vv, Qq = _weld(Vv, Qq, _weld_tol(key) * sp)
            built = (Vv, Qq, Bb) if _assembly_ok(Vv, Qq) else None
    if built is None:
        # No closed cell, so ship the fundamental piece -- but reflect it
        # in whichever boundary curves ARE symmetry elements first, as
        # far as that verifies.  `cells` drives the depth, so the control
        # does something on these rows instead of being inert.
        if named and depth > 1:
            Vr, Qr = spec_reflect_tile(key, P, depth - 1)
            if len(Qr) > (P.shape[0] - 1) * (P.shape[1] - 1):
                span = float(np.max(Vr.max(0) - Vr.min(0))) or 1.0
                Vr, Qr = _weld(Vr, np.asarray(Qr), 1e-7 * span)
                Qr = _drop_degenerate(Vr, Qr)
                return _fit(Vr, [tuple(int(x) for x in q) for q in Qr],
                            scale)
        # The piece is WELDED before it is returned, which the assembled
        # path already did and this one did not.  Grading the quadrature
        # into a singular point drives consecutive nodes to within
        # ~1e-12 of each other, so the raw grid carries a column of
        # zero-area sliver quads at every graded end -- harmless to the
        # integral, but they shade as black seams and break a solidify.
        V = P.reshape(-1, 3)
        Q = _patch_quads(P.shape[0], P.shape[1])
        span = float(np.max(V.max(0) - V.min(0))) if len(V) else 1.0
        V, Q = _weld(V, Q, 1e-7 * max(span, 1e-12))
        Q = _drop_degenerate(V, Q)
        return _fit(V, [tuple(int(x) for x in q) for q in Q], scale)
    V, Q, B = built
    span = float(np.max(np.linalg.norm(B, axis=1)))
    V, Q = _weld(V, Q, _weld_tol(key) * span)
    if cx > 1 or cy > 1 or cz > 1:
        Vp, Qp, base = [], [], 0
        for i in range(cx):
            for j in range(cy):
                for k in range(cz):
                    off = ((i - 0.5 * (cx - 1)) * B[0]
                           + (j - 0.5 * (cy - 1)) * B[1]
                           + (k - 0.5 * (cz - 1)) * B[2])
                    Vp.append(V + off)
                    Qp.append(Q + base)
                    base += len(V)
        V = np.concatenate(Vp, axis=0)
        Q = np.concatenate(Qp, axis=0)
        V, Q = _weld(V, Q, _weld_tol(key) * span)
    return _fit(V, [tuple(int(x) for x in q) for q in Q], scale)


def h_unit(nu, nv, theta, maxlen=8):
    """One translational unit cell of the surface, welded.

    Every group element carries the patch somewhere; elements differing
    by a period produce the same piece of the quotient surface, so the
    copies are deduplicated by their centroid REDUCED modulo the period
    lattice.  What survives is exactly one representative of each piece
    in a primitive cell.

    Returns (verts, quads, lattice) with the lattice as a 3x3 of row
    vectors, or None if the construction failed to close up.
    """
    return _assemble(h_patch(nu, nv, theta), maxlen=maxlen)


def _assemble(P, maxlen=8, gens=None, lattice=None):
    """Reflect a fundamental patch out into one translational cell.

    Shared by every surface in this module: the Schwarz principle does
    not care which Weierstrass data produced the patch, only what its
    boundary curves are.  Returns None when the group does not close on
    a rank-3 lattice, which the caller reads as "not periodic at this
    angle" rather than as a failure.
    """
    if gens is None:
        gens = h_generators(P)[0]
    if len(gens) < 4:
        return None
    elems = h_group(gens, maxlen=maxlen)
    B = h_lattice(elems) if lattice is None else np.asarray(lattice, float)
    if B is None or abs(float(np.linalg.det(B))) < 1e-9:
        return None
    Binv = np.linalg.inv(B.T)

    V0 = P.reshape(-1, 3)
    Q0 = _patch_quads(P.shape[0], P.shape[1])
    c0 = V0.mean(0)

    kept, seen = [], set()
    for M in elems:
        c = M[:3, :3] @ c0 + M[:3, 3]
        f = Binv @ c                            # lattice coordinates
        n = np.floor(f + 1e-9)
        key = tuple(np.round(f - n, 4))
        if key in seen:
            continue
        seen.add(key)
        shift = -(n @ B)                        # bring it into the cell
        N = M.copy()
        N[:3, 3] = N[:3, 3] + shift
        kept.append(N)

    Vs, Qs, base = [], [], 0
    for M in kept:
        Vs.append(_apply(M, V0))
        q = Q0 + base
        if np.linalg.det(M[:3, :3]) < 0.0:      # a mirror flips winding
            q = q[:, ::-1]
        Qs.append(q)
        base += len(V0)
    V = np.concatenate(Vs, axis=0)
    Q = np.concatenate(Qs, axis=0)
    return V, Q, B


def _seam_weld(V, Q, mask, tol):
    """Weld only the vertices flagged in `mask`, by true distance.

    `_weld` rounds every vertex to a tol-grid, which has two failure
    modes that no single tolerance escapes on a graded patch: two
    coincident points straddling a grid line stay apart (an open seam,
    and the cell falls into pieces), while a grid coarse enough to make
    that rare also merges the singular corners' clustered nodes (over-
    shared edges).  F-RD meets both at every rung of the ladder -- 9 to
    33 pieces between n = 40 and 121.  Copies of a patch can only meet
    along the patch BORDER, so the interior is left alone and the border
    is joined pairwise within `tol` (a sort-and-sweep, numpy only), then
    closed transitively.
    """
    V = np.asarray(V, dtype=float)
    Q = np.asarray(Q)
    idx = np.nonzero(mask)[0]
    lab = np.arange(len(V))
    if len(idx) > 1:
        o = np.argsort(V[idx, 0], kind='stable')
        ids = idx[o]
        Ps = V[ids]
        A, Bv = [], []
        k = 1
        while k < len(ids):
            d = Ps[k:] - Ps[:-k]
            near = d[:, 0] <= tol
            if not near.any():
                break
            close = near & (np.einsum('ij,ij->i', d, d) <= tol * tol)
            if close.any():
                A.append(ids[:-k][close])
                Bv.append(ids[k:][close])
            k += 1
        if A:
            a = np.concatenate(A)
            b = np.concatenate(Bv)
            while True:
                m = np.minimum(lab[a], lab[b])
                if np.array_equal(lab[a], m) and np.array_equal(lab[b], m):
                    break
                np.minimum.at(lab, a, m)
                np.minimum.at(lab, b, m)
                lab = lab[lab]
    _, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    Vw = V[first]
    Qw = inv[Q]
    good = ((Qw[:, 0] != Qw[:, 1]) & (Qw[:, 1] != Qw[:, 2])
            & (Qw[:, 2] != Qw[:, 3]) & (Qw[:, 3] != Qw[:, 0]))
    return Vw, Qw[good]


def _open_vertices(Q, nv):
    """Mask of the vertices on edges used by exactly one face."""
    Q = np.asarray(Q)
    a = Q
    b = np.roll(Q, -1, axis=1)
    e = np.stack([np.minimum(a, b), np.maximum(a, b)], axis=-1)
    e = e.reshape(-1, 2)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    mask = np.zeros(nv, dtype=bool)
    mask[u[cnt == 1].ravel()] = True
    return mask


def _clean_sheet(V, Q):
    """No over-shared edge, and one piece through shared vertices."""
    Q = np.asarray(Q)
    if not len(Q):
        return False
    a = Q
    b = np.roll(Q, -1, axis=1)
    e = np.stack([np.minimum(a, b), np.maximum(a, b)], axis=-1)
    _u, cnt = np.unique(e.reshape(-1, 2), axis=0, return_counts=True)
    if (cnt > 2).any():
        return False
    lab = np.arange(len(V))
    s = Q[:, 0]
    while True:
        m = lab[Q].min(axis=1)
        new = lab.copy()
        for c in range(Q.shape[1]):
            np.minimum.at(new, Q[:, c], m)
        new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    return len(np.unique(lab[s])) == 1


def _weld(V, Q, tol):
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True,
                              return_inverse=True)
    Vw = V[first]
    Qw = inv[Q]
    good = ((Qw[:, 0] != Qw[:, 1]) & (Qw[:, 1] != Qw[:, 2])
            & (Qw[:, 2] != Qw[:, 3]) & (Qw[:, 3] != Qw[:, 0]))
    return Vw, Qw[good]


# A pure function of its arguments -- the H row's tau and branch
# value are module CONSTANTS, not the mutable moduli CLP carries --
# so it needs no `extra` hook.
@_geom_cache.memoise(version=1)
def h_build(cells, res_per_cell, scale, theta):
    """Build the exact Schwarz H surface, centred and fitted to a 2 m
    cube times `scale`.  Signature matches the other TPMS_EXACT
    builders.

    `theta` is the associate (Bonnet) angle.  Only theta = 0 is Schwarz
    H, and only there is the surface triply periodic -- an associate of
    a periodic minimal surface generally is not, because the periods
    rotate with the angle and stop closing up.  So a nonzero angle
    returns the honest single fundamental piece rather than a torn
    lattice, which is the same convention the P/Gyroid/D builder uses
    for its non-periodic angles.
    """
    if isinstance(cells, (tuple, list)):
        cx, cy, cz = (int(max(1, c)) for c in (list(cells) + [1, 1, 1])[:3])
    else:
        # A SCALAR is the Reflections depth, same contract as
        # `spec_build`: H closes its cell, so depth is inert.  It used
        # to be read as a per-axis lattice count, which made the
        # Reflections control silently build depth-cubed blocks --
        # 8 cells at 2, 27 at 3 -- while the Cells fields did nothing.
        # A lattice count arrives as a TUPLE.
        cx = cy = cz = 1
    nu = max(24, int(round(res_per_cell)))
    nv = max(48, int(round(res_per_cell * 2.0)))

    if abs(float(theta)) > 1e-9:
        V = h_patch(nu, nv, theta).reshape(-1, 3)
        Q = _patch_quads(nu, nv)
        return _fit(V, [tuple(int(x) for x in q) for q in Q], scale)

    built = h_unit(nu, nv, 0.0)
    if built is None:                            # never observed; refuse
        return np.zeros((0, 3)), []              # rather than ship junk
    V, Q, B = built
    span = float(np.max(np.linalg.norm(B, axis=1)))
    V, Q = _weld(V, Q, 1e-4 * span)
    if cx > 1 or cy > 1 or cz > 1:
        Vp, Qp, base = [], [], 0
        for i in range(cx):
            for j in range(cy):
                for k in range(cz):
                    off = ((i - 0.5 * (cx - 1)) * B[0]
                           + (j - 0.5 * (cy - 1)) * B[1]
                           + (k - 0.5 * (cz - 1)) * B[2])
                    Vp.append(V + off)
                    Qp.append(Q + base)
                    base += len(V)
        V = np.concatenate(Vp, axis=0)
        Q = np.concatenate(Qp, axis=0)
        V, Q = _weld(V, Q, 1e-4 * span)
    return _fit(V, [tuple(int(x) for x in q) for q in Q], scale)


def _fit(V, faces, scale):
    """Centre on the origin and fit the longest axis to `scale`.

    `scale` arrives as Cell Size, and the house rule is that a generator
    fills a 2 m cube, so Cell Size 2 must give a 2 m object.  It was
    scaled to 2 * Cell Size, i.e. twice the box, which put every exact
    row at 4 m.
    """
    lo, hi = V.min(0), V.max(0)
    ext = float(np.max(hi - lo)) or 1.0
    V = (V - 0.5 * (lo + hi)) * (float(scale) / ext)
    return V, faces


# --------------------------------------------------------------------

def _selftest():
    ok = True

    # 1. The Gauss map is built by unwrapping a principal logarithm,
    #    which is a numerical choice and could silently land on the
    #    wrong sheet.  It must satisfy g^3 = G2^2 identically -- a
    #    mis-unwrap shows up as a clean factor exp(2 pi i / 3), not as
    #    noise, so this catches it exactly.
    u = _domain_u(90)
    ys = np.linspace(0.0, _Y1, 180)
    Z = (_A0 - u ** 3)[:, None] + 1j * ys[None, :]
    D = (-(u ** 3))[:, None] + 1j * ys[None, :]
    g = np.exp((2.0 / 3.0) * _log_g2(D, Z))
    G2 = _theta11(D) / _theta11(Z + _A0)
    rel = float(np.nanmax(np.abs(g ** 3 - G2 ** 2)
                          / np.maximum(np.abs(G2) ** 2, 1e-300)))
    good = rel < 1e-10
    ok &= good
    print("hexagonal: Gauss map is a true 2/3 branch, |g^3 - G2^2| "
          "rel %.2e %s" % (rel, 'OK' if good else 'FAIL'))

    # 2. The patch must be MINIMAL -- the defining property, measured
    #    off the mesh rather than inherited from the formula.  The
    #    absolute value of H is meaningless without a scale, so it is
    #    reported against the patch diameter; and it must FALL as the
    #    grid refines, which is the part that distinguishes a minimal
    #    surface from a lucky one.  The diameter itself must converge:
    #    it is what a mishandled branch point wrecks first.
    prev_mean, prev_diam = None, None
    for nu, nv in ((45, 90), (65, 130), (90, 180)):
        P = h_patch(nu, nv)
        Pu, Pv = np.gradient(P, axis=0), np.gradient(P, axis=1)
        n = np.cross(Pu, Pv)
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True),
                           1e-300)
        E = np.sum(Pu * Pu, -1)
        F = np.sum(Pu * Pv, -1)
        G = np.sum(Pv * Pv, -1)
        L = np.sum(np.gradient(Pu, axis=0) * n, -1)
        M = np.sum(np.gradient(Pu, axis=1) * n, -1)
        N = np.sum(np.gradient(Pv, axis=1) * n, -1)
        den = 2.0 * (E * G - F * F)
        H = (E * N - 2.0 * F * M + G * L) / np.where(
            np.abs(den) < 1e-300, 1e-300, den)
        flat = P.reshape(-1, 3)
        diam = float(np.linalg.norm(flat.max(0) - flat.min(0)))
        # trim a frame: one-sided differences at the border report their
        # own truncation error, not a curvature defect
        mean = float(np.mean(np.abs(H[3:-3, 3:-3]))) * diam
        falling = prev_mean is None or mean < prev_mean
        steady = prev_diam is None or abs(diam - prev_diam) < 1e-3
        ok &= falling and steady
        print("hexagonal: %3dx%3d diam %.5f mean|H|*d %.2e %s"
              % (nu, nv, diam, mean,
                 'OK' if (falling and steady) else 'FAIL'))
        prev_mean, prev_diam = mean, diam

    # 3. Every boundary curve must be a straight line or a planar
    #    geodesic.  If one were neither, the Schwarz principle would not
    #    apply and the surface could not be extended by reflection at
    #    all -- so this is a precondition of the whole construction,
    #    not a nicety.
    P = h_patch(70, 140)
    gens, kinds = h_generators(P)
    good = len(gens) == 4
    ok &= good
    print("hexagonal: boundary curves %s %s"
          % (", ".join("%s=%s(%.1e)" % k for k in kinds),
             'OK' if good else 'FAIL'))

    # 4. The period lattice.  Nothing above mentions a hexagonal cell:
    #    the generators come from the measured boundary curves and the
    #    lattice from the group they generate.  Getting two equal
    #    periods at 120 degrees, both perpendicular to a third, is
    #    therefore independent evidence that this really is Schwarz's
    #    hexagonal surface and not merely some minimal surface.
    elems = h_group(gens)
    B = h_lattice(elems)
    good = B is not None
    if good:
        L = np.linalg.norm(B, axis=1)
        order = np.argsort(-L)                   # two long, one short
        a, b = B[order[0]], B[order[1]]
        c = B[order[2]]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(
            np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))))))
        perp = max(abs(float(np.dot(c, a))) / (np.linalg.norm(c)
                                               * np.linalg.norm(a)),
                   abs(float(np.dot(c, b))) / (np.linalg.norm(c)
                                               * np.linalg.norm(b)))
        ratio = float(np.linalg.norm(a) / np.linalg.norm(b))
        # 60 and 120 are the same lattice: -b is a lattice vector
        # whenever b is, so which of the pair the shortest-vector search
        # happens to return is not a property of the surface.  What IS a
        # property is that the two are equal in length and meet at a
        # sixty-degree multiple, with the third period perpendicular to
        # both -- that is a hexagonal cell and nothing else.
        good = (min(abs(ang - 120.0), abs(ang - 60.0)) < 0.5
                and abs(ratio - 1.0) < 1e-3 and perp < 1e-3)
        print("hexagonal: period lattice |a|/|b| %.6f, angle %.3f deg, "
              "c.a/c.b %.1e %s"
              % (ratio, ang, perp, 'OK' if good else 'FAIL'))
    else:
        print("hexagonal: period lattice NOT FOUND FAIL")
    ok &= good

    # 5. The assembled cell.  The copies must weld to each other, which
    #    shows up as edges shared by MORE than two faces if they land on
    #    top of one another and as an inflated open boundary if they do
    #    not reach.  Open edges are expected -- the surface leaves the
    #    cell through its walls, exactly as the shipped exact P and D
    #    cells do (2.7% and 6.9% of their edges respectively) -- but
    #    over-shared edges are a defect with no such excuse, so they are
    #    gated at zero.
    V, faces = h_build(1, 40, 1.0, 0.0)
    e = {}
    for f in faces:
        n = len(f)
        for i in range(n):
            a, b = int(f[i]), int(f[(i + 1) % n])
            k = (a, b) if a < b else (b, a)
            e[k] = e.get(k, 0) + 1
    over = sum(1 for c in e.values() if c > 2)
    bnd = sum(1 for c in e.values() if c == 1)
    frac = 100.0 * bnd / max(len(e), 1)
    V2, faces2 = h_build((2, 1, 1), 40, 1.0, 0.0)
    good = (len(V) > 0 and len(faces) > 0 and over == 0 and frac < 4.0
            and len(faces2) > len(faces))
    ok &= good
    print("hexagonal: cell %d verts %d faces, open %.2f%%, over-shared "
          "%d, 2x1x1 -> %d faces %s"
          % (len(V), len(faces), frac, over, len(faces2),
             'OK' if good else 'FAIL'))

    # CLP: the second surface on this branch with no published nodal
    # formula.  Its patch is gated the same way H's is -- minimality
    # measured off the mesh, and every boundary curve classifiable as a
    # straight line or a planar geodesic, without which the reflection
    # principle would not apply at all.
    prev = prevm = None
    for n in (40, 60, 90):
        # The NODE ARRAYS go to np.gradient, not just the axis.  Both
        # axes are graded, so differentiating against the index instead
        # measures the grid rather than the surface: it reported this
        # very patch, which is converging to minimal at second order, as
        # having mean |H| * d of 1.55 and RISING.
        xs, _wx, _xp, ys, _wy, _yp = _spec_axes('CLP', n, n)
        P = _spec_patch('CLP', n, n)
        Pu = np.gradient(P, xs, axis=0)
        Pv = np.gradient(P, ys, axis=1)
        nn = np.cross(Pu, Pv)
        nn = nn / np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True),
                             1e-300)
        E = np.sum(Pu * Pu, -1)
        F = np.sum(Pu * Pv, -1)
        G = np.sum(Pv * Pv, -1)
        L = np.sum(np.gradient(Pu, xs, axis=0) * nn, -1)
        M = np.sum(np.gradient(Pu, ys, axis=1) * nn, -1)
        N = np.sum(np.gradient(Pv, ys, axis=1) * nn, -1)
        den = 2.0 * (E * G - F * F)
        Hc = (E * N - 2.0 * F * M + G * L) / np.where(
            np.abs(den) < 1e-300, 1e-300, den)
        fl = P.reshape(-1, 3)
        diam = float(np.linalg.norm(fl.max(0) - fl.min(0)))
        k = max(3, n // 8)
        mean = float(np.median(np.abs(Hc[k:-k, k:-k]))) * diam
        # A PLANE is minimal, so "mean curvature is zero" cannot on its
        # own say the surface is right -- and for a while it did not:
        # evaluating CLP's theta with H's nome returned a nearly
        # constant Gauss map, whose image is a flat sheet, and that
        # sailed through a curvature gate at 1e-14 while being the wrong
        # object entirely.  So the patch must also be genuinely
        # three-dimensional: the smallest singular value of the centred
        # point cloud, against the largest, is a scale-free measure of
        # how far it is from lying in a plane.
        c = fl - fl.mean(0)
        nonplanar = float(np.linalg.svd(c, compute_uv=False)[2]
                          / np.linalg.svd(c, compute_uv=False)[0])
        steady = prev is None or abs(diam - prev) < 5e-3
        falling = prevm is None or mean < prevm
        good = steady and falling and nonplanar > 0.05
        ok &= good
        print("hexagonal: CLP %3dx%3d diam %.5f mean|H|*d %.2e "
              "nonplanar %.4f %s"
              % (n, n, diam, mean, nonplanar, 'OK' if good else 'FAIL'))
        prev, prevm = diam, mean

    P = _spec_patch('CLP', 70, 70)
    gens, kinds = h_generators(P)
    good = len(gens) == 4
    ok &= good
    print("hexagonal: CLP boundary %s %s"
          % (", ".join("%s=%s(%.0e)" % k for k in kinds),
             'OK' if good else 'FAIL'))

    # ... and it must build.  Only the fundamental piece: the four
    # boundary curves generate translations of rank 1, so `_assemble`
    # declines and `spec_build` falls back, which is the intended and
    # documented behaviour rather than a failure.
    V, faces = spec_build('CLP', 1, 50, 1.0, 0.0)
    V2, faces2 = spec_build('CLP', (2, 1, 1), 50, 1.0, 0.0)
    ec = {}
    for f in faces:
        for i in range(len(f)):
            x, y = int(f[i]), int(f[(i + 1) % len(f)])
            k = (x, y) if x < y else (y, x)
            ec[k] = ec.get(k, 0) + 1
    over = sum(1 for c in ec.values() if c > 2)
    bnd = sum(1 for c in ec.values() if c == 1)
    good = len(V) > 0 and len(faces) > 0 and len(faces2) > len(faces)
    ok &= good
    print("hexagonal: CLP cell %d verts %d faces, open %.2f%%, "
          "over-shared %d, 2x1x1 -> %d faces %s"
          % (len(V), len(faces), 100.0 * bnd / max(len(ec), 1), over,
             len(faces2), 'OK' if good else 'FAIL'))
    # Deliberately NOT gated: the assembled CLP cell is not finished.
    # It closes on Weber's declared periods and reads as crossed layers
    # of parallel sheets -- which is what CLP means -- but part of the
    # cell comes out as flat plate where it should be saddle, so the
    # over-shared count above wanders with resolution instead of
    # sitting at zero the way H's does.  Reported rather than asserted,
    # so the debt stays visible; see BACKLOG.

    # The three rows the generalised grading unblocked.  Each is gated
    # on the thing that was actually broken -- the QUADRATURE -- rather
    # than on assembling, because two of them are not supposed to
    # assemble (see the note above `_SPECS`).  Two measurements, both
    # taken with the node arrays passed to `np.gradient`: without them
    # it differentiates against the grid INDEX, and on a graded grid
    # that reports a converging patch as wildly non-minimal.
    for key, want in (('LIDINOID', 0.35), ('CLP_HANDLE', 0.06),
                      ('RPD', 2.0)):
        rows = []
        for n in (60, 100):
            xs, _wx, _xp, ys, _wy, _yp = _spec_axes(key, n, n)
            P = _spec_patch(key, n, n)
            Pu = np.gradient(P, xs, axis=0)
            Pv = np.gradient(P, ys, axis=1)
            nn = np.cross(Pu, Pv)
            nn = nn / np.maximum(
                np.linalg.norm(nn, axis=-1, keepdims=True), 1e-300)
            E = np.sum(Pu * Pu, -1)
            F = np.sum(Pu * Pv, -1)
            G = np.sum(Pv * Pv, -1)
            L = np.sum(np.gradient(Pu, xs, axis=0) * nn, -1)
            M = np.sum(np.gradient(Pu, ys, axis=1) * nn, -1)
            N = np.sum(np.gradient(Pv, ys, axis=1) * nn, -1)
            den = 2.0 * (E * G - F * F)
            Hc = (E * N - 2.0 * F * M + G * L) / np.where(
                np.abs(den) < 1e-300, 1e-300, den)
            fl = P.reshape(-1, 3)
            diam = float(np.linalg.norm(fl.max(0) - fl.min(0)))
            k = max(4, n // 8)
            rows.append((diam,
                         float(np.median(np.abs(Hc[k:-k, k:-k]))) * diam,
                         float(np.median((np.abs(E - G)
                                          / (E + G))[k:-k, k:-k]))))
        (d0, h0, c0), (d1, h1, c1) = rows
        # the diameter must SETTLE (it used to grow without limit), and
        # both minimality and conformality must FALL with the grid
        good = (abs(d1 - d0) / max(d1, 1e-30) < 0.05
                and h1 < h0 and c1 < c0 and h1 < want)
        ok &= good
        print("hexagonal: %s diam %.4f -> %.4f, med|H|*d %.2e -> %.2e, "
              "|E-G|/(E+G) %.2e -> %.2e %s"
              % (key, d0, d1, h0, h1, c0, c1, 'OK' if good else 'FAIL'))

    # Whatever each of the three ships -- CLP with a handle its
    # fundamental piece, rPD its word-closed cell, the Lidinoid its
    # rotoreflection-closed cell -- the gate is that it ships CLEAN at
    # every resolution.  CLP with a handle briefly shipped
    # an assembled cell instead: it passed a connectedness count (one
    # piece, half a million vertices) while being a stack of duplicated
    # copies, and rendered as leopard spots.  `_assembly_ok` now rejects
    # that and the caller falls back, so what has to be checked here is
    # that the fallback really is clean -- no over-shared edge, no
    # duplicate face -- at every resolution, including the ones where
    # the copy set was previously accepted.
    for key in ('CLP_HANDLE', 'LIDINOID', 'RPD'):
        bad = []
        for n in (50, 100, 160):
            V, faces = spec_build(key, 1, n, 1.0, 0.0)
            Q = np.asarray([f for f in faces if len(f) == 4])
            if len(Q) != len(faces) or not len(Q):
                bad.append('%d:non-quad' % n)
                continue
            if not _assembly_ok(np.asarray(V), Q):
                bad.append('%d:over-shared or duplicated' % n)
            elif _over_shared(Q):
                bad.append('%d:%d over-shared edges' % (n, _over_shared(Q)))
            elif not np.all(np.isfinite(V)):
                bad.append('%d:non-finite' % n)
        ok &= not bad
        print("hexagonal: %s builds clean at res 50/100/160 %s"
              % (key, 'OK' if not bad else 'FAIL ' + ','.join(bad)))

    # The Lidinoid closure identities, measured rather than assumed.
    # Two kinds, and the difference matters (see the assembly block):
    # the S6 seam identity and the purity of the z -> z+1 translation
    # hold along the whole tau <-> angle family (they verify the
    # CONSTRUCTION), while the hexagonal-lattice identity
    # |f(1+tau)| = |2 f(1/2)_x| at 60 degrees is the PERIOD CONDITION
    # -- it is 1e-6 at 64.2098 degrees and grows linearly away from it
    # (5e-3 at +-0.2 deg), so it pins the member, and a wrong tau or a
    # broken transcription fails here first.
    sp_l = _SPECS['LIDINOID']
    tau_l = sp_l['tau']
    ty_l = float(np.imag(tau_l))
    q_l = np.exp(1j * np.pi * tau_l)
    ym_l = 0.5 * ty_l
    p_l, v1_l, T1_l, _dl = lidinoid_frame()
    i0 = _lid_seg(sp_l, q_l, 0.0, 1j * ym_l, 'z0')
    ih = _lid_seg(sp_l, q_l, 1j * ym_l, 0.5 + 1j * ym_l)
    ir = _lid_seg(sp_l, q_l, 0.5 + 1j * ym_l, 1.0 + 1j * ym_l)
    i1t = _lid_seg(sp_l, q_l, 1.0 + 1j * ym_l, 1.0 + 1j * ty_l, 'z1')
    v1_raw = np.real(i0 + ih + ir + i1t)
    a2 = 2.0 * abs(p_l[0])
    r_len = abs(np.linalg.norm(v1_raw[:2]) - a2) / a2
    cosang = abs(v1_raw[0]) * 1.0 / np.linalg.norm(v1_raw[:2])
    r_ang = abs(math.degrees(math.acos(min(1.0, cosang))) - 60.0)
    r_z = abs(v1_raw[2])
    # seam identity S6 f(u) = f(1 - u) at an interior probe
    u_pr = 0.73
    fu = np.real(i0 + ih + _lid_seg(sp_l, q_l, 0.5 + 1j * ym_l,
                                    u_pr + 1j * ym_l)
                 + _lid_seg(sp_l, q_l, u_pr + 1j * ym_l, u_pr))
    fmu = np.real(i0 + _lid_seg(sp_l, q_l, 1j * ym_l,
                                (1.0 - u_pr) + 1j * ym_l)
                  + _lid_seg(sp_l, q_l, (1.0 - u_pr) + 1j * ym_l,
                             1.0 - u_pr))
    c60_, s60_ = 0.5, 0.5 * SQRT3
    M_l = (np.array([[c60_, -s60_, 0.0], [s60_, c60_, 0.0],
                     [0.0, 0.0, 1.0]]) @ np.diag([1.0, 1.0, -1.0]))
    r_seam = float(np.linalg.norm(M_l @ fu + (p_l - M_l @ p_l) - fmu))
    # z -> z + 1 must act as the pure translation T1
    y_pr = 0.31 * ty_l
    fl = np.real(_lid_seg(sp_l, q_l, 0.0, 1j * y_pr, 'z0'))
    fr_ = np.real(i0 + ih + ir
                  + _lid_seg(sp_l, q_l, 1.0 + 1j * ym_l, 1.0 + 1j * y_pr))
    r_t1 = float(np.linalg.norm(fr_ - fl - T1_l))
    good = (r_len < 1e-5 and r_ang < 1e-3 and r_z < 1e-6
            and r_seam < 1e-6 and r_t1 < 1e-6)
    ok &= good
    print("hexagonal: LIDINOID closure  hex-lattice len %.1e ang %.1e deg "
          "z %.1e | seam %.1e T1 %.1e %s"
          % (r_len, r_ang, r_z, r_seam, r_t1, 'OK' if good else 'FAIL'))

    # Horgan / Wei-g4 modulus gates: the stored tau is RE-DERIVED from
    # each notebook's own period integral, with the notebook's own
    # normalisation (G(cp) = i for Horgan, G(0) = 1 for Wei), and must
    # land on the stored member.  For Horgan the period problem looks
    # 2-dimensional; Weber's extremal-length argument says solving the
    # first component kills the second, and that UNIMPOSED second
    # component is measured here -- the row's own analogue of F-RD(r)'s
    # chamber-square identity.
    def _nb_period(key, t, z0, z1, om, n_=2500):
        sp_ = _SPECS[key]
        a_ = float(sp_['a'])
        tau_ = 1j * float(t)
        q_ = np.exp(1j * np.pi * tau_)
        if key == 'TRIPLY_HORGAN':
            c0 = _norm_const(sp_['terms'], a_, tau_,
                             0.25 + tau_ / 4.0, 1j)
        else:
            c0 = _norm_const(sp_['terms'], a_, tau_, 0.0, 1.0)
        z0 = complex(z0(a_, tau_) if callable(z0) else z0)
        z1 = complex(z1(a_, tau_) if callable(z1) else z1)
        u_ = (np.arange(n_) + 0.5) / n_
        s_ = 0.5 * (1.0 - np.cos(np.pi * u_))
        w_ = 0.5 * np.pi * np.sin(np.pi * u_) / n_ * (z1 - z0)
        z_ = z0 + (z1 - z0) * s_
        L_ = np.full(z_.shape, c0, dtype=complex)
        for sh_, e_ in sp_['terms'](a_, tau_):
            L_ = L_ + e_ * np.log(_theta11(z_ - sh_, q_))
        g_ = np.exp(L_)
        if om == 1:
            v_ = -0.5 * (g_ - 1.0 / g_)
        else:
            v_ = 0.5j * (g_ + 1.0 / g_)
        return float(np.real(np.sum(v_ * w_)))

    def _rederive(key, z0, z1, om, lo, hi):
        f_ = lambda t: _nb_period(key, t, z0, z1, om)
        ts_ = np.linspace(lo, hi, 30)
        vs_ = [f_(t) for t in ts_]
        for i_ in range(29):
            if vs_[i_] * vs_[i_ + 1] < 0.0:
                aa, bb, fa_ = float(ts_[i_]), float(ts_[i_ + 1]), vs_[i_]
                for _ in range(60):
                    mm = 0.5 * (aa + bb)
                    fm_ = f_(mm)
                    if fa_ * fm_ <= 0.0:
                        bb = mm
                    else:
                        aa, fa_ = mm, fm_
                return 0.5 * (aa + bb)
        return None

    th_t = _rederive('TRIPLY_HORGAN', 0.0, lambda a_, t_: a_, 1, 0.3, 1.0)
    th_err = abs(th_t - float(np.imag(_SPECS['TRIPLY_HORGAN']['tau'])))
    th_2nd = abs(_nb_period('TRIPLY_HORGAN',
                            float(np.imag(_SPECS['TRIPLY_HORGAN']['tau'])),
                            0.0, lambda a_, t_: 0.5 + t_ / 2.0, 2))
    w_t = _rederive('WEI_G4', lambda a_, t_: a_,
                    lambda a_, t_: _WEI4_B, 2, 0.2, 1.4)
    w_err = abs(w_t - float(np.imag(_SPECS['WEI_G4']['tau'])))
    good = (th_err < 1e-8 and w_err < 1e-8 and th_2nd < 1e-9)
    ok &= good
    print("hexagonal: HORGAN tau re-solve err %.1e, unimposed 2nd period "
          "%.1e | WEI_G4 tau re-solve err %.1e %s"
          % (th_err, th_2nd, w_err, 'OK' if good else 'FAIL'))

    # The triangle-group series is generated from (r, s, t) rather than
    # typed in, so the first thing to gate is the GENERATOR: every member
    # must reproduce the constants recovered independently from Weber's
    # notebooks.  If `_trigroup`'s algebra drifts, this catches it before
    # any geometry is built.  Schwarz H is included deliberately -- it is
    # not one of the rows built through `_trigroup`, so it is an
    # out-of-sample check on the formula.
    want = {'HT': (2, 3, 6, 0.5, 1.0 / 6.0),
            'SS': (4, 2, 4, 0.75, 1.0 / 6.0),
            'H2R': (3, 2, 6, 2.0 / 3.0, 0.125),
            'TR': (6, 3, 2, 5.0 / 6.0, 0.3)}
    bad = []
    for key, (r, s, t, expo, p) in want.items():
        sp = _SPECS[key]
        got_p = float(sp['a'])
        got_e = float(sp['terms'](got_p, sp['tau'])[0][1])
        if sp['trigroup'] != (r, s, t):
            bad.append('%s:rst' % key)
        if abs(got_e - expo) > 1e-12 or abs(got_p - p) > 1e-12:
            bad.append('%s:a=%.6f p=%.6f' % (key, got_e, got_p))
    # Schwarz H is (3,3,3): a = 2/3, p = 1/4, which is what this module's
    # own header records for the surface it has shipped all along.
    hr, hs = 3.0, 3.0
    h_e = (hr - 1.0) / hr
    h_p = (-hr - hs + hr * hs) / (2.0 * (hr - 1.0) * hs)
    if abs(h_e - 2.0 / 3.0) > 1e-12 or abs(h_p - _A0) > 1e-12:
        bad.append('H(3,3,3):a=%.6f p=%.6f vs shipped _A0=%.6f'
                   % (h_e, h_p, _A0))
    ok &= not bad
    print("hexagonal: triangle-group closed form reproduces all four "
          "members and Schwarz H %s"
          % ('OK' if not bad else 'FAIL ' + ','.join(bad)))

    # g = exp(sum c_k log theta11(z - s_k)) is single-valued on the torus
    # only if the exponents sum to zero, so a mistyped exponent in any
    # product row shows up here before it shows up as geometry.  Cheap,
    # and it covers every spec at once rather than the ones remembered.
    bad = [k for k, sp in _SPECS.items()
           if abs(sum(e for _s, e in sp['terms'](sp['a'], sp['tau'])))
           > 1e-12]
    ok &= not bad
    print("hexagonal: theta exponents sum to zero on all %d spec rows %s"
          % (len(_SPECS), 'OK' if not bad else 'FAIL ' + ','.join(bad)))

    # A transcribed constant that nothing re-derives is a constant
    # nobody can check.  F-RD(r)'s modulus was SOLVED rather than copied
    # -- Weber's notebook plots solper(a) without printing a value -- so
    # the gate re-runs that bisection from a bracket and requires it to
    # land on the stored number, and requires the period residual there
    # to vanish.
    want_t = float(np.imag(_SPECS['FRDR']['tau']))
    got_t = solve_spec_tau('FRDR', 0.10, 0.45)
    resid = abs(spec_period('FRDR', want_t))
    good = (got_t is not None and abs(got_t - want_t) < 1e-9
            and resid < 1e-10)
    ok &= good
    print("hexagonal: F-RD(r) modulus re-solves to %.16f (stored %.16f), "
          "period residual %.1e %s"
          % (got_t if got_t is not None else float('nan'), want_t, resid,
             'OK' if good else 'FAIL'))

    # F-RD's (a, tau) is a SOLVED PAIR -- the cubic member of the
    # tF-RD family, not the notebook's demo values -- so both solved
    # conditions are re-evaluated from the Weierstrass data.  Three
    # residuals at the stored point: Weber's period condition, the
    # cubic condition 2 x_m - c_u = 1/2, and the stored x_m itself;
    # plus a bracket check that tau is an actual root, not a flat spot.
    per0, xm0, cu0 = frd_geometry()
    t0 = float(np.imag(_SPECS['FRD_EXACT']['tau']))
    plo = frd_geometry(t=t0 - 0.01)[0]
    phi = frd_geometry(t=t0 + 0.01)[0]
    cubic = 2.0 * xm0 - cu0 - 0.5
    good = (abs(per0) < 1e-8 and plo * phi < 0.0
            and abs(cubic) < 1e-6 and abs(xm0 - _FRD_XM) < 1e-6)
    ok &= good
    print("hexagonal: F-RD cubic member -- period %.1e (sign change "
          "%s), 2*x_m - c_u - 1/2 = %.1e, x_m %.10f (stored %.10f) %s"
          % (per0, 'yes' if plo * phi < 0 else 'NO', cubic, xm0,
             _FRD_XM, 'OK' if good else 'FAIL'))

    # ...and the PATCH must agree with the declared planes, because the
    # word route projects the boundary onto them: if the stored member
    # drifted, the projection would silently bend the surface into the
    # declared cube rather than fail.  The mid-arc offsets of the raw
    # (unprojected) patch convict, and n = 181 is where they separate
    # cleanly: quadrature drift on the worst arc is 4.5e-3 there, while
    # the demo member a = 0.11 -- the pair this row used to ship, with
    # its 7% tetragonal cell -- measures 1.6e-2.  (At n = 121 the two
    # sit at 1.1e-2 and 1.7e-2, too close to gate on.)
    Pf = _spec_patch('FRD_EXACT', 181, 181)
    fcurves = dict(spec_curves('FRD_EXACT', Pf))
    fdecl = spec_declared_elements('FRD_EXACT', Pf)
    worst, worst_nm = 0.0, ''
    for nm, (kind, v, r) in fdecl.items():
        C = np.asarray(fcurves[nm], float)
        m = len(C)
        t_ = max(2, m // 5)
        gap = abs(float(np.median(C[t_:m - t_] @ v)) - r)
        if gap > worst:
            worst, worst_nm = gap, nm
    good = worst < 1.0e-2
    ok &= good
    print("hexagonal: F-RD raw patch sits on the declared mirrors "
          "(worst arc %s at %.1e) %s"
          % (worst_nm, worst, 'OK' if good else 'FAIL'))

    # The assembled cell must actually be the CUBE the label promises.
    Vf, Qf, nf, wf = spec_word_assemble('FRD_EXACT', _spec_patch(
        'FRD_EXACT', 60, 60))
    bbf = Vf.max(0) - Vf.min(0)
    good = (nf == 32 and abs(bbf[0] / bbf[2] - 1.0) < 1e-3
            and abs(bbf[1] / bbf[2] - 1.0) < 1e-3)
    ok &= good
    print("hexagonal: F-RD assembles a cubic cell %.6f x %.6f x %.6f "
          "(%d copies) %s"
          % (bbf[0], bbf[1], bbf[2], nf, 'OK' if good else 'FAIL'))

    # F-RD(r)'s wall offsets are SOLVED constants too, so they are
    # re-derived the same way, and the square-chamber residual is the
    # quarter-twist consistency check: c1 and c2 are measured
    # independently, and only the twist forces c2 = c1 - y0.
    ry0, rc1, rc2 = frdr_geometry()
    sq = rc2 - (rc1 - ry0)
    good = (abs(ry0 - _FRDR_Y0) < 1e-6 and abs(rc2 - _FRDR_C2) < 1e-6
            and abs(sq) < 1e-6)
    ok &= good
    print("hexagonal: F-RD(r) walls re-derive to y0 %.10f c2 %.10f "
          "(stored %.10f %.10f), square residual %.1e %s"
          % (ry0, rc2, _FRDR_Y0, _FRDR_C2, sq, 'OK' if good else 'FAIL'))

    # ...and the assembled cell must be the square tetragonal prism.
    Vr_, Qr_, nr_, wr_ = spec_word_assemble('FRDR', _spec_patch(
        'FRDR', 60, 60))
    bbr = Vr_.max(0) - Vr_.min(0)
    good = (nr_ == 8 and abs(bbr[0] / bbr[1] - 1.0) < 1e-3
            and abs(bbr[0] - 2.0 * _FRDR_C2) < 1e-3
            and abs(bbr[2] - 1.0) < 1e-6)
    ok &= good
    print("hexagonal: F-RD(r) assembles its tetragonal cell "
          "%.6f x %.6f x %.6f (%d copies) %s"
          % (bbr[0], bbr[1], bbr[2], nr_, 'OK' if good else 'FAIL'))

    # The box rows.  Every solved wall offset is re-derived and checked
    # against the arc's DECLARED plane, one probe point per arc -- five
    # residuals per row.  This is what convicts a wrong fourth branch
    # point: with the one-formula d this engine first shipped, the top
    # arcs of (+-+|-) and (+-+|+) sit 0.1-0.2 off any declared wall
    # (their planes were rotated 44.7 and 21.6 degrees), while at the
    # notebook's own qq1 every residual is under 2e-9.
    for bkey in ('BOX_1001', 'BOX_1010', 'BOX_1011'):
        probes = box_geometry(bkey)
        bsp = _SPECS[bkey]
        worst_b = 0.0
        for nm, (px1, px2) in probes.items():
            v = np.asarray(bsp['exact_planes'][nm], dtype=float)
            v = v / np.linalg.norm(v)
            r = float(bsp['exact_offsets'][nm])
            worst_b = max(worst_b, abs(px1 * v[0] + px2 * v[1] - r))
        Vb, Qb, nb_, wb_ = spec_word_assemble(bkey, _spec_patch(
            bkey, 60, 60))
        bbb = Vb.max(0) - Vb.min(0)
        xLb, xRb, yTb = _BOX_WALLS[bkey]
        # 5e-3, not 1e-3: only the boundary ARCS are projected onto
        # the declared walls, and (+-+|-)'s quadrature-polluted far
        # corner overhangs its y wall by 3.2e-3 at n = 60 (5.9e-3 at
        # 24, converging as the patch does).  The walls themselves are
        # gated at 1e-6 above; this check is about the assembly.
        good = (worst_b < 1e-6 and nb_ == 8
                and abs(bbb[0] - 2.0 * (xRb - xLb)) < 5e-3
                and abs(bbb[1] + 2.0 * yTb) < 5e-3
                and abs(bbb[2] - 1.0) < 1e-6)
        ok &= good
        print("hexagonal: %s walls re-derive onto the declared box "
              "(worst %.1e), cell %.4f x %.4f x %.4f (%d copies) %s"
              % (bkey, worst_b, bbb[0], bbb[1], bbb[2], nb_,
                 'OK' if good else 'FAIL'))

    # rPD, C(H) and Simoes-Batista: same recipe, same gate shape.  One
    # probe per boundary arc, re-derived from the Weierstrass data and
    # checked against the arc's DECLARED plane in full 3D (rPD's lids
    # live on x3).  The copy counts are gated by the word loop below;
    # here the geometry is convicted or acquitted.
    for wkey, expect in (('RPD', 12), ('CH', 12), ('SIMOES_BATISTA', 8)):
        wsp = _SPECS[wkey]
        probesw = spec_wall_probes(wkey)
        worst_w = 0.0
        for nm, (px1, px2, px3) in probesw.items():
            dnm = nm if nm in wsp['exact_planes'] else nm.split('#')[0]
            if dnm not in wsp['exact_planes']:
                continue
            v = np.asarray(wsp['exact_planes'][dnm], dtype=float)
            v = v / np.linalg.norm(v)
            r = float(wsp['exact_offsets'][dnm])
            worst_w = max(worst_w, abs(px1 * v[0] + px2 * v[1]
                                       + px3 * v[2] - r))
        Vw_, Qw_, nw_, ww_ = spec_word_assemble(wkey, _spec_patch(
            wkey, 60, 60))
        bbw = Vw_.max(0) - Vw_.min(0)
        good = (worst_w < 1e-6 and nw_ == expect
                and float(min(bbw) / max(bbw)) > 0.2)
        ok &= good
        print("hexagonal: %s walls re-derive onto the declared prism "
              "(worst %.1e), cell %.4f x %.4f x %.4f (%d copies) %s"
              % (wkey, worst_w, bbw[0], bbw[1], bbw[2], nw_,
                 'OK' if good else 'FAIL'))

    # ...then each member must build a converging minimal patch.
    for key in ('SS', 'H2R', 'TR', 'STESSMANN', 'RII', 'CH', 'I6',
                'FRD_EXACT', 'FRDR',
                'BOX_1001', 'BOX_1010', 'BOX_1011',
                'TRIPLY_COSTA', 'SIMOES_BATISTA',
                'TRIPLY_HORGAN', 'WEI_G4'):
        rows = []
        # 45/75 suits most rows.  A few need a finer pair -- at 45 the
        # Simoes-Batista patch is still coarse enough that its diameter
        # moves 5.2% to 75, which would fail the settling gate for being
        # under-resolved rather than wrong; by 60/90 it is at 1.6% and
        # falling.  Declaring that per row beats loosening the gate for
        # everyone.
        for n in _SPECS[key].get('test_res', (45, 75)):
            xs, _a, _b, ys, _c, _d = _spec_axes(key, n, n)
            P = _spec_patch(key, n, n)
            Pu = np.gradient(P, xs, axis=0)
            Pv = np.gradient(P, ys, axis=1)
            nn = np.cross(Pu, Pv)
            nn = nn / np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True),
                                 1e-300)
            E = np.sum(Pu * Pu, -1)
            F = np.sum(Pu * Pv, -1)
            G = np.sum(Pv * Pv, -1)
            L = np.sum(np.gradient(Pu, xs, axis=0) * nn, -1)
            M = np.sum(np.gradient(Pu, ys, axis=1) * nn, -1)
            N = np.sum(np.gradient(Pv, ys, axis=1) * nn, -1)
            den = 2.0 * (E * G - F * F)
            Hc = (E * N - 2.0 * F * M + G * L) / np.where(
                np.abs(den) < 1e-300, 1e-300, den)
            fl = P.reshape(-1, 3)
            diam = float(np.linalg.norm(fl.max(0) - fl.min(0)))
            k = max(4, n // 8)
            sv = np.linalg.svd(fl - fl.mean(0), compute_uv=False)
            rows.append((diam,
                         float(np.median(np.abs(Hc[k:-k, k:-k]))) * diam,
                         float(sv[2] / sv[0])))
        (d0, h0, n0), (d1, h1, n1) = rows
        # a PLANE is minimal, so non-planarity is gated too -- see the
        # note on the CLP curvature check above
        # The |H| ceiling is 0.20, not 2e-2: R-II and I-6 legitimately
        # sit near the shipped rPD row's 0.195 at this resolution, and a
        # tighter bound would fail them for being large rather than for
        # being wrong.  What actually convicts is h1 < h0 -- falling --
        # together with the diameter settling and non-planarity.
        good = (abs(d1 - d0) / max(d1, 1e-30) < 0.05 and h1 < h0
                and h1 < 0.20 and n1 > 0.05)
        ok &= good
        print("hexagonal: %s diam %.4f -> %.4f, med|H|*d %.2e -> %.2e, "
              "nonplanar %.4f %s"
              % (key, d0, d1, h0, h1, n1, 'OK' if good else 'FAIL'))

    # Every fundamental-piece row must GROW under Reflections, and grow
    # to a clean surface.  Two of them did not until the generator
    # subset was chosen at the requested depth -- R-II and Stessmann,
    # whose full generator sets produce overlapping copies while proper
    # subsets tile.  Gating growth here stops a future change quietly
    # returning them to a bare patch.
    # Rows that assemble cells through the word route (F-RD, F-RD(r),
    # the boxes, rPD, C(H), Simoes-Batista) are no longer here: like
    # H'-T they never reach `spec_reflect_tile`.
    bad = []
    for key in ('SS', 'H2R', 'TR', 'STESSMANN', 'RII', 'I6',
                'TRIPLY_COSTA'):
        P = _spec_patch(key, 40, 40)
        base = (P.shape[0] - 1) * (P.shape[1] - 1)
        Vr, Qr = spec_reflect_tile(key, P, 2)
        if len(Qr) <= base or not _orbit_ok(np.asarray(Vr), Qr):
            bad.append('%s:%d/%d' % (key, len(Qr), base))
    ok &= not bad
    print("hexagonal: all 7 fundamental-piece rows tile under "
          "Reflections %s" % ('OK' if not bad else 'FAIL ' + ','.join(bad)))

    # Schoen H'-T does NOT assemble, and the gate records why rather
    # than just asserting the fallback.  Its reflection group closes on
    # a rank-3 lattice that is correctly hexagonal, so the Weierstrass
    # data and the boundary classification are both right -- but the
    # resulting cell is TWO PIECES: the main body ends at x = -0.318 and
    # a 7020-vertex stray begins at -0.313, a gap of 0.005, which is
    # 0.4% of the cell span and not a lattice vector.  That is a
    # misplaced copy, not a weld tolerance (it is two pieces at every
    # tolerance from 1e-5 to 4e-4 of the span).
    #
    # This shipped once, looking plausible, because `_assembly_ok` had
    # no component count despite its docstring claiming one.  Both halves
    # are checked here: the lattice must still come out hexagonal, and
    # the assembly must still be REFUSED, so that a future fix to the
    # copy placement shows up as a failure here rather than silently.
    P = _spec_patch('HT', 70, 70)
    gens, kinds = spec_generators('HT', P)
    built = _assemble(P, gens=gens)
    good = built is not None
    if good:
        _Vv, _Qq, B = built
        a, b, c = B[1], B[2], B[0]
        la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        ang = math.degrees(math.acos(
            float(np.dot(a, b)) / max(la * lb, 1e-30)))
        perp = max(abs(float(np.dot(c, a))), abs(float(np.dot(c, b))))
        good = (abs(la / lb - 1.0) < 1e-3 and perp < 1e-9
                and min(abs(ang - 60.0), abs(ang - 120.0)) < 0.5)
        ok &= good
        print("hexagonal: H'-T lattice |a|/|b| %.6f, angle %.3f deg, "
              "c.a/c.b %.1e %s"
              % (la / lb, ang, perp, 'OK' if good else 'FAIL'))
    else:
        ok = False
        print("hexagonal: H'-T lattice FAIL (_assemble declined)")

    # ...and H'-T no longer ships the bare piece, because the cell-word
    # route reaches it where `_assemble` could not.  This assertion used
    # to demand the OPPOSITE -- that the assembly stay refused, so that a
    # future fix would surface here rather than slip by.  It has surfaced
    # here.  The check is inverted rather than deleted: the row must now
    # produce MORE than its patch, in one piece and with no over-shared
    # edge, and the copy count is gated separately against Evolver.
    V, faces = spec_build('HT', 1, 60, 1.0, 0.0)
    Q = np.asarray([f for f in faces if len(f) == 4])
    over = _over_shared(Q) if len(Q) == len(faces) and len(Q) else -1
    npatch = len(_spec_patch('HT', 60, 60).reshape(-1, 3))
    good = (over == 0 and np.all(np.isfinite(V)) and len(V) > npatch)
    ok &= good
    print("hexagonal: H'-T assembles its cell (%d verts > patch %d), "
          "over-shared %d %s"
          % (len(V), npatch, over, 'OK' if good else 'FAIL'))

    # The component gate must CONVICT, not merely exist: every assembled
    # row has to come out in one piece.
    bad = []
    for key in ('H', 'CLP'):
        Vv, ff = (h_build(1, 40, 1.0, 0.0) if key == 'H'
                  else spec_build('CLP', 1, 40, 1.0, 0.0))
        Vv = np.asarray(Vv)
        par = list(range(len(Vv)))

        def _f(i, _p=par):
            while _p[i] != i:
                _p[i] = _p[_p[i]]
                i = _p[i]
            return i

        for face in ff:
            r0 = _f(int(face[0]))
            for j in range(1, len(face)):
                rj = _f(int(face[j]))
                if rj != r0:
                    par[rj] = r0
        n = len({_f(int(i)) for face in ff for i in face})
        if n != 1:
            bad.append('%s:%d' % (key, n))
    ok &= not bad
    print("hexagonal: assembled cells are connected %s"
          % ('OK' if not bad else 'FAIL ' + ','.join(bad)))

    # ...and the rejector itself must not be vacuous: it has to ACCEPT
    # the two assemblies that are known to be right.  Without this the
    # gate above would pass just as well if `_assembly_ok` returned
    # False unconditionally.
    good = (_assembly_ok(*h_build(1, 40, 1.0, 0.0))
            and _assembly_ok(*spec_build('CLP', 1, 40, 1.0, 0.0)))
    ok &= good
    print("hexagonal: the assembly rejector still accepts H and CLP %s"
          % ('OK' if good else 'FAIL'))

    # The conjugate.  It is a different surface, not a re-view of the
    # same one, so it gets its own check: the page says it "usually
    # lacks the horizontal straight lines but has vertical symmetry
    # planes instead", and that is exactly what the boundary
    # classification must show -- the edges that are STRAIGHT on the
    # original coming out planar here, and the top edge going the other
    # way.  If that ever inverts, the associate angle has been applied
    # in the wrong direction and the "conjugate" is the original again.
    Po = _spec_patch('CLP', 60, 60)                     # original
    Pc = _spec_patch('CLP', 60, 60, theta=0.0)          # conjugate
    co = dict(spec_curves('CLP', Po))
    cc = dict(spec_curves('CLP', Pc))
    swapped = 0
    for nm in ('y=0#0', 'y=0#1', 'x=0'):
        so = _classify(co[nm])[0]
        sc = _classify(cc[nm])[0]
        if so < 1e-3 and sc > 1e-2:
            swapped += 1
    top_o = _classify(co['y=1'])[0]
    top_c = _classify(cc['y=1'])[0]
    good = swapped == 3 and top_o > 1e-3 and top_c < 1e-6
    ok &= good
    print("hexagonal: CLP conjugate swaps its symmetries -- %d of 3 "
          "straight edges become planar, top edge %.0e -> %.0e %s"
          % (swapped, top_o, top_c, 'OK' if good else 'FAIL'))

    Vc, fc_ = spec_build('CLP', 1, 40, 1.0, 0.0, 'UNIT')
    ec = {}
    for f in fc_:
        for i in range(len(f)):
            x, y = int(f[i]), int(f[(i + 1) % len(f)])
            k = (x, y) if x < y else (y, x)
            ec[k] = ec.get(k, 0) + 1
    overc = sum(1 for c in ec.values() if c > 2)
    good = len(fc_) > 0 and overc == 0
    ok &= good
    # A triply periodic minimal surface is CONNECTED.  This is the
    # check that caught three of the five arrangements being wrong --
    # they were manifold and looked plausible, and still fell into two
    # or three pieces, which no TPMS does.
    par = list(range(len(Vc)))

    def _find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for f in fc_:
        r = _find(int(f[0]))
        for x in f[1:]:
            t = _find(int(x))
            if t != r:
                par[t] = r
    ncomp = len({_find(i) for i in range(len(Vc))})
    good = good and ncomp == 1
    ok &= ncomp == 1
    print("hexagonal: CLP unit %d verts %d faces, over-shared %d, "
          "components %d %s"
          % (len(Vc), len(fc_), overc, ncomp, 'OK' if good else 'FAIL'))

    # The cache in front of spec_build must notice CLP's moduli, which
    # are module state rather than arguments.  A cache keyed on the
    # signature alone would hand back the previous surface after the
    # modulus changed -- silently, and looking perfectly reasonable.
    clp_params(2.0, 0.15)
    Va, _ = spec_build('CLP', 1, 40, 2.0, 0.0, 'UNIT')
    clp_params(0.4, 0.15)
    Vb, _ = spec_build('CLP', 1, 40, 2.0, 0.0, 'UNIT')
    clp_params(2.0, 0.15)
    Vc, _ = spec_build('CLP', 1, 40, 2.0, 0.0, 'UNIT')
    ba = np.asarray(Va, float).max(0) - np.asarray(Va, float).min(0)
    bb = np.asarray(Vb, float).max(0) - np.asarray(Vb, float).min(0)
    moved = float(np.max(np.abs(ba - bb)))
    back = float(np.max(np.abs(np.asarray(Va, float)
                               - np.asarray(Vc, float))))
    good = moved > 1e-6 and back < 1e-12
    ok &= good
    print("hexagonal: changing the modulus invalidates the cache "
          "(bbox moves %.4f) and returning to it hits again (%.1e) %s"
          % (moved, back, 'OK' if good else 'FAIL'))

    # The cell-word route.  Three things are asserted, and the copy
    # count is an EQUALITY because it is the order of the transform set
    # Brakke's own word generates -- 16 for SSadj's "dcba", confirmed by
    # running his datafile in Evolver 2.70.  A different number means the
    # letters have been re-pointed at the wrong curves, which is a
    # different surface, not a slightly worse mesh.
    for key in sorted(k for k in _SPECS if _SPECS[k].get('words')):
        want, source = _WORD_COPIES[key]
        rows = []
        good = True
        for n in (60, 120):
            Pw = _spec_patch(key, n, n)
            got = spec_word_assemble(key, Pw)
            if got is None:
                good = False
                rows.append("n=%d FAILED" % n)
                continue
            Vw, Qw, ncopy, word = got
            bb = Vw.max(0) - Vw.min(0)
            rows.append("n=%d %d copies %.4f x %.4f x %.4f"
                        % (n, ncopy, bb[0], bb[1], bb[2]))
            good = good and ncopy == want
        ok &= good
        print("hexagonal: %s cell word %r -> %s (%s %d) %s"
              % (key, _SPECS[key]['words'][0], "; ".join(rows), source,
                 want, 'OK' if good else 'FAIL'))

    # The period lattice, computed from the Weierstrass data.  H'-T's
    # z period must be exactly the height of the cell its word builds --
    # two completely independent routes to the same number, one an
    # integral around a torus cycle and the other a reflection group.
    p1, p2 = spec_periods('HT', n=8000)
    Vh, Qh, _n, _w = spec_word_assemble('HT', _spec_patch('HT', 60, 60))
    hz = float((Vh.max(0) - Vh.min(0))[2])
    err = abs(float(np.linalg.norm(p1)) - hz)
    good = (abs(p1[0]) < 1e-9 and abs(p1[1]) < 1e-9 and err < 1e-6
            and float(np.linalg.norm(p2)) > 1e-3)
    ok &= good
    print("hexagonal: H'-T period (%.6f, %.6f, %.6f) vs cell height "
          "%.6f (diff %.1e) %s"
          % (p1[0], p1[1], p1[2], hz, err, 'OK' if good else 'FAIL'))

    # ==================================================================
    # The registry gate: EVERY row, the same tells, no hand-picked list.
    #
    # Eight of the twenty-one exact-Weierstrass rows shipped wrong at
    # some point, and every automated check passed them the whole time
    # -- each was caught by a person opening the row in Blender.  The
    # tells that eventually convicted them (the closure tell, the
    # wall-residual probes, the cell-vs-label measurement) were then
    # applied only to the rows being fixed.  This gate runs them over
    # every row in `_SPECS` plus Schwarz H, so a row nobody has looked
    # at gets the same scrutiny as the ones somebody has.
    #
    # Four checks, each applied where the row's kind admits it:
    #
    #   1. CLOSURE.  `spec_build` at Reflections depth 1 and 3.  Three
    #      states, and they are different facts: CLOSED (face count
    #      depth-inert ABOVE the bare patch -- a cell), BARE (depth-
    #      inert AT the patch count -- no generators at all, which is
    #      Lidinoid, not closure), GROWS (a verified partial reflection
    #      orbit -- the fundamental-piece rows).  A column shows as
    #      growth with min(bbox)/max(bbox) collapsing; `_fit` normalises
    #      the LONGEST axis, so a column reads as the other axes
    #      shrinking, never as one growing.
    #   2. LATTICE vs LABEL.  A row `surface_class` calls CUBIC must
    #      measure a cube; one it calls anything else must not.  F-RD
    #      is the cautionary case: it shipped for months labelled cubic
    #      while its cell measured 1.074 : 1.074 : 1.
    #   3. WALLS.  Every row that declares `exact_planes` gets its
    #      probe residuals gated -- not just the rows that were fixed.
    #   4. LABEL HONESTY.  A row that does not close must say
    #      "fundamental piece" in its label, and a row that closes must
    #      not -- so a regression cannot quietly ship a column under a
    #      cell's name, and a fix cannot quietly ship under a
    #      fundamental-piece disclaimer (the H'-T precedent: when the
    #      cell-word route reached it, the old assertion surfaced the
    #      fix instead of letting it slip by).
    #
    # The expected-state table is asserted EQUAL to the spec list, so a
    # future row cannot be added without declaring its state here.
    _EXPECT_STATE = {
        'H': 'CLOSED', 'CLP': 'CLOSED', 'HT': 'CLOSED', 'SS': 'CLOSED',
        'H2R': 'CLOSED', 'TR': 'CLOSED', 'RII': 'CLOSED', 'CH': 'CLOSED',
        'RPD': 'CLOSED', 'FRD_EXACT': 'CLOSED', 'FRDR': 'CLOSED',
        'BOX_1001': 'CLOSED', 'BOX_1010': 'CLOSED', 'BOX_1011': 'CLOSED',
        'SIMOES_BATISTA': 'CLOSED',
        'CLP_HANDLE': 'GROWS', 'I6': 'GROWS', 'STESSMANN': 'GROWS',
        # The triply periodic Costa and Horgan close on their declared
        # walls and diagonal half-turn (16 copies, tetragonal cell);
        # Wei g4 closes on its declared box word (8 copies, cell
        # 0.778 : 0.832 : 1) at every resolution.
        'TRIPLY_COSTA': 'CLOSED', 'TRIPLY_HORGAN': 'CLOSED',
        'WEI_G4': 'CLOSED',
        # closed by rotoreflection + translation, NOT by reflection --
        # see `lidinoid_assembly`; was BARE until that route existed
        'LIDINOID': 'CLOSED',
    }
    try:
        from .surface_class import SURFACE_CLASS as _SC
    except ImportError:
        from surface_class import SURFACE_CLASS as _SC
    miss = sorted((set(_SPECS) | {'H'}) ^ set(_EXPECT_STATE))
    good = not miss
    ok &= good
    print("hexagonal: registry gate covers every spec row (%d) %s"
          % (len(_EXPECT_STATE), 'OK' if good else 'FAIL ' + ','.join(miss)))

    _NRES = 36
    # Per-row state resolution (none needed since Wei g4 moved to its
    # declared walls: its measured generators used to close only from
    # n = 48 up).
    _NRES_ROW = {}
    for key in sorted(_EXPECT_STATE):
        nres = _NRES_ROW.get(key, _NRES)
        if key == 'H':
            V1, F1 = h_build(1, nres, 1.0, 0.0)
            V3, F3 = h_build(3, nres, 1.0, 0.0)
            pf = (max(24, nres) - 1) * (max(48, 2 * nres) - 1)
            label = "Schwarz H (exact, hexagonal)"
        else:
            V1, F1 = spec_build(key, 1, nres, 1.0, 0.0)
            V3, F3 = spec_build(key, 3, nres, 1.0, 0.0)
            pf = (max(24, nres) - 1) ** 2
            label = _SPECS[key]['label']
        V1, V3 = np.asarray(V1, float), np.asarray(V3, float)
        b1 = V1.max(0) - V1.min(0)
        b3 = V3.max(0) - V3.min(0)
        a1 = float(min(b1) / max(b1)) if max(b1) > 0 else 0.0
        a3 = float(min(b3) / max(b3)) if max(b3) > 0 else 0.0
        f1, f3 = len(F1), len(F3)
        if f3 == f1 and f1 > pf:
            state = 'CLOSED'
        elif f3 <= pf:
            state = 'BARE'
        elif f3 > f1:
            state = 'GROWS'
        else:
            state = 'SHRANK'                     # always wrong
        fp = 'fundamental piece' in label
        good = state == _EXPECT_STATE[key]
        # 4. the label must state what the build does
        good &= fp == (state != 'CLOSED')
        # a GROWS row must grow a SURFACE: the orbit stays verified by
        # `spec_reflect_tile`, and the aspect must not collapse toward a
        # column (the honest worst today is Triply Periodic Costa's
        # 0.35, a stack of storeys, and it says fundamental piece).
        if state == 'GROWS':
            good &= a3 > 0.2
        # 2. the assembled cell against the classification.  Only a
        # CLOSED row has a cell to measure; the fundamental-piece rows
        # have nothing to check the label against, which is a fact
        # about them worth keeping true (their genus is None in
        # surface_class for the same reason).
        cls = _SC.get(key, (None,))[0]
        good &= cls is not None
        cube = ''
        if state == 'CLOSED' and cls is not None:
            r = np.sort(b1)
            dev = 1.0 - float(r[0] / r[2])
            if cls == 'CUBIC':
                good &= dev < 5e-3               # F-RD's bug was 0.074
            else:
                good &= dev > 5e-2               # ...and must not BE a cube
            if cls == 'TETRAGONAL':              # two equal axes -- the
                # unique one may be the longest (Horgan's 2 : 1.05) or
                # the shortest, so test the closer pair
                rr = np.sort(b1)
                good &= min(abs(float(rr[1] / rr[0]) - 1.0),
                            abs(float(rr[2] / rr[1]) - 1.0)) < 2e-3
            cube = ' cell %.4f:%.4f:%.4f %s' % (
                b1[0] / max(b1), b1[1] / max(b1), b1[2] / max(b1), cls)
        ok &= good
        print("hexagonal: gate %-14s %-6s faces %5d->%5d (patch %4d) "
              "asp %.3f->%.3f%s %s"
              % (key, state, f1, f3, pf, a1, a3, cube,
                 'OK' if good else 'FAIL'))

    # 3a. Wall residuals for every row that declares planes AND solved
    # offsets: one probe per arc, gated at 1e-6 (all measure under
    # 2e-9 today), with arcs sharing one solved wall agreeing to 1e-8
    # -- the redundant-arc closure that convicted the wrong Box branch
    # point.
    for key in sorted(k for k in _SPECS
                      if _SPECS[k].get('exact_planes')
                      and _SPECS[k].get('exact_offsets')):
        sp = _SPECS[key]
        probes = spec_wall_probes(key)
        worst, spread = 0.0, 0.0
        walls = {}
        for nm, p in probes.items():
            dnm = nm if nm in sp['exact_planes'] else nm.split('#')[0]
            if dnm not in sp['exact_planes'] or dnm not in sp['exact_offsets']:
                continue
            v = np.asarray(sp['exact_planes'][dnm], dtype=float)
            v = v / np.linalg.norm(v)
            d = float(np.dot(v, np.asarray(p[:3], dtype=float)))
            worst = max(worst, abs(d - float(sp['exact_offsets'][dnm])))
            walls.setdefault((tuple(np.round(v, 9)),
                              round(float(sp['exact_offsets'][dnm]), 9)),
                             []).append(d)
        for ds in walls.values():
            if len(ds) > 1:
                spread = max(spread, max(ds) - min(ds))
        good = worst < 1e-6 and spread < 1e-8
        ok &= good
        print("hexagonal: gate %-14s walls  worst %.1e, redundant-arc "
              "spread %.1e %s" % (key, worst, spread,
                                  'OK' if good else 'FAIL'))

    # 3b. Rows with declared planes but MEASURED offsets (the trigroup
    # rows and R-II) have no solved constant to probe against, so the
    # check is the two quadratures against each other: the 1D path
    # integral must land where the 2D patch's own boundary curve sits,
    # in the declared normal direction, and the gap must FALL with the
    # patch grid -- quadrature drift, not structure.  This is the check
    # that convicts a wrong plane: the Box rows' rotated walls measured
    # 0.1-0.2 here, two orders above the gate.
    #
    # Two limits of this gate, recorded so nobody mistakes it for more:
    # the trigroup LID planes (normal (0,0,1)) are tautological -- on
    # these rows the height coordinate IS Re(z), so the lids sit at 0
    # and 1/2 by construction and no probe can find them wrong; and a
    # single arc on a free plane has nothing independent against it, so
    # only the NORMAL direction is verified here, never the placement.
    for key in sorted(k for k in _SPECS
                      if _SPECS[k].get('exact_planes')
                      and not _SPECS[k].get('exact_offsets')):
        sp = _SPECS[key]
        probes = spec_wall_probes(key)
        worsts = []
        for n in (61, 91):
            P = _spec_patch(key, n, n)
            curves = dict(spec_curves(key, P))
            w = 0.0
            for nm, p in probes.items():
                dnm = nm if nm in sp['exact_planes'] else nm.split('#')[0]
                if dnm not in sp['exact_planes']:
                    continue
                cnm = nm if nm in curves else dnm
                if cnm not in curves:
                    continue
                v = np.asarray(sp['exact_planes'][dnm], dtype=float)
                v = v / np.linalg.norm(v)
                C = np.asarray(curves[cnm], dtype=float)
                m = len(C)
                t_ = max(2, m // 5)
                med = float(np.median(C[t_:m - t_] @ v))
                w = max(w, abs(med - float(np.dot(
                    v, np.asarray(p[:3], dtype=float)))))
            worsts.append(w)
        good = worsts[1] < 2e-2 and worsts[1] < worsts[0] * 1.05
        ok &= good
        print("hexagonal: gate %-14s walls  probe-vs-patch %.1e -> %.1e "
              "(falling) %s" % (key, worsts[0], worsts[1],
                                'OK' if good else 'FAIL'))

    # ...and R-II's two horizontal arcs are declared to be the SAME
    # mirror x = 0 -- two independent path integrals onto one plane, the
    # only redundant pair among the measured-offset rows.
    pr = spec_wall_probes('RII')
    d0 = float(pr['y=0#0'][0])
    d1 = float(pr['y=1#0'][0])
    good = abs(d0 - d1) < 1e-8
    ok &= good
    print("hexagonal: gate RII same-mirror arcs agree %.6f vs %.6f "
          "(diff %.1e) %s" % (d0, d1, abs(d0 - d1),
                              'OK' if good else 'FAIL'))

    # The TPMS_EXACT registry itself.  Every row must be classified in
    # `surface_class`, and every row must have a verification home: the
    # spec rows and Schwarz H are gated above, PGD in `weierstrass`, the
    # Evolver-cell rows and the relaxation/conjugate-Plateau rows in
    # `plateau`.  An unknown key fails, so a future row cannot ship
    # without declaring where it is verified.
    try:
        from .tpms import TPMS_EXACT as _TE
        from .fecells import FE_CELLS as _FE
    except ImportError:
        from tpms import TPMS_EXACT as _TE
        from fecells import FE_CELLS as _FE
    _PLATEAU_GATED = {'R3_RING', 'I8_RING', 'I9_RING', 'GW_CONJ',
                      'HT_HR_CONJ', 'TR_HT_CONJ', 'HR_TR_CONJ',
                      'TWP_CONJ'}
    unclass = sorted(set(_TE) - set(_SC))
    orphan = sorted(set(_TE) - set(_SPECS) - set(_FE) - {'H', 'PGD'}
                    - _PLATEAU_GATED)
    good = not unclass and not orphan
    ok &= good
    print("hexagonal: TPMS_EXACT registry %d rows, all classified and "
          "all with a verification home %s"
          % (len(_TE), 'OK' if good else
             'FAIL unclassified=%s orphan=%s' % (unclass, orphan)))

    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("hexagonal self-test failed")
