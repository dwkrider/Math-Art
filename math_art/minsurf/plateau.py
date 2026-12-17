# Plateau solver: discrete area minimization.
#
# Part of the Math Art minimal-surface engine (`math_art/minsurf/`), split
# out of the former single-file `minimal_surface_toolkit.py`.  Numpy only --
# no `bpy` -- so the whole engine imports and self-tests headlessly; the
# registered Blender operators stay in the flat `minimal_surface_toolkit.py`
# front-end.
#
# A Plateau-problem solver: pin one or two boundary curves and minimize
# area by cotangent-Laplacian iteration solved with conjugate gradients --
# a lightweight take on what Brakke's Surface Evolver does.  Includes the
# "minimal surface spanning a circle and a torus knot" construction.
#
# References:
#   J. Plateau, "Statique experimentale et theorique des liquides" (1873).
#   U. Pinkall and K. Polthier, "Computing discrete minimal surfaces and
#       their conjugates", Experimental Mathematics 2(1) (1993).
#   K. A. Brakke, "The Surface Evolver", Experimental Mathematics 1(2)
#       (1992).
#   H. Seifert, "Ueber das Geschlecht von Knoten", Math. Annalen 110
#       (1934); visualization after J. J. van Wijk and A. M. Cohen, IEEE
#       TVCG 12(4) (2006).

import itertools
import math
import re
from collections import defaultdict

import numpy as np

try:
    from ..solver import cotan as _sc
    from ..solver import descent as _sd
    from ..solver import collide as _scol
except ImportError:                      # flat (path-based) headless import
    from solver import cotan as _sc
    from solver import descent as _sd
    from solver import collide as _scol

TAU = 2.0 * math.pi
SQRT3 = math.sqrt(3.0)


# ==========================================================================
# 3. Plateau solver (area minimization with pinned boundaries)
# ==========================================================================

def resample_loop(pts, m):
    """Uniform-arclength resample of a closed polyline (k,3) -> (m,3)."""
    pts = np.asarray(pts, dtype=np.float64)
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    closed = np.vstack([pts, pts[:1]])
    t = np.linspace(0.0, total, m, endpoint=False)
    out = np.empty((m, 3))
    j = 0
    for i, ti in enumerate(t):
        while s[j + 1] < ti:
            j += 1
        f = (ti - s[j]) / max(s[j + 1] - s[j], 1e-12)
        out[i] = closed[j] * (1 - f) + closed[j + 1] * f
    return out


def resample_loop_corners(pts, m, angle=25.0, corners=None):
    """`resample_loop` that keeps the polyline's sharp vertices as samples.

    A uniform-arclength resample almost never lands a sample ON a corner
    of the input polyline -- it misses by up to half a sample spacing --
    and for the Evolver cells that is not a cosmetic loss: the recorded
    boundary's corners lie exactly on the symmetry axes where up to
    eight copies of the patch meet, so a re-span that cuts the corner
    opens a small polygonal hole around every image of that axis.
    Measured across the shipped collection at the runtime resolution,
    about two thirds of the cells had such pinholes, extent 3-20% of a
    sample spacing's worth of geometry (0.03-0.2 absolute), all centred
    on corner images.

    So: resample uniformly, then move the nearest sample of each sharp
    vertex (turning angle above `angle` degrees) onto that vertex
    exactly.  Every copy of the patch contains the transformed corner
    point, and the copies weld shut around the axis again.  Smooth
    loops have no sharp vertices and come out identical to
    `resample_loop`.

    `corners` names further input indices to keep whatever their angle:
    the exact corners `snap_loop_to_symmetry` reinserts, which can meet
    at a shallow turn.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    n = len(pts)
    if n < 3 or m < 3:
        return resample_loop(pts, m)
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= 0.0:
        return resample_loop(pts, m)
    va = pts - np.roll(pts, 1, axis=0)
    vb = np.roll(pts, -1, axis=0) - pts
    na = np.linalg.norm(va, axis=1)
    nb = np.linalg.norm(vb, axis=1)
    ok = (na > 1e-12) & (nb > 1e-12)
    cosang = np.ones(n)
    cosang[ok] = np.einsum('ij,ij->i', va[ok], vb[ok]) / (na[ok] * nb[ok])
    sharp = np.nonzero(cosang < math.cos(math.radians(angle)))[0]
    if corners is not None:
        # the exact corners claim their samples first
        forced = np.unique(np.asarray(corners, dtype=int) % n)
        sharp = np.concatenate([forced, np.setdiff1d(sharp, forced)])
    t = np.linspace(0.0, total, m, endpoint=False)
    taken = set()
    for i in sharp:
        j = int(np.argmin(np.minimum(np.abs(t - s[i]),
                                     total - np.abs(t - s[i]))))
        if j in taken:
            continue
        t[j] = s[i]
        taken.add(j)
    t = np.sort(t % total)
    closed = np.vstack([pts, pts[:1]])
    out = np.empty((m, 3))
    for a in range(3):
        out[:, a] = np.interp(t, s, closed[:, a])
    return out


def _involution_fixed_sets(lets, reach):
    """Fixed sets of the group's involutions, as (foot, projector).

    An involution of a space group -- a mirror, a half-turn, a point
    inversion -- fixes a plane, a line or a point, and that set is
    where copies of a fundamental patch meet: a mirror's plane holds
    the arc the patch shares with its reflection, a half-turn's axis
    the straight edge it shares with its turned copy.  The projector
    onto the set is `foot + P @ (x - foot)`, `P` the orthogonal
    projector onto its directions and `foot` its point nearest the
    origin.  Elements are walked out to translation `reach`.
    """
    sets, seen = [], set()
    eye = np.eye(3)
    for M in _group_elements(lets, tmax=reach):
        R, t = M[:3, :3], M[:3, 3]
        if np.allclose(R, eye, atol=1e-9):
            continue
        if not np.allclose(R @ R, eye, atol=1e-9):
            continue
        if not np.allclose(R @ t + t, 0.0, atol=1e-9):
            continue                    # a glide or screw: no fixed set
        A = R - eye
        p0 = np.linalg.lstsq(A, -t, rcond=None)[0]
        _u, s, vt = np.linalg.svd(A)
        N = vt[s < 1e-9]
        P = N.T @ N if len(N) else np.zeros((3, 3))
        foot = p0 - P @ p0
        key = (len(N), tuple(np.round(foot, 6)), tuple(np.round(P.ravel(), 6)))
        if key in seen:
            continue
        seen.add(key)
        sets.append((foot, P))
    return sets


def _meet(sets, ks, x, iters=200):
    """The point of the intersection of fixed sets `ks` nearest `x`
    (alternating projection, exact for affine sets that meet), or None
    when they do not meet."""
    y = np.asarray(x, dtype=float)
    for _ in range(iters):
        y0 = y
        for k in ks:
            f, P = sets[k]
            y = f + P @ (y - f)
        if float(np.linalg.norm(y - y0)) < 1e-14:
            break
    for k in ks:
        f, P = sets[k]
        if float(np.linalg.norm(f + P @ (y - f) - y)) > 1e-9:
            return None
    return y


def snap_loop_to_symmetry(loop, lets, tol=None):
    """Put a recorded boundary loop exactly on its symmetry elements.

    The datafile cells' boundary loops are Evolver's relaxed boundary,
    resampled at the bake -- and the bake's uniform resample cut the
    corners, exactly as `resample_loop_corners` describes for the
    runtime one, but one step earlier, where no later resample can get
    them back: the corner sample is simply not in the recorded loop.
    Neovius N26's loop runs along the y = 0 mirror, turns onto the
    x = z mirror and comes back, and both turns -- the points on the
    line y = 0, x = z where four copies of the patch meet -- are cut,
    one of them by a sample 0.0085 off the mirror altogether.  Every
    image of those corners is then a pinhole in the assembled cell;
    Schoen I-8's rosettes, cut at their half-turn axes, likewise.

    So the loop is snapped onto the fixed sets of the group's
    involutions (`_involution_fixed_sets`): every sample within `tol`
    of a mirror plane, half-turn axis or inversion centre is projected
    onto it (onto their intersection, when on several); a stretch of
    samples on none, between a stretch on one set and a stretch on
    another, is replaced by the exact corner where the two sets meet;
    and two consecutive samples on different sets get that corner
    inserted between them.  A corner is only placed when it lies
    within a few samples of where the loop turns, so a genuinely free
    stretch of boundary is left as it was.

    Returns `(loop, corners)`: the new loop (open, no repeated closing
    point) and the indices of its exact corners, for
    `resample_loop_corners(..., corners=)` to keep.
    """
    P = np.asarray(loop, dtype=float)
    if len(P) > 1 and np.allclose(P[0], P[-1]):
        P = P[:-1]
    n = len(P)
    if n < 4 or not lets:
        return P, []
    span = float(np.max(P.max(0) - P.min(0)))
    if span <= 1e-12:
        return P, []
    if tol is None:
        tol = 1e-4 * span
    reach = 2.0 * float(np.max(np.linalg.norm(P, axis=1))) + span
    lets = {k: np.asarray(v, dtype=float) for k, v in lets.items()}
    sets = _involution_fixed_sets(lets, reach)
    if not sets:
        return P, []
    dist = np.stack([np.linalg.norm(f + (P - f) @ Pr.T - P, axis=1)
                     for f, Pr in sets], axis=1)          # (n, nsets)
    on = [set(np.nonzero(dist[i] < tol)[0].tolist()) for i in range(n)]
    if not any(on):
        return P, []
    seg = float(np.median(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)))
    reach_c = 3.0 * seg

    def corner(a_sets, b_sets, near):
        best = None
        for ka in a_sets:
            for kb in b_sets:
                if ka == kb:
                    continue
                y = _meet(sets, (ka, kb), near)
                if y is None:
                    continue
                d = float(np.min(np.linalg.norm(near_pts - y, axis=1)))
                if d <= reach_c and (best is None or d < best[0]):
                    best = (d, y)
        return None if best is None else best[1]

    # Walk the loop from a labelled sample, so every unlabelled stretch
    # has a labelled sample on both sides.
    s0 = next(i for i in range(n) if on[i])
    order = [(s0 + i) % n for i in range(n)]
    out, cflag, src = [], [], []     # src: walk position, -1 if inserted
    i = 0
    while i < n:
        a = order[i]
        if not on[a]:
            i += 1
            continue
        if len(on[a]) == 1:
            f, Pr = sets[next(iter(on[a]))]
            y = f + Pr @ (P[a] - f)
        else:
            y = _meet(sets, sorted(on[a]), P[a])
            if y is None:
                y = P[a]
        out.append(y)
        src.append(i)
        cflag.append(False)
        # what follows: a stretch of unlabelled samples, then b
        j = i + 1
        while j < n and not on[order[j]]:
            j += 1
        gap = [order[q] for q in range(i + 1, j)]
        b = order[j % n] if j < n else order[0]
        if on[a] & on[b]:
            k = min(on[a] & on[b])
            f, Pr = sets[k]
            for q, g in enumerate(gap):
                src.append(i + 1 + q)
                # only a sample already close to the set is moved onto
                # it: an excursion off a mirror and back is free
                # boundary, and a point set would swallow the stretch
                if (float(np.trace(Pr)) > 0.5 and float(np.linalg.norm(
                        f + Pr @ (P[g] - f) - P[g])) <= 0.25 * seg):
                    out.append(f + Pr @ (P[g] - f))
                else:
                    out.append(P[g])
                cflag.append(False)
        else:
            near_pts = P[[a] + gap + [b]]
            c = corner(on[a], on[b], near_pts.mean(0))
            if c is None:
                for q, g in enumerate(gap):
                    out.append(P[g])
                    src.append(i + 1 + q)
                    cflag.append(False)
            else:
                out.append(c)
                src.append(-1)
                cflag.append(True)
        i = j
    # Only the INSERTED corners are reported.  A recorded sample that
    # already sits on two sets is left to `resample_loop_corners`'s own
    # angle test: forcing those too crowds a coarse re-span -- Starfish
    # 5-4 forces eleven into thirty slots and its cell came out with
    # over-shared edges -- and along a loop that runs down the line
    # where two mirrors meet (the starfish z axis) it shifts the
    # re-span off the arcs it must match.
    cflag = [bool(c) for c in cflag]
    # Start where the recorded loop started: the walk began at the first
    # labelled sample, and a rotated start shifts the uniform re-span's
    # phase (Schoen I-8's annulus stopped assembling over exactly that).
    k0 = (n - s0) % n
    first = (next((q for q in range(len(src)) if src[q] >= k0), 0)
             if s0 else 0)
    out = out[first:] + out[:first]
    cflag = cflag[first:] + cflag[:first]
    Q = np.asarray(out, dtype=float)
    # drop exact repeats a corner insertion can create
    keep = np.ones(len(Q), dtype=bool)
    for q in range(len(Q)):
        if float(np.linalg.norm(Q[q] - Q[q - 1])) < 1e-12 and q > 0:
            keep[q] = False
            cflag[q - 1] = cflag[q - 1] or cflag[q]
    Q = Q[keep]
    cflag = [c for c, k in zip(cflag, keep) if k]
    # A recorded sample hugging an exact corner is the cut corner's
    # remnant, often overshooting it along one of the two sets; left
    # in, it is a hair-thin spike past the corner and it competes with
    # the corner for the same resample slot.
    cidx = [q for q, c in enumerate(cflag) if c]
    keep = np.ones(len(Q), dtype=bool)
    for q in cidx:
        for r in (q - 1, (q + 1) % len(Q)):
            if not cflag[r] and float(
                    np.linalg.norm(Q[r] - Q[q])) < 0.25 * seg:
                keep[r] = False
    Q = Q[keep]
    cflag = [c for c, k in zip(cflag, keep) if k]
    return Q, [q for q, c in enumerate(cflag) if c]


def resample_indexed(poly, m):
    """`resample_loop` that also reports where each sample came from.

    Returns `(pts, arc, corner)`: `arc[i]` is the polyline segment
    sample `i` lies on and `corner[k]` is the sample nearest corner `k`.
    The plain resampler throws both away, and they are exactly what a
    datafile's `frame` command asks for -- it names its planes by
    ORIGINAL EDGE and reads distances off ORIGINAL VERTICES, neither of
    which survives a uniform-arclength resample unless carried along.
    """
    poly = np.asarray(poly, dtype=np.float64)
    n = len(poly)
    seg = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= 0.0:
        raise ValueError("degenerate contour")
    t = np.linspace(0.0, total, m, endpoint=False)
    idx = np.clip(np.searchsorted(s, t, side='right') - 1, 0, n - 1)
    f = (t - s[idx]) / np.maximum(seg[idx], 1e-12)
    closed = np.vstack([poly, poly[:1]])
    pts = closed[idx] * (1.0 - f)[:, None] + closed[idx + 1] * f[:, None]
    corner = (np.round(s[:n] / total * m).astype(np.int64)) % m
    return pts, idx, corner


def align_loops(A, B):
    """Cyclic shift + optional reversal of B minimizing sum |A_i - B_i|^2."""
    m = len(A)
    best = (None, 1e30)
    for Bc in (B, B[::-1]):
        # brute-force cyclic shifts (m <= a few hundred)
        for sft in range(m):
            d = np.sum((A - np.roll(Bc, -sft, axis=0)) ** 2)
            if d < best[1]:
                best = (np.roll(Bc, -sft, axis=0), d)
    return best[0]


def _cotan_weights(V, T, mode="clamp"):
    """Per-edge cotangent weights. Returns (edges (e,2), w (e,)).

    mode="clamp" (default) clips the cotangents to [0.01, 20] -- the
    historical behaviour: positive weights keep the maximum principle,
    so the solve cannot fold a degenerate fan, at the cost of biasing
    every obtuse corner toward the uniform-weight (Tutte) solution.
    mode="mollify" uses the true cotangents built from intrinsically
    mollified edge lengths (Sharp-Crane; see solver/cotan.py): exact
    Pinkall-Polthier away from degenerate triangles, finite on them."""
    return _sc.edge_cotan_weights(V, T, mode=mode)


def minimize_area(V, T, fixed, outer_iters=30, cg_tol=1e-8, cg_iters=400,
                  uniform=False, cotan_mode="mollify", groom_every=0,
                  groom_smooth=0.25):
    """Pinkall-Polthier: repeatedly solve the cotan-Laplace equation for
    the interior vertices (boundary pinned). V modified in place.
    With uniform=True, unit weights are used instead of cotangents --
    a Tutte-style fairing solve that untangles folded regions (at the
    cost of exact minimality; follow with a cotan pass).

    cotan_mode: "mollify" (default; true cotangents from intrinsically
    mollified lengths, see solver/cotan) or "clamp" (the historical
    [0.01, 20] clip, kept for comparison).  The default changed after
    tests/bench measured mollify strictly more minimal (catenoid waist
    error 10x smaller, mean-curvature residual 6-10x smaller on the
    Seifert spans), faster (fewer CG iterations), and still embedded
    across the whole Seifert q x samples sweep.
    groom_every=k > 0 runs a mesh-grooming cycle (Delaunay flips +
    tangential vertex averaging, solver/groom) every k outer iterations;
    T is then rewritten in place (counts unchanged), so callers keeping
    a separate quad list for display are unaffected."""
    n = len(V)
    free = ~fixed
    nfree = int(np.sum(free))
    if nfree == 0:
        return V
    if groom_every:
        try:
            from ..solver import groom as _sg
        except ImportError:
            from solver import groom as _sg
    for _it in range(outer_iters):
        if groom_every and _it and _it % groom_every == 0:
            _sg.groom(V, T, fixed=fixed, smooth_lam=groom_smooth)
        E, W = _cotan_weights(V, T, mode=cotan_mode)
        if uniform:
            W = np.ones_like(W)
        deg = np.zeros(n)
        np.add.at(deg, E[:, 0], W)
        np.add.at(deg, E[:, 1], W)

        def matvec_full(Xf):
            y = deg[:, None] * Xf
            np.add.at(y, E[:, 0], -W[:, None] * Xf[E[:, 1]])
            np.add.at(y, E[:, 1], -W[:, None] * Xf[E[:, 0]])
            return y

        Xb = np.where(fixed[:, None], V, 0.0)
        b = -matvec_full(Xb)[free]

        def matvec(xf):
            full = np.zeros((n, 3))
            full[free] = xf
            return matvec_full(full)[free]

        x = V[free].copy()
        r = b - matvec(x)
        p = r.copy()
        rs = np.sum(r * r, axis=0)
        b_norm = max(np.max(np.sum(b * b, axis=0)), 1e-30)
        for _cg in range(cg_iters):
            Ap = matvec(p)
            pAp = np.sum(p * Ap, axis=0)
            alpha = rs / np.where(np.abs(pAp) > 1e-30, pAp, 1e-30)
            x += alpha * p
            r -= alpha * Ap
            rs_new = np.sum(r * r, axis=0)
            if np.max(rs_new) < cg_tol * b_norm:
                break
            p = r + (rs_new / np.maximum(rs, 1e-30)) * p
            rs = rs_new
        move = np.max(np.linalg.norm(x - V[free], axis=1))
        V[free] = x
        if move < 1e-6 * max(1.0, np.max(np.abs(V))):
            break
    return V


def facet_volume(V, T, symmetric=False):
    """The volume Evolver's facets carry, in Evolver's own convention.

    By DEFAULT that is the `z dx dy` form -- (z1+z2+z3)/6 times twice the
    signed area of the triangle's projection on the xy plane -- and only
    under a datafile's `symmetric_content` is it the symmetric
    triple-product (the cone from the origin).  The distinction is not
    cosmetic: Brakke's `content:` integrands are the Green's-theorem
    closures for the FIRST form, which is why the two vertical planes of
    Schwarz P carry no content at all while `x = z`, a plane through the
    origin, does.  Adding those integrands to a cone term computes
    neither quantity, and for pcell it put the flat starting square 0.118
    away from a volume it in fact satisfies exactly.
    """
    V = np.asarray(V, dtype=float)
    P = V[np.asarray(T)]
    if symmetric:
        return float(np.sum(np.einsum('ij,ij->i', P[:, 0],
                                      np.cross(P[:, 1], P[:, 2]))) / 6.0)
    zbar = (P[:, 0, 2] + P[:, 1, 2] + P[:, 2, 2]) / 6.0
    twice = ((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
             - (P[:, 1, 1] - P[:, 0, 1]) * (P[:, 2, 0] - P[:, 0, 0]))
    return float(np.sum(zbar * twice))


def facet_volume_grad(V, T, symmetric=False):
    """d(facet_volume)/dp, vertex by vertex."""
    V = np.asarray(V, dtype=float)
    T = np.asarray(T)
    g = np.zeros_like(V)
    if symmetric:
        P = V[T]
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            np.add.at(g, T[:, a], np.cross(P[:, b], P[:, c]) / 6.0)
        return g
    P = V[T]
    x1, y1 = P[:, 0, 0], P[:, 0, 1]
    x2, y2 = P[:, 1, 0], P[:, 1, 1]
    x3, y3 = P[:, 2, 0], P[:, 2, 1]
    twice = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
    zbar = (P[:, 0, 2] + P[:, 1, 2] + P[:, 2, 2]) / 6.0
    # d(twice)/d(each corner), and d(zbar)/dz = 1/6 at every corner.
    dx = np.stack([y2 - y3, y3 - y1, y1 - y2], axis=1)
    dy = np.stack([x3 - x2, x1 - x3, x2 - x1], axis=1)
    for k in range(3):
        np.add.at(g[:, 0], T[:, k], zbar * dx[:, k])
        np.add.at(g[:, 1], T[:, k], zbar * dy[:, k])
        np.add.at(g[:, 2], T[:, k], twice / 6.0)
    return g


def cone_volume(V, T):
    """Signed volume of the cone from the origin over the mesh.

    The divergence-theorem term Evolver computes as a facet integral of
    (x/3, y/3, z/3); for a closed surface it is the enclosed volume, and
    for an open one it is that volume minus whatever the boundary caps
    contribute.
    """
    V = np.asarray(V, dtype=float)
    P = V[np.asarray(T)]
    return float(np.sum(np.einsum('ij,ij->i', P[:, 0],
                                  np.cross(P[:, 1], P[:, 2]))) / 6.0)


def cone_volume_grad(V, T):
    """d(cone_volume)/dp, vertex by vertex."""
    V = np.asarray(V, dtype=float)
    T = np.asarray(T)
    g = np.zeros_like(V)
    P = V[T]
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        np.add.at(g, T[:, a], np.cross(P[:, b], P[:, c]) / 6.0)
    return g


def content_segments(fe, arc_of, nrows):
    """[(field, rows)] -- the boundary runs that carry a content field.

    Each run is closed THROUGH its following corner.  Leaving the last
    segment out drops 1/m of every integral, which at m = 96 is a whole
    percent of the enclosed volume and quietly biases the constraint.
    """
    out = []
    order = np.nonzero(arc_of >= 0)[0]
    if not len(order):
        return out
    for eid, cons in sorted(getattr(fe, 'edge_constraints', {}).items()):
        rows = np.nonzero(arc_of == eid)[0]
        if len(rows) < 2:
            continue
        for n in cons:
            field = fe.constraint_content(n)
            if field is None:
                continue
            # The row after this arc's last, wrapping inside the loop the
            # arc belongs to, so the run reaches the corner.
            lo = order[0]
            hi = order[-1]
            nxt = rows[-1] + 1
            if nxt > hi or arc_of[nxt] < 0:
                nxt = lo
            out.append((field, np.append(rows, nxt)))
    return out


def _content_field(fe, field, P):
    """Evaluate a content integrand at points, with its gradient."""
    from .fedata import _expr, FEError
    C = np.zeros_like(P)
    G = np.zeros((len(P), 3, 3))
    base = dict(fe.params)
    names = (('x', 'x1', 'X1'), ('y', 'x2', 'X2'), ('z', 'x3', 'X3'))
    for j, p in enumerate(P):
        env = dict(base)
        for k, nm in enumerate(names):
            for a in nm:
                env[a] = float(p[k])
        try:
            C[j] = [_expr(e, env) for e in field]
        except FEError:
            return None, None
        # Central differences: the integrands are low-order polynomials,
        # so this is exact to round-off and saves writing a symbolic
        # differentiator for three expressions.
        for k, nm in enumerate(names):
            h = 1e-5 * max(1.0, abs(float(p[k])))
            up, dn = dict(env), dict(env)
            for a in nm:
                up[a] = float(p[k]) + h
                dn[a] = float(p[k]) - h
            try:
                cu = np.array([_expr(e, up) for e in field])
                cd = np.array([_expr(e, dn) for e in field])
            except FEError:
                return None, None
            G[j, :, k] = (cu - cd) / (2.0 * h)
    return C, G


def boundary_content(fe, V, arc_of, want_grad=False):
    """The line integral that closes an open body over its constraints.

    Evolver's `content:` integrand, integrated round each boundary run
    that lies on a constraint declaring one.  Arcs on a plane through the
    origin contribute nothing, which is why only some constraints carry
    the field at all.

    With `want_grad`, also returns d(content)/dp.  The gradient matters
    more than it looks: for Schwarz P the facet term starts at exactly
    zero and the whole volume IS the content, so a restore step driven by
    the facet gradient alone is pushing on something it does not control.
    """
    V = np.asarray(V, dtype=float)
    total = 0.0
    grad = np.zeros_like(V) if want_grad else None
    for field, rows in content_segments(fe, arc_of, len(V)):
        P = V[rows]
        mid = 0.5 * (P[:-1] + P[1:])
        seg = P[1:] - P[:-1]
        C, G = _content_field(fe, field, mid)
        if C is None:
            continue
        total += float(np.sum(C * seg))
        if want_grad:
            # d/dp of C(m).s with m = (a+b)/2 and s = b - a:
            #   tail  <-  0.5 G^T s - C      head  <-  0.5 G^T s + C
            gs = 0.5 * np.einsum('jki,jk->ji', G, seg)
            np.add.at(grad, rows[:-1], gs - C)
            np.add.at(grad, rows[1:], gs + C)
    return (total, grad) if want_grad else total


def fe_volume(fe, V, T, arc_of, want_grad=False):
    """The body volume the datafile fixes, Evolver's way.

    Facet term plus the content line integrals, in the convention the
    datafile actually declares.  For `pcell.fe` this returns exactly 1/12
    at the flat starting square -- which is the point: Brakke's initial
    configuration already satisfies its own volume constraint, so a
    correct implementation has nothing to restore before it starts, and
    an incorrect one begins by throwing the patch across the cell.
    """
    sym = bool(re.search(r'^\s*symmetric_content\b', fe.src, re.M | re.I))
    # `volconst` seeds the body's volume sum; leaving it out shifts the
    # target by a fixed amount, so the constraint would hold the surface
    # in the wrong place rather than not at all.
    v = facet_volume(V, T, symmetric=sym) + float(fe.body_volconst())
    if want_grad:
        c, gc = boundary_content(fe, V, arc_of, want_grad=True)
        return v + c, facet_volume_grad(V, T, symmetric=sym) + gc
    return v + boundary_content(fe, V, arc_of)


def minimize_area_at_volume(fe, V, T, fixed, slide, arc_of, target,
                            outer_iters=260, step=0.9):
    """Minimise area at FIXED VOLUME, the way Evolver does it.

    Area alone is the wrong functional for a surface whose whole boundary
    slides, and for Schwarz P demonstrably so: its constraint planes
    admit a family of flat squares at x = c whose area is c(1-c), maximal
    exactly at the datafile's start and falling to zero at either end.
    The infimum is a collapse into a corner, the true P patch is a saddle
    of area alone, and a descent simply slides past it -- which is what
    produced a patch 14% too large made of a few big panels.  Brakke's
    own comment says as much: "Surface is stabilized with a volume
    constraint, since we know the P-surface equipartitions volume".

    So the motion is Evolver's: one velocity field over all movable
    vertices, `-(gA - lambda gV)` with `lambda = <gA,gV>/<gV,gV>`, which
    is volume-preserving to first order, both gradients projected into
    the joint tangent space of each vertex's constraints BEFORE the
    vertex moves.  A backtracking line search on area follows, then a
    couple of Newton steps along `gV` to mop up second-order drift.  The
    earlier attempt moved first and projected afterwards, drove the
    restore with a gradient that did not match its own functional, and
    diverged.
    """
    V = np.array(V, dtype=float)
    T = np.asarray(T)
    hold = np.asarray(fixed, dtype=bool).copy()
    groups = group_slide_planes(slide, len(V)) if slide else []
    for rows, _p in groups:
        hold[rows] = True
    movable = ~hold
    for rows, _p in groups:
        movable[rows] = True

    def tangent(g):
        g = np.array(g, dtype=float)
        g[~movable] = 0.0
        return project_rows_tangent(g, groups) if groups else g

    def volume(X):
        return fe_volume(fe, X, T, arc_of)

    def vgrad(X):
        _v, g = fe_volume(fe, X, T, arc_of, want_grad=True)
        return tangent(g)

    def restore(X, rounds=6):
        for _ in range(rounds):
            err = target - volume(X)
            if abs(err) <= 1e-11 * max(1.0, abs(target)):
                break
            gv = vgrad(X)
            d = float(np.sum(gv * gv))
            if d <= 1e-30:
                break
            X = X + (err / d) * gv
            if groups:
                X = project_rows(X, groups)
        return X

    def area_grad(X):
        E, W = _cotan_weights(X, T)
        g = np.zeros_like(X)
        deg = np.zeros(len(X))
        d = X[E[:, 0]] - X[E[:, 1]]
        np.add.at(g, E[:, 0], W[:, None] * d)
        np.add.at(g, E[:, 1], -W[:, None] * d)
        np.add.at(deg, E[:, 0], W)
        np.add.at(deg, E[:, 1], W)
        return tangent(g / np.maximum(deg, 1e-30)[:, None])

    if groups:
        V = project_rows(V, groups)
    V = restore(V)
    best = float(mesh_area(V, T))
    for _it in range(outer_iters):
        gA = area_grad(V)
        gV = vgrad(V)
        d = float(np.sum(gV * gV))
        lam = float(np.sum(gA * gV)) / d if d > 1e-30 else 0.0
        v = gA - lam * gV
        big = float(np.max(np.linalg.norm(v, axis=1)))
        if not np.isfinite(big) or big < 1e-9:
            break
        lam_step = step
        moved = False
        while lam_step > 1e-5:
            X = V - lam_step * v
            if groups:
                X = project_rows(X, groups)
            X = restore(X)
            a = float(mesh_area(X, T))
            if np.isfinite(a) and a < best - 1e-13:
                V, best, moved = X, a, True
                break
            lam_step *= 0.5
        if not moved:
            break
    return V


def minimize_area_volume(V, T, fixed, slide, target, content=None,
                         outer_iters=90, inner=8, step=0.5):
    """Minimise area at FIXED VOLUME, with boundary arcs free on planes.

    Area alone is the wrong problem for a surface whose entire boundary
    slides: it has no minimum, and the patch simply shrinks into a corner
    of the constraint planes.  Schwarz P, Schwarz D, Neovius and Schoen's
    I-WP are all posed this way, and all four came out as flat plates
    until the volume was held.

    The volume is restored after each area step by moving along its own
    gradient, projected into the constraint planes so the boundary stays
    where the datafile put it.  `content` is a callable returning the
    boundary line integral that closes the body over those planes.
    """
    V = np.asarray(V, dtype=float).copy()
    T = np.asarray(T)
    hold = np.asarray(fixed, dtype=bool).copy()
    units = [(rows, np.asarray(vec, float),
              np.asarray(vec, float) / float(np.linalg.norm(vec)), float(off))
             for rows, vec, off in slide]
    for rows, _v, _u, _o in units:
        hold[rows] = True
    movable = ~hold
    for rows, _v, _u, _o in units:
        movable[rows] = True

    def project(X):
        for rows, vec, _u, off in units:
            X[rows] -= ((X[rows] @ vec - off)
                        / float(vec @ vec))[:, None] * vec
        return X

    def volume(X):
        v = cone_volume(X, T)
        return v + (content(X) if content else 0.0)

    span0 = float(np.max(V.max(0) - V.min(0))) or 1.0

    def restore(X):
        # Newton on the volume, but with the step CAPPED.  Near a flat
        # start the volume gradient is small and an uncapped step throws
        # the patch across the cell -- Schwarz P came out with 500 times
        # its own area that way.
        cap = 0.05 * span0
        for _ in range(60):
            err = target - volume(X)
            if abs(err) <= 1e-12 * max(1.0, abs(target)):
                break
            g = cone_volume_grad(X, T)
            g[~movable] = 0.0
            for rows, _v, unit, _o in units:
                g[rows] -= (g[rows] @ unit)[:, None] * unit
            denom = float(np.sum(g * g))
            if denom <= 1e-30:
                break
            d = (err / denom) * g
            big = float(np.max(np.linalg.norm(d, axis=1)))
            if big > cap:
                d *= cap / big
            X += d
            project(X)
        return X

    # A patch that starts flat encloses nothing, and the volume gradient
    # of a flat plate is orthogonal to it everywhere -- fine in
    # direction, but the plate has to be lifted off its own plane before
    # the Newton step has a well-conditioned quantity to work with.
    # pcell's four corners all have x = 0.5, so this is not a corner case
    # here; it is the normal one.
    V = project(V)
    if abs(volume(V) - target) > 0.25 * abs(target):
        C = V - V.mean(0)
        _u, _s, vt = np.linalg.svd(C, full_matrices=False)
        V[movable] += (0.12 * span0) * vt[2]
        V = project(V)
    V = restore(V)
    for _ in range(outer_iters):
        X = np.asarray(minimize_area(V.copy(), T, hold, outer_iters=inner),
                       dtype=float)
        E, W = _cotan_weights(X, T)
        g = np.zeros_like(X)
        deg = np.zeros(len(X))
        d = X[E[:, 0]] - X[E[:, 1]]
        np.add.at(g, E[:, 0], W[:, None] * d)
        np.add.at(g, E[:, 1], -W[:, None] * d)
        np.add.at(deg, E[:, 0], W)
        np.add.at(deg, E[:, 1], W)
        for rows, _v, unit, _o in units:
            gg = g[rows] / np.maximum(deg[rows], 1e-30)[:, None]
            gg -= (gg @ unit)[:, None] * unit
            X[rows] -= step * gg
        X = restore(project(X))
        if not np.all(np.isfinite(X)):
            break
        moved = float(np.max(np.linalg.norm(X - V, axis=1)))
        V = X
        if moved < 1e-7 * max(1.0, float(np.max(np.abs(V)))):
            break
    return V


def minimize_area_sliding(V, T, fixed, slide, outer_iters=1500, inner=10,
                          step=0.6, tol=1e-6):
    """Area minimisation with some boundary arcs free to slide on planes.

    Twenty-four of Brakke's forty-three adjoint datafiles pin only part
    of their contour and let one arc run free on a plane.  The minimal
    surface then meets that plane at a RIGHT ANGLE and the arc's shape is
    an output of the solve, not an input to it; spanning the polygon as
    if it were pinned gives a different surface -- for Schoen's batwing,
    half again too much area, on a cell that still welded into one clean
    sheet and passed every topological check.

    Freeing those rows inside the Laplace solve does not work: they are
    unknowns in three dimensions there, so the solve pulls them into the
    interior and re-projecting afterwards restores only the normal
    component, leaving the arc a little further in each round until the
    patch collapses.  (Measured: the conjugate's area ratio drifted from
    1.07 to 1.58 as that loop was given more rounds, away from the truth
    rather than toward it.)

    So the interior is solved exactly with the arc held, and the arc is
    then stepped along the IN-PLANE part of the Dirichlet gradient, which
    vanishes exactly when the surface meets the plane orthogonally.
    `slide` is a list of `(rows, normal, offset)`; the normal need not be
    a unit vector, and the plane is `normal . p = offset`.
    """
    V = np.asarray(V, dtype=float)
    if not slide:
        return minimize_area(V, T, fixed, outer_iters=outer_iters * inner)
    hold = np.asarray(fixed, dtype=bool).copy()
    groups = group_slide_planes(slide, len(V))
    for rows, _planes in groups:
        hold[rows] = True
    moving = np.unique(np.concatenate([r for r, _p in groups]))
    V = project_rows(np.array(V, dtype=float), groups)
    V = np.asarray(minimize_area(V, T, hold, outer_iters=inner), dtype=float)
    best = float(mesh_area(V, T))
    for _it in range(outer_iters):
        E, W = _cotan_weights(V, T)
        g = np.zeros_like(V)
        deg = np.zeros(len(V))
        d = V[E[:, 0]] - V[E[:, 1]]
        np.add.at(g, E[:, 0], W[:, None] * d)
        np.add.at(g, E[:, 1], -W[:, None] * d)
        np.add.at(deg, E[:, 0], W)
        np.add.at(deg, E[:, 1], W)
        g = g / np.maximum(deg, 1e-30)[:, None]
        g = project_rows_tangent(g, groups)
        worst = float(np.max(np.linalg.norm(g[moving], axis=1)))
        if not np.isfinite(worst) or \
                worst < tol * max(1.0, float(np.max(np.abs(V)))):
            break
        # Backtrack on area.  Without it this loop diverges on about a
        # third of the sliding cases -- the arc overshoots, the triangles
        # touching it invert, and the "minimal" patch comes out an order
        # of magnitude too big while still assembling into a clean cell.
        lam = step
        while lam > 1e-4:
            X = V.copy()
            X[moving] -= lam * g[moving]
            X = project_rows(X, groups)
            X = np.asarray(minimize_area(X, T, hold, outer_iters=inner),
                           dtype=float)
            a = float(mesh_area(X, T))
            if np.isfinite(a) and a <= best + 1e-12:
                V, best = X, a
                break
            lam *= 0.5
        else:
            break
    return np.asarray(minimize_area(V, T, hold, outer_iters=inner * 2),
                      dtype=float)


def minimize_area_lbfgs(V, T, fixed, outer_iters=200, m=8, step_cap=4.0,
                        cotan_mode="mollify", guard=None, tol=1e-10,
                        h0_eps=1e-3, h0_tol=1e-2, h0_iters=100):
    """Direct L-BFGS area descent over the free vertices (Laplacian H0
    seed, Armijo backtracking), the measured upgrade path over the
    Pinkall-Polthier iteration above: on the catenoid it reaches the
    same area ~2.7x faster in wall clock with a mean-curvature residual
    200-380x smaller (see research/plans/lbfgs-descent-core-plan.md).
    V is modified in place and returned.

    guard: optional collision guard (solver/collide) -- True, an options
    dict, or a MeshGuard.  The simplified-IPC barrier joins the energy
    and gradient and its conservative cap bounds every trial step, so
    the sheet cannot pass through itself no matter how long the flow
    runs.  That matters here because the least-area surface in a class
    like the Seifert spans is NOT embedded: the unguarded flow must be
    stopped by an iteration cap (_SEIFERT_MAX_ITERS) before it pinches
    through, while the guarded flow settles against its own contact
    barrier instead."""
    fixed = np.asarray(fixed, bool)
    free = ~fixed
    if not np.any(free):
        return V
    guard = _scol.make_guard(guard)
    lb = _sd.LBFGS(m=m)
    h0 = _sd.LaplacianH0(eps=h0_eps, tol=h0_tol, max_iters=h0_iters)

    def _garea(Vv):
        E, W = _cotan_weights(Vv, T, mode=cotan_mode)
        g = np.zeros_like(Vv)
        contrib = W[:, None] * (Vv[E[:, 0]] - Vv[E[:, 1]])
        np.add.at(g, E[:, 0], contrib)
        np.add.at(g, E[:, 1], -contrib)
        return g

    def _E(Vv):
        Eb = 0.0 if guard is None else guard.energy(Vv)
        return mesh_area(Vv, T) + Eb

    x_prev = None
    g_prev = None
    if guard is not None:
        guard.ensure(V, T)
    E_prev = _E(V)
    flat = 0
    for _it in range(1, outer_iters + 1):
        if guard is not None:
            # A rebuild does not change the energy VALUE (the gate is
            # exact), so E_prev from the last acceptance stays valid.
            guard.ensure(V, T)
        g = _garea(V)
        if guard is not None:
            g = g + guard.gradient(V)
        g[fixed] = 0.0
        if x_prev is not None:
            lb.push((V - x_prev).ravel(), (g - g_prev).ravel())
        h0.update(V, T, free=free)
        d = -lb.direction(g.ravel(), h0=h0).reshape(-1, 3)
        d[fixed] = 0.0
        slope = float(np.einsum('nj,nj->', g, d))
        if not (slope < 0.0):
            lb.reset()
            d = -h0(g.ravel()).reshape(-1, 3)
            d[fixed] = 0.0
            slope = float(np.einsum('nj,nj->', g, d))
            if not (slope < 0.0):
                break
        Lmean = float(np.mean(np.linalg.norm(
            V[T[:, 1]] - V[T[:, 0]], axis=1)))
        dmax = float(np.max(np.linalg.norm(d, axis=1)))
        s_max = step_cap * Lmean / max(dmax, 1e-300)
        if guard is not None:
            s_max = min(s_max, float(guard.max_step(V, d)))
        x1, s, E1, _ne = _sd.armijo_backtrack(
            _E, V, d, slope, s0=min(1.0, s_max), E0=E_prev, s_max=s_max)
        if s == 0.0:
            break
        x_prev = V.copy()
        g_prev = g
        V[:] = x1
        if abs(E1 - E_prev) < tol * max(E_prev, 1e-300):
            flat += 1
            if flat >= 3:
                break
        else:
            flat = 0
        E_prev = E1
    return V


def relax_normal_flow(V, T, fixed, iters=60, lam=0.4,
                      cotan_mode="mollify"):
    """Mean-curvature flow restricted to the surface normal: pulls a
    (slightly perturbed) net back toward the minimal surface without
    tangential sliding, so a fair control net stays fair. Only suitable
    as a polish -- it cannot perform global reorganization."""
    free = ~fixed
    n = len(V)
    for _ in range(iters):
        E, W = _cotan_weights(V, T, mode=cotan_mode)
        lap = np.zeros((n, 3))
        d = V[E[:, 1]] - V[E[:, 0]]
        np.add.at(lap, E[:, 0], W[:, None] * d)
        np.add.at(lap, E[:, 1], -W[:, None] * d)
        wsum = np.zeros(n)
        np.add.at(wsum, E[:, 0], W)
        np.add.at(wsum, E[:, 1], W)
        umb = lap / np.maximum(wsum, 1e-12)[:, None]
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        vn = np.zeros((n, 3))
        np.add.at(vn, T[:, 0], fn)
        np.add.at(vn, T[:, 1], fn)
        np.add.at(vn, T[:, 2], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        move = np.sum(umb * vn, axis=1, keepdims=True) * vn
        V[free] += lam * move[free]
    return V


def fair_grid_2d(G, iters=8, step=0.5):
    """Light Laplacian fairing of an (rows, m, 3) net, cyclic in m,
    end rows pinned. Restores row/column coherence after per-column
    resampling; follow with relax_normal_flow to restore minimality."""
    G = G.copy()
    for _ in range(iters):
        up = np.roll(G, 1, axis=0)
        dn = np.roll(G, -1, axis=0)
        up[0] = G[0]
        dn[-1] = G[-1]
        lt = np.roll(G, 1, axis=1)
        rt = np.roll(G, -1, axis=1)
        avg = (up + dn + lt + rt) / 4.0
        G[1:-1] += step * (avg[1:-1] - G[1:-1])
    return G


def fair_grid_columns(G):
    """Re-sample every column (axis 0) of an (rows, m, 3) grid uniformly
    by arc length. Points stay on their column polylines -- i.e. on the
    solved surface -- but the severe bunching/shear the area solver
    introduces (which makes a NURBS control net ring) is equalized."""
    rows, m, _ = G.shape
    out = np.empty_like(G)
    for i in range(m):
        P = G[:, i, :]
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = s[-1]
        if total < 1e-12:
            out[:, i, :] = P
            continue
        t = np.linspace(0.0, total, rows)
        for a in range(3):
            out[:, i, a] = np.interp(t, s, P[:, a])
    return out


def mesh_area(V, T):
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    return 0.5 * float(np.sum(np.linalg.norm(n, axis=1)))


def _quads_to_tris(quads):
    T = []
    for q in quads:
        if len(q) == 4:
            T.append((q[0], q[1], q[2]))
            T.append((q[0], q[2], q[3]))
        else:
            T.append(tuple(q))
    return np.array(T, dtype=np.int64)


def build_disk_grid(boundary, rings):
    """Initial disk spanning one loop: concentric rings toward centroid."""
    m = len(boundary)
    cen = boundary.mean(axis=0)
    verts = [boundary]
    for r in range(1, rings):
        f = r / rings
        verts.append(boundary * (1 - f) + cen * f)
    V = np.concatenate(verts + [cen[None, :]], axis=0)
    quads = []
    for r in range(rings - 1):
        for i in range(m):
            i2 = (i + 1) % m
            quads.append((r * m + i, r * m + i2,
                          (r + 1) * m + i2, (r + 1) * m + i))
    last = (rings - 1) * m
    cidx = rings * m
    for i in range(m):
        quads.append((last + i, last + (i + 1) % m, cidx))
    fixed = np.zeros(len(V), dtype=bool)
    fixed[:m] = True
    return V, quads, fixed


def build_annulus_grid(loopA, loopB, rows):
    """Initial ruled surface between two aligned loops of equal length."""
    m = len(loopA)
    verts = []
    for r in range(rows + 1):
        f = r / rows
        verts.append(loopA * (1 - f) + loopB * f)
    V = np.concatenate(verts, axis=0)
    quads = []
    for r in range(rows):
        for i in range(m):
            i2 = (i + 1) % m
            quads.append((r * m + i, r * m + i2,
                          (r + 1) * m + i2, (r + 1) * m + i))
    fixed = np.zeros(len(V), dtype=bool)
    fixed[:m] = True
    fixed[rows * m:] = True
    return V, quads, fixed


def torus_knot(p, q, m, scale=1.0, tube=1.0):
    t = np.linspace(0, TAU, m, endpoint=False)
    r = np.cos(q * t) * tube + 2.0
    return np.stack([r * np.cos(p * t), r * np.sin(p * t),
                     -np.sin(q * t) * tube], axis=1) * scale


# The Seifert span is embedded as built, but the area flow that relaxes
# it afterwards is what can undo that: the cotangent-Laplacian solve is
# free to drag the membrane's rim collar (where the inner Seifert
# circle's ~q/2 waves of wobble die away) through the membrane behind
# it, and to pinch the handles. Three limits keep the flow inside the
# embedded regime: a floor on the azimuth samples per half period, so
# the collar is never one quad thick; a ceiling on the radial rows,
# since rows much finer than the azimuth spacing make slivers that the
# cotangent weights fold (the ceiling tightens with q, whose waves
# crowd the collar); and a cap on the relaxation passes, because the
# least-area surface in this class is not the embedded one -- run the
# flow long enough and it pinches through itself whatever the grid.
# All three were fixed by sweeping q x samples x rings x iterations and
# counting genuine edge-through-triangle crossings; a normal-flip
# detector was tried first and rejected (it both misses folds that
# creep in without a flip and fires on the harmless slivers in the
# q = 1 band).
_SEIFERT_MIN_G = 12         # azimuth samples per half period, minimum
_SEIFERT_MAX_ROWS = 48      # radial row budget, divided down as q grows
_SEIFERT_MAX_ITERS = 8      # relaxation passes the span stays embedded for


def _seifert_rows(q, rings, mA):
    """Radial rows the relaxation stays embedded for: the ceiling falls
    with q (whose waves crowd the collar) and never lets a row be finer
    than a third of the azimuth spacing."""
    return max(4, min(int(rings),
                      _SEIFERT_MAX_ROWS // ((int(q) + 3) // 2),
                      mA // 3))


def build_seifert_span_grid(q, m, rings, knot_scale=1.0, circle_radius=4.5,
                            inner_height=1.0, inner_lift=0.0, window=0.35):
    """Embedded single-sheet spanning surface between the (2, q) torus
    knot (q odd) and the round circle of radius `circle_radius`.

    An embedded *annulus* between a knotted and a round boundary cannot
    exist (its two boundary curves would be isotopic knots), so this
    builds the correct next-simplest surface: Seifert's algorithm
    (H. Seifert, 1934) applied to the round (2, q) diagram, with the
    outer Seifert disk opened out to the circle. Three families of
    structured patches share their seam vertices:

      funnel   -- annulus from the circle in to the outer smoothed
                  Seifert circle (knot arcs + saddle diagonals);
      membrane -- disk spanning the inner smoothed Seifert circle
                  across the middle;
      q bands  -- one half-twist Coons patch per diagram crossing,
                  edged by the two knot strands and the two diagonals.

    Every patch preserves azimuth and they occupy disjoint radial
    ranges (funnel outside `r_out`, membrane inside `r_in`, bands in
    between, in disjoint azimuth windows), so the result is embedded
    by construction. Genus (q - 1) / 2, two boundary loops: the exact
    torus knot (2 m-ish samples) and the exact circle. Returns
    (V, quads, fixed) with `fixed` True exactly on the two boundary
    loops, ready for minimize_area -- for at most _SEIFERT_MAX_ITERS
    passes, beyond which the area flow pulls the sheet back through
    itself (see the note on that constant).
    """
    q = int(q)
    if q < 1 or q % 2 == 0:
        raise ValueError("build_seifert_span_grid needs odd q >= 1")
    k = float(knot_scale)
    h = float(inner_height)
    R = float(circle_radius)
    # `m` is a request, not a promise: the azimuth resolution is floored
    # at _SEIFERT_MIN_G samples per half period so the relaxation cannot
    # fold the membrane collar (a coarse grid leaves it one quad thick)
    g = max(_SEIFERT_MIN_G, int(round(m / (2.0 * q))))
    mA = 2 * q * g                      # azimuth samples, once around
    # ... and `rings` likewise: rows finer than a third of the azimuth
    # spacing, or too many of them for this q, slice the sheet into
    # slivers that the flow folds
    rings = _seifert_rows(q, rings, mA)
    wn = max(2, min(g - 2, int(round(window * g))))
    ns = 2 * wn + 1                     # samples across a crossing window
    th = TAU * np.arange(mA) / mA

    def strand(which, t):
        """Knot strand 0/1 at azimuth t (i.e. tau = t/2 [+ pi])."""
        ph = q * t / 2.0 + (q * math.pi if which else 0.0)
        rho = 2.0 * k + k * math.cos(ph)
        return np.array([rho * math.cos(t), rho * math.sin(t),
                         -k * h * math.sin(ph) + inner_lift])

    centers = [g * (2 * n + 1) for n in range(q)]   # crossing indices
    in_open = np.zeros(mA, dtype=bool)  # strictly inside a window
    for c in centers:
        for d in range(1 - wn, wn):
            in_open[(c + d) % mA] = True

    cw = math.sin(q * (wn * TAU / mA) / 2.0)   # |cos(q u/2)| at edge
    r_out = 2.0 * k + k * cw            # diagonal rail radii
    r_in = 2.0 * k - k * cw

    # smoothed Seifert circles: knot arcs outside the crossing windows,
    # constant-radius diagonals (the saddle rails) across them
    Cout = np.empty((mA, 3))
    Cin = np.empty((mA, 3))
    for i in range(mA):
        A, B = strand(0, th[i]), strand(1, th[i])
        a_out = math.cos(q * th[i] / 2.0) >= 0.0
        Cout[i], Cin[i] = (A, B) if a_out else (B, A)
    for c in centers:
        s1 = 0 if math.cos(q * th[(c - wn) % mA] / 2.0) >= 0.0 else 1
        zo0 = Cout[(c - wn) % mA][2]    # strand z at the window edges
        zo1 = strand(1 - s1, (c + wn) * TAU / mA)[2]
        zi0 = Cin[(c - wn) % mA][2]
        zi1 = strand(s1, (c + wn) * TAU / mA)[2]
        for d in range(-wn, wn + 1):
            i = (c + d) % mA
            fb = (d + wn) / (2.0 * wn)
            Cout[i] = (r_out * math.cos(th[i]), r_out * math.sin(th[i]),
                       (1 - fb) * zo0 + fb * zo1)
            Cin[i] = (r_in * math.cos(th[i]), r_in * math.sin(th[i]),
                      (1 - fb) * zi0 + fb * zi1)

    circle = np.stack([R * np.cos(th), R * np.sin(th),
                       np.zeros(mA)], axis=1)
    verts = []
    fixed = []
    quads = []
    for r in range(rings + 1):          # funnel rows: circle -> Cout
        f = r / rings
        verts.append(circle * (1 - f) + Cout * f)
        fixed.append(np.ones(mA, bool) if r == 0
                     else (~in_open if r == rings
                           else np.zeros(mA, bool)))
    for r in range(rings):
        for i in range(mA):
            i2 = (i + 1) % mA
            quads.append((r * mA + i, r * mA + i2,
                          (r + 1) * mA + i2, (r + 1) * mA + i))
    fun_last = rings * mA               # first index of the Cout row
    base = (rings + 1) * mA             # first index of the membrane
    cen = Cin.mean(axis=0)
    for r in range(rings):              # membrane rows: Cin -> center
        f = r / rings
        verts.append(Cin * (1 - f) + cen * f)
        fixed.append(~in_open if r == 0 else np.zeros(mA, bool))
    verts.append(cen[None, :])
    fixed.append(np.zeros(1, bool))
    cidx = base + rings * mA
    for r in range(rings - 1):
        for i in range(mA):
            i2 = (i + 1) % mA
            quads.append((base + r * mA + i, base + r * mA + i2,
                          base + (r + 1) * mA + i2,
                          base + (r + 1) * mA + i))
    lastm = base + (rings - 1) * mA
    for i in range(mA):
        quads.append((lastm + i, lastm + (i + 1) % mA, cidx))

    Vp = np.concatenate(verts, axis=0)
    Vs = [Vp]
    Fs = [np.concatenate(fixed)]
    nxt = len(Vp)
    for c in centers:                   # one saddle band per crossing
        s1 = 0 if math.cos(q * th[(c - wn) % mA] / 2.0) >= 0.0 else 1
        S1 = np.array([strand(s1, (c - wn + x) * TAU / mA)
                       for x in range(ns)])           # rail y = 0
        S2r = np.array([strand(1 - s1, (c + wn - x) * TAU / mA)
                        for x in range(ns)])          # rail y = ns-1
        Out = Vp[[fun_last + (c - wn + y) % mA for y in range(ns)]]
        Inr = Vp[[base + (c + wn - y) % mA for y in range(ns)]]
        idx = np.empty((ns, ns), dtype=np.int64)
        for y in range(ns):
            idx[0, y] = fun_last + (c - wn + y) % mA
            idx[ns - 1, y] = base + (c + wn - y) % mA
        new_v = []
        new_f = []
        for x in range(1, ns - 1):
            u = x / (ns - 1.0)
            for y in (0, ns - 1):       # strand rails: on the knot
                idx[x, y] = nxt
                new_v.append(S1[x] if y == 0 else S2r[x])
                new_f.append(True)
                nxt += 1
            for y in range(1, ns - 1):  # Coons interior of the saddle
                v = y / (ns - 1.0)
                pt = ((1 - v) * S1[x] + v * S2r[x]
                      + (1 - u) * Out[y] + u * Inr[y]
                      - ((1 - u) * (1 - v) * S1[0]
                         + u * (1 - v) * S1[-1]
                         + (1 - u) * v * S2r[0] + u * v * S2r[-1]))
                idx[x, y] = nxt
                new_v.append(pt)
                new_f.append(False)
                nxt += 1
        Vs.append(np.array(new_v))
        Fs.append(np.array(new_f, dtype=bool))
        for x in range(ns - 1):
            for y in range(ns - 1):
                quads.append((idx[x, y], idx[x + 1, y],
                              idx[x + 1, y + 1], idx[x, y + 1]))
    return np.concatenate(Vs, axis=0), quads, np.concatenate(Fs)


def _selfx_crossings(V, T, tol=1e-7):
    """Count genuine self-intersections of a triangle mesh: edges that
    pierce the open interior of a triangle they share no vertex with
    (Moeller-Trumbore, bbox-prefiltered). O(edges x tris) per bbox
    survivor -- intended for selftest-sized meshes."""
    T = np.asarray(T)
    E = set()
    for tri in T:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]),
                     (tri[2], tri[0])):
            E.add((a, b) if a < b else (b, a))
    E = np.array(sorted(E))
    P0, P1 = V[E[:, 0]], V[E[:, 1]]
    elo, ehi = np.minimum(P0, P1), np.maximum(P0, P1)
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    tlo = np.minimum(np.minimum(A, B), C)
    thi = np.maximum(np.maximum(A, B), C)
    count = 0
    for i0 in range(0, len(E), 512):
        i1 = min(i0 + 512, len(E))
        ov = np.all((elo[i0:i1, None, :] <= thi[None, :, :] + tol)
                    & (ehi[i0:i1, None, :] >= tlo[None, :, :] - tol),
                    axis=2)
        ei, ti = np.nonzero(ov)
        ei += i0
        if not len(ei):
            continue
        share = np.zeros(len(ei), dtype=bool)
        for cc in range(2):
            for dd in range(3):
                share |= (E[ei, cc] == T[ti, dd])
        ei, ti = ei[~share], ti[~share]
        if not len(ei):
            continue
        o = V[E[ei, 0]]
        d = V[E[ei, 1]] - o
        e1 = V[T[ti, 1]] - V[T[ti, 0]]
        e2 = V[T[ti, 2]] - V[T[ti, 0]]
        pv = np.cross(d, e2)
        det = np.einsum('ij,ij->i', e1, pv)
        good = np.abs(det) > 1e-14
        inv = np.where(good, 1.0 / np.where(good, det, 1.0), 0.0)
        tv = o - V[T[ti, 0]]
        uu = np.einsum('ij,ij->i', tv, pv) * inv
        qv = np.cross(tv, e1)
        vv = np.einsum('ij,ij->i', d, qv) * inv
        tt = np.einsum('ij,ij->i', e2, qv) * inv
        count += int(np.sum(good & (uu > tol) & (vv > tol)
                            & (uu + vv < 1 - tol)
                            & (tt > tol) & (tt < 1 - tol)))
    return count


# ==========================================================================
# ==========================================================================
# The discrete conjugate (adjoint) surface
# ==========================================================================
# The capability that most of Brakke's triply-periodic collection waits
# on, and it turned out to be smaller than it looked.
#
# His `*adj.fe` datafiles were read here for a long time as needing
# constraint planes with free-sliding vertices.  They do not.  Each one
# states a PLAIN PLATEAU PROBLEM -- a closed space polygon with every
# vertex and every edge fixed (GW5adj.fe is six fixed vertices, six
# fixed edges, one hexagonal face) -- which `minimize_area` already
# solves.  The declared constraint planes describe where the CONJUGATE
# surface's boundary lands, not where the original's does.  So the only
# missing piece was the conjugate itself.
#
# Pinkall and Polthier's discrete conjugate, in the form Brakke's
# adjoint.cmd implements: walk the facets, and for a facet with unit
# normal n whose three edge vectors are taken in traversal order,
#
#     p[next] = p[this] - ( cos(b) * e[other]
#                           + sin(b) * (n x e[other]) ) / 2,
#
# with b the Bonnet angle -- b = 90 degrees is the conjugate proper.
# The positions live on EDGES, not vertices, which is the whole trick:
# the conjugate of a conforming triangulation is nonconforming, and
# forcing it onto vertices too early is what makes naive attempts fail.
# Vertices are recovered afterwards by averaging their incident edges.
#
# STATUS -- read before using this on a surface.  The diagnosis below is
# complete; what is missing is a solver, not an understanding.
#
# VERIFIED, and gated in `_selftest`:
#   * the per-facet relation closes exactly -- 5.6e-17 walking one
#     triangle 0 -> 1 -> 2 -> 0, with medial edge lengths |e|/2 at every
#     Bonnet angle, as they must be since the two terms are orthogonal;
#   * at bangle 0 the whole pipeline is the IDENTITY on a real mesh, to
#     0.0e+00 in area -- propagation and vertex recovery together;
#   * on an EXACTLY minimal mesh (a flat grid) the propagation is exact
#     at bangle 90 too: residual 1.0e-16 against an edge scale of 0.25.
#     That is the check that says the algorithm is right.
#
# WHY IT IS NOT YET USED BY ANY SHIPPED ROW.  On a relaxed surface the
# propagation picks up a residual, and the reason is now understood
# rather than suspected.  It has two independent parts:
#
#   1. A REAL PERIOD, on any domain that is not simply connected.  The
#      relation is a discrete 1-form, and integrating it around a
#      non-contractible loop returns the conjugate's period, not zero --
#      the conjugate of a catenoid is a helicoid, which does not close.
#      On an annulus the residual is 42x the edge length and is
#      concentrated exactly where the walk wraps and meets itself; on a
#      simply connected disk it falls to 0.12x.  This is the "period
#      killing" Karcher's conjugate Plateau method exists to do, and it
#      is why Brakke's datafiles carry tunable rhs parameters.
#   2. NON-INTEGRABILITY, because the surface is only approximately
#      minimal.  The closing condition around an interior vertex is
#      exactly the area gradient there -- (1/2) sum over incident facets
#      of n_T x (edge opposite v) -- which `minimize_area` drives down
#      (2.6e-2 -> 1.5e-4 -> 9.7e-6 over 0/10/600 iterations) but never
#      to zero.
#
# So a WALK is the wrong integrator: it commits to whichever facet
# reached an edge first and pushes all the inconsistency into the edges
# reached last.  Measured on a disk, its residual RISES relative to the
# edge length as the mesh refines -- 0.083 at 48x8, 0.116 at 96x16,
# 0.324 at 144x24 -- while the area converges cleanly.
#
# RESUME, and this is a solver task now.  Replace the walk with a
# least-squares integration of the 1-form: minimise
#     sum over facets, over k, |P[e_{k+1}] - P[e_k] - w_{f,k}|^2,
# a graph Laplacian on edge-adjacency, singular only in the global
# translation.  That spreads the inconsistency instead of accumulating
# it.  It was tried here with 600 Jacobi sweeps and abandoned: Jacobi
# converges far too slowly on a Laplacian of this diameter and lost the
# bangle-0 identity entirely (33% area error), which is a solver
# failure, not a formulation one.  Use conjugate gradients, and keep the
# bangle-0 identity as the acceptance test -- it is exact for the walk
# and must stay exact.
#
def _facet_edges(T):
    """Undirected edge index per facet corner, plus the edge list."""
    ids = {}
    per = np.empty((len(T), 3), dtype=np.int64)
    for f, tri in enumerate(T):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            j = ids.get(key)
            if j is None:
                j = ids[key] = len(ids)
            per[f, k] = j
    return per, ids


def adjoint_mesh(V, T, bangle=90.0):
    """The conjugate as a mesh, in the form where its area is exact.

    The conjugate of a conforming triangulation is NONCONFORMING: it
    carries one position per EDGE, and adjacent triangles meet only at
    those edge midpoints, not at shared vertices.  Brakke states the
    reconstruction directly (`fe/adjoint.cmd`, `write_conjugate`): the
    facet whose three edge positions are P1, P2, P3 becomes the triangle

        P1 + P2 - P3,   -P1 + P2 + P3,   P1 - P2 + P3,

    the unique triangle whose edge midpoints are P1, P2, P3 -- check:
    the midpoint of the first two is P2, of the second two P3, of the
    third and first P1.  Each such triangle is the Bonnet rotation of
    its parent about that parent's own normal, hence CONGRUENT to it, so
    the area is preserved facet by facet at any resolution.

    Two other reconstructions are wrong in ways that look plausible, and
    both were tried here first:

      * either conforming surface `discrete_adjoint` returns.  Those
        converge to the right area under refinement but never hit it
        exactly (corner mode: 2.5373 / 2.5196 / 2.5165 against 2.5179 /
        2.5146 / 2.5136), because forcing one position per vertex is an
        approximation and Brakke calls it a "tweak" for that reason.
        Use them when a conforming mesh is REQUIRED -- reflection groups
        need seams to weld -- and this one when area is being measured.
      * the medial triangles on P1, P2, P3 themselves.  Those ARE
        isometric, but a medial triangle has a QUARTER its parent's
        area, so they measure a quarter of the surface.

    The returned mesh is deliberately unwelded -- adjacent triangles
    share midpoints, not vertices -- because that is what the conjugate
    is.  Weld it afterwards if a closed mesh is wanted, and expect the
    seams to be exactly as good as the input surface is critical.
    """
    V = np.asarray(V, dtype=float)
    T = np.asarray(T, dtype=np.int64)
    P, per = _adjoint_edge_positions(V, T, bangle)
    p1 = P[per[:, 0]]
    p2 = P[per[:, 1]]
    p3 = P[per[:, 2]]
    pts = np.concatenate([p1 + p2 - p3, -p1 + p2 + p3, p1 - p2 + p3], axis=0)
    nf = len(T)
    faces = [(f, f + nf, f + 2 * nf) for f in range(nf)]
    return pts, faces


def _boundary_vertices(T):
    d = defaultdict(int)
    for tri in T:
        for k in range(3):
            d[(int(tri[k]), int(tri[(k + 1) % 3]))] += 1
    return {v for (a, b) in d if (b, a) not in d for v in (a, b)}


def _adjoint_edge_positions(V, T, bangle=90.0):
    """Conjugate positions, one per EDGE, by least-squares integration.

    Shared by `adjoint_mesh` and `discrete_adjoint`; see the note above
    `adjoint_mesh` for why the edge form is the primary one.
    """
    V = np.asarray(V, dtype=float)
    T = np.asarray(T, dtype=np.int64)
    per, _ids = _facet_edges(T)
    ne = int(per.max()) + 1
    P = np.zeros((ne, 3))
    known = np.zeros(ne, dtype=bool)

    e = np.empty((len(T), 3, 3))
    for k in range(3):
        e[:, k] = V[T[:, (k + 1) % 3]] - V[T[:, k]]
    n = np.cross(e[:, 0], e[:, 1])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(ln, 1e-300)

    bc = math.cos(math.radians(bangle))
    bs = math.sin(math.radians(bangle))

    # INTEGRATE the 1-form by least squares, with conjugate gradients.
    #
    # The relation P[next] - P[this] = -(bc e + bs n x e)/2 is a discrete
    # 1-form on the facet graph.  Integrating it by WALKING the mesh is
    # exact only if the form is exactly closed, which needs the surface
    # to be exactly discretely minimal -- and a relaxed surface never
    # is.  Worse, a walk commits to whichever facet reached an edge
    # first and dumps every inconsistency on the edges reached last, so
    # its residual RISES relative to the edge length as the mesh refines
    # (0.083 at 48x8, 0.116 at 96x16, 0.324 at 144x24) even while the
    # area converges.
    #
    # Least squares spreads the inconsistency instead: minimise
    #     sum over facets, over k, |P[e_{k+1}] - P[e_k] - w_{f,k}|^2.
    # The normal equations are a graph Laplacian on edge-adjacency,
    # singular only in the global translation, so CG converges on it
    # with the constant mode projected out.  Jacobi does NOT -- it was
    # tried at 600 sweeps and lost the bangle-0 identity entirely, which
    # is a solver failure rather than a formulation one.
    src = per[:, [0, 1, 2]].ravel()
    dst = per[:, [1, 2, 0]].ravel()
    W = np.empty((len(T) * 3, 3))
    for k in range(3):
        ko = (k + 2) % 3
        W[k::3] = -0.5 * (bc * e[:, ko] + bs * np.cross(n, e[:, ko]))
    # reorder to match src/dst raveling (facet-major, k within facet)
    W = np.concatenate([(-0.5 * (bc * e[:, (k + 2) % 3]
                                 + bs * np.cross(n, e[:, (k + 2) % 3])))[:, None]
                        for k in range(3)], axis=1).reshape(-1, 3)

    def _AtA(X):
        r = X[dst] - X[src]
        out = np.zeros_like(X)
        np.add.at(out, dst, r)
        np.add.at(out, src, -r)
        return out

    rhs = np.zeros((ne, 3))
    np.add.at(rhs, dst, W)
    np.add.at(rhs, src, -W)

    P = np.zeros((ne, 3))
    r = rhs - _AtA(P)
    r -= r.mean(0)                     # project out the constant mode
    d = r.copy()
    rs = float(np.sum(r * r))
    for _ in range(4000):
        if rs < 1e-24:
            break
        Ad = _AtA(d)
        denom = float(np.sum(d * Ad))
        if abs(denom) < 1e-300:
            break
        al = rs / denom
        P += al * d
        r -= al * Ad
        r -= r.mean(0)
        rs2 = float(np.sum(r * r))
        d = r + (rs2 / rs) * d
        rs = rs2

    return P, per


def discrete_adjoint(V, T, bangle=90.0, mode="corner"):
    """Conjugate of a discrete minimal surface (Pinkall-Polthier), as a
    CONFORMING mesh -- one position per vertex, same connectivity as the
    input.

    `bangle` sweeps the associate family: 0 returns the original, 90 the
    conjugate.  The honest conjugate is nonconforming (`adjoint_mesh`);
    this is the conforming approximation to it, which is what a
    reflection group needs, since reflecting a mesh whose triangles meet
    only at edge midpoints leaves no seams to weld.

    Two ways to get there, both implemented, `mode` selecting:

    "corner" (default) -- Brakke's own, from `adjoint.cmd`.  The exact
        nonconforming reconstruction gives every facet three corners
        (see `adjoint_mesh`); assign each to its vertex and AVERAGE over
        the incident facets.  Every averaged quantity is a genuine
        vertex position, so nothing systematically shrinks.

    "midpoint" -- least squares on (x_a + x_b)/2 = P_e, solved by CG.
        Very nearly as good (2.5388 / 2.5203 / 2.5168 against corner's
        2.5373 / 2.5196 / 2.5165, true areas 2.5179 / 2.5146 / 2.5136),
        and kept because it is the independent check on "corner": two
        different reconstructions agreeing to 6e-4 is worth more than
        either alone.

        Its history is a warning about blaming the model for the solver.
        This mode was once measured DIVERGING under refinement -- 2.5300
        / 2.0798 / 1.9025 -- and the midpoint operator was blamed, on the
        plausible argument that it damps the mesh's high-frequency part.
        The real cause was the 400 Jacobi sweeps then used to solve the
        normal equations: they simply had not converged, and the finer
        the mesh the further short they fell.  With CG the divergence is
        gone entirely.

    Note what is NOT an option: averaging the edge values P_e themselves.
    At bangle 0 those are the original edge midpoints, so a vertex is not
    their mean -- averaging pulls every vertex to its neighbourhood
    centroid and costs 6% of the area and 31% of the edge lengths at the
    one angle where the transform must be the identity.
    """
    V = np.asarray(V, dtype=float)
    T = np.asarray(T, dtype=np.int64)
    P, per = _adjoint_edge_positions(V, T, bangle)
    ne = len(P)

    if mode == "corner":
        p1 = P[per[:, 0]]
        p2 = P[per[:, 1]]
        p3 = P[per[:, 2]]
        # The corner-to-vertex assignment is forced by the midpoint
        # identity in `adjoint_mesh`: the pair of corners averaging to P1
        # must be the pair spanning the facet's first edge (v0, v1), and
        # so on round the triangle.
        acc = np.zeros((len(V), 3))
        cnt = np.zeros(len(V))
        for k, corner in enumerate((p1 - p2 + p3, p1 + p2 - p3,
                                    -p1 + p2 + p3)):
            np.add.at(acc, T[:, k], corner)
            np.add.at(cnt, T[:, k], 1.0)
        x = acc / np.maximum(cnt, 1.0)[:, None]
        return x - x.mean(0) + V.mean(0)

    if mode != "midpoint":
        raise ValueError("discrete_adjoint: unknown mode %r" % (mode,))

    # Least squares on (x_a + x_b)/2 = P_e.  Normal equations
    #     deg(v) x_v + sum_{w ~ v} x_w = 2 sum_{e in v} P_e,
    # singular only in the global translation, fixed by recentring.
    ends = np.empty((ne, 2), dtype=np.int64)
    for f in range(len(T)):
        for k in range(3):
            ends[int(per[f, k])] = (int(T[f, k]), int(T[f, (k + 1) % 3]))
    rhs = np.zeros((len(V), 3))
    deg = np.zeros(len(V))
    np.add.at(rhs, ends[:, 0], 2.0 * P)
    np.add.at(rhs, ends[:, 1], 2.0 * P)
    np.add.at(deg, ends[:, 0], 1.0)
    np.add.at(deg, ends[:, 1], 1.0)
    deg = np.maximum(deg, 1.0)

    def _AtA(X):
        y = deg[:, None] * X
        np.add.at(y, ends[:, 0], X[ends[:, 1]])
        np.add.at(y, ends[:, 1], X[ends[:, 0]])
        return y

    x = V - V.mean(0)
    r = rhs - _AtA(x)
    r -= r.mean(0)
    d = r.copy()
    rs = float(np.sum(r * r))
    for _ in range(2000):
        if rs <= 1e-24:
            break
        Ad = _AtA(d)
        Ad -= Ad.mean(0)
        alpha = rs / max(float(np.sum(d * Ad)), 1e-300)
        x += alpha * d
        r -= alpha * Ad
        rs_new = float(np.sum(r * r))
        d = r + (rs_new / max(rs, 1e-300)) * d
        rs = rs_new
    return x - x.mean(0) + V.mean(0)


# Schoen's ring-like surfaces (the R family), by relaxation
# ==========================================================================
# A SECOND construction route, and the only one that reaches these.
#
# Schoen's R_I (= Schwarz H), R_II and R_III are, in his own words in the
# 1970 NASA catalogue, "assembled from ring-like surfaces, each bounded
# by the opposite parallel triangles of a prism" -- (pi/3,pi/3,pi/3) for
# R_I, (pi/2,pi/4,pi/4) for R_II, (pi/2,pi/3,pi/6) for R_III.  Karcher
# (1989) section 5.2 builds the same objects as annular Plateau problems
# and calls them triangular catenoids.
#
# The exact-Weierstrass route does NOT reach R_III.  Karcher says why,
# and it is a property of the surfaces rather than a gap in anyone's
# effort: "RIII is not cut by planar symmetry lines into simply
# connected pieces.  RII has such symmetry lines but the conjugate
# contour is complicated, in particular not a Nitsche graph."  Brakke's
# Surface Evolver datafiles state the same problem the same way -- two
# fixed parallel triangles, everything between them free -- so this is
# what those datafiles are, transcribed rather than read at runtime
# (the extension cannot depend on a mirror).
#
# WHAT IS AND IS NOT CLAIMED.  This produces a DISCRETE minimal surface,
# certified by area minimisation and the Pinkall-Polthier cotan flow,
# not by integrating an exact Weierstrass representation.  It is a
# weaker claim than the `hexagonal` spec rows make and the gate reflects
# that: convergence is measured on AREA, which settles to four or five
# figures, and not on median |H|, which on a relaxed mesh measures
# triangle quality as much as it measures the surface.
#
# References:
# - A. H. Schoen, "Infinite periodic minimal surfaces without
#   self-intersections", NASA TN D-5541 (1970), Table II -- the R family
#   and the triangles bounding each.
# - H. Karcher, "The triply periodic minimal surfaces of Alan Schoen and
#   their constant mean curvature companions", manuscripta math. 64
#   (1989) 291-357, section 5.2 -- triangular catenoids, and the
#   obstruction quoted above.
# - U. Pinkall and K. Polthier, "Computing discrete minimal surfaces and
#   their conjugates", Experimental Mathematics 2(1) (1993) -- the flow
#   `minimize_area` runs.
# - K. A. Brakke, "The Surface Evolver", Experimental Mathematics 1(2)
#   (1992); datafiles RII.fe and RIII.fe.

# key -> (label, triangle vertices in the z = 0 plane, prism height).
# The triangles are Schoen's, and the heights are Brakke's `#define HT`.
# The contour need not be convex, or even simple.  Schoen's I-series is
# bounded by ROSETTES -- closed polylines that return to the origin
# several times, two petals for I-6 and I-8 and four for I-9 -- which is
# the "figure-8 wireframe" whose soap film Schoen recorded finding in
# October 1970.  `build_annulus_grid` spans any closed loop, so these
# need contour data and nothing else.
RING_SURFACES = {
    'R1': ("Schoen R-I / Schwarz H (ring form)",
           ((0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(0.75))), 0.5),
    'R2': ("Schoen R-II (ring form, genus 9)",
           ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), 0.2),
    'R3': ("Schoen R-III (ring form, genus 13)",
           ((0.0, 0.0), (math.sqrt(3.0), 0.0), (0.0, 3.0)), 0.5),
    # Two-petal rosettes.  I-6 also ships as an exact Weierstrass row, so
    # it is kept here as a CROSS-CHECK between the two routes rather than
    # as a second way to offer the same surface.
    'I6': ("Schoen I-6 (ring form, genus 5)",
           ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
            (0.0, 0.0), (0.0, -1.0), (-1.0, -1.0), (-1.0, 0.0)), 0.8),
    'I8': ("Schoen I-8 (ring form)",
           ((0.0, 0.0), (1.0, 0.0), (0.5, 0.5), (0.0, 1.0),
            (0.0, 0.0), (0.0, -1.0), (-0.5, -0.5), (-1.0, 0.0)), 0.5),
    # Four petals.
    'I9': ("Schoen I-9 (ring form)",
           ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0),
            (0.0, 0.0), (0.0, 1.0), (-1.0, 1.0),
            (0.0, 0.0), (-1.0, 0.0), (-1.0, -1.0),
            (0.0, 0.0), (0.0, -1.0), (1.0, -1.0)), 0.5),
}


# Half-turn generators for the ring surfaces, transcribed from the
# `view_transform_generators` blocks of Brakke's datafiles.  Each is a
# 180-degree rotation about one edge of the bounding prism: three about
# the edges of the bottom triangle, three about the top ones.  Reflecting
# the annulus in these is Schwarz's principle applied to the straight
# boundary lines, and it is what turns one "triangular catenoid" into a
# piece of the periodic surface.
#
# Stored as (3x3 rotation, translation), the two halves of the 4x4 the
# datafile prints.
def _halfturn_pair(rot, tx, ty, ht):
    """The datafile's generators come in pairs: one about a bottom edge
    and the same rotation about the corresponding top edge, differing
    only by a z offset of 2*HT."""
    return [(rot, (tx, ty, 0.0)), (rot, (tx, ty, 2.0 * ht))]


def ring_generators(key):
    """The tiling generators for one ring surface, or None.

    The R family and the I family do NOT share generators, and assuming
    they do is a silent error rather than a loud one: applying the R
    half-turns to I-8 welds into 244 over-shared edges, and to I-9 into
    14 266 while halving the vertex count -- coincident duplicate sheets,
    which no topological count catches on its own.  So each key declares
    its own, transcribed from its datafile's own
    `view_transform_generators` block, and a key with none returns None
    and is not tiled.

    Note the datafile writes its 4x4 matrices ROW-major and inline, so
    "1 0 0 2*xsize  0 1 0 0  0 0 1 0  0 0 0 1" is a translation by
    (2*xsize, 0, 0), not a shear.
    """
    _label, tri, ht = RING_SURFACES[key]
    rx = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
    ry = ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
    ident = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    rotz = ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    if key == 'R3':
        c = math.sqrt(3.0)
        rc = ((-0.5, -c / 2.0, 0.0), (-math.sqrt(0.75), 0.5, 0.0),
              (0.0, 0.0, -1.0))
        return (_halfturn_pair(rx, 0.0, 0.0, ht)
                + _halfturn_pair(ry, 0.0, 0.0, ht)
                + _halfturn_pair(rc, 3.0 * c / 2.0, 1.5, ht))
    if key == 'R2':
        rc = ((0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        return (_halfturn_pair(rx, 0.0, 0.0, ht)
                + _halfturn_pair(ry, 0.0, 0.0, ht)
                + _halfturn_pair(rc, 1.0, 1.0, ht))
    if key == 'I6':
        return [(ident, (2.0, 0.0, 0.0)), (ident, (0.0, 2.0, 0.0)),
                (rotz, (0.0, 0.0, ht))]
    if key == 'I8':
        return [(ident, (2.0, 0.0, 0.0)),
                (rotz, (1.0, 1.0, 0.0)),          # translation with twist
                (rotz, (0.0, 0.0, ht))]
    if key == 'I9':
        # I-9's third generator is the MIRROR-like ((0,1,0),(1,0,0),z),
        # not the rotation the other two use -- the datafile prints
        # "0 1 0 0   1 0 0 0" where I-6 and I-8 print "-1 0 0 0".
        swapxy = ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        return [(ident, (2.0, 0.0, 0.0)), (ident, (0.0, 2.0, 0.0)),
                (swapxy, (0.0, 0.0, ht))]
    return None


def _mat(rot, t):
    M = np.eye(4)
    M[:3, :3] = np.asarray(rot, dtype=float)
    M[:3, 3] = np.asarray(t, dtype=float)
    return M


# Brakke's `view_transform_generators`, transcribed VERBATIM, and his
# cell words with them.
#
# This is the short way round, and it took far too long to take it.  The
# engine's own reflection generators are DERIVED -- classify the patch's
# boundary curves, guess which are mirrors or axes, rebuild the group --
# and for these surfaces that fails, because the group is not generated
# by reflections at all: it is translations and screws.  But these rows
# are relaxed on Brakke's OWN contours, so they already sit in his
# coordinate frame, and his matrices apply literally.  Nothing needs
# deriving.
#
# The matrices below are the datafile text with its parameters
# substituted (I-8 zsize 0.5, I-9 height 0.5, R-III HT 0.5), which are
# the same numbers `RING_SURFACES` above builds the contours with.
_R90M = ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
_S3 = math.sqrt(3.0)
_RIII_A = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
_RIII_B = ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
_RIII_C = ((-0.5, -_S3 / 2.0, 0.0), (-math.sqrt(0.75), 0.5, 0.0),
           (0.0, 0.0, -1.0))

RING_CELLS = {
    # I-8.fe: a x-translation, b a 1,1 translation WITH TWIST, c a screw
    # up the z axis.  `layers := { transform_expr "bac" }`.
    'I8': (lambda: {'a': _mat(np.eye(3), (2.0, 0.0, 0.0)),
                    'b': _mat(_R90M, (1.0, 1.0, 0.0)),
                    'c': _mat(_R90M, (0.0, 0.0, 0.5))},
           ('bac',)),
    # I-9.fe: two translations and a screw whose rotation part has
    # determinant -1 -- it is a rotoreflection, not a half-turn, and
    # copying the sign wrong is the difference between a clean cell and
    # 1380 over-shared edges.  `layers := { transform_expr "abc" }`.
    'I9': (lambda: {'a': _mat(np.eye(3), (2.0, 0.0, 0.0)),
                    'b': _mat(np.eye(3), (0.0, 2.0, 0.0)),
                    'c': _mat(((0.0, 1.0, 0.0), (1.0, 0.0, 0.0),
                               (0.0, 0.0, 1.0)), (0.0, 0.0, 0.5))},
           ('abc',)),
    # RIII.fe: six half-turns, one about each edge of the prism -- three
    # about the bottom triangle and the same three raised by 2*HT.
    # `layers` is a flat sheet, `stack12` a column.
    'R3': (lambda: {'a': _mat(_RIII_A, (0.0, 0.0, 0.0)),
                    'b': _mat(_RIII_B, (0.0, 0.0, 0.0)),
                    'c': _mat(_RIII_C, (3.0 * _S3 / 2.0, 1.5, 0.0)),
                    'd': _mat(_RIII_A, (0.0, 0.0, 1.0)),
                    'e': _mat(_RIII_B, (0.0, 0.0, 1.0)),
                    'f': _mat(_RIII_C, (3.0 * _S3 / 2.0, 1.5, 1.0))},
           ('fdfedfe', 'febfefe')),
}


def ring_cell_assemble(key, V, quads, tol=1e-4):
    """Assemble a ring surface with the datafile's own word, or None.

    Gated exactly like the reflection routes: duplicate faces,
    over-shared edges and connectedness, and a word that fails any of
    them is refused rather than shipped.
    """
    entry = RING_CELLS.get(key)
    if entry is None:
        return None
    lets, words = entry[0](), entry[1]
    V = np.asarray(V, dtype=float)
    quads = [tuple(f) for f in quads]
    for word in words:
        mats = eval_transform_expr(lets, word)
        pts = np.concatenate([V @ M[:3, :3].T + M[:3, 3] for M in mats])
        nV = len(V)
        faces = []
        for j, M in enumerate(mats):
            flip = float(np.linalg.det(M[:3, :3])) < 0.0
            for f in quads:
                g = tuple(i + j * nV for i in f)
                faces.append(g[::-1] if flip else g)
        span = float(np.max(pts.max(0) - pts.min(0))) or 1.0
        W, wf = _weld_points(pts, faces, tol * span)
        dup, over, comps = _orbit_defects(W, wf)
        if dup == 0 and over == 0 and comps == 1:
            return W, wf, len(mats), word
    return None


def ring_tile(V, quads, key, depth=2, tol=1e-7):
    """Close the group generated by `ring_generators` up to `depth`
    words and emit the welded orbit of the patch.

    The orbit is deduplicated by the transform, not by the mesh: two
    different words that give the same isometry would otherwise each
    contribute a copy, and coincident sheets are invisible to any
    topological count -- the failure that once rendered CLP-with-a-handle
    as leopard spots.
    """
    V = np.asarray(V, dtype=float)
    seen = {}
    ident = (np.eye(3), np.zeros(3))

    def keyof(R, t):
        return tuple(np.round(np.concatenate([R.ravel(), t]), 7))

    frontier = [ident]
    seen[keyof(*ident)] = ident
    raw = ring_generators(key)
    if raw is None:
        return V, [tuple(int(i) for i in q) for q in quads], 1
    gens = [(np.array(R, float), np.array(t, float)) for R, t in raw]
    for _ in range(depth):
        nxt = []
        for R0, t0 in frontier:
            for R1, t1 in gens:
                R = R1 @ R0
                t = R1 @ t0 + t1
                k = keyof(R, t)
                if k not in seen:
                    seen[k] = (R, t)
                    nxt.append((R, t))
        frontier = nxt
        if not frontier:
            break
    Vs, Qs, base = [], [], 0
    for R, t in seen.values():
        Vs.append(V @ R.T + t)
        flip = np.linalg.det(R) < 0.0
        for q in quads:
            f = tuple(int(i) + base for i in q)
            Qs.append(f[::-1] if flip else f)
        base += len(V)
    return np.concatenate(Vs, 0), Qs, len(seen)


def ring_tile_checked(V, quads, key, depth=2):
    """Tile, weld, and ACCEPT ONLY IF the result is a surface.

    The discriminator is DUPLICATE FACES, not over-shared edges, and the
    difference is the whole point.  These contours are rosettes: the
    boundary curve passes through the origin two or four times, so the
    assembled surface genuinely has lines where four sheets meet, at the
    origin and at every lattice translate of it.  Over-shared edges
    THERE are real geometry -- the same situation as the even-k
    Fischer-Koch surfaces, whose line self-intersection is a classical
    property rather than a meshing defect.  Rejecting on over-shared
    edges alone would therefore throw away correct tilings.

    Coincident duplicate COPIES are the actual failure, and they are
    what `hexagonal._assembly_ok` was written to catch after a stack of
    overlapping patches once shipped rendering as leopard spots.  They
    show up as faces sharing a centroid, which no component count and no
    edge count notices.

    Measured at depth 2, the two are cleanly separated:

        R-2, R-3, I-9   0 over-shared, 0 duplicate      -> accepted
        I-6          1390 over-shared, 368 duplicate    -> refused
        I-8            78 over-shared,   0 duplicate    -> refused

    I-6 fails on duplicates outright.  I-8 has none, but only 5% of its
    over-shared edges lie near a pinch line, so they are not the rosette
    self-touching either and its generator set is not yet right.  Both
    fall back to the single relaxed patch, which is honest: one annulus
    IS a piece of the surface, whereas a stack of overlapping copies is
    not.
    """
    try:
        VT, QT, n = ring_tile(V, quads, key, depth=depth)
    except Exception:
        return np.asarray(V, float), [tuple(int(i) for i in q)
                                      for q in quads], 1
    if n <= 1:
        return VT, QT, 1
    VT = np.asarray(VT, float)
    span = float(np.max(VT.max(0) - VT.min(0)))
    W, QQ = _weld_points(VT, QT, 1e-4 * max(span, 1e-12))

    cent = {}
    for f in QQ:
        c = tuple(np.round(W[list(f)].mean(0), 6))
        cent[c] = cent.get(c, 0) + 1
    if any(v > 1 for v in cent.values()):
        return np.asarray(V, float), [tuple(int(i) for i in q)
                                      for q in quads], 1

    ec = {}
    for f in QQ:
        m = len(f)
        for t in range(m):
            a, b = f[t], f[(t + 1) % m]
            e = (a, b) if a < b else (b, a)
            ec[e] = ec.get(e, 0) + 1
    # CONNECTEDNESS, for the same reason `hexagonal._assembly_ok` gained
    # it: I-8's depth-1 orbit welds into THREE pieces (12288 + 6144 +
    # 6144 vertices) while its single patch is one, and a surface that
    # falls apart is wrong however clean its edges are.
    nv = len(W)
    parent = list(range(nv))

    def _find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for f in QQ:
        r0 = _find(int(f[0]))
        for j in range(1, len(f)):
            rj = _find(int(f[j]))
            if rj != r0:
                parent[rj] = r0
    if len({_find(int(i)) for f in QQ for i in f}) > 1:
        return np.asarray(V, float), [tuple(int(i) for i in q)
                                      for q in quads], 1

    over = [e for e, c in ec.items() if c > 2]
    if over:
        # tolerated only where they ARE the rosette's own pinch: within
        # a tenth of a cell of a lattice node of the 2x2 translations
        P = np.array([0.5 * (W[e[0]] + W[e[1]]) for e in over])
        d = np.hypot(((P[:, 0] + 1.0) % 2.0) - 1.0,
                     ((P[:, 1] + 1.0) % 2.0) - 1.0)
        if not np.all(d < 0.10):
            return np.asarray(V, float), [tuple(int(i) for i in q)
                                          for q in quads], 1
    return W, QQ, n


def _weld_remap(V, tol):
    """(kept coordinates, old->new index map) for a `tol` weld.

    Vectorized, with the dict pass's exact semantics: the key is
    round(V/tol), the FIRST occurrence of a key keeps both its
    coordinates and its output rank.  np.lexsort is stable, so equal
    keys stay in original order and each sorted run's head IS the
    first occurrence."""
    V = np.asarray(V, dtype=float)
    n = len(V)
    if n == 0:
        return V, np.empty(0, dtype=np.int64)
    keys = np.round(V / max(tol, 1e-30)).astype(np.int64)
    idx = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    sk = keys[idx]
    new = np.empty(n, dtype=bool)
    new[0] = True
    new[1:] = np.any(sk[1:] != sk[:-1], axis=1)
    gid_sorted = np.cumsum(new) - 1
    first = idx[new]                          # first original index per group
    order = np.argsort(first, kind='stable')  # groups by first appearance
    rank = np.empty(len(first), dtype=np.int64)
    rank[order] = np.arange(len(first))
    remap = np.empty(n, dtype=np.int64)
    remap[idx] = rank[gid_sorted]
    return V[first[order]], remap


def _remap_faces(faces, remap):
    """Reindex faces, collapsing consecutive duplicate corners.

    Same output, in the same order, as the historical per-face loop
    (keep corner i iff it differs from corner (i+1) mod n; drop faces
    left with fewer than 3 corners) -- but faces of equal arity are
    remapped and screened as single array operations, because this
    loop over 11.5 million faces was most of what made tiling a block
    slow.  `faces` may be a list of tuples (mixed arity welcome;
    output order preserved), a single 2-D integer array, or a list of
    2-D integer arrays (one block per arity, output in block order --
    the internal fast path `tile_periodic` uses, where face order has
    no consumer)."""
    def _one_block(F0):
        if not len(F0):
            return []
        F = remap[np.asarray(F0, dtype=np.int64)]
        keep = F != np.roll(F, -1, axis=1)
        cnt = keep.sum(axis=1)
        clean = cnt == F.shape[1]
        if bool(np.all(clean)):
            return [tuple(r) for r in F.tolist()]
        got = [None] * len(F)
        for p in np.flatnonzero(clean).tolist():
            got[p] = tuple(F[p].tolist())
        # the rare degenerate rows: collapse per row, old semantics
        for j in np.flatnonzero(~clean & (cnt >= 3)).tolist():
            got[j] = tuple(F[j][keep[j]].tolist())
        return [f for f in got if f is not None]

    if isinstance(faces, np.ndarray) and faces.ndim == 2:
        return _one_block(faces)
    if (isinstance(faces, list) and faces
            and isinstance(faces[0], np.ndarray)
            and getattr(faces[0], 'ndim', 0) == 2):
        out = []
        for F0 in faces:
            out.extend(_one_block(F0))
        return out
    by_len = {}
    for i, f in enumerate(faces):
        by_len.setdefault(len(f), []).append(i)
    out = [None] * len(faces)
    for where in by_len.values():
        F0 = np.asarray([faces[i] for i in where], dtype=np.int64)
        F = remap[F0]
        keep = F != np.roll(F, -1, axis=1)
        cnt = keep.sum(axis=1)
        clean = cnt == F.shape[1]
        pos = np.asarray(where, dtype=np.int64)
        for p, row in zip(pos[clean].tolist(), F[clean].tolist()):
            out[p] = tuple(row)
        # the rare degenerate rows: collapse per row, old semantics
        for j in np.flatnonzero(~clean & (cnt >= 3)).tolist():
            out[where[j]] = tuple(F[j][keep[j]].tolist())
    return [f for f in out if f is not None]


def _weld_points(V, faces, tol):
    """Merge vertices within `tol` and reindex."""
    W, remap = _weld_remap(V, tol)
    return W, _remap_faces(faces, remap)


def group_slide_planes(slide, nrows):
    """Regroup per-plane slide entries by the ROWS they act on.

    A corner vertex constrained to two planes is one point on the LINE
    where they cross, not two independent single-plane problems.  Handled
    as the latter -- projecting onto one plane and then the other -- the
    two projections undo each other whenever the planes are oblique, and
    for these datafiles they meet at 45 degrees.  Evolver solves the
    whole set at a vertex jointly, through one small Gram system
    (`constr_proj` in its `cnstrnt.c`), and so does `project_rows` below.

    Returns `[(rows, [(vec, off), ...]), ...]`, one entry per distinct
    set of rows.
    """
    by_rows = {}
    for rows, vec, off in slide:
        key = (int(rows[0]), int(rows[-1]), len(rows))
        by_rows.setdefault(key, [np.asarray(rows), []])[1].append(
            (np.asarray(vec, dtype=float), float(off)))
    return [(v[0], v[1]) for v in by_rows.values()]


def project_rows(X, groups):
    """Put each row group on ALL of its planes at once.

    One Newton step on the joint system: with normals `n_i` and offsets
    `c_i`, solve `G a = r` where `G_ij = n_i . n_j` and `r_i = c_i -
    n_i . x`, then move by `sum a_i n_i`.  Linear constraints, so one
    step lands exactly; a couple more cost nothing and cover round-off.
    """
    for rows, planes in groups:
        if len(planes) == 1:
            vec, off = planes[0]
            X[rows] -= ((X[rows] @ vec - off)
                        / float(vec @ vec))[:, None] * vec
            continue
        N = np.array([p[0] for p in planes], dtype=float)
        c = np.array([p[1] for p in planes], dtype=float)
        G = N @ N.T
        for _ in range(3):
            r = c[None, :] - X[rows] @ N.T
            try:
                a = np.linalg.solve(G, r.T).T
            except np.linalg.LinAlgError:
                a = np.linalg.lstsq(G, r.T, rcond=None)[0].T
            X[rows] += a @ N
    return X


def project_rows_tangent(g, groups):
    """Remove from `g` the component normal to each group's planes.

    The velocity has to be tangent to EVERY constraint at that vertex
    before the vertex moves, which for two planes means along their
    intersection line -- not tangent to one and then the other.
    """
    for rows, planes in groups:
        N = np.array([p[0] for p in planes], dtype=float)
        N = N / np.linalg.norm(N, axis=1, keepdims=True)
        if len(planes) == 1:
            g[rows] -= (g[rows] @ N[0])[:, None] * N[0]
            continue
        G = N @ N.T
        try:
            a = np.linalg.solve(G, (g[rows] @ N.T).T).T
        except np.linalg.LinAlgError:
            a = np.linalg.lstsq(G, (g[rows] @ N.T).T, rcond=None)[0].T
        g[rows] -= a @ N
    return g


def fe_slide_planes(fe, arc_of, corners, nrows):
    """Boundary rows that are FREE on a plane, and the plane they run on.

    A datafile's boundary is not automatically a given contour.  An edge
    written `4  3 2 constraint 1` slides on the plane of constraint 1
    while the surface minimises, and a vertex written `1 ... constraints
    1 3` slides along the line where two planes cross.  Both are outputs
    of the solve, not inputs to it.

    Whole datafiles are built this way, not just the odd arc: Schwarz P,
    Schwarz D, Neovius and Schoen's I-WP pin NOTHING.  Each starts life
    as a flat quadrilateral -- pcell's four corners all have x = 0.5 --
    and every edge slides in its own mirror plane until the surface
    curves into shape.  Spanning that quadrilateral as if it were the
    contour returns the flat square it already is, which is exactly what
    those four cells were: a faceted plate, assembled 48 times into a
    star, passing every topological check.
    """
    slide = []
    at_corner = np.zeros(nrows, dtype=bool)
    at_corner[list(corners.values())] = True
    for eid, cons in sorted(getattr(fe, 'edge_constraints', {}).items()):
        if eid in getattr(fe, 'edge_fixed', ()):
            continue
        rows = np.nonzero((arc_of == eid) & ~at_corner)[0]
        if not len(rows):
            continue
        for n in cons:
            pl = fe.constraint_plane(n, fe.params)
            if pl is not None and pl[2] is None:
                slide.append((rows, pl[0], pl[1]))
    for vid, row in sorted(corners.items()):
        if vid in getattr(fe, 'vertex_fixed', ()):
            continue
        for n in getattr(fe, 'vertex_constraints', {}).get(vid, ()):
            pl = fe.constraint_plane(n, fe.params)
            if pl is not None and pl[2] is None:
                slide.append((np.array([row]), pl[0], pl[1]))
    return slide


def _gg_warm_boundary(fe, V, arc_of, corners, rims):
    """Warm-start the free boundary from the datafile's own evolution.

    A fixed-connectivity sliding solve can settle into the wrong
    discrete basin: on the Schoen starfish family the sliding corner
    stalls on a ridge (in-plane gradient ~2e-5 against a raw gradient
    of 0.31, no descent direction along the valley), 0.4% high in area
    but far enough out of position that the framed adjoint misses its
    constraint planes and the assembled cell falls apart into pieces.
    Evolver's `gg` scripts escape by interleaving descent with
    remeshing -- refine, equiangulate, vertex-average -- which our
    structured grid cannot do.

    So run the datafile's own `gg` with `minsurf.evolve` (a port of
    exactly that solver path) on its own coarse-to-fine mesh, and copy
    the SOLVED free arcs and sliding corners onto this grid's rim.
    Warm-started this way the fixed-grid solve provably stays in the
    good basin (measured before the port existed, with Evolver's output
    as the source: discrete area 11.3263 < 11.3533 at the stall, and
    the solve does not slide back).

    Rows on fixed arcs are left untouched.  Returns the warmed copy of
    `V`, or None when the port does not apply (no `gg`, nonlinear
    constraints, an arc that failed to chain) -- the caller then simply
    runs the cold solve it always ran.
    """
    try:
        from . import evolve
    except ImportError:                  # flat headless import
        import evolve
    try:
        got = evolve.gg_arc_positions(fe)
    except Exception:
        return None
    if got is None:
        return None
    arcs, cpos = got
    # the free arcs: exactly the ones fe_slide_planes lets slide
    free_eids = []
    for eid, cons in sorted(getattr(fe, 'edge_constraints', {}).items()):
        if eid in getattr(fe, 'edge_fixed', ()):
            continue
        for n in cons:
            pl = fe.constraint_plane(n, fe.params)
            if pl is not None and pl[2] is None:
                free_eids.append(eid)
                break
    if not free_eids:
        return None
    V = np.array(V, dtype=float)
    corner_rows = set(corners.values())
    for eid in free_eids:
        poly = arcs.get(eid)
        if poly is None or len(poly) < 2:
            return None
        va, vb = fe.edges[eid]
        pa = np.asarray(fe.vertices[va], float)
        pb = np.asarray(fe.vertices[vb], float)
        chord = float(np.linalg.norm(pb - pa))
        if chord <= 0.0:
            return None
        seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] <= 0.0:
            return None
        for lo, hi in rims:
            rows = [r for r in range(lo, hi)
                    if arc_of[r] == eid and r not in corner_rows]
            for r in rows:
                # the initial rim samples lie ON the straight datafile
                # segment, so the sample's fraction along the arc is
                # exact -- no index bookkeeping to get subtly wrong
                f = float(np.linalg.norm(V[r] - pa)) / chord
                f = min(max(f, 0.0), 1.0)
                t = f * s[-1]
                for a in range(3):
                    V[r, a] = np.interp(t, s, poly[:, a])
    for vid, row in corners.items():
        if vid in getattr(fe, 'vertex_fixed', ()):
            continue
        if not getattr(fe, 'vertex_constraints', {}).get(vid):
            continue
        if vid in cpos:
            V[row] = cpos[vid]
    return V


def fe_grid(fe, m=96, rings=14):
    """Span the datafile's boundary, carrying its arc and corner labels.

    Returns `(V, quads, fixed, arc_of, corners, rims)`.  One boundary
    loop is a disk and two are an annulus; the labels are what let the
    constraints reach the right part of the boundary afterwards.
    """
    chains = fe.boundary_chains()
    if not chains or len(chains) > 2:
        return None
    lps, arcs, cors = [], [], []
    for vids, eids in chains:
        poly = np.asarray([fe.vertices[v] for v in vids], dtype=float)
        pts, idx, cor = resample_indexed(poly, m)
        lps.append(pts)
        arcs.append(np.asarray([eids[i] for i in idx], dtype=np.int64))
        cors.append({vids[k]: int(cor[k]) for k in range(len(vids))})
    if len(lps) == 1:
        V, quads, fixed = build_disk_grid(lps[0], rings)
        arc_of = np.full(len(V), -1, dtype=np.int64)
        arc_of[:m] = arcs[0]
        return (V, quads, fixed, arc_of, cors[0], [(0, m)])
    (la, lb), (aa, ab), (ca, cb) = lps, arcs, cors
    if float(np.mean(la[:, 2])) > float(np.mean(lb[:, 2])):
        la, lb, aa, ab, ca, cb = lb, la, ab, aa, cb, ca
    # Pair the two rims by trying every shift AND both directions.
    #
    # A single nearest-point match is not enough.  The two boundary
    # circuits of an oriented surface run in OPPOSITE senses, so pairing
    # them index-wise as they come rules the annulus with a half-twist:
    # for Schoen I-6 that turned one annulus into two independent square
    # tubes past their stability limit, which then collapsed onto the
    # axis and rendered as flat sheets.  Minimising the total pairing
    # distance over shifts and reversal picks the ruling that does not
    # twist.
    best, flip, roll = None, False, 0
    for rev in (False, True):
        cand = lb[::-1] if rev else lb
        for j in range(m):
            d = float(np.sum((la - np.roll(cand, -j, axis=0)) ** 2))
            if best is None or d < best:
                best, flip, roll = d, rev, j
    if flip:
        lb, ab = lb[::-1], ab[::-1]
        cb = {v: (m - 1 - i) % m for v, i in cb.items()}
    lb, ab = np.roll(lb, -roll, axis=0), np.roll(ab, -roll)
    cb = {v: (i - roll) % m for v, i in cb.items()}
    V, quads, fixed = build_annulus_grid(la, lb, rings)
    nb = len(V) - m
    arc_of = np.full(len(V), -1, dtype=np.int64)
    arc_of[:m], arc_of[nb:] = aa, ab
    corners = dict(ca)
    corners.update({v: nb + i for v, i in cb.items()})
    return (V, quads, fixed, arc_of, corners, [(0, m), (nb, nb + m)])


def fe_pinned_patch(source, m=96, rings=14, iters=300):
    """Relax a NON-adjoint datafile's surface, honouring its constraints.

    The counterpart of `fe_adjoint_patch` for the files that define their
    surface directly rather than as a conjugate.  It is not simply "span
    the polygon": see `fe_slide_planes` for why four of these datafiles
    hand you a flat square and expect the solve to curve it.
    """
    from . import fedata
    fe = fedata.read(source) if isinstance(source, str) else source
    got = fe_grid(fe, m=m, rings=rings)
    if got is None:
        return None
    V, quads, fixed, arc_of, corners, rims = got
    V = np.asarray(V, dtype=float)
    fixed = np.asarray(fixed, dtype=bool)
    T = np.asarray(_quads_to_tris(quads))
    # Hold the volume, but ONLY where our volume functional can be shown
    # to be the one the datafile means.  The test is the datafile's own
    # starting configuration: Brakke sets these up already satisfying
    # their volume constraint, so if our number does not reproduce the
    # declared target there, we are computing some other quantity and
    # driving it would do more harm than leaving it alone.  pcell
    # reproduces 1/12 exactly; Neovius states its volume through a custom
    # `quantity` integrand we do not model yet, and misses, so it stays
    # on the sliding solve -- where it is already within 5% of Evolver.
    slide = fe_slide_planes(fe, arc_of, corners, len(V))
    target = fe.body_volume() if slide else None
    if target is not None:
        v0 = fe_volume(fe, V, T, arc_of)
        if abs(v0 - target) <= 1e-3 * max(1.0, abs(target)):
            V = minimize_area_at_volume(fe, V, T, fixed, slide, arc_of,
                                        float(target),
                                        outer_iters=max(1600, iters * 5))
            return (V, [tuple(f) for f in quads],
                    [np.array(V[a:b]) for a, b in rims])
    if slide:
        # Generous, because this loop exits as soon as the line search
        # stops improving.  The old cap of `iters // 6` was stopping the
        # descent while it was still moving: Schwarz P needed about 1500
        # passes to reach Evolver's answer and was being given 50, which
        # left it 14% high with visibly flat panels.  Schoen's I-WP,
        # Schwarz D and Neovius were all short in the same way.
        V = minimize_area_sliding(V.copy(), T, fixed, slide,
                                  outer_iters=max(1500, iters * 4))
    else:
        V = np.asarray(minimize_area(V.copy(), T, fixed, outer_iters=iters),
                       dtype=float)
    # The SOLVED boundary, not the datafile's.  For a file whose boundary
    # slides, the loop it starts from is not the loop it ends on -- it is
    # the flat quadrilateral the solve exists to curve -- so baking the
    # declared loops and re-spanning them at runtime threw the whole
    # solve away and handed back the flat plate again.  Schwarz P, D,
    # Neovius, I-WP and C(D) all shipped that way even after the solver
    # itself was right.
    return V, [tuple(f) for f in quads], [np.array(V[a:b]) for a, b in rims]


def _frame_slide(econ, planes, arc_of, corners, corner_planes, fe):
    """The boundary conditions `frame` hands Evolver for its final
    `hessian`, as `minimize_area_sliding` entries.

    An arc under ONE constraint plane is free in it; an arc under two is
    a straight edge on their common line, and every datafile here also
    `fix`es those, vertices included.  A corner between two free arcs
    slides on both planes -- along their line -- as Evolver's vertex with
    two constraints does; a corner touching a fixed edge is fixed."""
    nplanes = {}
    for eid, cons in econ.items():
        nplanes[eid] = sum(1 for n in cons if n in planes)
    corner_rows = set(corners.values())
    slide = []
    for eid, cons in sorted(econ.items()):
        pls = [planes[n] for n in cons if n in planes]
        if len(pls) != 1:
            continue
        rows = np.array([r for r in np.nonzero(arc_of == eid)[0]
                         if r not in corner_rows], dtype=np.int64)
        if len(rows):
            slide.append((rows, pls[0][0], pls[0][1]))
    for vids, eids in fe.boundary_chains():
        ne = len(eids)
        for k, vid in enumerate(vids):
            row = corners.get(vid)
            if row is None or row not in corner_planes:
                continue
            adj = (eids[k % ne], eids[(k - 1) % ne])
            if any(nplanes.get(e, 0) != 1 for e in adj):
                continue
            for vec, off in corner_planes[row]:
                slide.append((np.array([row]), vec, off))
    return slide


def fe_adjoint_patch(source, m=96, rings=14, iters=300, relax_iters=120,
                     slide_frame=False, slide_iters=1500, gg_mesh=True):
    """Rebuild an ADJOINT datafile's cell the way the datafile does it.

    Roughly half of Brakke's periodic collection is written as an
    adjoint: the datafile pins a polygon, and the surface you want is the
    CONJUGATE of the disk that polygon spans.  Conjugating is only the
    first step, though, and the steps after it are what a static reading
    of the file misses.  The conjugate is minimal but arrives at an
    arbitrary position and scale, so each file carries a `frame` command
    that moves it -- reads a corner height here, a minimum there,
    translates, rescales -- and only then declares which boundary arc
    lies on which mirror plane.

    So this runs the file: span, conjugate, execute `frame`, land each
    arc on the plane `frame` assigned it, and relax the interior back.
    Reproducing the placement by inspection instead, or matching arcs to
    constraints by their order, is what left most of this collection
    coming out as disjoint sheets -- Evolver evolves all of these
    without complaint, so a refusal was always a defect here.

    Returns `(points, quads, letters, env, loops)`; `loops` is the
    conjugate's own boundary, which is what gets baked, because a
    contour is all the shipped code needs to span the patch again.
    """
    from . import fedata
    fe = fedata.read(source) if isinstance(source, str) else source
    chains = fe.boundary_chains()
    if not chains or len(chains) > 2:
        return None
    # Where the port runs the datafile's own `gg`, conjugate ITS mesh.
    # It is the surface Evolver conjugates -- refined, equiangulated and
    # vertex-averaged as it went, with the triangles concentrated where
    # Brakke's recipe puts them -- and our discrete adjoint reproduces
    # Evolver's on Evolver's own pre-adjoint mesh to 3.5e-5.  Re-solving
    # on a fixed grid instead, even warm-started from the port, put
    # Schoen's Manta 1.0033 x Evolver with its boundary 1% of the span
    # off its mirrors, and a corner 38 degrees off square: seams.
    got = _gg_web_grid(fe) if gg_mesh else None
    if got is not None:
        V, T, fixed, arc_of, corners, rims = got
        quads = [tuple(int(i) for i in t) for t in T]
        W0 = np.asarray(discrete_adjoint(V, T, bangle=90.0, mode='corner'),
                        dtype=float)
        return _adjoint_frame(fe, W0, T, quads, fixed, arc_of, corners,
                              rims, relax_iters, slide_frame, slide_iters)
    lps, arcs, cors = [], [], []
    for vids, eids in chains:
        poly = np.asarray([fe.vertices[v] for v in vids], dtype=float)
        pts, idx, cor = resample_indexed(poly, m)
        lps.append(pts)
        arcs.append(np.asarray([eids[i] for i in idx], dtype=np.int64))
        cors.append({vids[k]: int(cor[k]) for k in range(len(vids))})
    if len(lps) == 1:
        V, quads, fixed = build_disk_grid(lps[0], rings)
        arc_of = np.full(len(V), -1, dtype=np.int64)
        arc_of[:m] = arcs[0]
        corners = cors[0]
        rims = [(0, m)]
    else:
        (la, lb), (aa, ab), (ca, cb) = lps, arcs, cors
        if float(np.mean(la[:, 2])) > float(np.mean(lb[:, 2])):
            la, lb, aa, ab, ca, cb = lb, la, ab, aa, cb, ca
        j = int(np.argmin(np.linalg.norm(lb - la[0], axis=1)))
        lb, ab = np.roll(lb, -j, axis=0), np.roll(ab, -j)
        cb = {v: (i - j) % m for v, i in cb.items()}
        V, quads, fixed = build_annulus_grid(la, lb, rings)
        nb = len(V) - m
        arc_of = np.full(len(V), -1, dtype=np.int64)
        arc_of[:m], arc_of[nb:] = aa, ab
        corners = dict(ca)
        corners.update({v: nb + i for v, i in cb.items()})
        rims = [(0, m), (nb, nb + m)]
    V = np.asarray(V, dtype=float)
    fixed = np.asarray(fixed, dtype=bool)
    T = np.asarray(_quads_to_tris(quads))

    # Arcs the datafile leaves FREE on a plane are not part of the given
    # contour -- their shape comes out of the solve, and a minimal
    # surface meets such a plane at a right angle.  Pinning them instead
    # spans a different surface entirely: for Schoen's batwing that put
    # the patch half again too large in area, on a cell that still welded
    # into one clean sheet and passed every topological check.
    # A sliding solve needs the SAME budget as a pinned one, not an
    # eighth of it.  What the free arcs have to reach is perpendicularity
    # -- a minimal surface meets its constraint plane at a right angle --
    # and that is the last thing to converge, long after the area has
    # stopped moving visibly.  At 50 outer iterations Schoen's manta met
    # its plane 31 degrees off square, and the conjugate of an arc that
    # is not perpendicular is not the straight line the frame expects,
    # so the framing mis-landed and the patch came out at twice
    # Evolver's area.  Its genus-35 sibling had the identical defect
    # five times milder (9 degrees, and a correspondingly milder
    # symptom), which is what identified the cause.
    slide = fe_slide_planes(fe, arc_of, corners, len(V))
    if slide:
        # Where the datafile ships its own evolution script, run it
        # first (minsurf.evolve, the ported Evolver solver path) and
        # start this grid's free boundary from ITS answer: the
        # fixed-connectivity solve below cannot remesh, and without the
        # warm start it stalls in a wrong basin on the starfish family
        # -- 0.4% high in area, far out of position, and the assembled
        # cell then falls apart at the constraint planes.
        Vw = _gg_warm_boundary(fe, V, arc_of, corners, rims)
        if Vw is not None:
            groups = group_slide_planes(slide, len(V))
            Vw = project_rows(Vw, groups)
            V = np.asarray(minimize_area(Vw, T, fixed, outer_iters=200),
                           dtype=float)
        V = minimize_area_sliding(V.copy(), T, fixed, slide,
                                  outer_iters=max(20, iters * 4))
    else:
        V = np.asarray(minimize_area(V.copy(), T, fixed, outer_iters=iters),
                       dtype=float)
    W0 = np.asarray(discrete_adjoint(V, T, bangle=90.0, mode='corner'),
                    dtype=float)
    return _adjoint_frame(fe, W0, T, quads, fixed, arc_of, corners, rims,
                          relax_iters, slide_frame, slide_iters)


def _gg_web_grid(fe):
    """The datafile's own `gg`, run by the port, as a patch to conjugate.

    Returns `(V, T, fixed, arc_of, corners, rims)` in the layout the
    fixed-grid path builds -- every boundary loop first, in order, as
    rows `rims[i] = (lo, hi)`; `arc_of[row]` the datafile edge each
    boundary row's outgoing boundary edge descends from; `corners`
    datafile vertex id -> row -- or None where the port does not apply.
    """
    try:
        from . import evolve
    except ImportError:                  # flat headless import
        import evolve
    try:
        web = evolve.gg_presolve(fe)
    except Exception:
        return None
    if web is None:
        return None
    V0 = np.asarray(web.V, dtype=float)
    T0 = np.asarray(web.T(), dtype=np.int64)
    # directed boundary edges: an edge used by one triangle, in the
    # direction that triangle runs it
    count = {}
    for a, b, c in T0:
        for p, q in ((a, b), (b, c), (c, a)):
            k = (p, q) if p < q else (q, p)
            count[k] = count.get(k, 0) + 1
    nxt = {}
    for a, b, c in T0:
        for p, q in ((a, b), (b, c), (c, a)):
            k = (p, q) if p < q else (q, p)
            if count[k] == 1:
                if p in nxt:
                    return None            # pinched boundary
                nxt[int(p)] = int(q)
    if not nxt:
        return None
    loops, seen = [], set()
    # start each loop at a datafile vertex where there is one, so the
    # recorded loop begins at a corner as the grid path's does
    starts = sorted(nxt, key=lambda r: (r not in set(web._vrow.values()), r))
    for s0 in starts:
        if s0 in seen:
            continue
        lp, r = [], s0
        while r not in seen:
            seen.add(r)
            lp.append(r)
            r = nxt.get(r)
            if r is None:
                return None
        if r != s0:
            return None
        loops.append(lp)
    if len(loops) != len(fe.boundary_chains()):
        return None
    order = [r for lp in loops for r in lp]
    inner = [r for r in range(len(V0)) if r not in seen]
    perm = np.asarray(order + inner, dtype=np.int64)
    inv = np.empty(len(V0), dtype=np.int64)
    inv[perm] = np.arange(len(V0))
    V = V0[perm]
    T = inv[T0]
    nb = len(order)
    fixed = np.zeros(len(V), dtype=bool)
    fixed[:nb] = True
    arc_of = np.full(len(V), -1, dtype=np.int64)
    rims, lo = [], 0
    for lp in loops:
        for i, r in enumerate(lp):
            q = lp[(i + 1) % len(lp)]
            k = (r, q) if r < q else (q, r)
            arc_of[inv[r]] = int(web.eattr.get(k, (None, None, -1))[2])
        rims.append((lo, lo + len(lp)))
        lo += len(lp)
    corners = {vid: int(inv[row]) for vid, row in web._vrow.items()
               if row in seen}
    return V, T, fixed, arc_of, corners, rims


def _adjoint_frame(fe, W0, T, quads, fixed, arc_of, corners, rims,
                   relax_iters, slide_frame, slide_iters):
    """Fix the conjugate's sign and translation, run the datafile's
    `frame`, and land each arc on its plane (`fe_adjoint_patch`'s
    second half, shared by the fixed-grid and the ported-`gg` mesh)."""

    # The discrete conjugate is fixed only up to a TRANSLATION and a
    # SIGN, and the datafiles assume Evolver's choice of both.
    #
    # The translation, because Polthier's construction propagates from a
    # seed edge that is simply declared to sit at the origin, and Evolver
    # picks that seed by mesh numbering after refinement.  Several frames
    # lean on it -- the first three triplanes normalise only `z - x` and
    # then divide by `max(z)`, which still depends on where x happens to
    # sit -- so inheriting an arbitrary origin made those patches come
    # out several times too large while still assembling cleanly.
    #
    # The sign, because a Bonnet rotation through 90 and through 270
    # degrees give point reflections of each other, both minimal and both
    # congruent to the conjugate.  The frames measure a signed length and
    # divide by it, so the wrong choice divides by a NEGATIVE number: the
    # tell for Schoen's mantas and the disphenoids, which came out
    # mirrored and mis-scaled.
    #
    # Neither has to be guessed.  By Schwarz each straight segment of the
    # pinned contour conjugates to an arc in the plane perpendicular to
    # it, and the datafile says which plane; the planes through the
    # origin are scale-free and fix the translation on their own, and of
    # the two signs the right one is the one whose boundary then actually
    # lands on the planes.
    best = None
    for sign in (1.0, -1.0):
        W = sign * W0
        _junk, econ, _junk2 = fe.run_frame(W.copy(), corners, arc_of)
        rows_a, rows_b = [], []
        for eid, cons in sorted(econ.items()):
            rows = np.nonzero(arc_of == eid)[0]
            if not len(rows):
                continue
            for n in cons:
                pl = fe.constraint_plane(n, fe.params)
                if pl is None or pl[2] is not None or abs(pl[1]) > 1e-12:
                    continue
                rows_a.append(pl[0])
                rows_b.append(-float(np.mean(W[rows] @ pl[0])))
        if rows_a:
            shift, _r, _rk, _s = np.linalg.lstsq(
                np.asarray(rows_a), np.asarray(rows_b), rcond=None)
            W = W + shift
        W, econ, env = fe.run_frame(W, corners, arc_of)
        if not np.all(np.isfinite(W)):
            # A frame divides by a quantity it measures off the
            # conjugate.  If that came out zero the placement is
            # meaningless, and going on would only launder NaNs into a
            # shipped surface.
            continue

        # Land each arc on the plane `frame` gave it.  Where the datafile
        # leaves the offset to be measured it says so by naming it, and
        # the name is bound here from the conjugate itself -- the one
        # number Evolver could not know before conjugating either.
        planes = {}
        declared = {}
        for eid, cons in sorted(econ.items()):
            rows = np.nonzero(arc_of == eid)[0]
            if not len(rows):
                continue
            for n in cons:
                pl = fe.constraint_plane(n, env)
                if pl is None:
                    continue
                vec, const, name = pl
                if name is None:
                    off = const
                elif name in env:
                    off = float(env[name]) + const
                else:
                    off = float(np.median(W[rows] @ vec))
                    env[name] = off - const
                planes[n] = (vec, off)
                # the same plane with the datafile's DECLARED parameter
                # values (`parameter rhs2 = 1`) instead of the measured
                # ones -- the sign tiebreak below compares the two
                pld = fe.constraint_plane(n, fe.params)
                if pld is not None and pld[2] is None:
                    declared[n] = float(pld[1])
                elif (pld is not None and pld[2] is not None
                        and pld[2] in fe.params):
                    declared[n] = float(fe.params[pld[2]]) + float(pld[1])

        # How far the conjugate already sits from the planes it is meant
        # to meet.  This is the honest measure of whether the whole
        # reconstruction worked: the conjugate of a minimal surface is
        # minimal, and if the framing put it in the right place its
        # boundary is ALREADY on those planes.  A large residual means
        # the placement, the sign or the arc-to-plane mapping is wrong,
        # and projecting anyway would hide that by deforming a correct
        # surface into a plausible-looking wrong one.
        span = float(np.max(W.max(0) - W.min(0))) or 1.0
        resid = 0.0
        for eid, cons in sorted(econ.items()):
            rows = np.nonzero(arc_of == eid)[0]
            if not len(rows):
                continue
            for n in cons:
                if n not in planes:
                    continue
                vec, off = planes[n]
                d = np.abs(W[rows] @ vec - off) / float(np.linalg.norm(vec))
                resid = max(resid, float(np.max(d)) / span)

        # How far each MEASURED offset sits from the value the datafile
        # DECLARES for its parameter (`parameter rhs2 = 1`).  The plane
        # residual alone cannot tell the two Bonnet signs apart when
        # every fixed plane passes through the origin -- a point
        # reflection maps that whole plane set to itself, so both signs
        # land their arcs equally well and the choice used to fall to
        # numeric noise.  It fell wrong on three of the eight starfish:
        # their frames measured rhs = -0.98..-1.05 where the datafile
        # declares +1, the cell's generators assume the declared side,
        # and the 96 copies assembled into 24 disconnected pieces.  The
        # declared value is Brakke's own statement of which side the
        # surface lives on, so it breaks the tie.
        pen = 0.0
        for n, want in declared.items():
            vec, off = planes[n]
            pen = max(pen, abs(off - want)
                      / float(np.linalg.norm(vec)) / span)
        # When the residual and the penalty cannot tell the signs apart
        # -- every disphenoid: its frame DIVIDES by the largest measured
        # offset, which maps either sign onto the same planes -- the
        # datafile still says which is meant.  Brakke formulates those
        # offsets "so right hand sides should be positive" and scales by
        # their maximum; under the wrong sign that maximum comes out
        # negative, the scale is that of the SMALLEST offset, and the
        # patch was baked 5-40% too large.  So a frame that divided by a
        # negative `max...` loses the tie.
        neg_max = any(k.startswith('max') and isinstance(v, (int, float))
                      and float(v) < 0.0 for k, v in env.items())
        score = (resid + pen, neg_max)
        if best is None:
            better = True
        elif abs(score[0] - best[6][0]) <= 1e-6:
            better = score[1] < best[6][1]
        else:
            better = score[0] < best[6][0]
        if better:
            best = (resid, pen, W, econ, env, planes, score)
    if best is None:
        return None
    resid, _pen, W, econ, env, planes, _score = best

    # Snap each named offset to the value the datafile's own `gogo`
    # assigns after `frame` -- and ONLY those.  The starfish files all
    # run `rhs2 := 1.0  // get constraints exactly right` and repolish:
    # their generators are numeric matrices written against the planes
    # at exactly 1, so a patch left at the measured offsets assembles
    # against mirrors that sit a few percent away -- one component, but
    # with a pinhole at every symmetry axis.  Schoen's GW is the
    # counterexample that fixes the gate: its rhs are DECLARED as 0
    # (placeholders), its generators are expressions in the measured
    # rhs, and its gogo never reassigns them -- the measured offsets ARE
    # its cell, and snapping them toward the declaration deformed the
    # patch to 0.865 of Evolver.  So the authorization to snap is the
    # datafile's own post-frame assignment, read off the gogo verbatim.
    # The distance guard keeps a failed frame (measured nowhere near
    # the snap target) from being dragged onto planes it never reached.
    gogo_sets = {}
    for _m in re.finditer(r'\b(\w+)\s*:=\s*([-+]?\d+(?:\.\d*)?'
                          r'(?:[eE][-+]?\d+)?)\s*[;\n]',
                          fe.command('gogo') or ''):
        gogo_sets[_m.group(1)] = float(_m.group(2))
    # The same instruction written as a loop.  Disphenoid 55's gogo calls
    # `kill`, which steps every `rhsN` toward their maximum (`if (maxrhs
    # - rhs2 < delta) then rhs2 := maxrhs else rhs2 += delta`) and
    # repolishes, i.e. it equalises them all at the largest -- 1, once
    # `frame` has divided by it.  Left at the measured offsets the five
    # arcs sat up to 6% inside the mirrors their generators reflect in.
    for _call in re.findall(r'\b([A-Za-z_]\w*)\s*;', fe.command('gogo') or ''):
        body = fe.command(_call)
        if not body:
            continue
        names = [n for n in re.findall(r'\b(\w+)\s*:=\s*(\w+)\b', body)
                 if n[1] == 'maxrhs' and n[0] in env]
        if not names:
            continue
        top = max(float(env[n]) for n, _x in names)
        for n, _x in names:
            gogo_sets.setdefault(n, top)
    span = float(np.max(W.max(0) - W.min(0))) or 1.0
    for n in sorted(planes):
        # The offset NAME has to come from the raw constraint text:
        # once `frame` has bound rhs3 in env, constraint_plane resolves
        # it to a number and reports no name at all.
        c_pair = getattr(fe, 'constraints', {}).get(n)
        if not c_pair:
            continue
        nm = c_pair[1].strip()
        if not re.fullmatch(r'[A-Za-z_]\w*', nm) or nm not in gogo_sets:
            continue
        pl0 = fe.constraint_plane(n, {nm: 0.0})
        if pl0 is None or pl0[2] is not None:
            continue
        const = float(pl0[1])
        vec, off = planes[n]
        want = gogo_sets[nm] + const
        if abs(off - want) / float(np.linalg.norm(vec)) <= 0.05 * span:
            planes[n] = (vec, want)
            env[nm] = want - const

    if planes:
        # A corner where two arcs meet belongs on EVERY plane of both
        # arcs at once -- their intersection, which for the starfish is
        # a symmetry axis or a cell vertex (x=0, y=0, x+z=1 meet at
        # (0,0,1)).  The per-arc projection below only ever lands the
        # corner on its own arc's planes, and the ~0.05 it then misses
        # the third plane by is what opened the octagonal pinholes:
        # eight copies meet around the axis, each corner off it by the
        # same margin (measured: every hole centre in the starfish31
        # cell sits at an image of (0,0,+-1), extent 0.103 = twice the
        # corner's miss).  Evolver never has this problem because its
        # frame puts BOTH constraints on the shared vertex.
        corner_planes = {}
        for vids, eids in fe.boundary_chains():
            ne = len(eids)
            for k, vid in enumerate(vids):
                if vid not in corners:
                    continue
                pls = {}
                for e in (eids[k % ne], eids[(k - 1) % ne]):
                    for n in econ.get(e, ()):
                        if n in planes:
                            pls[n] = planes[n]
                if len(pls) >= 2:
                    corner_planes[corners[vid]] = list(pls.values())
        # An arc named by two constraints belongs on the LINE where they
        # meet, and alternating the two projections converges to it.
        for _ in range(40):
            for eid, cons in sorted(econ.items()):
                rows = np.nonzero(arc_of == eid)[0]
                if not len(rows):
                    continue
                for n in cons:
                    if n not in planes:
                        continue
                    vec, off = planes[n]
                    W[rows] -= (((W[rows] @ vec) - off)
                                / float(vec @ vec))[:, None] * vec
            for row, pls in sorted(corner_planes.items()):
                N = np.asarray([p[0] for p in pls], dtype=float)
                c = np.asarray([p[1] for p in pls], dtype=float)
                G = N @ N.T
                r = c - N @ W[row]
                # least squares, because two arcs can share a plane and
                # a redundant normal makes the Gram matrix singular
                lam, _r, _rk, _s = np.linalg.lstsq(G, r, rcond=None)
                W[row] = W[row] + N.T @ lam
        W = np.asarray(minimize_area(W.copy(), T, fixed,
                                     outer_iters=relax_iters), dtype=float)
        if slide_frame:
            slide = _frame_slide(econ, planes, arc_of, corners,
                                 corner_planes, fe)
            if slide:
                W = np.asarray(minimize_area_sliding(
                    W.copy(), T, fixed, slide, outer_iters=slide_iters),
                    dtype=float)
    lets = dict(zip(fe.gen_names, fe.generators_with(env)))
    corner_rows = set(int(r) for r in corners.values())
    loops = [_trim_swallowtails(np.array(W[a:b], dtype=float),
                                np.asarray(arc_of[a:b]),
                                [r - a for r in range(a, b)
                                 if r in corner_rows],
                                econ, planes)
             for a, b in rims]
    env = dict(env)
    env['_plane_residual'] = resid
    return W, [tuple(f) for f in quads], lets, env, loops


# a sample where the contour turns at least this much is a cusp
SWALLOWTAIL_CUSP_DEG = 120.0


def _trim_swallowtails(loop, arcs, corner_idx, econ, planes):
    """Drop the samples an arc runs past its corner before turning back.

    Each arc of an adjoint contour lies on its own mirror planes, and the
    corner where two arcs meet lies on both.  The arc itself belongs on
    ONE side of its neighbour's plane -- the side the patch is on -- but
    the discrete conjugate can carry the last few samples past the
    corner, so the next arc starts beyond it and the outline doubles
    back: a swallowtail.  A self-crossing outline forces the spanning
    patch to fold, and every copy repeats the fold (Brakke's
    pseudo-batwing showed it as a pinwheel at each three-fold point; it
    was trimmed by hand once and came straight back on the next bake).

    Which side is right is read off the arc itself: the side most of its
    samples are on.  Only a run adjacent to the corner is dropped, never
    more than a third of the arc, and only when the run doubles back --
    a sample in it (or the one just past it) turns by at least
    SWALLOWTAIL_CUSP_DEG.  The corner itself is kept.
    """
    n = len(loop)
    if n < 8 or not corner_idx or not planes:
        return loop
    span = float(np.max(np.ptp(loop, axis=0))) or 1.0
    eps = 1e-6 * span
    drop = np.zeros(n, dtype=bool)
    # turning angle at every sample: a smooth arc turns a few degrees
    # per sample; the point where an overshoot doubles back turns ~180
    a = loop - np.roll(loop, 1, axis=0)
    b = np.roll(loop, -1, axis=0) - loop
    cos = np.einsum('ij,ij->i', a, b) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-300)
    turn = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

    def arc_rows(start, step, eid):
        out, i = [], start
        for _ in range(n):
            i = (i + step) % n
            if arcs[i] != eid or i in corner_idx:
                break
            out.append(i)
        return out

    for c in corner_idx:
        after = int(arcs[c])                      # outgoing arc
        before = int(arcs[(c - 1) % n])           # incoming arc
        if after == before:
            continue
        for eid, other, step in ((before, after, -1), (after, before, 1)):
            rows = arc_rows(c, step, eid)
            if len(rows) < 3:
                continue
            for pn in set(econ.get(other, ())) - set(econ.get(eid, ())):
                if pn not in planes:
                    continue
                vec, off = planes[pn]
                s = (loop[rows] @ vec - off) / (float(np.linalg.norm(vec))
                                                 or 1.0)
                side = np.sign(np.median(s))
                if side == 0:
                    continue
                k = 0
                while k < len(rows) // 3 and s[k] * side < -eps:
                    k += 1
                # only a run that actually doubles back is an overshoot.
                # An arc can approach its corner from just across the
                # neighbour's plane and still be smooth (the disphenoids
                # do, turning <15 deg per sample): trimming that run
                # bends the contour and folds every copy at the seams.
                if k and max(turn[rows[j]] for j in
                             range(min(k + 1, len(rows)))) >= SWALLOWTAIL_CUSP_DEG:
                    drop[rows[:k]] = True
    if not drop.any():
        return loop
    return loop[~drop]


# Relaxed patches, keyed by (key, m, rings, iters).  The patch is a
# pure function of those four values -- the contour comes out of the
# baked table -- so re-running the operator while the user drags a
# Cells count re-relaxes an identical patch from scratch.  A handful of
# entries suffices (one per surface the user is currently poking at);
# entries are copied OUT, never handed back by reference, because
# fe_cell_build recentres and rescales V in place.
_FE_PATCH_CACHE = {}
_FE_PATCH_CACHE_MAX = 8


def groom_patch(V, T, fixed, cycles=6, g=20):
    """Even out a relaxed patch's triangles the way Evolver's `gogo` does.

    The disk and annulus grids are polar: long thin quads at the rim,
    slivers at the centre, and a fold along every quad's diagonal.  On a
    minimal surface the fold is real area, which is why a patch relaxed
    on that grid creases visibly wherever its copies meet -- for Schoen's
    Manta the dihedral angle between neighbouring facets reached 15 deg
    at the 95th percentile, against 4.4 deg on Evolver's own mesh of the
    same surface.  Evolver never meets this because its scripts groom
    as they go: `u` (equiangulate), `V` (vertex averaging) and `g`
    (gradient steps) in turn.  This runs the same three, through the
    port in `minsurf.evolve`, with the boundary held where it is -- the
    boundary is the datafile's, already exact, and its edges are fixed
    so no flip can cross it.  The Manta comes out at 5.4 deg across the
    seams and 3.8 deg inside, in about a second.

    Returns `(V, T)` with T triangles; the vertex count is unchanged.
    """
    try:
        from . import evolve
    except ImportError:
        import evolve
    V = np.asarray(V, dtype=float)
    T = np.asarray(T, dtype=np.int64)
    nv = len(V)
    count = defaultdict(int)
    for t in T:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            count[(min(a, b), max(a, b))] += 1
    vfix = np.asarray(fixed, dtype=bool).copy()
    eattr = {}
    for (a, b), c in count.items():
        if c == 1:
            vfix[a] = vfix[b] = True
            eattr[(int(a), int(b))] = (frozenset(), True, 0)
    web = evolve._Web(V, [tuple(int(i) for i in t) for t in T],
                      [frozenset()] * nv, [bool(x) for x in vfix],
                      eattr, {})
    web.conj_grad = True
    # No flip may join two rim vertices: a chord between two points on
    # one mirror is laid on itself by that mirror, and the assembled
    # cell then shares that edge four ways.
    rim = set(int(i) for i in np.flatnonzero(vfix))
    for _ in range(int(cycles)):
        evolve.equiangulate(web, no_chord=rim)
        evolve.vertex_average(web)
        evolve.vertex_average(web)
        evolve.equiangulate(web, no_chord=rim)
        evolve.g_iterate(web, g)
    V2 = np.asarray(web.V, dtype=float)
    T2 = np.asarray(web.tris, dtype=np.int64)
    # Grooming is a refinement, never a licence to break the patch.  On
    # a coarse grid over a contour that pinches, area minimisation can
    # draw an interior vertex onto a mirror and collapse a facet there;
    # the mirror then lays that vertex on its own image and the welded
    # cell duplicates faces.  A facet shrunk to nothing is the symptom,
    # so if one appears the input is returned as it came.
    def _areas(X, F):
        return 0.5 * np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]],
                                             X[F[:, 2]] - X[F[:, 0]]), axis=1)
    a2 = _areas(V2, T2)
    if float(a2.min()) < 1e-4 * float(np.median(a2)):
        return V, T
    return V2, T2


def fe_cell_patch(key, m=96, rings=16, iters=300, snap=True, groom=True):
    """Relax the datafile's contour, as a disk or an annulus.

    One boundary loop is a disk; two are an annulus.  The distinction is
    read off the datafile, not assumed: I-6's surface is the side wall of
    a prism, so its boundary is a bottom rosette and a top one, and
    spanning only the first gives a flat degenerate patch.

    With `groom` (the default) the relaxed grid is re-triangulated and
    evened out as Evolver does (see groom_patch), so the faces returned
    are triangles; without it they are the grid's quads.
    """
    from .fecells import FE_CELLS
    ck = (key, int(m), int(rings), int(iters), bool(snap), bool(groom))
    hit = _FE_PATCH_CACHE.get(ck)
    if hit is not None:
        return hit[0].copy(), list(hit[1])
    spec = FE_CELLS[key]
    loops = [np.asarray(l, dtype=float) for l in spec['loops']]
    # Corner-preserving re-span: the recorded boundary's sharp vertices
    # sit exactly on the symmetry axes where the assembled copies meet,
    # and a plain uniform resample cuts every one of them, opening a
    # pinhole at each axis image (see resample_loop_corners).  The
    # corners the BAKE already cut are put back first, from the group's
    # own mirrors and axes (see snap_loop_to_symmetry).
    lets = spec.get('letters')

    def respan(loop):
        corners = None
        if lets and snap:
            loop, corners = snap_loop_to_symmetry(loop, lets)
        return resample_loop_corners(np.vstack([loop, loop[:1]]), m,
                                     corners=corners)

    if len(loops) == 1:
        lp = respan(loops[0])
        V, quads, fixed = build_disk_grid(lp, rings)
    elif len(loops) == 2:
        a, b = loops
        la = respan(a)
        lb = respan(b)
        if float(np.mean(la[:, 2])) > float(np.mean(lb[:, 2])):
            la, lb = lb, la
        j = int(np.argmin(np.linalg.norm(lb - la[0], axis=1)))
        lb = np.roll(lb, -j, axis=0)
        V, quads, fixed = build_annulus_grid(la, lb, rings)
    else:
        return None
    V = np.asarray(V, dtype=float)
    fixed = np.asarray(fixed, dtype=bool)
    T = np.asarray(_quads_to_tris(quads))
    V = np.asarray(minimize_area(V.copy(), T, fixed, outer_iters=iters),
                   dtype=float)
    if groom:
        V, T = groom_patch(V, T, fixed)
        quads = [tuple(int(i) for i in t) for t in T]
    else:
        quads = [tuple(f) for f in quads]
    if len(_FE_PATCH_CACHE) >= _FE_PATCH_CACHE_MAX:
        _FE_PATCH_CACHE.pop(next(iter(_FE_PATCH_CACHE)))
    _FE_PATCH_CACHE[ck] = (V.copy(), list(quads))
    return V, quads


def dedupe_placements(V, mats):
    """Group elements that put THIS patch in the same place, kept once.

    Not the same question as which matrices are distinct, and the two
    part company whenever the patch is stabilised by part of its own
    group.  Fischer and Koch's S cell is the extreme case: its twelve
    generators give 380 distinct elements but far fewer distinct
    positions for the fundamental piece, so one copy per element laid
    181,870 faces exactly on top of one another -- a pile of sheets that
    every check then reported as broken.

    Two probes rather than one, because a rotation about the patch's own
    centroid moves the patch while leaving the centroid where it was,
    and a centroid-only key would merge two genuinely different copies.
    """
    V = np.asarray(V, dtype=float)
    if not len(V):
        return list(mats)
    c0 = V.mean(0)
    far = V[int(np.argmax(np.linalg.norm(V - c0, axis=1)))]
    seen, keep = set(), []
    for M in mats:
        R, t = M[:3, :3], M[:3, 3]
        k = (tuple(np.round(c0 @ R.T + t, 6))
             + tuple(np.round(far @ R.T + t, 6)))
        if k in seen:
            continue
        seen.add(k)
        keep.append(M)
    return keep


def assemble_orbit(V, quads, mats, tol=1e-4):
    """Lay the patch down under every group element and weld the result.

    A negative determinant reverses the copy's faces, so the assembled
    sheet keeps one consistent orientation instead of alternating with
    each reflection.

    The group elements are deduplicated a second time, by WHERE THEY PUT
    THIS PATCH rather than by what matrix they are.  The two are not the
    same question whenever the patch is stabilised by part of its own
    group, and for Fischer and Koch's cells they differ enormously:
    S has twelve generators whose 380 distinct elements place the patch
    in only a fraction of that many positions, so assembling one copy per
    element laid 181,870 faces exactly on top of each other.
    """
    V = np.asarray(V, dtype=float)
    mats = dedupe_placements(V, mats)
    pts = np.concatenate([V @ M[:3, :3].T + M[:3, 3] for M in mats])
    nV = len(V)
    faces = []
    for j, M in enumerate(mats):
        flip = float(np.linalg.det(M[:3, :3])) < 0.0
        for f in quads:
            g = tuple(i + j * nV for i in f)
            faces.append(g[::-1] if flip else g)
    span = float(np.max(pts.max(0) - pts.min(0))) or 1.0
    return _weld_points(pts, faces, tol * span)


# Weld tolerances to try, tightest first.
#
# The tolerance is doing two jobs at once and they pull opposite ways.
# Copies joined across an arc the transform fixes POINTWISE -- a mirror
# --- meet to machine precision, so a tight weld is correct there; copies
# joined by a translation meet arc-to-arc between samples that were laid
# down independently, and need a loose one.  A single value cannot serve
# both: at 1e-4 several of the triplane cells fused sheets that merely
# pass close through the middle of the cell, reporting edges shared by
# four faces on a surface that is perfectly sound.  So the tightest weld
# that closes is the one taken, and the gate decides whether it closed.
# The 1e-3 rung exists for Schoen I-8 and I-9.  Both reconstruct their
# patch essentially exactly -- 1.0014 and 1.0018 of Evolver's own area,
# bounding boxes agreeing to 0.008 in a span of 2 -- and both assemble
# into one clean sheet, but their rims are joined by a translation and
# land about 1e-3 apart, because our grid samples that arc where Evolver
# did not.  Stopping the ladder at 1e-4 left them in two pieces and they
# were held for two years' worth of wrong reasons, the last of mine
# being that their cell word "generated half the group".  It does not:
# Evolver's own patch under the same word assembles into one component,
# which is what proved the word right and the tolerance wrong.
#
# Loosening the LAST rung is safe in a way that loosening the first
# would not be: the ladder takes the tightest weld that closes, so a
# surface that already joined at 1e-8 never sees this value.
FE_WELD_LADDER = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)

# Datafile commands that show a whole cell, best first.
FE_WORD_PREFER = ('showcube', 'cube', 'full', 'showrhombic', 'showcubelet',
                  'showwprism', 'showgprism', 'layers', 'showlayer', 'seven',
                  'showfour', 'showsix', 'stack8', 'stack6', 'stack4',
                  'stack12')

# Commands that show SEVERAL cells by construction.  `cube_views.cmd`
# defines `cube2`, `cube4` and `cube8` as two, four and eight cubes, so
# falling through to one of them yields a block and calls it a cell --
# Neovius N26 came out at 192 copies that way when its own `cube` is 48.
FE_WORD_MULTI = ('cube2', 'cube4', 'cube8', 'four', 'showfour', 'stack4',
                 'stack6', 'stack8', 'stack12')


def fe_word_order(words):
    """The datafile's cell commands, best first.

    Multi-cell commands are EXCLUDED, not merely ranked last.  Ranking
    was not enough: when Neovius N26's own `cube` came out as six
    disconnected pieces at the bake's resolution, the search fell through
    to `cube4` -- four cubes -- and shipped 192 copies as a unit cell.
    A block presented as a cell is worse than no cell, so if the real
    one will not assemble the answer is to hold the surface.
    """
    single = [k for k in words if k not in FE_WORD_MULTI]
    return ([k for k in FE_WORD_PREFER if k in single]
            + sorted(k for k in single if k not in FE_WORD_PREFER))


def fe_words_with_fallback(fe):
    """The datafile's cell words, plus the one it leaves implicit.

    Fischer and Koch's C(S) and Y cells declare their generators and no
    `transform_expr` at all: the datafile's instructions say to turn
    `transforms on`, which shows the orbit under EVERY declared
    generator.  That implicit word is the concatenation of all the
    letters, and without it those two surfaces have no cell to build.
    """
    words = dict(fe.words)
    if not words and fe.gen_names:
        words['transforms on'] = ''.join(fe.gen_names)
    return words


def fe_orbit_ok(W, wf, strict=False):
    """One clean, closed, non-degenerate sheet?  (`strict`: see
    `_orbit_defects`.)"""
    dup, over, comps = _orbit_defects(W, wf, strict)
    bb = np.asarray(W).max(0) - np.asarray(W).min(0)
    return (dup == 0 and over == 0 and comps == 1
            and float(np.min(bb)) > 1e-6)


def fe_adjoint_cell(source, m=96, rings=14, iters=300):
    """Run an adjoint datafile end to end and return the cell that closes.

    Tries the file's own cell commands in turn and, for each, the weld
    ladder; the first combination that welds into a single clean sheet
    wins.  Returns None rather than a guess -- a heap of disjoint sheets
    is worse than no row at all.
    """
    from . import fedata
    fe = fedata.read(source) if isinstance(source, str) else source
    got = fe_adjoint_patch(fe, m=m, rings=rings, iters=iters)
    if got is None:
        return None
    V, quads, lets, env, loops = got
    words = fe_words_with_fallback(fe)
    for name in fe_word_order(words):
        word = words[name]
        if any(c not in lets for c in word):
            continue
        mats = eval_transform_expr(lets, word)
        if len(mats) > 2048:
            continue
        mats = dedupe_placements(V, mats)
        if not (1 < len(mats) <= 256):
            continue
        for tol in FE_WELD_LADDER:
            W, wf = assemble_orbit(V, quads, mats, tol)
            if fe_orbit_ok(W, wf):
                return {'fe': fe, 'patch': V, 'quads': quads,
                        'letters': lets, 'env': env, 'loops': loops,
                        'command': name, 'word': word, 'copies': len(mats),
                        'tol': tol, 'cell': (W, wf),
                        'bbox': np.asarray(W).max(0) - np.asarray(W).min(0)}
    return None


def fe_cell_assemble(key, V, quads, tol=None):
    """Assemble with the datafile's own generators and word.

    Gated like every other route: duplicate faces, over-shared edges and
    connectedness, and a refusal ships the bare patch rather than a pile
    of sheets.
    """
    from .fecells import FE_CELLS
    spec = FE_CELLS[key]
    lets = {k: np.asarray(v, dtype=float)
            for k, v in spec['letters'].items()}
    mats = eval_transform_expr(lets, spec['word'])
    if tol is not None:
        W, wf = assemble_orbit(V, quads, mats, tol)
        return (W, wf, len(mats)) if fe_orbit_ok(W, wf) else None
    # The baked tolerance FIRST, then looser rungs -- because the gap a
    # weld has to close is not a property of the cell alone.  Copies
    # joined by a translation meet arc-to-arc between samples, so the
    # distance between them scales with the resampling resolution, and
    # the bake measured it at one resolution while the caller picks
    # another.  Schoen I-8 welded at the bake's 1e-3 and was refused at
    # the resolution the self-test builds, which is not a wrong cell but
    # a tolerance being asked to be resolution-independent when it is
    # not.  Looser is still gated: `fe_orbit_ok` rejects duplicated
    # faces, over-shared edges and a disconnected result, so a rung that
    # fuses sheets that merely pass close together fails like any other.
    # Scaled from the baked value rather than taken from FE_WELD_LADDER,
    # whose loosest rung is the baked one for exactly the cells that need
    # help here -- so "try the looser rungs" would have nothing to try.
    # Two multiples is the whole range worth searching: I-8 at m=72 is
    # disconnected at 1e-3 and clean at 2e-3, and by 5e-3 it has fused
    # sheets that merely pass close (3 duplicate faces, 9 over-shared
    # edges).  The window between right and wrong is narrow, which is
    # why every rung is gated rather than trusted.
    base = float(spec.get('tol', 1e-4))
    for t in (base, 2.0 * base, 5.0 * base):
        W, wf = assemble_orbit(V, quads, mats, t)
        if fe_orbit_ok(W, wf):
            return W, wf, len(mats)
    return None


def tile_periodic(V, faces, counts, tol=None):
    """Repeat a unit cell on its own lattice, counts times per axis.

    The period is the cell's bounding box, which is the right vector for
    a mesh that IS a unit cell and the wrong one for a fundamental piece
    -- a piece can be any shape, and translating it by its extent leaves
    gaps or overlaps.  So the result is CHECKED rather than assumed: two
    copies must join without duplicating a face or over-sharing an edge,
    and if they do not the original is returned unchanged.  A caller
    therefore never gets a broken tiling, only a tiling or none.

    Returns (V, faces, actual_counts) -- `actual_counts` is (1, 1, 1)
    when the check refused.
    """
    V = np.asarray(V, dtype=float)
    cu, cv, cw = (max(1, int(c)) for c in counts)
    if not len(V) or (cu, cv, cw) == (1, 1, 1):
        return V, faces, (1, 1, 1)
    period = V.max(0) - V.min(0)
    if float(np.min(period)) <= 1e-9:
        return V, faces, (1, 1, 1)
    if tol is None:
        tol = 1e-4 * float(np.max(period))

    # Faces grouped by arity ONCE, so laying a block is array adds
    # rather than millions of small Python list comprehensions (a
    # 4x4x4 block of N14 spent most of its 35s of tiling there and in
    # the welding loop this feeds).  `_lay` returns the faces in the
    # arity-block form `_remap_faces` takes directly; face order
    # within the block has no consumer.
    _by_len = {}
    for _f in faces:
        _by_len.setdefault(len(_f), []).append(_f)
    _fblocks = [np.asarray(fs, dtype=np.int64) for fs in _by_len.values()]

    def _lay(nu, nv, nw):
        shifts = np.array([[i * period[0], j * period[1], k * period[2]]
                           for i in range(nu)
                           for j in range(nv)
                           for k in range(nw)])
        ncopy = len(shifts)
        Vs = (V[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        offs = np.arange(ncopy, dtype=np.int64) * len(V)
        Fs = [(F0[None, :, :] + offs[:, None, None]).reshape(-1, F0.shape[1])
              for F0 in _fblocks]
        return Vs, Fs

    # Two cells along EVERY axis actually requested, not just the
    # longest one.  Probing one axis and trusting the rest is how CLP
    # shipped silently broken blocks: its z faces join, so the single
    # probe passed, while its bounding box is only HALF the true
    # period along x and y -- translated copies there neither touch
    # nor overlap, which the duplicate and over-share checks cannot
    # see, and a 2x2x2 "tiling" fell into four pieces.  Non-touching
    # copies are exactly the failure the docstring promises to refuse.
    #
    # A tolerance ladder per probe, for the same reason the orbit weld
    # needs one: cells meet here by TRANSLATION, between samples that
    # were never placed together, so how close they land depends on
    # the resolution the caller asked for.  A single tolerance refused
    # to tile Schoen I-8 at the default resolution while tiling it
    # happily at a finer one.  All requested axes must verify at ONE
    # common tolerance, which is then used for the full block.
    # An axis that fails its probe is CLAMPED to one cell rather than
    # sinking the whole request: CLP genuinely stacks along z while its
    # bounding box is only half the x and y periods, and I-8's plate
    # tiles in-plane while a z stack of it never joins.  The caller
    # gets the tiling that verifies, and the returned counts say which.
    axes = [ax for ax in range(3) if (cu, cv, cw)[ax] > 1]
    good = None
    okax = {}
    for t in (tol, 2.0 * tol, 5.0 * tol, 10.0 * tol):
        okax = {}
        for ax in axes:
            probe = [1, 1, 1]
            probe[ax] = 2
            Wp, wp = _lay(*probe)
            W, wf = _weld_points(Wp, wp, t)
            dup, over, comps = _orbit_defects(W, wf)
            okax[ax] = not dup and not over and comps == 1
        if all(okax.values()):
            good = t
            break
    if good is None and any(okax.values()):
        # the largest ladder tolerance decides which axes survive
        good = 10.0 * tol
    if good is None:
        return V, faces, (1, 1, 1)
    counts = tuple((c if okax.get(ax, True) else 1)
                   for ax, c in enumerate((cu, cv, cw)))
    if counts == (1, 1, 1):
        return V, faces, (1, 1, 1)
    W, wf = _lay(*counts)
    W, wf = _weld_points(W, wf, good)
    return W, wf, counts


def _group_elements(lets, tmax, depth=12):
    """The cell group's elements with translation within `tmax`.

    Breadth-first over products of the generators and their inverses.
    The state space is finite (a point group times the lattice points
    inside the ball), so with the ball bound the search terminates on
    its own; `depth` caps the word length considered.
    """
    gens = []
    for M in lets.values():
        M = np.asarray(M, dtype=float)
        if M.shape != (4, 4):
            continue
        gens.append(M)
        try:
            gens.append(np.linalg.inv(M))
        except np.linalg.LinAlgError:
            pass

    if not gens:
        return [np.eye(4)]
    G = np.stack(gens)

    def keys(Ms):
        # the top three rows at 1e-6, as hashable bytes
        return np.rint(Ms[:, :3, :].reshape(len(Ms), 12) * 1e6) \
            .astype(np.int64)

    eye = np.eye(4)
    seen = {keys(eye[None])[0].tobytes()}
    out = [eye]
    frontier = eye[None]
    # One whole breadth-first level at a time: every frontier x
    # generator product at once, in the same (frontier, generator)
    # order the scalar loop visited, so the elements -- and which one
    # a caller meets first -- are unchanged.
    for _ in range(depth):
        P = np.einsum('nij,gjk->ngik', frontier, G).reshape(-1, 4, 4)
        P = P[np.linalg.norm(P[:, :3, 3], axis=1) <= tmax]
        nxt = []
        for C, k in zip(P, keys(P)):
            kb = k.tobytes()
            if kb in seen:
                continue
            seen.add(kb)
            nxt.append(C)
        if not nxt:
            break
        out.extend(nxt)
        frontier = np.stack(nxt)
    return out


def _pure_translations(lets, tmax, depth=12, elements=None):
    """Pure translations in the group the cell's letters generate.

    `elements`, when given, is an already-enumerated element list
    reaching at least `tmax` -- the tiler has one and would otherwise
    walk the group again.
    """
    out = []
    if elements is None:
        elements = _group_elements(lets, tmax, depth)
    for C in elements:
        if float(np.linalg.norm(C[:3, 3])) > tmax:
            continue
        if np.allclose(C[:3, :3], np.eye(3), atol=1e-9):
            t = C[:3, 3]
            if float(np.linalg.norm(t)) > 1e-9:
                out.append(np.array(t))
    return out


def _near_mask(A, B, r):
    """Which of the points B lie within about `r` of some point of A.

    Voxel hashing at size r -- a B point counts when any A point shares
    its voxel or a neighbouring one, so "within" means up to ~3.5 r.
    Pure numpy, no spatial-index dependency in the shipped package.
    """
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if not len(A) or not len(B) or r <= 0.0:
        return np.zeros(len(B), dtype=bool)
    lo = np.minimum(A.min(0), B.min(0)) - 2.0 * r
    ka = np.floor((A - lo) / r).astype(np.int64)
    kb = np.floor((B - lo) / r).astype(np.int64)
    n = int(max(ka.max(), kb.max())) + 3
    code = lambda k: (k[:, 0] * n + k[:, 1]) * n + k[:, 2]
    occ = np.unique(code(ka))
    near = np.zeros(len(B), dtype=bool)
    for off in itertools.product((-1, 0, 1), repeat=3):
        near |= np.isin(code(kb + np.asarray(off)), occ)
    return near


def _lattice_basis(lets, tmax, depth=12):
    """The translation lattice of the cell's letters, as three rows.

    The three shortest linearly independent PURE translations among
    products of the generators -- greedy shortest-first independence,
    which is sufficient for these lattices (no Minkowski reduction
    needed).  The letters are the record's FULL alphabet, which matters:
    a cell's lattice can live in letters its assembly word never uses.

    For a simple-cubic cell the basis comes out axis-aligned and the
    tiler built on it reduces to the historical per-axis search.  For a
    centred lattice it does not: Schoen C(D) is face-centred cubic,
    rotated 45 degrees relative to x/y/z, so every shortest translation
    is of the (+-p, +-p, 0) face-diagonal kind and an axis-aligned
    search has nothing to find.

    Returns None when the letters reach fewer than three independent
    translations (Lord-Mackay P3a's group has no pure translations at
    all within reach).
    """
    ts = _pure_translations(lets, tmax, depth)
    ts.sort(key=lambda v: float(np.linalg.norm(v)))
    basis = []
    for v in ts:
        A = np.asarray(basis + [v], dtype=float)
        sv = np.linalg.svd(A, compute_uv=False)
        if float(sv[-1]) > 1e-6:
            basis.append(v)
            if len(basis) == 3:
                break
    if len(basis) < 3:
        return None
    # Canonical presentation: each vector with its largest component
    # positive, ordered by the axis that component lies on -- so an
    # axis-aligned basis reads (x, y, z), and for a rotated lattice the
    # order is still deterministic.
    basis = [(-v if v[int(np.argmax(np.abs(v)))] < 0.0 else v)
             for v in basis]
    basis.sort(key=lambda v: int(np.argmax(np.abs(v))))
    return np.asarray(basis, dtype=float)


def fe_cell_tile_group(key, Vpatch, quads, counts, max_placements=1200,
                       spec=None):
    """Tile a datafile cell BY ITS GROUP rather than by moving the mesh.

    `tile_periodic` translates the assembled mesh by its bounding box
    and requires the two copies to weld -- which they only do when the
    opposite walls happen to carry coincident sample points.  Nothing
    guarantees that: the walls are images of different patch arcs under
    different group elements, so on twenty-odd cells (Schwarz D among
    them -- the textbook cubic TPMS) the samples land at unrelated
    positions and the tiling is refused even though the surface itself
    tiles perfectly.

    The group knows better.  The cell's own letters generate every
    element that carries the cell onto a neighbouring cell -- for a
    simple lattice that element is a pure translation (two parallel
    mirrors multiplied), and for a centred lattice like the starfish
    family's (shortest translations of the (p,0,p) face-centred kind)
    it is a translation composed with a point transformation, which is
    why translating the MESH can never work there: the +x neighbour of
    a starfish cell is not a translate of it.  So tile by ENLARGING THE
    ORBIT: find, for each cell of the requested block, a group element
    whose rotation part maps the cell onto a cell (a signed
    permutation) and whose action moves the cell centre onto that
    lattice site, and place the fundamental patch under
    `element x word element`.  Every seam -- inside a cell and between
    cells -- is then the same patch-against-patch contact that already
    welds at the baked tolerance, because coincident copies of the same
    mesh weld exactly.

    The lattice SITES are not assumed to run along x/y/z.  The world
    axes are tried first (the right frame for every simple-cubic cell
    in the catalog), and when they reach no neighbour the basis is
    taken from the group itself: the three shortest independent pure
    translations among products of the letters (`_lattice_basis`).
    Schoen C(D) is why: its lattice is face-centred cubic rotated 45
    degrees, every shortest translation a (+-p, +-p, 0) face diagonal,
    so stepping along x by the bounding-box width lands cells in the
    wrong place and the axis-aligned search rejects the very elements
    that place them correctly.  Cell (i, j, k) then sits at
    i*b1 + j*b2 + k*b3 -- for a rotated lattice a "2x1x1 block" is a
    diagonal slab, not a box, and the cell-count controls mean "cells
    along the k-th lattice vector", not "along world x/y/z".

    `spec` stands in for the `FE_CELLS[key]` entry -- `letters`,
    `word` (or the cell's matrices outright, as `mats`) and optional
    `tol` -- so a cell assembled from some other
    source of mirrors (the word-assembled Weierstrass rows in
    `hexagonal`) tiles by the same gate.

    Returns `(V, faces)` or None (the letters reach no neighbour cell,
    the block would exceed `max_placements` copies, or the weld gate
    refused).
    """
    if spec is None:
        from .fecells import FE_CELLS
        spec = FE_CELLS[key]
    lets = {k: np.asarray(v, dtype=float)
            for k, v in spec['letters'].items()}
    cell_mats = spec.get('mats')
    if cell_mats is None:
        cell_mats = eval_transform_expr(lets, spec['word'])
    mats = dedupe_placements(np.asarray(Vpatch, float), list(cell_mats))
    if not mats:
        return None
    cu, cv, cw = (max(1, int(c)) for c in counts)
    total = cu * cv * cw * len(mats)
    if total > max_placements:
        return None
    # the assembled cell's own box: its centre and per-axis period
    pts = np.concatenate([np.asarray(Vpatch, float) @ M[:3, :3].T + M[:3, 3]
                          for M in mats])
    c0 = 0.5 * (pts.max(0) + pts.min(0))
    period = pts.max(0) - pts.min(0)
    span = float(np.max(period))
    if span <= 1e-9 or float(np.min(period)) <= 1e-9:
        return None
    # every group element that maps the cell onto a cell: the rotation
    # is a signed permutation and the centre moves by a lattice
    # displacement.  The mesh's bounding box slightly overhangs the
    # true cell (boundary arcs bulge past the walls), so the lattice
    # step is read off the group's own displacement set -- never off
    # the bbox.
    walked = {}

    def cands_within(tmax):
        out = []
        walked['tmax'] = tmax
        walked['elements'] = _group_elements(lets, tmax=tmax)
        for C in walked['elements']:
            R = C[:3, :3]
            if not np.allclose(np.abs(R) @ np.ones(3), np.ones(3),
                               atol=1e-9):
                continue
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-9):
                continue
            d = R @ c0 + C[:3, 3] - c0
            out.append((d, C))
        return out

    base = float(spec.get('tol', 1e-4) or 1e-4)
    Vp = np.asarray(Vpatch, float)
    faces = [tuple(f) for f in quads]
    edge_h = float(np.median([np.linalg.norm(Vp[f[i]] - Vp[f[i - 1]])
                              for f in faces[:200] for i in range(len(f))
                              if f[i] != f[i - 1]]))

    # The cell, welded once, and its open boundary -- for the overlap
    # test below.
    cellpts, cellf = assemble_orbit(Vp, faces, list(mats), base)
    cellpts = np.asarray(cellpts, dtype=float)
    _ec = {}
    for f in cellf:
        for t in range(len(f)):
            x, y = f[t], f[t - 1]
            if x != y:
                e = (x, y) if x < y else (y, x)
                _ec[e] = _ec.get(e, 0) + 1
    cellrim = cellpts[sorted({v for e, c in _ec.items() if c == 1
                              for v in e})]

    def neighbour_ok(G):
        """Does the cell placed under `G` join this one as a NEIGHBOUR?

        Welding into one clean sheet is necessary but not enough: the
        weld test sees shared vertices and edges, and two copies of the
        surface lying ON each other share neither when they are sampled
        differently.  Brakke's pseudo-batwing is the case -- every unit
        step, translation or rotated, lays 13-17% of the neighbour over
        the cell, the overhang of a cell that is really a face-centred
        tile two cubes in volume, while the weld gate passed it as one
        sheet.  A true neighbour touches the cell only along the seam --
        the cell's open boundary -- so what is measured is the share of
        the neighbour's samples lying on the cell (within about a sample
        spacing) AWAY from that boundary.  Overlapping placements put
        several percent there; true neighbours, a fraction of one.
        """
        if not welds(list(mats) + [G @ M for M in mats]):
            return False
        return not lies_on(G)

    def lies_on(G):
        """Does the cell placed under G lie on this one, away from the
        seam?  (See `neighbour_ok`.)"""
        B = cellpts @ G[:3, :3].T + G[:3, 3]
        on = _near_mask(cellpts, B, 0.5 * edge_h)
        seam = _near_mask(cellrim, B, 1.5 * edge_h)
        return float(np.mean(on & ~seam)) > 0.01

    def pair_state(G):
        """None when the cell and its image under G overlap or tangle
        (duplicated faces, over-shared edges, or lying on each other);
        otherwise whether the two TOUCH -- weld into one piece.  A true
        lattice translation need not touch: the cell can reach that
        neighbour only through a third (Schoen's C(D) cell meets none of
        its (2, -2, 0) translates directly), and the finished block is
        what is checked for being one sheet."""
        if lies_on(G):
            return None
        placed = dedupe_placements(Vp, list(mats) + [G @ M for M in mats])
        for t in (base, 2.0 * base, 5.0 * base):
            W, wf = assemble_orbit(Vp, faces, placed, t)
            dup, over, comps = _orbit_defects(W, wf, strict=True)
            if dup == 0 and over == 0:
                return comps == 1
        return None

    def welds(placements):
        placements = dedupe_placements(Vp, placements)
        for t in (base, 2.0 * base, 5.0 * base):
            W, wf = assemble_orbit(Vp, faces, placements, t)
            if fe_orbit_ok(W, wf):
                return True
        return False

    def gate_steps(B, cands):
        """Per-direction lattice step, decided by the WELD GATE, not
        guessed.  `B` is a 3x3 array of direction rows; the candidate
        steps are the centre displacements parallel to each row.
        Among them sit half-period symmetries (a TPMS typically maps
        to itself under half a translation composed with a point
        transformation), which lay a cell on top of its neighbour, and
        multi-period ones, which leave a gap.  Neither the smallest
        candidate nor the one nearest the row's length is reliable --
        the mesh overhangs its true cell by however far the boundary
        arcs bulge, 50% for Schwarz D -- so each candidate is tried in
        ascending order and the first whose two-cell block welds into
        one clean sheet is the step.  Overlap fails on duplicated
        faces, a gap fails on components, so the gate cannot pick a
        wrong one.  Returns the three step vectors as rows, or None.
        """
        steps = []
        for a in range(3):
            L = float(np.linalg.norm(B[a]))
            if L <= 1e-9:
                return None
            u = B[a] / L
            by_step = {}
            for d, C in cands:
                proj = float(d @ u)
                if not 0.25 * L < abs(proj) < 1.6 * L:
                    continue
                if float(np.linalg.norm(d - proj * u)) > 1e-6 * span:
                    continue
                by_step.setdefault(round(abs(proj), 6), (d, C))
            got = None
            for cand in sorted(by_step):
                d, C = by_step[cand]
                if neighbour_ok(C):
                    # step vector along +u regardless of which of the
                    # two mirror-image candidates the gate happened to
                    # test: C itself carries the pair {cell, C^-1 cell}
                    # onto {C cell, cell}, an isometry, so the weld
                    # verdict holds for both signs.
                    got = d if d @ u > 0.0 else -d
                    break
            if got is None:
                return None
            steps.append(got)
        return np.asarray(steps, dtype=float)

    def assemble(placed, strict=False):
        placed = dedupe_placements(Vp, placed)
        for t in (base, 2.0 * base, 5.0 * base):
            W, wf = assemble_orbit(Vp, faces, placed, t)
            if fe_orbit_ok(W, wf, strict):
                return W, wf
        return None

    def sublattice_block(lat):
        """The cell's own lattice is a SUBLATTICE of the group's
        translations -- face-centred inside the cubic lattice the letters
        carry.  Brakke's pseudo-batwing and Schwarz D are the cases: a
        unit step, plain or rotated, lays the neighbour ON the cell (the
        cell is a face-centred tile two cubes in volume, and overhangs
        any one cube), which `neighbour_ok` refuses, while the face
        diagonals (1, 1, 0) join it along the seam alone.

        So keep, shortest first, the pure translations that pass
        `neighbour_ok`, until three are independent, and lay the cell on
        that lattice's sites within the requested box of group cells
        (in `lat` units, so the counts still mean cubes along x/y/z).
        """
        seen, keep = set(), []
        tmax = 2.5 * span
        ts = _pure_translations(
            lets, tmax=tmax,
            elements=(walked['elements'] if walked.get('tmax', 0.0) >= tmax
                      else None))
        touching, apart = [], []
        for v in sorted(ts, key=lambda v: float(np.linalg.norm(v))):
            # v and -v give isometric two-cell blocks: test one sign
            s = v if v[int(np.argmax(np.abs(v)))] > 0.0 else -v
            k = tuple(np.round(s, 6))
            if k in seen:
                continue
            seen.add(k)
            if len(seen) > 40:
                break
            T = np.eye(4)
            T[:3, 3] = s
            state = pair_state(T)
            if state is not None:
                (touching if state else apart).append(s)
        # A basis from the touching translates first -- they make the
        # block's seams -- topped up with clean non-touching ones when
        # the touching ones span only a plane (Disphenoid B 67: its
        # touching translates (4,4,0), (4,0,-4) and (0,4,4) are
        # dependent).
        for s in touching + apart:
            if keep and float(np.linalg.svd(np.asarray(keep + [s]),
                                            compute_uv=False)[-1]) <= 1e-6:
                continue
            keep.append(s)
            if len(keep) == 3:
                break
        if len(keep) < 3:
            return None
        S = np.asarray(keep, dtype=float)
        Sinv = np.linalg.inv(S.T)
        # Every sublattice site on the corners and faces of a box of
        # (count + 1) group sites per axis: "n cells" is n CONVENTIONAL
        # cubes of the centred lattice, the way a face-centred crystal
        # is drawn -- 14 cells for 2x2x2, a symmetric cube -- rather than
        # the half of an n-site box the sublattice happens to reach (a
        # lopsided tetrahedron of 4).  The block is checked to be
        # one sheet when laid.
        box = [lat.T @ np.array(ijk, float) for ijk in itertools.product(
            range(cu + 1), range(cv + 1), range(cw + 1))]
        sites = [p for p in box
                 if np.allclose(Sinv @ p, np.round(Sinv @ p), atol=1e-6)]
        if len(sites) < 2 or len(sites) * len(mats) > max_placements:
            sites = [S.T @ np.array(ijk, float) for ijk in
                     itertools.product(range(cu), range(cv), range(cw))]
        def lay(sites):
            placed = []
            for p in sites:
                T = np.eye(4)
                T[:3, 3] = p
                placed.extend(T @ M for M in mats)
            return assemble(placed, strict=True)

        got = lay(sites)
        if got is None:
            # the box cut the sheet apart: the slab along the basis
            got = lay([S.T @ np.array(ijk, float) for ijk in
                       itertools.product(range(cu), range(cv), range(cw))])
        return got

    def region_block(lat):
        """Every copy of the PATCH whose centroid lies in the block.

        The routes above translate the ASSEMBLED cell, which only works
        when the datafile's display word builds a whole translation unit.
        Several do not: Brakke's Hexplane 1 and 2 and Lord-Mackay P3a
        cells have pure translations along x, y and z, but every
        translated copy lands apart from the cell -- the word builds half
        a unit and the other half lives under elements the word never
        reaches -- and Disphenoid 67's box of touching translates will
        not weld.  So stop translating the cell and ask the group
        directly for the surface inside the block: the cell's own box,
        widened by the requested lattice sites, filled with every image
        of the fundamental patch centred in it.  Copies of a patch of an
        embedded surface cannot overlap, so whatever the word missed is
        supplied by the elements that carry it, and the result is gated
        like every other route.
        """
        lo, hi = pts.min(0), pts.max(0)
        sites = np.asarray([lat.T @ np.array(ijk, float) for ijk in
                            itertools.product(range(cu), range(cv),
                                              range(cw))])
        rlo, rhi = lo + sites.min(0), hi + sites.max(0)
        need = float(np.linalg.norm(rhi - rlo)) + span
        elems = (walked['elements'] if walked.get('tmax', 0.0) >= need
                 else _group_elements(lets, tmax=need))
        pc = Vp.mean(0)
        eps = 1e-6 * span
        E = np.asarray(elems, dtype=float)                 # (n, 4, 4)
        Ms = np.asarray(mats, dtype=float)                 # (m, 4, 4)
        mp = np.einsum('mij,j->mi', Ms[:, :3, :3], pc) + Ms[:, :3, 3]
        q = (np.einsum('nij,mj->nmi', E[:, :3, :3], mp)
             + E[:, None, :3, 3])                          # (n, m, 3)
        inside = np.all((q >= rlo - eps) & (q < rhi - eps), axis=2)
        # the cell's own copies first, so the sheet holding them is the
        # one the first faces of the assembly belong to
        placed = list(mats) + [E[a] @ Ms[b]
                               for a, b in zip(*np.nonzero(inside))]
        placed = dedupe_placements(Vp, placed)
        # the region overhangs the lattice box by a cell's bulge on
        # every side, so it holds more copies than the box's own count
        if len(placed) > 2 * max_placements:
            return None
        got = assemble(placed, strict=True)
        if got is not None:
            return got
        # The letters can generate MORE than the surface's own group:
        # an element that carries the surface onto a parallel companion
        # sheet (Hexplane 1 and 2 -- every unit translate of their cell
        # lands apart from it for exactly this reason).  The region then
        # holds two interleaved sheets, cleanly, and the one that holds
        # the cell is the surface.  Kept only if it is clean and larger
        # than the cell it started from.
        for t in (base, 2.0 * base, 5.0 * base):
            W, wf = assemble_orbit(Vp, faces, placed, t)
            dup, over, comps = _orbit_defects(W, wf, strict=True)
            if dup or over:
                continue
            if comps == 1:
                return None
            W2, wf2 = _component_with(W, wf, wf[0][0], strict=True)
            if len(wf2) < 1.5 * len(faces) * len(mats):
                return None
            if fe_orbit_ok(W2, wf2, strict=True):
                return W2, wf2
        return None

    # The world axes first -- with the bbox extents as the length
    # scale, exactly the historical search, which is the right frame
    # for every axis-aligned lattice in the catalog.  Only when that
    # reaches no neighbour is the basis taken from the group's own
    # pure translations (C(D)'s face-centred lattice lives there).
    reach = float(np.linalg.norm([cu * period[0], cv * period[1],
                                  cw * period[2]]))
    cands = cands_within(reach + 2.0 * span)
    steps = gate_steps(np.diag(period), cands)
    if steps is None:
        lat = _lattice_basis(lets, tmax=2.5 * span)
        if lat is None:
            return None
        # Block reach along a non-orthogonal basis: the sum bound, not
        # the norm -- |i*b1 + j*b2 + k*b3| can approach the sum of the
        # parts when the basis vectors lean together.
        Ln = np.linalg.norm(lat, axis=1)
        reach2 = float(cu * Ln[0] + cv * Ln[1] + cw * Ln[2])
        if reach2 > reach:
            cands = cands_within(reach2 + 2.0 * span)
        steps = gate_steps(lat, cands)
        if steps is None:
            got = sublattice_block(lat)
            if got is None:
                got = region_block(lat)
            return got
    # cell (i, j, k) sits at i*s1 + j*s2 + k*s3; the element laying it
    # is any candidate whose displacement is that integer combination.
    try:
        Sinv = np.linalg.inv(np.asarray(steps, dtype=float).T)
    except np.linalg.LinAlgError:
        return None
    cell_of = {}
    for d, C in cands:
        idx = Sinv @ d
        ridx = np.round(idx)
        if not np.allclose(idx, ridx, atol=1e-6):
            continue
        k = tuple(int(x) for x in ridx)
        if k not in cell_of:
            cell_of[k] = C
    # The walk is depth-capped, so a far cell of the block (the (1, 1, 0)
    # diagonal of Schoen's R'-R'' slab, whose steps are long products
    # of half-turns) can be missing even though its two steps are known.
    # Compose the step elements breadth-first to reach it: each maps
    # the cell onto a cell, so every product does too.
    want = set(itertools.product(range(cu), range(cv), range(cw)))
    if not want <= set(cell_of):
        gens = []
        for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            C = cell_of.get(e)
            if C is not None:
                gens.extend([C, np.linalg.inv(C)])
        frontier = [np.eye(4)]
        seenk = {_matkey(np.eye(4))}
        for _depth in range(2 * (cu + cv + cw)):
            nxt = []
            for A in frontier:
                for G in gens:
                    N = A @ G
                    mk = _matkey(N)
                    if mk in seenk:
                        continue
                    seenk.add(mk)
                    idx = Sinv @ (N[:3, :3] @ c0 + N[:3, 3] - c0)
                    ridx = np.round(idx)
                    if not np.allclose(idx, ridx, atol=1e-6):
                        continue
                    k = tuple(int(x) for x in ridx)
                    if k not in cell_of:
                        cell_of[k] = N
                    nxt.append(N)
            frontier = nxt
            if want <= set(cell_of) or len(seenk) > 4000:
                break
    placed = []
    for i in range(cu):
        for j in range(cv):
            for k in range(cw):
                g = cell_of.get((i, j, k))
                if g is None:
                    return None
                for M in mats:
                    placed.append(g @ M)
    placed = dedupe_placements(np.asarray(Vpatch, float), placed)
    base = float(spec.get('tol', 1e-4) or 1e-4)
    got = None
    for t in (base, 2.0 * base, 5.0 * base):
        W, wf = assemble_orbit(np.asarray(Vpatch, float),
                               [tuple(f) for f in quads], placed, t)
        if fe_orbit_ok(W, wf):
            got = (W, wf)
            break
    # The step gate is lenient -- a few cells (Triplane 0) are genuinely
    # pinched, four sheets meeting at a point -- so a block of cells
    # that meet only at their TIPS passes it too.  Schoen R-II is the
    # case: its cell is a diamond-shaped slab rimmed by half-turn axes
    # running along (1, +-1, 0), so every candidate step along x or y
    # (a translate, or a rotation through a tip) joins the neighbour at
    # a tip alone, while the cells that share its rim are its half-turn
    # images, displaced diagonally, which this axis search never sees.
    # Such a block is not one sheet through shared edges; the region
    # route -- every patch image inside the block -- supplies the
    # half-turn copies, and is kept when it is.
    if got is not None and _orbit_defects(got[0], got[1],
                                          strict=True)[2] != 1:
        reg = region_block(np.asarray(steps, dtype=float))
        if reg is not None:
            return reg
        # A cell whose boundary reaches the walls of its box can pass
        # the axis gate at a DOUBLE step -- two cells two cubes apart
        # touch along the wall -- while its true lattice is face-centred
        # (Brakke's pseudo-batwing, once its contour runs out onto the
        # x = +-1/2 mirrors).  The simple-cubic block then holds cells
        # that meet only at points.  The face-centred route is what
        # such a cell needs; keep it when it makes one sheet.
        lat = _lattice_basis(lets, tmax=2.5 * span)
        if lat is not None:
            sub = sublattice_block(lat)
            if sub is not None and _orbit_defects(
                    sub[0], sub[1], strict=True)[2] == 1:
                return sub
    return got


def _fe_cell_block(key, counts, r, snap):
    """The assembled cell, tiled to `counts`, from one patch variant.

    Returns `(V, faces, ok)`: `ok` is False when the cell did not
    assemble, or a block was asked for and neither tiling route made
    one -- what was built is still returned, as the fallback of last
    resort.
    """
    V, quads = fe_cell_patch(key, m=3 * r, rings=max(4, r // 2), snap=snap)
    Vpatch, qpatch = V, quads
    got = fe_cell_assemble(key, V, quads)
    if got is None:
        return V, quads, False
    V, quads = got[0], got[1]
    if max(counts) == 1:
        return V, quads, True
    Vt, qt, done = tile_periodic(V, quads, counts)
    if done != (1, 1, 1) and _orbit_defects(Vt, qt, strict=True)[2] == 1:
        return Vt, qt, True
    # The mesh-translation tiling refused -- opposite walls do not carry
    # coincident samples -- or its cells only touch at points (Manta 35:
    # eight cells meeting at corners, which its vertex-count gate
    # passes).  The group-based tiling does not need coincident walls
    # -- see fe_cell_tile_group.  A point-joined translation block is
    # still preferred to no block: the hexagonal-family cells (H'-T,
    # Weber H''R) have shipped that way, and the group cannot do better
    # for them.
    tiled = fe_cell_tile_group(key, Vpatch, qpatch, counts)
    if tiled is not None:
        return tiled[0], tiled[1], True
    if done != (1, 1, 1):
        return Vt, qt, True
    return V, quads, False


def fe_cell_build(key, cells, res_per_cell, scale, theta):
    """TPMS_EXACT-compatible wrapper for a datafile-derived cell."""
    from .fecells import FE_CELLS
    res = max(8, int(res_per_cell))
    # `cells` used to decide only WHETHER to assemble the cell -- a count
    # above one meant "assemble", and any larger number meant the same
    # thing, so these rows had no tiling at all while the nodal ones
    # arrayed on a lattice.  Now the cell is always assembled and the
    # count does what it says on every other row: repeats it.  Per-axis
    # counts arrive as a triple; the old scalar still broadcasts.
    if np.isscalar(cells):
        counts = (int(cells) or 1,) * 3
    else:
        counts = tuple(int(c) or 1 for c in tuple(cells)[:3])
    # THE SLIDER BUYS TRIANGLES FOR THE FINISHED OBJECT, not for the
    # patch.  The patch is laid down once per group element and then
    # once per cell of the block, so patch triangles multiply by
    # `copies * cells` before the user sees them -- N14 is 48 copies,
    # the starfish words are 96 -- and sizing the patch directly from
    # the slider made a 96-copy cell twelve times the mesh of an
    # 8-copy one at the same slider value, with no way to ask for
    # less.  A patch spans ~3*r^2 triangles at resolution r (boundary
    # 3r, r/2 rings), so holding `copies * ncells * 3r^2` at the
    # budget an 8-copy single cell spends means r scales by
    # sqrt(8 / (copies * ncells)) -- square root, not cube root,
    # because these are surface patches whose triangle count is
    # quadratic in linear resolution (the nodal rows, sampling a
    # volume, are the cubic case).  The slider keeps its meaning of
    # "more detail" -- the finished object carries ~24*res^2 triangles
    # at every copy count and block size -- and it is capped at the
    # old per-patch sizing so a low-copy cell never comes out FINER
    # than the slider asked.
    spec = FE_CELLS[key]
    copies = max(1, int(spec.get('copies', 8)))
    ncells = max(1, counts[0] * counts[1] * counts[2])
    r = min(res, int(round(res * math.sqrt(8.0 / (copies * ncells)))))
    # The floor is what a cell needs to ASSEMBLE at all, so it is not
    # the place to save time -- a cell whose copies are joined by a
    # translation has to close a gap between independently placed
    # samples, and a coarse re-span cannot (Schoen I-8 at m=48 is
    # either disconnected or fused at every tolerance, with no value
    # in between, while at m=72 it welds cleanly).  But 72/12 as a
    # GLOBAL floor priced every cell at I-8's requirement, so the
    # bake now measures each cell's own coarsest viable resolution
    # (`res_floor`, tools/bake_fe_cells.py --floors): the runtime can
    # scale down to that floor and no further.  A cell without a
    # measured floor keeps the historical global one.
    r = max(r, int(spec.get('res_floor', 24)), 8)
    # The patch with its corners reinstated first (snap_loop_to_symmetry),
    # then the recorded loop as it was, and the gates decide.  The snap
    # closes the pinholes of most cells, but where a loop touches the
    # same symmetry line several times -- C33(P) and Manta 19 wiggle
    # along a cube edge -- the coarse re-span between two exact touches
    # runs straight along that line, four copies share its edges, and
    # the block is refused.  A cell or block the snapped patch cannot
    # make is then made from the unsnapped one.
    for snap in (True, False):
        V, quads, ok = _fe_cell_block(key, counts, r, snap)
        if ok:
            break
    V = np.asarray(V, dtype=float)
    if len(V):
        V = V - 0.5 * (V.max(0) + V.min(0))
        span = float(np.max(V.max(0) - V.min(0)))
        if span > 1e-12:
            V = V * (2.0 * scale / span)
    if theta:
        ct, st = math.cos(theta), math.sin(theta)
        R = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
        V = V @ R.T
    return V, quads


def ring_build(key, cells, res_per_cell, scale, theta):
    """TPMS_EXACT-compatible wrapper: relax, then centre and fit the
    result into the 2*scale cube the rest of the catalog uses.

    `cells` selects how many words of the symmetry group to close, and
    the tiling is accepted only if it welds into a surface (see
    `ring_tile_checked`); otherwise the single relaxed patch ships.
    `theta` is accepted and ignored -- it is meaningless here because
    there is no holomorphic family to rotate, which is precisely the
    difference between this route and the exact Weierstrass rows.
    """
    m = max(48, int(round(res_per_cell)) * 2)
    V, quads, _area = ring_surface(key, m=m, rows=max(10, m // 6))
    # `cells` drives how many words of the symmetry group to close, so
    # asking for more cells genuinely extends the surface instead of
    # being ignored -- but only where the tiling verifies.
    depth = int(np.clip(int(cells) if np.isscalar(cells) else
                        max(cells), 1, 3))
    # Brakke's own word first, where the datafile gives one.  It beats
    # the derived reflection tiling outright: these patches are relaxed
    # on HIS contours, so they already sit in his coordinate frame and
    # his generator matrices apply literally, with nothing to classify
    # and nothing to guess.
    cell = ring_cell_assemble(key, V, quads) if depth > 1 else None
    if cell is not None:
        V, quads = cell[0], cell[1]
    else:
        V, quads, _n = ring_tile_checked(V, quads, key, depth=depth)
    V = np.asarray(V, dtype=float)
    lo, hi = V.min(0), V.max(0)
    V = V - 0.5 * (lo + hi)
    ext = float(np.max(hi - lo))
    if ext > 1e-12:
        V = V * (2.0 * float(scale) / ext)
    return V, [tuple(int(i) for i in q) for q in quads]


def ring_surface(key, m=120, rows=20, iters=150):
    """Relax the minimal annulus spanning two parallel congruent
    triangles.  Returns (V, quads, area)."""
    _label, tri, ht = RING_SURFACES[key]
    pts = np.array([(x, y, 0.0) for x, y in tri], dtype=float)
    loop = resample_loop(np.vstack([pts, pts[:1]]), m)
    top = loop.copy()
    top[:, 2] = ht
    V, quads, fixed = build_annulus_grid(loop, top, rows)
    T = _quads_to_tris(quads)
    V = np.asarray(minimize_area(np.asarray(V, float).copy(), T, fixed,
                                 outer_iters=iters), dtype=float)
    return V, quads, mesh_area(V, T)


# ---------------------------------------------------------------------------
# Conjugate-Plateau surfaces (Ken Brakke's `*adj.fe` datafiles)
#
# Every one of Brakke's adjoint datafiles states the SAME problem, and it
# is worth saying plainly because it looks like twenty problems:
#
#   1. a small fixed space polygon (4-8 corners) spanned by one face --
#      an ordinary pinned-boundary Plateau problem, which `minimize_area`
#      already solves;
#   2. conjugate the result (Bonnet angle 90);
#   3. each boundary arc of the CONJUGATE lies in a plane.  The plane's
#      NORMAL is exact and comes from the surface's symmetry; only its
#      offset is data, and Brakke reads that off the conjugate itself
#      (`rhs1 := avg(edge ee where original==1, avg(ee.vertex,x))`);
#   4. reflect in those planes to build the periodic surface.
#
# Revision 2 of the implementation plan said these needed "constraint
# planes with free-sliding vertices".  That is half right, and the half
# matters.  Step 1 needs nothing of the sort -- the polygon is entirely
# fixed.  The constraint planes belong to step 3, where they are not
# constraints imposed on a solve but a PROPERTY of the conjugate, then
# measured.
#
# CHECKED AGAINST EVOLVER ITSELF.  Brakke's program runs headlessly
# (`evolver64 -f script.txt GW5adj.fe`), so `GW5adj.fe` was evolved and
# conjugated by Evolver and the result compared with what this module
# builds from the same contour:
#
#     quantity          Evolver        here        differs by
#     patch area        1.551728       1.550341    0.089%
#     bbox x/y/z        1.008/1.080/1.872  1.010/1.085/1.867  0.2-0.5%
#     z-mirror gap      1.87217        1.86737     0.257%
#
# Evolver also reports rhs3 == rhs6 exactly, as this module measures
# independently.  Agreement at that level is the evidence that the route
# below is Brakke's route and not merely something that produces a
# plausible surface.
#
# Two things learned by measuring, each of which cost a rebuild:
#
# * The conjugate's boundary is planar only to ~2e-3 (the discrete
#   minimality defect), and reflected copies at that accuracy DO NOT
#   WELD -- 9 vertices merged out of 14406, against ~120 when it is
#   right.  So the boundary is PROJECTED onto its exact planes and the
#   interior re-solved against it.  The projection moves points by
#   ~2e-3 and costs 0.07% of the area.
#
# * Do NOT then let the boundary slide in those planes to re-minimize.
#   That is the obvious next idea, and it destroys the surface: the
#   free-boundary problem has no minimum, the sheet just shrinks along
#   the planes, measured here from area 2.518 down to 0.676.  Brakke
#   reaches a SADDLE (`hessian_seek`), not a minimum, and Evolver's own
#   documentation warns about precisely this.  Until a saddle-point
#   solver exists here, projection alone is the honest step.

def gw_poly(length1):
    """GW's contour at a given prism height (GW5adj.fe's `length1`).

    GW is a one-parameter FAMILY, not a single surface, and Brakke's page
    shows six members: "as a parameter is varied from small (left) to
    large (right), the surface goes from horizontal parallel sheets with
    catenoid connections to pairs of vertical sheets in a hexagonal
    layout with cross-tunnels at the junctions".  The datafile ships
    length1 = 0.5, which is his `gw.5` figure -- comparing against `gw.1`
    shows visibly larger holes, and that is a different member, not an
    error in the surface.
    """
    h = float(length1)
    return [(0.0, 0.0, 0.0),
            (SQRT3, -1.0, 0.0),
            (SQRT3, -1.0, h),
            (SQRT3 / 2.0, -1.5, h),
            (SQRT3 / 2.0, 0.5, h),
            (SQRT3 / 2.0, 0.5, 0.0)]


GW_LENGTH_DEFAULT = 0.5


def gw_params(length1=GW_LENGTH_DEFAULT):
    """Set GW's prism height, the way `clp_params` sets CLP's moduli.

    The spec table is the only channel a TPMS_EXACT row has for a shape
    parameter, so this rewrites GW's contour in place before a build.
    """
    spec = CONJUGATE_SURFACES['GW']
    spec['poly'] = gw_poly(length1)
    spec['length1'] = float(length1)
    return spec


CONJUGATE_SURFACES = {
    'GW': {
        'name': "Schoen GW (graphite-wurtzite)",
        # GW5adj.fe, data supplied to Brakke by Alan Schoen, 2 May 2008.
        # `length1` defaults to 0.5, matching his `gw.5` figure; see
        # `gw_poly` on why the family matters.
        'length1': 0.5,
        'poly': [(0.0, 0.0, 0.0),
                 (SQRT3, -1.0, 0.0),
                 (SQRT3, -1.0, 0.5),
                 (SQRT3 / 2.0, -1.5, 0.5),
                 (SQRT3 / 2.0, 0.5, 0.5),
                 (SQRT3 / 2.0, 0.5, 0.0)],
        'normals': [(SQRT3, -1.0, 0.0), (0.0, 0.0, 1.0),
                    (-SQRT3, -1.0, 0.0), (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0), (-SQRT3, -1.0, 0.0)],
        # `rhs6 := rhs3` in the datafile.  Not taken on trust: measured
        # independently here the two arcs give -0.14968 and -0.14965.
        'same': {5: 2},
        # Brakke names one generator per constraint, a..f = arcs 0..5,
        # and GW5adj.fe uses their MEASURED offsets directly -- unlike
        # the hybrid files it never translates the surface to a
        # canonical pose first, which is the proof that offsets can live
        # inside the generators.
        'letters': {'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 4, 'f': 5},
        'words': ('baca', 'adacada'),   # showwprism (12), showlayer (42)
        'evolver_area': 1.551728181162,
    },
}


# Brakke's three hybrids (HRHTadj.fe, HTTRadj.fe, TRHTadj.fe).
#
# THEY ARE NOT ONE PROBLEM WITH ONE PARAMETER.  That assumption was made
# here first and it is wrong in three separate ways: the contours differ
# (HRHT puts its free corner at (-alpha,0,*), HTTR at (0,-alpha,*), TRHT
# at (-alpha/2, -(1-alpha)*sqrt(3)/2, *)), the six constraint normals
# differ, and WHICH constraint each generator letter names differs.
# Building all three from HRHT's geometry gave patch areas 0.9645 /
# 0.9338 / 1.4064 against Evolver's 0.9657 / 0.6623 / 0.5893 -- the first
# right and the other two not remotely.  Each is transcribed separately
# below.
#
# The letter -> arc maps are not guesswork either.  Brakke's generators
# are written for a pose in which some mirrors pass through the origin,
# and his comments name those as "z=0 mirror" and "y=0 mirror" without
# saying which constraint they are.  Running each datafile in Evolver and
# printing rhs1..rhs6 after `adj` settles it, because exactly those
# constraints come out zero:
#
#     HRHTadj  rhs = 2.1187  0  2.1187  0  0.8697  0
#     HTTRadj  rhs = 1.6341  0  0       0  0.5056  0
#     TRHTadj  rhs = 0       1.4858  0   0.4333  0  0
#
# so HRHT's origin mirrors are constraints 2/4/6, HTTR's are 2/3/4/6, and
# TRHT's are 1/3/5/6.  Offsets are used as measured rather than
# normalised away; GW5adj proves that works, since it never canonicalises
# its pose at all.

CONJUGATE_SURFACES['HT_HR'] = {
    'name': 'Schoen H\'-T | H"-R hybrid',
    'alpha': 0.12126744808636576,
    'poly': [(0.0, 0.0, 0.0),
             (-0.12126744808636576, 0.0, 0.0),
             (-0.12126744808636576, 0.0, 1.0),
             (-0.5, 0.0, 1.0),
             (0.0, -SQRT3 / 2.0, 1.0),
             (0.0, -SQRT3 / 2.0, 0.0)],
    'normals': [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0),
                (0.5, -SQRT3 / 2.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)],
    'same': {2: 0},                        # rhs3 := rhs1
    'letters': {'a': 1, 'b': 5, 'c': 3, 'd': 4, 'e': 0},
    'words': ('abcbcbc', 'abcbcbcecbcbc'),
    'evolver_area': 0.965668985,
}

CONJUGATE_SURFACES['TR_HT'] = {
    'name': 'Schoen T\'-R\' | H\'-T hybrid',
    'alpha': 0.07562891619932040,
    'poly': [(0.0, 0.0, 0.0),
             (-0.5, 0.0, 0.0),
             (-0.5, 0.0, 1.0),
             (0.0, -SQRT3 / 2.0, 1.0),
             (0.0, -0.07562891619932040, 1.0),
             (0.0, -0.07562891619932040, 0.0)],
    'normals': [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.5, -SQRT3 / 2.0, 0.0),
                (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)],
    'letters': {'a': 1, 'b': 3, 'c': 2, 'd': 4, 'e': 0},
    'words': ('abcbcbc', 'abcbcbcecbcbc'),
    'evolver_area': 0.662341950,
}

_TRHT_A = 0.73119569743699331
CONJUGATE_SURFACES['HR_TR'] = {
    'name': 'Schoen H"-R | T\'-R\' hybrid',
    'alpha': _TRHT_A,
    'poly': [(0.0, 0.0, 0.0),
             (0.0, 0.0, 1.0),
             (-0.5, 0.0, 1.0),
             (-0.5 * _TRHT_A, -(1.0 - _TRHT_A) * SQRT3 / 2.0, 1.0),
             (-0.5 * _TRHT_A, -(1.0 - _TRHT_A) * SQRT3 / 2.0, 0.0),
             (0.0, -SQRT3 / 2.0, 0.0)],
    'normals': [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.5, -SQRT3 / 2.0, 0.0),
                (0.0, 0.0, 1.0), (0.5, -SQRT3 / 2.0, 0.0), (0.0, 1.0, 0.0)],
    'letters': {'a': 0, 'b': 5, 'c': 2, 'd': 3, 'e': 1},
    'words': ('abcbcbc', 'abcbcbcecbcbc'),
    'evolver_area': 0.589273118,
}


# Karcher's T-Wp ("wrapped package"), the hexagonal-cell analog of
# Schoen's I-WP -- the surface 3D-XplorMath exhibits as "A Schoen TW
# Family".  It is NOT an entry of Schoen's NASA catalogue: 3DXM's own
# companion text says it "is not in his list, but made in his spirit",
# and the construction is Karcher's, Manuscripta Math. 64 (1989)
# section 5.3.3.
#
# The prism's faces and symmetry planes cut I-WP (resp. T-Wp) into 16
# (resp. 12) hexagons with vertex angles (alpha, 90, 90, alpha, 90, 90)
# and normal rotations (-90, alpha, 90, -90, alpha, 90), alpha = 45 deg
# for I-WP and 60 deg for T-Wp.  The conjugate contour is a hexagon on
# a brick: two vertical edges (the horizontal-lid arcs of the direct
# piece) and four horizontal edges (its vertical-mirror arcs), with one
# 180-degree rotational symmetry about a horizontal axis parallel to
# the two middle edges.  That symmetry is what makes the two same-plane
# arcs of the direct piece land in the SAME plane (Karcher 4.2's
# parallel-plane period problem): a 180-degree rotation about an axis
# parallel to a plane's normal maps every plane with that normal to
# itself, so the period is killed for EVERY brick height -- which is
# why this is a family and the height is a free knob.
#
# The contour was not transcribed from Karcher's sketch.  It was
# MEASURED off Schoen's I-WP itself: Brakke's IWP.fe was run to
# convergence in Surface Evolver 2.70, the (alpha,90,90,alpha,90,90)
# fundamental hexagon was cut out of the assembled surface (arcs on
# x=1 / x=y / z=0 / y=0 / x=y / z=1, lengths (2l, sqrt2 l, l, 2l,
# sqrt2 l, l) with l = 0.5770486), and conjugation preserves boundary
# lengths, so those arc lengths ARE the polygon's edge lengths.  The
# closed polygon they force is Karcher's brick hexagon exactly --
# vertices (0,0,0) (2,0,0) (1,1,0) (1,1,1) (1,-1,1) (0,0,1) on his
# 2x2x1 brick at alpha = 45 -- and transposing the two alpha-corners
# to 60 degrees gives T-Wp.  Only alpha in {45, 60} closes: the three
# vertical mirror planes of the direct piece meet pairwise at
# (alpha, alpha, 180 - 2*alpha), a Euclidean kaleidoscope triangle
# only for (45,45,90) and (60,60,60).
#
# Gates (both members): the reflection word yields 16 / 12 copies which
# weld into one clean sheet, and folding the block by its own measured
# lattice (pure translations recovered from the reflection group) gives
# Euler characteristic -12 at 45 (Schoen I-WP, genus 4 per primitive
# bcc cell, doubled in the 2x2x2 conventional cell) and -8 at 60 --
# genus 5 per hexagonal cell, matching the degree-4 Gauss map Karcher
# derives for T-Wp.  At 45 the rebuilt cell registers against the
# Evolver-converged I-WP hexagon at 1.1% median / 1.6% max of the
# lattice constant, and the cubic cell aspect is reproduced to 2%.
#
# References:
# - H. Karcher, "The triply periodic minimal surfaces of Alan Schoen
#   and their constant mean curvature companions", Manuscripta
#   Mathematica 64 (1989) 291-357, section 5.3.3 -- the two-angle
#   family, its brick contour, and the name T-Wp ("Wp for wrapped
#   package").
# - H. Karcher, "Construction of minimal surfaces", University of Tokyo
#   lecture notes / SFB 256 Bonn report 12 (1989), plate 68.d --
#   "A. Schoen's I-Wp surface (alpha = 45) and analogous one in
#   hexagonal cell (alpha = 60)".
# - A. H. Schoen, "Infinite periodic minimal surfaces without
#   self-intersections", NASA TN D-5541 (1970) -- I-WP, the alpha = 45
#   member.
# - The 3DXM Consortium, "A Schoen TW Family", Virtual Math Museum,
#   virtualmathmuseum.org/surface/schoen_tw/schoen_tw.html -- the
#   exhibit this row implements.
# - K. A. Brakke, "Triply periodic minimal surfaces" datafile IWP.fe,
#   kenbrakke.com/evolver/ -- the free-boundary statement of I-WP the
#   contour was measured from.

def twp_poly(alpha_deg=60.0, height=1.0):
    """Karcher's brick-hexagon conjugate contour for the I-WP / T-Wp
    two-angle family, in units of half the long horizontal edge.

    Vertex angles are (alpha, 90, 90, alpha, 90, 90); the two vertical
    edges have length `height` (1.0 reproduces the proportions of the
    cubic I-WP member at alpha = 45).  Returns (poly, edge_vectors);
    the edge vectors double as the direct piece's mirror normals.
    """
    al = math.radians(float(alpha_deg))
    e1 = np.array([1.0, 0.0, 0.0])
    e4 = np.array([math.cos(2 * al), -math.sin(2 * al), 0.0])
    e2 = np.array([-math.cos(al), math.sin(al), 0.0])
    b = 2.0 * math.cos(al)
    h = float(height)
    P0 = np.zeros(3)
    P1 = P0 + 2.0 * e1
    P2 = P1 + b * e2
    P3 = P2 + np.array([0.0, 0.0, h])
    P4 = P3 + 2.0 * e4
    P5 = P4 + b * e2
    poly = [P0, P1, P2, P3, P4, P5]
    edges = [P1 - P0, P2 - P1, P3 - P2, P4 - P3, P5 - P4, P0 - P5]
    return ([tuple(p) for p in poly], [tuple(e) for e in edges])


# Reflection words per member: 'cbdbdb' is {I, c} x D3 -- the six
# in-plane triangles of the hexagonal cell times the two lid layers, 12
# copies; at 45 the in-plane group is D4 and the cell takes 16.  The
# second word adds the bottom-lid reflection for a second vertical
# period (24 / 32 copies).
_TWP_WORDS = {60.0: ('cbdbdb', 'fcbdbdb'),
              45.0: ('cbdbdbdb', 'fcbdbdbdb')}


def twp_params(alpha_deg=60.0, height=1.0):
    """Set the T-Wp family member, the way `gw_params` sets GW's.

    `alpha_deg` picks the crystallographic member (60 = T-Wp, 45 =
    I-WP); `height` is the brick height of the conjugate contour, the
    family's free deformation parameter.
    """
    a = 45.0 if abs(float(alpha_deg) - 45.0) < 7.5 else 60.0
    spec = CONJUGATE_SURFACES['TWP']
    poly, edges = twp_poly(a, height)
    spec['poly'] = poly
    spec['normals'] = edges
    spec['words'] = _TWP_WORDS[a]
    spec['alpha'] = a
    spec['height'] = float(height)
    return spec


_TWP_POLY0, _TWP_EDGES0 = twp_poly(60.0, 1.0)
CONJUGATE_SURFACES['TWP'] = {
    'name': "Schoen-Karcher T-Wp (hexagonal wrapped package)",
    'alpha': 60.0,
    'height': 1.0,
    'poly': _TWP_POLY0,
    'normals': _TWP_EDGES0,
    # The two diagonal arcs land in the SAME plane -- forced by the
    # contour's 180-degree symmetry.  Measured before pinning: their
    # offsets differ by 8.8e-6 at alpha = 60 and 6.4e-7 at 45, i.e. the
    # symmetry really does kill the parallel-plane period and the pin
    # only removes discretization noise.
    'same': {4: 1},
    'letters': {'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 4, 'f': 5},
    'words': _TWP_WORDS[60.0],
}


def _conj_segment_ids(P, poly):
    """Label each point by the contour segment it sits on."""
    poly = np.asarray(poly, dtype=float)
    n = len(poly)
    best = np.full(len(P), np.inf)
    sid = np.zeros(len(P), dtype=np.int64)
    for k in range(n):
        a = poly[k]
        d = poly[(k + 1) % n] - a
        t = np.clip(((P - a) @ d) / max(float(d @ d), 1e-300), 0.0, 1.0)
        dist = np.linalg.norm(P - (a + t[:, None] * d), axis=1)
        hit = dist < best
        best = np.where(hit, dist, best)
        sid = np.where(hit, k, sid)
    return sid


def conjugate_patch(key, m=120, rings=20, iters=400):
    """Solve the Plateau problem, conjugate it, and land its boundary
    exactly on the mirror planes.

    Returns `(V, quads, arc_planes)` with one `(unit normal, offset)`
    per boundary arc, in the datafile's own constraint order -- the
    assembly words index generators by that order.
    """
    spec = CONJUGATE_SURFACES[key]
    poly = np.asarray(spec['poly'], dtype=float)
    # Corner-preserving resample.  A uniform resample misses every
    # polygon corner by up to half a sample spacing, and the corners are
    # exactly the points where 2k reflected copies of the conjugate
    # piece meet -- each missed corner became a small 2k-gon pinhole
    # around its image in the assembled cell (measured on T-Wp: sixty
    # open edges after the lattice fold, all clustered on corner-axis
    # images, and an Euler characteristic of -21 against the derived
    # -8).  Same disease and same cure as the Evolver cells
    # (`resample_loop_corners`).
    loop = resample_loop_corners(np.vstack([poly, poly[:1]]), m)
    V, quads, fixed = build_disk_grid(loop, rings)
    V = np.asarray(V, dtype=float)
    fixed = np.asarray(fixed, dtype=bool)
    T = np.asarray(_quads_to_tris(quads))
    V = np.asarray(minimize_area(V.copy(), T, fixed, outer_iters=iters),
                   dtype=float)

    W = discrete_adjoint(V, T, bangle=90.0, mode="corner")

    bnd = np.nonzero(fixed)[0]
    sid = _conj_segment_ids(V[bnd], poly)
    nrm = [np.asarray(v, float) / np.linalg.norm(np.asarray(v, float))
           for v in spec['normals']]
    off = []
    for k in range(len(nrm)):
        pts = W[bnd[sid == k]]
        off.append(float((pts @ nrm[k]).mean()) if len(pts) else 0.0)
    for a, b in spec.get('same', {}).items():
        off[a] = off[b]

    for k in range(len(nrm)):
        idx = bnd[sid == k]
        if not len(idx):
            continue
        W[idx] -= ((W[idx] @ nrm[k]) - off[k])[:, None] * nrm[k]
    # A corner sample lies on TWO of the mirror planes, and the loop
    # above lands it on only one of them -- the other still misses by
    # the raw conjugate's ~1e-2, which no weld tolerance should be
    # asked to close.  Land each corner on the intersection LINE of its
    # two planes (least-squares step onto both constraints at once).
    ncon = len(nrm)
    for ci in range(len(poly)):
        d2 = np.linalg.norm(V[bnd] - poly[ci], axis=1)
        j = int(np.argmin(d2))
        if d2[j] > 1e-9:        # resample did not keep this corner
            continue
        jv = bnd[j]
        k1, k2 = (ci - 1) % ncon, ci
        A2 = np.array([nrm[k1], nrm[k2]])
        r2 = np.array([off[k1] - W[jv] @ nrm[k1],
                       off[k2] - W[jv] @ nrm[k2]])
        dw, *_ = np.linalg.lstsq(A2, r2, rcond=None)
        W[jv] = W[jv] + dw
    W = np.asarray(minimize_area(W.copy(), T, fixed,
                                 outer_iters=max(1, iters // 2)),
                   dtype=float)

    # One plane PER ARC, in datafile order -- not deduplicated.  The
    # assembly words below index generators by arc, so collapsing
    # coincident planes here would renumber the letters.
    return W, [tuple(f) for f in quads], list(zip(nrm, off))


def _reflection(n, c):
    M = np.eye(4)
    M[:3, :3] = np.eye(3) - 2.0 * np.outer(n, n)
    M[:3, 3] = 2.0 * c * n
    return M


# Order of the transform set each surface's own cell word produces,
# measured by running Brakke's datafiles in Evolver 2.70.  Gated as an
# equality in `_selftest`, because a change here means the letter-to-arc
# mapping is wrong, not that the mesh got slightly worse.
_CONJ_CELL_COPIES = {'GW': 12, 'HT_HR': 24, 'TR_HT': 24, 'HR_TR': 24,
                     'TWP': 12}


def _matkey(M):
    return tuple(np.round(np.asarray(M)[:3, :].ravel(), 7) + 0.0)


def eval_transform_expr(gens, word):
    """Evolver's `transform_expr`, which is how Brakke states a unit cell.

    Each letter `g` denotes the SET {I, g}, and juxtaposition means all
    ordered products, so scanning the word left to right the transform
    set doubles:  S := S union S*g.  The result is every product of a
    SUBSEQUENCE of the word, deduplicated as group elements -- which is
    what keeps it small: "bcbcbc" is 12 transforms (the dihedral group
    D6), not 2^6 = 64, and "adacada" is 42, not 128.

    Composition is left to right, so the RIGHTMOST letter acts on points
    first.  Read the word right to left and it says: reflect the patch in
    the last letter's mirror, then double that cluster in the next, and
    so on.

    Verified against Evolver 2.70 itself, which reports 16 for SSadj's
    "dcba", 24 for the hybrids' "abcbcbc" and 42 for GW's "adacada".
    """
    S = [np.eye(4)]
    seen = {_matkey(S[0])}
    for ch in word:
        G = gens[ch]
        for M in list(S):
            N = M @ G
            k = _matkey(N)
            if k not in seen:
                seen.add(k)
                S.append(N)
    return S


def conjugate_tile(V, quads, arc_planes, spec, depth=2, tol=1e-5):
    """Assemble the cell Brakke's datafile names, not a ball of copies.

    `Reflections` selects: 1 the bare patch, 2 the surface's own cell
    word, 3+ the next word it defines (a layer, or seven cells).

    This replaced a nearest-N centroid ball, and the ball was wrong twice
    over.  Its counts (12/32/72/144) missed the canonical ones -- 12, 24
    and 42 for these surfaces -- and its SHAPE was wrong regardless:
    GW's layer is a flat 6.2 x 6.5 x 1.9 hexagonal slab, which no ball
    approximates.  An earlier attempt grew the orbit breadth-first in the
    WORD metric instead, which is worse again: reflecting in two parallel
    mirrors makes a translation, so the shortest-word translation runs
    away and GW came out 6.0 x 5.4 x 16.8, a column.

    The groups are infinite, but that never has to be dealt with: a word
    of length L bounds the set at 2^L before dedup, and Brakke's longest
    is 13 letters.
    """
    V = np.asarray(V, dtype=float)
    words = spec.get('words') or ()
    if int(depth) <= 1 or not words:
        return V, list(quads), 1
    word = words[min(int(depth) - 2, len(words) - 1)]
    gens = {ch: _reflection(*arc_planes[k])
            for ch, k in spec['letters'].items()}
    mats = eval_transform_expr(gens, word)

    # A second, IMAGE-level dedup on top of the matrix one: distinct
    # group elements can still place this particular patch identically
    # when the patch is stabilised by part of the group.
    keep = []
    seen = set()
    c0 = V.mean(0)
    for M in mats:
        k = tuple(np.round(c0 @ M[:3, :3].T + M[:3, 3], 5))
        if k in seen:
            continue
        seen.add(k)
        keep.append(M)

    pts = np.concatenate([V @ M[:3, :3].T + M[:3, 3] for M in keep])
    nV = len(V)
    faces = []
    for j, M in enumerate(keep):
        flip = float(np.linalg.det(M[:3, :3])) < 0.0
        for f in quads:
            g = tuple(i + j * nV for i in f)
            faces.append(g[::-1] if flip else g)
    W, wf = _weld_points(pts, faces, tol)
    return W, wf, len(keep)


def _face_components(wf, W=None):
    """Per-face component label: faces joined across shared edges, and
    pieces joined where they share both ends of an edge (a T-junction
    seam) -- but never through a lone shared point.

    Returns `(labels, efaces)`: `efaces` maps each edge to the faces
    using it, for callers that also count over-shared edges.
    """
    efaces = {}
    for fi, f in enumerate(wf):
        mm = len(f)
        for t in range(mm):
            x, y = f[t], f[(t + 1) % mm]
            if x == y:
                continue
            e = (x, y) if x < y else (y, x)
            efaces.setdefault(e, []).append(fi)
    parent = list(range(len(wf)))

    def _find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for fs in efaces.values():
        r0 = _find(fs[0])
        for fj in fs[1:]:
            r1 = _find(fj)
            if r0 != r1:
                parent[r1] = r0
    # A seam whose two sides were sampled differently shares vertices
    # but not edges (T-junctions: p-q is an edge on one side, p-r-q on
    # the other) and is still a join.  So two pieces sharing BOTH ends
    # of an edge of either are one; a single shared point is not.
    vlab = {}
    for fi, f in enumerate(wf):
        r = _find(fi)
        for v in f:
            vlab.setdefault(v, set()).add(r)
    for (x, y), fs in efaces.items():
        lx, ly = vlab.get(x), vlab.get(y)
        if len(lx) < 2 or len(ly) < 2:
            continue
        for other in lx & ly:
            r0, r1 = _find(fs[0]), _find(other)
            if r0 != r1:
                parent[r1] = r0
    if W is not None:
        # A seam sampled INCOMMENSURATELY on its two sides shares only
        # every few vertices, never both ends of an edge (Schwarz H's
        # stacked cells meet along vertical lines sampled at different
        # spacings).  It still differs from a point contact: along a
        # seam the two pieces' boundaries leave each shared vertex in
        # the same direction, at a point contact they part.  Two such
        # aligned shared vertices make a join.
        W = np.asarray(W, dtype=float)
        bdir = {}
        for (x, y), fs in efaces.items():
            if len(fs) != 1:
                continue
            r = _find(fs[0])
            d = W[y] - W[x]
            nd = float(np.linalg.norm(d))
            if nd <= 1e-15:
                continue
            d = d / nd
            bdir.setdefault((r, x), []).append(d)
            bdir.setdefault((r, y), []).append(-d)
        vroots = {}
        for (r, v) in bdir:
            vroots.setdefault(v, set()).add(r)
        votes = {}
        for v, rs in vroots.items():
            if len(rs) < 2:
                continue
            rs = sorted(rs)
            for ia in range(len(rs)):
                for ib in range(ia + 1, len(rs)):
                    A = np.asarray(bdir[(rs[ia], v)])
                    B = np.asarray(bdir[(rs[ib], v)])
                    if float(np.max(A @ B.T)) > 0.985:
                        k = (rs[ia], rs[ib])
                        votes[k] = votes.get(k, 0) + 1
        for (ra, rb), nv in votes.items():
            if nv >= 2:
                r0, r1 = _find(ra), _find(rb)
                if r0 != r1:
                    parent[r1] = r0
    return [_find(i) for i in range(len(wf))], efaces


def _component_with(W, wf, seed, strict=False):
    """The faces vertex-connected to vertex `seed`, re-indexed compactly.
    `strict`: edge-connected to the first face using `seed` instead (see
    `_orbit_defects` -- sheets touching at a point are two)."""
    if strict:
        labels, _ef = _face_components(wf, W)
        first = next((i for i, f in enumerate(wf) if seed in f), None)
        if first is None:
            return np.zeros((0, 3)), []
        keep = [f for f, lab in zip(wf, labels) if lab == labels[first]]
        used = sorted({v for f in keep for v in f})
        remap = {v: i for i, v in enumerate(used)}
        W = np.asarray(W, dtype=float)
        return W[used], [tuple(remap[v] for v in f) for f in keep]
    parent = list(range(len(W)))

    def _find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for f in wf:
        r0 = _find(f[0])
        for v in f[1:]:
            r1 = _find(v)
            if r0 != r1:
                parent[r1] = r0
    root = _find(seed)
    keep = [f for f in wf if _find(f[0]) == root]
    used = sorted({v for f in keep for v in f})
    remap = {v: i for i, v in enumerate(used)}
    W = np.asarray(W, dtype=float)
    return W[used], [tuple(remap[v] for v in f) for f in keep]


def _orbit_defects(W, wf, strict=False):
    """(duplicate faces, over-shared edges, component count).

    By default pieces sharing any vertex are one component.  `strict`
    counts through shared edges instead (and seams whose sides were
    sampled differently, see `_face_components`), so two sheets that
    only touch at a point are two.  The sublattice and region tilings
    need strict:
    once the cells' corners were reinstated exactly
    (`snap_loop_to_symmetry`), Hexplane 1's companion sheets met at
    isolated corner points, welded there, and a translate lying apart
    from the cell passed as touching -- the 2x2x2 block came out as
    fourteen scattered cells -- and R-II's centred lattice gave a cross
    of four blocks meeting at their corners.  A single CELL keeps the
    lenient count: Triplane 0 is genuinely pinched, four sheets of six
    copies meeting at the axis points.  A
    vertex no face uses counts as a component of its own either way.
    """
    dup = len(wf) - len({frozenset(f) for f in wf})
    if strict:
        labels, efaces = _face_components(wf, W)
        over = sum(1 for fs in efaces.values() if len(fs) > 2)
        comps = len(set(labels))
        used = {v for f in wf for v in f}
        comps += sum(1 for i in range(len(W)) if i not in used)
        return dup, over, comps
    ec = {}
    for f in wf:
        mm = len(f)
        for t in range(mm):
            x, y = f[t], f[(t + 1) % mm]
            if x == y:
                continue
            e = (x, y) if x < y else (y, x)
            ec[e] = ec.get(e, 0) + 1
    over = sum(1 for v in ec.values() if v > 2)
    parent = list(range(len(W)))

    def _find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for f in wf:
        r0 = _find(f[0])
        for v in f[1:]:
            r1 = _find(v)
            if r0 != r1:
                parent[r1] = r0
    comps = len({_find(i) for i in range(len(W))})
    return dup, over, comps


def conjugate_tile_checked(V, quads, arc_planes, spec, depth=2):
    """`conjugate_tile`, but only if the assembly verifies.

    Tries the requested word FIRST and falls back through the shorter
    ones, ending at the bare patch.  It used to count upwards from depth
    1 and stop at the first failure, which silently disabled the whole
    feature the moment depth 1 came to mean "the bare patch": that
    returns one copy, the loop read one copy as a failed orbit, and every
    surface fell back before the real word was ever tried.

    The gate itself is the R family's and stays strict for the same
    reason: an assembly that fails it is not a slightly-wrong surface but
    a pile of coincident sheets, which still renders as a plausible
    picture.  Falling back is the correct answer, not a consolation
    prize.
    """
    for d in range(max(int(depth), 1), 1, -1):
        W, wf, n = conjugate_tile(V, quads, arc_planes, spec, depth=d)
        if n <= 1:
            continue
        dup, over, comps = _orbit_defects(W, wf)
        if dup == 0 and over == 0 and comps == 1:
            return W, wf, n
    return np.asarray(V, dtype=float), list(quads), 1


def conjugate_lattice_fold(W, wf, arc_planes, quant=1e-4):
    """Fold an assembled conjugate cell onto its own translation lattice
    and measure the closed surface's Euler characteristic.

    The lattice is not assumed: pure translations are recovered from
    the group the arc-plane reflections generate (products of parallel
    mirrors), the three shortest independent ones form the basis, and
    every vertex is reduced modulo it.  What comes back --
    `(chi, open_edges, over_edges, basis_lengths)` -- is the strongest
    topology gate this route has: a genus-g TPMS cell must fold to
    chi = 2 - 2g with NO open and NO over-shared edges, and a pile of
    coincident sheets, a pinholed assembly or a wrong subgroup all fail
    it while still rendering plausibly.
    """
    W = np.asarray(W, dtype=float)
    refl = [_reflection(*p) for p in arc_planes]
    seen = {_matkey(np.eye(4)): np.eye(4)}
    frontier = [np.eye(4)]
    for _ in range(6):
        newf = []
        for M in frontier:
            for R in refl:
                N = M @ R
                k = _matkey(N)
                if k in seen or np.abs(N[:3, 3]).max() > 12.0:
                    continue
                seen[k] = N
                newf.append(N)
        frontier = newf
    trans = sorted((M[:3, 3] for M in seen.values()
                    if np.allclose(M[:3, :3], np.eye(3), atol=1e-12)
                    and np.linalg.norm(M[:3, 3]) > 1e-6),
                   key=np.linalg.norm)
    basis = []
    for t in trans:
        cand = basis + [t]
        if np.linalg.matrix_rank(np.array(cand), tol=1e-6) == len(cand):
            basis = cand
        if len(basis) == 3:
            break
    if len(basis) < 3:
        return None, None, None, None
    B = np.array(basis)
    C = (np.linalg.inv(B.T) @ W.T).T
    Cf = C - np.floor(C + quant / 2.0)
    key = np.round(Cf / quant).astype(np.int64)
    key[key >= int(round(1.0 / quant))] = 0
    _uniq, inv = np.unique(key, axis=0, return_inverse=True)
    faces = []
    for f in wf:
        g = tuple(dict.fromkeys(int(inv[i]) for i in f))
        if len(g) >= 3:
            faces.append(g)
    cnt = {}
    for f in faces:
        mm = len(f)
        for i in range(mm):
            x, y = f[i], f[(i + 1) % mm]
            e = (x, y) if x < y else (y, x)
            cnt[e] = cnt.get(e, 0) + 1
    nv = len({x for f in faces for x in f})
    chi = nv - len(cnt) + len(faces)
    op = sum(1 for c in cnt.values() if c == 1)
    ov = sum(1 for c in cnt.values() if c > 2)
    return chi, op, ov, np.linalg.norm(B, axis=1)


def conjugate_surface(key, m=120, rings=20, iters=400, depth=2):
    """Patch, orbit and patch area -- the headless entry point."""
    V, quads, arc_planes = conjugate_patch(key, m=m, rings=rings,
                                           iters=iters)
    W, wf, n = conjugate_tile_checked(V, quads, arc_planes,
                                      CONJUGATE_SURFACES[key], depth=depth)
    T = np.asarray(_quads_to_tris(quads))
    return W, wf, n, mesh_area(np.asarray(V, dtype=float), T)


def conjugate_block(key, Vcell, fcell, counts, m, rings):
    """A block of conjugate cells, laid through the symmetry group.

    A COUNTS triple arrives here instead of a reflection depth (the
    operator hands these rows their Cells X/Y/Z, as it does the Evolver
    cells).  Translating the assembled cell by its bounding box -- the
    old route -- reaches only the axes whose walls happen to carry
    matching samples: GW's cell tiled along y and z and refused x,
    T-Wp's hexagonal cell refused y, and both shipped as slabs.  The
    group knows the true neighbours, so the block comes from
    `fe_cell_tile_group` with the cell word's letters plus every arc
    mirror (the parallel pair that makes a period can sit outside the
    word).  If the gate refuses, the bbox tiling stands in as before.
    """
    spec = CONJUGATE_SURFACES[key]
    words = spec.get('words') or ()
    if words:
        V, quads, arc_planes = conjugate_patch(key, m=m, rings=rings)
        lets = {ch: _reflection(*arc_planes[k])
                for ch, k in spec['letters'].items()}
        for i, pl_ in enumerate(arc_planes):
            lets['_%d' % i] = _reflection(*pl_)
        for tol in (1e-5, 3e-5, 1e-4):
            got = fe_cell_tile_group(
                None, V, [tuple(q) for q in quads], counts,
                spec={'letters': lets, 'word': words[0], 'tol': tol})
            if got is not None:
                return got
    W, wf, _n = tile_periodic(Vcell, [tuple(f) for f in fcell], counts)
    return W, wf


def conjugate_build(key, cells, res_per_cell, scale, theta):
    """TPMS_EXACT-compatible wrapper: build, centre, and fit into the
    2*scale cube the rest of the catalog uses."""
    # The patch is a disk grid, so its quad count is m * rings and grows
    # as the SQUARE of the resolution -- then it is multiplied by the
    # copy count.  6*res by res put 15000 quads in one patch at the
    # resolution 50 the UI offers, which is 480k faces before tiling even
    # starts.  Half that in each direction is visually indistinguishable
    # here and keeps the tiled mesh usable.
    res = max(int(res_per_cell), 8)
    m = max(24, 3 * res)
    rings = max(6, res // 2)
    counts = None
    if not np.isscalar(cells):
        counts = tuple(max(1, int(c)) for c in (list(cells) + [1, 1, 1])[:3])
    depth = max(1, int(cells)) if counts is None else 2
    V, faces, _n, _a = conjugate_surface(key, m=m, rings=rings, depth=depth)
    if counts is not None and max(counts) > 1:
        V, faces = conjugate_block(key, V, faces, counts, m=m, rings=rings)
    V = np.asarray(V, dtype=float)
    if len(V):
        V = V - 0.5 * (V.max(0) + V.min(0))
        span = float(np.max(V.max(0) - V.min(0)))
        if span > 1e-12:
            V = V * (2.0 * scale / span)
    if theta:
        ct, st = math.cos(theta), math.sin(theta)
        R = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
        V = V @ R.T
    return V, faces


def _selftest():
    ok = True

    # resample_loop must lay points at uniform arclength and keep them on the
    # curve.  Sampled from a fine polygon so the chord-vs-arc discrepancy at
    # the input corners (which is real, and O(1/n^2)) stays well below the
    # non-uniformity a broken resampler would produce.
    ang = np.linspace(0.0, TAU, 512, endpoint=False)
    circ = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=1)
    r = resample_loop(circ, 64)
    step = np.linalg.norm(np.roll(r, -1, axis=0) - r, axis=1)
    spread = float(np.ptp(step)) / float(np.mean(step))
    oncurve = abs(float(np.mean(np.hypot(r[:, 0], r[:, 1]))) - 1.0)
    good = len(r) == 64 and spread < 1e-3 and oncurve < 1e-3
    ok &= good
    print(f"plateau: resample_loop n={len(r)} step spread={spread:.2e} "
          f"|r-1|={oncurve:.2e} {'OK' if good else 'FAIL'}")

    # Schoen's batwing assembles with no slit: its baked loop reaches the
    # symmetry corners (0, 1/2, 0) and (1/2, 1/2, 1/2) -- an earlier bake
    # jumped past them, so every copy carried a notch and the assembled
    # cell had slits -- and no edge inside the cell is free.
    from .fecells import FE_CELLS
    from collections import Counter
    loop = np.asarray(FE_CELLS['SCHOEN_BATWING']['loops'][0], dtype=float)
    has = [bool(np.min(np.linalg.norm(loop - np.array(c), axis=1)) < 1e-3)
           for c in ((0, 0.5, 0), (0.5, 0.5, 0.5))]
    Vb, Qb = fe_cell_patch('SCHOEN_BATWING', m=24, rings=4)
    got = fe_cell_assemble('SCHOEN_BATWING', Vb, Qb)
    free = -1
    if got is not None:
        Wb, Fb = np.asarray(got[0]), got[1]
        cnt = Counter()
        for f in Fb:
            for i in range(len(f)):
                a, b = f[i], f[(i + 1) % len(f)]
                cnt[(min(a, b), max(a, b))] += 1
        lo, hi = Wb.min(0), Wb.max(0)

        def onbox(x):
            return bool(np.any((np.abs(x - lo) < 1e-6) | (np.abs(x - hi) < 1e-6)))
        free = sum(1 for (a, b), c in cnt.items()
                   if c == 1 and not (onbox(Wb[a]) and onbox(Wb[b])))
    good = all(has) and free == 0
    ok &= good
    print(f"plateau: batwing loop reaches its corners {has}, free edges "
          f"inside the cell {free} {'OK' if good else 'FAIL'}")

    # Brakke's pseudo-batwing is a face-centred tile two cubes in
    # volume: a unit step lays the neighbour ON the cell, which the weld
    # gate alone passed (overlapping sheets share no edges).  A 2x2x2
    # request must lay the 14 sites of a conventional face-centred cube
    # as one welded sheet -- it used to fall back to the lone cell, and
    # then to lay 8 cells overlapping.
    Vp, Qp = fe_cell_patch('BRAKKE_PSEUDO_BATWING', m=24, rings=4)
    one = fe_cell_assemble('BRAKKE_PSEUDO_BATWING', Vp, Qp)
    blk = fe_cell_tile_group('BRAKKE_PSEUDO_BATWING', Vp, Qp, (2, 2, 2))
    good = (one is not None and blk is not None
            and len(blk[1]) == 14 * len(one[1])
            and _orbit_defects(*blk, strict=True) == (0, 0, 1))
    ok &= good
    print(f"plateau: pseudo-batwing 2x2x2 block "
          f"{None if blk is None else (len(blk[1]), _orbit_defects(*blk, strict=True))} "
          f"{'OK' if good else 'FAIL'}")

    # mesh_area on a unit square split into two triangles is exactly 1.
    Vs = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0], [0.0, 1.0, 0]])
    Ts = np.array([[0, 1, 2], [0, 2, 3]])
    a = mesh_area(Vs, Ts)
    good = abs(a - 1.0) < 1e-12
    ok &= good
    print(f"plateau: mesh_area unit square={a:.12f} {'OK' if good else 'FAIL'}")

    # The real gate: area minimization between two coaxial circles must
    # converge to the catenoid.  For radius 1 rings at z = +-0.5 the neck of
    # the minimal catenoid solves r0 cosh(0.5/r0) = 1 -> r0 = 0.8483...,
    # with area 2*pi*r0*(r0*sinh(1/r0)/... ) -- checked here structurally:
    # the solve must (a) reduce area, (b) leave the pinned rims untouched,
    # (c) pull the waist inside the initial cylinder.
    h, nring, nrow = 0.5, 48, 13
    th = np.linspace(0.0, TAU, nring, endpoint=False)
    zs = np.linspace(-h, h, nrow)
    V = np.array([[math.cos(t), math.sin(t), z] for z in zs for t in th])
    T = []
    for j in range(nrow - 1):
        for i in range(nring):
            a0 = j * nring + i
            b0 = j * nring + (i + 1) % nring
            T.append([a0, b0, a0 + nring])
            T.append([b0, b0 + nring, a0 + nring])
    T = np.array(T)
    fixed = np.zeros(len(V), dtype=bool)
    fixed[:nring] = True
    fixed[-nring:] = True
    rim0 = V[:nring].copy()
    a0 = mesh_area(V, T)
    minimize_area(V, T, fixed, outer_iters=40)
    a1 = mesh_area(V, T)
    waist = float(np.mean(np.hypot(V[nrow // 2 * nring:(nrow // 2 + 1) * nring, 0],
                                   V[nrow // 2 * nring:(nrow // 2 + 1) * nring, 1])))
    rim_moved = float(np.max(np.abs(V[:nring] - rim0)))
    r0 = 0.8483
    good = (a1 < a0 and rim_moved < 1e-12 and abs(waist - r0) < 0.02
            and bool(np.all(np.isfinite(V))))
    ok &= good
    print(f"plateau: catenoid area {a0:.4f} -> {a1:.4f}, waist={waist:.4f} "
          f"(exp {r0:.4f}), rims pinned ({rim_moved:.1e}) "
          f"{'OK' if good else 'FAIL'}")

    # The same solve with in-loop grooming (flips + tangential
    # averaging) must still converge to the catenoid with pinned rims,
    # and the historical clamped mode must keep working as a fallback.
    for label, kw in (("groomed", dict(groom_every=4)),
                      ("clamped", dict(cotan_mode="clamp"))):
        V2 = np.array([[math.cos(t), math.sin(t), z]
                       for z in zs for t in th])
        T2 = T.copy()
        rimA = V2[:nring].copy()
        minimize_area(V2, T2, fixed, outer_iters=40, **kw)
        waist2 = float(np.mean(np.hypot(
            V2[nrow // 2 * nring:(nrow // 2 + 1) * nring, 0],
            V2[nrow // 2 * nring:(nrow // 2 + 1) * nring, 1])))
        moved2 = float(np.max(np.abs(V2[:nring] - rimA)))
        good = (abs(waist2 - r0) < 0.02 and moved2 < 1e-12
                and bool(np.all(np.isfinite(V2))))
        ok &= good
        print(f"plateau: catenoid ({label}) waist={waist2:.4f}, rims "
              f"pinned ({moved2:.1e}) {'OK' if good else 'FAIL'}")

    # The R family is certified by AREA, not by median |H|.  On a mesh
    # produced by relaxation rather than by integration, |H| measures
    # triangle quality as much as it measures the surface -- R-II's rises
    # under refinement while its area settles to five figures -- so area
    # is the honest invariant and the one gated here.
    for key in ('R1', 'R2', 'R3', 'I6', 'I8', 'I9'):
        areas = []
        for m, rows in ((96, 16), (144, 24)):
            _V, _Q, a = ring_surface(key, m=m, rows=rows)
            areas.append(a)
        drift = abs(areas[1] - areas[0]) / max(areas[1], 1e-30)
        good = drift < 0.01 and areas[1] > 1e-6
        ok &= good
        print("plateau: ring %s area %.6f -> %.6f (drift %.4f%%) %s"
              % (key, areas[0], areas[1], 100.0 * drift,
                 'OK' if good else 'FAIL'))

    # The tiling must be ACCEPTED where the generators are right and
    # REFUSED where they are not.  Both halves matter: a check that only
    # ever accepts would have passed the first version of
    # `ring_generators`, which applied the R family's half-turns to the
    # I family and welded I-9 into 14 266 over-shared edges while halving
    # its vertex count -- coincident sheets, invisible to a component
    # count.
    for key, expect_tiled in (('R2', True), ('R3', True),
                              ('I9', True), ('I8', False), ('I6', False)):
        V, Q, _a = ring_surface(key, m=96, rows=16)
        W, QQ, n = ring_tile_checked(V, Q, key, depth=2)
        ec = {}
        for f in QQ:
            mm = len(f)
            for t in range(mm):
                x, y = f[t], f[(t + 1) % mm]
                e = (x, y) if x < y else (y, x)
                ec[e] = ec.get(e, 0) + 1
        over = sum(1 for c in ec.values() if c > 2)
        tiled = n > 1
        good = (over == 0) and (tiled == expect_tiled)
        ok &= good
        print("plateau: ring %s tiling %s (%d copies, %d over-shared) %s"
              % (key, "accepted" if tiled else "refused -> patch",
                 n, over, 'OK' if good else 'FAIL'))

    # The discrete adjoint: only the two facts that ARE established.
    a3 = np.array([0., 0., 0.])
    b3 = np.array([1., 0., 0.])
    c3 = np.array([0.3, 0.9, 0.2])
    Vt = np.array([a3, b3, c3])
    Tt = np.array([[0, 1, 2]])
    ev = [b3 - a3, c3 - b3, a3 - c3]
    nn = np.cross(ev[0], ev[1])
    nn = nn / np.linalg.norm(nn)
    worst_close = 0.0
    worst_len = 0.0
    for ang in (0.0, 30.0, 90.0):
        bc = math.cos(math.radians(ang))
        bs = math.sin(math.radians(ang))

        def _st(eo, _bc=bc, _bs=bs):
            return -0.5 * (_bc * eo + _bs * np.cross(nn, eo))

        Pp = [np.zeros(3), None, None]
        Pp[1] = Pp[0] + _st(ev[2])
        Pp[2] = Pp[1] + _st(ev[0])
        worst_close = max(worst_close,
                          float(np.linalg.norm(Pp[2] + _st(ev[1]) - Pp[0])))
        for k, want in enumerate((ev[2], ev[0], ev[1])):
            got = float(np.linalg.norm(Pp[(k + 1) % 3] - Pp[k]))
            worst_len = max(worst_len,
                            abs(got - 0.5 * float(np.linalg.norm(want))))
    good = worst_close < 1e-12 and worst_len < 1e-12
    ok &= good
    print("plateau: adjoint facet relation closes %.1e, medial lengths "
          "|e|/2 to %.1e %s"
          % (worst_close, worst_len, 'OK' if good else 'FAIL'))

    # ...and bangle 0 must be the identity on a real mesh.
    tt = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)
    lo = np.stack([np.cos(tt), np.sin(tt), np.zeros_like(tt)], 1)
    hi = lo.copy()
    hi[:, 2] = 1.0
    Vc, qc, fx = build_annulus_grid(lo, hi, 8)
    Tc = _quads_to_tris(qc)
    Vc = np.asarray(minimize_area(np.asarray(Vc, float).copy(), Tc, fx,
                                  outer_iters=80), dtype=float)
    Wc = discrete_adjoint(Vc, Tc, bangle=0.0)
    da = abs(mesh_area(Wc, Tc) / max(mesh_area(Vc, Tc), 1e-30) - 1.0)
    good = da < 1e-9
    ok &= good
    print("plateau: adjoint at bangle 0 is the identity (area ratio "
          "off by %.1e) %s" % (da, 'OK' if good else 'FAIL'))

    # The conjugate must be ISOMETRIC, and with Brakke's reconstruction
    # that is checkable FACET BY FACET, not just in total: each triangle
    # (P1+P2-P3, -P1+P2+P3, P1-P2+P3) is the Bonnet rotation of its
    # parent about the parent's own normal, hence congruent to it.
    #
    # Two weaker reconstructions were measured first and neither is the
    # conjugate: the conforming meshes only approach the right area under
    # refinement, and the medial triangles are isometric but cover a
    # quarter of it.  Gate on the real thing.
    #
    # The two Bonnet angles are gated differently ON PURPOSE:
    #
    #   bangle 0 is the identity, so per-facet congruence must hold to
    #   ROUNDOFF (1e-11) and the total area must match exactly.  That
    #   catches any error in the reconstruction algebra itself.
    #
    #   bangle 90 propagates a 1-form that is closed only insofar as the
    #   input is discretely minimal, and `_adjoint_edge_positions` fits
    #   it by least squares, which SPREADS the closure defect over the
    #   mesh.  Per-facet congruence is therefore only ~3e-3 in the mean,
    #   while the defect cancels in the sum and the TOTAL area survives
    #   to ~2e-4.  So the total is what is gated here, and the number is
    #   a measure of how discretely minimal `minimize_area`'s output is,
    #   not of the transform.  Tightening it means polishing the input,
    #   not touching this code.
    r3v = math.sqrt(3.0)
    hexpoly = np.array([[0, 0, 0], [r3v, -1, 0], [r3v, -1, 1.0],
                        [r3v / 2, -1.5, 1.0], [r3v / 2, .5, 1.0],
                        [r3v / 2, .5, 0]], dtype=float)
    lp = resample_loop(np.vstack([hexpoly, hexpoly[:1]]), 96)
    Vh, qh, fxh = build_disk_grid(lp, 16)
    Th = np.asarray(_quads_to_tris(qh))
    Vh = np.asarray(minimize_area(np.asarray(Vh, float).copy(), Th, fxh,
                                  outer_iters=300), dtype=float)

    def _tri_areas(P, F):
        P = np.asarray(P, dtype=float)
        F = np.asarray(F)
        A, B, C = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)

    face_a = _tri_areas(Vh, Th)
    tot_a = float(face_a.sum())
    for ang, cong_tol, tot_tol in ((0.0, 1e-11, 1e-12), (90.0, None, 2e-3)):
        Pa, Fa = adjoint_mesh(Vh, Th, bangle=ang)
        new_a = _tri_areas(Pa, np.asarray(Fa))
        cong = float(np.max(np.abs(new_a - face_a) / np.maximum(face_a, 1e-300)))
        rat = float(new_a.sum()) / max(tot_a, 1e-30)
        good = abs(rat - 1.0) < tot_tol and bool(np.all(np.isfinite(Pa)))
        if cong_tol is not None:
            good = good and cong < cong_tol
        ok &= good
        print("plateau: conjugate at %2.0fdeg -- per-facet congruence %.1e, "
              "total area ratio %.9f %s"
              % (ang, cong, rat, 'OK' if good else 'FAIL'))

    # The conjugate-Plateau route, end to end: Plateau -> conjugate ->
    # project onto the mirrors -> reflect.  Three things are gated, and
    # the middle one is the whole point of the route.
    #
    #   * the patch area converges under refinement (it is a relaxation,
    #     so area is the honest invariant -- see the R family above);
    #   * the boundary lands EXACTLY on its mirror planes.  Not "nearly":
    #     at the ~2e-3 the raw conjugate achieves, reflected copies do
    #     not weld at all, so this is pass/fail rather than a tolerance;
    #   * the orbit verifies, so `conjugate_tile_checked` returns more
    #     than the bare patch.
    for key in sorted(CONJUGATE_SURFACES):
        areas = []
        planes = quads = Vc = None
        for mm, rr in ((72, 12), (96, 16)):
            Vc, quads, planes = conjugate_patch(key, m=mm, rings=rr,
                                                iters=250)
            areas.append(mesh_area(Vc, np.asarray(_quads_to_tris(quads))))
        drift = abs(areas[1] - areas[0]) / max(areas[1], 1e-30)
        bnd = _boundary_vertices(np.asarray(_quads_to_tris(quads)))
        offp = 0.0
        for i in bnd:
            offp = max(offp, min(abs(float(Vc[i] @ n) - c) for n, c in planes))
        _W, _wf, ncopy = conjugate_tile_checked(
            Vc, quads, planes, CONJUGATE_SURFACES[key], depth=2)
        # The copy count is not a soft quality measure -- it is the ORDER
        # of the transform set Brakke's own word produces, checked
        # against Evolver 2.70 running his datafile.  Anything else means
        # the letter-to-arc mapping has drifted, so it is an equality.
        want = _CONJ_CELL_COPIES[key]
        # Gated against EVOLVER, not against ourselves.  Brakke's own
        # program was run on each datafile and its patch area recorded in
        # the spec; agreement to 1% is what says the contour and the six
        # constraint normals were transcribed correctly.  This is the
        # check that would have caught building all three hybrids from
        # one contour (0.9338 and 1.4064 against 0.6623 and 0.5893).
        # T-Wp has no Brakke datafile, so no Evolver patch area to pin
        # against here; its own gate below pins the alpha = 45 member
        # against an Evolver run of IWP.fe instead.
        ev = CONJUGATE_SURFACES[key].get('evolver_area')
        aerr = 0.0 if ev is None else abs(areas[1] - ev) / ev
        good = (drift < 0.01 and offp < 1e-9 and ncopy == want
                and aerr < 0.01 and areas[1] > 1e-6)
        ok &= good
        print("plateau: conjugate %-6s area %.6f (Evolver %s, %.2f%%), "
              "drift %.3f%%, on-plane %.0e, %d copies (Evolver %d) %s"
              % (key, areas[1],
                 '--' if ev is None else '%.6f' % ev,
                 100.0 * aerr, 100.0 * drift, offp,
                 ncopy, want, 'OK' if good else 'FAIL'))

    # The T-Wp family, both crystallographic members -- the lesson from
    # Weber-Wolf is that one member agreeing proves little.  Targets are
    # DERIVED, not recorded from the mesh: a cell of N hexagonal pieces
    # with corner order k folds to chi = (N/k + N) - 3N + N, so 16
    # pieces at k = 4 give -12 (I-WP, genus 4 per primitive bcc cell,
    # doubled in the conventional cell) and 12 pieces at k = 3 give -8
    # (T-Wp, genus 5, matching Karcher's degree-4 Gauss map).  The
    # alpha = 45 member is additionally pinned against Surface Evolver
    # 2.70 running Brakke's IWP.fe: the fundamental hexagon's area is
    # sqrt(3)/2 in cell units with l = 0.5770486 the measured lid-arc
    # length, i.e. 2.6006 in contour units; and the folded lattice must
    # be CUBIC, |a| = |c| = 2/l = 3.4661.
    for _alpha, _chi_want, _ncopy in ((60.0, -8, 12), (45.0, -12, 16)):
        twp_params(_alpha, 1.0)
        Vt, qt, pt = conjugate_patch('TWP', m=96, rings=16, iters=250)
        Wt, wt, nt = conjugate_tile(Vt, qt, pt, CONJUGATE_SURFACES['TWP'],
                                    depth=2, tol=1e-5)
        dup, over, comps = _orbit_defects(Wt, wt)
        chi, opn, ovr, lat = conjugate_lattice_fold(Wt, wt, pt)
        good = (nt == _ncopy and dup == 0 and over == 0 and comps == 1
                and chi == _chi_want and opn == 0 and ovr == 0)
        if _alpha == 45.0:
            at = mesh_area(Vt, np.asarray(_quads_to_tris(qt)))
            aerr = abs(at - 2.6006) / 2.6006
            cub = abs(float(lat[2]) / float(lat[0]) - 1.0)
            good = good and aerr < 0.01 and cub < 0.05
            print("plateau: TWP alpha=45 area %.4f (IWP.fe 2.6006, "
                  "%.2f%%), cell aspect off cubic %.2f%%"
                  % (at, 100.0 * aerr, 100.0 * cub))
        ok &= good
        print("plateau: TWP alpha=%2.0f %d copies, dup %d over %d "
              "comps %d, folded chi %s (target %d, open %s over %s) %s"
              % (_alpha, nt, dup, over, comps, chi, _chi_want, opn, ovr,
                 'OK' if good else 'FAIL'))
    twp_params(60.0, 1.0)      # restore the shipped default member

    # The ring rows assembled by Brakke's own generator matrices and
    # words.  The copy counts are HIS -- 8 for I-8's `bac`, 8 for I-9's
    # `abc`, 24 for R-III's `fdfedfe` -- so they are gated as
    # equalities, and the gate is the usual one besides: no duplicate
    # faces, no over-shared edges, one component.
    for key, want, word in (('I8', 8, 'bac'), ('I9', 8, 'abc'),
                            ('R3', 24, 'fdfedfe')):
        Vr, Qr, _a = ring_surface(key, m=96, rows=16)
        got = ring_cell_assemble(key, Vr, Qr)
        good = got is not None and got[2] == want and got[3] == word
        if got is None:
            print("plateau: ring cell %-3s REFUSED (wanted %s, %d copies) "
                  "FAIL" % (key, word, want))
        else:
            Wc = np.asarray(got[0])
            bb = Wc.max(0) - Wc.min(0)
            print("plateau: ring cell %-3s word %-8s %2d copies (Brakke %d) "
                  "%.3f x %.3f x %.3f %s"
                  % (key, got[3], got[2], want, bb[0], bb[1], bb[2],
                     'OK' if good else 'FAIL'))
        ok &= good

    # The datafile-derived cells.  Every number here was READ from a
    # `.fe` by `fedata` rather than transcribed, so what is gated is that
    # the pipeline still reproduces the copy count the datafile's own
    # word gives, and that the result is one clean sheet.
    from .fecells import FE_CELLS
    for key in sorted(FE_CELLS):
        spec = FE_CELLS[key]
        Vf, Qf = fe_cell_patch(key, m=72, rings=12, iters=200)
        # Flatness FIRST, and at runtime rather than at bake time.  The
        # shipped cell re-spans its recorded boundary, so a cell can be
        # solved correctly and still come back a flat plate if what was
        # recorded was the contour the solve started from instead of the
        # one it ended on.  Schwarz P, Schwarz D, Neovius, I-WP and C(D)
        # all shipped exactly that way, assembling into clean faceted
        # stars that every other check here was happy with.
        _u, _sv, _vt = np.linalg.svd(np.asarray(Vf) - np.asarray(Vf).mean(0),
                                     full_matrices=False)
        flat = float(_sv[2] / max(_sv[0], 1e-30))
        if flat < 0.02:
            print("plateau: fe cell %-14s FLAT (%.4f) -- the recorded "
                  "boundary spans a plate  FAIL" % (key, flat))
            ok = False
        got = fe_cell_assemble(key, Vf, Qf)
        want = spec['copies']
        good = got is not None and got[2] == want
        if got is None:
            print("plateau: fe cell %-14s %-10r REFUSED (wanted %d) FAIL"
                  % (key, spec['word'], want))
        else:
            bb = np.asarray(got[0]).max(0) - np.asarray(got[0]).min(0)
            print("plateau: fe cell %-14s %-10r %3d copies (file %d) "
                  "%.2f x %.2f x %.2f %s"
                  % (key, spec['word'], got[2], want, bb[0], bb[1], bb[2],
                     'OK' if good else 'FAIL'))
        ok &= good

    # Known-cubic, known-periodic cells MUST tile -- as a COUNT, not an
    # exception.  `tile_periodic` refuses politely (it returns the
    # single cell unchanged), which is the correct behaviour for a
    # mesh that cannot tile and exactly the failure mode that hid a
    # real defect for four rounds of review: 23 of the shipped cells
    # silently would not tile, Schwarz D -- the textbook cubic TPMS --
    # among them.  A (2,2,1) block must therefore come back with
    # roughly four cells' worth of vertices (shared walls make it a
    # touch less), one component, no duplicated faces, no over-shared
    # edges.  (Lord-Mackay P3a is deliberately NOT on this list: its
    # neighbouring cells meet along curves that the two sides sample as
    # images of DIFFERENT fundamental arcs, so no weld tolerance can
    # join them vertex-to-vertex -- the open remainder of this defect,
    # tracked in the backlog.)  C(D) used to be listed here as the
    # off-axis case, laid on its face-centred basis -- but its "block"
    # was four cells meeting only at their corners, which passed only
    # because components were counted through shared vertices.  The
    # tiling gates now count through shared edges (`_orbit_defects`,
    # strict) and refuse it; C(D) is definition data, not a menu row,
    # and its tiling is open in the backlog.
    for key in ('SCHWARZ_D', 'DISPHENOID_FAMILY_B_GENUS_67',
                'STARFISH_2_1_GENUS_31'):
        try:
            V1 = np.asarray(fe_cell_build(key, (1, 1, 1), 12, 1.0, 0.0)[0])
            V2, q2 = fe_cell_build(key, (2, 2, 1), 12, 1.0, 0.0)[:2]
            V2 = np.asarray(V2)
        except KeyError:
            print("plateau: tile %-24s MISSING from FE_CELLS FAIL" % key)
            ok = False
            continue
        grew = len(V2) > 2.5 * len(V1)
        dup, over, comps = _orbit_defects(V2, q2, strict=True)
        good = grew and dup == 0 and over == 0 and comps == 1
        print("plateau: tile %-24s %6d -> %6d verts (x%.2f) "
              "dup %d over %d comps %d %s"
              % (key, len(V1), len(V2), len(V2) / max(len(V1), 1),
                 dup, over, comps, 'OK' if good else 'FAIL'))
        ok &= good

    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("plateau self-test failed")
