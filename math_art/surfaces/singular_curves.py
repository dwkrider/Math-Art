# Real singular CURVES of implicit algebraic surfaces F(x, y, z) = 0.
#
# Part of the Math Art surfaces engine (`math_art/surfaces/`).  Python +
# numpy only -- no `bpy` -- so it imports and self-tests headlessly.
#
# Many surfaces in the classical galleries are singular along whole
# curves: two sheets crossing along a line (a double curve), sheets
# tangent along it, a cuspidal edge, or a "naked" curve with no sheet
# through it at all, like the handle of the Whitney umbrella.  A
# level-set mesher cannot draw the naked kind -- F does not change sign
# across it -- and leaves the others ragged.  `singular_points` finds
# isolated singularities by homotopy continuation; this module finds the
# one-dimensional part of the singular set and traces its real branches,
# in the manner of numerical algebraic geometry (Bertini, Bertini_real):
#
#   1. SLICE.  The singular set is V(F, F_x, F_y, F_z).  A real plane
#      w . x = c meets each of its curves in finitely many points.  In
#      the plane's own coordinates (u, v), two random combinations of
#      the gradient, r_1 . grad F = r_2 . grad F = 0, form a square
#      system of degree (d-1, d-1); a total-degree homotopy with the
#      gamma trick reaches all its (d-1)^2 solutions, and those where F
#      and the whole gradient vanish are the plane's points of the
#      singular curves.  Curves along which the singular set is
#      non-reduced (rank-1 Hessian: tangent sheets, cuspidal edges) give
#      singular endpoints, which the Cauchy endgame in
#      `singular_points.endgame` converges to.  A sweep of parallel
#      slices across the region supplies a real point on every real
#      branch that spans more than one slice spacing.
#
#   2. TRACE.  From each real slice point the branch is followed both
#      ways by a predictor-corrector in real arithmetic: step along the
#      tangent, then Gauss-Newton on [F; grad F] = 0 restricted to the
#      plane normal to the step.  The overdetermined corrector converges
#      on non-reduced branches too (linearly), where a square system's
#      Jacobian would be singular.  A trace ends where it leaves the
#      region, closes on itself, or the branch ends (a real curve may
#      stop where two complex-conjugate branches meet).  Slice points
#      already passed by a trace are not traced again.
#
#   3. CLASSIFY.  Along each traced branch, F is sampled on small
#      circles normal to the curve: where it keeps one sign the curve is
#      NAKED -- part of the real surface with no sheet through it, which
#      only an explicit curve can show -- and elsewhere sheets of the
#      surface meet along it.
#
# Completeness: slices are swept along three orthogonal directions, so
# every real branch is found unless it is shorter than one slice spacing
# along all three -- a closed loop of the singular set smaller than
# about a twentieth of the region.
#
# References:
# - D. J. Bates, J. D. Hauenstein, A. J. Sommese and C. W. Wampler,
#   "Numerically Solving Polynomial Systems with Bertini", SIAM,
#   Software, Environments, and Tools SE25 (2013) -- witness points from
#   linear slices and randomized square subsystems (Ch. 8, 10), the
#   Cauchy endgame (Ch. 3).
# - A. J. Sommese, J. Verschelde and C. W. Wampler, "Numerical
#   decomposition of the solution sets of polynomial systems into
#   irreducible components", SIAM J. Numer. Anal. 38(6) (2001)
#   2022-2046.
# - A. P. Morgan, A. J. Sommese and C. W. Wampler, "Computing singular
#   solutions to nonlinear analytic systems", Numer. Math. 58 (1991)
#   669-684 -- the Cauchy endgame.
# - D. A. Brake, D. J. Bates, W. Hao, J. D. Hauenstein, A. J. Sommese
#   and C. W. Wampler, "Algorithm 976: Bertini_real: numerical
#   decomposition of real algebraic curves and surfaces", ACM Trans.
#   Math. Softw. 44(1) (2017) -- real curves from slices and tracking.
# - E. L. Allgower and K. Georg, "Introduction to Numerical
#   Continuation Methods", SIAM Classics in Applied Mathematics 45
#   (2003) -- predictor-corrector curve following.

import numpy as np

try:
    from . import singular_points as _sp
except ImportError:
    import singular_points as _sp


def _plane_basis(w):
    w = np.asarray(w, float)
    w = w / np.linalg.norm(w)
    a = np.cross(w, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 0.3:
        a = np.cross(w, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(w, a)
    return w, a, b


def _ref_scale(field, degree, R):
    """A magnitude of F over the region, against which zero is judged."""
    k = np.arange(64) + 0.5
    th = np.arccos(1 - 2 * k / 64)
    ph = np.pi * (1 + 5 ** 0.5) * k
    D = np.stack([np.cos(ph) * np.sin(th), np.sin(ph) * np.sin(th),
                  np.cos(th)], axis=1)
    with np.errstate(all='ignore'):
        v = np.abs(_sp._eval(field, *(R * D).T.astype(complex)))
    v = v[np.isfinite(v)]
    return max(float(v.max()) if len(v) else 1.0, 1e-300)


def _on_sing(field, degree, X, ref, ell, f_tol=1e-11, g_tol=1e-8):
    F, G, _H, _s = _sp.taylor2(field, np.asarray(X, complex).reshape(-1, 3),
                               degree)
    return ((np.abs(F) <= f_tol * ref)
            & (np.linalg.norm(G, axis=1) * ell <= g_tol * ref))


def slice_points(field, degree, planes, ref, ell, seed=0):
    """Real points of the singular curves in each plane w . x = c, for
    a list of (w, c) planes.  Returns a list of (K,3) arrays.

    All planes are solved in ONE homotopy: each path carries its plane
    as two extra state coordinates (the offset c and the plane's index)
    whose equations are identically zero with an identity Jacobian, so
    the tracker holds them fixed while it moves (u, v).  Batching the
    slices this way, rather than solving them one after another, keeps
    the per-call overhead of the endgame's many short arcs from
    dominating."""
    e = int(degree) - 1
    if e < 1 or not planes:
        return [np.zeros((0, 3)) for _ in planes]
    frames = [_plane_basis(w) for w, _c in planes]
    Wn = np.array([f[0] for f in frames])
    Aa = np.array([f[1] for f in frames])
    Bb = np.array([f[2] for f in frames])
    rng = np.random.default_rng(seed)
    Rm = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    gamma = np.exp(1j * rng.uniform(0, 2 * np.pi))

    def to3(X):
        k = np.rint(X[:, 3].real).astype(int)
        c = X[:, 2].real
        return (c[:, None] * Wn[k] + X[:, :1] * Aa[k] + X[:, 1:2] * Bb[k],
                k)

    def target(X):
        X3, k = to3(X)
        _F, G, H, _s = _sp.taylor2(field, X3, degree)
        AB = np.stack([Aa[k], Bb[k]], axis=2)           # (P,3,2)
        val = np.zeros((len(X), 4), complex)
        val[:, :2] = G @ Rm.T
        J = np.zeros((len(X), 4, 4), complex)
        J[:, :2, :2] = Rm[None, :, :] @ H @ AB
        J[:, 2, 2] = J[:, 3, 3] = 1.0
        return val, J

    def start(X):
        val = np.zeros((len(X), 4), complex)
        val[:, :2] = X[:, :2] ** e - 1.0
        J = np.zeros((len(X), 4, 4), complex)
        J[:, 0, 0] = e * X[:, 0] ** (e - 1)
        J[:, 1, 1] = e * X[:, 1] ** (e - 1)
        J[:, 2, 2] = J[:, 3, 3] = 1.0
        return val, J

    r = _sp._ring(e)
    UV0 = np.stack(np.meshgrid(r, r, indexing='ij'), axis=-1).reshape(-1, 2)
    X0 = np.concatenate([
        np.column_stack([UV0, np.full(len(UV0), c), np.full(len(UV0), k)])
        for k, (_w, c) in enumerate(planes)]).astype(complex)
    X, st = _sp._track_with_endgame(target, start, X0, gamma)
    out = [np.zeros((0, 3)) for _ in planes]
    ok = (st == 'ok') & np.all(np.isfinite(X), axis=1)
    if not np.any(ok):
        return out
    X3, k = to3(X[ok])
    real = np.abs(X3.imag).max(axis=1) <= 1e-5 * (1 + np.abs(X3).max(axis=1))
    X3, k = X3[real].real, k[real]
    for j in np.unique(k):
        P = np.array([_project(field, degree, x, Wn[j], ref, ell)[0]
                      for x in X3[k == j]])
        P = P[_on_sing(field, degree, P, ref, ell)]
        if len(P):
            out[j] = P[_sp._dedupe(P, 1e-6)]
    return out


def _project(field, degree, x0, n, ref, ell, iters=60):
    """Gauss-Newton onto F = grad F = 0 within the plane through x0
    normal to n.  Returns (point, converged)."""
    n = np.asarray(n, float)
    _w, a, b = _plane_basis(n)
    B = np.stack([a, b], axis=1)                        # (3,2)
    x = np.array(x0, float)
    for _ in range(iters):
        F, G, H, _s = _sp.taylor2(field, x[None, :].astype(complex), degree)
        r = np.concatenate([[F[0].real / ref], G[0].real * ell / ref])
        J = np.concatenate([G[0].real[None, :] / ref,
                            H[0].real * ell / ref], axis=0) @ B
        dy = np.linalg.lstsq(J, -r, rcond=1e-12)[0]
        if not np.all(np.isfinite(dy)):
            return x, False
        x = x + B @ dy
        if np.linalg.norm(dy) <= 1e-13 * (1 + np.linalg.norm(x)):
            break
    return x, bool(_on_sing(field, degree, x, ref, ell)[0])


def _tangent(field, degree, x, hint, step, ref, ell):
    """Unit tangent of the singular curve at x, oriented along `hint`.

    Where the Hessian has rank 2 the curve leaves along its one null
    direction.  Where it has rank 1 (tangent sheets, cuspidal edges)
    the null space is a plane and second-order data cannot say which
    of its directions the curve takes, so a fan of directions in that
    plane is probed: a short step along each, projected back onto the
    singular set, and the direction the projection actually follows
    wins."""
    _F, G, H, _s = _sp.taylor2(field, x[None, :].astype(complex), degree)
    M = np.concatenate([G[0].real[None, :], H[0].real], axis=0)
    _u, s, vt = np.linalg.svd(M)
    big = max(s[0], 1e-300)
    null = vt[s <= 1e-6 * big]
    if len(null) == 0:
        null = vt[-1:]
    hint = np.asarray(hint, float)
    if len(null) == 1:
        t = null[0]
    else:
        best, t = -1.0, null[0]
        B = null[:2]
        for ang in np.linspace(0, np.pi, 36, endpoint=False):
            c = np.cos(ang) * B[0] + np.sin(ang) * B[1]
            y, ok = _project(field, degree, x + 0.5 * step * c, c, ref, ell)
            d = y - x
            dn = np.linalg.norm(d)
            if ok and dn > 0.15 * step:
                al = abs(d @ c) / dn
                if al > best:
                    best, t = al, d / dn
    t = t / np.linalg.norm(t)
    return t if t @ hint >= 0 else -t


def trace_branch(field, degree, x0, t0, step, inside, ref, ell,
                 max_steps=4000):
    """Follow a real singular curve from x0 in direction t0.  Returns
    (points (K,3), how it ended: 'exit', 'closed' or 'end')."""
    pts = [np.array(x0, float)]
    x = pts[0]
    t = np.asarray(t0, float) / np.linalg.norm(t0)
    h = step
    how = 'end'
    for _ in range(max_steps):
        y, ok = _project(field, degree, x + h * t, t, ref, ell)
        d = y - x
        dn = np.linalg.norm(d)
        if ok and 0.3 * h <= dn <= 2.0 * h and d @ t >= 0.85 * dn:
            t_new = d / dn
            x = y
            pts.append(y)
            t = t_new
            h = min(h * 1.5, step)
            if not inside(y):
                how = 'exit'
                break
            if len(pts) > 4 and np.linalg.norm(y - pts[0]) < 0.6 * step:
                pts.append(pts[0])
                how = 'closed'
                break
        else:
            h *= 0.5
            if h < 1e-3 * step:
                break
    return np.array(pts), how


def _seg_dist(P, A, B):
    """Distance from each point of P to the polyline segments A->B."""
    AB = B - A
    L2 = np.maximum((AB * AB).sum(axis=1), 1e-300)
    t = np.clip(((P[:, None, :] - A[None]) * AB[None]).sum(-1) / L2, 0, 1)
    C = A[None] + t[..., None] * AB[None]
    return np.linalg.norm(P[:, None, :] - C, axis=2).min(axis=1)


def naked_flags(field, degree, poly, rad):
    """For each vertex of a traced curve: True where F keeps one sign on
    a small circle normal to the curve (no sheet through it)."""
    P = np.asarray(poly, float)
    out = np.zeros(len(P), dtype=bool)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for i in range(len(P)):
        j0, j1 = max(i - 1, 0), min(i + 1, len(P) - 1)
        t = P[j1] - P[j0]
        if np.linalg.norm(t) == 0:
            continue
        _w, a, b = _plane_basis(t)
        signs = []
        for r in (rad, 0.25 * rad):
            Q = (P[i][None, :] + r * np.cos(ang)[:, None] * a[None, :]
                 + r * np.sin(ang)[:, None] * b[None, :])
            with np.errstate(all='ignore'):
                v = np.real(_sp._eval(field, *Q.T))
            signs.append(not (np.any(v > 0) and np.any(v < 0)))
        out[i] = all(signs)
    return out


def real_singular_curves(field, degree, shape, R, slices=24, seed=7,
                         pad=1.15):
    """The real singular curves of F = 0 in the region (a ball, or a box
    of half-width R), padded by `pad` so a later clip has margin.

    Returns a list of (points (K,3), naked (K,) bool) polylines."""
    deg = int(degree)
    if deg < 3:
        return []
    Rp = R * pad
    ell = R
    ref = _ref_scale(field, deg, R)
    rng = np.random.default_rng(seed)
    # three orthogonal sweep directions: a branch is missed only if it
    # is shorter than one slice spacing along every one of them
    frame = np.linalg.qr(rng.normal(size=(3, 3)))[0].T
    ext = Rp * (3 ** 0.5 if shape != 'BALL' else 1.0)
    cs = np.linspace(-ext, ext, slices + 2)[1:-1]
    spacing = cs[1] - cs[0] if len(cs) > 1 else ext
    step = spacing / 4.0

    if shape == 'BALL':
        def inside(p):
            return np.linalg.norm(p) <= Rp
    else:
        def inside(p):
            return np.abs(p).max() <= Rp

    planes = [(w, c) for w in frame for c in cs]
    seeds, hints = [], []
    for (w, _c), S in zip(planes, slice_points(field, deg, planes, ref,
                                               ell, seed=seed)):
        for p in S:
            if inside(p):
                seeds.append(p)
                hints.append(w)
    seeds = np.array(seeds).reshape(-1, 3)
    done = np.zeros(len(seeds), dtype=bool)
    curves = []
    for i in range(len(seeds)):
        if done[i]:
            continue
        x0 = seeds[i]
        t0 = _tangent(field, deg, x0, hints[i], step, ref, ell)
        fwd, how = trace_branch(field, deg, x0, t0, step, inside, ref, ell)
        if how == 'closed':
            poly = fwd
        else:
            bwd, _h = trace_branch(field, deg, x0, -t0, step, inside,
                                   ref, ell)
            poly = np.vstack([bwd[::-1], fwd[1:]])
        done[i] = True
        if len(poly) >= 2:
            left = np.nonzero(~done)[0]
            if len(left):
                d = _seg_dist(seeds[left], poly[:-1], poly[1:])
                done[left[d <= 0.3 * step]] = True
            curves.append((poly, naked_flags(field, deg, poly,
                                             0.02 * R)))
    return curves


def _selftest():
    ok = True

    def check(name, cond, info=''):
        nonlocal ok
        ok &= bool(cond)
        print("singular_curves: %-50s %s %s"
              % (name, 'OK' if cond else 'FAIL', info))

    # Whitney umbrella x^2 - y^2 z: singular along the whole z-axis,
    # naked for z < 0 (the handle) and a crossing of two sheets for z > 0
    whit = lambda x, y, z: x * x - y * y * z
    C = real_singular_curves(whit, 3, 'BOX', 1.0, slices=8)
    P = np.vstack([c[0] for c in C]) if C else np.zeros((0, 3))
    N = np.concatenate([c[1] for c in C]) if C else np.zeros(0, bool)
    check("Whitney: one traced branch", len(C) == 1, str(len(C)))
    check("Whitney: it is the z-axis",
          len(P) and np.abs(P[:, :2]).max() < 1e-6,
          "%.1e" % (np.abs(P[:, :2]).max() if len(P) else -1))
    check("Whitney: spans the box",
          len(P) and P[:, 2].min() < -0.99 and P[:, 2].max() > 0.99)
    lo, hi = P[:, 2] < -0.1, P[:, 2] > 0.1
    check("Whitney: naked below, crossing above",
          N[lo].all() and not N[hi].any())

    # (x^2 + y^2 - 1/4)^2 - z^2 = 0: two sheets crossing along the
    # circle r = 1/2, z = 0 -- a closed branch, which must close
    circ = lambda x, y, z: (x * x + y * y - 0.25) ** 2 - z * z
    C = real_singular_curves(circ, 4, 'BALL', 1.0, slices=8)
    check("circle: one closed branch", len(C) == 1
          and np.linalg.norm(C[0][0][0] - C[0][0][-1]) < 1e-9,
          str(len(C)))
    if C:
        rr = np.hypot(C[0][0][:, 0], C[0][0][:, 1])
        check("circle: radius 0.5 in z = 0",
              np.abs(rr - 0.5).max() < 1e-6
              and np.abs(C[0][0][:, 2]).max() < 1e-6)

    # Geisha's singular z-axis has a rank-1 Hessian: non-reduced
    geisha = lambda x, y, z: (x * x * y * z + x * x * z * z
                              - y ** 3 * z - y ** 3)
    C = real_singular_curves(geisha, 4, 'BOX', 1.2, slices=8)
    zax = [c for c in C if np.abs(c[0][:, :2]).max() < 1e-4]
    check("Geisha: the non-reduced z-axis is traced", len(zax) >= 1,
          "%d branches" % len(C))
    if not ok:
        raise AssertionError("singular_curves self-test failed")
    print("RESULT: OK")
