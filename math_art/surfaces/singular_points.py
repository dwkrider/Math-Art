# Singular points, connected-piece witnesses and singularity-aware mesh
# operations for implicit algebraic surfaces F(x, y, z) = 0.
#
# Part of the Math Art surfaces engine (`math_art/surfaces/`).  Python +
# numpy only -- no `bpy` -- so it imports and self-tests headlessly.
#
# WHAT IT COMPUTES
#
#   1. Every singular point of the real surface: the real solutions of
#      F = dF/dx = dF/dy = dF/dz = 0.  They are found by homotopy
#      continuation on the gradient system grad F = 0 alone -- square,
#      three equations of degree d-1 -- from the total-degree start
#      system x_i^(d-1) = 1 with the "gamma trick", then filtered to the
#      real endpoints that lie on F = 0.  An ordinary node is a
#      NONSINGULAR solution of grad F = 0 (its Hessian is invertible),
#      so its path is well conditioned all the way in; that is what
#      makes the count of nodes reliable where a grid search is not.
#      Each point is then typed by its Hessian: rank 3 indefinite is a
#      node (a cone), rank 3 definite an isolated real point, rank 2 a
#      cusp-type point, and a point that lies on a whole curve of
#      singularities is reported as such instead of being counted.
#
#   2. A point on every connected piece of the surface inside a ball
#      (the critical points of the squared distance to a point y near
#      the ball's centre, the classical construction of Seidenberg used
#      in Hauenstein's real-points algorithm), solved by a linear-
#      product homotopy.  Together with the singular points this hits
#      every piece of the surface inside the ball, so a piece the
#      sampling grid stepped over can be detected instead of silently
#      missing.
#
#   3. Mesh operations that use them: clipping a mesh exactly to a
#      sphere (rim vertices solved onto F = 0 and |x| = r together, the
#      way Bertini_real decomposes its sphere-intersection curve),
#      rebuilding each node as one exact apex vertex, splitting the
#      surface into the pieces the singular points separate it into,
#      and finding real curves (umbrella handles) the mesher cannot
#      draw.
#
# DERIVATIVES WITHOUT SYMBOLIC ALGEBRA.  The presets are numpy lambdas,
# not symbolic polynomials.  Restricted to a line x + s u, a polynomial
# of degree d is a polynomial of degree d in s, so sampling it at M > d
# points of a circle |s| = h and taking an FFT returns its Taylor
# coefficients EXACTLY (up to rounding -- there is no truncation and no
# aliasing).  Six directions give F, the gradient and the full Hessian
# at any complex point.  The same probe at two radii tells a polynomial
# from a non-polynomial field (whose apparent degree grows with the
# radius), which is how unsupported presets are recognised.
#
# References:
# - D. J. Bates, J. D. Hauenstein, A. J. Sommese and C. W. Wampler,
#   "Numerically Solving Polynomial Systems with Bertini", SIAM,
#   Software, Environments, and Tools SE25 (2013) -- total-degree and
#   linear-product homotopies (Ch. 2, 5), the gamma trick, path
#   tracking, real solutions and a point on each connected component
#   (Ch. 14).
# - A. J. Sommese and C. W. Wampler, "The Numerical Solution of Systems
#   of Polynomials Arising in Engineering and Science", World
#   Scientific (2005).
# - A. Seidenberg, "A new decision method for elementary algebra",
#   Ann. of Math. (2) 60 (1954) 365-374 -- critical points of the
#   distance function meet every connected component.
# - J. D. Hauenstein, "Numerically computing real points on algebraic
#   sets", Acta Appl. Math. 125 (2013) 105-119.
# - G. M. Besana, S. Di Rocco, J. D. Hauenstein, A. J. Sommese and
#   C. W. Wampler, "Cell decomposition of almost smooth real algebraic
#   surfaces", Numer. Algorithms 63 (2013) 645-678.
# - D. A. Brake, D. J. Bates, W. Hao, J. D. Hauenstein, A. J. Sommese
#   and C. W. Wampler, "Algorithm 976: Bertini_real: numerical
#   decomposition of real algebraic curves and surfaces", ACM Trans.
#   Math. Softw. 44(1) (2017) -- the sphere-intersection curve, and the
#   observation that thickening a mesh misbehaves at its singularities.

import numpy as np


# ----------------------------------------------------------------------
# exact low-order Taylor data of a polynomial field
# ----------------------------------------------------------------------

# probe directions: the three axes give the gradient and the Hessian
# diagonal, the three face diagonals give the off-diagonal entries
_DIRS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                  [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=float)
_PAIRS = ((0, 1), (0, 2), (1, 2))


def _ring(m):
    return np.exp(2j * np.pi * np.arange(m) / m)


def _eval(field, X, Y, Z):
    """Evaluate on arrays of any shape (some fields assume flat input)."""
    shp = np.shape(X)
    v = field(np.ravel(X), np.ravel(Y), np.ravel(Z))
    v = np.asarray(v)
    if v.ndim == 0:
        v = np.full(int(np.prod(shp)), complex(v))
    return v.reshape(shp)


def poly_degree(field, max_degree=40):
    """Total degree of a polynomial field, or None if it is not one.

    The restriction to a generic complex line is sampled on two circles.
    For a polynomial both give the same top coefficient index; any
    transcendental or non-analytic field fails one of the checks."""
    rng = np.random.default_rng(271828)
    p = rng.normal(size=3) + 1j * rng.normal(size=3)
    u = rng.normal(size=3) + 1j * rng.normal(size=3)
    u /= np.linalg.norm(u)
    m = 128
    degs = []
    try:
        with np.errstate(all='ignore'):
            for rad in (1.5, 6.0):
                s = rad * _ring(m)
                P = p[:, None] + u[:, None] * s[None, :]
                v = _eval(field, P[0], P[1], P[2]).astype(complex)
                if not np.all(np.isfinite(v)):
                    return None
                c = np.abs(np.fft.fft(v) / m)
                top = c.max()
                if top == 0.0:
                    return None
                nz = np.nonzero(c > 1e-11 * top)[0]
                degs.append(int(nz.max()))
    except Exception:
        return None
    if degs[0] != degs[1] or degs[0] >= m // 2 or degs[0] > max_degree:
        return None
    return degs[0] if degs[0] >= 1 else None


def taylor2(field, X, degree):
    """F, gradient and Hessian of a polynomial field of the given degree
    at complex points X (P, 3).  Also returns a magnitude scale of F
    around each point, against which "F = 0" is judged."""
    X = np.asarray(X, dtype=complex)
    m = max(int(degree) + 1, 3)
    h = 0.5 * (1.0 + np.abs(X).max(axis=1))                   # (P,)
    w = _ring(m)
    pts = (X[:, None, None, :]
           + (h[:, None, None, None] * w[None, None, :, None])
           * _DIRS[None, :, None, :])                         # (P,6,m,3)
    with np.errstate(all='ignore'):
        v = _eval(field, pts[..., 0], pts[..., 1], pts[..., 2])
    v = v.astype(complex)
    c = np.fft.fft(v, axis=-1) / m                            # a_k h^k
    F = c[:, :, 0].mean(axis=1)
    d1 = c[:, :, 1] / h[:, None]
    d2 = 2.0 * c[:, :, 2] / (h[:, None] ** 2)
    G = d1[:, :3]
    H = np.empty((len(X), 3, 3), dtype=complex)
    for i in range(3):
        H[:, i, i] = d2[:, i]
    for k, (i, j) in enumerate(_PAIRS):
        hij = 0.5 * (d2[:, 3 + k] - d2[:, i] - d2[:, j])
        H[:, i, j] = hij
        H[:, j, i] = hij
    scale = np.abs(v[:, 0, :]).max(axis=1)
    return F, G, H, scale


# ----------------------------------------------------------------------
# homotopy path tracking
# ----------------------------------------------------------------------

def _solve(A, b):
    """Batched A x = b that survives singular members (they get NaN)."""
    try:
        return np.linalg.solve(A, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        out = np.full(b.shape, np.nan + 0j)
        for i in range(len(A)):
            try:
                out[i] = np.linalg.solve(A[i], b[i])
            except np.linalg.LinAlgError:
                pass
        return out


def track(target, start, X0, gamma, max_steps=4000, tol=1e-10,
          diverge=1e7, t0=1.0, t_end=0.0):
    """Track H(x, t) = (1 - t) G(x) + gamma t S(x) from t = t0 to t_end.

    `target(X)` and `start(X)` return (value (P,n), Jacobian (P,n,n)).
    Adaptive RK4 predictor and Newton corrector, all paths at once with
    their own step sizes.  Returns (endpoints (P,n), status (P,)) where
    status is 'ok', 'infinite' or 'failed'; endpoints of singular
    solutions come back as the best approximation reached (see
    `endgame` for converging those properly)."""
    X = np.array(X0, dtype=complex)
    P = len(X)
    t = np.full(P, float(t0))
    dt = np.full(P, 0.02)
    status = np.array(['run'] * P, dtype=object)
    streak = np.zeros(P, dtype=int)

    def H_and_J(Xs, ts):
        G, JG = target(Xs)
        S, JS = start(Xs)
        a = (1.0 - ts)[:, None]
        b = (gamma * ts)[:, None]
        Hv = a * G + b * S
        J = a[:, :, None] * JG + b[:, :, None] * JS
        Ht = -G + gamma * S
        return Hv, J, Ht

    def velocity(Xs, ts):
        _Hv, J, Ht = H_and_J(Xs, ts)
        return -_solve(J, Ht)                    # dx/dt

    for _ in range(max_steps):
        act = np.nonzero(status == 'run')[0]
        if len(act) == 0:
            break
        x0 = X[act]
        t0 = t[act]
        h = np.minimum(dt[act], t0 - t_end)      # never step past t_end
        # RK4 in t (steps are negative: t decreases)
        k1 = velocity(x0, t0)
        k2 = velocity(x0 - 0.5 * h[:, None] * k1, t0 - 0.5 * h)
        k3 = velocity(x0 - 0.5 * h[:, None] * k2, t0 - 0.5 * h)
        k4 = velocity(x0 - h[:, None] * k3, t0 - h)
        x1 = x0 - (h[:, None] / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        t1 = t0 - h
        # Newton corrector, three iterations at most
        good = np.all(np.isfinite(x1), axis=1)
        conv = np.zeros(len(act), dtype=bool)
        for it in range(3):
            Hv, J, _Ht = H_and_J(x1, t1)
            dx = _solve(J, -Hv)
            ok = np.all(np.isfinite(dx), axis=1)
            good &= ok
            dx = np.where(ok[:, None], dx, 0.0)
            x1 = x1 + dx
            nx = np.linalg.norm(dx, axis=1)
            scale = 1.0 + np.linalg.norm(x1, axis=1)
            if it == 0:
                first = nx / scale
            conv |= (nx <= tol * 1e2 * scale)
        accept = good & conv & (first < 0.1)
        # update accepted paths
        ia = act[accept]
        X[ia] = x1[accept]
        t[ia] = t1[accept]
        streak[ia] += 1
        grow = ia[streak[ia] >= 3]
        dt[grow] = np.minimum(dt[grow] * 2.0, 0.1)
        streak[grow] = 0
        # shrink rejected ones
        ir = act[~accept]
        dt[ir] *= 0.5
        streak[ir] = 0
        # bookkeeping
        big = np.linalg.norm(X[act], axis=1) > diverge
        status[act[big]] = 'infinite'
        fin = act[(t[act] <= t_end + 1e-15) & ~big]
        status[fin] = 'ok'
        tiny = act[(dt[act] < 1e-13) & (status[act] == 'run')]
        status[tiny] = 'failed'
    status[status == 'run'] = 'failed'
    return X, status


def _newton(target, X, iters=6):
    for _ in range(iters):
        G, JG = target(X)
        dx = _solve(JG, -G)
        ok = np.all(np.isfinite(dx), axis=1)
        X = X + np.where(ok[:, None], dx, 0.0)
    return X


def homotopy(target, start, gamma):
    """H(x, t) = (1 - t) G(x) + gamma t S(x) for complex t, as a function
    returning (H, dH/dx, dH/dt) -- what `follow` and `endgame` take."""
    def HJ(X, t):
        G, JG = target(X)
        S, JS = start(X)
        a = (1.0 - t)[:, None]
        b = (gamma * t)[:, None]
        return (a * G + b * S, a[:, :, None] * JG + b[:, :, None] * JS,
                -G + gamma * S)
    return HJ


def follow(HJ, X0, tfun, dtfun, tol=1e-10, max_steps=3000, h0=0.05,
           hmax=0.25):
    """Carry every solution of H(x, t(s)) = 0 from s = 0 to s = 1 along
    one complex route t(s) shared by all paths (`dtfun` is dt/ds).  The
    same adaptive RK4 + Newton scheme as `track`, parametrised by s so
    the route may leave the real t axis.  Returns (X at s = 1, ok)."""
    X = np.array(X0, dtype=complex)
    P = len(X)
    s = np.zeros(P)
    h = np.full(P, float(h0))
    run = np.ones(P, dtype=bool)
    ok = np.zeros(P, dtype=bool)
    streak = np.zeros(P, dtype=int)

    def vel(Xs, ss):
        _H, J, Ht = HJ(Xs, tfun(ss))
        return -_solve(J, Ht * dtfun(ss)[:, None])

    for _ in range(max_steps):
        act = np.nonzero(run)[0]
        if len(act) == 0:
            break
        x0, s0 = X[act], s[act]
        hh = np.minimum(h[act], 1.0 - s0)
        k1 = vel(x0, s0)
        k2 = vel(x0 + 0.5 * hh[:, None] * k1, s0 + 0.5 * hh)
        k3 = vel(x0 + 0.5 * hh[:, None] * k2, s0 + 0.5 * hh)
        k4 = vel(x0 + hh[:, None] * k3, s0 + hh)
        x1 = x0 + (hh[:, None] / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        s1 = s0 + hh
        good = np.all(np.isfinite(x1), axis=1)
        conv = np.zeros(len(act), dtype=bool)
        first = np.zeros(len(act))
        t1 = tfun(s1)
        for it in range(3):
            Hv, J, _Ht = HJ(x1, t1)
            dx = _solve(J, -Hv)
            fin = np.all(np.isfinite(dx), axis=1)
            good &= fin
            dx = np.where(fin[:, None], dx, 0.0)
            x1 = x1 + dx
            nx = np.linalg.norm(dx, axis=1)
            sc = 1.0 + np.linalg.norm(x1, axis=1)
            if it == 0:
                first = nx / sc
            conv |= nx <= tol * 1e2 * sc
        accept = good & conv & (first < 0.1)
        ia = act[accept]
        X[ia] = x1[accept]
        s[ia] = s1[accept]
        streak[ia] += 1
        grow = ia[streak[ia] >= 3]
        h[grow] = np.minimum(h[grow] * 2.0, hmax)
        streak[grow] = 0
        ir = act[~accept]
        h[ir] *= 0.5
        streak[ir] = 0
        done = ia[s[ia] >= 1.0 - 1e-14]
        ok[done] = True
        run[done] = False
        run[act[h[act] < 1e-12]] = False
    return X, ok


def endgame(HJ, X, t0=0.1, samples=8, max_cycle=64, shrink=0.5,
            t_min=1e-13, tol=1e-10, diverge=1e7):
    """The Cauchy endgame (Morgan, Sommese & Wampler 1991; Bertini's
    default): finish paths whose endpoint is a SINGULAR solution, which
    a straight track to t = 0 approaches ever more slowly and never
    reaches.

    Near t = 0 such a path is a Puiseux series in t^(1/c), so circling
    t = 0 on |t| = t0 brings it back to its start only after c turns
    (c is the winding or cycle number).  Over those c turns the mean of
    equally spaced samples is the Cauchy integral of x(t) around the
    origin, which is x(0): every other term of the series averages to
    zero.  The circle stays a fixed distance from the singularity, so
    the tracking is well conditioned however singular the endpoint.
    The estimate is repeated on shrinking circles until two agree.

    X are the paths' points at real t = t0.  Returns (endpoints, status
    'ok' / 'infinite' / 'failed', cycle numbers)."""
    X = np.array(X, dtype=complex)
    P = len(X)
    est = np.full(X.shape, np.nan + 0j)
    prev = np.full(X.shape, np.nan + 0j)
    status = np.array(['run'] * P, dtype=object)
    cyc = np.zeros(P, dtype=int)
    tk = float(t0)
    step = 2.0 * np.pi / samples
    while tk >= t_min:
        act = np.nonzero(status == 'run')[0]
        if len(act) == 0:
            break
        start = X[act].copy()
        cur = start.copy()
        acc = np.zeros_like(cur)
        n = np.zeros(len(act))
        alive = np.ones(len(act), dtype=bool)
        closed = np.zeros(len(act), dtype=bool)
        c_here = np.zeros(len(act), dtype=int)
        for turn in range(max_cycle):
            for j in range(samples):
                go = np.nonzero(alive & ~closed)[0]
                if len(go) == 0:
                    break
                acc[go] += cur[go]
                n[go] += 1
                th = j * step

                def tf(s, th=th):
                    return tk * np.exp(1j * (th + s * step))

                def dtf(s, th=th):
                    return 1j * step * tk * np.exp(1j * (th + s * step))

                Y, okk = follow(HJ, cur[go], tf, dtf, tol=tol)
                cur[go] = Y
                alive[go[~okk]] = False
            go = np.nonzero(alive & ~closed)[0]
            if len(go) == 0:
                break
            back = (np.linalg.norm(cur[go] - start[go], axis=1)
                    <= 1e-6 * (1.0 + np.linalg.norm(start[go], axis=1)))
            closed[go[back]] = True
            c_here[go[back]] = turn + 1
        status[act[~alive | ~closed]] = 'failed'
        good = np.nonzero(alive & closed)[0]
        ig = act[good]
        est[ig] = acc[good] / n[good, None]
        cyc[ig] = c_here[good]
        nrm = np.linalg.norm(est[ig], axis=1)
        status[ig[nrm > diverge]] = 'infinite'
        agree = (np.linalg.norm(est[ig] - prev[ig], axis=1)
                 <= 1e3 * tol * (1.0 + nrm))
        status[ig[agree & (nrm <= diverge)]] = 'ok'
        prev[ig] = est[ig]
        # the rest move in along the real axis to the next circle
        more = ig[status[ig] == 'run']
        if len(more) == 0:
            break
        t_next = tk * shrink

        def tf(s, a=tk, b=t_next):
            return (a + s * (b - a)) + 0j * s

        def dtf(s, a=tk, b=t_next):
            return np.full(len(s), b - a, dtype=complex)

        Y, okk = follow(HJ, X[more], tf, dtf, tol=tol)
        X[more] = Y
        status[more[~okk]] = 'failed'
        tk = t_next
    status[status == 'run'] = 'failed'
    out = np.where(np.isfinite(est), est, X)
    return out, status, cyc


# ----------------------------------------------------------------------
# 1. singular points
# ----------------------------------------------------------------------

MAX_PATHS = 6000


def critical_points(field, degree, seed=1):
    """All complex solutions of grad F = 0 reached by a total-degree
    homotopy: (points (P,3), status, Hessian condition) or None when
    the path count would exceed MAX_PATHS."""
    e = int(degree) - 1
    if e < 1:
        return None
    if e ** 3 > MAX_PATHS:
        return None
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * np.pi)
    gamma = np.exp(1j * ph)
    roots = _ring(e)
    g = np.stack(np.meshgrid(roots, roots, roots, indexing='ij'),
                 axis=-1).reshape(-1, 3)

    def target(X):
        _F, G, H, _s = taylor2(field, X, degree)
        return G, H

    def start(X):
        S = X ** e - 1.0
        J = np.zeros((len(X), 3, 3), dtype=complex)
        for i in range(3):
            J[:, i, i] = e * X[:, i] ** (e - 1)
        return S, J

    return _track_with_endgame(target, start, g, gamma)


T_ENDGAME = 0.1


def _track_with_endgame(target, start, X0, gamma):
    """Track to t = 0, finishing singular endpoints by the Cauchy endgame.

    Every path is carried to t = T_ENDGAME and kept there; the ordinary
    tracker then takes them on to t = 0.  A path that stalled on the way
    (a singular endpoint: a triple point, a cusp, a point of a singular
    curve) or that arrived where the Jacobian is numerically singular is
    re-run from its kept point by `endgame`, which converges to such
    endpoints instead of crawling at them."""
    mid, st1 = track(target, start, X0, gamma, t_end=T_ENDGAME)
    pts, status = mid.copy(), st1.copy()
    go = np.nonzero(st1 == 'ok')[0]
    if len(go):
        p2, s2 = track(target, start, mid[go], gamma, t0=T_ENDGAME)
        pts[go], status[go] = p2, s2
    ok = status == 'ok'
    pts[ok] = _newton(target, pts[ok], iters=4)
    redo = (st1 == 'ok') & (status == 'failed')
    if np.any(ok):
        _G, J = target(pts[ok])
        with np.errstate(all='ignore'):
            sv = np.linalg.svd(J, compute_uv=False)
        bad = ~(sv[:, -1] > 1e-8 * np.maximum(sv[:, 0], 1e-300))
        redo[np.nonzero(ok)[0][bad]] = True
    ir = np.nonzero(redo)[0]
    if len(ir):
        e_pts, e_st, _c = endgame(homotopy(target, start, gamma), mid[ir],
                                  t0=T_ENDGAME)
        fin = e_st == 'ok'
        pts[ir[fin]] = e_pts[fin]
        status[ir[fin]] = 'ok'
        status[ir[e_st == 'infinite']] = 'infinite'
        keep = ir[e_st == 'failed']
        status[keep] = np.where(status[keep] == 'ok', 'ok', 'failed')
    return pts, status


def _stalled_near(X, status, radius):
    """Failed paths that stalled close enough to matter, as an (S,3)
    complex array of their endpoints.  A path headed for infinity --
    most of the start system's surplus solutions -- slows to a halt at a
    large norm; only one stuck near the region of interest can be hiding
    a real point there."""
    bad = (status == 'failed') & np.all(np.isfinite(X), axis=1)
    if not np.any(bad):
        return np.zeros((0, 3), complex)
    Xb = X[bad]
    n = np.linalg.norm(Xb, axis=1)
    # and only one stalled close to a REAL point: a path stuck far out in
    # complex space cannot be hiding a piece of the real surface
    im = np.abs(Xb.imag).max(axis=1)
    return Xb[(n <= 4.0 * radius) & (im <= 0.05 * (1.0 + n))]


def _dedupe(P, tol):
    keep = []
    for i, p in enumerate(P):
        if all(np.linalg.norm(p - P[j]) > tol * (1 + np.linalg.norm(p))
               for j in keep):
            keep.append(i)
    return keep


def _real_polish(field, degree, P, iters=8):
    """Gauss-Newton on the overdetermined [F; grad F] = 0 in real
    arithmetic.  Converges quadratically at a node and still pulls a
    cusp-type point (where the Jacobian drops rank) onto the singular
    set, linearly."""
    P = np.array(P, dtype=float)
    if len(P) == 0:
        return P
    live = np.ones(len(P), dtype=bool)
    F, G, H, _s = taylor2(field, P.astype(complex), degree)
    r = np.concatenate([F.real[:, None], G.real], axis=1)       # (P,4)
    for _ in range(iters):
        idx = np.nonzero(live)[0]
        if len(idx) == 0:
            break
        J = np.concatenate([G.real[:, None, :], H.real], axis=1)  # (P,4,3)
        Q = P.copy()
        for i in idx:
            dx = np.linalg.lstsq(J[i], -r[i], rcond=1e-12)[0]
            if np.all(np.isfinite(dx)):
                Q[i] += dx
        F2, G2, H2, _s = taylor2(field, Q[idx].astype(complex), degree)
        r2 = np.concatenate([F2.real[:, None], G2.real], axis=1)
        # keep a step only if it lowers the residual: at a point where
        # the whole Jacobian vanishes (a triple point) an unguarded step
        # walks AWAY from the accurate point the tracker delivered
        better = (np.linalg.norm(r2, axis=1)
                  < np.linalg.norm(r[idx], axis=1))
        ib = idx[better]
        P[ib], r[ib] = Q[ib], r2[better]
        G[ib], H[ib] = G2[better], H2[better]
        live[idx[~better]] = False
    return P


def classify(field, degree, P, rel=1e-4):
    """Type each real singular point by its Hessian.  An eigenvalue under
    `rel` of the largest counts as zero: a point polished onto a
    degenerate singularity carries position noise of order 1e-6 to 1e-5,
    which shows up in the Hessian at about that relative size."""
    out = []
    if len(P) == 0:
        return out
    P = np.asarray(P, float).reshape(-1, 3)
    _F, _G, H, sc = taylor2(field, P.astype(complex), degree)
    h = 0.5 * (1.0 + np.abs(P).max(axis=1))
    for i in range(len(P)):
        ev = np.linalg.eigvalsh(0.5 * (H[i].real + H[i].real.T))
        big = np.abs(ev).max()
        # ...and under 1e-6 of the field's own second-derivative scale:
        # at a triple point the whole Hessian is noise, and judged only
        # against its own largest eigenvalue it would look full rank
        floor = max(rel * big, 1e-6 * sc[i] / h[i] ** 2, 1e-300)
        rank = int(np.sum(np.abs(ev) > floor))
        if big == 0.0:
            rank = 0
        if rank == 3:
            out.append('isolated' if (np.all(ev > 0) or np.all(ev < 0))
                       else 'node')
        elif rank == 2:
            out.append('cusp')
        else:
            out.append('degenerate')
    return out


def _null_directions(H, rel=1e-6):
    ev, vec = np.linalg.eigh(0.5 * (H + H.T))
    big = np.abs(ev).max()
    return [vec[:, k] for k in range(3)
            if abs(ev[k]) <= rel * max(big, 1e-300)]


def _cubic_along(field, degree, p, dirs):
    """T(n, n, .) -- the s^2 coefficient (times 2) of grad F(p + s n) --
    for each unit direction n.  It vanishes along a curve of singular
    points through p, and generically nowhere else in the null space."""
    m = max(int(degree) + 1, 4)
    h = 0.5 * (1.0 + np.linalg.norm(p))
    w = _ring(m)
    D = np.asarray(dirs, float)
    X = p[None, None, :] + h * w[None, :, None] * D[:, None, :]  # (K,m,3)
    _F, G, _H, _s = taylor2(field, X.reshape(-1, 3), degree)
    G = G.reshape(len(D), m, 3)
    c = np.fft.fft(G, axis=1) / m
    return 2.0 * c[:, 2, :] / h ** 2, np.abs(c[:, 1, :]).max() / h


def _on_singular_curve(field, degree, p, H, step):
    """True if the singular set continues away from p, i.e. p is a point
    of a curve of singularities rather than an isolated one.

    A curve of singular points through p leaves along a direction n with
    H n = 0 AND T(n, n, .) = 0 (grad F vanishes to second order along
    it).  The null space is scanned for that direction -- a fixed fan of
    probes is not enough, because Gauss-Newton started even a few degrees
    off the curve falls back into p -- and the best candidate is then
    confirmed by a probe that must stay on the singular set."""
    basis = _null_directions(H)
    if not basis:
        return False
    if len(basis) == 1:
        dirs = [basis[0]]
    elif len(basis) == 2:
        a = np.linspace(0, np.pi, 720, endpoint=False)
        dirs = (np.cos(a)[:, None] * basis[0][None, :]
                + np.sin(a)[:, None] * basis[1][None, :])
    else:
        k = np.arange(1500) + 0.5
        th = np.arccos(1 - k / 1500.0)          # upper hemisphere
        ph = np.pi * (1 + 5 ** 0.5) * k
        dirs = np.stack([np.cos(ph) * np.sin(th), np.sin(ph) * np.sin(th),
                         np.cos(th)], axis=1)
    T, ref = _cubic_along(field, degree, p, dirs)
    mag = np.linalg.norm(T, axis=1)
    scale = max(mag.max(), ref, 1e-300)
    n = np.asarray(dirs[int(np.argmin(mag))], float)
    best = mag.min()
    # refine the direction inside the null space by a shrinking search:
    # T is only LINEAR in the angle error, so a grid alone leaves a
    # residual of the grid spacing
    if len(basis) >= 2:
        B = np.array(basis)
        delta = 0.05
        for _ in range(60):
            cands = []
            for v in B:
                t = v - (v @ n) * n
                if np.linalg.norm(t) > 1e-9:
                    t /= np.linalg.norm(t)
                    cands += [n + delta * t, n - delta * t]
            cands = [c / np.linalg.norm(c) for c in cands]
            Tc, _r = _cubic_along(field, degree, p, cands)
            mc = np.linalg.norm(Tc, axis=1)
            k = int(np.argmin(mc))
            if mc[k] < best:
                n, best = cands[k], mc[k]
            else:
                delta *= 0.5
            if delta < 1e-9:
                break
    if best > 1e-6 * scale:
        return _sphere_probe(field, degree, p, step)
    for sgn in (1.0, -1.0):
        q = _real_polish(field, degree, [p + sgn * step * n], iters=12)[0]
        F, G, _H, sc = taylor2(field, q[None, :].astype(complex), degree)
        res = (abs(F[0]) + np.linalg.norm(G[0]) * step) / max(sc[0], 1e-300)
        if (np.linalg.norm(q - p) > 0.3 * step
                and np.isfinite(res) and res < 1e-6):
            return True
    return _sphere_probe(field, degree, p, step)


def _sphere_probe(field, degree, p, step, starts=64, iters=80):
    """Local dimension test: does the real singular set cross a small
    sphere around p?

    A curve of singular points through p meets the sphere |x - p| = rho
    in at least two points; an isolated singular point leaves the
    sphere's intersection with the singular set empty.  Gauss-Newton on
    [F; grad F; |x - p|^2 - rho^2] from a spread of starts on the sphere
    looks for those crossings -- the real-arithmetic counterpart of the
    sphere slice Bertini_real takes around a point.  This is what
    catches curves along which the Hessian has rank 1 (two sheets
    tangent along a line, or a cuspidal edge): there the second-order
    test above sees a whole null plane and cannot pick the direction."""
    p = np.asarray(p, float)
    rho = float(step)
    k = np.arange(starts) + 0.5
    th = np.arccos(1 - 2 * k / starts)
    ph = np.pi * (1 + 5 ** 0.5) * k
    D = np.stack([np.cos(ph) * np.sin(th), np.sin(ph) * np.sin(th),
                  np.cos(th)], axis=1)
    X = p[None, :] + rho * D
    _F0, _G0, _H0, sc = taylor2(field, p[None, :].astype(complex), degree)
    ref = max(float(sc[0]), 1e-300)
    for _ in range(iters):
        F, G, H, _s = taylor2(field, X.astype(complex), degree)
        d = X - p[None, :]
        r = np.concatenate([F.real[:, None] / ref, G.real * rho / ref,
                            ((d * d).sum(axis=1) - rho * rho)[:, None]
                            / (rho * rho)], axis=1)            # (S,5)
        J = np.concatenate([G.real[:, None, :] / ref,
                            H.real * rho / ref,
                            2.0 * d[:, None, :] / (rho * rho)], axis=1)
        dx = np.empty_like(X)
        for i in range(len(X)):
            dx[i] = np.linalg.lstsq(J[i], -r[i], rcond=1e-12)[0]
        dx = np.where(np.isfinite(dx), dx, 0.0)
        X = X + dx
    F, G, _H, _s = taylor2(field, X.astype(complex), degree)
    d = np.linalg.norm(X - p[None, :], axis=1)
    on = ((np.abs(F) <= 1e-9 * ref) & (np.linalg.norm(G, axis=1) * rho
                                        <= 1e-7 * ref)
          & (np.abs(d - rho) <= 1e-3 * rho))
    return bool(np.any(on))


def singular_points(field, degree=None, seed=1, radius=np.inf):
    """Real singular points of F = 0.

    Returns a dict with 'points' (K,3), 'types' (list of 'node',
    'isolated', 'cusp', 'degenerate'), 'curve_points' (real singular
    points found to lie on a curve of singularities, not counted),
    'degree', 'paths', 'failed' (paths that stalled within 4 * radius
    of the origin -- a nonzero count means a point there may have been
    missed; paths stalling farther out are on their way to infinity) --
    or None when the field is not a supported polynomial."""
    if degree is None:
        degree = poly_degree(field)
    if degree is None or degree < 2:
        return None
    cp = critical_points(field, degree, seed=seed)
    if cp is None:
        return None
    X, status = cp
    fin = (status == 'ok') & np.all(np.isfinite(X), axis=1)
    Xf = X[fin]
    nrm = 1.0 + np.abs(Xf).max(axis=1) if len(Xf) else np.zeros(0)
    # singular endpoints converge slowly, so realness is judged loosely
    # and every candidate is polished in real arithmetic afterwards
    real = np.abs(Xf.imag).max(axis=1) <= 1e-4 * nrm if len(Xf) else []
    cand = Xf[real].real if len(Xf) else np.zeros((0, 3))
    # Paths that stalled next to the real region.  Each is polished as a
    # real point, and what it lands on decides what it meant:
    #   * several paths landing on ONE point (a tight cluster) found an
    #     isolated singularity of high multiplicity -- an ordinary
    #     triple point absorbs eight paths, which crawl in and stall
    #     rather than converge.  These are recovered, after the curve
    #     test confirms they are isolated;
    #   * paths scattered along the real singular set ran into a CURVE
    #     of singular points, which no path can converge to.  They are
    #     curve evidence only: counting them as points put dozens of
    #     false 'nodes' on Hauser surfaces singular along lines;
    #   * stalls that resolve to nothing, and are real in their own
    #     terms, are reported as possibly hiding a point.
    stall = _stalled_near(X, status, radius)
    out = {'points': np.zeros((0, 3)), 'types': [], 'curve_points':
           np.zeros((0, 3)), 'degree': int(degree),
           'paths': int(len(X)), 'failed': 0}
    stall_curve = np.zeros((0, 3))
    if len(stall):
        S = _real_polish(field, degree, stall.real, iters=40)
        F, G, _H, sc = taylor2(field, S.astype(complex), degree)
        hit = (np.abs(F) <= 1e-6 * sc) & (np.linalg.norm(G, axis=1)
                                          <= 1e-4 * sc)
        tight = (np.abs(stall.imag).max(axis=1)
                 <= 1e-2 * (1.0 + np.abs(stall).max(axis=1)))
        out['failed'] = int(np.sum(~hit & tight))
        stall_curve = S[hit]
    rec_pts, rec_typ, stall_curve = _stall_clusters(field, degree,
                                                    stall_curve)
    if len(cand) == 0:
        return _finish(out, [], [], [], rec_pts, rec_typ, stall_curve)
    cand = _real_polish(field, degree, cand)
    F, G, H, sc = taylor2(field, cand.astype(complex), degree)
    on = (np.abs(F) <= 1e-7 * sc) & (np.linalg.norm(G, axis=1)
                                     <= 1e-5 * sc)
    cand = cand[on]
    H = H[on].real
    sc = sc[on]
    if len(cand) == 0:
        return _finish(out, [], [], [], rec_pts, rec_typ, stall_curve)
    keep = _dedupe(cand, 1e-6)
    cand, H = cand[keep], H[keep]
    types = classify(field, degree, cand)
    pts, typ, curve = [], [], []
    for p, h_, ty, s_ in zip(cand, H, types, sc[keep]):
        step = 1e-2 * (1 + np.linalg.norm(p))
        if ty in ('cusp', 'degenerate') and _on_singular_curve(
                field, degree, p, h_, step):
            curve.append(p)
            continue
        # a full-rank Hessian rules out a curve through p only if it is
        # strong: where the whole Hessian is near zero (F vanishing to
        # third order or more along a curve) the eigenvalue ratio is
        # rounding noise, and the curve must be looked for directly
        if ty in ('node', 'isolated'):
            lam = np.abs(np.linalg.eigvalsh(0.5 * (h_ + h_.T))).min()
            if (lam * step * step <= 1e-5 * max(float(s_), 1e-300)
                    and _sphere_probe(field, degree, p, step)):
                curve.append(p)
                continue
        pts.append(p)
        typ.append(ty)
    pts, typ = _drop_satellites(pts, typ)
    return _finish(out, pts, typ, curve, rec_pts, rec_typ, stall_curve)


def _drop_satellites(pts, typ, rel=2e-3):
    """Drop nodes and cusps crowding a degenerate (rank-0 or rank-1)
    point.  A triple point is a solution of grad F = 0 of multiplicity
    eight; in floating point some of those eight solutions come apart
    into critical points a few 1e-4 away whose critical values are tiny
    but not zero -- they are the triple point, not singularities of
    their own."""
    if not pts:
        return pts, typ
    P = np.asarray(pts, float)
    deg = np.array([t == 'degenerate' for t in typ])
    if not np.any(deg):
        return pts, typ
    D = P[deg]
    keep = []
    for i, (p, t) in enumerate(zip(P, typ)):
        if not deg[i]:
            d = np.linalg.norm(D - p[None, :], axis=1).min()
            if d <= rel * (1.0 + np.linalg.norm(p)):
                continue
        keep.append(i)
    return [pts[i] for i in keep], [typ[i] for i in keep]


def _stall_clusters(field, degree, S, size=3):
    """Split polished stall endpoints S into recovered isolated points
    (clusters of `size` or more coinciding endpoints that the curve test
    calls isolated) and the rest, which is curve evidence.  Returns
    (points, types, remaining endpoints)."""
    S = np.asarray(S, float).reshape(-1, 3)
    if len(S) < size:
        return [], [], S
    tol = 1e-7 * (1.0 + np.linalg.norm(S, axis=1))
    d = np.linalg.norm(S[:, None, :] - S[None, :, :], axis=2)
    close = d <= tol[:, None]
    used = np.zeros(len(S), bool)
    pts, typ = [], []
    for i in np.argsort(-close.sum(axis=1)):
        if used[i] or close[i].sum() < size:
            continue
        members = close[i] & ~used
        p = S[members].mean(axis=0)
        _F, _G, H, _s = taylor2(field, p[None, :].astype(complex), degree)
        if _on_singular_curve(field, degree, p, H[0].real,
                              1e-2 * (1 + np.linalg.norm(p))):
            continue
        used |= members
        pts.append(p)
        typ.append(classify(field, degree, p[None, :])[0])
    return pts, typ, S[~used]


def _finish(out, pts, typ, curve, rec_pts, rec_typ, stall_curve):
    """Assemble singular_points' result: the converged points plus any
    recovered from stall clusters (unless already found), and the curve
    evidence minus anything sitting on an isolated point."""
    pts, typ = list(pts), list(typ)
    for p, t in zip(rec_pts, rec_typ):
        if all(np.linalg.norm(p - q) > 1e-5 * (1 + np.linalg.norm(p))
               for q in pts):
            pts.append(p)
            typ.append(t)
    P = np.array(pts).reshape(-1, 3)
    out['points'] = P
    out['types'] = typ
    # stall endpoints that crawled toward an isolated point but stopped
    # short of it are not evidence of a curve
    sc_ = np.asarray(stall_curve, float).reshape(-1, 3)
    if len(sc_) and len(P):
        d = np.linalg.norm(sc_[:, None, :] - P[None, :, :], axis=2)
        sc_ = sc_[d.min(axis=1) > 2e-2 * (1 + np.linalg.norm(sc_, axis=1))]
    out['curve_points'] = np.vstack([np.array(curve).reshape(-1, 3), sc_])
    return out


# ----------------------------------------------------------------------
# 2. a point on every connected piece inside a ball
# ----------------------------------------------------------------------

def _linprod(A, b, X):
    """Product of the linear forms A_k . X + b_k and its gradient."""
    L = X @ A.T + b[None, :]                                  # (P,m)
    m = L.shape[1]
    pre = np.ones_like(L)
    suf = np.ones_like(L)
    for k in range(1, m):
        pre[:, k] = pre[:, k - 1] * L[:, k - 1]
        suf[:, m - 1 - k] = suf[:, m - k] * L[:, m - k]
    val = pre[:, -1] * L[:, -1]
    others = pre * suf                                        # (P,m)
    grad = others @ A                                         # (P,n)
    return val, grad


def component_witnesses(field, degree, centre=(0.0, 0.0, 0.0),
                        radius=1.0, seed=7):
    """Real critical points of |x - y|^2 on F = 0, y a random point
    within 1e-3 radius of the centre.  Each connected piece of the
    surface inside the ball that reaches deeper than ~2e-3 radius from
    its rim contains one of these points or a singular point.

    The criticality condition is written with TWO multipliers, the Fritz
    John form of the book's eq. (14.12):

        lambda0 (x - y) + lambda1 grad F(x) = 0,   F(x) = 0,
        alpha0 lambda0 + alpha1 lambda1 = 1      (a random patch),

    so the limit lambda0 -> 0 (a plain Lagrange multiplier running off
    to infinity) is a finite point and its path does not stall.  Solved
    by a 2-homogeneous linear-product homotopy with d * 3 (d-1)^2 paths.
    Returns (points (K,3), paths stalled near the ball) or None if
    unsupported or too large."""
    d = int(degree)
    npaths = d * 3 * (d - 1) ** 2
    if d < 2 or npaths > MAX_PATHS:
        return None
    rng = np.random.default_rng(seed)
    c0 = np.asarray(centre, float)
    y = c0 + 1e-3 * radius * rng.normal(size=3) / np.sqrt(3.0)
    gamma = np.exp(1j * rng.uniform(0, 2 * np.pi))
    cplx = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)
    A4, b4 = cplx(d, 3), cplx(d)                    # F's start factors
    Ai = [cplx(d - 1, 3) for _ in range(3)]
    bi = [cplx(d - 1) for _ in range(3)]
    Ci = cplx(3, 2)                                 # lambda factors
    alpha = cplx(2)                                 # the patch

    def target(Z):
        X, l0, l1 = Z[:, :3], Z[:, 3], Z[:, 4]
        F, G, H, _s = taylor2(field, X, d)
        val = np.empty((len(Z), 5), complex)
        J = np.zeros((len(Z), 5, 5), complex)
        val[:, :3] = l0[:, None] * (X - y[None, :]) + l1[:, None] * G
        J[:, :3, :3] = (l0[:, None, None] * np.eye(3)[None]
                        + l1[:, None, None] * H)
        J[:, :3, 3] = X - y[None, :]
        J[:, :3, 4] = G
        val[:, 3] = F
        J[:, 3, :3] = G
        val[:, 4] = alpha[0] * l0 + alpha[1] * l1 - 1.0
        J[:, 4, 3], J[:, 4, 4] = alpha[0], alpha[1]
        return val, J

    def start(Z):
        X, L = Z[:, :3], Z[:, 3:5]
        val = np.empty((len(Z), 5), complex)
        J = np.zeros((len(Z), 5, 5), complex)
        for i in range(3):
            pv, pg = _linprod(Ai[i], bi[i], X)
            lm = L @ Ci[i]
            val[:, i] = pv * lm
            J[:, i, :3] = pg * lm[:, None]
            J[:, i, 3:5] = pv[:, None] * Ci[i][None, :]
        pv, pg = _linprod(A4, b4, X)
        val[:, 3] = pv
        J[:, 3, :3] = pg
        val[:, 4] = L @ alpha - 1.0
        J[:, 4, 3:5] = alpha[None, :]
        return val, J

    # start solutions: one factor of F's product, lambda from the patch
    # plus one equation's lambda-factor, one x-factor from each of the
    # other two equations
    starts = []
    for k in range(d):
        for i in range(3):
            lam = np.linalg.solve(np.array([Ci[i], alpha]),
                                  np.array([0.0, 1.0]))
            o = [j for j in range(3) if j != i]
            for k1 in range(d - 1):
                for k2 in range(d - 1):
                    M = np.array([A4[k], Ai[o[0]][k1], Ai[o[1]][k2]])
                    r = -np.array([b4[k], bi[o[0]][k1], bi[o[1]][k2]])
                    x = np.linalg.solve(M, r)
                    starts.append(np.concatenate([x, lam]))
    Z0 = np.array(starts)
    Z, status = track(target, start, Z0, gamma)
    ok = (status == 'ok') & np.all(np.isfinite(Z), axis=1)
    Z[ok] = _newton(target, Z[ok], iters=4)
    # a path stalling with lambda0 -> 0 is converging into the singular
    # locus (grad F = 0 on F = 0), often a COMPLEX curve of it; real
    # singular points are found by singular_points, so only stalls with
    # lambda0 alive can hide a piece
    lam0 = np.abs(Z[:, 3]) / np.maximum(np.abs(Z[:, 3:5]).max(axis=1), 1e-300)
    st2 = np.where((status == 'failed') & (lam0 < 1e-2), 'singular', status)
    failed = len(_stalled_near(Z[:, :3], st2, radius + np.linalg.norm(c0)))
    Zf = Z[ok, :3]          # reality is judged on x alone (Sec. 14.5)
    if len(Zf) == 0:
        return np.zeros((0, 3)), failed
    real = np.abs(Zf.imag).max(axis=1) <= 1e-6 * (1 + np.abs(Zf).max(axis=1))
    P = Zf[real].real
    if len(P):
        F, _G, _H, sc = taylor2(field, P.astype(complex), d)
        P = P[np.abs(F) <= 1e-7 * sc]
        P = P[np.linalg.norm(P - c0[None, :], axis=1) <= radius]
        P = P[_dedupe(P, 1e-7)] if len(P) else P
    return P.reshape(-1, 3), failed


# ----------------------------------------------------------------------
# 3. mesh operations
# ----------------------------------------------------------------------

def _real_grad(field, P, h=1e-6):
    P = np.asarray(P, float)
    g = np.empty_like(P)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        g[:, i] = (_eval(field, *(P + e).T) - _eval(field, *(P - e).T)) \
            / (2 * h)
    return g


def _onto_sphere_curve(field, P, r, iters=8):
    """Newton (minimum-norm steps) onto F = 0 and |x|^2 = r^2 together."""
    P = np.array(P, float)
    for _ in range(iters):
        F = np.real(_eval(field, *P.T))
        G = _real_grad(field, P, h=1e-6 * max(r, 1e-6))
        s = np.einsum('ij,ij->i', P, P) - r * r
        for i in range(len(P)):
            J = np.array([G[i], 2.0 * P[i]])
            res = np.array([F[i], s[i]])
            try:
                dx = -J.T @ np.linalg.solve(J @ J.T, res)
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(dx)) and np.linalg.norm(dx) < 0.25 * r:
                P[i] += dx
    # a final exact radial snap keeps the rim on the sphere to rounding
    n = np.linalg.norm(P, axis=1, keepdims=True)
    return P * (r / np.where(n > 0, n, 1.0))


def clip_to_ball(verts, tris, r, field=None):
    """Cut a triangle mesh at the sphere |x| = r and keep the inside.

    Triangles crossing the sphere are split along it; each new vertex is
    put on the sphere and, when `field` is given, onto F = 0 as well, so
    the rim is the exact intersection curve rather than a sawtooth of
    whole triangles.  New vertices are shared through their edge key, so
    the cut does not open cracks."""
    V = np.asarray(verts, float)
    T = np.asarray(tris, np.int64)
    if len(T) == 0:
        return V, T
    inside = np.einsum('ij,ij->i', V, V) <= r * r
    n_in = inside[T].sum(axis=1)
    keep = T[n_in == 3]
    cut = T[(n_in == 1) | (n_in == 2)]
    if len(cut) == 0:
        return _compact(V, keep)
    newv = {}
    pts = []

    def edge_pt(a, b):                       # a inside, b outside
        key = (min(a, b), max(a, b))
        if key in newv:
            return newv[key]
        pa, pb = V[a], V[b]
        d = pb - pa
        A = d @ d
        B = 2 * pa @ d
        C = pa @ pa - r * r
        disc = max(B * B - 4 * A * C, 0.0)
        s = (-B + np.sqrt(disc)) / (2 * A) if A > 0 else 0.0
        pts.append(pa + min(max(s, 0.0), 1.0) * d)
        newv[key] = len(V) + len(pts) - 1
        return newv[key]

    out = [keep]
    add = []
    for tri in cut:
        ins = inside[tri]
        if ins.sum() == 1:
            k = int(np.nonzero(ins)[0][0])
            a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            add.append((a, edge_pt(a, b), edge_pt(a, c)))
        else:
            k = int(np.nonzero(~ins)[0][0])
            c, a, b = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            pbc, pca = edge_pt(b, c), edge_pt(a, c)
            add.append((a, b, pbc))
            add.append((a, pbc, pca))
    P = np.array(pts)
    if field is not None and len(P):
        P = _onto_sphere_curve(field, P, r)
    else:
        P = P * (r / np.linalg.norm(P, axis=1, keepdims=True))
    V2 = np.vstack([V, P])
    T2 = np.vstack(out + [np.array(add, np.int64)])
    return _compact(V2, T2)


def _compact(V, T):
    if len(T) == 0:
        return V[:0], T.reshape(0, 3)
    used = np.unique(T)
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[T]


def _directed_boundary(T):
    """Directed edges whose reverse is absent (open edges), as an (E,2)
    array."""
    T = np.asarray(T, np.int64).reshape(-1, 3)
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    if len(E) == 0:
        return E
    m = int(E.max()) + 1
    fwd = E[:, 0] * m + E[:, 1]
    rev = E[:, 1] * m + E[:, 0]
    return E[~np.isin(rev, fwd)]


# A piece this small next to a singular point is an extraction fragment,
# not a sheet of the surface (a real piece scales with the resolution).
_FRAGMENT_TRIS = 64


def sharpen_points(verts, tris, points, cell, loops=None, reach=None):
    """Rebuild the mesh around each singular point as one exact apex.

    The extractor truncates a cone about one fine cell short of its
    apex.  Every triangle with a vertex within `1.75 * cell` of the point
    is removed and each opening that leaves is fanned to a single new
    vertex AT the point, so the sheets meet exactly there (a non-
    manifold vertex, as on the true surface).  Returns (verts, tris,
    apex vertex indices, -1 where a point could not be rebuilt).

    Sometimes the extractor resolves a node as a narrow NECK (a one-
    sheet hyperboloid) wider than that radius, perhaps with a loose
    fragment inside it. Removing triangles then opens no hole at all.
    Such points are retried with a growing radius until the neck is
    cut.

    A neck can also fool the test the other way: a ball that clips just
    one side of it opens a hole, the hole is fanned, and the apex looks
    rebuilt while the neck still joins the two sheets around it.
    `loops` gives each point the number of separate openings a true cut
    leaves -- 2 for a node, whose two nappes each open their own loop --
    and a pass that opens fewer counts as a failure and is retried
    wider.  A point that never reaches its count falls back to the
    single-opening rule, so it still gets an apex.

    A FLAT cone defeats any fixed radius: its two nappes stay within a
    cell of each other far from the apex, and the extractor joins them
    into one sheet out there.  `reach` gives each point the smallest
    radius, in cells, at which its nappes are far enough apart to have
    been resolved (see `cone_reach`); passes start there."""
    # All points in one pass: a per-point rescan of the whole mesh is
    # O(points x mesh) and took minutes on the 300-node decic.
    V = np.asarray(verts, float)
    T = np.asarray(tris, np.int64).reshape(-1, 3)
    P = np.asarray(points, float).reshape(-1, 3)
    apex = np.full(len(P), -1, np.int64)
    if len(T) == 0 or len(P) == 0:
        return V, T, [-1] * len(P)
    need = (np.ones(len(P), np.int64) if loops is None
            else np.asarray(loops, np.int64).reshape(-1))
    base = (np.zeros(len(P)) if reach is None
            else np.asarray(reach, float).reshape(-1).copy())
    # never reach past half way to the next point: that ball would
    # swallow its neighbour's rebuild
    if len(P) > 1 and base.any():
        for i in np.nonzero(base > 0)[0]:
            d = np.linalg.norm(P - P[i], axis=1)
            d[i] = np.inf
            base[i] = min(base[i], 0.45 * d.min() / cell)
    todo = np.arange(len(P))
    # the strict passes, then -- for whatever they leave -- the plain
    # rule again: one opening is enough, at the bare radius
    steps = [(s, True) for s in (1.75, 2.5, 3.5, 5.0)] +             [(s, False) for s in (1.75, 2.5, 3.5, 5.0)]
    for step, (scale, strict) in enumerate(steps):
        if len(todo) == 0:
            break
        if not strict:
            need[todo] = 1
        rho = (np.maximum(scale, base[todo]) if strict
               else np.full(len(todo), scale)) * cell
        V, T, got = _sharpen_pass(V, T, P[todo], rho, need[todo])
        # An apex fanned only onto a remnant of a loose fragment -- the
        # neck itself still intact -- sits on nothing but tiny pieces.
        # Discard those pieces and retry the point wider.
        if (got >= 0).any() and step < len(steps) - 1:
            lab = pieces(T)
            cnt = np.bincount(lab)
            # the largest piece each new apex touches
            js = np.where(got >= 0)[0]
            slot = np.full(len(V), -1, np.int64)
            slot[got[js]] = np.arange(len(js))
            corner = slot[T.ravel()]
            at = corner >= 0
            tri_piece = np.repeat(lab, 3)[at]
            biggest = np.zeros(len(js), np.int64)
            np.maximum.at(biggest, corner[at], cnt[tri_piece])
            bad = biggest < _FRAGMENT_TRIS
            junk = np.zeros(len(cnt), bool)
            junk[tri_piece[bad[corner[at]]]] = True
            got[js[bad]] = -1
            T = T[~junk[lab]]
        apex[todo] = got
        todo = todo[got < 0]
    # Loose fragments the extractor left inside a neck, but outside the
    # radius that rebuilt it: small pieces with no apex, lying wholly
    # near a point.
    if len(T):
        lab = pieces(T)
        cnt = np.bincount(lab)
        small = np.where(cnt < _FRAGMENT_TRIS)[0]
        if len(small):
            has_apex = np.zeros(len(cnt), bool)
            ap = apex[apex >= 0]
            if len(ap):
                hit = np.isin(T, ap).any(axis=1)
                has_apex[np.unique(lab[hit])] = True
            dist = np.full(len(V), np.inf)
            for idx, dv in _near(V, P, 6.0 * cell):
                dist[idx] = np.minimum(dist[idx], dv)
            far = np.zeros(len(cnt), bool)
            np.logical_or.at(far, np.repeat(lab, 3),
                             dist[T.ravel()] > 6.0 * cell)
            junk = np.zeros(len(cnt), bool)
            junk[small] = ~has_apex[small] & ~far[small]
            T = T[~junk[lab]]
    V, T, remap = _compact_with_map(V, T)
    apex = [int(remap[a]) if a >= 0 else -1 for a in apex]
    return V, T, apex


def _near(V, P, r):
    """For each point of P: (indices of V within the x-slab |dx| <= r,
    their distances).  Sorting on x once and slicing a slab per point
    keeps a few hundred points against a million vertices cheap.  `r`
    is one radius or one per point."""
    order = np.argsort(V[:, 0], kind='stable')
    xs = V[order, 0]
    rr = np.broadcast_to(np.asarray(r, float), (len(P),))
    for p, r in zip(P, rr):
        lo, hi = np.searchsorted(xs, [p[0] - r, p[0] + r + 1e-300])
        idx = order[lo:hi]
        yield idx, np.linalg.norm(V[idx] - p[None, :], axis=1)


def _sharpen_pass(V, T, P, rho, need=None):
    """One fixed-radius pass of `sharpen_points` over every point in P.
    A point succeeds when its removed triangles leave at least need[i]
    separate openings.  Vertex indices of V are preserved (apices are
    appended)."""
    # The nearest point within rho owns each vertex; -1 for none.
    owner = np.full(len(V), -1, np.int64)
    best = np.full(len(V), np.inf)
    rho = np.broadcast_to(np.asarray(rho, float), (len(P),))
    for i, (idx, dv) in enumerate(_near(V, P, rho)):
        hit = (dv <= rho[i]) & (dv < best[idx])
        owner[idx[hit]] = i
        best[idx[hit]] = dv[hit]
    apex = np.full(len(P), -1, np.int64)
    tri_owner = owner[T].max(axis=1)
    drop = tri_owner >= 0
    if not drop.any():
        return V, T, apex
    # The opening is every kept edge whose reverse belongs to a removed
    # triangle; that triangle's point is the one the edge is fanned to.
    m = len(V)
    Td, own_d = T[drop], tri_owner[drop]
    Ed = np.concatenate([Td[:, [0, 1]], Td[:, [1, 2]], Td[:, [2, 0]]])
    od = np.concatenate([own_d] * 3)
    kd = Ed[:, 0] * m + Ed[:, 1]
    order = np.argsort(kd)
    kd, od = kd[order], od[order]
    T_keep = T[~drop]
    Ek = np.concatenate([T_keep[:, [0, 1]], T_keep[:, [1, 2]],
                         T_keep[:, [2, 0]]])
    rk = Ek[:, 1] * m + Ek[:, 0]
    pos = np.clip(np.searchsorted(kd, rk), 0, max(len(kd) - 1, 0))
    hit = (len(kd) > 0) & (kd[pos] == rk)
    opened, k = Ek[hit], od[pos[hit]]
    # a point whose removal opened nothing keeps its triangles for the
    # next, wider pass (they may be the loose fragment inside a neck,
    # which that pass removes along with the neck)
    used = np.unique(k)
    if need is not None and len(used):
        nl = _opening_loops(opened, k, len(P))
        short = nl < np.asarray(need)
        if short[used].any():
            keep_e = ~short[k]
            opened, k = opened[keep_e], k[keep_e]
            used = np.unique(k)
    failed = np.setdiff1d(np.arange(len(P)), used)
    if len(failed):
        restore = drop & np.isin(tri_owner, failed)
        T_keep = np.vstack([T_keep, T[restore]])
    fans = []
    if len(used):
        ia0 = len(V)
        V = np.vstack([V, P[used]])
        slot = np.full(len(P), -1, np.int64)
        slot[used] = ia0 + np.arange(len(used))
        apex[used] = slot[used]
        fans = [np.column_stack([opened[:, 1], opened[:, 0], slot[k]])]
    T = np.vstack([T_keep] + fans)
    return V, T, apex


def cone_reach(field, degree, P, lo=1.75, hi=10.0, gap=2.0):
    """For each node, the distance in cells at which its two nappes
    are `gap` cells apart, clamped to [lo, hi].  At a node the surface
    is the cone sum(lam_i u_i^2) = 0; along the widest-opening direction
    the nappes make an angle t with tan(t/2) = sqrt(m / a), where a is
    the eigenvalue of lone sign and m the smaller of the other two, so
    at distance d they are about 2 d sin(t/2) apart."""
    P = np.asarray(P, float).reshape(-1, 3)
    out = np.full(len(P), lo)
    if len(P) == 0:
        return out
    _F, _G, H, _s = taylor2(field, P.astype(complex), degree)
    for i in range(len(P)):
        ev = np.linalg.eigvalsh(0.5 * (H[i].real + H[i].real.T))
        sg = np.sign(ev)
        if abs(sg.sum()) != 1 or np.any(sg == 0):
            continue                    # not a real double cone
        lone = ev[sg != np.sign(sg.sum())][0]
        m = np.abs(ev[sg == np.sign(sg.sum())]).min()
        sep = 2.0 * np.sin(np.arctan(np.sqrt(m / abs(lone))))
        out[i] = np.clip(gap / max(sep, 1e-12), lo, hi)
    return out


def _opening_loops(edges, owner, npts):
    """Number of separate openings (vertex-connected groups of opened
    edges) belonging to each of `npts` points."""
    out = np.zeros(npts, np.int64)
    if len(edges) == 0:
        return out
    # a vertex is a node of point k's opening graph: key it by (k, v)
    keys, inv = np.unique(np.column_stack([np.repeat(owner, 2),
                                           edges.reshape(-1)]),
                          axis=0, return_inverse=True)
    inv = inv.reshape(-1, 2)
    a, b = inv[:, 0], inv[:, 1]
    parent = np.arange(len(keys))
    while True:
        ra, rb = parent[a], parent[b]
        diff = ra != rb
        if not diff.any():
            break
        lo = np.minimum(ra[diff], rb[diff])
        hi = np.maximum(ra[diff], rb[diff])
        np.minimum.at(parent, hi, lo)
        while True:
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt
    roots = np.unique(parent)
    np.add.at(out, keys[roots, 0], 1)
    return out


def _compact_with_map(V, T):
    used = np.unique(T)
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[T], remap


def pieces(tris):
    """Label triangles by edge-connected piece.  Sheets that meet only at
    a vertex -- the two nappes of a rebuilt node -- are separate pieces,
    exactly as the surface minus its singular points is."""
    T = np.asarray(tris, np.int64).reshape(-1, 3)
    n = len(T)
    if n == 0:
        return np.zeros(0, np.int64)
    E = np.concatenate([np.sort(T[:, [0, 1]], axis=1),
                        np.sort(T[:, [1, 2]], axis=1),
                        np.sort(T[:, [2, 0]], axis=1)])
    owner = np.concatenate([np.arange(n)] * 3)
    m = int(T.max()) + 1
    key = E[:, 0] * m + E[:, 1]
    order = np.argsort(key, kind='stable')
    key, owner = key[order], owner[order]
    same = np.nonzero(key[1:] == key[:-1])[0]
    a, b = owner[same], owner[same + 1]
    # Vectorised union-find: hook each pair's larger root under the
    # smaller, then compress paths by pointer jumping, until no pair
    # spans two roots.  A Python union-find here took seconds per call
    # on a million-triangle mesh.
    parent = np.arange(n)
    while True:
        ra, rb = parent[a], parent[b]
        diff = ra != rb
        if not diff.any():
            break
        lo = np.minimum(ra[diff], rb[diff])
        hi = np.maximum(ra[diff], rb[diff])
        np.minimum.at(parent, hi, lo)
        while True:
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt
    _u, lab = np.unique(parent, return_inverse=True)
    return lab.reshape(-1)


def absorb_fragments(verts, tris, labels, field, cell, frac=0.01,
                     dip=0.2):
    """Fold extraction fragments into the pieces they sit on.

    Along a singular CURVE the extractor leaves slivers that share no
    edge with either sheet through the curve, so `pieces` counts each
    as a piece of its own -- hundreds of them on a surface like the
    triple-point septic.  A fragment is told from a genuine small piece
    by where it lies: ON the singular locus, so |grad F| at its vertices
    is a small fraction (below `dip`) of its size three cells away,
    where it has grown back linearly.  On a smooth sheet the gradient
    hardly changes over three cells.  The test is scale-free, unlike a
    threshold on |grad F| itself, which spans decades between surfaces.
    Only call it for a surface that has a singular curve: next to a node
    the gradient dips the same way, and pieces bounded by nodes are real.
    Pieces under `frac` of the triangles that pass take the label of
    the nearest vertex of a piece that does not.  Returns compact
    labels."""
    V = np.asarray(verts, float)
    T = np.asarray(tris, np.int64).reshape(-1, 3)
    lab = np.asarray(labels, np.int64)
    if len(lab) == 0:
        return lab
    cnt = np.bincount(lab)
    small = np.nonzero(cnt < frac * len(T))[0]
    if len(small) == 0 or len(small) == len(cnt):
        return lab
    h = 1e-6 * max(1.0, float(np.abs(V).max()))

    def gnorm(X):
        g = np.empty_like(X)
        for k in range(3):
            d = np.zeros(3)
            d[k] = h
            g[:, k] = (np.real(_eval(field, *(X + d).T))
                       - np.real(_eval(field, *(X - d).T))) / (2 * h)
        return np.linalg.norm(g, axis=1)

    tri_idx = np.nonzero(np.isin(lab, small))[0]
    X = V[T[tri_idx, 0]]             # one vertex per triangle places it
    far = np.zeros(len(X))
    for o in np.vstack([np.eye(3), -np.eye(3)]) * (3.0 * cell):
        far = np.maximum(far, gnorm(X + o))
    g = gnorm(X) / np.maximum(far, 1e-300)
    order = np.argsort(lab[tri_idx], kind='stable')
    pl, gv = lab[tri_idx][order], g[order]
    starts = np.r_[0, np.nonzero(np.diff(pl))[0] + 1]
    frag = np.zeros(len(cnt), bool)
    for a0, b0 in zip(starts, np.r_[starts[1:], len(pl)]):
        frag[pl[a0]] = np.median(gv[a0:b0]) < dip
    if not frag.any():
        return lab
    # nearest vertex of a kept piece, searched in widening balls
    vpiece = np.full(len(V), -1, np.int64)
    keep_t = ~frag[lab]
    vpiece[T[keep_t].ravel()] = np.repeat(lab[keep_t], 3)
    fr = np.nonzero(frag)[0]
    cen = np.zeros((len(cnt), 3))
    np.add.at(cen, lab, V[T].mean(axis=1))
    cen = cen[fr] / cnt[fr, None]
    target = np.full(len(cnt), -1, np.int64)
    pending = np.arange(len(fr))
    rad = 4.0 * cell
    while len(pending) and rad < 1e3 * cell:
        for j, (idx, dv) in zip(pending, _near(V, cen[pending], rad)):
            ok = (dv <= rad) & (vpiece[idx] >= 0)
            if ok.any():
                target[fr[j]] = vpiece[idx[ok][np.argmin(dv[ok])]]
        pending = np.array([j for j in pending if target[fr[j]] < 0],
                           np.int64)
        rad *= 4.0
    remap = np.arange(len(cnt))
    hit = target >= 0
    remap[hit] = target[hit]
    _u, out = np.unique(remap[lab], return_inverse=True)
    return out.reshape(-1)


def piece_classes(verts, tris, labels, touches, rel=0.03):
    """Group pieces that look alike: same boundedness and nearly equal
    area and mean distance from the centre.  Pieces carried onto each
    other by a symmetry of the surface fall in one class, which is what
    a per-class colouring is for."""
    V = np.asarray(verts, float)
    T = np.asarray(tris, np.int64)
    a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]],
                                V[T[:, 2]] - V[T[:, 0]]), axis=1) * 0.5
    cen = np.linalg.norm(V[T].mean(axis=1), axis=1)
    npc = int(labels.max()) + 1 if len(labels) else 0
    area = np.bincount(labels, a, npc)
    rad = np.bincount(labels, a * cen, npc) / np.maximum(area, 1e-300)
    cls = -np.ones(npc, dtype=int)
    reps = []
    for i in np.argsort(-area):
        for k, (ar, rr, tb) in enumerate(reps):
            if (tb == touches[i] and abs(area[i] - ar) <= rel * ar
                    and abs(rad[i] - rr) <= rel * max(rr, 1e-9)):
                cls[i] = k
                break
        else:
            cls[i] = len(reps)
            reps.append((area[i], rad[i], touches[i]))
    return cls, area


def axis_real_curves(field, r, shape='BALL', samples=241):
    """Segments of the coordinate axes that belong to the real surface
    but have no sheet of the surface through them -- umbrella handles,
    which a level-set mesher cannot draw because F does not change sign
    across them.  A sample point counts when F vanishes there and F keeps
    one sign on two small circles around the axis."""
    out = []
    s = np.linspace(-r, r, samples)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for ax in range(3):
        P = np.zeros((samples, 3))
        P[:, ax] = s
        F0 = np.real(_eval(field, *P.T))
        o1, o2 = [i for i in range(3) if i != ax]
        flag = np.zeros(samples, dtype=bool)
        for k in range(samples):
            ok = True
            ref = None
            for rad in (2e-3 * r, 2e-2 * r):
                Q = np.repeat(P[k][None, :], len(ang), axis=0)
                Q[:, o1] += rad * np.cos(ang)
                Q[:, o2] += rad * np.sin(ang)
                Fq = np.real(_eval(field, *Q.T))
                if ref is None:
                    ref = np.abs(Fq).max()
                if (np.any(Fq > 0) and np.any(Fq < 0)) or ref == 0.0:
                    ok = False
                    break
            if ok and abs(F0[k]) <= 1e-9 * max(ref, 1e-300):
                flag[k] = True
        # runs of flagged samples become segments
        k = 0
        while k < samples:
            if flag[k]:
                j = k
                while j + 1 < samples and flag[j + 1]:
                    j += 1
                if j > k:
                    seg = P[[k, j]].copy()
                    out.append(seg)
                k = j + 1
            else:
                k += 1
    return out


def missing_witnesses(witnesses, verts, tol):
    """Witness points farther than `tol` from every mesh vertex: pieces
    of the surface the mesh does not contain."""
    W = np.asarray(witnesses, float).reshape(-1, 3)
    V = np.asarray(verts, float)
    if len(W) == 0:
        return W
    if len(V) == 0:
        return W
    miss = []
    for w in W:
        if np.min(np.linalg.norm(V - w[None, :], axis=1)) > tol:
            miss.append(w)
    return np.array(miss).reshape(-1, 3)


# ----------------------------------------------------------------------
# self-test
# ----------------------------------------------------------------------

def _selftest():
    import time
    ok = True

    def check(name, cond, info=''):
        nonlocal ok
        ok &= bool(cond)
        print("singular_points: %-52s %s %s"
              % (name, 'OK' if cond else 'FAIL', info))

    # the Cauchy endgame on a system whose only root is singular: the
    # (x-1)^2 = 0, y^3 = 0 factors give paths of cycle number 2 and 3,
    # which a straight track to t = 0 never reaches
    def tgt(X):
        x, y, z = X.T
        G = np.stack([(x - 1) ** 2, y ** 3, z - 0.5], axis=1)
        J = np.zeros((len(X), 3, 3), complex)
        J[:, 0, 0] = 2 * (x - 1)
        J[:, 1, 1] = 3 * y ** 2
        J[:, 2, 2] = 1.0
        return G, J

    def st(X):
        x, y, z = X.T
        S = np.stack([x ** 2 - 2, y ** 3 - 1, z - 1], axis=1)
        J = np.zeros((len(X), 3, 3), complex)
        J[:, 0, 0] = 2 * x
        J[:, 1, 1] = 3 * y ** 2
        J[:, 2, 2] = 1.0
        return S, J

    s2, s3 = np.array([1, -1]) * 2 ** 0.5, _ring(3)
    X0 = np.array([[a, b, 1.0] for a in s2 for b in s3], complex)
    gam = np.exp(0.7j)
    _X, st0 = track(tgt, st, X0, gam)
    Xe, ste = _track_with_endgame(tgt, st, X0, gam)
    err = np.abs(Xe - np.array([1.0, 0.0, 0.5])).max()
    check("endgame: plain tracking stalls at the singular root",
          not np.all(st0 == 'ok'))
    check("endgame: all six paths reach (1, 0, 0.5)",
          np.all(ste == 'ok') and err < 1e-7, "err %.1e" % err)
    _m, _s1 = track(tgt, st, X0, gam, t_end=T_ENDGAME)
    _e, _s, cyc = endgame(homotopy(tgt, st, gam), _m)
    check("endgame: cycle number 6 = lcm(2, 3) on every path",
          np.all(cyc == 6), str(sorted(set(cyc.tolist()))))

    # rank-1 Hessian along a singular line (Geisha's z-axis): the
    # second-order test sees a null plane; the sphere probe finds the line
    geisha = lambda x, y, z: (x * x * y * z + x * x * z * z
                              - y ** 3 * z - y ** 3)
    pg = np.array([0.0, 0.0, -1.0])
    _F, _G, Hg, _s = taylor2(geisha, pg[None, :].astype(complex), 4)
    check("sphere probe: Geisha's singular z-axis is a curve",
          _on_singular_curve(geisha, 4, pg, Hg[0].real, 1e-2))
    cusp_pt = lambda x, y, z: x * x + y ** 3 + z * z    # isolated A2
    _F, _G, Hc, _s = taylor2(cusp_pt, np.zeros((1, 3), complex), 3)
    check("sphere probe: an isolated A2 point is not a curve",
          not _on_singular_curve(cusp_pt, 3, np.zeros(3), Hc[0].real, 1e-2))

    sphere = lambda x, y, z: x * x + y * y + z * z - 1.0
    check("degree of the sphere is 2", poly_degree(sphere) == 2)
    check("sin field is rejected as non-polynomial",
          poly_degree(lambda x, y, z: np.sin(x) + y - z) is None)

    # Taylor data is exact for a polynomial
    f = lambda x, y, z: x ** 3 * y - 2 * y * z ** 2 + z ** 4 - x
    X = np.array([[0.3 + 0.2j, -0.7, 1.1j]])
    F, G, H, _s = taylor2(f, X, 4)
    x, y, z = X[0]
    Gx = np.array([3 * x * x * y - 1, x ** 3 - 2 * z * z,
                   -4 * y * z + 4 * z ** 3])
    Hx = np.array([[6 * x * y, 3 * x * x, 0], [3 * x * x, 0, -4 * z],
                   [0, -4 * z, -4 * y + 12 * z * z]])
    check("Taylor gradient and Hessian exact",
          np.abs(G[0] - Gx).max() < 1e-10 and np.abs(H[0] - Hx).max()
          < 1e-9)

    # Cut radius for a node: a right cone needs none beyond the default;
    # a flat one (nappes 11 degrees apart) must be cut ~10 cells out
    o = np.zeros((1, 3))
    rr = cone_reach(lambda x, y, z: x * x + y * y - z * z, 2, o)
    rf = cone_reach(lambda x, y, z: x * x + y * y - 100 * z * z, 2, o,
                    hi=50.0)
    check("cone reach: right cone at the floor, flat cone wide",
          rr[0] == 1.75 and abs(rf[0] - 2.0 / (2 * np.sin(
              np.arctan(0.1)))) < 1e-6, "%.2f %.2f" % (rr[0], rf[0]))
    # openings are counted per point: point 0 two loops, point 1 one
    tri_a = np.array([[0, 1], [1, 2], [2, 0]])
    loops = _opening_loops(np.vstack([tri_a, tri_a + 3, tri_a + 6]),
                           np.array([0] * 6 + [1] * 3), 2)
    check("opening loops counted per point", list(loops) == [2, 1],
          str(list(loops)))

    # Cayley's nodal cubic: exactly four real nodes
    cay = lambda x, y, z: (4 * (x * x + y * y + z * z) + 16 * x * y * z
                           - 1.0)
    t0 = time.time()
    sp = singular_points(cay)
    n = sp and sum(t == 'node' for t in sp['types'])
    check("Cayley cubic: 4 nodes", n == 4,
          '(%s found, %.1fs)' % (n, time.time() - t0))

    # an isolated real point and a cusp
    iso = lambda x, y, z: x * x + y * y + z * z - z ** 3
    sp = singular_points(iso)
    check("x^2+y^2+z^2 = z^3: origin is an isolated real point",
          sp and 'isolated' in sp['types'])
    cus = lambda x, y, z: x * x + y * y - z ** 3 + z ** 4
    sp = singular_points(cus)
    check("x^2+y^2 = z^3 - z^4: a cusp-type point at the origin",
          sp and any(t == 'cusp' and np.linalg.norm(p) < 1e-4
                     for p, t in zip(sp['points'], sp['types'])))

    # Whitney umbrella x^2 = y^2 z: singular along the z axis, not
    # counted as points, and its handle (z < 0) found as a real curve
    wu = lambda x, y, z: x * x - y * y * z
    sp = singular_points(wu)
    check("Whitney umbrella: singular curve not counted as points",
          sp is not None and len(sp['points']) == 0)
    segs = axis_real_curves(wu, 1.0)
    zseg = [s for s in segs if abs(s[0, 2] - s[1, 2]) > 0.5]
    check("Whitney umbrella: handle z < 0 found on the z axis",
          len(zseg) == 1 and max(zseg[0][:, 2]) < 0.05
          and min(zseg[0][:, 2]) < -0.9)

    # exact clipping: rim vertices on the sphere and on F = 0
    from_plane = lambda x, y, z: z - 0.3 * x
    g = np.linspace(-1.5, 1.5, 31)
    xx, yy = np.meshgrid(g, g)
    V = np.stack([xx.ravel(), yy.ravel(), 0.3 * xx.ravel()], axis=1)
    idx = np.arange(31 * 31).reshape(31, 31)
    T = np.concatenate([
        np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(),
                  idx[1:, 1:].ravel()], 1),
        np.stack([idx[:-1, :-1].ravel(), idx[1:, 1:].ravel(),
                  idx[1:, :-1].ravel()], 1)])
    V2, T2 = clip_to_ball(V, T, 1.0, from_plane)
    rimv = np.unique(np.array(_directed_boundary(T2)).ravel())
    rn = np.linalg.norm(V2[rimv], axis=1)
    check("clip: rim vertices on the sphere",
          np.abs(rn - 1.0).max() < 1e-9)
    check("clip: rim vertices on the surface",
          np.abs(from_plane(*V2[rimv].T)).max() < 1e-9)
    check("clip: nothing kept outside the ball",
          np.linalg.norm(V2, axis=1).max() <= 1.0 + 1e-9)

    # the double cone: two nappes rebuilt to one apex, two pieces
    cone = lambda x, y, z: x * x + y * y - z * z
    try:
        from . import adaptive_iso
    except ImportError:
        import adaptive_iso
    V, T = adaptive_iso.contour(cone, (-1, -1, -1), (1, 1, 1),
                                (24, 24, 24), depth=1)
    V, T = clip_to_ball(V, T, 1.0, cone)
    V, T, apex = sharpen_points(V, T, [[0, 0, 0]], 2.0 / 48)
    check("cone: apex rebuilt as one exact vertex",
          apex[0] >= 0 and np.linalg.norm(V[apex[0]]) == 0.0)
    lab = pieces(T)
    big = np.bincount(lab)
    check("cone: two nappes are two pieces", np.sum(big > 20) == 2,
          '(%d pieces)' % len(big))

    # component witnesses meet both of two disjoint spheres
    two = lambda x, y, z: ((x - 0.5) ** 2 + y * y + z * z - 0.09) * \
        ((x + 0.5) ** 2 + y * y + z * z - 0.04)
    W, failed = component_witnesses(two, 4, radius=1.0)
    hit = {int(np.sign(w[0])) for w in W}
    check("witnesses meet both components of two spheres",
          hit == {-1, 1} and failed == 0,
          '(%d points, %d stalled near)' % (len(W), failed))
    miss = missing_witnesses(W, np.array([[0.5, 0, 0.3]]), 0.05)
    check("missing_witnesses reports the absent sphere",
          len(miss) >= 1)

    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("singular_points self-test failed")
