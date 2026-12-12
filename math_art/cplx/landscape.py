# Complex landscapes: a function of a complex variable, or the dynamics
# of one, sampled on a rectangle of the complex plane and lifted into a
# height field coloured by phase.
#
# Three readings of "a complex function as terrain" are offered.
#
#   LANDSCAPE  the analytic landscape of Jahnke and Emde: height is the
#              modulus |f(z)| (or log|f|, Re f, Im f), so zeros are pits
#              touching the floor and poles are spikes, cut flat at a
#              ceiling.  Colour is the phase arg f(z) on the colour
#              wheel -- the "phase portrait" of Wegert -- optionally
#              enhanced with modulus contours (one per doubling of |f|)
#              and phase rays (every 2 pi / n), which turns the picture
#              into a readable chart: k colours wound around a point
#              mean a zero or pole of order k.
#
#   NEWTON     Newton's method z -> z - a f(z)/f'(z), run from every
#              point.  Colour is the phase of where the orbit ends --
#              each root has its own hue, so the basins of attraction
#              appear with their fractal boundaries (Cayley's problem).
#              Height is the smoothed number of steps taken.  A complex
#              relaxation a != 1 can make every root repelling, in which
#              case orbits settle on an attracting cycle instead; the
#              "Twelve-Cycle" preset reproduces the configuration of
#              Luke Edholm's print "Samael, Before the Fall" (JMM 2027),
#              p(z) = z^3 - 1 + w, a = (w + w^2)/2, w = 0.975 + 1.008 i,
#              where almost every point falls onto a ring of twelve.
#
#   ESCAPE     escape-time dynamics of a family z -> g(z) + c, either on
#              the parameter plane (each point is a c, orbits start at a
#              fixed z0: Mandelbrot-type sets) or on the dynamical plane
#              (each point is a z0, c fixed: Julia sets).  Bounded
#              orbits are coloured by the phase of their last point,
#              escaping ones by a dark ramp of their escape time, as in
#              Edholm's "Sinus Occasus" (the sine family sin z + w).
#
# Everything here is NumPy only -- no bpy -- so it imports and
# self-tests headlessly.
#
# References:
# - Eugen Jahnke and Fritz Emde, "Funktionentafeln mit Formeln und
#   Kurven", Teubner, Leipzig, 1909 (English editions as "Tables of
#   Functions with Formulae and Curves") -- the relief "landscapes" of
#   |Gamma(z)| and other functions over the complex plane.
# - Elias Wegert, "Visual Complex Functions: An Introduction with Phase
#   Portraits", Birkhäuser, 2012 -- phase portraits and the enhanced
#   portraits with modulus and phase contour lines.
# - Elias Wegert and Gunter Semmler, "Phase Plots of Complex Functions:
#   A Journey in Illustration", Notices of the AMS 58(6), 2011, 768-780.
# - Arthur Cayley, "The Newton-Fourier imaginary problem", American
#   Journal of Mathematics 2, 1879, 97 -- the basins of Newton's method
#   in the complex plane.
# - John Hubbard, Dierk Schleicher and Scott Sutherland, "How to find
#   all roots of complex polynomials by Newton's method", Inventiones
#   Mathematicae 146, 2001, 1-33.
# - Adrien Douady and John H. Hubbard, "Itération des polynômes
#   quadratiques complexes", Comptes Rendus de l'Académie des Sciences
#   Paris 294, 1982, 123-126 -- the Mandelbrot set and its Julia sets.
# - Robert L. Devaney, "An Introduction to Chaotic Dynamical Systems",
#   Benjamin/Cummings, 1986 -- dynamics of entire transcendental maps
#   such as the sine family.
# - Caroline Bowen, "Cut Colored Paper Sculptures of 3D Contour Plots of
#   the Real and Imaginary Parts of Complex Functions", Bridges 2017,
#   375-378 -- complex-function height fields as physical sculpture.

import math

import numpy as np

from . import special
from .expr import compile_expr, ExprError

TAU = 2.0 * math.pi

# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

FUNCTION_ITEMS = [
    ('GAMMA', "Gamma", "Euler's Gamma function: poles at 0, -1, -2, ... "
     "and no zeros -- the landscape Jahnke and Emde made famous"),
    ('ZETA', "Riemann Zeta", "Riemann's zeta function: a pole at 1, "
     "trivial zeros at -2, -4, ... and the nontrivial zeros on the "
     "critical line Re = 1/2"),
    ('RATIONAL', "Rational", "(z^2 - 1)(z - 2 - i)^2 / (z^2 + 2 + 2i): "
     "simple zeros at +-1, a double zero at 2 + i and two simple poles"),
    ('POWER', "Roots of Unity", "z^n - 1: n simple zeros evenly spaced "
     "on the unit circle"),
    ('SINE', "Sine", "sin z: zeros along the real axis, growing "
     "exponentially away from it"),
    ('ESSENTIAL', "Essential Singularity", "exp(1/z): every value but 0 "
     "is taken infinitely often near the origin (Picard)"),
    ('CUSTOM', "Custom", "Type your own f(z)"),
]

FAMILY_ITEMS = [
    ('QUADRATIC', "Power", "z^n + c, the Mandelbrot family (n = 2) and "
     "its Multibrot relatives"),
    ('SINE', "Sine", "sin z + c, an entire transcendental family"),
    ('CUSTOM', "Custom", "Type your own g(z, c)"),
]

_BUILTIN_EXPR = {
    'RATIONAL': "(z^2 - 1)(z - 2 - i)^2 / (z^2 + 2 + 2i)",
    'SINE': "sin(z)",
    'ESSENTIAL': "exp(1/z)",
}


def make_function(key, degree=3, expr="z^3 - 1"):
    """f(Z) and f'(Z) (or None for a numeric derivative) for a key."""
    if key == 'GAMMA':
        return special.gamma, None
    if key == 'ZETA':
        return special.zeta, None
    if key == 'POWER':
        n = int(degree)
        return (lambda Z: Z ** n - 1.0), (lambda Z: n * Z ** (n - 1))
    if key == 'SINE':
        return np.sin, np.cos
    src = _BUILTIN_EXPR.get(key, expr)
    e = compile_expr(src, ('z',))
    return (lambda Z: e(z=Z)), None


def _numeric_derivative(f, Z, fz=None):
    h = 1e-6 * np.maximum(1.0, np.abs(Z))
    return (f(Z + h) - f(Z - h)) / (2.0 * h)


# ---------------------------------------------------------------------------
# Sampling grid
# ---------------------------------------------------------------------------

def sample_grid(center, extent_re, extent_im, resolution):
    """Complex grid Z (ny, nx) and the sample counts.

    `resolution` is the sample count along the longer side; the shorter
    side gets the count that keeps cells square."""
    extent_re = max(float(extent_re), 1e-9)
    extent_im = max(float(extent_im), 1e-9)
    big = max(extent_re, extent_im)
    nx = max(2, int(round(resolution * extent_re / big)) + 1)
    ny = max(2, int(round(resolution * extent_im / big)) + 1)
    x = center.real + extent_re * (np.linspace(0.0, 1.0, nx) - 0.5)
    y = center.imag + extent_im * (np.linspace(0.0, 1.0, ny) - 0.5)
    X, Y = np.meshgrid(x, y)
    return X + 1j * Y


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------

MAX_PERIOD = 24        # longest attracting cycle newton_field looks for


def newton_field(f, df, Z, relax=1.0 + 0j, iterations=40, tol=1e-10,
                 step_scale=1e-3, cycle_tol=1e-7, max_period=MAX_PERIOD):
    """Run z -> z - relax f/f' from every grid point.

    Plain Newton settles on a root, but a relaxed step can make every
    root repel, and orbits then settle on an attracting CYCLE instead.
    Both are the same event -- the orbit becomes periodic -- so time is
    measured to periodicity: after step k the orbit's distance to
    periodicity is d_k = min over p <= max_period of |z_k - z_(k-p)|
    (for a root, p = 1 and d_k is just the step length).

    Returns (z_final, time, converged, period):
      time       continuous count, each step adding 1 - exp(-d_k /
                 step_scale) until the orbit settles, so long excursions
                 count fully and the vanishing tail counts for nothing;
      converged  orbits that reached a root (period 1);
      period     the period each orbit settled on, 0 if it never did.

    Orbits on a cycle keep iterating to the last step, so the phase of
    z_final says where on the cycle each point sits after exactly
    `iterations` steps -- consistent across the whole picture."""
    shape = Z.shape
    z = Z.astype(complex).ravel().copy()
    n = z.size
    P = max(1, int(max_period))
    hist = np.full((P, n), np.nan + 0j)       # ring of recent iterates
    time = np.zeros(n)
    period = np.zeros(n, dtype=int)
    done = np.zeros(n, dtype=bool)            # no longer iterated
    stalled = np.zeros(n, dtype=bool)         # f' = 0: Newton undefined
    with np.errstate(all='ignore'):
        for k in range(int(iterations)):
            act = np.flatnonzero(~done)
            if act.size == 0:
                break
            za = z[act]
            fz = f(za)
            dz = df(za) if df is not None else _numeric_derivative(f, za)
            step = relax * fz / dz
            bad = ~np.isfinite(step)
            step[bad] = 0.0
            za = za - step
            z[act] = za
            scale = np.maximum(1.0, np.abs(za))

            # distance to periodicity, only for orbits not yet settled
            open_ = period[act] == 0
            oi = act[open_]
            if oi.size:
                zo = za[open_]
                dist = np.abs(hist[:, oi] - zo[None, :])
                dist = np.where(np.isfinite(dist), dist, np.inf)
                best = np.argmin(dist, axis=0)
                d = dist[best, np.arange(oi.size)]
                d = np.minimum(d, np.abs(step[open_]))
                dfin = np.where(np.isfinite(d), d, step_scale * 50.0)
                time[oi] += 1.0 - np.exp(-dfin / step_scale)
                # which lag p the ring slot `best` holds at this step
                lag = (k - best) % P
                lag = np.where(lag == 0, P, lag)
                fixed = np.abs(step[open_]) < tol * scale[open_]
                cyc = d < cycle_tol * scale[open_]
                period[oi[fixed]] = 1
                newly = cyc & ~fixed
                period[oi[newly]] = lag[newly]
            hist[k % P, act] = za

            # roots and runaways stop; cycles keep turning
            stop = (np.abs(step) < tol * scale) | bad | \
                ~np.isfinite(za) | (np.abs(za) > 1e12)
            done[act[stop]] = True
            stalled[act[bad]] = True
    period[stalled] = 0
    converged = (period == 1) & np.isfinite(z) & (np.abs(z) < 1e12)
    return (z.reshape(shape), time.reshape(shape), converged.reshape(shape),
            period.reshape(shape))


def escape_field(family, Z, plane='PARAMETER', constant=0j, degree=2,
                 expr="z^2 + c", iterations=200, bailout=None):
    """Escape-time iteration of z -> g(z) + c.

    plane PARAMETER: each grid point is c, orbits start at `constant`.
    plane DYNAMICAL: each grid point is z0, c is `constant`.
    Returns (z_final, time, escaped) where `time` is the continuous
    escape count for escaped points and `iterations` for bounded ones."""
    if family == 'SINE':
        step = lambda z, c: np.sin(z) + c
        measure = lambda z: np.abs(z.imag)
        B = 50.0 if bailout is None else bailout
    elif family == 'QUADRATIC':
        n = max(2, int(degree))
        step = lambda z, c: z ** n + c
        measure = np.abs
        B = 1e3 if bailout is None else bailout
    else:
        e = compile_expr(expr, ('z', 'c'))
        step = lambda z, c: e(z=z, c=c)
        measure = np.abs
        B = 1e3 if bailout is None else bailout
    B = max(float(B), 2.0)
    if plane == 'PARAMETER':
        C = Z.astype(complex)
        z = np.full(Z.shape, complex(constant))
    else:
        C = np.full(Z.shape, complex(constant))
        z = Z.astype(complex).copy()
    N = int(iterations)
    time = np.full(Z.shape, float(N))
    escaped = np.zeros(Z.shape, dtype=bool)
    prev_q = measure(z)
    with np.errstate(all='ignore'):
        for k in range(N):
            act = ~escaped
            if not np.any(act):
                break
            za = step(z[act], C[act])
            z[act] = za
            q = measure(za)
            out = (q > B) | ~np.isfinite(q)
            if np.any(out):
                idx = np.flatnonzero(act)[out]
                qo = np.where(np.isfinite(q[out]), q[out], 1e300)
                qp = np.maximum(prev_q[act][out], 1.0 + 1e-9)
                # continuous count: how far past the bailout the last step
                # threw the orbit, measured in the step's own growth rate
                rho = np.clip(np.log(qo) / np.log(np.maximum(qp, 1.0001)),
                              1.01, 1e6)
                frac = 1.0 - np.log(np.log(qo) / math.log(B)) / np.log(rho)
                time.flat[idx] = k + np.clip(frac, 0.0, 1.0)
                escaped.flat[idx] = True
            pq = prev_q
            pq[act] = q
            prev_q = pq
    return z, time, escaped


# ---------------------------------------------------------------------------
# Colour
# ---------------------------------------------------------------------------

def _hsv_to_rgb(h, s, v):
    h = np.mod(h, 1.0) * 6.0
    i = np.floor(h).astype(int) % 6
    f = h - np.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def srgb_to_linear(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def phase_rgb(W, enhanced=False, phase_lines=12, modulus=None):
    """Display (sRGB) colours of the phase of W on the colour wheel.

    Hue 0 (red) is the positive reals, turning through yellow, green,
    cyan, blue, magenta as the argument increases.  `enhanced` darkens a
    sawtooth in log2|modulus| (contours at every doubling) and in the
    phase (rays every 2 pi / phase_lines), after Wegert."""
    with np.errstate(all='ignore'):
        hue = np.mod(np.angle(W) / TAU, 1.0)
        hue = np.where(np.isfinite(hue), hue, 0.0)
        v = np.ones(W.shape)
        if enhanced:
            mod = np.abs(W) if modulus is None else modulus
            lm = np.log2(np.where(mod > 0, mod, 1e-300))
            lm = np.where(np.isfinite(lm), lm, 0.0)
            v = v * (0.72 + 0.28 * (lm - np.floor(lm)))
            if phase_lines > 0:
                ph = hue * phase_lines
                v = v * (0.80 + 0.20 * (ph - np.floor(ph)))
        return _hsv_to_rgb(hue, np.full(W.shape, 0.92), v)


def height_rgb(H):
    """A perceptually ordered ramp (dark blue -> teal -> yellow)."""
    stops = np.array([[0.10, 0.10, 0.35], [0.15, 0.45, 0.60],
                      [0.30, 0.70, 0.45], [0.95, 0.85, 0.30]])
    lo, hi = float(np.min(H)), float(np.max(H))
    t = (H - lo) / ((hi - lo) or 1.0) * (len(stops) - 1)
    i = np.clip(np.floor(t).astype(int), 0, len(stops) - 2)
    f = (t - i)[..., None]
    return stops[i] * (1.0 - f) + stops[i + 1] * f


# ---------------------------------------------------------------------------
# Heights and mesh
# ---------------------------------------------------------------------------

def _box_blur(H, passes):
    for _ in range(int(passes)):
        P = np.pad(H, 1, mode='edge')
        H = (P[:-2, :-2] + P[:-2, 1:-1] + P[:-2, 2:] +
             P[1:-1, :-2] + P[1:-1, 1:-1] + P[1:-1, 2:] +
             P[2:, :-2] + P[2:, 1:-1] + P[2:, 2:]) / 9.0
    return H


def landscape_height(F, mode='MODULUS', limit=4.0):
    """Unit-normalised height of f's values: [0, 1] or [-1, 1]."""
    limit = max(float(limit), 1e-9)
    with np.errstate(all='ignore'):
        if mode == 'MODULUS':
            h = np.abs(F)
            h = np.where(np.isnan(h), limit, h)
            return np.clip(h, 0.0, limit) / limit
        if mode == 'LOG_MODULUS':
            h = np.log(np.abs(F))
            h = np.where(np.isnan(h), limit, h)
            return np.clip(h, -limit, limit) / limit
        if mode in ('REAL', 'IMAG'):
            h = F.real if mode == 'REAL' else F.imag
            h = np.where(np.isfinite(h), h, np.sign(np.nan_to_num(h)) * limit)
            return np.clip(h, -limit, limit) / limit
    return np.zeros(F.shape)


def grid_mesh(H, extent_re, extent_im, base=0.0):
    """Vertices and faces of the height field, optionally closed into a
    printable slab.

    H is (ny, nx) in model units.  The footprint is scaled so its longer
    side is 2 and centred on the origin.  With base > 0 the boundary is
    dropped to a floor `base` below the lowest point and capped, giving a
    closed 2-manifold.  Returns (verts, faces, face_material, n_top)."""
    ny, nx = H.shape
    big = max(extent_re, extent_im)
    sx, sy = extent_re / big, extent_im / big
    xs = np.linspace(-sx, sx, nx)
    ys = np.linspace(-sy, sy, ny)
    X, Y = np.meshgrid(xs, ys)
    verts = np.column_stack([X.ravel(), Y.ravel(), H.ravel()])
    idx = np.arange(nx * ny).reshape(ny, nx)
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[1:, :-1].ravel()
    faces = [list(q) for q in np.column_stack([a, b, c, d]).tolist()]
    mats = [0] * len(faces)
    n_top = len(verts)
    if base > 0.0:
        loop = np.concatenate([idx[0, :], idx[1:, -1], idx[-1, -2::-1],
                               idx[-2:0:-1, 0]])
        floor = float(H.min()) - base
        bot = verts[loop].copy()
        bot[:, 2] = floor
        b0 = len(verts)
        verts = np.vstack([verts, bot])
        L = len(loop)
        for k in range(L):
            t0, t1 = int(loop[k]), int(loop[(k + 1) % L])
            u0, u1 = b0 + k, b0 + (k + 1) % L
            faces.append([t0, u0, u1, t1])
            mats.append(1)
        faces.append([b0 + k for k in range(L - 1, -1, -1)])
        mats.append(1)
    return verts, faces, mats, n_top


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

# Every preset is a complete settings dict; the operator copies it onto
# its properties.  Keys absent here keep the operator defaults.
PRESETS = {
    'GAMMA': dict(
        label="Gamma Landscape",
        desc="Jahnke and Emde's landscape of |Gamma(z)|: spikes at the "
             "poles 0, -1, -2, ..., a valley along the real axis",
        mode='LANDSCAPE', function='GAMMA', center_re=-0.5, center_im=0.0,
        extent_re=9.0, extent_im=6.0, height_mode='MODULUS',
        height_limit=6.0, coloring='ENHANCED'),
    'ZETA': dict(
        label="Riemann Zeta",
        desc="log|zeta(s)| up the critical strip: a ramp rising to the "
             "left, the pole at 1, and the nontrivial zeros at 1/2 + "
             "14.13i, 21.02i, 25.01i and 30.42i as a row of pits",
        mode='LANDSCAPE', function='ZETA', center_re=0.5, center_im=16.0,
        extent_re=7.0, extent_im=32.0, height_mode='LOG_MODULUS',
        height_limit=4.0, coloring='ENHANCED'),
    'RATIONAL': dict(
        label="Rational Function",
        desc="A rational function with simple and double zeros and two "
             "poles, on a logarithmic height scale",
        mode='LANDSCAPE', function='RATIONAL', center_re=0.0, center_im=0.0,
        extent_re=6.0, extent_im=6.0, height_mode='LOG_MODULUS',
        height_limit=3.0, coloring='ENHANCED'),
    'ESSENTIAL': dict(
        label="Essential Singularity",
        desc="exp(1/z) near its essential singularity: log|f| = Re(1/z) "
             "is a dipole of a peak and a pit",
        mode='LANDSCAPE', function='ESSENTIAL', center_re=0.0,
        center_im=0.0, extent_re=2.0, extent_im=2.0,
        height_mode='LOG_MODULUS', height_limit=4.0, coloring='ENHANCED'),
    'NEWTON': dict(
        label="Newton Basins",
        desc="Cayley's problem: Newton's method for z^3 - 1, coloured by "
             "the root each point finds, height by the steps it takes",
        mode='NEWTON', function='POWER', degree=3, center_re=0.0,
        center_im=0.0, extent_re=4.0, extent_im=4.0, relax_re=1.0,
        relax_im=0.0, iterations=40, dyn_height='TIME', coloring='PHASE',
        smoothing=1),
    'TWELVE_CYCLE': dict(
        label="Twelve-Cycle Newton",
        desc="Relaxed Newton for z^3 - 1 + w with complex step "
             "(w + w^2)/2: every root repels and almost every point falls "
             "onto a ring of twelve (after Edholm, 'Samael, Before the "
             "Fall', JMM 2027)",
        mode='NEWTON', function='CUSTOM', expression="z^3 - 1 + 0.975+1.008i",
        center_re=0.0, center_im=0.0, extent_re=4.0, extent_im=4.0,
        relax_re=0.4547805, relax_im=1.4868, iterations=500,
        dyn_height='TIME', coloring='PHASE', smoothing=1),
    'MANDELBROT': dict(
        label="Mandelbrot Set",
        desc="The parameter plane of z^2 + c: bounded orbits coloured by "
             "the phase of their last point, escaping ones by escape time",
        mode='ESCAPE', family='QUADRATIC', degree=2, plane='PARAMETER',
        constant_re=0.0, constant_im=0.0, center_re=-0.6, center_im=0.0,
        extent_re=3.0, extent_im=2.6, iterations=200, dyn_height='TIME',
        coloring='PHASE', smoothing=1),
    'JULIA': dict(
        label="Julia Set",
        desc="The filled Julia set of z^2 - 0.123 + 0.745i, Douady's "
             "rabbit: three-lobed interiors meeting at every junction",
        mode='ESCAPE', family='QUADRATIC', degree=2, plane='DYNAMICAL',
        constant_re=-0.123, constant_im=0.745, center_re=0.0,
        center_im=0.0, extent_re=3.2, extent_im=2.4, iterations=300,
        dyn_height='TIME', coloring='PHASE', smoothing=1),
    'SINE_FAMILY': dict(
        label="Sine Family",
        desc="The parameter plane of sin z + c from z0 = 0 (after Edholm, "
             "'Sinus Occasus', JMM 2027)",
        mode='ESCAPE', family='SINE', plane='PARAMETER', constant_re=0.0,
        constant_im=0.0, center_re=0.0, center_im=0.0, extent_re=7.0,
        extent_im=7.0, iterations=300, dyn_height='TIME', coloring='PHASE',
        smoothing=1),
}
PRESET_ITEMS = [(k, v['label'], v['desc']) for k, v in PRESETS.items()]


# ---------------------------------------------------------------------------
# The whole build
# ---------------------------------------------------------------------------

def _period_report(conv, period):
    """'97.0% settled: period 12 on 96.8%' -- what Newton's orbits did."""
    settled = period > 0
    if not np.any(settled):
        return "no orbit settled"
    vals, counts = np.unique(period[settled], return_counts=True)
    top = int(vals[np.argmax(counts)])
    share = 100.0 * counts.max() / period.size
    if top == 1:
        return f"{100.0 * conv.mean():.1f}% of points converged to a root"
    return (f"{100.0 * settled.mean():.1f}% settled; period {top} on "
            f"{share:.1f}% (no root is attracting)")


def build_landscape(mode='LANDSCAPE', function='GAMMA', expression="z^3 - 1",
                    degree=3, family='QUADRATIC', plane='PARAMETER',
                    constant=0j, center=-0.5 + 0j, extent_re=9.0,
                    extent_im=6.0, resolution=256, height_mode='MODULUS',
                    height_limit=6.0, dyn_height='TIME', relax=1.0 + 0j,
                    iterations=40, coloring='ENHANCED', phase_lines=12,
                    height_scale=0.6, smoothing=0, invert=False, base=0.0):
    """Sample, colour and mesh a complex landscape.

    Returns a dict with verts (N,3), faces, face_material, colors (N,3
    linear RGB, one per vertex) and a short report string."""
    Z = sample_grid(complex(center), extent_re, extent_im, resolution)
    report = ""
    if mode == 'LANDSCAPE':
        f, _ = make_function(function, degree, expression)
        with np.errstate(all='ignore'):
            F = f(Z)
        H = landscape_height(F, height_mode, height_limit)
        if coloring in ('PHASE', 'ENHANCED'):
            rgb = phase_rgb(F, enhanced=(coloring == 'ENHANCED'),
                            phase_lines=phase_lines)
        else:
            rgb = None
        finite = np.isfinite(F)
        report = f"{int(np.sum(~finite))} pole samples"
    elif mode == 'NEWTON':
        f, df = make_function(function, degree, expression)
        step_scale = 1e-3 * max(extent_re, extent_im)
        zf, T, conv, per = newton_field(f, df, Z, relax=complex(relax),
                                   iterations=iterations,
                                   step_scale=step_scale)
        H = _dyn_height(dyn_height, zf, T, iterations)
        if coloring in ('PHASE', 'ENHANCED'):
            rgb = phase_rgb(zf)
            if coloring == 'ENHANCED':
                shade = 1.0 - 0.6 * np.sqrt(np.clip(T / max(T.max(), 1e-9),
                                                    0, 1))
                rgb = rgb * shade[..., None]
            rgb[~np.isfinite(zf)] = 0.05
        else:
            rgb = None
        report = _period_report(conv, per)
    else:
        zf, T, esc = escape_field(family, Z, plane=plane,
                                  constant=complex(constant),
                                  degree=degree, expr=expression,
                                  iterations=iterations)
        if dyn_height == 'TIME':
            H = np.log1p(T) / math.log1p(max(iterations, 1))
        else:
            H = _dyn_height(dyn_height, zf, T, iterations)
            H = np.where(esc, 0.0, H)
        if coloring in ('PHASE', 'ENHANCED'):
            rgb = phase_rgb(zf)
            ramp = 0.06 + 0.5 * np.sqrt(np.clip(T / max(iterations, 1), 0, 1))
            if coloring == 'PHASE':
                ramp = np.full(T.shape, 0.04)
            rgb[esc] = ramp[esc][:, None] * np.array([1.0, 1.0, 1.05])
        else:
            rgb = None
        report = f"{100.0 * (1.0 - esc.mean()):.1f}% of points bounded"

    H = np.nan_to_num(H, nan=0.0, posinf=1.0, neginf=-1.0)
    if invert:
        H = -H
    H = _box_blur(H, smoothing) * float(height_scale)
    if coloring == 'HEIGHT' or rgb is None:
        rgb = height_rgb(H) if coloring == 'HEIGHT' else \
            np.full(H.shape + (3,), 0.8)

    verts, faces, mats, n_top = grid_mesh(H, extent_re, extent_im, base)
    # centre vertically and keep the whole object inside the 2 m cube
    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())
    verts[:, 2] -= 0.5 * (zmin + zmax)
    ext = float((verts.max(axis=0) - verts.min(axis=0)).max())
    if ext > 2.0:
        verts *= 2.0 / ext
    colors = np.full((len(verts), 3), 0.18)
    colors[:n_top] = srgb_to_linear(rgb.reshape(-1, 3))
    return dict(verts=verts, faces=faces, face_material=mats, colors=colors,
                shape=H.shape, report=report)


def _dyn_height(kind, zf, T, iterations):
    if kind == 'TIME':
        return T / max(float(np.max(T)), 1e-9)
    if kind == 'PHASE':
        h = np.mod(np.angle(zf) / TAU, 1.0)
        return np.where(np.isfinite(h), h, 0.0)
    return np.zeros(T.shape)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _edge_use(faces):
    cnt = {}
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            e = (a, b) if a < b else (b, a)
            cnt[e] = cnt.get(e, 0) + 1
    return cnt


def _selftest():
    # 1. Newton for z^3 - 1 finds the three cube roots from almost
    #    everywhere, and each basin's phase is its root's argument.
    f, df = make_function('POWER', 3)
    Z = sample_grid(0j, 4.0, 4.0, 120)
    zf, T, conv, per = newton_field(f, df, Z, iterations=60)
    if conv.mean() < 0.97:
        raise AssertionError(f"Newton z^3-1 converged on only "
                             f"{conv.mean():.3f} of the grid")
    roots = np.exp(2j * np.pi * np.arange(3) / 3)
    dist = np.min(np.abs(zf[conv][:, None] - roots[None, :]), axis=1)
    if float(dist.max()) > 1e-8:
        raise AssertionError("Newton z^3-1 converged off the cube roots")
    # numeric derivative path gives the same basins
    fz, _ = make_function('CUSTOM', expr="z^3 - 1")
    zf2, _, conv2, _ = newton_field(fz, None, Z, iterations=60)
    agree = np.mean(np.abs(zf2 - zf)[conv & conv2] < 1e-6)
    if agree < 0.995:
        raise AssertionError(f"numeric-derivative Newton disagrees "
                             f"({agree:.3f})")
    print(f"newton z^3-1: {100 * conv.mean():.1f}% converged to the cube "
          f"roots; numeric derivative agrees on {100 * agree:.1f}%")

    # 2. The twelve-cycle configuration: almost every orbit ends on an
    #    attracting cycle of exact period 12 and no root is found.
    p = PRESETS['TWELVE_CYCLE']
    w = 0.975 + 1.008j
    relax = (w + w * w) / 2
    if abs(relax - complex(p['relax_re'], p['relax_im'])) > 1e-6:
        raise AssertionError("twelve-cycle preset relaxation is not "
                             "(w + w^2)/2")
    f, _ = make_function('CUSTOM', expr=p['expression'])
    Z = sample_grid(0j, 4.0, 4.0, 60)
    zf, T12, conv, per = newton_field(f, None, Z, relax=relax,
                                      iterations=500)
    good = np.isfinite(zf)
    z = zf[good]
    with np.errstate(all='ignore'):
        orbit = [z]
        for _ in range(12):
            zz = orbit[-1]
            fv = f(zz)
            orbit.append(zz - relax * fv / _numeric_derivative(f, zz))
    back = np.abs(orbit[12] - orbit[0]) < 1e-6
    short = np.zeros(z.shape, dtype=bool)
    for k in (1, 2, 3, 4, 6):
        short |= np.abs(orbit[k] - orbit[0]) < 1e-6
    frac12 = float(np.mean(back & ~short))
    if frac12 < 0.9:
        raise AssertionError(f"only {frac12:.3f} of orbits are on a "
                             f"12-cycle")
    if conv.mean() > 0.02:
        raise AssertionError("twelve-cycle Newton should find no root")
    # the engine's own period detection agrees with the direct check
    det12 = float(np.mean(per == 12))
    if det12 < 0.9:
        raise AssertionError(f"period detection found 12 on only "
                             f"{det12:.3f} of points")
    # and settling time is a real relief, not a constant: basin interiors
    # settle fast, the fractal borders slowly
    settled_T = T12[per == 12]
    spread = float(np.percentile(settled_T, 95) - np.percentile(settled_T, 5))
    if spread < 2.0:
        raise AssertionError(f"twelve-cycle settling time is nearly flat "
                             f"(5-95% spread {spread:.2f} steps)")
    # plain Newton reports period 1 wherever it converged
    Zc = sample_grid(0j, 4.0, 4.0, 40)
    fp, dfp = make_function('POWER', 3)
    _, _, cv, pp = newton_field(fp, dfp, Zc, iterations=60)
    if np.any(pp[cv] != 1):
        raise AssertionError("converged Newton orbits should have period 1")
    print(f"twelve-cycle Newton: {100 * frac12:.1f}% of orbits on a cycle "
          f"of exact period 12 (detected {100 * det12:.1f}%); settling "
          f"time spans {spread:.1f} steps")

    # 3. Escape time: the Mandelbrot set's area (about 1.5066) from a
    #    coarse grid, and the known members / non-members.
    Z = sample_grid(-0.5 + 0j, 3.0, 3.0, 300)
    _, T, esc = escape_field('QUADRATIC', Z, iterations=300)
    cell = (3.0 / (Z.shape[1] - 1)) * (3.0 / (Z.shape[0] - 1))
    area = float((~esc).sum()) * cell
    if abs(area - 1.5066) > 0.06:
        raise AssertionError(f"Mandelbrot area estimate {area:.4f}")
    pts = np.array([0j, -1 + 0j, -2 + 0j, 0.25 + 0j, 1 + 0j, 0.5j + 0.5])
    _, _, e = escape_field('QUADRATIC', pts.reshape(1, -1), iterations=500)
    if list(e.ravel()) != [False, False, False, False, True, True]:
        raise AssertionError(f"Mandelbrot membership wrong: {e.ravel()}")
    esc_t = T[esc]
    if np.any(esc_t < 0) or np.any(esc_t > 300):
        raise AssertionError("escape time out of range")
    print(f"mandelbrot: area {area:.4f} (true 1.5066), membership OK")

    # sine family: c = 0 keeps z0 = 0 fixed; a large imaginary c escapes
    _, _, e = escape_field('SINE', np.array([[0j, 3j]]), iterations=100)
    if list(e.ravel()) != [False, True]:
        raise AssertionError("sine family membership wrong")

    # 4. Landscape heights: Gamma has no zeros, so |Gamma| stays well
    #    above 0 away from its poles; zeta's zero gives a floor sample.
    Z = sample_grid(0.5 + 14.134725141734693j, 0.0, 0.0, 2)
    H = landscape_height(special.zeta(Z), 'MODULUS', 3.0)
    if float(H.max()) > 1e-6:
        raise AssertionError("zeta zero did not touch the floor")
    H = landscape_height(np.array([np.inf, 0.0, np.nan]), 'MODULUS', 2.0)
    if list(H) != [1.0, 0.0, 1.0]:
        raise AssertionError(f"pole clipping wrong: {H}")

    # 5. Every preset builds a finite mesh inside the 2 m cube; a base
    #    closes it into a manifold with Euler characteristic 2.
    for key, p in PRESETS.items():
        kw = {k: v for k, v in p.items() if k not in ('label', 'desc')}
        kw['center'] = complex(kw.pop('center_re', 0), kw.pop('center_im', 0))
        kw['relax'] = complex(kw.pop('relax_re', 1), kw.pop('relax_im', 0))
        kw['constant'] = complex(kw.pop('constant_re', 0),
                                 kw.pop('constant_im', 0))
        kw['iterations'] = min(kw.get('iterations', 40), 120)
        for base in (0.0, 0.15):
            out = build_landscape(resolution=48, base=base, **kw)
            V, F = out['verts'], out['faces']
            if not np.all(np.isfinite(V)) or not np.all(
                    np.isfinite(out['colors'])):
                raise AssertionError(f"{key}: non-finite output")
            if np.any(out['colors'] < 0) or np.any(out['colors'] > 1):
                raise AssertionError(f"{key}: colour out of range")
            lo, hi = V.min(axis=0), V.max(axis=0)
            if float((hi - lo).max()) > 2.0 + 1e-9 or \
                    float(np.abs(hi + lo).max()) > 1e-9:
                raise AssertionError(f"{key}: not centred in the 2 m cube "
                                     f"({lo}, {hi})")
            if abs(float((hi - lo)[:2].max()) - 2.0) > 1e-9:
                raise AssertionError(f"{key}: footprint is not 2 m across")
            if base > 0:
                uses = _edge_use(F)
                if any(n != 2 for n in uses.values()):
                    raise AssertionError(f"{key}: base slab not closed")
                chi = len(V) - len(uses) + len(F)
                if chi != 2:
                    raise AssertionError(f"{key}: slab chi {chi}, want 2")
        print(f"{key:13s} builds: {len(V)} verts, closed slab chi 2  "
              f"[{out['report']}]")

    # 6. Wall faces face outward: the signed volume of the slab is
    #    positive (faces counter-clockwise seen from outside).
    out = build_landscape(resolution=24, base=0.2)
    V, F = out['verts'], out['faces']
    vol = 0.0
    for f in F:
        a = V[f[0]]
        for k in range(1, len(f) - 1):
            vol += float(np.dot(a, np.cross(V[f[k]], V[f[k + 1]]))) / 6.0
    if vol <= 0:
        raise AssertionError(f"slab is inside out (volume {vol:.4f})")
    print(f"slab orientation: volume {vol:.4f} > 0")

    try:
        make_function('CUSTOM', expr="z +")
    except ExprError:
        pass
    else:
        raise AssertionError("bad custom expression accepted")
    print("RESULT: OK")
