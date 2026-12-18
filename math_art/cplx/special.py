# Special functions of a complex variable, vectorised over NumPy arrays.
#
# Blender ships NumPy but not SciPy or mpmath, so the two transcendental
# functions the complex-landscape generator needs -- Euler's Gamma
# function and Riemann's zeta function -- are implemented here directly,
# accurate to roughly 1e-12 over the region a landscape ever shows.
#
# Gamma uses Lanczos's approximation (g = 7, nine coefficients) on the
# right half-plane and Euler's reflection formula
#
#     Gamma(z) Gamma(1 - z) = pi / sin(pi z)
#
# on the left, so the poles at 0, -1, -2, ... come out as genuine
# overflows rather than approximation artefacts.
#
# Zeta uses Peter Borwein's accelerated alternating series for
# Re(s) >= 1/2.  It sums the Dirichlet eta function
#
#     eta(s) = sum_{k >= 1} (-1)^(k-1) / k^s = (1 - 2^(1-s)) zeta(s)
#
# with weights d_k chosen from Chebyshev polynomials, so n terms give an
# error of order (3 + sqrt 8)^-n, degraded by exp(pi |t| / 2) high on
# the critical strip; the number of terms is therefore picked from the
# largest |Im s| in the request.  Left of the critical line the
# functional equation
#
#     zeta(s) = 2^s pi^(s-1) sin(pi s / 2) Gamma(1 - s) zeta(1 - s)
#
# reflects the evaluation back into Re(s) > 1/2.
#
# References:
# - Bernhard Riemann, "Ueber die Anzahl der Primzahlen unter einer
#   gegebenen Grösse", Monatsberichte der Berliner Akademie, 1859 --
#   the analytic continuation and the functional equation.
# - Peter Borwein, "An efficient algorithm for the Riemann zeta
#   function", in Constructive, Experimental, and Nonlinear Analysis,
#   CMS Conference Proceedings 27, 2000, 29-34 -- the accelerated
#   alternating series (his Algorithm 2).
# - Cornelius Lanczos, "A precision approximation of the gamma
#   function", SIAM Journal on Numerical Analysis, Series B, 1, 1964,
#   86-96.

import math

import numpy as np

_LANCZOS_G = 7.0
_LANCZOS_P = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _gamma_right(z):
    """Lanczos Gamma for Re(z) >= 1/2 (z complex ndarray)."""
    z = z - 1.0
    x = np.full(z.shape, _LANCZOS_P[0], dtype=complex)
    for i, p in enumerate(_LANCZOS_P[1:], start=1):
        x = x + p / (z + i)
    t = z + _LANCZOS_G + 0.5
    # exp of a log keeps |t^(z+1/2)| from overflowing before e^-t cancels it
    return _SQRT_2PI * np.exp((z + 0.5) * np.log(t) - t) * x


def gamma(z):
    """Euler's Gamma function on a complex array (or scalar).

    Poles at the non-positive integers return complex infinity."""
    z = np.asarray(z, dtype=complex)
    out = np.empty(z.shape, dtype=complex)
    with np.errstate(all='ignore'):
        right = z.real >= 0.5
        if np.any(right):
            out[right] = _gamma_right(z[right])
        left = ~right
        if np.any(left):
            zl = z[left]
            out[left] = np.pi / (np.sin(np.pi * zl) * _gamma_right(1.0 - zl))
    return out


def _borwein_weights(n):
    """d_0 .. d_n of Borwein's Algorithm 2, as floats.

    d_k = n sum_{i=0}^{k} (n+i-1)! 4^i / ((n-i)! (2i)!), built by the
    term ratio so no factorial is ever formed."""
    term = 1.0                       # i = 0: n (n-1)! / n! = 1
    d = [term]
    for i in range(1, n + 1):
        term *= 4.0 * (n + i - 1) * (n - i + 1) / ((2 * i) * (2 * i - 1))
        d.append(d[-1] + term)
    return np.array(d)


def _terms_for(tmax, digits=14):
    """Borwein term count for a request whose largest |Im s| is tmax."""
    need = digits * math.log(10.0) + 0.5 * math.pi * tmax + math.log(2.0 + 2.0 * tmax)
    return int(min(400, max(20, math.ceil(need / math.log(3.0 + math.sqrt(8.0))) + 4)))


def _zeta_right(s):
    """zeta(s) for Re(s) >= 1/2 by Borwein's alternating series."""
    tmax = float(np.max(np.abs(s.imag))) if s.size else 0.0
    n = _terms_for(tmax)
    d = _borwein_weights(n)
    dn = d[-1]
    acc = np.zeros(s.shape, dtype=complex)
    for k in range(n):
        coef = (-1.0) ** k * (d[k] - dn) / dn
        acc = acc + coef * np.exp(-s * math.log(k + 1.0))
    eta = -acc
    return eta / (1.0 - np.exp((1.0 - s) * math.log(2.0)))


def zeta(s):
    """Riemann's zeta function on a complex array (or scalar).

    The pole at s = 1 returns a huge or infinite value; trivial zeros at
    -2, -4, ... come out exact to rounding through the sine factor."""
    s = np.asarray(s, dtype=complex)
    out = np.empty(s.shape, dtype=complex)
    with np.errstate(all='ignore'):
        right = s.real >= 0.5
        if np.any(right):
            out[right] = _zeta_right(s[right])
        left = ~right
        if np.any(left):
            sl = s[left]
            ref = _zeta_right(1.0 - sl)
            out[left] = (np.exp(sl * math.log(2.0))
                         * np.exp((sl - 1.0) * math.log(math.pi))
                         * np.sin(0.5 * math.pi * sl)
                         * gamma(1.0 - sl) * ref)
    return out


def _selftest():
    def close(a, b, tol, what):
        a = complex(np.asarray(a).ravel()[0])
        if abs(a - b) > tol * max(1.0, abs(b)):
            raise AssertionError(f"{what}: got {a}, expected {b}")

    # Gamma: integers, half-integers, a complex value, the reflection side
    close(gamma(5.0), 24.0, 1e-12, "Gamma(5)")
    close(gamma(0.5), math.sqrt(math.pi), 1e-12, "Gamma(1/2)")
    close(gamma(-0.5), -2.0 * math.sqrt(math.pi), 1e-12, "Gamma(-1/2)")
    close(gamma(1 + 1j), 0.4980156681183560 - 0.1549498283018106j, 1e-12,
          "Gamma(1+i)")
    # functional equation Gamma(z+1) = z Gamma(z) on a scattered sample
    rng = np.random.default_rng(1)
    z = rng.uniform(-4, 4, 200) + 1j * rng.uniform(-4, 4, 200)
    rel = np.abs(gamma(z + 1) - z * gamma(z)) / np.abs(z * gamma(z))
    if float(np.max(rel)) > 1e-10:
        raise AssertionError(f"Gamma recurrence off by {float(np.max(rel)):.2e}")
    if np.isfinite(gamma(-3.0)).all() and abs(complex(gamma(-3.0))) < 1e12:
        raise AssertionError("Gamma should have a pole at -3")
    print("gamma: values, reflection and recurrence OK")

    # Zeta: special values and the first nontrivial zeros
    close(zeta(2.0), math.pi ** 2 / 6.0, 1e-12, "zeta(2)")
    close(zeta(3.0), 1.2020569031595942, 1e-12, "zeta(3)")
    close(zeta(0.0), -0.5, 1e-12, "zeta(0)")
    close(zeta(-1.0), -1.0 / 12.0, 1e-12, "zeta(-1)")
    if abs(complex(zeta(-2.0))) > 1e-12:
        raise AssertionError("zeta(-2) should be a trivial zero")
    for t in (14.134725141734693, 21.022039638771555, 25.010857580145688,
              30.424876125859513, 49.773832477672302):
        v = abs(complex(zeta(0.5 + 1j * t)))
        if v > 1e-8:
            raise AssertionError(f"zeta(1/2 + {t} i) = {v:.2e}, expected a zero")
    # the two branches agree across Re s = 1/2
    s = 0.5 + 1j * np.linspace(-40, 40, 81)
    a = zeta(s + 1e-9)
    b = zeta(s - 1e-9)
    if float(np.max(np.abs(a - b))) > 1e-6:
        raise AssertionError("zeta branches disagree across the critical line")
    # Schwarz reflection: zeta(conj s) = conj zeta(s)
    s = rng.uniform(-6, 6, 100) + 1j * rng.uniform(-30, 30, 100)
    if float(np.max(np.abs(zeta(np.conj(s)) - np.conj(zeta(s))))) > 1e-9 * \
            float(np.max(np.abs(zeta(s)))):
        raise AssertionError("zeta fails Schwarz reflection")
    print("zeta: special values, five zeros, branch seam and reflection OK")
    print("RESULT: OK")
