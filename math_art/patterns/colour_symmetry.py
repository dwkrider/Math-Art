# Colour symmetry: perfect colourings of the wallpaper groups and of the
# hyperbolic triangle groups.
#
# Part of the Math Art Pattern Engine (`math_art/patterns/`).  Python +
# numpy only -- no `bpy` -- so it imports and self-tests headlessly.
#
# A colouring of a symmetric pattern is PERFECT when every symmetry of
# the pattern carries each colour class onto a colour class: the group
# permutes the colours.  Such colourings are exactly the actions of the
# group G on a finite set of colours, i.e. homomorphisms G -> S_k.  A
# transitive one is the action on the left cosets of a subgroup H of
# index k: the copy of the motif placed by the group element g is given
# the colour gH.  The subgroup H is the colour-preserving subgroup; its
# conjugacy class fixes the colouring up to relabelling the colours,
# and two subgroups of the same type placed differently in G give
# genuinely different patterns.
#
# Wallpaper groups.  G is infinite, but every subgroup of index k
# contains e*L for some e <= k, where L is the translation lattice: the
# lattice part of H has index at most k in L, so its exponent e is at
# most k, and e*L is invariant under the point group, hence lies in
# every conjugate of H.  So the index-k subgroups of G are found in the
# finite quotients Q_m = G / mL (order m^2 |P|), m = 1..k.  Elements of
# Q_m are (t mod m, c): a lattice vector in lattice coordinates and a
# coset of the translations, multiplied exactly in integers as
#
#     T(t1) C1 . T(t2) C2 = T(t1 + L1 t2 + s(c1,c2)) C(c1 c2),
#
# with L1 the linear part of C1 written in the lattice basis and
# C1 C2 = T(s) C(c1 c2) the coset product table.  The subgroups of
# order |Q_m| / k are enumerated by adding one element at a time to a
# subgroup and closing, then reduced to conjugacy classes.  Each
# subgroup is itself a wallpaper group, and `classify` names its
# orbifold from its rotations, mirrors and glides.
#
# Hyperbolic triangle groups.  The (p, q, r) reflection group has the
# presentation <r0, r1, r2 | ri^2, (r0 r1)^p, (r1 r2)^q, (r0 r2)^r>, so
# a homomorphism to S_k is a triple of involutions satisfying the three
# order relations, found by direct search.  The rotation subgroup has
# <a, b | a^p, b^q, (ab)^r> with a = r0 r1, b = r1 r2, which gives the
# chiral colourings that only the rotations respect.  A face centred at
# a corner of the fundamental triangle is coloured by a colour its
# stabilizer fixes, carried round by the image of the group element.
#
# References:
# - Branko Grunbaum and G. C. Shephard, "Tilings and Patterns",
#   W. H. Freeman, 1987, chapter 8 -- perfect colourings of plane
#   patterns and tilings.
# - Ma. Louise Antonette N. De Las Penas, "On the Construction of
#   Colored Plane Crystallographic Patterns", Bridges 2001, pp. 181-191
#   -- colourings from the cosets of a subgroup of index k.
# - Glenn R. Laigo, Ia Kristine D. Puzon and Ma. Louise Antonette N. De
#   Las Penas, "Coxeter Groups in Colored Tilings and Patterns", Bridges
#   2008, pp. 311-318 -- colourings of triangle-group tilings.
# - Douglas Dunham, "Artistic Patterns in Hyperbolic Geometry", Bridges
#   1999, pp. 239-249 -- coloured hyperbolic motif patterns.
# - John H. Conway, Heidi Burgiel and Chaim Goodman-Strauss, "The
#   Symmetries of Things", A K Peters, 2008 -- orbifold names.
# - JMM 2027 Art Exhibition: Bulatov, "Escher's Butterflies in Four /
#   Seven Colors" (one subgroup placed several ways); Dunham and Shier,
#   "Hyperbolic (5,4) Fish" (a perfect 5-colouring of [5,4]+).

from functools import lru_cache
from itertools import permutations, product
from math import gcd

import numpy as np

from .groups import FRIEZE_NAMES, FRIEZE_ORDER, frieze_group, wallpaper_group

MAX_COLOURS = 8


# --------------------------------------------------------------------
# Wallpaper groups: exact integer arithmetic modulo a sublattice
# --------------------------------------------------------------------

class WallpaperArith:
    """A wallpaper group as (lattice vector, coset) pairs.  Group
    elements are T(B t) C_c with t integer (lattice coordinates).

    `group`, when given, is the group itself as (b1, b2, cosets) -- a
    generator's own lattice and coset representatives -- so its copies
    T(i b1 + j b2) C_c are coloured in its own indexing; otherwise the
    table in `groups` for the signature `sig` is used."""

    def __init__(self, sig, group=None):
        b1, b2, cosets = group if group is not None else wallpaper_group(sig)
        self.sig = sig
        self.B = np.column_stack([np.asarray(b1, float),
                                  np.asarray(b2, float)])
        self.Binv = np.linalg.inv(self.B)
        self.cosets = [np.asarray(c, float) for c in cosets]
        self.P = len(self.cosets)
        self.lin = []                       # linear parts, lattice basis
        for C in self.cosets:
            L = self.Binv @ C[:2, :2] @ self.B
            Li = np.rint(L).astype(int)
            if not np.allclose(L, Li, atol=1e-6):
                raise ValueError("coset not integral on the lattice")
            self.lin.append(Li)
        self.det = [int(round(np.linalg.det(C[:2, :2])))
                    for C in self.cosets]
        self.ident = next(c for c, C in enumerate(self.cosets)
                          if np.allclose(C, np.eye(3)))
        self.cprod = np.zeros((self.P, self.P), int)
        self.cshift = np.zeros((self.P, self.P, 2), int)
        for a in range(self.P):
            for b in range(self.P):
                s, c = self.decode(self.cosets[a] @ self.cosets[b])
                self.cprod[a, b] = c
                self.cshift[a, b] = s

    def decode(self, M, tol=1e-6):
        """(t, c) with M = T(B t) C_c, t an integer lattice vector."""
        for c, C in enumerate(self.cosets):
            X = M @ np.linalg.inv(C)
            if not np.allclose(X[:2, :2], np.eye(2), atol=tol):
                continue
            t = self.Binv @ X[:2, 2]
            ti = np.rint(t)
            if np.allclose(t, ti, atol=tol):
                return ti.astype(int), c
        raise ValueError("matrix is not in the group")

    def matrix(self, t, c):
        M = np.eye(3)
        M[:2, 2] = self.B @ np.asarray(t, float)
        return M @ self.cosets[c]


class Quotient:
    """The finite group Q_m = G / mL with its multiplication table.
    Element index e = (a*m + b)*P + c for t = (a, b) mod m."""

    def __init__(self, arith, m):
        self.A, self.m, P = arith, m, arith.P
        n = m * m * P
        self.n = n
        idx = np.arange(n)
        self.c = idx % P
        ab = idx // P
        self.t = np.column_stack([ab // m, ab % m])
        lin = np.array(arith.lin)                       # (P, 2, 2)
        t1 = self.t[:, None, :]                         # (n, 1, 2)
        t2 = self.t[None, :, :]                         # (1, n, 2)
        L1 = lin[self.c][:, None, :, :]                 # (n, 1, 2, 2)
        moved = np.einsum('ijkl,ijl->ijk', np.broadcast_to(
            L1, (n, n, 2, 2)), np.broadcast_to(t2, (n, n, 2)))
        c1, c2 = self.c[:, None], self.c[None, :]
        tt = (t1 + moved + arith.cshift[c1, c2]) % m
        cc = arith.cprod[c1, c2]
        self.mul = (tt[..., 0] * m + tt[..., 1]) * P + cc
        self.e = self.index((0, 0), arith.ident)
        self.inv = np.argmax(self.mul == self.e, axis=1)

    def index(self, t, c):
        m = self.m
        return ((int(t[0]) % m) * m + int(t[1]) % m) * self.A.P + int(c)


def _closure(mul, start, gens, cap):
    """The subgroup generated by the subgroup `start` and `gens`, or
    None once it grows past `cap` elements."""
    have = set(start)
    queue = list(start)
    i = 0
    while i < len(queue):
        x = queue[i]
        i += 1
        for s in gens:
            y = int(mul[x, s])
            if y not in have:
                have.add(y)
                queue.append(y)
                if len(have) > cap:
                    return None
    return frozenset(have)


def _subgroups_of_order(Q, target):
    """Every subgroup of Q of exactly `target` elements."""
    mul = Q.mul
    start = frozenset([Q.e])
    if target == 1:
        return [start]
    found, seen = [], set()
    stack = [(start, ())]
    while stack:
        H, gens = stack.pop()
        Harr = np.fromiter(H, int)
        covered = set()
        for g in range(Q.n):
            if g in H or g in covered:
                continue
            covered.update(int(x) for x in mul[Harr, g])   # coset Hg
            K = _closure(mul, H, gens + (g,), target)
            if K is None or target % len(K) or K in seen:
                continue
            seen.add(K)
            if len(K) == target:
                found.append(K)
            else:
                stack.append((K, gens + (g,)))
    return found


def _canonical_conjugate(Q, H):
    Harr = np.fromiter(H, int)
    best = None
    for x in range(Q.n):
        conj = tuple(sorted(int(v) for v in
                            Q.mul[Q.mul[x, Harr], Q.inv[x]]))
        if best is None or conj < best:
            best = conj
    return best


def _contains_lattice(Q, H, d):
    ident = Q.A.ident
    return (Q.index((d, 0), ident) in H and
            Q.index((0, d), ident) in H)


class Colouring:
    """One perfect colouring: the colour-preserving subgroup H of index
    k in the wallpaper group, held in the quotient Q_m."""

    def __init__(self, Q, H, k):
        self.Q, self.H, self.k = Q, frozenset(H), k
        Harr = np.fromiter(sorted(self.H), int)
        label = -np.ones(Q.n, int)
        nxt = 0
        for g in [Q.e] + list(range(Q.n)):
            if label[g] < 0:
                label[Q.mul[g, Harr]] = nxt     # the left coset gH
                nxt += 1
        self.label = label
        # the group family names its own subgroups (frieze or wallpaper)
        self.signature = getattr(Q.A, 'classify', classify)(Q, self.H)

    def colour(self, i, j, c):
        """Colour of the copy placed by T(i b1 + j b2) C_c."""
        return int(self.label[self.Q.index((i, j), c)])

    def permutation(self, t, c):
        """How the group element T(B t) C_c permutes the colours."""
        Q = self.Q
        s = Q.index(t, c)
        perm = [0] * self.k
        for g in range(Q.n):
            perm[self.label[g]] = int(self.label[Q.mul[s, g]])
        return tuple(perm)


@lru_cache(maxsize=64)
def wallpaper_colourings(sig, k):
    """Every perfect k-colouring of the wallpaper group `sig`, one per
    conjugacy class of index-k subgroups, sorted by subgroup type."""
    return _colourings(WallpaperArith(sig), Quotient, k, SIG_ORDER)


def group_colourings(b1, b2, cosets, k):
    """Every perfect k-colouring of the wallpaper group generated by the
    lattice (b1, b2) and the coset representatives `cosets` -- a
    generator's own presentation of its group (the isohedral tilings).
    Colour of the copy T(i b1 + j b2) cosets[c] is `.colour(i, j, c)`."""
    return _colourings(WallpaperArith(None, (b1, b2, cosets)), Quotient,
                       k, SIG_ORDER)


def _colourings(arith, quotient, k, sig_order):
    """The index-k subgroups of a crystallographic group, one per
    conjugacy class, found in the quotients G / mL for m = 1..k (the
    argument at the top of this module holds for any lattice rank)."""
    if not 1 <= k <= MAX_COLOURS:
        raise ValueError("colours must be 1..%d" % MAX_COLOURS)
    out, keys = [], set()
    for m in range(1, k + 1):
        Q = quotient(arith, m)
        if Q.n % k:
            continue
        divisors = [d for d in range(1, m) if m % d == 0]
        for H in _subgroups_of_order(Q, Q.n // k):
            if any(_contains_lattice(Q, H, d) for d in divisors):
                continue                        # already found at m = d
            key = (m, _canonical_conjugate(Q, H))
            if key in keys:
                continue
            keys.add(key)
            out.append(Colouring(Q, key[1], k))
    order = {s: i for i, s in enumerate(sig_order)}
    out.sort(key=lambda col: (order.get(col.signature, 99), col.Q.m,
                              sorted(col.H)))
    return tuple(out)


SIG_ORDER = ['*632', '632', '*442', '4*2', '442', '*333', '3*3', '333',
             '*2222', '2*22', '22*', '22x', '2222', '**', '*x', 'xx', 'o']


# --------------------------------------------------------------------
# Frieze groups: the same construction on a rank-1 lattice
# --------------------------------------------------------------------
#
# A frieze group is T(Z) x (its point group), so its index-k subgroups
# contain mZ for some m <= k exactly as for the wallpaper groups, and
# live in the finite quotient F / mZ of order m |P|.  The quotient keeps
# the wallpaper interface -- `t` carries a second coordinate that is
# always 0 -- so the subgroup search, the conjugacy reduction and
# `Colouring` are shared unchanged.

class FriezeArith:
    """A frieze group as (lattice step, coset) pairs: T(t, 0) C_c."""

    def __init__(self, name):
        self.sig = name
        self.cosets = [np.asarray(c, float) for c in frieze_group(name)]
        self.P = len(self.cosets)
        self.sx = [int(round(C[0, 0])) for C in self.cosets]
        self.ident = next(c for c, C in enumerate(self.cosets)
                          if np.allclose(C, np.eye(3)))
        self.cprod = np.zeros((self.P, self.P), int)
        self.cshift = np.zeros((self.P, self.P), int)
        for a in range(self.P):
            for b in range(self.P):
                t, c = self.decode(self.cosets[a] @ self.cosets[b])
                self.cprod[a, b] = c
                self.cshift[a, b] = t

    def decode(self, M, tol=1e-6):
        """(t, c) with M = T(t, 0) C_c, t an integer step."""
        for c, C in enumerate(self.cosets):
            X = M @ np.linalg.inv(C)
            if not np.allclose(X[:2, :2], np.eye(2), atol=tol):
                continue
            if abs(X[1, 2]) > tol:
                continue
            ti = round(X[0, 2])
            if abs(X[0, 2] - ti) < tol:
                return int(ti), c
        raise ValueError("matrix is not in the frieze group")

    def matrix(self, t, c):
        M = np.eye(3)
        M[0, 2] = float(t)
        return M @ self.cosets[c]

    def classify(self, Q, H):
        """The frieze type of the subgroup H, as its orbifold."""
        return FRIEZE_NAMES[classify_frieze(Q, H)][1]


class FriezeQuotient:
    """F / mZ with its multiplication table.  Element index
    e = (t mod m) * P + c."""

    def __init__(self, arith, m):
        self.A, self.m, P = arith, m, arith.P
        n = m * P
        self.n = n
        idx = np.arange(n)
        self.c = idx % P
        tx = idx // P
        self.t = np.column_stack([tx, np.zeros(n, int)])
        sx = np.asarray(arith.sx)
        c1, c2 = self.c[:, None], self.c[None, :]
        tt = (tx[:, None] + sx[c1] * tx[None, :]
              + arith.cshift[c1, c2]) % m
        self.mul = tt * P + arith.cprod[c1, c2]
        self.e = self.index((0, 0), arith.ident)
        self.inv = np.argmax(self.mul == self.e, axis=1)

    def index(self, t, c):
        return (int(t[0]) % self.m) * self.A.P + int(c)


def classify_frieze(Q, H):
    """Which of the seven frieze types the subgroup H is (its key in
    FRIEZE_ORDER), from the linear parts it contains and whether its
    flips across the axis are mirrors or only glides."""
    A = Q.A
    lin = set()
    for e in H:
        C = A.cosets[int(Q.c[e])]
        lin.add((int(round(C[0, 0])), int(round(C[1, 1]))))
    # the translation period of H: the steps it holds, modulo m
    steps = [int(Q.t[e][0]) for e in H if int(Q.c[e]) == A.ident]
    tau = Q.m
    for t in steps:
        tau = gcd(tau, t)
    # a flip y -> -y in H is a mirror when its shift along the axis is
    # a multiple of the period, else it is a glide
    mirror = False
    for e in H:
        C = A.cosets[int(Q.c[e])]
        if (int(round(C[0, 0])), int(round(C[1, 1]))) != (1, -1):
            continue
        shift = (int(Q.t[e][0]) + C[0, 2]) % tau
        if min(shift, tau - shift) < 1e-6:
            mirror = True
    if lin == {(1, 1)}:
        return 'p1'
    if lin == {(1, 1), (-1, -1)}:
        return 'p2'
    if lin == {(1, 1), (-1, 1)}:
        return 'p1m1'
    if lin == {(1, 1), (1, -1)}:
        return 'p11m' if mirror else 'p11g'
    return 'p2mm' if mirror else 'p2mg'


FRIEZE_SIG_ORDER = [FRIEZE_NAMES[k][1] for k in reversed(FRIEZE_ORDER)]


@lru_cache(maxsize=64)
def frieze_colourings(name, k):
    """Every perfect k-colouring of the frieze group `name` (a key of
    FRIEZE_ORDER, e.g. 'p2mg'), one per conjugacy class of index-k
    subgroups, sorted by subgroup type."""
    return _colourings(FriezeArith(name), FriezeQuotient, k,
                       FRIEZE_SIG_ORDER)


# --------------------------------------------------------------------
# Naming a subgroup: which of the 17 is it?
# --------------------------------------------------------------------

def _lifts(Q, H, window):
    """Cartesian matrices of the elements of H lifted to G, for lattice
    offsets m*u with u in [-window, window]^2."""
    A, m = Q.A, Q.m
    out = []
    for e in H:
        t, c = Q.t[e], int(Q.c[e])
        for u in product(range(-window, window + 1), repeat=2):
            out.append((A.matrix(t + m * np.array(u), c), c))
    return out


def classify(Q, H):
    """The orbifold signature of the wallpaper group H (a subgroup of
    the quotient Q containing mL)."""
    A = Q.A
    rots = {}
    reflective = False
    for e in H:
        c = int(Q.c[e])
        if A.det[c] < 0:
            reflective = True
            continue
        L = A.cosets[c][:2, :2]
        ang = np.arctan2(L[1, 0], L[0, 0])
        if abs(ang) > 1e-6:
            n = int(round(2 * np.pi / abs(ang)))
            rots[n] = True
    n = max(rots) if rots else 1
    if not reflective:
        return {1: 'o', 2: '2222', 3: '333', 4: '442', 6: '632'}[n]
    if n == 6:
        return '*632'
    trans = {tuple(Q.t[e]) for e in H if int(Q.c[e]) == A.ident}
    mirrors, essential = [], False
    for M, c in _lifts(Q, H, 2):
        if A.det[c] > 0:
            continue
        a = M[:2, 2]
        w = M[:2, :2] @ a + a                   # M^2 = T(w)
        if np.allclose(w, 0.0, atol=1e-7):
            vals, vecs = np.linalg.eigh(M[:2, :2])
            d = vecs[:, np.argmax(vals)]
            mirrors.append((a / 2.0, d))
            continue
        v = A.Binv @ (w / 2.0)                  # the glide vector
        vi = np.rint(v)
        if not (np.allclose(v, vi, atol=1e-7) and
                tuple(int(x) % Q.m for x in vi) in trans):
            essential = True
    if not mirrors:
        return '22x' if n == 2 else 'xx'
    if n == 1:
        return '*x' if essential else '**'
    dirs = []
    for _p, d in mirrors:
        ang = np.arctan2(d[1], d[0]) % np.pi
        if not any(min(abs(ang - x), np.pi - abs(ang - x)) < 1e-6
                   for x in dirs):
            dirs.append(ang)
    if n == 2 and len(dirs) == 1:
        return '22*'
    off = False
    for M, c in _lifts(Q, H, 1):
        if A.det[c] < 0:
            continue
        L = M[:2, :2]
        ang = np.arctan2(L[1, 0], L[0, 0])
        if abs(ang) < 1e-6 or int(round(2 * np.pi / abs(ang))) != n:
            continue
        x = np.linalg.solve(np.eye(2) - L, M[:2, 2])   # the centre
        on = any(abs(d[0] * (x - p)[1] - d[1] * (x - p)[0]) < 1e-6
                 for p, d in mirrors)
        if not on:
            off = True
            break
    return {2: ('2*22', '*2222'), 3: ('3*3', '*333'),
            4: ('4*2', '*442')}[n][0 if off else 1]


# --------------------------------------------------------------------
# Permutations and the hyperbolic triangle groups
# --------------------------------------------------------------------

def _compose(a, b):
    """a o b: apply b, then a."""
    return tuple(a[x] for x in b)


def _inverse(a):
    out = [0] * len(a)
    for i, x in enumerate(a):
        out[x] = i
    return tuple(out)


def _order(a):
    seen, o = set(), 1
    for i in range(len(a)):
        if i in seen:
            continue
        n, j = 0, i
        while j not in seen:
            seen.add(j)
            j = a[j]
            n += 1
        o = o * n // gcd(o, n)
    return o


def _transitive(gens, k):
    reach, stack = {0}, [0]
    while stack:
        x = stack.pop()
        for g in gens:
            if g[x] not in reach:
                reach.add(g[x])
                stack.append(g[x])
    return len(reach) == k


def _fixed(gens, k):
    """The colours every permutation in `gens` fixes."""
    return [c for c in range(k) if all(g[c] == c for g in gens)]


def _canonical(gens, k):
    """Canonical form of a transitive tuple of permutations under
    simultaneous relabelling of the colours."""
    best = None
    for start in range(k):
        lab, order = {start: 0}, [start]
        i = 0
        while i < len(order):
            x = order[i]
            i += 1
            for g in gens:
                if g[x] not in lab:
                    lab[g[x]] = len(order)
                    order.append(g[x])
        form = tuple(tuple(lab[g[order[i]]] for i in range(k))
                     for g in gens)
        if best is None or form < best:
            best = form
    return best


def _cycle_type_reps(k, divides):
    """One permutation of each cycle type whose order divides
    `divides`."""
    reps, out = set(), []

    def parts(n, mx):
        if n == 0:
            yield ()
            return
        for p in range(min(n, mx), 0, -1):
            for rest in parts(n - p, p):
                yield (p,) + rest
    for part in parts(k, k):
        o = 1
        for p in part:
            o = o * p // gcd(o, p)
        if divides % o:
            continue
        perm, s = list(range(k)), 0
        for p in part:
            for i in range(p):
                perm[s + i] = s + (i + 1) % p
            s += p
        if part not in reps:
            reps.add(part)
            out.append(tuple(perm))
    return out


# Corner index -> its two mirrors (A: 0,1 order p; B: 1,2 q; C: 0,2 r).
CORNER_MIRRORS = ((0, 1), (1, 2), (0, 2))


class TriangleColouring:
    """A perfect colouring of a (p, q, r) triangle-group tiling.

    full mode: images x0, x1, x2 of the three reflections.
    chiral:    images a, b of the rotations r0 r1 and r1 r2.
    base[cidx] is the colour of the face centred at corner cidx."""

    def __init__(self, k, gens, chiral, corners):
        self.k, self.gens, self.chiral = k, gens, chiral
        if chiral:
            a, b = gens
            ab = _compose(a, b)
            ident = tuple(range(k))
            self.pair = {(0, 1): a, (1, 0): _inverse(a),
                         (1, 2): b, (2, 1): _inverse(b),
                         (0, 2): ab, (2, 0): _inverse(ab),
                         (0, 0): ident, (1, 1): ident, (2, 2): ident}
            stab = {0: (a,), 1: (b,), 2: (ab,)}
        else:
            x = gens
            stab = {ci: (x[mi], x[mj])
                    for ci, (mi, mj) in enumerate(CORNER_MIRRORS)}
        # whole tiles: the face centred at corner ci takes a colour its
        # stabilizer fixes; split tiles (no corners) colour each piece
        # by its own group element, starting from colour 0
        self.base = {ci: 0 for ci in range(3)}
        for ci in corners:
            fx = _fixed(stab[ci], k)
            self.base[ci] = fx[0] if fx else None

    def image(self, word, corner=None):
        """The permutation of a reflection word.  In chiral mode an odd
        word is first made even by a mirror through `corner`, which
        fixes that face's centre."""
        k = self.k
        p = tuple(range(k))
        if not self.chiral:
            for i in word:
                p = _compose(p, self.gens[i])
            return p
        w = list(word)
        if len(w) % 2:
            w.append(CORNER_MIRRORS[corner][0])
        for t in range(0, len(w), 2):
            p = _compose(p, self.pair[(w[t], w[t + 1])])
        return p

    def colour(self, word, corner):
        return self.image(word, corner)[self.base[corner]]


@lru_cache(maxsize=64)
def triangle_colourings(p, q, r, k, chiral=False, corners=(0,)):
    """Every perfect k-colouring of the (p, q, r) triangle group (or of
    its rotation subgroup when `chiral`), up to relabelling.  Each face
    centred at a corner in `corners` must keep a colour of its own;
    with no corners the colouring is of the pieces a tile splits into
    (one per group element), which every homomorphism allows."""
    if not 2 <= k <= 7:
        raise ValueError("hyperbolic colourings take 2..7 colours")
    allp = list(permutations(range(k)))
    found = {}

    def accept(gens, stabs):
        if not _transitive(gens, k):
            return
        if any(not _fixed(s, k) for s in stabs):
            return
        key = _canonical(gens, k)
        if key not in found:
            found[key] = key

    if chiral:
        Bs = [b for b in allp if q % _order(b) == 0]
        for a in _cycle_type_reps(k, p):
            for b in Bs:
                ab = _compose(a, b)
                if r % _order(ab):
                    continue
                st = {0: (a,), 1: (b,), 2: (ab,)}
                accept((a, b), [st[c] for c in corners])
    else:
        inv = [x for x in allp if _order(x) <= 2]
        for x0 in _cycle_type_reps(k, 2):
            for x1 in inv:
                if p % _order(_compose(x0, x1)):
                    continue
                for x2 in inv:
                    if q % _order(_compose(x1, x2)) or \
                            r % _order(_compose(x0, x2)):
                        continue
                    xs = (x0, x1, x2)
                    accept(xs, [(xs[mi], xs[mj]) for mi, mj in
                                (CORNER_MIRRORS[c] for c in corners)])
    return tuple(TriangleColouring(k, g, chiral, corners)
                 for g in sorted(found))


# --------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------

def _sigma(n):
    return sum(d for d in range(1, n + 1) if n % d == 0)


def _selftest():
    from .orbifold import WALLPAPER_NAMES
    ok = True

    # 1. The classifier names every whole group correctly, in the
    #    quotients m = 1 and m = 2.
    bad = []
    for sig in WALLPAPER_NAMES:
        A = WallpaperArith(sig)
        for m in (1, 2):
            Q = Quotient(A, m)
            got = classify(Q, frozenset(range(Q.n)))
            if got != sig.replace('×', 'x'):
                bad.append(f"{sig}/m{m}->{got}")
    good = not bad
    ok &= good
    print(f"colour_symmetry: classifier names all 17 groups "
          f"{'OK' if good else 'FAIL ' + ' '.join(bad)}")

    # 2. p1 = Z^2: its index-k subgroups are the sublattices of index
    #    k, and there are sigma(k) of them (all normal).
    bad = []
    for k in range(1, 7):
        n = len(wallpaper_colourings('o', k))
        if n != _sigma(k):
            bad.append(f"k{k}:{n}!={_sigma(k)}")
    good = not bad
    ok &= good
    print(f"colour_symmetry: p1 has sigma(k) colourings, k = 1..6 "
          f"{'OK' if good else 'FAIL ' + ' '.join(bad)}")

    # 3. Index-2 subgroups are normal, so their number is that of the
    #    nonzero maps G -> Z2: 2^r - 1 with r the 2-rank of G's
    #    abelianisation.  p4m: Z2^3 -> 7; p6: Z6 -> 1; p2: Z2^3 -> 7;
    #    p3: Z3 -> 0; p6m: Z2^2 -> 3.
    want = {'*442': 7, '632': 1, '2222': 7, '333': 0, '*632': 3,
            'o': 3}
    bad = []
    for sig, w in want.items():
        n = len(wallpaper_colourings(sig, 2))
        if n != w:
            bad.append(f"{sig}:{n}!={w}")
    good = not bad
    ok &= good
    print(f"colour_symmetry: index-2 counts match the abelianisations "
          f"{'OK' if good else 'FAIL ' + ' '.join(bad)}")

    # 4. Every colouring really is perfect: on placed copies, every
    #    symmetry permutes the colours consistently (the colour of
    #    s.g depends only on s and the colour of g), and exactly k
    #    colours are used.
    bad = []
    rng = np.random.default_rng(3)
    for sig in ('*442', '4*2', '*632', '22x', '*x', '333'):
        A = WallpaperArith(sig)
        for k in (2, 3, 4):
            for col in wallpaper_colourings(sig, k):
                words = [((i, j), c) for i in range(-3, 4)
                         for j in range(-3, 4) for c in range(A.P)]
                used = {col.colour(t[0], t[1], c) for t, c in words}
                if len(used) != k:
                    bad.append(f"{sig}/{k}:used{len(used)}")
                for _ in range(4):
                    st = rng.integers(-2, 3, 2)
                    sc = int(rng.integers(A.P))
                    S = A.matrix(st, sc)
                    pi = col.permutation(st, sc)
                    for t, c in words[::5]:
                        tt, cc = A.decode(S @ A.matrix(t, c))
                        if col.colour(tt[0], tt[1], cc) != \
                                pi[col.colour(t[0], t[1], c)]:
                            bad.append(f"{sig}/{k}:{col.signature}")
                            break
    good = not bad
    ok &= good
    print(f"colour_symmetry: wallpaper colourings are perfect "
          f"{'OK' if good else 'FAIL ' + ' '.join(bad[:5])}")

    # 5. Subgroup types: p4m's index-2 subgroups include p4, p4g, pmm
    #    and cmm, and each named subgroup really has that index.
    types = sorted(c.signature for c in wallpaper_colourings('*442', 2))
    good = all(t in types for t in ('442', '4*2', '*2222', '2*22'))
    ok &= good
    print(f"colour_symmetry: p4m index-2 subgroups {types} "
          f"{'OK' if good else 'FAIL'}")

    # 6. Frieze groups.  The classifier names each whole group; the
    #    index-2 counts are 2^r - 1 for the 2-rank r of the
    #    abelianisation (p1, p11g: Z -> 1; p1m1, p2, p11m, p2mg:
    #    Z2^2 -> 3; p2mm: Z2^3 -> 7); index k in p1 is the single kZ;
    #    and every colouring is perfect on placed copies.
    bad = []
    want2 = {'p1': 1, 'p11g': 1, 'p1m1': 3, 'p11m': 3, 'p2': 3,
             'p2mg': 3, 'p2mm': 7}
    for name in FRIEZE_ORDER:
        A = FriezeArith(name)
        for m in (1, 2, 3):
            Q = FriezeQuotient(A, m)
            got = classify_frieze(Q, frozenset(range(Q.n)))
            if got != name:
                bad.append(f"{name}/m{m}->{got}")
        n2 = len(frieze_colourings(name, 2))
        if n2 != want2[name]:
            bad.append(f"{name}:k2 {n2}!={want2[name]}")
        for k in (2, 3, 4):
            for col in frieze_colourings(name, k):
                words = [(i, c) for i in range(-6, 7) for c in range(A.P)]
                used = {col.colour(i, 0, c) for i, c in words}
                if len(used) != k:
                    bad.append(f"{name}/{k}:used{len(used)}")
                for st in range(-2, 3):
                    for sc in range(A.P):
                        S = A.matrix(st, sc)
                        pi = col.permutation((st, 0), sc)
                        for i, c in words[::3]:
                            tt, cc = A.decode(S @ A.matrix(i, c))
                            if col.colour(tt, 0, cc) !=                                     pi[col.colour(i, 0, c)]:
                                bad.append(f"{name}/{k}:{col.signature}")
                                break
    for k in range(1, 7):
        if len(frieze_colourings('p1', k)) != 1:
            bad.append(f"p1 k{k}")
    good = not bad
    ok &= good
    print(f"colour_symmetry: frieze classifier, index-2 counts and "
          f"perfect colourings {'OK' if good else 'FAIL ' + ' '.join(bad[:5])}")

    # 7. Hyperbolic.  Split tiles: the (5,4) group has 5-colourings,
    #    both full and chiral (Dunham and Shier's five-colour (5,4)
    #    patterns), and every one satisfies the relations of the
    #    presentation.  Whole tiles: a pentagon cannot keep one of 5
    #    colours (its rotation would be a fixed-point-free 5-cycle), so
    #    there are none; and the checkerboard 2-colouring of faces
    #    exists exactly when q is even.
    bad = []
    for chiral in (False, True):
        cols = triangle_colourings(5, 4, 2, 5, chiral, ())
        if not cols:
            bad.append(f"split none chiral={chiral}")
        if triangle_colourings(5, 4, 2, 5, chiral, (0,)):
            bad.append(f"whole 5 exists chiral={chiral}")
        for col in cols:
            if chiral:
                a, b = col.gens
                rel = (_order(a), _order(b), _order(_compose(a, b)))
                if 5 % rel[0] or 4 % rel[1] or 2 % rel[2]:
                    bad.append(f"rel {rel}")
            else:
                x0, x1, x2 = col.gens
                if any(_order(x) > 2 for x in col.gens) or                         5 % _order(_compose(x0, x1)) or                         4 % _order(_compose(x1, x2)) or                         2 % _order(_compose(x0, x2)):
                    bad.append("relations")
            # a word and its free reduction act the same: r_i r_i = 1
            for w in ((0, 1, 1, 2), (2, 0, 0, 2, 1)):
                red = list(w)
                changed = True
                while changed:
                    changed = False
                    for i in range(len(red) - 1):
                        if red[i] == red[i + 1]:
                            del red[i:i + 2]
                            changed = True
                            break
                if col.colour(w, 0) != col.colour(tuple(red), 0):
                    bad.append(f"reduce {w}")
    for (p_, q_), want in (((5, 4), True), ((7, 3), False),
                           ((6, 4), True), ((4, 5), False)):
        has = bool(triangle_colourings(p_, q_, 2, 2, False, (0,)))
        if has != want:
            bad.append(f"checker {p_},{q_}")
    good = not bad
    ok &= good
    print(f"colour_symmetry: (5,4) 5-colourings "
          f"{len(triangle_colourings(5, 4, 2, 5, False, ()))} full, "
          f"{len(triangle_colourings(5, 4, 2, 5, True, ()))} chiral; "
          f"face checkerboards iff q even "
          f"{'OK' if good else 'FAIL ' + ' '.join(bad[:4])}")

    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("colour_symmetry self-test failed")
