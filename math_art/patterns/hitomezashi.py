# Hitomezashi: patterns of running stitches encoded by two binary words.
#
# Hitomezashi ("one-stitch") sashiko is worked on a square grid.  Every
# vertical and every horizontal line is a single running stitch that
# alternates above and below the cloth one grid step at a time, so each
# line is fixed by one bit: does it start above (1) or below (0)?  A
# whole design is therefore two binary words -- x along the bottom for
# the vertical lines, y up the left side for the horizontal ones.
#
# Two facts make the patterns mathematical objects rather than just
# textures.  At every interior grid point exactly one of the two
# vertical stitch segments and exactly one of the two horizontal ones is
# visible, so every point meets exactly two stitches: the visible
# stitches form disjoint closed loops and border-to-border paths.  And
# because an even number of stitches meets every point, the regions
# between them can be 2-coloured -- crossing a stitch flips the colour.
# Both facts are checked by the self-test.
#
# Symmetry is read two ways and cross-checked: geometrically, by
# applying each symmetry of the square to the stitch set, and from the
# words alone, by Sen and Martinez's Theorem 5.
#
# NumPy only -- no bpy -- so the engine imports and self-tests
# headlessly.
#
# References:
# - Antara Sen and Megan Martinez, "Attainable Symmetry in Generalized
#   Hitomezashi Patterns", Bridges 2024, 227-234 -- the two-word
#   encoding of generalized hitomezashi patterns, the edge-word rule
#   (x' = x or its complement by the parity of the height), the
#   symmetry criteria of Theorem 5 used here, and the nine attainable
#   wallpaper groups.
# - David A. Reimann, "Connections between Hitomezashi Patterns and
#   Truchet Tiling", Bridges 2023.
# - Colin Defant and Noah Kravitz, "Loops and Regions in Hitomezashi
#   Patterns", arXiv:2201.03461 (2022),
#   https://arxiv.org/abs/2201.03461 -- the loop structure of
#   hitomezashi patterns.

import numpy as np

SYMMETRY_NAMES = ('r90', 'r180', 'r270', 'RH', 'RV', 'RD', 'RA')
SYMMETRY_LABELS = {
    'r90': "quarter turn", 'r180': "half turn", 'r270': "three-quarter turn",
    'RH': "horizontal mirror", 'RV': "vertical mirror",
    'RD': "diagonal mirror", 'RA': "antidiagonal mirror",
}


VOWELS = set("aeiouAEIOU")


def parse_word(text):
    """Turn typed text into bits.

    0 and 1 are bits; any other digit counts by parity (odd = 1), so the
    digits of pi or e can be typed straight in; a letter is 1 for a
    vowel and 0 for a consonant, the classic way to stitch a name.
    Spaces and punctuation are skipped.  '0110 1' -> [0, 1, 1, 0, 1]."""
    bits = []
    for ch in str(text):
        if ch.isdigit():
            bits.append(int(ch) % 2)
        elif ch.isalpha():
            bits.append(1 if ch in VOWELS else 0)
    if not bits:
        raise ValueError("a word needs at least one digit or letter")
    return bits


def cyclic(word, length):
    """The word repeated (and cut) to `length` letters."""
    return [word[i % len(word)] for i in range(int(length))]


def random_word(length, seed, density=0.5):
    rng = np.random.default_rng(int(seed))
    return [int(b) for b in (rng.random(int(length)) < density)]


# ---------------------------------------------------------------------------
# Stitches
# ---------------------------------------------------------------------------

def stitches(x, y, torus=False):
    """Visible stitch segments as ((x0, y0), (x1, y1)) integer pairs.

    Flat: vertical line i sits at x = i (i < n = len(x)) and spans y in
    [0, m - 1]; its segment j (from y = j to j + 1) is visible when
    j + x[i] is odd.  Horizontal line j at y = j likewise, segment i
    visible when i + y[j] is odd.  The design is (n - 1) x (m - 1)
    squares, as in Sen and Martinez.

    Torus: coordinates wrap, n x m squares, and n, m must be even so
    the alternation closes up around each circle."""
    n, m = len(x), len(y)
    if torus and (n % 2 or m % 2):
        raise ValueError("a torus needs an even number of lines each way")
    segs = []
    vspan = m if torus else m - 1
    hspan = n if torus else n - 1
    for i in range(n):
        for j in range(vspan):
            if (j + x[i]) % 2 == 1:
                segs.append(((i, j), (i, j + 1)))
    for j in range(m):
        for i in range(hspan):
            if (i + y[j]) % 2 == 1:
                segs.append(((i, j), (i + 1, j)))
    return segs


def components(segs, n=None, m=None, torus=False):
    """Chain the segments into curves.

    Returns a list of (points, closed) with points as integer (x, y)
    pairs in walking order (unwrapped: on a torus a loop may run past
    the edge, and its points keep counting beyond n or m so consecutive
    points stay one step apart)."""
    def key(p):
        return (p[0] % n, p[1] % m) if torus else p
    adj = {}
    for a, b in segs:
        ka, kb = key(a), key(b)
        adj.setdefault(ka, []).append(kb)
        adj.setdefault(kb, []).append(ka)
    used = set()

    def ekey(a, b):
        return (a, b) if a <= b else (b, a)

    def step(cur, nxt):
        # unwrapped successor: nxt is one grid step from cur
        if not torus:
            return nxt
        dx = (nxt[0] - cur[0] + n // 2) % n - n // 2
        dy = (nxt[1] - cur[1] + m // 2) % m - m // 2
        return (cur[0] + dx, cur[1] + dy)

    curves = []
    # open paths first: they start at points of degree 1 (the border)
    starts = [p for p, nb in adj.items() if len(nb) == 1]
    starts += [p for p in adj if len(adj[p]) != 1]
    for s in starts:
        for t in adj[s]:
            if ekey(s, t) in used:
                continue
            pts = [s, step(s, t)]
            used.add(ekey(s, t))
            prev, cur = s, t
            closed = False
            while True:
                nxt = [q for q in adj[cur] if ekey(cur, q) not in used]
                if not nxt:
                    closed = (cur == key(pts[0]) and len(pts) > 2)
                    break
                q = nxt[0]
                used.add(ekey(cur, q))
                pts.append(step(pts[-1], q))
                prev, cur = cur, q
            if closed:
                pts = pts[:-1]
            curves.append((pts, closed))
    return curves


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------

def region_colors(x, y, torus=False):
    """0/1 colour of every grid square, (rows, cols) indexed [j, i].

    Square (i, j) spans [i, i+1] x [j, j+1].  Stepping right across
    vertical line i + 1 at height j flips the colour exactly when that
    stitch is visible, and likewise stepping up.  Every grid point meets
    an even number of stitches, so the result does not depend on the
    route -- the self-test checks both routes agree."""
    n, m = len(x), len(y)
    cols = n if torus else n - 1
    rows = m if torus else m - 1
    C = np.zeros((rows, cols), dtype=int)
    for i in range(1, cols):
        C[0, i] = C[0, i - 1] ^ ((0 + x[i % n]) % 2)
    for j in range(1, rows):
        for i in range(cols):
            C[j, i] = C[j - 1, i] ^ ((i + y[j % m]) % 2)
    return C


def torus_two_colorable(x, y):
    """Whether the regions of the torus pattern can be 2-coloured.

    Walking once around the torus at height j crosses vertical line i
    exactly when j + x[i] is odd.  The colour must come back to itself,
    so for both parities of j that count must be even: with n even this
    holds exactly when x has an even number of 1s -- and likewise y.
    Otherwise the stitches still close into loops, but the regions form
    an odd cycle and no 2-colouring exists."""
    return (len(x) % 2 == 0 and len(y) % 2 == 0 and
            sum(x) % 2 == 0 and sum(y) % 2 == 0)


def coloring_is_consistent(x, y, C, torus=False):
    """Every adjacent pair of squares differs exactly across a stitch."""
    n, m = len(x), len(y)
    rows, cols = C.shape
    for j in range(rows):
        for i in range(cols if torus else cols - 1):
            i2 = (i + 1) % cols
            vis = (j + x[(i + 1) % n]) % 2 == 1
            if (C[j, i] != C[j, i2]) != vis:
                return False
    for j in range(rows if torus else rows - 1):
        j2 = (j + 1) % rows
        for i in range(cols):
            vis = (i + y[(j + 1) % m]) % 2 == 1
            if (C[j, i] != C[j2, i]) != vis:
                return False
    return True


# ---------------------------------------------------------------------------
# Symmetry of a finite design
# ---------------------------------------------------------------------------

def _transform(name, p, W, H):
    x, y = p
    return {
        'r90': (H - y, x), 'r180': (W - x, H - y), 'r270': (y, W - x),
        'RH': (x, H - y), 'RV': (W - x, y), 'RD': (y, x),
        'RA': (H - y, W - x),
    }[name]


def symmetries(x, y):
    """Symmetries of the bounded design, found by moving the stitches."""
    n, m = len(x), len(y)
    W, H = n - 1, m - 1
    segs = {frozenset(s) for s in stitches(x, y)}
    out = []
    for name in SYMMETRY_NAMES:
        if name in ('r90', 'r270', 'RD', 'RA') and W != H:
            continue
        img = {frozenset(_transform(name, p, W, H) for p in s) for s in segs}
        if img == segs:
            out.append(name)
    return out


def _R(a):
    return a[::-1]


def _C(a):
    return [1 - b for b in a]


def symmetries_from_words(x, y):
    """The same symmetries read from the words by Sen and Martinez's
    Theorem 5 (n = |x|, m = |y|)."""
    n, m = len(x), len(y)
    out = []
    quarter = (n == m and n % 2 == 0 and x == _R(x) == y == _R(y))
    if quarter:
        out.append('r90')
    if ((n % 2 == 0 and m % 2 == 0 and x == _R(x) and y == _R(y)) or
            (n % 2 == 1 and m % 2 == 0 and x == _R(x) and y == _R(_C(y))) or
            (n % 2 == 0 and m % 2 == 1 and x == _R(_C(x)) and y == _R(y))):
        out.append('r180')
    if quarter:
        out.append('r270')
    if y == _R(y) and m % 2 == 0:
        out.append('RH')
    if x == _R(x) and n % 2 == 0:
        out.append('RV')
    if n == m and x == y:
        out.append('RD')
    if n == m and ((n % 2 == 0 and x == _R(y)) or
                   (n % 2 == 1 and x == _R(_C(y)))):
        out.append('RA')
    return out


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _mapper(n, m, torus, ratio, relief=0.0):
    """(u, v, h) grid coordinates -> 3-D points, fitting a 2 m cube.

    Flat: the (n-1) x (m-1) design, centred, longer side 2.  Torus: the
    n x m grid wrapped around a torus of major radius R and tube radius
    r = ratio R, h lifting along the outward normal."""
    if not torus:
        W, H = max(n - 1, 1), max(m - 1, 1)
        s = 2.0 / max(W, H)

        def f(u, v, h):
            u, v, h = np.broadcast_arrays(np.asarray(u, float),
                                          np.asarray(v, float),
                                          np.asarray(h, float))
            return np.stack([(u - W / 2.0) * s, (v - H / 2.0) * s, h],
                            axis=-1)
        return f, s
    # leave room for the relief so the outer equator stays within 1
    R = (1.0 - max(relief, 0.0)) / (1.0 + ratio)
    r = ratio * R

    def f(u, v, h):
        u, v, h = np.broadcast_arrays(np.asarray(u, float),
                                      np.asarray(v, float),
                                      np.asarray(h, float))
        a = 2.0 * np.pi * u / n
        b = 2.0 * np.pi * v / m
        rr = r + h
        return np.stack([(R + rr * np.cos(b)) * np.cos(a),
                         (R + rr * np.cos(b)) * np.sin(a),
                         rr * np.sin(b)], axis=-1)
    return f, 2.0 * np.pi * R / n


def region_mesh(x, y, torus=False, relief=0.0, base=0.0, ratio=0.35):
    """The 2-coloured regions as one closed terraced surface.

    Colour-1 squares stand `relief` above colour-0 squares, with vertical
    walls along the stitches between them.  Flat designs get a skirt and
    floor `base` below the low level so the result is a printable solid;
    the torus version is already closed.  Never more than two levels
    meet in a checkerboard, because exactly two stitches meet every
    grid point -- so the walls never pinch into non-manifold edges.

    Returns (verts, faces, face_color) with face_color 0/1 for tops and
    walls (a wall takes the colour of its high side), 2 for the base."""
    n, m = len(x), len(y)
    C = region_colors(x, y, torus)
    rows, cols = C.shape
    f, s = _mapper(n, m, torus, ratio, relief)
    levels = (0.0, relief)                    # relief is in model units
    verts, index = [], {}

    def vid(u, v, lev):
        if relief <= 0.0:
            lev = 0                   # one level: the colours share corners
        key = ((u % n, v % m) if torus else (u, v), lev)
        if key not in index:
            index[key] = len(verts)
            verts.append(f(u, v, levels[lev]))
        return index[key]

    faces, fcol = [], []
    for j in range(rows):
        for i in range(cols):
            c = int(C[j, i])
            faces.append([vid(i, j, c), vid(i + 1, j, c),
                          vid(i + 1, j + 1, c), vid(i, j + 1, c)])
            fcol.append(c)
    if relief > 0.0:
        # walls: between horizontally and vertically adjacent squares
        for j in range(rows):
            for i in range(cols if torus else cols - 1):
                i2 = (i + 1) % cols
                a, b = int(C[j, i]), int(C[j, i2])
                if a == b:
                    continue
                xe = i + 1
                if a == 1:   # high on the left: wall faces +u
                    faces.append([vid(xe, j, 1), vid(xe, j, 0),
                                  vid(xe, j + 1, 0), vid(xe, j + 1, 1)])
                else:
                    faces.append([vid(xe, j + 1, 1), vid(xe, j + 1, 0),
                                  vid(xe, j, 0), vid(xe, j, 1)])
                fcol.append(1)
        for j in range(rows if torus else rows - 1):
            j2 = (j + 1) % rows
            for i in range(cols):
                a, b = int(C[j, i]), int(C[j2, i])
                if a == b:
                    continue
                ye = j + 1
                if a == 1:   # high below: wall faces +v
                    faces.append([vid(i + 1, ye, 1), vid(i + 1, ye, 0),
                                  vid(i, ye, 0), vid(i, ye, 1)])
                else:
                    faces.append([vid(i, ye, 1), vid(i, ye, 0),
                                  vid(i + 1, ye, 0), vid(i + 1, ye, 1)])
                fcol.append(1)
    if not torus and base > 0.0:
        # skirt from each boundary edge's own level down to the floor
        floor = -base
        b0 = len(verts)
        loop = ([(i, 0) for i in range(cols)] +
                [(cols, j) for j in range(rows)] +
                [(i, rows) for i in range(cols, 0, -1)] +
                [(0, j) for j in range(rows, 0, -1)])
        L = len(loop)
        for (u, v) in loop:
            verts.append(f(u, v, floor))

        def cell_of(k):
            (u0, v0), (u1, v1) = loop[k], loop[(k + 1) % L]
            if v0 == v1 == 0:
                return C[0, min(u0, u1)]
            if u0 == u1 == cols:
                return C[min(v0, v1), cols - 1]
            if v0 == v1 == rows:
                return C[rows - 1, min(u0, u1)]
            return C[min(v0, v1), 0]
        for k in range(L):
            lev = int(cell_of(k))
            (u0, v0), (u1, v1) = loop[k], loop[(k + 1) % L]
            top0, top1 = vid(u0, v0, lev), vid(u1, v1, lev)
            faces.append([top0, b0 + k, b0 + (k + 1) % L, top1])
            fcol.append(2)
            # a level change at a boundary corner needs a sliver of wall
        for k in range(L):
            lev_a = int(cell_of((k - 1) % L))
            lev_b = int(cell_of(k))
            if lev_a != lev_b:
                u, v = loop[k]
                lo, hi = vid(u, v, 0), vid(u, v, 1)
                # triangle closing the step between the two skirt panels
                if lev_a == 1:
                    faces.append([hi, lo, b0 + k])
                else:
                    faces.append([lo, hi, b0 + k])
                fcol.append(2)
        faces.append([b0 + k for k in range(L - 1, -1, -1)])
        fcol.append(2)
    return np.array(verts), faces, fcol


def stitch_polylines(x, y, torus=False, lift=0.0, ratio=0.35, relief=0.0):
    """Each stitch curve as an (N, 3) polyline plus its closed flag,
    lifted `lift` above the cloth (mid-wall height for a relief).  Pass
    the region mesh's `relief` so both use the same torus."""
    n, m = len(x), len(y)
    f, _ = _mapper(n, m, torus, ratio, relief)
    out = []
    for pts, closed in components(stitches(x, y, torus), n, m, torus):
        P = np.array(pts, float)
        out.append((f(P[:, 0], P[:, 1], lift), closed, len(pts)))
    return out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _edge_counts(faces):
    cnt = {}
    for fc in faces:
        for k in range(len(fc)):
            a, b = fc[k], fc[(k + 1) % len(fc)]
            e = (a, b) if a < b else (b, a)
            cnt[e] = cnt.get(e, 0) + 1
    return cnt


def _selftest():
    rng = np.random.default_rng(11)

    # 1. every interior grid point meets exactly two stitches, so the
    #    curves are disjoint loops and paths; the 2-colouring is
    #    consistent along every route.
    for trial in range(40):
        n, m = rng.integers(3, 18, 2)
        x = [int(b) for b in rng.integers(0, 2, n)]
        y = [int(b) for b in rng.integers(0, 2, m)]
        deg = {}
        for a, b in stitches(x, y):
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        for (px, py), d in deg.items():
            interior = 0 < px < n - 1 and 0 < py < m - 1
            if interior and d != 2:
                raise AssertionError(f"interior point meets {d} stitches")
            if d > 2:
                raise AssertionError("a point meets more than 2 stitches")
        if not coloring_is_consistent(x, y, region_colors(x, y)):
            raise AssertionError("region 2-colouring inconsistent")
        curves = components(stitches(x, y))
        if sum(len(p) - (0 if c else 1) for p, c in curves) != \
                len(stitches(x, y)):
            raise AssertionError("curves do not use every stitch once")
    print("hitomezashi: two stitches at every interior point, consistent "
          "2-colouring, curves partition the stitches (40 random designs)")

    # 2. closed loops: lengths are 4 mod 8 (Defant and Kravitz)
    lengths = []
    for trial in range(60):
        n, m = rng.integers(6, 30, 2)
        x = [int(b) for b in rng.integers(0, 2, n)]
        y = [int(b) for b in rng.integers(0, 2, m)]
        lengths += [len(p) for p, c in components(stitches(x, y)) if c]
    bad = [L for L in lengths if L % 8 != 4]
    if not lengths or bad:
        raise AssertionError(f"loop lengths not 4 mod 8: {bad[:8]}")
    print(f"hitomezashi: {len(lengths)} closed loops, every length is "
          f"4 mod 8")

    # 3. symmetry: the geometric test agrees with Sen-Martinez Theorem 5
    agree = 0
    for trial in range(400):
        n = int(rng.integers(2, 10))
        m = n if trial % 2 else int(rng.integers(2, 10))
        half = [int(b) for b in rng.integers(0, 2, (n + 1) // 2)]
        x = (half + half[::-1])[:n] if trial % 3 == 0 else \
            [int(b) for b in rng.integers(0, 2, n)]
        y = list(x) if trial % 5 == 0 and m == n else \
            [int(b) for b in rng.integers(0, 2, m)]
        g = symmetries(x, y)
        t = symmetries_from_words(x, y)
        if sorted(g) != sorted(t):
            raise AssertionError(f"x={x} y={y}: geometry {g}, "
                                 f"Theorem 5 {t}")
        agree += bool(g)
    print(f"hitomezashi: geometric symmetry matches Theorem 5 on 400 "
          f"designs ({agree} with nontrivial symmetry)")

    # 4. the paper's Figure 2 example has no symmetry; a palindromic
    #    even square word gives the full dihedral group
    if symmetries(parse_word("11001011"), parse_word("0101011")):
        raise AssertionError("Figure 2 design should have no symmetry")
    w = parse_word("0110")
    if sorted(symmetries(w, w)) != sorted(SYMMETRY_NAMES):
        raise AssertionError("0110/0110 should have all 7 symmetries")

    # 5. torus: 2-colourable exactly when both words have an even
    #    number of 1s; stitches are all closed loops
    for trial in range(200):
        n, m = 2 * rng.integers(2, 10, 2)
        x = [int(b) for b in rng.integers(0, 2, n)]
        y = [int(b) for b in rng.integers(0, 2, m)]
        ok = coloring_is_consistent(x, y, region_colors(x, y, True), True)
        if ok != torus_two_colorable(x, y):
            raise AssertionError(f"torus colourability rule wrong for "
                                 f"x={x} y={y}")
    x, y = cyclic(parse_word("01110"), 20), cyclic(parse_word("0110"), 12)
    if any(not c for _, c in components(stitches(x, y, True), 20, 12,
                                        True)):
        raise AssertionError("torus stitches should all be closed")

    # 6. meshes: flat slab and torus relief are closed 2-manifolds
    for torus, relief, base in ((False, 0.1, 0.1), (True, 0.04, 0.0),
                                (False, 0.0, 0.0)):
        xs = cyclic(parse_word("01110"), 20 if torus else 15)
        ys = cyclic(parse_word("0110"), 12) if torus else             cyclic(parse_word("1011"), 11)
        V, F, col = region_mesh(xs, ys, torus=torus, relief=relief,
                                base=base)
        cnt = _edge_counts(F)
        if any(c > 2 for c in cnt.values()):
            raise AssertionError("region mesh is non-manifold")
        closed = all(c == 2 for c in cnt.values())
        if (relief > 0 and (base > 0 or torus)) and not closed:
            nb = sum(1 for c in cnt.values() if c == 1)
            raise AssertionError(f"solid region mesh has {nb} open edges")
        chi = len(V) - len(cnt) + len(F)
        want = 0 if torus else (2 if closed else 1)
        if chi != want:
            raise AssertionError(f"region mesh chi {chi}, want {want}")
        ext = float(np.ptp(V, axis=0).max())
        if ext > 2.0 + 1e-9:
            raise AssertionError(f"mesh {ext:.3f} across, over 2")
        # outward orientation of the closed solids: positive volume
        if closed:
            vol = 0.0
            for fc in F:
                a = V[fc[0]]
                for k in range(1, len(fc) - 1):
                    vol += float(np.dot(a, np.cross(V[fc[k]],
                                                    V[fc[k + 1]])))
            if vol <= 0:
                raise AssertionError("closed region mesh is inside out")
        print(f"hitomezashi mesh ({'torus' if torus else 'flat'}, relief "
              f"{relief}): {len(V)} verts, chi {chi}"
              f"{', closed' if closed else ''}")

    for bad_word in ("", " -,."):
        try:
            parse_word(bad_word)
        except ValueError:
            continue
        raise AssertionError(f"'{bad_word}' should be rejected")
    for text, want in (("01 10", [0, 1, 1, 0]), ("3.1415", [1, 1, 0, 1, 1]),
                       ("Ada", [1, 0, 1])):
        if parse_word(text) != want:
            raise AssertionError(f"parse_word({text!r}) != {want}")
    print("RESULT: OK")
