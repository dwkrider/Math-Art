# The pinwheel tiling.
#
# Part of the Math Art Pattern Engine (`math_art/patterns/`).  Python +
# numpy only -- no `bpy` -- so it imports and self-tests headlessly.
#
# The tile is the right triangle with legs 1 and 2.  Dropping the
# altitude from the right angle to the hypotenuse cuts it into two
# triangles similar to it: one with hypotenuse 1 (scale 1/sqrt5) and one
# with hypotenuse 2 (scale 2/sqrt5).  Joining the midpoints of the
# larger one cuts it into four copies at half its size, so the whole
# triangle is five copies at scale 1/sqrt5.  Repeating the subdivision
# and inflating by sqrt5 gives the pinwheel tiling of Conway and Radin.
#
# The child at the centre of the four is turned through 180 degrees and
# the altitude piece through an angle whose tangent is 1/2, an
# irrational multiple of pi.  So the tiles appear in infinitely many
# orientations -- uniformly distributed on the circle in the limit --
# which is what sets the pinwheel apart from Penrose-style tilings with
# finitely many.
#
# Each tile carries Burkholder's label A..E for its place in its
# parent: A at the acute vertex, B at the right angle, C the altitude
# piece, D the mirror of A touching the hypotenuse, E the mirror of B
# beside C.  Painting by label (or by the parent's label) is how his
# "Unexpected Beauty" patterns and the UK Math Lab quilt colour it.
#
# References:
# - Charles Radin, "The pinwheel tilings of the plane", Annals of
#   Mathematics 139 (1994), 661-702 -- the tiling, after a construction
#   of John H. Conway, and its infinitely many orientations.
# - David G. Burkholder, "Unexpected Beauty Hidden in Radin-Conway's
#   Pinwheel Tiling", Bridges 2015, 383-386 -- the subdivision labels
#   A..E and colourings by label.

import numpy as np

LABELS = "ABCDE"


def _children(tri):
    """Subdivide (P, R, Q): P the acute vertex (opposite the short
    leg), R the right angle, Q the other vertex.  Returns five
    (label_index, (P, R, Q)) children at scale 1/sqrt5."""
    P, R, Q = tri
    d = Q - P
    D = P + d * (np.dot(R - P, d) / np.dot(d, d))   # altitude foot
    mPD, mDR, mPR = (P + D) / 2, (D + R) / 2, (P + R) / 2
    # the larger piece (P, D, R) is cut along the median from the
    # midpoint of PR to D into two isosceles triangles, and each of
    # those along its axis into a mirror pair (A, D) and (E, B)
    return [(0, (P, mPD, mPR)),          # A: at the acute vertex
            (1, (mPR, mDR, R)),          # B: at the right angle
            (2, (R, D, Q)),              # C: the altitude piece
            (3, (D, mPD, mPR)),          # D: mirror of A, on the hypotenuse
            (4, (mPR, mDR, D))]          # E: mirror of B, beside C


def pinwheel_tiles(generations):
    """The pinwheel patch after `generations` subdivisions of one
    triangle, inflated so every tile has legs 1 and 2.  Returns a list
    of (handedness, label, parent_label, points) with points a (3, 2)
    array (P, R, Q) and labels 0..4 for A..E (-1 at the top)."""
    s = 5.0 ** (0.5 * generations)
    top = (np.array([0.0, 0.0]), np.array([2.0 * s, 0.0]),
           np.array([2.0 * s, 1.0 * s]))
    level = [(-1, -1, top)]
    for _ in range(int(generations)):
        nxt = []
        for lab, _plab, tri in level:
            for clab, child in _children(tri):
                nxt.append((clab, lab, child))
        level = nxt
    out = []
    for lab, plab, (P, R, Q) in level:
        u, v = R - P, Q - P
        hand = 0 if u[0] * v[1] - u[1] * v[0] > 0 else 1
        out.append((hand, lab, plab, np.array([P, R, Q])))
    return out


def orientations(tiles, nd=6):
    """The distinct directions (mod 2 pi, rounded) of the long legs."""
    out = set()
    for _h, _l, _p, T in tiles:
        u = T[1] - T[0]
        out.add(round(float(np.arctan2(u[1], u[0]) % (2 * np.pi)), nd))
    return out


def _area(T):
    u, v = T[1] - T[0], T[2] - T[0]
    return 0.5 * abs(u[0] * v[1] - u[1] * v[0])


def _selftest():
    ok = True

    # 1. Five children at scale 1/sqrt5: each has exactly a fifth of
    #    the parent's area and legs in ratio 2:1 with a right angle.
    top = (np.array([0.0, 0.0]), np.array([2.0, 0.0]),
           np.array([2.0, 1.0]))
    kids = _children(top)
    bad = []
    for lab, (P, R, Q) in kids:
        a, b = np.linalg.norm(R - P), np.linalg.norm(Q - R)
        if abs(a - 2 / 5 ** 0.5) > 1e-12 or abs(b - 1 / 5 ** 0.5) > 1e-12:
            bad.append(f"{LABELS[lab]} legs {a:.4f},{b:.4f}")
        if abs(np.dot(P - R, Q - R)) > 1e-12:
            bad.append(f"{LABELS[lab]} not right-angled")
        if abs(_area((P, R, Q)) - 0.2) > 1e-12:
            bad.append(f"{LABELS[lab]} area")
    good = not bad
    ok &= good
    print(f"pinwheel: 5 children, legs 2/sqrt5 and 1/sqrt5, area 1/5 "
          f"{'OK' if good else 'FAIL ' + ' '.join(bad)}")

    # 2. The children cover the parent exactly once: every sample point
    #    inside the parent lies in exactly one child.
    rng = np.random.default_rng(1)
    miss = 0
    for _ in range(4000):
        a, b = rng.random(2)
        if a + b > 1:
            a, b = 1 - a, 1 - b
        x = top[0] + a * (top[1] - top[0]) + b * (top[2] - top[0])
        n = 0
        for _l, T in kids:
            T = np.array(T)
            M = np.column_stack([T[1] - T[0], T[2] - T[0]])
            u, v = np.linalg.solve(M, x - T[0])
            if u > 1e-9 and v > 1e-9 and u + v < 1 - 1e-9:
                n += 1
        if n != 1:
            miss += 1
    good = miss < 10                   # points on internal edges only
    ok &= good
    print(f"pinwheel: children tile the parent ({miss}/4000 samples on "
          f"edges) {'OK' if good else 'FAIL'}")

    # 3. Orientations keep multiplying (Radin: infinitely many), tile
    #    count is 5^g, every tile has legs 1 and 2, and both hands occur.
    counts = []
    for g in range(1, 6):
        tiles = pinwheel_tiles(g)
        counts.append(len(orientations(tiles)))
        if len(tiles) != 5 ** g:
            ok = False
    tiles = pinwheel_tiles(4)
    legs = all(abs(np.linalg.norm(T[1] - T[0]) - 2) < 1e-9 and
               abs(np.linalg.norm(T[2] - T[1]) - 1) < 1e-9
               for _h, _l, _p, T in tiles)
    hands = {h for h, _l, _p, _T in tiles}
    good = (all(b > a for a, b in zip(counts, counts[1:])) and legs and
            hands == {0, 1})
    ok &= good
    print(f"pinwheel: orientations by generation {counts}, unit legs, "
          f"both hands {'OK' if good else 'FAIL'}")

    print("RESULT:", "OK" if ok else "FAIL")
    if not ok:
        raise AssertionError("pinwheel self-test failed")
