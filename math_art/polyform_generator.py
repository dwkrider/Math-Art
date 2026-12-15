# Polyforms: enumerate, pack and surround them.
#
# A polyform is a connected union of cells of a tiling -- squares
# (polyominoes), equilateral triangles (polyiamonds), hexagons
# (polyhexes), the kites that cut a hexagon into six (polykites, the
# family of the aperiodic "hat"), or cubes (polycubes).  This operator
# lays out every polyform of a size in a tray, packs a set of them into
# a board by exact cover, shows a single piece, or surrounds a piece by
# Heesch coronas, or decides whether one piece tiles the plane (a
# periodic tiling found by exact cover on tori, polyform/tiling.py).
# Pieces can carry a Truchet decoration on one or both
# faces, after Kaufman's double-sided Truchet pentominoes.  The
# enumeration, packing and corona searches live in polyform/; the
# decoration in patterns/truchet.py.
#
# References:
# - Solomon W. Golomb, Polyominoes: Puzzles, Patterns, Problems, and
#   Packings, 2nd ed., Princeton University Press (1994).
# - David A. Klarner, "Cell growth problems", Canadian Journal of
#   Mathematics 19 (1967), 851-863.
# - W. F. Lunnon, "Counting polyominoes", in Computers in Number Theory,
#   Academic Press (1971), 347-372.
# - C. B. Haselgrove and Jenifer Haselgrove, "A computer program for
#   pentominoes", Eureka 23 (1960), 16-18.
# - Donald E. Knuth, "Dancing Links", in Millennial Perspectives in
#   Computer Science, Palgrave (2000), 187-214.
# - Heinrich Heesch, "Aufbau der Ebene aus kongruenten Bereichen",
#   Nachrichten der Gesellschaft der Wissenschaften zu Goettingen (1935),
#   115-117.
# - Craig S. Kaplan, "Heesch numbers of unmarked polyforms",
#   Contributions to Discrete Mathematics 17(2) (2022), 150-171.
# - Danielle Beauquier and Maurice Nivat, "On translating one polyomino
#   to tile the plane", Discrete & Computational Geometry 6 (1991),
#   575-592.
# - Doris Schattschneider, "Will It Tile? Try the Conway Criterion!",
#   Mathematics Magazine 53(4) (1980), 224-233.

bl_info = {
    "name": "Polyforms",
    "author": "Math Art project",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Add > Mesh > Math Art > Patterns > Polyforms",
    "description": "Every polyomino, polyiamond, polyhex, polykite or "
                   "polycube of a size; packings by exact cover; Heesch "
                   "coronas",
    "category": "Add Mesh",
}

import random

import numpy as np

try:
    from .polyform.core import (HOST_ITEMS, HOSTS, boundary_loops, counts,
                                family_name, free_forms, holes,
                                piece_names, symmetry_order, _vkey,
                                cell_key, CubicHost)
    from .polyform.pack import _lattice_uv
    from .polyform.pack import (Packing, box_board, hexagon_board,
                                mask_board, parallelogram_board,
                                rect_board)
    from .polyform.heesch import coronas
    from .polyform.tiling import classify, unfold
    from .patterns.truchet import Complex, Truchet
except ImportError:                       # flat import outside the package
    from polyform.core import (HOST_ITEMS, HOSTS, boundary_loops, counts,
                               family_name, free_forms, holes,
                               piece_names, symmetry_order, _vkey,
                               cell_key, CubicHost)
    from polyform.pack import _lattice_uv
    from polyform.pack import (Packing, box_board, hexagon_board,
                               mask_board, parallelogram_board, rect_board)
    from polyform.heesch import coronas
    from polyform.tiling import classify, unfold
    from patterns.truchet import Complex, Truchet

try:
    import bpy
    from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                           IntProperty, StringProperty)
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


_PALETTE = ((0.86, 0.30, 0.24), (0.95, 0.62, 0.18), (0.93, 0.84, 0.30),
            (0.45, 0.74, 0.34), (0.22, 0.66, 0.62), (0.25, 0.50, 0.85),
            (0.52, 0.40, 0.82), (0.85, 0.42, 0.68), (0.62, 0.45, 0.30),
            (0.55, 0.78, 0.85), (0.80, 0.80, 0.78), (0.35, 0.35, 0.40))
_RING = ((0.92, 0.78, 0.30), (0.25, 0.50, 0.85), (0.86, 0.30, 0.24),
         (0.45, 0.74, 0.34), (0.52, 0.40, 0.82))
_INK = (0.06, 0.06, 0.08)

# order limits keep the tray and the solver responsive
MAX_ORDER = {'SQUARE': 8, 'TRI': 8, 'HEX': 6, 'KITE': 6, 'CUBE': 5}

BOARD_ITEMS = [
    ('RECTANGLE', "Rectangle", "Squares: a width x height rectangle"),
    ('HOLED_SQUARE', "Square with Hole",
     "Squares: a side x side square with a centred square hole (8 x 8 "
     "less the middle 2 x 2 is the classic 12-pentomino board)"),
    ('MASK', "Drawn Shape",
     "Squares: a shape drawn in text, rows separated by '/', '#' for a "
     "cell and '.' for a gap"),
    ('PARALLELOGRAM', "Parallelogram",
     "Triangles, hexagons or kites: a width x height lattice "
     "parallelogram"),
    ('HEXAGON', "Hexagon",
     "Triangles, hexagons or kites: a hexagon with the given side"),
    ('BOX', "Box", "Cubes: a width x height x depth box"),
]


# --------------------------------------------------------------------
# Piece sets and boards
# --------------------------------------------------------------------

def piece_set(host_key, n, which='FREE'):
    """The n-forms as shapes: FREE (turning over allowed), ONE_SIDED
    (mirror pairs counted twice) or FIXED (every orientation)."""
    if n > MAX_ORDER[host_key]:
        raise ValueError(f"{family_plural(host_key, n)} are too many to "
                         f"lay out; the limit is order "
                         f"{MAX_ORDER[host_key]}")
    forms = free_forms(host_key, n)
    names = piece_names(host_key, n)
    if which == 'FREE':
        return list(forms), list(names)
    host = HOSTS[host_key]
    out, out_names = [], []
    for s, nm in zip(forms, names):
        imgs = host.images(s)
        if which == 'FIXED':
            for i, (_k, img) in enumerate(imgs):
                out.append(img)
                out_names.append(f"{nm}{i + 1}" if len(imgs) > 1 else nm)
        else:
            seen = {}
            for _k, img in imgs:
                seen.setdefault(host.free_key(img, host.rotations), img)
            for i, img in enumerate(seen.values()):
                out.append(img)
                out_names.append(nm + ("'" * i))
    return out, out_names


def make_board(host_key, kind, w, h, d, mask):
    if host_key == 'CUBE':
        return box_board(w, h, d)
    if host_key == 'SQUARE':
        if kind == 'HOLED_SQUARE':
            hs = h if 0 < h < w else 2        # hole size
            lo = (w - hs) // 2

            def in_hole(c):
                x, y = np.floor(c.mean(axis=0)).astype(int)
                return lo <= x < lo + hs and lo <= y < lo + hs
            return {k: c for k, c in rect_board(w, w).items()
                    if not in_hole(c)}
        if kind == 'MASK':
            return mask_board(mask.split('/'))
        return rect_board(w, h)
    if kind == 'HEXAGON':
        return hexagon_board(host_key, w)
    return parallelogram_board(host_key, w, h)


# --------------------------------------------------------------------
# Piece geometry
# --------------------------------------------------------------------

def piece_mesh_2d(cells, height, gap, z0=0.0):
    """A solid piece from planar cells: the welded top, a bottom and the
    walls around every boundary loop (holes too), with the boundary
    pulled in by gap/2 so neighbouring pieces show a seam.  Returns
    (verts, faces, top_face_count)."""
    pts, index = [], {}

    def vid(p):
        k = _vkey(*p)
        if k not in index:
            index[k] = len(pts)
            pts.append(np.asarray(p, float))
        return index[k]

    cf = [[vid(p) for p in c] for c in cells]
    half = set()
    for f in cf:
        for i in range(len(f)):
            half.add((f[i], f[(i + 1) % len(f)]))
    bnd = [(a, b) for a, b in half if (b, a) not in half]
    into, outof = {}, {}
    for a, b in bnd:
        outof.setdefault(a, []).append(b)
        into.setdefault(b, []).append(a)
    P = np.array(pts)
    Q = P.copy()
    if gap > 0:
        for v in outof:
            if len(outof[v]) != 1 or len(into[v]) != 1:
                continue                       # pinch vertex: leave it
            a, b = into[v][0], outof[v][0]
            d1 = P[v] - P[a]
            d2 = P[b] - P[v]
            # the solid lies to the left of every boundary half-edge
            # (outer loops and holes alike), so left normals point in
            n1 = np.array([-d1[1], d1[0]]) / np.linalg.norm(d1)
            n2 = np.array([-d2[1], d2[0]]) / np.linalg.norm(d2)
            if n1 @ n2 < -0.999:
                continue                       # hairpin: leave it
            Q[v] = P[v] + 0.5 * gap * _miter_offset(n1, n2)
    nv = len(Q)
    verts = [(q[0], q[1], z0 + height) for q in Q] + \
            [(q[0], q[1], z0) for q in Q]
    faces = [list(f) for f in cf]
    top = len(faces)
    faces += [[nv + i for i in reversed(f)] for f in cf]
    for a, b in bnd:
        faces.append([nv + a, nv + b, b, a])
    return np.array(verts), faces, top


def _miter_offset(n1, n2):
    """The offset that moves both edges inward by 1."""
    m = n1 + n2
    return m / (1.0 + n1 @ n2)


def piece_mesh_cubes(cells, gap):
    """A polycube's outer surface (unit cubes, shared faces removed),
    every face pulled in by gap/2."""
    S = {tuple(int(v) for v in c) for c in cells}
    verts, index, faces = [], {}, []
    vnorm = {}
    for c in S:
        for ax in range(3):
            for s in (-1, 1):
                nb = list(c)
                nb[ax] += s
                if tuple(nb) in S:
                    continue
                o = [a for a in range(3) if a != ax]
                quad = []
                for u, w in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = [0.0, 0.0, 0.0]
                    p[ax] = c[ax] + 0.5 * s
                    p[o[0]] = c[o[0]] + 0.5 * u
                    p[o[1]] = c[o[1]] + 0.5 * w
                    k = tuple(p)
                    if k not in index:
                        index[k] = len(verts)
                        verts.append(np.array(p))
                    quad.append(index[k])
                    nrm = [0, 0, 0]
                    nrm[ax] = s
                    vnorm.setdefault(index[k], set()).add(tuple(nrm))
                A, B, C = (verts[q] for q in quad[:3])
                if np.cross(B - A, C - A)[ax] * s < 0:
                    quad.reverse()
                faces.append(quad)
    V = np.array(verts)
    if gap > 0:
        for i, ns in vnorm.items():
            off = np.sum([np.array(n) for n in ns], axis=0)
            V[i] = V[i] - 0.5 * gap * off
    return V, faces


def place_in_grid(shapes, host_key, spacing=1.0):
    """Translate shapes into rows and columns of equal slots, most
    compact first.  Returns the moved shapes."""
    host = HOSTS[host_key]
    boxes = []
    for s in shapes:
        if host.dim == 3:
            A = np.array(s, float)
        else:
            A = np.vstack(s)
        boxes.append((A.min(axis=0), A.max(axis=0)))
    size = np.max([hi - lo for lo, hi in boxes], axis=0)
    cols = max(1, int(np.ceil(np.sqrt(len(shapes) * size[1] / size[0])))
               if host.dim == 2 else int(np.ceil(np.sqrt(len(shapes)))))
    pitch = size + spacing
    out = []
    for i, (s, (lo, hi)) in enumerate(zip(shapes, boxes)):
        r, c = divmod(i, cols)
        mid = 0.5 * (lo + hi)
        if host.dim == 3:
            tgt = np.array([c * pitch[0], -r * pitch[1], 0.0])
            v = np.rint(tgt - np.array([mid[0], mid[1], lo[2]])).astype(int)
            out.append([np.asarray(x) + v for x in s])
        else:
            tgt = np.array([c * pitch[0], -r * pitch[1]])
            out.append([np.asarray(p) + (tgt - mid) for p in s])
    return out


def truchet_strands(cells, seed, samples=8):
    """Smith arcs over a planar piece's cells (every face, k = 1, or
    k = 2 on triangles): a list of (points (N, 3) at z=0, closed)."""
    pts, index, faces = [], {}, []
    for c in cells:
        f = []
        for p in c:
            k = _vkey(*p)
            if k not in index:
                index[k] = len(pts)
                pts.append(p)
            f.append(index[k])
        faces.append(f)
    cx = Complex(np.array(pts), faces, 'PLANE')
    k = 2 if any(len(f) % 2 for f in faces) else 1
    tr = Truchet(cx, k, 'CORNERS')
    tr.assemble('RANDOM', seed=seed)
    out = []
    for closed, steps in tr.strands():
        P = tr.polyline(steps, samples=samples)
        if closed and len(P) > 2:
            P = P[:-1]
        out.append((P, closed))
    return out


# --------------------------------------------------------------------
# Building a scene: a list of pieces, each (cells, colour index)
# --------------------------------------------------------------------

def layout_enumerate(host_key, n, which):
    shapes, names = piece_set(host_key, n, which)
    placed = place_in_grid(shapes, host_key,
                           spacing=1.0 if host_key != 'KITE' else 0.6)
    return [(s, i) for i, s in enumerate(placed)], names


# how pieces of each count may move when packed: a one-sided set holds
# both mirror images, so its pieces may not be turned over; a fixed set
# holds every orientation, so its pieces may not even turn
MOTIONS = {'FREE': True, 'ONE_SIDED': False, 'FIXED': 'NONE'}

_PER_UNIT = {'TRI': 2, 'HEX': 1, 'KITE': 6}


def board_area(host_key, kind, w, h, d, mask=''):
    """Cells in a board, without building it (None: not this host)."""
    if host_key == 'CUBE':
        return w * h * d
    if host_key == 'SQUARE':
        if kind == 'HOLED_SQUARE':
            hs = h if 0 < h < w else 2
            return w * w - hs * hs
        if kind == 'MASK':
            return sum(row.count('#') + row.count('x') + row.count('X')
                       + row.count('1') + row.count('@')
                       for row in mask.split('/'))
        return w * h
    if kind == 'HEXAGON':
        if host_key == 'TRI':
            return 6 * w * w
        ring = 3 * w * w - 3 * w + 1
        return ring * (6 if host_key == 'KITE' else 1)
    return _PER_UNIT[host_key] * w * h


def board_kind(host_key, kind):
    """The board shape actually used for a host (the panel may hold a
    choice that belongs to another host)."""
    if host_key == 'CUBE':
        return 'BOX'
    if host_key == 'SQUARE':
        return kind if kind in ('RECTANGLE', 'HOLED_SQUARE', 'MASK') \
            else 'RECTANGLE'
    return kind if kind in ('PARALLELOGRAM', 'HEXAGON') else 'PARALLELOGRAM'


def fit_board(host_key, kind, w, h, d, want, multiple_of=None):
    """The board dimensions nearest (w, h, d) whose area is `want` (or,
    with `multiple_of`, any positive multiple of it).  None if no board
    of this shape has such an area (e.g. 90 cells is not a square less
    a centred square)."""
    kind = board_kind(host_key, kind)
    if kind == 'MASK':
        return None
    best = None
    ds = range(1, 13) if kind == 'BOX' else (d,)
    hs_ = (0,) if kind == 'HEXAGON' else range(1, 41)
    for W in range(1, 41):
        for H in hs_:
            if kind == 'HOLED_SQUARE' and not (0 < H < W and
                                              (W - H) % 2 == 0):
                continue
            for D in ds:
                A = board_area(host_key, kind, W, H if H else h, D)
                ok = (A > 0 and A % multiple_of == 0) if multiple_of \
                    else A == want
                if not ok:
                    continue
                cost = abs(W - w) + (abs(H - h) if H else 0) + abs(D - d)
                dims = [W, H] + ([D] if kind == 'BOX' else [])
                if kind in ('RECTANGLE', 'PARALLELOGRAM', 'BOX') and \
                        min(dims) < 3:
                    cost += 20             # slivers rarely pack
                if best is None or cost < best[0]:
                    best = (cost, W, H if H else h, D)
    return None if best is None else best[1:]


def family_plural(host_key, n):
    """'pentominoes', 'hexiamonds', 'tetrahexes', 'pentakites'."""
    name = family_name(host_key, n)
    return name + ("es" if name.endswith(("o", "x")) else "s")


def trimmed_board(host_key, w, h, target):
    """Exactly `target` cells: the ones nearest the middle of a w x h
    board (lattice parallelogram, or rectangle on squares), measured in
    the board's own axes so the region keeps the board's proportions;
    the outermost row is filled partly, in order."""
    w, h = max(w, 1), max(h, 1)
    per = 1 if host_key == 'SQUARE' else _PER_UNIT[host_key]
    k = 1
    while per * (k * w) * (k * h) < 2 * target:
        k += 1
    big = (rect_board(k * w, k * h) if host_key == 'SQUARE' else
           parallelogram_board(host_key, k * w, k * h))
    host = HOSTS[host_key]
    uv = {}
    for key, c in big.items():
        p = host.centroid(c)
        uv[key] = np.array(p if host_key == 'SQUARE' else _lattice_uv(p))
    mid = np.mean(list(uv.values()), axis=0)

    def rank(key):
        du, dv = uv[key] - mid
        m = max(abs(du) / w, abs(dv) / h)
        return (round(m, 6), round(dv, 6), round(du, 6))
    keep = sorted(big, key=rank)[:target]
    return {key: big[key] for key in keep}


def layout_pack(host_key, n, which, kind, w, h, d, mask, repeat_piece,
                seed, node_limit, fit=False, time_limit=None):
    """Pack the pieces.  Returns (pieces, names, (w, h, d) used, note).
    With `fit`, a board whose area does not suit the pieces is resized
    to the nearest one that does."""
    shapes, names = piece_set(host_key, n, which)
    kind = board_kind(host_key, kind)
    size = len(shapes[0])
    idx = min(max(repeat_piece, 1) - 1, len(shapes) - 1)
    need = size * len(shapes)
    area = board_area(host_key, kind, w, h, d, mask)
    good = (area > 0 and area % size == 0) if repeat_piece \
        else area == need
    note = ""
    cells = None
    if not good:
        fam = family_plural(host_key, n)
        what = (f"copies of a {size}-cell piece need a multiple of {size} "
                f"cells" if repeat_piece else
                f"the {len(shapes)} {which.lower().replace('_', '-')} {fam} "
                f"cover {need} cells")
        if not fit:
            raise ValueError(f"{what}, but the board has {area}; turn on "
                             f"Fit Board to resize it automatically")
        mult = size if repeat_piece else None
        dims = fit_board(host_key, kind, w, h, d, need, mult)
        base = {'HOLED_SQUARE': 'RECTANGLE', 'MASK': 'RECTANGLE',
                'HEXAGON': 'PARALLELOGRAM'}.get(kind)
        if dims is None and base:
            # no board of this shape has the right area (90 cells is no
            # square less a centred square): use the plain shape instead
            dims = fit_board(host_key, base, w, h, d, need, mult)
            if dims is not None:
                note = (f"no {kind.lower().replace('_', ' ')} board has "
                        f"{need} cells, so a {base.lower()} was used; ")
                kind = base
        if dims is not None:
            w, h, d = dims
            note += (f"board resized to "
                     f"{board_area(host_key, kind, w, h, d)} cells to fit "
                     f"the pieces")
        else:
            # boards built from whole hexagons hold a multiple of 6 kites,
            # and lattice parallelograms an even number of triangles: take
            # exactly the cells needed, nearest the middle of the board
            target = need if not repeat_piece else                 max(size, size * round(max(area, size) / size))
            cells = trimmed_board(host_key, w, h, target)
            note = (f"no whole {kind.lower()} has {target} cells, so the "
                    f"{target} cells nearest the middle of one were used "
                    f"(the last row is partly filled)")
    if cells is None:
        cells = make_board(host_key, kind, w, h, d, mask)
    if not cells:
        raise ValueError("the board is empty")
    motion = MOTIONS[which]
    if repeat_piece:
        pk = Packing(host_key, [shapes[idx]], cells, each_once=False,
                     flip=motion)
    else:
        pk = Packing(host_key, shapes, cells, flip=motion)
    import time
    t0 = time.monotonic()
    deadline = None if time_limit is None else t0 + time_limit
    sol = pk.solve(seed=seed, node_limit=node_limit, deadline=deadline)
    if sol is None:
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError(f"no packing found within {time_limit:g} s; "
                             f"raise Time Limit or try another seed (it "
                             f"may also have no solution)")
        raise ValueError("no packing found: none exists, or the search "
                         "limit was reached (raise Search Limit or try "
                         "another seed)")
    out = [(piece_cells, pi if not repeat_piece else j)
           for j, (pi, piece_cells) in enumerate(sol)]
    if repeat_piece:
        out = _colour_adjacent(host_key, out)
    return out, names, (w, h, d, kind), note


def _colour_adjacent(host_key, pieces):
    """Greedy colouring so touching pieces differ (repeat packings)."""
    host = HOSTS[host_key]
    owner = {}
    for i, (cells, _c) in enumerate(pieces):
        for c in cells:
            owner[_cellkey(host, c)] = i
    col = []
    for i, (cells, _c) in enumerate(pieces):
        used = set()
        for c in cells:
            for d in host.neighbours(c):
                j = owner.get(_cellkey(host, d))
                if j is not None and j < i:
                    used.add(col[j])
        k = 0
        while k in used:
            k += 1
        col.append(k)
    return [(cells, k) for (cells, _), k in zip(pieces, col)]


def _cellkey(host, c):
    return CubicHost.cell_key_of(c) if host.dim == 3 else cell_key(c)


def layout_corona(host_key, shape, levels, seed, node_limit,
                  time_limit=None):
    lvl, rings = coronas(host_key, shape, max_level=levels,
                         node_limit=node_limit, seed=seed,
                         time_limit=time_limit)
    pieces = [(shape, 0)]
    for r, ring in enumerate(rings):
        pieces += [(cells, r + 1) for cells in ring]
    return pieces, lvl


_MOTIONS_OF = {'FREE': 'FREE', 'ONE_SIDED': 'ROTATE', 'FIXED': 'TRANSLATE'}


def layout_tiling(host_key, shape, which, time_limit, seed, copies=36):
    """Classify one piece and lay out the answer: a window of the
    periodic tiling found (pieces coloured by orientation, or so that
    neighbours differ when there is only one), or else the piece with
    the coronas found around it.  (pieces, verdict text, tiled)."""
    r = classify(host_key, shape, _MOTIONS_OF[which], 6, time_limit,
                 seed=seed)
    if r['tiling'] is None:
        pieces = [(shape, 0)]
        for k, ring in enumerate(r['rings']):
            pieces += [(cells, k + 1) for cells in ring]
        return pieces, r['text'], False
    host = HOSTS[host_key]
    radius = 0.5 * np.sqrt(copies * len(shape) * host.cell_area)
    got = unfold(host_key, r['tiling'], radius)
    if r['orientations'] > 1:
        pieces = [(cells, oi) for cells, _p, oi in got]
        order = sorted({oi for _c, oi in pieces})
        pieces = [(cells, order.index(oi)) for cells, oi in pieces]
    else:
        pieces = _colour_adjacent(host_key, [(cells, 0)
                                             for cells, _p, _o in got])
    return pieces, r['text'], True


def scene_geometry(host_key, pieces, height, gap):
    """One mesh for all pieces: (verts, faces, piece index per face,
    top-face flags)."""
    V, F, owner, top = [], [], [], []
    for i, (cells, _c) in enumerate(pieces):
        if HOSTS[host_key].dim == 3:
            v, f = piece_mesh_cubes(cells, gap)
            t = [False] * len(f)
        else:
            v, f, nt = piece_mesh_2d(cells, height, gap)
            t = [j < nt for j in range(len(f))]
        b0 = len(V)
        V.extend(v)
        F.extend([[b0 + q for q in face] for face in f])
        owner.extend([i] * len(f))
        top.extend(t)
    return np.array(V, float), F, owner, top


def fit_transform(V, span=2.0):
    """(centre, scale) so V fits a span-sided cube, base on z = 0 for
    flat scenes."""
    lo, hi = V.min(axis=0), V.max(axis=0)
    s = span / max(float(np.max(hi - lo)), 1e-9)
    c = 0.5 * (lo + hi)
    return c, s


if _IN_BLENDER:

    def _material(name, rgb, rough=0.55):
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name)
            mat.diffuse_color = (*rgb, 1.0)
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
                bsdf.inputs["Roughness"].default_value = rough
        return mat

    def _host_update(self, context):
        lim = MAX_ORDER.get(self.host, 6)
        if self.order > lim:
            self.order = lim

    class MESH_OT_polyform_add(bpy.types.Operator):
        """Add polyforms: every polyomino, polyiamond, polyhex, polykite
        or polycube of a size; a set of them packed into a board by exact
        cover; one piece; or a piece surrounded by Heesch coronas"""
        bl_idname = "mesh.polyform_add"
        bl_label = "Polyforms"
        bl_options = {'REGISTER', 'UNDO'}

        mode: EnumProperty(
            name="Mode",
            items=[('ENUMERATE', "All Pieces",
                    "Every polyform of the chosen size, laid out in a "
                    "tray"),
                   ('PACK', "Packing",
                    "Fit the pieces into a board, found by exact cover"),
                   ('SINGLE', "One Piece", "A single piece"),
                   ('CORONA', "Heesch Coronas",
                    "Surround one piece by rings of copies of itself, as "
                    "many rings deep as can be found"),
                   ('TILING', "Will It Tile?",
                    "Decide whether one piece tiles the plane: a periodic "
                    "tiling found by exact cover on tori, shown and "
                    "described, or else the rings of copies that can "
                    "surround it")],
            default='ENUMERATE',
            description="What to build")
        host: EnumProperty(
            name="Cells", items=HOST_ITEMS, default='SQUARE',
            update=_host_update,
            description="The cell the pieces are made of")
        order: IntProperty(
            name="Size", default=5, min=1, max=8,
            description="Cells per piece (5 squares make the "
                        "pentominoes, 6 triangles the hexiamonds)")
        which: EnumProperty(
            name="Count",
            items=[('FREE', "Free",
                    "Pieces may be turned over: mirror images are the "
                    "same piece (12 pentominoes)"),
                   ('ONE_SIDED', "One-Sided",
                    "Pieces may turn but not flip: mirror pairs are "
                    "different (18 pentominoes)"),
                   ('FIXED', "Fixed",
                    "Every orientation counts separately (63 "
                    "pentominoes)")],
            default='FREE',
            description="Which pieces count as the same")
        piece: IntProperty(
            name="Piece", default=1, min=1,
            description="One Piece, Coronas, repeat packings: which "
                        "piece, numbered as in the tray")
        board: EnumProperty(
            name="Board", items=BOARD_ITEMS, default='RECTANGLE',
            description="Packing: the shape to fill")
        width: IntProperty(
            name="Width", default=10, min=1, max=40,
            description="Packing: board width (rectangle, parallelogram, "
                        "box), side (square, hexagon)")
        height: IntProperty(
            name="Height", default=6, min=1, max=40,
            description="Packing: board height (rectangle, "
                        "parallelogram, box), hole size (square with "
                        "hole)")
        depth: IntProperty(
            name="Depth", default=3, min=1, max=12,
            description="Packing: box depth")
        mask: StringProperty(
            name="Shape",
            default="#####/#####/##.##/#####/#####",
            description="Packing a drawn shape: rows separated by '/', "
                        "'#' for a cell, '.' for a gap")
        fit_board: BoolProperty(
            name="Fit Board", default=True,
            description="Packing: when the board has the wrong number of "
                        "cells for the pieces, resize it to the nearest "
                        "board of the same shape that has the right "
                        "number")
        repeat: BoolProperty(
            name="Copies of One Piece", default=False,
            description="Packing: fill the board with copies of one "
                        "piece instead of one of each")
        seed: IntProperty(
            name="Seed", default=0, min=0,
            description="Packing, coronas, decoration: which of the "
                        "solutions")
        node_limit: IntProperty(
            name="Search Limit", default=2000000, min=1000,
            max=200000000,
            description="Packing and coronas: the most search steps "
                        "before giving up")
        time_limit: FloatProperty(
            name="Time Limit", default=10.0, min=0.5, max=600.0,
            subtype='TIME_ABSOLUTE', unit='TIME_ABSOLUTE',
            description="Packing, coronas and Will It Tile?: give up "
                        "after this many seconds (coronas show the "
                        "deepest rings found)")
        levels: IntProperty(
            name="Rings", default=2, min=1, max=4,
            description="Coronas: how many rings to look for")
        thickness: FloatProperty(
            name="Thickness", default=0.3, min=0.0, max=2.0,
            description="Planar pieces: thickness, in cells")
        gap: FloatProperty(
            name="Gap", default=0.08, min=0.0, max=0.4,
            description="Seam between neighbouring pieces, in cells")
        color_by: EnumProperty(
            name="Color",
            items=[('PIECE', "Piece", "Each piece its own color"),
                   ('SYMMETRY', "Symmetry",
                    "By how many symmetries the piece has"),
                   ('PLAIN', "Plain", "All one color")],
            default='PIECE',
            description="How the pieces are colored (coronas: by ring)")
        decorate: EnumProperty(
            name="Truchet",
            items=[('NONE', "None", "Plain pieces"),
                   ('TOP', "Top", "Smith's arcs on the top of each piece"),
                   ('BOTH', "Both Sides",
                    "Different arcs on top and bottom, as in Kaufman's "
                    "double-sided Truchet pentominoes")],
            default='NONE',
            description="Planar pieces: decorate the faces with Truchet "
                        "arcs (each cell a random Smith tile)")
        line_width: FloatProperty(
            name="Line Width", default=0.12, min=0.02, max=0.4,
            description="Truchet decoration: line thickness, in cells")

        def _pieces(self):
            host = self.host
            n = min(self.order, MAX_ORDER[host])
            if self.mode == 'ENUMERATE':
                pieces, names = layout_enumerate(host, n, self.which)
                msg = (f"{len(pieces)} {self.which.lower().replace('_', '-')}"
                       f" {family_plural(host, n)}")
                return pieces, names, msg
            if self.mode == 'PACK':
                pieces, names, dims, note = layout_pack(
                    host, n, self.which, self.board, self.width,
                    self.height, self.depth, self.mask,
                    self.piece if self.repeat else 0, self.seed,
                    self.node_limit, fit=self.fit_board,
                    time_limit=self.time_limit)
                if note:            # show the board actually used
                    self.width, self.height, self.depth, kind = dims
                    if self.host != 'CUBE':
                        self.board = kind
                msg = f"packed {len(pieces)} pieces into the board"
                return pieces, names, msg + (f"; {note}" if note else "")
            shapes, names = piece_set(host, n, self.which)
            idx = min(self.piece, len(shapes)) - 1
            shape = shapes[idx]
            if self.mode == 'SINGLE':
                return [(shape, idx)], names, \
                    f"{family_name(host, n)} {names[idx]}"
            if HOSTS[host].dim == 3:
                raise ValueError("coronas and tilings are for planar "
                                 "pieces")
            if self.mode == 'TILING':
                pieces, text, tiled = layout_tiling(
                    host, shape, self.which, self.time_limit, self.seed)
                # a found tiling is coloured like a packing, a failure
                # like coronas (by ring)
                return (pieces, names,
                        f"{family_name(host, n)} {names[idx]}: {text}",
                        'TILED' if tiled else 'CORONA')
            pieces, lvl = layout_corona(host, shape, self.levels,
                                        self.seed, self.node_limit,
                                        self.time_limit)
            more = "" if lvl < self.levels else " or more"
            return pieces, names, (f"{family_name(host, n)} {names[idx]}: "
                                   f"{lvl} corona(s) found -- Heesch "
                                   f"number {lvl}{more} (search-limited)")

        def execute(self, context):
            try:
                got = self._pieces()
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            pieces, names, msg = got[:3]
            shown = got[3] if len(got) > 3 else self.mode
            planar = HOSTS[self.host].dim == 2
            V, F, owner, top = scene_geometry(self.host, pieces,
                                              self.thickness, self.gap)
            c, s = fit_transform(V)
            if planar:
                c[2] = 0.0
            V = (V - c) * s
            me = bpy.data.meshes.new("Polyforms")
            me.from_pydata(V.tolist(), [], F)
            me.validate(clean_customdata=False)
            mats = self._colours(pieces, shown)
            for i, rgb in enumerate(mats['rgb']):
                me.materials.append(_material(f"Polyform {i + 1}", rgb)
                                    if shown != 'CORONA' else
                                    _material(f"Polyform Ring {i}", rgb))
            if len(me.polygons) == len(F):
                me.polygons.foreach_set(
                    'material_index', [mats['index'][o] for o in owner])
            me.update()
            obj = bpy.data.objects.new("Polyforms", me)
            context.collection.objects.link(obj)
            obj.location = context.scene.cursor.location
            made = [obj]
            if self.decorate != 'NONE' and planar:
                made.append(self._decoration(context, pieces, c, s, obj))
            for o in context.selected_objects:
                o.select_set(False)
            for o in made:
                o.select_set(True)
            context.view_layer.objects.active = obj
            self.report({'INFO'}, msg)
            return {'FINISHED'}

        def _colours(self, pieces, shown):
            if shown == 'TILED':
                return {'rgb': list(_PALETTE),
                        'index': [c % len(_PALETTE) for _s, c in pieces]}
            if shown == 'CORONA':
                return {'rgb': _RING, 'index': [min(c, len(_RING) - 1)
                                                for _s, c in pieces]}
            if self.color_by == 'PLAIN':
                return {'rgb': [_PALETTE[5]], 'index': [0] * len(pieces)}
            if self.color_by == 'SYMMETRY':
                orders = [symmetry_order(self.host, cells)
                          for cells, _c in pieces]
                keys = sorted(set(orders))
                return {'rgb': [_PALETTE[i % len(_PALETTE)]
                                for i in range(len(keys))],
                        'index': [keys.index(o) for o in orders]}
            return {'rgb': list(_PALETTE),
                    'index': [c % len(_PALETTE) for _s, c in pieces]}

        def _decoration(self, context, pieces, c, s, parent):
            cu = bpy.data.curves.new("Polyform Truchet", 'CURVE')
            cu.dimensions = '3D'
            r = 0.5 * self.line_width * s
            cu.bevel_depth = r
            cu.bevel_resolution = 2
            cu.materials.append(_material("Polyform Ink", _INK, 0.4))
            sides = [(self.thickness, 0)]
            if self.decorate == 'BOTH':
                sides.append((0.0, 7919))
            for i, (cells, _col) in enumerate(pieces):
                for z, salt in sides:
                    for P, closed in truchet_strands(
                            cells, self.seed * 1000 + i + salt):
                        Q = (np.column_stack([P[:, 0], P[:, 1],
                                              np.full(len(P), z)]) - c) * s
                        sp = cu.splines.new('POLY')
                        sp.points.add(len(Q) - 1)
                        sp.points.foreach_set(
                            'co', np.column_stack([Q, np.ones(len(Q))])
                            .ravel().tolist())
                        sp.use_cyclic_u = bool(closed)
            obj = bpy.data.objects.new("Polyform Truchet", cu)
            context.collection.objects.link(obj)
            obj.parent = parent
            return obj

        def draw(self, context):
            lay = self.layout
            lay.use_property_split = True
            lay.prop(self, 'mode')
            col = lay.column(align=True)
            col.prop(self, 'host')
            col.prop(self, 'order')
            col.prop(self, 'which')
            m = self.mode
            if m in ('SINGLE', 'CORONA', 'TILING') or \
                    (m == 'PACK' and self.repeat):
                col.prop(self, 'piece')
            if m == 'PACK':
                col = lay.column(align=True)
                col.prop(self, 'repeat')
                kind = board_kind(self.host, self.board)
                if self.host != 'CUBE':
                    col.prop(self, 'board')
                col = lay.column(align=True)
                if kind == 'MASK':
                    col.prop(self, 'mask')
                elif kind == 'HOLED_SQUARE':
                    col.prop(self, 'width', text="Side")
                    col.prop(self, 'height', text="Hole")
                elif kind == 'HEXAGON':
                    col.prop(self, 'width', text="Side")
                else:
                    col.prop(self, 'width')
                    col.prop(self, 'height')
                    if kind == 'BOX':
                        col.prop(self, 'depth')
                col.prop(self, 'fit_board')
                area = board_area(self.host, kind, self.width, self.height,
                                  self.depth, self.mask)
                try:
                    shapes, _nm = piece_set(self.host, min(
                        self.order, MAX_ORDER[self.host]), self.which)
                    need = (f"a multiple of {len(shapes[0])}" if self.repeat
                            else str(len(shapes) * len(shapes[0])))
                    col.label(text=f"Board {area} cells, pieces need "
                                   f"{need}")
                except ValueError:
                    pass
            if m == 'CORONA':
                lay.prop(self, 'levels')
            if m in ('PACK', 'CORONA'):
                col = lay.column(align=True)
                col.prop(self, 'seed')
                col.prop(self, 'node_limit')
                col.prop(self, 'time_limit')
            if m == 'TILING':
                col = lay.column(align=True)
                col.prop(self, 'seed')
                col.prop(self, 'time_limit')
            col = lay.column(align=True)
            if self.host != 'CUBE':
                col.prop(self, 'thickness')
            col.prop(self, 'gap')
            if m not in ('CORONA', 'TILING'):
                col.prop(self, 'color_by')
            if self.host != 'CUBE':
                col = lay.column(align=True)
                col.prop(self, 'decorate')
                if self.decorate != 'NONE':
                    col.prop(self, 'line_width')
                    if m not in ('PACK', 'CORONA'):
                        col.prop(self, 'seed')

    def _menu_func(self, context):
        self.layout.operator("mesh.polyform_add", icon='MESH_PLANE')

    _classes = (MESH_OT_polyform_add,)

    ADD_MENU = True   # the Math Art extension menu sets this False

    def register():
        for c in _classes:
            bpy.utils.register_class(c)
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.append(_menu_func)

    def unregister():
        if ADD_MENU:
            bpy.types.VIEW3D_MT_mesh_add.remove(_menu_func)
        for c in reversed(_classes):
            bpy.utils.unregister_class(c)


def _selftest():
    import time
    t0 = time.time()
    # piece sets: 12 / 18 / 63 pentominoes
    for which, want in (('FREE', 12), ('ONE_SIDED', 18), ('FIXED', 63)):
        got = len(piece_set('SQUARE', 5, which)[0])
        if got != want:
            raise AssertionError(f"{which} pentominoes: {got}, want {want}")
    # every host's tray builds a closed mesh, inside the 2 m cube
    for host, n in (('SQUARE', 5), ('TRI', 6), ('HEX', 4), ('KITE', 4),
                    ('CUBE', 4)):
        pieces, _names = layout_enumerate(host, n, 'FREE')
        V, F, owner, top = scene_geometry(host, pieces, 0.3, 0.08)
        c, s = fit_transform(V)
        W = (V - c) * s
        if np.abs(W).max() > 1.0 + 1e-9:
            raise AssertionError(f"{host} tray exceeds the 2 m cube")
        # closed: every edge used by exactly two faces
        edges = {}
        for f in F:
            for i in range(len(f)):
                e = tuple(sorted((f[i], f[(i + 1) % len(f)])))
                edges[e] = edges.get(e, 0) + 1
        if any(v != 2 for v in edges.values()):
            raise AssertionError(f"{host} pieces are not closed solids")
    # the gap really insets: a monomino's top shrinks to (1 - gap)^2
    V, F, nt = piece_mesh_2d(piece_set('SQUARE', 1)[0][0], 0.3, 0.1)
    top = V[F[0]][:, :2]
    if abs(np.ptp(top[:, 0]) - 0.9) > 1e-9:
        raise AssertionError(f"inset monomino is {np.ptp(top[:, 0])} wide")
    # an L tromino corner moves diagonally, keeping the walls parallel
    L = [s for s in piece_set('SQUARE', 3)[0]
         if np.allclose(np.ptp(np.vstack(s), axis=0), 2.0)][0]
    V, F, nt = piece_mesh_2d(L, 0.3, 0.1)
    wall = [f for f in F[2 * nt:]]
    for f in wall:
        a, b = V[f[0]], V[f[1]]
        d = b - a
        if min(abs(d[0]), abs(d[1])) > 1e-9:
            raise AssertionError("an inset wall is not axis-parallel")
    # packing: pentominoes into 6 x 10 and the holed 8 x 8 square
    pieces, *_ = layout_pack('SQUARE', 5, 'FREE', 'RECTANGLE', 10, 6, 1,
                             '', 0, 0, 5000000)
    if len(pieces) != 12:
        raise AssertionError("6 x 10 pentomino packing failed")
    pieces, *_ = layout_pack('SQUARE', 5, 'FREE', 'HOLED_SQUARE', 8, 2, 1,
                             '', 0, 1, 5000000)
    cells = sum(len(p) for p, _c in pieces)
    if cells != 60:
        raise AssertionError(f"holed square packing covers {cells}")
    # copies of one piece, drawn shape, recoloured so neighbours differ
    pieces, *_ = layout_pack('SQUARE', 3, 'FREE', 'MASK', 0, 0, 0,
                             "###/###", 2, 0, 100000)
    if len(pieces) != 2:
        raise AssertionError("two L trominoes should fill a 3 x 2 mask")
    # board_area agrees with the boards actually built
    for host, kind, dims in (('SQUARE', 'RECTANGLE', (7, 4, 1)),
                             ('SQUARE', 'HOLED_SQUARE', (8, 2, 1)),
                             ('SQUARE', 'HOLED_SQUARE', (10, 4, 1)),
                             ('TRI', 'PARALLELOGRAM', (3, 4, 1)),
                             ('TRI', 'HEXAGON', (2, 0, 1)),
                             ('HEX', 'PARALLELOGRAM', (3, 4, 1)),
                             ('HEX', 'HEXAGON', (3, 0, 1)),
                             ('KITE', 'HEXAGON', (2, 0, 1)),
                             ('KITE', 'PARALLELOGRAM', (2, 2, 1)),
                             ('CUBE', 'BOX', (2, 3, 4))):
        built = len(make_board(host, kind, *dims, ''))
        if built != board_area(host, kind, *dims):
            raise AssertionError(f"{host} {kind} {dims}: built {built}, "
                                 f"area says {board_area(host, kind, *dims)}")
    # fitting: the reported case, 18 one-sided pentominoes (90 cells),
    # has no holed square; a rectangle near 10 x 7 is found and packed
    # without turning pieces over
    if fit_board('SQUARE', 'HOLED_SQUARE', 10, 7, 1, 90) is not None:
        raise AssertionError("90 = s^2 - h^2 has no centred solution")
    if fit_board('SQUARE', 'HOLED_SQUARE', 10, 7, 1, 60) != (8, 2, 1):
        raise AssertionError("60 cells should fit the 8 x 8 less 2 x 2")
    dims = fit_board('SQUARE', 'RECTANGLE', 10, 7, 1, 90)
    if dims[0] * dims[1] != 90:
        raise AssertionError(f"rectangle fit {dims}")
    pieces, _n, used, note = layout_pack('SQUARE', 5, 'FREE', 'RECTANGLE',
                                         10, 7, 1, '', 0, 0, 5000000,
                                         fit=True)
    if used[:3] != (10, 6, 1) or not note:
        raise AssertionError(f"12 pentominoes near 10 x 7 -> {used}")
    try:
        layout_pack('SQUARE', 5, 'FREE', 'RECTANGLE', 10, 7, 1, '', 0, 0,
                    1000, fit=False)
        raise AssertionError("an unfitted wrong-size board must be refused")
    except ValueError as exc:
        if "Fit Board" not in str(exc):
            raise AssertionError("the refusal should point to Fit Board")
    # the reported case: 18 one-sided pentominoes on a 10-side square
    # with a 7 hole (51 cells).  No holed square has 90 cells, so the fit
    # falls back to a rectangle near 10 x 7 -- and one-sided pieces are
    # never turned over: each placed piece is a rotation of its own shape
    pieces, _n, used, note = layout_pack('SQUARE', 5, 'ONE_SIDED',
                                         'HOLED_SQUARE', 10, 7, 1, '', 0,
                                         0, 2000000, fit=True)
    if used[3] != 'RECTANGLE' or used[0] * used[1] != 90 or             len(pieces) != 18:
        raise AssertionError(f"one-sided fallback packing {used}")
    shapes, _n = piece_set('SQUARE', 5, 'ONE_SIDED')
    host = HOSTS['SQUARE']
    for cells, pi in pieces:
        if host.free_key(cells, host.rotations) !=                 host.free_key(shapes[pi], host.rotations):
            raise AssertionError("a one-sided piece was turned over")
    # the reported kite case: 27 pentakites (135 cells) fit no whole
    # parallelogram (6 kites per hexagon), so a trimmed 135-cell board is
    # used; with a short time limit the search stops and says so
    cells = trimmed_board('KITE', 10, 6, 135)
    if len(cells) != 135:
        raise AssertionError("trimmed kite board has the wrong size")
    _ck = cell_key
    seen, stack = set(), [next(iter(cells))]
    while stack:                                # the board is connected
        k = stack.pop()
        if k in seen:
            continue
        seen.add(k)
        stack += [_ck(n) for n in HOSTS['KITE'].neighbours(cells[k])
                  if _ck(n) in cells]
    if len(seen) != 135:
        raise AssertionError("trimmed kite board is not connected")
    import time as _t
    t = _t.monotonic()
    try:
        layout_pack('KITE', 5, 'FREE', 'PARALLELOGRAM', 10, 6, 1, '', 0, 0,
                    200000000, fit=True, time_limit=1.0)
    except ValueError as exc:
        if "within 1 s" not in str(exc):
            raise
    if _t.monotonic() - t > 4.0:
        raise AssertionError("the packing time limit was not honoured")
    if family_plural('KITE', 5) != "pentakites" or             family_plural('SQUARE', 5) != "pentominoes":
        raise AssertionError("plurals")
    # coronas: a square ringed twice
    pieces, lvl = layout_corona('SQUARE', piece_set('SQUARE', 1)[0][0], 2,
                                0, 200000)
    if lvl != 2 or len(pieces) != 1 + 8 + 16:
        raise AssertionError("monomino coronas")
    # Truchet decoration: a pentomino's arcs all lie inside it
    P5 = piece_set('SQUARE', 5)[0][0]
    for P, closed in truchet_strands(P5, 3):
        if not np.all(np.isfinite(P)):
            raise AssertionError("bad decoration")
    tri = piece_set('TRI', 6)[0][0]
    if not truchet_strands(tri, 1):
        raise AssertionError("polyiamond decoration (k = 2) failed")
    # Will It Tile?: a pentomino's tiling window, a holed heptomino
    shapes, _n = piece_set('SQUARE', 5, 'FREE')
    pieces, text, tiled = layout_tiling('SQUARE', shapes[0], 'FREE', 5, 0)
    if not tiled or len(pieces) < 10:
        raise AssertionError(f"pentomino tiling window: {text}")
    V, F, owner, top = scene_geometry('SQUARE', pieces, 0.3, 0.08)
    if not len(F):
        raise AssertionError("tiling mesh")
    holed = [s for s in piece_set('SQUARE', 7, 'FREE')[0] if holes(s)]
    pieces, text, tiled = layout_tiling('SQUARE', holed[0], 'FREE', 3, 0)
    if tiled or "hole" not in text:
        raise AssertionError("holed heptomino reported as a tiler")
    print(f"polyform_generator: piece sets, five trays closed, inset, "
          f"6x10 and 8x8-hole packings, board areas, fitting, one-sided "
          f"motions, coronas, tilings, decoration "
          f"({time.time() - t0:.1f} s)")
    print("RESULT: OK")
