"""Bake the singular-point analysis of every polynomial algebraic preset.

    python tools/bake_singular_points.py            # only what is stale
    python tools/bake_singular_points.py --all      # recompute everything
    python tools/bake_singular_points.py --check    # report, write nothing

Writes math_art/surfaces/data/singular_points.npz, which the extension
ships and `surfaces.algebraic.singular_analysis` reads before solving
live.  Each entry is the analysis at the preset's operator defaults,
looked up by a fingerprint of the field, so an entry whose equation has
changed since the bake simply stops matching.  Re-run this after
editing any preset's equation, clip region or declared defaults; the
algebraic self-test names the presets whose entries are stale.

For presets whose point solve finds a curve of singularities, the bake
also traces the real singular curves (surfaces/singular_curves.py) and
stores them as polylines: the operator draws their naked stretches.

The table is also stamped with a fingerprint of the solver's code
(surfaces/singular_points.py, surfaces/singular_curves.py and the
_solve_singular / _solve_curves drivers).  After a
solver change every entry counts as stale -- the self-test fails and a
plain run of this script re-solves them all.

Baking also lifts the interactive path budget: presets too slow to
solve inside Blender (degree 12 and up, to the solver's own ceiling)
are solved here once, so the operator gets their nodes instantly.
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'math_art'))

import numpy as np                                      # noqa: E402
import geom_cache                                       # noqa: E402
from surfaces import algebraic as A                     # noqa: E402
from surfaces import singular_points as S               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true',
                    help='recompute entries that are still current')
    ap.add_argument('--check', action='store_true',
                    help='list stale and missing presets; write nothing')
    ap.add_argument('presets', nargs='*', help='limit to these presets')
    args = ap.parse_args()
    geom_cache.configure(enable=False)

    baked = A.baked_analyses()           # loads the table and its stamp
    same_solver = A._baked_solver == A.solver_fingerprint()
    if baked and not same_solver:
        print('solver changed since the last bake: re-solving everything')
    old = {}
    for fp, (kind, P, C, Q, I, L) in A.baked_analyses().items():
        old[kind] = (fp, (P, C, Q, I, L))

    entries, todo, skipped = [], [], []
    for kind in A.PRESETS:
        mu, fold, params = A.operator_defaults(kind)
        fp = A.field_fingerprint(kind, mu, fold, **params)
        field = A._field_of(kind, mu, fold, **params)
        deg = S.poly_degree(field)
        if not deg:
            continue                                    # not polynomial
        if (deg - 1) ** 3 > S.MAX_PATHS:
            skipped.append('%s (degree %d)' % (kind, deg))
            continue
        current = same_solver and kind in old and old[kind][0] == fp
        wanted = not args.presets or kind in args.presets
        if current and not (args.all and wanted):
            entries.append((kind, fp, old[kind][1]))
        elif wanted:
            todo.append((kind, fp, mu, fold, params, deg))
        elif kind in old and same_solver:
            entries.append((kind, old[kind][0], old[kind][1]))

    print('%d current, %d to solve, %d beyond the solver'
          % (len(entries), len(todo), len(skipped)))
    for s in skipped:
        print('  skipped:', s)
    if args.check:
        for kind, *_r in todo:
            print('  stale or missing:', kind)
        return 1 if todo else 0

    for kind, fp, mu, fold, params, deg in todo:
        t = time.time()
        res = A._solve_singular(kind, mu, fold, S.MAX_PATHS, **params)
        P, C, Q, I = res
        # trace the real singular curves where the point solve saw one
        L = (A._solve_curves(kind, mu, fold, **params) if len(Q)
             else np.zeros((0, 4)))
        res = (P, C, Q, I, L)
        nl = int(np.isnan(L[:, 0]).sum()) + 1 if len(L) else 0
        counts = np.bincount(np.asarray(C, np.int64),
                             minlength=len(A.SINGULAR_TYPES))
        print('  %-22s deg %2d  %s  curve pts %d  curves %d  stalled %d'
              '  %.1fs'
              % (kind, deg,
                 ' '.join('%s %d' % (n, c) for n, c
                          in zip(A.SINGULAR_TYPES, counts) if c),
                 len(Q), nl, int(I[2]), time.time() - t), flush=True)
        entries.append((kind, fp, res))
        # write as we go: an interrupted bake keeps what it finished
        A.write_baked(sorted(entries, key=lambda e: e[0]))
    A.write_baked(sorted(entries, key=lambda e: e[0]))
    print('wrote', A._BAKED_FILE, '(%d presets, %d bytes)'
          % (len(entries), os.path.getsize(A._BAKED_FILE)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
