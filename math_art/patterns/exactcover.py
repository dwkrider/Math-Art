# Exact cover: Knuth's Algorithm X.
#
# An exact-cover instance is a set of ITEMS (columns) and a family of
# OPTIONS (rows), each option a set of items.  A solution is a choice of
# options that covers every PRIMARY item exactly once and every SECONDARY
# item at most once.  Packing puzzles are the classic case: the primary
# items are the cells of the board and one item per piece ("each piece is
# used once"), and an option is one placement of one piece.  Secondary
# items are the cells that may stay empty -- the device that lets a
# corona or a stick puzzle say "do not overlap" without "cover this".
#
# This is Algorithm X with the column-of-least-options heuristic.  The
# data structure is Ali Assaf's dictionary-of-sets form rather than
# Knuth's linked lists: the same search, in a form that suits Python,
# where the "dancing" pointer updates become set removals and re-adds.
#
# Pure Python, no bpy.
#
# References:
# - Donald E. Knuth, "Dancing Links", in Millennial Perspectives in
#   Computer Science (2000), 187-214, arXiv:cs/0011047 -- Algorithm X and
#   the exact-cover formulation of polyomino packing.
# - Donald E. Knuth, The Art of Computer Programming, Vol. 4B,
#   Combinatorial Algorithms Part 2 (2023), section 7.2.2.1 -- secondary
#   items and the pentomino solution counts.
# - Ali Assaf, "Algorithm X in 30 lines!" (2011) -- the dictionary-of-
#   sets implementation followed here.

import random
import time


class ExactCover:
    """An exact-cover instance.

    `options` maps an option name to the items it covers; `primary` is
    the set of items that must be covered exactly once (default: every
    item that occurs).  Every other item is secondary: covered at most
    once."""

    def __init__(self, options, primary=None):
        self.options = {k: tuple(v) for k, v in options.items()}
        items = set()
        for v in self.options.values():
            items.update(v)
        self.primary = set(items if primary is None else primary)
        missing = self.primary - items
        self.uncoverable = missing          # primary items nothing covers

    def _columns(self):
        X = {j: set() for j in set().union(self.primary,
                                           *map(set, self.options.values()))}
        for name, items in self.options.items():
            for j in items:
                X[j].add(name)
        return X

    def solutions(self, limit=None, shuffle_seed=None, node_limit=None,
                  deadline=None):
        """Yield solutions (lists of option names).  `shuffle_seed`
        randomises the order options are tried in, so the first solution
        differs from seed to seed; `node_limit` caps the search size and
        `deadline` (a time.monotonic() value) its running time."""
        if self.uncoverable:
            return
        X = self._columns()
        Y = self.options
        rng = random.Random(shuffle_seed) if shuffle_seed is not None \
            else None
        primary = self.primary
        found = [0]
        nodes = [0]
        partial = []

        def select(r):
            cols = []
            for j in Y[r]:
                for i in X[j]:
                    for k in Y[i]:
                        if k != j:
                            X[k].discard(i)
                cols.append(X.pop(j))
            return cols

        def deselect(r, cols):
            for j in reversed(Y[r]):
                X[j] = cols.pop()
                for i in X[j]:
                    for k in Y[i]:
                        if k != j:
                            X[k].add(i)

        def search():
            nodes[0] += 1
            if node_limit is not None and nodes[0] > node_limit:
                raise _Stop
            if deadline is not None and not nodes[0] & 1023 and                     time.monotonic() > deadline:
                raise _Stop
            best, size = None, None
            for j in primary:
                if j in X:
                    n = len(X[j])
                    if size is None or n < size:
                        best, size = j, n
                        if n <= 1:
                            break
            if best is None:
                yield list(partial)
                return
            rows = list(X[best])
            if rng is not None:
                rng.shuffle(rows)
            else:
                rows.sort(key=repr)
            for r in rows:
                partial.append(r)
                cols = select(r)
                yield from search()
                deselect(r, cols)
                partial.pop()

        try:
            for sol in search():
                yield sol
                found[0] += 1
                if limit is not None and found[0] >= limit:
                    return
        except _Stop:
            return

    def first(self, shuffle_seed=None, node_limit=None, deadline=None):
        for sol in self.solutions(limit=1, shuffle_seed=shuffle_seed,
                                  node_limit=node_limit, deadline=deadline):
            return sol
        return None

    def count(self, node_limit=None):
        return sum(1 for _ in self.solutions(node_limit=node_limit))


class _Stop(Exception):
    pass


def _selftest():
    # Knuth's example from "Dancing Links": items A..G, the unique cover
    # is {A,D}, {E,F,C}, {B,G}.
    opts = {1: "CEF", 2: "ADG", 3: "BCF", 4: "AD", 5: "BG", 6: "DEG"}
    ec = ExactCover({k: list(v) for k, v in opts.items()})
    sols = [sorted(s) for s in ec.solutions()]
    if sols != [[1, 4, 5]]:
        raise AssertionError(f"Knuth's example: {sols}")
    # n-queens as exact cover with secondary diagonals: 8 queens -> 92.
    n = 8
    queens = {}
    for r in range(n):
        for c in range(n):
            queens[(r, c)] = [('r', r), ('c', c), ('d', r + c),
                              ('a', r - c)]
    prim = {('r', r) for r in range(n)} | {('c', c) for c in range(n)}
    q = ExactCover(queens, primary=prim)
    if q.count() != 92:
        raise AssertionError("8 queens should have 92 solutions")
    # dominoes on a 2x3 board: 3 tilings; 4x4: 36.
    for (w, h), want in (((2, 3), 3), ((4, 4), 36)):
        dom = {}
        for x in range(w):
            for y in range(h):
                if x + 1 < w:
                    dom[(x, y, 'h')] = [(x, y), (x + 1, y)]
                if y + 1 < h:
                    dom[(x, y, 'v')] = [(x, y), (x, y + 1)]
        got = ExactCover(dom).count()
        if got != want:
            raise AssertionError(f"domino tilings of {w}x{h}: {got}")
    # a seeded first solution is a real cover
    s = q.first(shuffle_seed=3)
    if s is None or len(s) != n:
        raise AssertionError("seeded queen solution missing")
    print("exact cover: Knuth's example, 92 queens, domino counts 3 and 36")
    print("RESULT: OK")
