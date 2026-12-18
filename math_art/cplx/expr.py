# Complex-valued expressions typed by the user, evaluated on whole NumPy
# arrays at once.
#
# A landscape samples f(z) on a few hundred thousand points, so the
# expression is compiled ONCE into a reverse-Polish program (shunting-yard)
# and then run array-wise.  Nothing here calls eval() or exec(): the
# operator and function sets are fixed and closed.  That is a safety
# property -- the text comes from a user field -- and a requirement of
# Blender's extension review.
#
# Grammar, highest precedence first:
#
#     ( )  f(x)               grouping, function call
#     ^  **                   power, right-associative
#     unary -  +
#     * /  and juxtaposition  "2z", "3(z+1)", "(z-1)(z+1)", "2 pi i"
#     + -
#
# Names: z (the point), c (the family constant, in dynamics), i or j (the
# imaginary unit), pi, e.  Functions: sin cos tan sinh cosh tanh exp log
# sqrt conj abs re im arg gamma zeta.  Numbers may carry a trailing i, so
# "1.5i" and "0.975+1.008i" read as written.
#
# Integer powers z^n (|n| <= 64) are evaluated by repeated squaring, which
# is exact where the complex `**` would detour through log and exp.

import math
import re

import numpy as np

from . import special


class ExprError(ValueError):
    """A malformed expression; the message is fit to show the user."""


def _int_pow(a, n):
    if n == 0:
        return np.ones_like(a)
    neg = n < 0
    n = abs(n)
    result = None
    base = a
    while n:
        if n & 1:
            result = base if result is None else result * base
        n >>= 1
        if n:
            base = base * base
    return 1.0 / result if neg else result


def _pow(a, b):
    if np.ndim(b) == 0:
        bc = complex(b)
        if bc.imag == 0.0 and bc.real == int(bc.real) and abs(bc.real) <= 64:
            return _int_pow(a, int(bc.real))
    return np.power(a, b)


_FUNCS = {
    'sin': np.sin, 'cos': np.cos, 'tan': np.tan,
    'sinh': np.sinh, 'cosh': np.cosh, 'tanh': np.tanh,
    'exp': np.exp, 'log': np.log, 'sqrt': np.sqrt,
    'conj': np.conj,
    'abs': lambda a: np.abs(a) + 0j,
    're': lambda a: np.real(a) + 0j,
    'im': lambda a: np.imag(a) + 0j,
    'arg': lambda a: np.angle(a) + 0j,
    'gamma': special.gamma,
    'zeta': special.zeta,
}
_CONSTS = {'pi': math.pi, 'e': math.e, 'i': 1j, 'j': 1j}
_BINARY = {'+': (1, 'L'), '-': (1, 'L'), '*': (2, 'L'), '/': (2, 'L'),
           '^': (4, 'R')}
_UNARY_PREC = 3

_TOKEN = re.compile(r"""
    \s*(?:
      (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[ij]?)
    | (?P<name>[A-Za-z_][A-Za-z_0-9]*)
    | (?P<op>\*\*|[-+*/^(),])
    )""", re.VERBOSE)


def _tokenize(src, variables):
    toks = []
    pos = 0
    src = src.strip()
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m or m.end() == pos:
            raise ExprError(f"cannot read '{src[pos:pos + 8]}' at "
                            f"position {pos + 1}")
        pos = m.end()
        if m.group('num'):
            txt = m.group('num')
            if txt[-1] in 'ij':
                toks.append(('val', complex(0.0, float(txt[:-1]))))
            else:
                toks.append(('val', complex(float(txt))))
        elif m.group('name'):
            nm = m.group('name').lower()
            if nm in variables:
                toks.append(('var', nm))
            elif nm in _FUNCS:
                toks.append(('func', nm))
            elif nm in _CONSTS:
                toks.append(('val', complex(_CONSTS[nm])))
            else:
                known = ", ".join(sorted(variables))
                raise ExprError(f"unknown name '{m.group('name')}' "
                                f"(variables: {known})")
        else:
            op = m.group('op')
            toks.append(('op', '^' if op == '**' else op))
    # juxtaposition: an operand followed by an operand-start is a product
    out = []
    for t in toks:
        if out:
            prev = out[-1]
            ends = prev[0] in ('val', 'var') or prev == ('op', ')')
            starts = t[0] in ('val', 'var', 'func') or t == ('op', '(')
            if ends and starts:
                out.append(('op', '*'))
        out.append(t)
    return out


def _to_rpn(toks):
    out, stack = [], []
    expect_operand = True
    for t in toks:
        kind, val = t
        if kind in ('val', 'var'):
            if not expect_operand:
                raise ExprError("missing operator")
            out.append(t)
            expect_operand = False
        elif kind == 'func':
            stack.append(t)
            expect_operand = True
        elif val == '(':
            stack.append(t)
            expect_operand = True
        elif val == ')':
            while stack and stack[-1] != ('op', '('):
                out.append(stack.pop())
            if not stack:
                raise ExprError("unbalanced ')'")
            stack.pop()
            if stack and stack[-1][0] == 'func':
                out.append(stack.pop())
            expect_operand = False
        elif val == ',':
            raise ExprError("functions take a single argument")
        else:
            if expect_operand:
                if val in '+-':
                    stack.append(('neg' if val == '-' else 'pos', val))
                    continue
                raise ExprError(f"operator '{val}' has nothing on its left")
            prec, assoc = _BINARY[val]
            while stack:
                top = stack[-1]
                if top[0] in ('neg', 'pos'):
                    tprec = _UNARY_PREC
                elif top[0] == 'op' and top[1] in _BINARY:
                    tprec = _BINARY[top[1]][0]
                else:
                    break
                if tprec > prec or (tprec == prec and assoc == 'L'):
                    out.append(stack.pop())
                else:
                    break
            stack.append(t)
            expect_operand = True
    if expect_operand:
        raise ExprError("expression ends early")
    while stack:
        t = stack.pop()
        if t == ('op', '('):
            raise ExprError("unbalanced '('")
        out.append(t)
    return out


class Expr:
    """A compiled expression; call it with arrays for its variables."""

    def __init__(self, src, variables=('z',)):
        self.src = src
        self.variables = tuple(variables)
        if not src or not src.strip():
            raise ExprError("empty expression")
        self.prog = _to_rpn(_tokenize(src, self.variables))
        depth = 0
        for kind, val in self.prog:
            if kind in ('val', 'var'):
                depth += 1
            elif kind in ('func', 'neg', 'pos'):
                if depth < 1:
                    raise ExprError("malformed expression")
            else:
                if depth < 2:
                    raise ExprError("malformed expression")
                depth -= 1
        if depth != 1:
            raise ExprError("malformed expression")

    def uses(self, name):
        return ('var', name) in self.prog

    def __call__(self, **values):
        stack = []
        with np.errstate(all='ignore'):
            for kind, val in self.prog:
                if kind == 'val':
                    stack.append(val)
                elif kind == 'var':
                    stack.append(values[val])
                elif kind == 'func':
                    stack.append(_FUNCS[val](np.asarray(stack.pop(),
                                                        dtype=complex)))
                elif kind == 'neg':
                    stack.append(-stack.pop())
                elif kind == 'pos':
                    pass
                else:
                    b = stack.pop()
                    a = stack.pop()
                    if val == '+':
                        stack.append(a + b)
                    elif val == '-':
                        stack.append(a - b)
                    elif val == '*':
                        stack.append(a * b)
                    elif val == '/':
                        stack.append(a / b)
                    else:
                        stack.append(_pow(np.asarray(a, dtype=complex), b))
        res = stack[0]
        shape = np.shape(next(iter(values.values()))) if values else ()
        return np.broadcast_to(np.asarray(res, dtype=complex), shape).copy()


def compile_expr(src, variables=('z',)):
    return Expr(src, variables)


def _selftest():
    rng = np.random.default_rng(7)
    z = rng.uniform(-2, 2, 50) + 1j * rng.uniform(-2, 2, 50)
    c = rng.uniform(-1, 1, 50) + 1j * rng.uniform(-1, 1, 50)
    cases = [
        ("z^3 - 1", z ** 3 - 1),
        ("z**2 + c", z ** 2 + c),
        ("2z + 3i", 2 * z + 3j),
        ("(z-1)(z+1)", (z - 1) * (z + 1)),
        ("-z^2", -(z ** 2)),
        ("2^3^2", np.full(z.shape, 512.0 + 0j)),
        ("sin(z) + c", np.sin(z) + c),
        ("exp(1/z)", np.exp(1 / z)),
        ("0.975+1.008i", np.full(z.shape, 0.975 + 1.008j)),
        ("2 pi i z", 2 * math.pi * 1j * z),
        ("(z^2-1)(z-2-i)^2/(z^2+2+2i)",
         (z ** 2 - 1) * (z - 2 - 1j) ** 2 / (z ** 2 + 2 + 2j)),
        ("z^-2", z ** -2.0),
        ("z^0.5", np.power(z, 0.5)),
        ("gamma(z)", special.gamma(z)),
    ]
    for src, want in cases:
        got = compile_expr(src, ('z', 'c'))(z=z, c=c)
        err = float(np.max(np.abs(got - want) / np.maximum(1, np.abs(want))))
        if err > 1e-12:
            raise AssertionError(f"'{src}' off by {err:.2e}")
    for bad in ("", "z +", "(z", "z)", "foo(z)", "q + 1", "* z", "sin(z, 2)",
                "z $ 2"):
        try:
            compile_expr(bad, ('z',))
        except ExprError:
            continue
        raise AssertionError(f"'{bad}' should be rejected")
    if not compile_expr("z^2+c", ('z', 'c')).uses('c'):
        raise AssertionError("uses() missed c")
    print(f"expr: {len(cases)} expressions agree with NumPy; malformed "
          f"input rejected")
    print("RESULT: OK")
