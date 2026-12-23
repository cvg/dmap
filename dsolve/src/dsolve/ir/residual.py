# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The residual protocol: a residual is a plain function of its inputs by position.

`fn(*ins)` returns its rows, or a `Residual` (rows, valid, weight: `dsolve.factors`).
Each input is an `In`: the components of its value at the step (the list itself), and
for a residual that applies the step itself `value` (at the linearization point),
`step` (the tangent symbols; None: nothing of its own moves, data, a value type or a
value its caller computed, and `value` is the list), `extent` (its field's image
extent, (width, height)) and `type` (None: data).

`trace(fn, slots)` runs the function once over symbols, one input per slot, and gives
what its rows, validity and weight reach of each input, by position, and their digest:
the function's identity, whatever its parameters are called and in whatever order it
built its math (the trace holds one graph a digest). The symbols of input i are
"v<i>.<k>" (its value), "d<i>.<k>" (its step) and "e<i>.<k>" (its extent).
The function runs at every trace, what the engine makes of what it built (`_canonical`)
once per that build (`Graph.made`) in a process (`memo`: at most `MEMO_CAP` entries,
emptied by `clear()`, which `runtime.compile_key.clear` calls; `VERIFY` makes a hit
afresh too and compares). `content(t)` is what identifies a type beside its fields, by
the same means: its operations run at every call, their digests once per their build.
"""

from __future__ import annotations

import hashlib
import weakref
from collections import OrderedDict
from dataclasses import dataclass, replace

from dsolve.expr import Expr, Graph, diff, maximum, rebuild, toposort
from dsolve.expr import ge, land, lt, minimum, where
from dsolve.factors.objectives import Residual

from . import types


class In(list):
    """One input as its residual reads it (module docstring). `moved`: its value at
    the step where the caller holds it (None: `types.perturb` of value and step)."""

    def __init__(self, value, step=None, extent=None, type=None, moved=None):
        self.value, self.step, self.type, self._extent = value, step, type, extent
        if moved is None:
            moved = types.perturb(type, value, step) if step else value
        super().__init__(moved)

    @property
    def extent(self) -> list:
        if self._extent is None:
            raise LookupError("this input's field declares no image extent")
        return self._extent


def decoder(fn):
    """Freeze the scalar graph into the schema, including all rounding cuts."""
    from .. import expr
    from .nodes import refuse

    code = expr.Graph().input("code")
    try:
        out = fn(code)
        if isinstance(out, expr.Expr) and out.kind == "f":
            nodes = expr.toposort([out])
            if any(n is code for n in nodes) and all(
                n.g is code.g and (n.op not in ("in", "texel") or n is code)
                for n in nodes
            ):
                ids = {n.id: i for i, n in enumerate(nodes)}
                return tuple(
                    (n.op, n.val, n.kind, tuple(ids[a.id] for a in n.args))
                    for n in nodes
                )
    except (AttributeError, TypeError, ValueError, IndexError):
        pass
    refuse(
        "data",
        "table decode",
        str(fn),
        "expected a pointwise scalar expression of one code",
        "decode each corner independently",
    )


def decoded(raw, program):
    g, values = raw.g, []
    for op, val, kind, args in program:
        if op == "in":
            v = raw
        elif op == "const":
            v = g.const(val, kind)
        else:
            v = g.mk(op, tuple(values[i] for i in args), val)
        values.append(v)
    return values[-1] if values else raw


class TableInput(In):
    """An addressed datum. The handle itself has no scalar components."""

    def __init__(self, value, schema):
        super().__init__(value, moved=())
        self.schema = schema
        self.extents = tuple(value[1:]) if schema.runtime_extents else schema.extents

    def nearest(self, x, y):
        """Ties round up. Integer coordinates are pixel centers."""
        return self._sample(x, y, False)

    def bilinear(self, x, y):
        """Take right and bottom derivatives on grid lines."""
        return self._sample(x, y, True)

    def _sample(self, x, y, linear):
        h, w, area = self.extents
        handle = self.value[0]
        g = handle.g
        border = self.schema.boundary == "border"

        def axis(v, n):
            v = g.lift(v)
            margin = 0 if border else 1 if linear else 0.5
            ok = land(ge(v, 0 if linear or border else -0.5), lt(v, n - margin))
            safe = where(ok, v, 0.0)
            i = g.mk("floor", (g.lift(safe if linear else safe + 0.5),))
            return ok, minimum(i, n - 1) if border else i, safe - i

        vx, i, u = axis(x, w)
        vy, j, v = axis(y, h)
        valid = land(vx, vy)
        size = self.schema.channels
        step = size if self.schema.layout == "channels_last" else 1

        def channel(c):
            def take(a, b):
                raw = g.mk(
                    "texel", tuple(map(g.lift, (handle, a, b, w, area))), (c, step)
                )
                return decoded(raw, getattr(self.schema, "program", ()))

            a = take(i, j)
            if not linear:
                return a
            right = minimum(i + 1, w - 1) if border else i + 1
            down = minimum(j + 1, h - 1) if border else j + 1
            return g.mk(
                "bilinear", (a, take(right, j), take(i, down), take(right, down), u, v)
            )

        return Residual(
            tuple(where(valid, channel(c), 0.0) for c in range(size)), valid
        )


def symbol_counts(t, width):
    if t is None:
        return getattr(width, "symbols", width), 0
    return len(types.storage(t)), types.tangent(t)


@dataclass(frozen=True)
class Reach:
    """What rows, validity and weight read of one input: the tangent components
    (`step`; none: it is read value-only), the storage components read at the
    linearization point (`value`), and whether its image `extent`."""

    step: frozenset
    value: frozenset
    extent: bool


@dataclass(frozen=True)
class Trace:
    """One symbolic run of a residual: `rows`, `valid` and `weight` as expression
    nodes over the symbolic inputs `ins`, the `reach` per input position, and `digest`,
    the structure of (rows, weight, valid)."""

    rows: tuple
    valid: object
    weight: object
    reach: tuple
    digest: str
    ins: tuple


def _marks(roots) -> dict:
    """Each node under `roots`: its `Expr.key` (its height, the sha256 of its
    structure)."""
    return {n: n.key for n in toposort(roots)}


def digest(roots) -> str:
    """The structure under `roots` as one sha256: each node by its op, kind, value,
    level and its arguments' own digests, a commutative op's sorted, so one math is one
    digest in whatever order it was built (`expr.digest` keeps the build's order)."""
    h = _marks(roots)
    return hashlib.sha256(repr([h[r][1] for r in roots]).encode()).hexdigest()


def trace(fn, slots) -> Trace:
    """`fn` over one symbolic input per slot: (its type, None for data; the width of
    a datum; whether it may be asked its image extent). `fn` and the types' `perturb`
    run at every call (whatever their code reads), the rest once per what they built
    (`_canonical`, `memo`), its inputs typed by `slots`."""
    g, ins = Graph(), []
    for i, (t, width, extent) in enumerate(slots):
        n, m = symbol_counts(t, width)
        value, step, size = (
            [g.input(f"{c}{i}.{k}") for k in range(w)]
            for c, w in (("v", n), ("d", m), ("e", 2 * extent))
        )
        ins.append(
            TableInput(value, width)
            if hasattr(width, "symbols")
            else In(value, step or None, size or None, t)
        )
    out = fn(*ins)
    out = out if isinstance(out, Residual) else Residual(tuple(out))
    roots = [g.lift(r) for r in (*out.rows, out.weight, out.valid)]
    ids = (
        tuple(e.id if isinstance(e, Expr) else repr(e) for e in x)
        for x in (roots, *ins)
    )
    same = lambda a, b: (a.digest, a.reach) == (b.digest, b.reach)  # noqa: E731
    got = memo(("trace", g.made(), *ids), lambda: _canonical(roots, ins), same)
    on = (
        In(x.value, x.step, x._extent, t, list(x)) for x, (t, *_) in zip(got.ins, slots)
    )
    return replace(got, ins=tuple(on))


def _canonical(roots, ins) -> Trace:
    """The trace of what a function built (`trace`), its inputs typed None."""
    *rows, weight, valid = roots
    hit = {id(e) for e in toposort(roots)}

    def got(symbols) -> frozenset:
        return frozenset(k for k, s in enumerate(symbols or ()) if id(s) in hit)

    reach = tuple(Reach(got(x.step), got(x.value), bool(got(x._extent))) for x in ins)
    # one digest, one graph: every node is made again in the order of its height and
    # structure (`Expr.key`), so the graph numbers its nodes as the structure alone
    # decides, however `fn` built them (a commutative op's operands are in that order
    # in any graph: `expr.interp.build.operands`)
    held = [e for x in ins for p in (x, x.value, x.step, x._extent) for e in p or ()]
    h = _marks([*rows, weight, valid, *(e for e in held if isinstance(e, Expr))])
    nodes = sorted(h, key=h.get)
    new = dict(zip(nodes, rebuild(nodes, g=Graph())))

    def at(xs):  # in the canonical graph (a number as it is)
        return xs and [new.get(e, e) for e in xs]

    ins = (In(at(x.value), at(x.step), at(x._extent), None, at([*x])) for x in ins)
    *rows, weight, valid = roots = at([*rows, weight, valid])
    return Trace(tuple(rows), valid, weight, reach, digest(roots), tuple(ins))


#: the memo of `content`, of a trace's canonical form and of the scale gauge's
#: derivatives (`nodes._scaled`): its cap, as `runtime.compile_key.MEMO_CAP`
MEMO_CAP = 64
VERIFY = False
_MEMO: OrderedDict = OrderedDict()


def clear() -> None:
    """Drops the memo's entries."""
    _MEMO.clear()


def memo(k: tuple, make, same=lambda a, b: a == b):
    """`make()` once per key `k` (a tuple, its kind first) in a process: at most
    `MEMO_CAP` entries, the least recently used dropped; under `VERIFY` a hit is made
    afresh too and `same` compares. A key that cannot be one: made every time."""
    try:
        got = _MEMO.get(k)
    except TypeError:  # unhashable: no memo
        return make()
    if got is None:
        got = _MEMO[k] = make()
        if len(_MEMO) > MEMO_CAP:
            _MEMO.popitem(last=False)
    else:
        _MEMO.move_to_end(k)
        if VERIFY and not same(got, make()):
            raise RuntimeError(f"ir.residual.VERIFY: a stale {k[0]}")
    return got


def content(t) -> tuple:
    """What identifies the type `t` beside its fields: every entry of `types.READS`
    as the engine reads it (its default where `t` defines none), a value as it is
    and an operation by the digest of its symbolic runs (the gradient tolerance's:
    unbounded and under a box), so two types alike in class and fields but not in
    math differ. What takes a step is read where `t` moves.
    The key's runs of a type's operations are made once a call on one problem (an
    attempt, `inputs.once`: its keys share them, whatever the code reads) and at every
    key outside one (an objective's trace runs them apart), the
    digests once per what they built (`Graph.made`, `memo`), while a declared factor
    keeps its traced `perturb`, so after an operation's code changes the next call's
    key changes and a factor declared before the change must be declared again."""
    from .inputs import once  # (it reads this module through the nodes)

    return once(("content",), (t,), lambda: _content(t))


def _content(t) -> tuple:
    """`content(t)`, made."""
    g, names = Graph(), types.storage(t)
    x, y = ([g.input(f"{s}{k}") for k in range(len(names))] for s in "xy")
    d, s = [g.input(f"d{k}") for k in range(types.tangent(t))], g.input("s")
    box = (x, d, lambda v: [maximum(a, b) for a, b in zip(v, y)])
    runs = dict(perturb=[(x, d)], retract=[(x, d)], defect=[(x,)], tag=[()])
    runs |= dict(scaled=[(x, y, s)], stopping_increment=[(x, d), box])
    moves = ("tangent_names", "perturb", "retract", "stopping_increment")
    out, called, built = [], [], []
    for name in types.READS:
        try:
            got = None if name in moves and not d else types.read(t, name)
        except ValueError as e:  # `boundable` where a type must name its own
            got = str(e)
        if callable(got):  # an operation: its runs (a word as it is), digested below
            ran = [got(*a) for a in runs[name]]
            got = [r if isinstance(r, str) else [*map(g.lift, r)] for r in ran]
            called.append(len(out))
            built += [r for r in got if not isinstance(r, str)]
        out.append(got)
    ids = (tuple(e.id for e in r) for r in built)
    sums = iter(memo(("content", g.made(), *ids), lambda: _digests(built)))
    for k in called:
        out[k] = [r if isinstance(r, str) else next(sums) for r in out[k]]
    return tuple(out)


def _digests(built: list) -> list:
    """`digest` of each run's roots (`content`)."""
    return [digest(r) for r in built]


#: `jacobian`'s rows by trace and input, by the trace's identity while it lives (an
#: input's fields need not hash): a prepare's kernel builds read the same derivatives at
#: each stage (the fold, the back-substitution, the refresh, the merit), 44
#: differentiations of one call at the 2,240-view cut of eft_apartment (measured
#: 2026-12-19). A trace is frozen: its derivatives do not change.
_JACOBIANS: dict = {}


def _derivatives(t: Trace) -> dict:
    """The trace's own entry of `_JACOBIANS`, dropped when the trace is freed."""
    key = id(t)
    ref, made = _JACOBIANS.get(key) or (None, None)
    if ref is None or ref() is not t:
        made = {}
        ref = weakref.ref(t, lambda _, key=key: _JACOBIANS.pop(key, None))
        _JACOBIANS[key] = ref, made
    return made


def jacobian(t: Trace, i: int) -> list:
    """d rows / d step of input `i`, [row][tangent component] (`expr.diff`), each
    differentiated once a trace (`_JACOBIANS`)."""
    made = _derivatives(t)
    if i not in made:
        step = t.ins[i].step or ()
        memo = [{} for _ in step]
        made[i] = tuple(
            tuple(diff(r, s, m) for s, m in zip(step, memo)) for r in t.rows
        )
    return [list(row) for row in made[i]]
