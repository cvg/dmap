# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The problem IR's builder. `Problem` appends each declaration to `nodes` in order and
its input data (a space's size, a map's table, a field's rows, a hold's rows, a per-row
bound) to `input_data`, {(node, slot): value}, never into the node. A function's inputs
are given by its parameter names (`ir.objective.parameters`), as a dict or as keywords,
and kept by position."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np

from dsolve.factors.loss import recorded, starts
from dsolve.solver import TrustRegion

from . import types
from .functions import SCALARS, check_inputs
from .nodes import FROM_INPUTS, At, Box, Count, Data, Derived, Factor, Field
from .nodes import Gauge, Hint, Join, Landmark, Map, Phase, Schema, Space, Term, Var
from .nodes import NativeRows, NativeTable, native as physical_read
from .nodes import TableSchema, computed, traced
from .nodes import as_path, hold, refuse, slot, where
from .objective import parameters
from .tables import Runs

# a number's exact types (a bool is none): Python's int and float, numpy's of them
REALS = (SCALARS - {np.bool_}) | {int, float}
INTS = frozenset(t for t in REALS if issubclass(t, (int, np.integer)))


def is_array(x) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype")


def owned(x, owner="rows") -> np.ndarray:
    """`x` copied read-only: what `check_input_data` checks of it holds after the
    caller's edits."""
    try:
        a = np.array(x)
    except ValueError:  # rows of unequal lengths
        _need(False, "index", owner, "ragged rows", "rows of one length")
    a.setflags(write=False)
    return a


def whole(x, low=0) -> bool:
    """`x` an integer (a bool is not one) >= `low`."""
    return type(x) in INTS and x >= low


def number(x) -> float:
    """`x` as the float it is stored as, NaN unless of `REALS`: what is validated."""
    try:
        return float(x) if type(x) in REALS else np.nan
    except OverflowError:  # an int beyond the floats
        return np.inf if x > 0 else -np.inf


def finite(x) -> bool:
    """`x` a finite real number."""
    return abs(x) < np.inf


def _need(ok, code: str, owner, got: str, want: str) -> None:
    """Refuse `got` at `owner` unless `ok`: a declaration there takes `want`."""
    if not ok:
        refuse(code, owner, got, f"a declaration takes {want}", f"pass {want}")


def _side(v):
    """A bound's side as structure: None, a number, or a tuple per component (None:
    unbounded)."""
    one = v is None or type(v) in REALS
    xs = (v,) if one else tuple(np.asarray(v, object).ravel())
    side = tuple(None if x is None else number(x) for x in xs)
    ok = all(x is None or x == x for x in side)
    _need(ok, "bounds", "bounds", repr(v), "None, a number or one per component")
    return side[0] if one else side


def _typed(t, owner: str):
    """`t`, refused unless it names its storage (`ir.types`: all a type must)."""
    ok = hasattr(types.chart(t), "storage")
    _need(ok, "data", owner, f"type {t!r}", "a type naming its storage components")
    moves = [hasattr(types.chart(t), n) for n in ("perturb", "retract")]
    _need(
        all(moves) or not any(moves),
        "data",
        owner,
        f"type {t!r} with only one step operation",
        "a type defining both `perturb` and `retract`, or neither",
    )
    width = types.tangent(t)
    _need(
        any(moves) or not width or width == len(types.storage(t)),
        "data",
        owner,
        f"type {t!r} with unequal storage and tangent widths",
        "a type defining `perturb` and `retract` for its different widths",
    )
    return t


class Problem:
    """A problem's declarations (`nodes`) and their input data (`input_data`)."""

    def __init__(self, label: str = ""):
        self.label, self.nodes, self.input_data, self.gauges = label, [], {}, []
        #: the trust region, and the fields its `landmark_damping` and its landmark
        #: scope name (`landmark` adds its own; a problem may state another tuple)
        self.solver, self.damped = TrustRegion(), ()

    @property
    def damped(self) -> tuple:
        return self._damped

    @damped.setter
    def damped(self, fields):
        fields = tuple(fields)
        for f in fields:
            _need(
                isinstance(f, (Var, Landmark)) and f in self.nodes,
                "setting",
                "damped",
                where(f),
                "a variable declared in this problem",
            )
        self._damped = fields

    def _add(self, node, **checked_inputs):
        self.nodes.append(node)
        self.input_data.update(
            {(node, s): v for s, v in checked_inputs.items() if v is not None}
        )
        return node

    def __content__(self) -> tuple:
        """What identifies the problem (`compiler.kernel.cache.key`): its nodes, never a
        label, a size or a value. The factors come first, so the encoder numbers
        what they reach in their order; every node follows in declaration order,
        then the trust region (its input data, a tolerance or a radius, is run
        data and stays out) and the fields it damps as landmarks."""
        nodes, tr = (tuple(self.of(Factor)), tuple(self.nodes)), self.solver
        kept = [f.name for f in fields(tr) if f.metadata["bind"] != "data"]
        return (*nodes, [(k, getattr(tr, k)) for k in kept], tuple(self.damped))

    def of(self, *kinds) -> list:
        """The declared nodes of `kinds`, in declaration order."""
        return [n for n in self.nodes if isinstance(n, kinds)]

    def data_operands(self):
        """Physical fields whose stored dtype a computed read consumes."""
        inputs = (a.field for d in self.of(Derived) if computed(d) for a in d.inputs)
        return {f for f in inputs if isinstance(f, Data)} | set(
            filter(physical_read, self.of(Data))
        )

    def space(self, label: str = "", *, size=None) -> Space:
        ok = size is None or whole(size)
        _need(ok, "index", label or "space", f"size {size!r}", "a whole size >= 0")
        return self._add(Space(label), size=size)

    def map(self, domain, codomain, *, table=None, along=None, label="", **props):
        """A map with `props` (`Map`'s properties, `along` a map or a path), its rows
        `table`: an owned read-only copy, int64 when its integers fit."""
        along = None if along is None else as_path(along)
        m = Map(domain, codomain, along=along, label=label, **props)
        flags = (m.sorted, m.injective, m.table_injective, m.declared_injective)
        if (
            not all(isinstance(v, (bool, np.bool_)) for v in flags)
            or m.bounded is not None
            and not whole(m.bounded, 1)
            or m.window is not None
            and not whole(m.window)
            or m.along is not None
            and (m.window is None or (m.along.start, m.along.end) != (domain, codomain))
        ):
            refuse(
                "index",
                m,
                f"sorted, injective, table_injective={flags!r}, bounded={m.bounded!r}, "
                f"window={m.window!r}, along={where(m.along)}",
                "boolean map flags; bounded >= 1; window >= 0 along a path "
                "between the same spaces",
                "declare the properties the table has",
            )
        if table is not None and not (
            isinstance(table, Runs) and "_metadata" in table.__dict__
        ):
            try:
                table = np.array(table)
            except ValueError:  # rows of unequal lengths
                _need(False, "index", m, "a ragged table", "one integer per row")
            ints = table.dtype.kind in "iu"
            if ints and (not table.size or table.max() <= np.iinfo(np.int64).max):
                table = table.astype(np.int64, copy=False)
            table.setflags(write=False)
        return self._add(m, table=None if table is None else table.view())

    def join(self, a, b, *, on, label: str = "") -> Join:
        """The join of `a` and `b` on `on`: one (path from a, path from b) key or a
        tuple of them."""
        keys = tuple(
            tuple(as_path(x) for x in k)
            for k in (on if isinstance(on[0], tuple) else (on,))
        )
        for p, q in keys:
            if p.start is not a or q.start is not b or p.end is not q.end:
                refuse(
                    "index",
                    label or "join",
                    f"a key from {where(p.start)} and {where(q.start)}",
                    "a key is a path from each side, the two ending at one space",
                    "key the join by paths from its sides to one space",
                )
        return self._add(Join(label, a, b, keys))

    def _box(self, bounds):
        """(the structure of `bounds`, its per-row sides for the input data)."""
        if bounds is None:
            return None, {}
        sides = {"lower": bounds.lower, "upper": bounds.upper}
        rows = {
            s: owned(v) for s, v in sides.items() if is_array(v) and np.ndim(v) == 2
        }
        return Box(
            **{s: FROM_INPUTS if s in rows else _side(v) for s, v in sides.items()}
        ), rows

    def var(self, space, type, *, init=None, bounds=None, image_size=None, label=""):
        """A variable; `image_size`: a data field of a camera's extents, or its rows."""
        if image_size is not None and not isinstance(image_size, Field):
            image_size = self.data(space, value=image_size, units="px")
        box, rows = self._box(bounds)
        vt = _typed(type, label or "var")
        return self._add(Var(space, vt, box, image_size, label), init=init, **rows)

    def landmark(self, space, kind, *, init=None, bounds=None, label="") -> Landmark:
        """A variable of the landmark `kind`: eliminated unless a schedule says
        otherwise (`analysis.elimination`), and one of `damped`."""
        box, rows = self._box(bounds)
        kind = _typed(kind, label or "landmark")
        lm = self._add(Landmark(space, kind, box, label), init=init, **rows)
        self.damped += (lm,)
        return lm

    def data(
        self,
        space,
        schema=None,
        *,
        value=None,
        label="",
        table=False,
        native=False,
        decode=None,
        **kw,
    ) -> Data:
        """A data field under `schema`, else under `kw` (shape and dtype: `value`'s,
        read in place where it names a numpy dtype: an array, rows on their carrier).
        table=True gives the factor a grid with nearest(x,y) and bilinear(x,y)
        returning a Residual of the channels. See TableSchema for the layout.
        native=True keeps the declared dtype on device. An optional pointwise
        decode(code) on a native table runs at each selected corner.
        """
        native = native or isinstance(schema, NativeRows)
        table = table or isinstance(schema, TableSchema)
        if native and value is not None:
            from .inputs import entry

            value = entry(value, carried=True)
        if decode is not None:
            from .residual import decoder

            _need(native and table, "data", label, "decode", "a native table")
            kw["program"] = decoder(decode)
        if schema is None and value is not None:
            try:
                carried = is_array(value) and isinstance(value.dtype, np.dtype)
                a = value if carried else np.asarray(value)
            except ValueError:  # rows of unequal shapes
                _need(False, "data", label or "data", "a ragged value", "one row shape")
            kw.setdefault("shape", a.shape[1:])
            kw.setdefault("dtype", str(a.dtype))
        if schema is None or table or native:
            row = (
                (NativeTable if native else TableSchema)
                if table
                else (NativeRows if native else Schema)
            )
            given = (
                {}
                if schema is None
                else {f.name: getattr(schema, f.name) for f in fields(schema)}
            )
            schema = row(**(given | kw))
        if schema.vartype is not None:
            _typed(schema.vartype, label or "data")
        return self._add(Data(space, schema, label), value=value)

    def count(self, m: Map, label: str = "") -> Count:
        """Each row of `m.codomain`'s number of preimages under `m`."""
        return self._add(Count(m.codomain, m, label))

    def _inputs(self, fn, space, given: dict, owner: str) -> tuple:
        """`given` as `fn`'s reads from `space` in its parameters' order (a function
        of `*ins`: as given), each under its parameter's name."""
        ats = {n: v @ space if isinstance(v, Field) else v for n, v in given.items()}
        for n, at in ats.items():
            if not isinstance(at, At) or at.path.start is not space:
                refuse(
                    "index",
                    owner,
                    f"{n}: {at!r}",
                    f"an input is a field read along a path from {where(space)}",
                    "read the input as field @ path from the declaring space",
                )
        names = parameters(fn, [slot(a.field)[0] for a in ats.values()], ats)
        names = tuple(ats) if names is None else names
        if set(ats) != set(names) or len(names) != len(set(names)):
            refuse(
                "role",
                owner,
                f"inputs {sorted(given)}",
                f"the function's parameters are {list(names)}",
                "give one input per parameter",
            )
        return tuple(replace(ats[n], name=n) for n in names)

    def _data_read(self, f):
        return (isinstance(f, Data) or computed(f)) and f in self.nodes

    def derived(self, space, type, fn, inputs=None, /, *, label="", **kw) -> Derived:
        """Rows of the declared `type` (a variable type or a value type) computed by
        `fn` from its inputs."""
        args = self._inputs(fn, space, {**(inputs or {}), **kw}, label or "derived")
        for arg in args:
            _need(
                not isinstance(getattr(arg.field, "schema", None), TableSchema),
                "data",
                label,
                "computed table",
                "a pointwise decode on the input",
            )
        if not isinstance(type, Schema):
            type = _typed(type, label or "derived")
        result = Derived(space, type, fn, args, label)
        if isinstance(type, Schema):
            ok = all(self._data_read(a.field) for a in args)
            _need(ok, "data", label, "operand", "data-only inputs")
            width = len(traced(result).rows)
            _need(
                width == np.prod(type.shape), "data", label, str(width), "result shape"
            )
        return self._add(result)

    def factor(
        self, space, fn, inputs=None, /, *, loss=None, weight=(), label="", **kw
    ):
        """A residual `fn` over `space`; `weight`: a number, a field read from `space`,
        a `Term`, or a tuple of them (their product)."""
        args = self._inputs(fn, space, {**(inputs or {}), **kw}, label or "factor")
        check_inputs(fn, args, label or "factor")
        ok = loss is None or hasattr(loss, "describe")
        _need(ok, "setting", label or "factor", f"loss {loss!r}", "a loss or None")
        if loss is not None:
            recorded(loss)
            if getattr(loss, "slots", None):
                starts([loss, *(f.loss for f in self.of(Factor))])
        terms = []
        for t in weight if isinstance(weight, tuple) else (weight,):
            t = (
                Term(t if isinstance(t, At) else t @ space)
                if isinstance(t, (Field, At))
                else t
            )
            term = type(t) is Term and type(t.at) is At and t.at.path.start is space
            t = Term(t.at, t.power, number(t.coeff)) if term else t
            term = term and whole(t.power, -np.inf) and finite(t.coeff)
            w = number(t)
            if not finite(w) and not term:
                refuse(
                    "data",
                    label or "factor",
                    f"weight {t!r}",
                    "a weight term is a finite number or a field read from "
                    f"{where(space)} to an integer power, times a finite number",
                    "weight by numbers and Term(field @ path, power, coeff)",
                )
            terms.append(t if term else w)
        return self._add(Factor(space, fn, args, loss, tuple(terms), label))

    def hold(self, field, *, components=None, rows=None):
        """Hold `components` (names, or a per-row mask) of `rows` (None: all, else row
        indices or a mask) of `field` in every phase; masks and rows are input data."""
        mask = owned(components, field) if is_array(components) else None
        held = components if mask is None else FROM_INPUTS
        node = hold(field, held, None if rows is None else FROM_INPUTS)
        rows = None if rows is None else owned(rows, node)
        return self._add(node, rows=rows, components=mask)

    def gauge(self, g: Gauge) -> Gauge:
        if self.gauges or not isinstance(g.field, (Var, Landmark, type(None))):
            refuse(
                "gauge",
                g,
                f"a gauge of {where(g.field)}",
                "one gauge, of a variable's rows (or of none: Gauge())",
                "declare one gauge, once",
            )
        self.gauges.append(g)
        return self._add(g)

    def phases(self, *phases) -> tuple:
        holds = [h for p in phases for h in p.holds]
        runs = [p.iterations for p in phases]
        _need(all(map(whole, runs)), "phase", "phases", f"runs {runs}", "whole runs")
        if self.of(Phase) or any(
            h.rows is not None or h.components is FROM_INPUTS for h in holds
        ):
            refuse(
                "phase",
                "phases",
                repr(phases),
                "the phases are declared once, each holding components of every row",
                "declare the phases in one call; hold rows with hold(field, rows=)",
            )
        return tuple(self._add(p) for p in phases)

    def hint(self, *, require=(), forbid=(), node=None) -> Hint:
        """Ask the passes `require` to fire and `forbid` not to (at `node`)."""
        req, nope = frozenset(require), frozenset(forbid)
        ok = node is None or any(node is n for n in self.nodes)
        _need(ok, "setting", "hint", f"at {where(node)}", "a declared node, or None")
        if req & nope or not all(isinstance(s, str) for s in req | nope):
            refuse(
                "setting",
                "hint",
                f"require={sorted(req)}, forbid={sorted(nope)}",
                "a hint names passes, none both required and forbidden",
                "name each pass once",
            )
        return self._add(Hint(req, nope, node))
