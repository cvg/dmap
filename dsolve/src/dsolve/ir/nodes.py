# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The problem IR's nodes. A node is identified as an object: a label only names it in
a message. The nodes are the structure and carry no size and no value: a space's size,
a map's table, a field's rows and a hold's rows are input data, which the declaring
`Problem` keeps beside them (`input_data`). A slot whose contents are input data holds
`FROM_INPUTS` (its serialized tag: `AT_BIND`)."""

from __future__ import annotations

import dataclasses
import math
import weakref
from functools import cached_property
from dataclasses import dataclass

import numpy as np

from dsolve.errors import Refusal, Refused
from dsolve.expr import Graph, diff, evaluate

from . import types
from .objective import adapt
from .residual import Trace, content, digest, memo, trace

#: a field no key reads (`compiler.kernel.cache`): a label, a parameter's name, run data
UNKEYED = {"key": False}
#: one no key reads that a class keeps, in its digest (`compiler.declaration`)
DIGESTED = {"key": False, "digest": True}


class _AtBind:
    def __repr__(self) -> str:
        return "AT_BIND"

    __content__ = __repr__


FROM_INPUTS = _AtBind()


def where(node) -> str:
    """`node` in a message: its kind and label (a string is its own place)."""
    if isinstance(node, str):
        return node
    label = getattr(node, "label", "")
    return f"{type(node).__name__}({label!r})" if label else type(node).__name__


def refuse(code: str, node, requested: str, reason: str, change: str):
    """Raise one refusal (`dsolve.errors.CODES`) at `node`."""
    raise Refused([Refusal(code, where(node), requested, reason, change)])


@dataclass(frozen=True, eq=False)
class Space:
    """An index set; its size is input data."""

    label: str = dataclasses.field(default="", metadata=UNKEYED)


@dataclass(frozen=True, eq=False)
class Map:
    """A table from `domain` to `codomain` with the properties `check_input_data`
    verifies: `sorted` (non-decreasing), `injective`, `bounded` (at most that many
    preimages per codomain row), `window` (|m(i) - along(i)| <= window, `along` a path
    from `domain` to `codomain`, None: i). `of`: (join, 0 or 1) for a join's projection
    onto its left or right side. `table_injective` declares the property for the bound
    table. It is checked like `injective`. Only the latter is a class-wide promise.
    `declared_injective`: a recipe's declaration of it (`Tracks.injective`), trusted
    (no row read), its class's in its digest, not in its key.
    The plan keys the row stages it chooses from either declaration.
    `m(path)` extends a path."""

    domain: Space
    codomain: Space
    sorted: bool = False
    injective: bool = False
    bounded: int | None = None
    window: int | None = None
    along: Path | None = None
    label: str = dataclasses.field(default="", metadata=UNKEYED)
    of: tuple = ()
    table_injective: bool = dataclasses.field(default=False, metadata=UNKEYED)
    declared_injective: bool = dataclasses.field(default=False, metadata=DIGESTED)

    def __post_init__(self):
        if self.of:  # (a join's projection, made again: its join's, `Join._side`)
            j, side = self.of
            name = ("left", "right")[side]
            if (at := j.__dict__.get(name)) is None or at() is None:
                j.__dict__[name] = weakref.ref(self)

    @property
    def is_injective(self) -> bool:
        return self.injective or self.table_injective or self.declared_injective

    def __call__(self, x) -> Path:
        return as_path(x).then(self)


@dataclass(frozen=True)
class Path:
    """A chain of maps from `start` (none: the identity)."""

    start: Space
    maps: tuple = ()

    @property
    def end(self) -> Space:
        return self.maps[-1].codomain if self.maps else self.start

    def then(self, *maps) -> Path:
        end = self.end
        for m in maps:
            if not isinstance(m, Map) or m.domain is not end:
                why = "each map starts where the path before it ends"
                refuse("index", m, f"after {where(end)}", why, "chain maps that meet")
            end = m.codomain
        return Path(self.start, self.maps + maps)


def as_path(x) -> Path:
    """`x`, a space, a map or a path, as a path."""
    if isinstance(x, (Space, Map)):
        return Path(x) if isinstance(x, Space) else Path(x.domain, (x,))
    if not isinstance(x, Path):
        refuse("index", repr(x), "a path", "a path is a space, map or path", "pass one")
    return x


@dataclass(frozen=True, eq=False)
class Join(Space):
    """The pairs (a row of `a`, a row of `b`) agreeing on every key of `on` ((path from
    a, path from b) with one end), over `b`'s rows in order, then the agreeing rows of
    `a` in order; `left`, `right`: the projections. Never materialized."""

    a: Space | None = None
    b: Space | None = None
    on: tuple = ()

    def __getstate__(self):
        """Copies and pickles carry topology without cached projections."""
        return {k: v for k, v in self.__dict__.items() if k not in ("left", "right")}

    def _side(self, side: int) -> Map:
        # A path owns its projection and the projection owns this join. Cache only
        # a weak reference back, preserving live identities without a cycle.
        name = ("left", "right")[side]
        ref = self.__dict__.get(name)
        m = None if ref is None else ref()
        if m is None:
            m = Map(
                self,
                (self.a, self.b)[side],
                label=f"{self.label}.{name}",
                of=(self, side),
            )
            self.__dict__[name] = weakref.ref(m)
        return m

    @property
    def left(self) -> Map:
        return self._side(0)

    @property
    def right(self) -> Map:
        return self._side(1)


@dataclass(frozen=True, eq=False)
class Field:
    """Typed rows over `space`, read along a path that ends there: `field @ path`."""

    space: Space

    def __capture_children__(self) -> dict:
        """Field definitions supply the trace. Device rows live in the registry."""
        return {}

    def __matmul__(self, path) -> At:
        return At(self, as_path(path))


@dataclass(frozen=True)
class At:
    """`field` read along `path`; as a function's input, under the parameter `name`
    it is bound by (`adapt`): never read to tell what the input is, the trace is."""

    field: Field
    path: Path
    name: str = dataclasses.field(
        default="", compare=False, repr=False, metadata=UNKEYED
    )

    def __iter__(self):  # (name, read): the pairs a function's inputs were
        return iter((self.name, self))

    def __post_init__(self):
        if self.path.end is not self.field.space:
            refuse(
                "index",
                self.field,
                f"read along a path to {where(self.path.end)}",
                "a field is read along a path that ends at its space",
                "end the path at the field's space",
            )


@dataclass(frozen=True)
class Box:
    """Bounds on the storage components, each side None, one number, a tuple per
    component (None: unbounded) or `FROM_INPUTS` (per-row bounds)."""

    lower: object = None
    upper: object = None


@dataclass(frozen=True, eq=False)
class Var(Field):
    """A variable of the manifold `type`; `image_size`: a camera's extents' field."""

    type: object = None
    bounds: Box | None = None
    image_size: Field | None = None
    label: str = dataclasses.field(default="", metadata=UNKEYED)

    def __content__(self) -> tuple:
        t = self.type
        return (self.space, t, content(t), self.bounds, self.image_size)


@dataclass(frozen=True, eq=False)
class Landmark(Field):
    """A variable of the landmark `kind` (its chart: `type`): `Problem.landmark`."""

    kind: object = None
    bounds: Box | None = None
    label: str = dataclasses.field(default="", metadata=UNKEYED)

    @property
    def type(self):
        return self.kind.chart

    def __content__(self) -> tuple:
        return (self.space, self.kind, content(self.kind), self.bounds)


@dataclass(frozen=True, eq=False)
class Derived(Field):
    """Rows of the declared value `type`, never inferred, computed by `fn` from
    `inputs`: its reads (`At`) by position."""

    type: object = None
    fn: object = None
    inputs: tuple = ()
    label: str = dataclasses.field(default="", metadata=UNKEYED)

    @cached_property
    def schema(self):
        if isinstance(self.type, Schema):
            return self.type
        if (
            self.inputs
            and not types.tangent(self.type)
            and all(isinstance(a.field, Data) or computed(a.field) for a in self.inputs)
        ):
            return Schema((len(types.storage(self.type)),), "float64")

    def leaf_names(self):
        return tuple(a.field.label for a in self.inputs if isinstance(a.field, Data))

    def __content__(self) -> tuple:
        t = self.type
        if isinstance(t, Schema):
            return self.space, t, traced(self).digest, self.inputs, self.leaf_names()
        return (self.space, t, content(t), traced(self).digest, self.inputs)


def computed(field):
    """Whether a read has a data-only expression and a declared row width."""
    return isinstance(field, Derived) and field.schema is not None


@dataclass(frozen=True)
class Schema:
    """A data field's input schema: per-row `shape`, `dtype`, `units`, declared `range`
    and the `vartype` each row is a value of.
    """

    shape: tuple = ()
    dtype: str | None = None
    units: str | None = None
    range: tuple | None = None
    vartype: object = None


@dataclass(frozen=True)
class TableSchema(Schema):
    """One grid per row. Planar is (..., H, W), channels_last is (H, W, C).

    Complete cells have four distinct corners. Border mode accepts coordinates
    in the half-open image and replicates its last row and column.
    """

    layout: str = "planar"
    boundary: str = "complete"
    runtime_extents: bool = False

    def __post_init__(self):
        def require(ok, why):
            if not ok:
                refuse("data", "table", repr(self.shape), why, "check the table schema")

        require(
            isinstance(self.runtime_extents, bool)
            and self.layout in ("planar", "channels_last")
            and self.boundary in ("complete", "border")
            and self.vartype is None,
            "expected planar or channels_last data and complete or border cells",
        )
        require(
            len(self.shape) >= 2
            and (self.layout == "planar" or len(self.shape) == 3)
            and all(
                isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n > 0
                for n in self.shape
            ),
            "bilinear reads need four corners",
        )
        object.__setattr__(self, "shape", tuple(map(int, self.shape)))
        h, w, _ = self.extents
        require(
            self.boundary == "border" or min(h, w) >= 2,
            "bilinear reads need four corners",
        )
        require(
            max(h, w) <= 2**23 and math.prod(self.shape) < 2**31,
            "table extent or row stride overflow",
        )

    @property
    def extents(self):
        h, w = self.shape[-2:] if self.layout == "planar" else self.shape[:2]
        return h, w, h * w

    @property
    def channels(self):
        return math.prod(self.shape) // self.extents[2]

    @property
    def symbols(self):
        return 4 if self.runtime_extents else 1


NATIVE_TYPES = {
    "int16": "i16",
    "uint8": "u8",
    "float16": "f16",
    "float32": "f32",
    "float64": "f64",
}


@dataclass(frozen=True)
class NativeRows(Schema):
    """An input with a declared physical dtype, converted at the scalar read."""

    def __post_init__(self):
        if self.dtype not in NATIVE_TYPES or self.vartype is not None:
            refuse(
                "data",
                "native storage",
                str(self.dtype),
                "unsupported native input",
                "declare numeric rows of " + str(tuple(NATIVE_TYPES)),
            )


@dataclass(frozen=True)
class NativeTable(TableSchema, NativeRows):
    program: tuple = ()

    def __post_init__(self):
        TableSchema.__post_init__(self)
        NativeRows.__post_init__(self)


def native(field):
    return isinstance(getattr(field, "schema", None), NativeRows)


@dataclass(frozen=True, eq=False)
class Data(Field):
    """Input rows under a schema."""

    schema: Schema = Schema()
    label: str = dataclasses.field(default="", metadata=UNKEYED)

    def __content__(self) -> tuple:
        t = self.schema.vartype
        return (self.space, self.schema, t and content(t))


@dataclass(frozen=True, eq=False)
class Count(Field):
    """Each row of `map.codomain`'s number of preimages under `map`, from the inputs."""

    map: Map | None = None
    label: str = dataclasses.field(default="", metadata=UNKEYED)


def slot(f: Field) -> tuple:
    """`f` as a function's input (`residual.trace`): (its type, None for data and a
    count; a datum's width; whether a function may ask its image extent: a field of a
    type, and the checks name the one that declares none)."""
    if isinstance(f, Data) or isinstance(f, Derived) and isinstance(f.type, Schema):
        width = (
            f.schema if isinstance(f.schema, TableSchema) else math.prod(f.schema.shape)
        )
        return None, width, False
    if isinstance(f, Count):
        return None, 1, False
    return (f.kind if isinstance(f, Landmark) else f.type, 0, True)


@dataclass(frozen=True)
class Term:
    """A weight factor, coeff * value ** power, the value read at `at`."""

    at: At
    power: int = 1
    coeff: float = 1.0


@dataclass(frozen=True, eq=False)
class Factor:
    """A residual `fn` over `space` (`ir.residual`): `inputs`, its reads (`At`) by
    position, its `loss`, its `weight` (numbers and `Term`s, a product)."""

    space: Space
    fn: object
    inputs: tuple
    loss: object = None
    weight: tuple = ()
    label: str = dataclasses.field(default="", metadata=UNKEYED)

    def __capture_children__(self) -> dict:
        """The kernel compiles the residual trace and binds its gathered operands."""
        return {}

    def __content__(self) -> tuple:
        loss = self.loss and (self.loss, self.loss.describe())
        exact = () if fp32_data(self) else ("fp64 values",)  # (the classes it admits)
        return (self.space, traced(self).digest, self.inputs, loss, self.weight, *exact)


def fp32_data(factor) -> bool:
    """Whether `factor` states that its data may be rounded to fp32 before its
    residual is formed (`Objective.fp32_data`; a function that states nothing: no)."""
    return getattr(getattr(factor, "fn", None), "fp32_data", False) is True


def traced(node) -> Trace:
    """The one symbolic run of `node`'s function (a factor's, a derived field's) over
    its inputs by position: what every reader of the function reads.

    The node owns the memo, outside its declared content. A trace holds symbols and
    input types, not the node or its function, so this adds no cycle back to the IR.
    There is no process cache to keep a dead problem's declarations alive: the nodes
    of one attempt share a function's run over the same names and types (`inputs.once`).
    """
    saved = node.__dict__.get("_trace")
    if saved is None:
        from .inputs import once  # (it reads this module)

        fn, names = node.fn, tuple(a.name for a in node.inputs)  # (read once: held)
        slots = tuple(slot(a.field) for a in node.inputs)
        saved = node.__dict__["_trace"] = once(
            ("trace", names, tuple(s[1:] for s in slots)),
            (fn, *(s[0] for s in slots)),
            lambda: trace(adapt(fn, names), slots),
            lambda a, b: (a.digest, a.reach) == (b.digest, b.reach),
        )
    return saved


@dataclass(frozen=True, eq=False)
class Hold:
    """`components` (None: all, a tuple of tangent names, or `FROM_INPUTS`: a per-row
    mask) of `rows` (None: all, or `FROM_INPUTS`) of the variable or landmark `field`
    held, as declared; any other form is refused here. `held`: its one form."""

    field: Field
    components: object = None
    rows: object = None

    def __post_init__(self):
        f, c, rows = self.field, self.components, self.rows
        names = f.type.tangent_names if isinstance(f, (Var, Landmark)) else None
        named = (
            isinstance(c, tuple)
            and all(isinstance(n, str) for n in c)
            and names is not None
            and set(c) <= set(names)
        )
        if (
            names is None
            or not (c is None or c is FROM_INPUTS or named)
            or not (rows is None or rows is FROM_INPUTS)
        ):
            refuse(
                "phase",
                f,
                f"hold {c!r} of rows {rows!r}",
                "a hold names tangent components of a variable or landmark (here of "
                f"{names}), all (None) or a mask (FROM_INPUTS), of all rows or "
                "FROM_INPUTS",
                "hold a variable's tangent components",
            )

    @property
    def held(self):
        """`components` in one form: None when they name the whole tangent, else the
        names in the tangent's order (`FROM_INPUTS` as it is)."""
        c = self.components
        if not isinstance(c, tuple):
            return c
        names = self.field.type.tangent_names
        return None if set(c) == set(names) else tuple(n for n in names if n in c)

    def __content__(self) -> tuple:
        return (self.field, self.held, self.rows)


@dataclass(frozen=True, eq=False)
class Gauge:
    """The gauge: `held` adds what it holds of `field`'s rows to the mask `held`, given
    the rows a solve starts from (`analysis.holds`). Any object with the two is one.
    This one holds nothing: the data fix the world. `kind`: the key's word."""

    field: Var | None = None
    kind = "none"

    def held(self, type, rows, held):
        return held


@dataclass(frozen=True, eq=False)
class FirstFrame(Gauge):
    """The gauge holding row 0 of `field` whole: it reads no row."""

    kind = "first_frame"

    def held(self, type, rows, held) -> np.ndarray:
        out = held.copy()
        out[:1] = True
        return out


def _scaled(type, w: int) -> list:
    """d `scaled(x, o, s)` / d s at s, then d `perturb(x, d)` / d d, over the inputs
    x<k>, o<k> (w each), d<k> and s: what `FirstFrameScale.held` evaluates. The type's
    operations run at every call, their derivatives once per what they built
    (`Graph.made`) in a process (`residual.memo`)."""
    g = Graph()
    x, o = ([g.input(f"{c}{k}") for k in range(w)] for c in "xo")
    d, s = [g.input(f"d{k}") for k in range(types.tangent(type))], g.input("s")
    at = [g.lift(e) for e in types.chart(type).scaled(x, o, s)]
    moved = [g.lift(e) for e in types.perturb(type, x, d)]
    k = ("scale roots", g.made(), *(tuple(e.id for e in r) for r in (at, moved)))
    same = lambda a, b: digest(a) == digest(b)  # noqa: E731
    return memo(k, lambda: _derived(at, moved, d, s), same)


def _derived(at: list, moved: list, d: list, s) -> list:
    """d `at` / d `s`, then d `moved` / d each of `d` (`_scaled`)."""
    return [diff(e, s) for e in at] + [diff(e, k) for e in moved for k in d]


@dataclass(frozen=True, eq=False)
class FirstFrameScale(FirstFrame):
    """Row 0, and the scene's scale: one component of the row that a scaling about row
    0 moves most (the type's `scaled`), the largest of the step moving it so. None
    where two rows are held whole already (they fix the scale) or no row moves. It
    evaluates `scaled` in NumPy: rows a solve gives on a device are read on the host
    (the field's, once a solve: EXPLAIN's gauge line says so)."""

    kind = "first_frame_scale"

    def held(self, type, rows, held) -> np.ndarray:
        out = super().held(type, rows, held)
        if rows is None or not types.declares(type, "scaled"):
            why = "the scale gauge reads the field's rows through its type's `scaled`"
            change = "declare scaled(x, x0, s) on the type and supply init="
            refuse("gauge", self, f"the scale of {type!r}", why, change)
        if len(rows) < 2 or out.all(1).sum() >= 2:
            return out
        w, n = rows.shape[1], types.tangent(type)
        roots = _scaled(type, w)
        env = {f"x{k}": rows[:, k] for k in range(w)} | {f"d{k}": 0.0 for k in range(n)}
        env |= {f"o{k}": rows[0, k] for k in range(w)} | {"s": 1.0}
        got = np.broadcast_arrays(rows[:, 0], *evaluate(roots, env))[1:]
        move, J = np.stack(got[:w], 1), np.stack(got[w:], 1).reshape(-1, w, n)
        j = int(np.linalg.norm(move, axis=1).argmax())
        if move[j].any():
            step = np.linalg.lstsq(J[j], move[j], rcond=None)[0]
            out[j, int(np.abs(step).argmax())] = True
        return out


@dataclass(frozen=True, eq=False)
class Phase:
    """A run of `iterations` with its `holds` ({field: components} reads as one hold
    per field). A restart takes a fresh gauge and trust region at the current rows."""

    iterations: int = dataclasses.field(metadata=UNKEYED)
    holds: tuple = ()
    values: tuple = dataclasses.field(default=(), metadata=UNKEYED)
    restart: bool = dataclasses.field(default=False, metadata=UNKEYED)

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(dict(self.values).items()))
        h = self.holds
        h = tuple(hold(f, c) for f, c in h.items()) if isinstance(h, dict) else h
        if not isinstance(h, (tuple, list)) or not all(isinstance(x, Hold) for x in h):
            refuse(
                "phase",
                "Phase",
                f"holds {h!r}",
                "a phase's holds are {field: components} or Hold nodes",
                "declare the holds as a dict or a tuple of Holds",
            )
        object.__setattr__(self, "holds", tuple(h))


@dataclass(frozen=True, eq=False)
class Hint:
    """Asks the passes `require` to fire and `forbid` not to, at `node` (None: the
    problem)."""

    require: frozenset = frozenset()
    forbid: frozenset = frozenset()
    node: object = None


for _node in (Space, Map, Field, Factor, Hold, Gauge, Phase, Hint):
    _node.__identity__ = True  # the encoder numbers it where first met


def hold(field, components=None, rows=None) -> Hold:
    """A `Hold`, a name or a list of names read as a tuple of them."""
    if isinstance(components, (str, list)):
        components = (components,) if isinstance(components, str) else tuple(components)
    return Hold(field, components, rows)
