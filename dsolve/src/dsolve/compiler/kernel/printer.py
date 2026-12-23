# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The Triton printer: one function of the kernel IR after the pipeline (`passes`) to
Triton text, deciding nothing. Every line carries its origin comment (an expression line
its expression-graph node, a statement line its effect, the skeleton its section
banner): `# ir %id=op(...)` an expression-graph node, `# kir <Effect> ...` a kernel-IR
effect.

`OPS` owns one rendering callable (value, rendered arguments) per typed operation,
shared by factor and template values. `EFFECTS` owns one (ir, effect, indent) line
iterator per exact effect type; `STATEMENTS` owns layout/control statements. New ops
add their semantics to the typed IR and one entry here. New primitives declare their
reads/writes and verifier rules in the IR, then register their lowering here. Unknown
effects have no implicit rendering and block fusion. Printed-source admission remains
in the Triton backend's loader; literal precision is checked on this printer's output.

    kernel_text(ir)            the text of a kernel the pipeline has run on
    source(k, disabled=())     a template's freshly built kernel through the pipeline
                               (`passes.run`), printed
    module(header, *texts)     a generated module: its header comments, the imports, the
                               kernels' texts

The trusted printer primitives (`HELPERS`): `_tree_ax0`, `_tree_ax1` (a fixed pairwise
tree sum along one axis of a tile) and `_globaltimer` (the GPU's nanosecond timer) are
hand-written Triton device functions, printed verbatim before the kernels that call
them. They are not kernels: no kernel IR builds them and the pipeline's verify pass does
not check them; the loader's admission reads them as part of the module text. They are
trusted as written, as the libdevice functions a kernel calls are (the loader's allowed
imports), and each is part of the text of every kernel that calls it (a change to one is
a kernel-text change)."""

from __future__ import annotations

from contextvars import ContextVar
from functools import partial

from dsolve.expr.ops import FactorOps, OPS as FACTOR_OPS
from dsolve.expr.interp.literal_precision import fp32_inexact
from dsolve.errors import refuse_setting
from dsolve.compiler.kernel import ir as K
from . import literals
from .passes import literal_operands


# Binary operators: op -> (symbol, the left operand's ops printed in parentheses, the
# right operand's). The sets are the text the templates have always produced (the
# kernels' byte identity rests on them).
_AS = frozenset(("add", "sub"))
_BITS = frozenset(("and", "or"))
_CMP = frozenset(("lt", "le", "ge", "eq", "ne"))
_INFIX = {
    "add": ("+", _BITS, _AS | _BITS),
    "sub": ("-", _BITS, _AS | _BITS),
    "mul": (
        "*",
        _AS | _BITS | {"lt"},
        _AS | _BITS | {"mul", "div", "floordiv", "mod", "lt"},
    ),
    "div": ("/", _AS | _BITS | {"lt"}, _AS | _BITS | {"mul", "div", "lt"}),
    "floordiv": ("//", _AS | _BITS, _AS | _BITS | {"mul", "floordiv", "mod"}),
    "mod": ("%", _AS | _BITS, _AS | _BITS | {"mul", "floordiv", "mod"}),
    "lt": ("<", _CMP, _CMP),
    "le": ("<=", _CMP, _CMP),
    "ge": (">=", _CMP, _CMP),
    "eq": ("==", _CMP, _CMP),
    "ne": ("!=", _CMP, _CMP),
    "and": ("&", _CMP | {"or"}, _CMP | {"or", "and"}),
    "or": ("|", _CMP | {"and"}, _CMP | {"and", "or"}),
}
_NEG = _AS | _BITS | {"mul", "div"}  # -x: x in parentheses
_CAST = (
    _AS | _CMP | {"mul", "div", "floordiv", "mod", "shl", "shr", "and", "or"}
)  # x.to(dtype)
# x[:, None] / x[None, :]
_BCAST = _AS | {"mul", "floordiv", "mod"} | _CMP | {"and", "or"}


def _constant(v):
    if not v.template:
        return _lit(v.attrs)
    x = v.attrs
    if isinstance(x, float) and x in (float("inf"), float("-inf")):
        return 'float("inf")' if x > 0 else '-float("inf")'
    return str(x)


def dtype(d):
    if d == "constexpr":
        return "tl.constexpr"
    if d not in K.SCALARS or d in ("I", "T"):
        raise TypeError(f"no concrete scalar spelling for {d!r}")
    return "tl." + {"i": "int", "f": "float", "u": "uint"}[d[0]] + d[1:]


def _binary(symbol, left, right):
    def render(v, args):
        a, b = args
        if v.template:
            a = f"({a})" if v.args[0].op in left else a
            b = f"({b})" if v.args[1].op in right else b
        result = f"{a} {symbol} {b}"
        return result if v.template else f"({result})"

    return render


def _par(v, a, ops):
    return f"({a})" if v.op in ops else a


def _load(v, args):
    mask, other = v.attrs
    tail = (f", mask={args[1]}" if mask else "") + (
        f", other={args[-1]}" if other else ""
    )
    return f"tl.load({args[0]}{tail})"


def _libdevice(name):
    def render(v, args):
        state = _STATE.get()
        if state is not None:
            state.libraries.add("libdevice")
        if name == "pow":
            x = args[0]
            return f"libdevice.pow({x}, tl.full({x}.shape, 3.0, {x}.dtype))"
        return f"libdevice.{name}({', '.join(args)})"

    return render


def _helper(name, render):
    def emit(v, args):
        if _STATE.get() is not None:
            _STATE.get().helpers.add(name)
        return render(v, args)

    return emit


def _extremum(v, args):
    """Decision templates propagate a NaN in either operand."""
    fn = "minimum" if v.op == "min" else "maximum"
    state = _STATE.get()
    nan = ", propagate_nan=tl.PropagateNan.ALL" if state and state.keep_nan else ""
    call = f"tl.{fn}({args[0]}, {args[1]}{nan})"
    return f"(1.0 / {call})" if v.op == "rclamp" else call


# Each typed operation has one lowering entry. The origin selects only the
# historical parentheses of factor temporaries versus inline template values.
OPS = {
    **{op: _binary(s, left, right) for op, (s, left, right) in _INFIX.items()},
    # u32 shifts use the low five count bits, including unguarded runtime counts.
    # The IR rejects out-of-range literals; runtime counts are modulo 32.
    "shl": lambda v, a: f"(({a[0]}) << (({a[1]}) & 31))",
    "shr": lambda v, a: f"(({a[0]}) >> (({a[1]}) & 31))",
    "bitcast": lambda v, a: f"tl.cast({a[0]}, {dtype(v.attrs)}, bitcast=True)",
    "fma": lambda v, a: "tl.fma({}, {}, {})".format(*a),
    "lane_scan": lambda v, a: f"tl.cumsum({a[0]}, 0)",
    "lane_or": _helper("_lane_or", lambda v, a: f"tl.reduce({a[0]}, 0, _lane_or)"),
    "gt": _binary(">", frozenset(), frozenset()),
    "const": lambda v, a: _constant(v),
    "var": lambda v, a: v.attrs,
    "neg": lambda v, a: (
        "-" + _par(v.args[0], a[0], _NEG) if v.template else f"(-{a[0]})"
    ),
    "cast": lambda v, a: (
        f"tl.cast({a[0]}, {dtype(v.attrs)})"
        if v.template and v.args[0].op == "const"
        else (_par(v.args[0], a[0], _CAST) if v.template else f"({a[0]})")
        + f".to({dtype(v.attrs)})"
    ),
    "paren": lambda v, a: f"({a[0]})",
    "bcast": lambda v, a: (
        _par(v.args[0], a[0], _BCAST)
        + ("[:, None]" if v.attrs == "row" else "[None, :]")
    ),
    "load": _load,
    "arange": lambda v, a: f"tl.arange({a[0]}, {a[1]})",
    "program_id": lambda v, a: f"tl.program_id({v.attrs})",
    "num_programs": lambda v, a: f"tl.num_programs({v.attrs})",
    "where": lambda v, a: f"tl.where({a[0]}, {a[1]}, {a[2]})",
    "min": _extremum,
    "max": _extremum,
    "rclamp": _extremum,
    "detach": lambda v, a: a[0],
    "floor": lambda v, a: f"tl.floor({a[0]})",
    "sqrt_rn": lambda v, a: (
        f"tl.sqrt_rn(({a[0]}).to(tl.float32)).to({dtype(v.ty.dtype)})"
    ),
    "sqrt": lambda v, a: f"tl.sqrt({a[0]})",
    "div_rn": lambda v, a: f"tl.math.div_rn({a[0]}, {a[1]})",
    "log": lambda v, a: f"tl.log({a[0]})",
    "exp": lambda v, a: f"tl.exp({a[0]})",
    "log1p": _libdevice("log1p"),
    "sin": _libdevice("sin"),
    "cos": _libdevice("cos"),
    "atan": _libdevice("atan"),
    "cube": _libdevice("pow"),
    "finite": lambda v, a: f'(tl.abs({a[0]}) < float("inf"))',
    "not": lambda v, a: f"(~{a[0]})",
}


def _attribute(v, rendered):
    # Only inline compound expressions need parentheses before .shape / .dtype.
    named = v.op == "var" or (not v.template and v.op != "const")
    return rendered if named else f"({rendered})"


def operation(v, args, ir=None):
    try:
        state = _STATE.get()
        render = (state.ops if state else OPS)[v.op]
    except KeyError:
        raise TypeError(f"no printer for op {v.op!r}") from None
    result = list(args)
    for i, precision in literal_operands(v, ir).items():
        peer = precision.like
        x = _attribute(v.args[peer], args[peer]) if peer is not None else None
        shape = "[]" if x is None else f"{x}.shape"
        d = dtype(precision.dtype) if precision.dtype is not None else f"{x}.dtype"
        result[i] = f"tl.full({shape}, {args[i]}, {d})"
    return render(v, result)


# Cache rendering within one kernel, never on the semantic Val or across printer
# registrations. Context-local state also keeps concurrent kernel builds separate.
class _RenderState:
    def __init__(self, ops=None, effects=None):
        self.ops = OPS if ops is None else ops
        self.effects = EFFECTS if effects is None else effects
        self.memo = {}
        self.libraries = set()
        self.helpers = set()
        self.opaque_columns = False
        self.opaque_made = frozenset()  # (origins printed `_opaque(...)` where made)


_STATE = ContextVar("triton_text", default=None)


class KernelText(str):
    """Rendered text and recorded dependencies, for module assembly."""

    def __new__(cls, body, helpers=(), libraries=(), definitions=None):
        definitions = HELPERS if definitions is None else definitions
        helpers = tuple(helpers)
        obj = super().__new__(
            cls, "".join(definitions[h] + "\n\n" for h in helpers) + body
        )
        obj.definitions = definitions
        obj.body, obj.helpers, obj.libraries = body, helpers, frozenset(libraries)
        return obj


def text(v):
    """Inline Triton rendering, owned by this printer, never by Val.__str__."""
    state = _STATE.get()
    return _template(v, {} if state is None else state.memo)


def _template(v, memo):
    if v not in memo:
        memo[v] = operation(v, [_template(a, memo) for a in v.args])
    return memo[v]


class PrintTriton(FactorOps):
    """Scalar interpreter adapter to the same op table as template values."""

    UNSUPPORTED = {
        "texel": "a load during materialization",
        "bilinear": "expanded before kernel lowering",
        "undist": "an implicit node is replaced by its known solution after "
        "differentiation (expr.strip_implicit); it never reaches a kernel",
    }


def _factor_method(op):
    def render(self, *args):
        operands = tuple(K.lift(a) for a in args[: op.arity])
        attrs = args[-1] if op.param is not None else None
        v = K.Val(op.name, operands, attrs, frozenset(), 0)
        return operation(v, [text(a) for a in operands])

    return render


for _op in FACTOR_OPS.values():
    if _op.name not in PrintTriton.UNSUPPORTED:
        setattr(PrintTriton, _op.method, _factor_method(_op))
PRINT_TRITON = PrintTriton()


def value(x):
    if isinstance(x, K.Val) and x.template:
        return text(x)
    if isinstance(x, K.Literal):
        return repr(x.value)
    return str(x)


# the trusted printer primitives (module docstring): device helpers a statement
# needs, printed once before the kernel, verbatim
HELPERS = {
    "_lane_or": """@triton.jit
def _lane_or(a, b):
    return a | b
""",
    "_tree_ax1": '''@triton.jit
def _tree_ax1(y, LOG: tl.constexpr):
    """Sum an (R, 2^LOG) tile along axis 1 as a fixed pairwise tree: every step adds \
exactly two numbers, so the
    result does not depend on how the compiler lays the tile out over threads / \
warps."""
    for _ in tl.static_range(LOG):
        y = tl.sum(tl.reshape(y, (y.shape[0], y.shape[1] // 2, 2), can_reorder=False), \
axis=2)
    return tl.sum(y, axis=1)                   # one column left: exact
''',
    "_tree_ax0": '''@triton.jit
def _tree_ax0(y, LOG: tl.constexpr):
    """Sum a (2^LOG, C) tile along axis 0 as a fixed pairwise tree (rows 2i and 2i + 1 \
first): every step adds exactly
    two numbers, so the result does not depend on how the compiler lays the tile out \
over threads / warps."""
    for _ in tl.static_range(LOG):
        y = tl.sum(tl.reshape(y, (y.shape[0] // 2, 2, y.shape[1]), can_reorder=False), \
axis=1)
    return tl.sum(y, axis=0)                   # one row left: exact
''',
    "_globaltimer": '''@triton.jit
def _globaltimer():
    """The GPU's global nanosecond timer (PTX %globaltimer): the device trust region's \
per-iteration timestamps."""
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l", [], \
dtype=tl.int64, is_pure=False, pack=1)
''',
    "_opaque": '''@triton.jit
def _opaque(x):
    """Identity register move that prevents vectorizing lane columns."""
    return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [x], \
dtype=tl.float32, is_pure=True, pack=1)
''',
}


def _def(self) -> str:
    return f"{self.name} = {value(self.value)}"


def _bump(self) -> str:
    return f"{self.ptr} += {value(self.by)}"


def _put(self) -> str:
    m = f", mask={value(self.mask)}" if self.mask is not None else ""
    return f"tl.store({value(self.addr)}, {value(self.value)}{m})"


def _comment(self) -> str:
    return f"# {self.text_}"


def _loop(self) -> str:
    if self.static:
        return f"for {self.var} in tl.static_range({value(self.n)}):"
    if self.lo is None:
        return f"for {self.var} in range({value(self.n)}):"
    step = f", {value(self.step)}" if self.step is not None else ""
    return f"for {self.var} in range({value(self.lo)}, {value(self.n)}{step}):"


def _if(self) -> str:
    return "else:" if self.kind == "else" else f"{self.kind} {value(self.cond)}:"


STATEMENTS = {
    K.Def: _def,
    K.Bump: _bump,
    K.Put: _put,
    K.Comment: _comment,
    K.Loop: _loop,
    K.If: _if,
}


def line(item):
    if isinstance(item, tuple):
        return "; ".join(line(s) for s in item)
    try:
        render = STATEMENTS[type(item)]
    except KeyError:
        raise TypeError(f"no printer for statement {type(item).__name__}") from None
    return render(item)


def _lit(v) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    r = repr(float(v))
    return r if ("." in r or "e" in r or "n" in r) else r + ".0"


def name(v: K.Val, ir: K.KernelIR) -> str:
    """The printed name of a value: a constant its literal, an input its binding's (a
    program variable) or `i_<name>` (loaded), any other value `e<origin>`."""
    if v.op == "const":
        return operation(v, ())
    if v.op == "in":
        b = ir.binds[v.attrs]
        return b.name if b.kind != "load" else f"i_{v.attrs}"
    return f"e{v.origin}"


def _ir_origin(v: K.Val, labels: dict) -> str:
    lvl = ",".join(sorted(v.level)) or "uniform"
    what = f" = {labels[v.origin]}" if v.origin in labels else ""
    return f"  # ir {'in ' + v.attrs if v.op == 'in' else repr(v)} {{{lvl}}}{what}"


def _shape(shape) -> str:
    """A zero tile's shape: a literal, or template values printed [a, b]."""
    return "[" + ", ".join(text(K.lift(d)) for d in shape) + "]"


def _of(v) -> str:
    if isinstance(v, K.Var):
        return repr(v.name)  # (a name operand)
    return (
        f"%{v.origin}"
        if isinstance(v, K.Val) and v.op not in ("in", "const")
        else text(v)
        if isinstance(v, K.Val) and v.template
        else repr(v)
    )


def _tile_columns(ir, s, row, sc, expand="{}[:, None]", levels=("lane",)) -> str:
    """The (BLOCK, pad) tile: sum_c (gcol == c) * x_c, then * scale (`gcol`: the
    effect's column range, `GramSplit.columns`)."""
    live = [(c, x) for c, x in sorted(row.items()) if not x.is_const(0.0)]
    g = getattr(s, "columns", "gcol")
    if not live:
        return f"tl.zeros({g}.shape, tl.float32)"
    hide = _STATE.get() is not None and _STATE.get().opaque_columns
    if hide:
        _STATE.get().helpers.add("_opaque")
    made = _STATE.get().opaque_made if hide else ()  # (made opaque: not twice)
    wrap = "_opaque({})" if hide else "{}"
    col = lambda x: (  # noqa: E731
        expand.format(name(x, ir) if x.origin in made else wrap.format(name(x, ir)))
        if any(k in x.level for k in levels)
        else name(x, ir)
    )
    body = " + ".join(f"({g} == {c}) * {col(x)}" for c, x in live)
    if s.scale.is_const(1.0):  # (a unit scale: the columns as they are)
        return f"({body})"
    # (a factor's constant weight is a number, not a lane's column)
    scale = expand.format(sc) if any(k in s.scale.level for k in levels) else sc
    return f"({body}) * {scale}"


def _gram_tile(ir, s, row, t, mk, sc, what):
    return (
        f"{t} = tl.where({mk}[:, None], {_tile_columns(ir, s, row, sc)}, 0.0)"
        f"  # kir {what} {s.name}: "
        + (f"residual row {t.rsplit('_t', 1)[1]}" if what == "Gram" else f"tile {t}")
        + f", columns {sorted(row)}"
    )


def _emit_Block(ir, s, ind):
    yield from _block(ir, s, ind)


def _emit_Compute(ir, s, ind):
    n = lambda v: name(v, ir)  # noqa: E731
    args = [n(a) for a in s.val.args]
    rhs, st = operation(s.val, args, ir), _STATE.get()
    if st is not None and s.val.origin in st.opaque_made:
        rhs = f"_opaque({rhs})"
    yield s, f"{ind}{s.name} = {rhs}" + _ir_origin(s.val, ir.labels)


def _emit_LoadIn(ir, s, ind):
    b = s.bind
    if b.prefetch is not None:
        yield s, f"{ind}{s.name} = {b.prefetch}"
        return
    if b.table is not None:
        _need_helpers(_STATE.get(), "_smem_get")
        yield s, f"{ind}{s.name} = _smem_get({value(b.table)})"
        return
    predicate = b.mask or b.guard
    mask = f", mask={value(predicate)}, other={value(b.other)}" if predicate else ""
    if b.eviction is not None:
        mask += f', eviction_policy="{b.eviction}"'
    cast = f".to({dtype(b.load_dtype)})" if b.load_dtype else ""
    yield (
        s,
        f"{ind}{s.name} = tl.load({value(b.addr)}{mask}){cast}"
        + _ir_origin(s.val, ir.labels),
    )


def _emit_Layout(ir, s, ind):
    yield s, ind + line(s.item)


def _emit_Timestamp(ir, s, ind):
    yield s, f"{ind}{s.name} = _globaltimer()"


def _emit_Zeros(ir, s, ind):
    o = f"  # kir Zeros {s.name} {_shape(s.shape)}"
    yield s, f"{ind}{s.name} = tl.zeros({_shape(s.shape)}, {dtype(s.dtype)})" + o


def _emit_Let(ir, s, ind):
    o = f"  # kir Let {s.name} <- {_of(s.value)}"
    n = lambda v: name(v, ir)  # noqa: E731
    yield s, f"{ind}{s.name} = {n(s.value)}" + o


def _emit_Store(ir, s, ind):
    o = f"  # kir Store <- {_of(s.value)} " + (
        "(float atomics: the hardware's order)" if s.atomic else "(program-owned)"
    )
    v = name(s.value, ir)
    if s.value.op == "const" and fp32_inexact(s.value.attrs):
        # (a literal stored or accumulated at its destination's precision: Triton
        # types it fp32 and would round it into a wider destination)
        if K.type_of(s.addr, ir.types).dtype in ("*f64", "*T"):
            v = f"tl.full([], {v}, ({value(s.addr)}).dtype.element_ty)"
    if s.atomic:
        yield (
            s,
            f"{ind}tl.atomic_add({value(s.addr)}, {v}, mask={value(s.mask)}, "
            'sem="relaxed")' + o,
        )
    else:
        yield s, f"{ind}tl.store({value(s.addr)}, {v}, mask={value(s.mask)})" + o


def _emit_Accum(ir, s, ind):
    o = f"  # kir Accum {s.acc} <- {_of(s.value)} (lane-owned, view order)"
    n = lambda v: name(v, ir)  # noqa: E731
    yield s, f"{ind}{s.acc} += {n(s.value)}" + o


def _emit_Gram(ir, s, ind):
    o = f"  # kir Gram {s.name}: {len(s.cols)} residual rows, {s.pad} wide (dot unit)"
    n = lambda v: name(v, ir)  # noqa: E731
    sc, mk = n(s.scale), n(s.mask)
    terms = []
    for r, row in enumerate(s.cols):
        t = f"{s.name}_t{r}"
        yield s, ind + _gram_tile(ir, s, row, t, mk, sc, "Gram")
        terms.append(f'tl.dot(tl.trans({t}), {t}, input_precision="{s.precision}")')
    yield s, f"{ind}{s.name} = " + (" \\\n" + ind + "    + ").join(terms) + o


def _emit_GramSplit(ir, s, ind):
    n = lambda v: name(v, ir)  # noqa: E731
    sc, mk = n(s.scale), n(s.mask)
    ta, tb = [], []
    dot = 'tl.dot(tl.trans({0}), {1}, input_precision="%s")' % s.precision
    for r_, (ra, rb) in enumerate(zip(s.cols_a, s.cols_b)):
        yield s, ind + _gram_tile(ir, s, ra, f"{s.name}_a{r_}", mk, sc, "GramSplit")
        yield s, ind + _gram_tile(ir, s, rb, f"{s.name}_b{r_}", mk, sc, "GramSplit")
        ta.append(f"{s.name}_a{r_}")
        tb.append(f"{s.name}_b{r_}")
        # (the row's products before the next row's tiles: two tiles live, not four)
        if s.by_row:
            for nm, x, y in (("aa", "a", "a"), ("ab", "a", "b"), ("bb", "b", "b")):
                if nm in s.blocks:
                    to = f"{s.name}_{nm}"
                    term = dot.format(f"{s.name}_{x}{r_}", f"{s.name}_{y}{r_}")
                    note = f"  # kir GramSplit {s.name}: block {nm}, row {r_}"
                    yield s, f"{ind}{to} = " + (f"{to} + " if r_ else "") + term + note
    if s.by_row:
        return
    for nm, xs, ys in (("aa", ta, ta), ("ab", ta, tb), ("bb", tb, tb)):
        if nm not in s.blocks:
            continue
        yield (
            s,
            f"{ind}{s.name}_{nm} = "
            + (" \\\n" + ind + "    + ").join(dot.format(x, y) for x, y in zip(xs, ys))
            + f"  # kir GramSplit {s.name}: block {nm}",
        )


def _emit_TileAccum(ir, s, ind):
    o = f"  # kir TileAccum {s.dst} <- {value(s.src)} (CTA-owned)"
    yield (
        s,
        f"{ind}{s.dst} += "
        + (
            f"tl.where({value(s.mask)}, {value(s.src)}, 0.0)"
            if s.mask
            else f"{value(s.src)}"
        )
        + o,
    )


def _emit_TileOrdered(ir, s, ind):
    o = (
        f"  # kir TileOrdered {s.dst.removesuffix('_ptr')} <- {value(s.src)} (the "
        "program's partial: ordered combine)"
    )
    yield (
        s,
        f"{ind}tl.store({value(s.ptr)} + ({value(s.offset)}), {value(s.src)}, "
        f"mask={value(s.mask)})" + o,
    )


def _atomic_add(effect, site: K.AtomicPointer, offset, src, mask):
    address = f"{value(site.pointer(effect))} + {offset}"
    return f'tl.atomic_add({address}, {src}, mask={mask}, sem="relaxed")'


def _emit_TileAtomic(ir, s, ind):
    o = (
        f"  # kir TileAtomic {value(s.ptr).removesuffix('_ptr')} <- "
        f"{value(s.src)} (float "
        "atomics: the hardware's order)"
    )
    yield (
        s,
        ind
        + _atomic_add(s, s.atomic, f"({value(s.offset)})", value(s.src), value(s.mask))
        + o,
    )


def _emit_Return(ir, s, ind):
    o = ""
    yield s, f"{ind}return {', '.join(s.names)}" + o


def _emit_Barrier(ir, s, ind):
    o = (
        "  # kir Barrier (the CTA meets: the program's stores before it are "
        "visible after it)"
    )
    yield s, f"{ind}tl.debug_barrier()" + o


def _emit_BlockSum(ir, s, ind):
    dst = value(s.ptr).split()[0].removesuffix("_ptr")
    o = f"  # kir BlockSum {dst} <- {s.acc} (per-program sum, {dtype(s.dtype)}" + (
        "; the program's slot: ordered combine)" if s.ordered else ")"
    )
    v = f"tl.sum({s.acc}, 0)" + (f" * {s.scale}" if s.scale else "")
    yield (
        s,
        f"{ind}{'tl.store' if s.ordered else 'tl.atomic_add'}({value(s.ptr)}, "
        f"({v}).to({dtype(s.dtype)}))" + o,
    )


def _emit_TileLoad(ir, s, ind):
    o = f"  # kir TileLoad {s.name}"
    mask = f", mask={value(s.mask)}, other={value(s.other)}" if s.mask else ""
    yield s, f"{ind}{s.name} = tl.load({value(s.addr)}{mask})" + o


def _emit_TileStore(ir, s, ind):
    o = f"  # kir TileStore <- {value(s.src)} (program-owned)"
    yield s, f"{ind}tl.store({value(s.addr)}, {value(s.src)}, mask={value(s.mask)})" + o


def _emit_SharedRows(ir, s, ind):
    layout = (
        f"axes {s.axes}, minor {s.minor}, pitch {s.pitch}, bytes {s.capacity_bytes}"
    )
    yield s, f"{ind}{s.name} = {s.source}  # kir SharedRows {layout}"


def _packet_address(split, packet, part):
    source = "tl.program_id(1).to(tl.int64)"
    row = f"({source} * {split.parts} + {part})"
    base = f"{packet.pointer} + {row} * {packet.width}"
    return f"{base} + tl.arange(0, {packet.width})" if packet.shape else base


def _emit_Publish(ir, s, ind):
    split = s.split
    for p in split.packets:
        addr = _packet_address(split, p, "tl.program_id(0)")
        tile = f"tl.reshape({p.partial}, ({p.width},))" if p.shape else p.partial
        yield s, f"{ind}tl.store({addr}, {tile})"
    yield s, f"{ind}tl.debug_barrier()  # kir Publish: complete every lane's stores"
    addr = f"{split.counter} + tl.program_id(1)"
    yield (
        s,
        (
            f'{ind}{s.last} = tl.atomic_add({addr}, 1, sem="acq_rel", scope="gpu")'
            f" == {split.parts - 1}"
        ),
    )


def _emit_Acquire(ir, s, ind):
    split = s.split
    yield s, f"{ind}tl.debug_barrier()  # kir Acquire: distribute the last ticket"
    for p in split.packets:
        dt = dtype(p.accum)
        yield s, f"{ind}{p.result} = tl.full({p.shape!r}, 0, {dt})"
        for part in split.order:
            addr = _packet_address(split, p, part)
            load = f'tl.load({addr}, cache_modifier=".cg").to({dt})'
            tile = f"tl.reshape({load}, {p.shape!r})" if p.shape else load
            yield s, f"{ind}{p.result} += {tile}"
    addr = f"{split.counter} + tl.program_id(1)"
    yield s, f'{ind}tl.atomic_xchg({addr}, 0, sem="relaxed", scope="gpu")'


def _emit_DotAccum(ir, s, ind):
    description = f"{s.a}^T {s.b}" if s.trans == "a" else f"{s.a} {s.b}^T"
    o = f"  # kir DotAccum {s.acc} <- {description} (dot unit, {value(s.prec)})"
    ab = f"tl.trans({s.a}), {s.b}" if s.trans == "a" else f"{s.a}, tl.trans({s.b})"
    if s.order == "seeded":
        yield (
            s,
            f"{ind}{s.acc} = tl.dot({ab}, acc={s.acc}, input_precision={value(s.prec)})"
            + o,
        )
        return
    yield s, f"{ind}{s.acc} += tl.dot({ab}, input_precision={value(s.prec)})" + o


def _emit_RowSum(ir, s, ind):
    o = f"  # kir RowSum {s.name} ({'axis 0, ' if s.axis == 0 else ''}order {s.order})"
    if s.order == "tree":
        yield s, f"{ind}{s.name} = _tree_ax{s.axis}({value(s.value)}, {s.log})" + o
    else:
        yield s, f"{ind}{s.name} = tl.sum({value(s.value)}, axis={s.axis})" + o


def _emit_RowSelect(ir, s, ind):
    o = f"  # kir RowSelect {s.name} <- {s.tile} row {value(s.row)} (exact)"
    yield (
        s,
        f"{ind}{s.name} = tl.sum(tl.where({s.index}[:, None] == {value(s.row)}, "
        f"{s.tile}, "
        "0.0), axis=0)" + o,
    )


EFFECTS = {
    K.Block: _emit_Block,
    K.Compute: _emit_Compute,
    K.LoadIn: _emit_LoadIn,
    K.Layout: _emit_Layout,
    K.Timestamp: _emit_Timestamp,
    K.Zeros: _emit_Zeros,
    K.Let: _emit_Let,
    K.Store: _emit_Store,
    K.Accum: _emit_Accum,
    K.Gram: _emit_Gram,
    K.GramSplit: _emit_GramSplit,
    K.TileAccum: _emit_TileAccum,
    K.TileOrdered: _emit_TileOrdered,
    K.TileAtomic: _emit_TileAtomic,
    K.Return: _emit_Return,
    K.Barrier: _emit_Barrier,
    K.BlockSum: _emit_BlockSum,
    K.TileLoad: _emit_TileLoad,
    K.TileStore: _emit_TileStore,
    K.DotAccum: _emit_DotAccum,
    K.SharedRows: _emit_SharedRows,
    K.Publish: _emit_Publish,
    K.Acquire: _emit_Acquire,
    K.RowSum: _emit_RowSum,
    K.RowSelect: _emit_RowSelect,
}


def _effect(ir, s, ind):
    try:
        state = _STATE.get()
        emit = (state.effects if state else EFFECTS)[type(s)]
    except KeyError:
        raise TypeError(f"no printer for {type(s).__name__}") from None
    yield from emit(ir, s, ind) or ()


def _block(ir, b: K.Block, ind: str):
    if b.kind == "nest":
        yield (
            b,
            f"{ind}{line(b.header)}"
            + ("  # kir nest (layout)" if b.opens_scope else ""),
        )
        for e in b.body:
            yield from _effect(ir, e, ind + "    ")
        return
    if b.kind == "loop":
        yield b, f"{ind}# ---- {b.name} ----"
        head = line(b.header)
        yield b, f"{ind}{head}  # kir loop {b.name!r}: the view loop (layout)"
        for e in b.pre:
            yield from _effect(ir, e, ind + "    ")
        for e in b.body:
            yield from _effect(ir, e, ind + "    ")
        return
    yield b, f"{ind}# ---- {b.name} ----"
    for e in b.body:
        yield from _effect(ir, e, ind)


def lines_of(ir: K.KernelIR):
    """(effect, line) of the kernel body, in order (`kernel_text` joins them)."""
    for b in ir.blocks:
        yield from _effect(ir, b, "    ")


def kernel_text(
    ir: K.KernelIR,
    *,
    opaque_columns=False,
    state=None,
    decorator="@triton.jit",
    definitions=None,
    prologue=(),
) -> KernelText:
    if ir.params is None:
        raise ValueError(f"{ir.name}: print before the signature pass")
    state = state or _RenderState()
    state.keep_nan = ir.keep_nan
    state.opaque_columns = opaque_columns
    if opaque_columns:  # a lane Gram column is opaque where it is made, so
        # every use is (a Schur row's too), not only the tile's
        state.opaque_made = frozenset(
            x.origin
            for e in K.walk(ir.blocks)
            if isinstance(e, (K.Gram, K.GramSplit))
            for row in (e.cols if isinstance(e, K.Gram) else e.cols_a + e.cols_b)
            for x in row.values()
            if x.op != "in" and "lane" in x.level and x.ty.dtype == "f32"
        )
    token = _STATE.set(state)
    try:
        body = [ln for _, ln in lines_of(ir)]
    finally:
        _STATE.reset(token)
    nospec = list(ir.do_not_specialize)
    if ir.runtime_integers:
        nospec.extend(
            n
            for n, ann, _ in ir.params
            if (ann or ir.param_types.get(n)) in K.INTS and n not in nospec
        )
    align = [n for n, _, _ in ir.params if n in ir.do_not_specialize_on_alignment]
    options = []
    if nospec:
        options.append(f"do_not_specialize={nospec!r}")
    if align:
        options.append(f"do_not_specialize_on_alignment={align!r}")
    jit = decorator + (f"({', '.join(options)})" if options else "")
    head = [jit, f"def {ir.name}("]
    for nm, ann, default in ir.params:
        head.append(
            f"    {nm}"
            + (f": {dtype(ann)}" if ann else "")
            + (f" = {default}" if default is not None else "")
            + ","
        )
    head.append("):")
    text = KernelText(
        "\n".join([*head, *prologue, *body]) + "\n",
        sorted(ir.helpers | state.helpers),
        state.libraries,
        definitions,
    )
    found = literals.printed_sites(text, ir)
    if found:
        raise K.VerifyError(
            f"{ir.name}: a float literal Triton rounds to fp32 against an fp64 operand "
            f"(literals.printed_sites): " + "; ".join(map(str, found[:6]))
        )
    return text


def fresh(k: K.KernelIR) -> K.KernelIR:
    """A template's kernel IR, not yet through the pipeline (the passes rewrite it in
    place, once)."""
    if not isinstance(k, K.KernelIR):
        raise TypeError(
            "a kernel is a template's kernel IR (build.KernelBuilder), not "
            f"{type(k).__name__}"
        )
    if k.consumed:
        raise ValueError(
            f"kernel {k.name}: its kernel IR has been through the pass pipeline "
            "already; build it again (the passes rewrite it in place)"
        )
    return k


def source(
    k: K.KernelIR, disabled: frozenset = frozenset(), *, opaque_columns=False
) -> KernelText:
    """The kernel's Triton text: its kernel IR through the pass pipeline (minus
    `disabled`), then the printer."""
    from . import passes

    return kernel_text(passes.run(fresh(k), disabled), opaque_columns=opaque_columns)


def module(
    header: dict,
    *texts: KernelText,
    imports="import triton\nimport triton.language as tl\n",
    library_import="from triton.language.extra.cuda import libdevice\n",
) -> str:
    """A generated module's text: one `# <key>: <value>` comment per `header` item (what
    the module was made for, for a reader: the module is content-addressed by its whole
    text), the imports (libdevice only where a kernel calls it), the device helpers the
    kernels print (each once: the loader refuses a rebound name), then the kernels'
    texts."""
    helpers, kernels, libraries = {}, [], set()
    for t in texts:
        if not isinstance(t, KernelText):
            raise TypeError("module expects kernels rendered by kernel_text/source")
        for h in t.helpers:
            if h not in helpers:
                helpers[h] = t.definitions[h]
        libraries.update(t.libraries)
        kernels.append(t.body.rstrip("\n") + "\n")
    body = "".join(code + "\n\n" for code in helpers.values()) + "\n\n".join(kernels)
    return (
        "# GENERATED by dsolve.compiler -- do not edit\n"
        + "".join(f"# {k}: {v}\n" for k, v in header.items())
        + imports
        + (library_import if "libdevice" in libraries else "")
        + "\n\n"
        + body
    )


# Physical Gluon placement for the same typed operations and module assembler.
GLUON_IMPORTS = """from triton.experimental import gluon
from triton.experimental.gluon import language as tl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
"""
GLUON_TILE = "tl.BlockedLayout([1, 1], [32, 1], [1, tl.num_warps()], [0, 1])"
GLUON_LANES = "tl.BlockedLayout([1], [32], [tl.num_warps()], [0])"
GLUON_ROW = "tl.BlockedLayout([1, 1], [1, 32], [tl.num_warps(), 1], [1, 0])"
GLUON_PROLOGUE = (
    f"    Layout: tl.constexpr = {GLUON_TILE}",
    f"    Lanes: tl.constexpr = {GLUON_LANES}",
)
GLUON_ROW_PROLOGUE = (
    f"    RowLayout: tl.constexpr = {GLUON_ROW}",
    "    Lanes: tl.constexpr = tl.SliceLayout(0, RowLayout)",
    "    WarpAxis: tl.constexpr = tl.SliceLayout(1, RowLayout)",
    f"    FlatLanes: tl.constexpr = {GLUON_LANES}",
    f"    Layout: tl.constexpr = {GLUON_TILE}",
)


_MMA1688 = "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"


def _schur_tile_helper(prec, paired=False, checked=False, chains=False):
    x3 = prec == "tf32x3"
    pairs = (("la", "hb"), ("ha", "lb"), ("ha", "hb")) if x3 else (("ha", "hb"),)
    ptx = [
        "{ .reg .pred on; .reg .f32 sums<4>; "
        ".reg .b32 xa<8>, xb<4>, ha<4>, hb<2>" + (", la<4>, lb<2>;" if x3 else ";"),
        *(f"mov.b32 ${i}, ${7 + i};" for i in range(4)),
        "setp.ne.u32 on, $5, 0; @!on bra.uni tile_end;",
        *(f"mov.b32 sums{i}, 0;" for i in range(4)),
    ]
    accumulators = ("sums", "chain1_", "chain2_") if chains else ("sums",) * 3
    if chains:
        ptx += [".reg .f32 chain1_<4>, chain2_<4>;"]
        ptx += [f"mov.b32 {a}{i}, 0;" for a in accumulators[1:] for i in range(4)]
    body_start = len(ptx)
    for h in range(2):
        for s in range(2):
            ix = ",".join(f"xa{4 * (j // 2) + 2 * (j % 2) + s}" for j in range(4))
            address = f"$11+{h * 576}" if paired and s else f"$4+{(h + s * 2) * 576}"
            ptx.append(f"ld.shared.v4.b32 {{{ix}}}, [{address}];")
        ptx.append(f"ld.shared.v4.b32 {{xb0,xb1,xb2,xb3}}, [$6+{h * 576}];")
        for u in range(2):
            ptx += [f"cvt.rna.tf32.f32 ha{i}, xa{4 * u + i};" for i in range(4)]
            ptx += [f"cvt.rna.tf32.f32 hb{i}, xb{2 * u + i};" for i in range(2)]
            if x3:
                ptx += [
                    f"sub.rn.f32 la{i}, xa{4 * u + i}, ha{i}; "
                    f"and.b32 la{i}, la{i}, 0xffffe000;"
                    for i in range(4)
                ]
                ptx += [
                    f"sub.rn.f32 lb{i}, xb{2 * u + i}, hb{i}; "
                    f"and.b32 lb{i}, lb{i}, 0xffffe000;"
                    for i in range(2)
                ]
            ptx += [
                f"{_MMA1688} {{{c}0,{c}1,{c}2,{c}3}}, {{{a}0,{a}1,{a}2,{a}3}}, "
                f"{{{b}0,{b}1}}, {{{c}0,{c}1,{c}2,{c}3}};"
                for (a, b), c in zip(pairs, accumulators)
            ]
    if checked:
        # The row vote proves finite magnitudes below 2**127 unless flag 2 is set.
        # Keep only one native fragment live; the exceptional path uses RNA.
        body = ptx[body_start:]
        fast = []
        for line in body:
            if line.startswith("cvt.rna.tf32.f32 "):
                hi, value = (
                    line.removeprefix("cvt.rna.tf32.f32 ").removesuffix(";").split(", ")
                )
                line = f"add.u32 {hi}, {value}, 4096; and.b32 {hi}, {hi}, 0xffffe000;"
            fast.append(line)
        ptx[body_start:] = [
            ".reg .pred exc;",
            f"setp.ne.u32 exc, ${12 if paired else 11}, 0;",
            "@exc bra.uni tile_special;",
            *fast,
            "bra.uni tile_finish;",
            "tile_special:",
            *body,
            "tile_finish:",
        ]
    if chains:
        ptx += [
            f"add.rn.f32 sums{i}, sums{i}, {a}{i};"
            for a in accumulators[1:]
            for i in range(4)
        ]
    asm = "\n".join(
        ptx + [f"add.rn.f32 ${i}, ${i}, sums{i};" for i in range(4)] + ["tile_end: }"]
    )
    suffix, operand = ("_pair", ", a2_ptr") if paired else ("", "")
    constraint = ",r" if paired else ""
    tail = ("_checked" if checked else "") + ("_chains" if chains else "")
    exceptional = ", exceptional" if checked else ""
    if checked:
        constraint += ",r"
    return (
        f"@gluon.jit\ndef _schur_tile{suffix}_{prec}{tail}"
        f"(a_ptr, active, b_ptr, s0, s1, s2, s3{operand}{exceptional}):\n"
        f"    return tl.inline_asm_elementwise({asm!r}, "
        f"'=&f,=&f,=&f,=&f,r,r,r,f,f,f,f{constraint},~{{memory}}',\n"
        f"        [a_ptr, active.to(tl.int32), b_ptr, s0, s1, s2, s3{operand}"
        f"{exceptional + '.to(tl.int32)' if checked else ''}], "
        f"dtype=(tl.float32,)*4, is_pure=False, pack=1)\n"
    )


def _transpose_columns(blocks, lane, first):
    ptx = []
    for s in range(blocks):
        ptx += [f"mov.b32 r{j}, ${first + 8 * s + j};" for j in range(8)]
        for bit in (1, 2, 4):
            ptx.append(f"and.b32 t, ${lane}, {4 * bit}; setp.ne.u32 right, t, 0;")
            ptx += [
                f"selp.b32 send, r{j}, r{j + bit}, right; "
                f"shfl.sync.bfly.b32 peer, send, {4 * bit}, 31, -1; "
                f"selp.b32 r{j}, peer, r{j}, right; "
                f"selp.b32 r{j + bit}, r{j + bit}, peer, right;"
                for j in range(8)
                if not (j & bit)
            ]
        ptx += [f"mov.b32 x{4 * (j // 2) + 2 * (j % 2) + s}, r{j};" for j in range(8)]
    return ptx


def _direct_gram_helper(prec, full):
    nout, x3 = (8 if full else 4), (prec == "tf32x3")
    pairs = (("l", "h"), ("h", "l"), ("h", "h")) if x3 else (("h", "h"),)
    ptx = [
        f"{{ .reg .f32 sums<{nout}>; .reg .b32 x<16>, h<4>"
        + (", l<4>;" if x3 else ";")
        + " .reg .pred right; .reg .b32 t, send, peer, r<8>;",
        *(f"mov.b32 ${i}, ${nout + 18 + i};" for i in range(nout)),
        f"setp.eq.u32 right, ${nout + 1}, 0; @right bra.uni gram_end;",
        *(f"mov.b32 sums{i}, 0;" for i in range(nout)),
    ]
    ptx += _transpose_columns(2, nout, nout + 2)
    for k in range(4):
        ptx += [f"cvt.rna.tf32.f32 h{i}, x{4 * k + i};" for i in range(4)]
        if x3:
            ptx += [
                f"sub.rn.f32 l{i}, x{4 * k + i}, h{i}; and.b32 l{i}, l{i}, 0xffffe000;"
                for i in range(4)
            ]
        for a, b in pairs:
            af = f"{{{a}0,{a}1,{a}2,{a}3}}"
            ptx.append(
                f"{_MMA1688} {{sums0,sums1,sums2,sums3}}, {af}, {{{b}0,{b}2}}, "
                f"{{sums0,sums1,sums2,sums3}};"
            )
            if full:
                ptx.append(
                    f"{_MMA1688} {{sums4,sums5,sums6,sums7}}, {af}, {{{b}1,{b}3}}, "
                    f"{{sums4,sums5,sums6,sums7}};"
                )
    asm = "\n".join(
        ptx
        + [f"add.rn.f32 ${i}, ${i}, sums{i};" for i in range(nout)]
        + ["gram_end: }"]
    )
    args = [
        "lane",
        "active",
        *(f"r{i}" for i in range(16)),
        *(f"s{i}" for i in range(nout)),
    ]
    cons = ",".join(["=&f"] * nout + ["r", "r"] + ["f"] * (16 + nout))
    return (
        f"@gluon.jit\ndef _direct_gram_{16 if full else 8}_{prec}({', '.join(args)}):\n"
        f"    return tl.inline_asm_elementwise({asm!r}, {cons!r}, "
        f"[{', '.join(args)}],\n"
        f"        dtype=(tl.float32,)*{nout}, is_pure=True, pack=1)\n"
    )


def _symmetric_gram_helper(columns):
    """Pack each ordered eight-column pair as [H_i; L_i] H_j^T. Its four
    result words per lane are two HH and two LH entries in row lane//4.
    Transpose the opposite pair's LH fragment to recover the HL term."""
    blocks = (len(columns) + 7) // 8
    assert blocks in (1, 2)
    width, nout = 8 * blocks, 4 * blocks
    args = [
        "lane",
        "active",
        *(f"r{i}" for i in range(width)),
        *(f"s{i}" for i in range(nout)),
    ]
    first = nout + 2
    ptx = [
        "{ .reg .pred right; .reg .b32 t, send, peer, r<8>, x<16>, h<4>, l<4>;",
        ".reg .f32 lh0, lh1, hl, both;",
        *(f".reg .f32 p{i}{j}_<4>;" for i in range(blocks) for j in range(blocks)),
        *(f"mov.b32 ${i}, ${first + width + i};" for i in range(nout)),
        f"setp.eq.u32 right, ${nout + 1}, 0; @right bra.uni gram_end;",
        *_transpose_columns(blocks, nout, first),
    ]
    for i in range(blocks):
        for j in range(blocks):
            ptx.extend(f"mov.b32 p{i}{j}_{v}, 0;" for v in range(4))
    for k in range(4):
        for g in range(blocks):
            for v in (g, g + 2):
                ptx += [
                    f"cvt.rna.tf32.f32 h{v}, x{4 * k + v};",
                    f"sub.rn.f32 l{v}, x{4 * k + v}, h{v}; "
                    f"and.b32 l{v}, l{v}, 0xffffe000;",
                ]
        for i in range(blocks):
            for j in range(blocks):
                acc = "{" + ",".join(f"p{i}{j}_{v}" for v in range(4)) + "}"
                ptx.append(
                    f"{_MMA1688} {acc}, {{h{i},l{i},h{i + 2},l{i + 2}}}, "
                    f"{{h{j},h{j + 2}}}, {acc};"
                )
    # For output (r,c), c=2*(lane%4)+v. The source lane for (c,r)
    # is 4*c+r//2, and the source word is 2+r%2, including on the diagonal.
    ptx += [f"and.b32 t, ${nout}, 4; setp.ne.u32 right, t, 0;"]
    for v in range(2):
        ptx += [
            f"and.b32 t, ${nout}, 3; shl.b32 t, t, 3; shr.u32 peer, ${nout}, 3;",
            f"add.u32 t, t, peer; add.u32 t, t, {4 * v};",
        ]
        for i in range(blocks):
            for j in range(blocks):
                out = 4 * j + 2 * i + v
                ptx += [
                    f"shfl.sync.idx.b32 lh0, p{j}{i}_2, t, 31, -1;",
                    f"shfl.sync.idx.b32 lh1, p{j}{i}_3, t, 31, -1;",
                    "selp.f32 hl, lh1, lh0, right;",
                    f"add.rn.f32 both, p{i}{j}_{2 + v}, hl; "
                    f"add.rn.f32 both, p{i}{j}_{v}, both;",
                    f"add.rn.f32 ${out}, ${out}, both;",
                ]
    asm = "\n".join(ptx + ["gram_end: }"])
    fn = f"_direct_gram_symmetric_{width}"
    cons = ",".join(["=&f"] * nout + ["r", "r"] + ["f"] * (width + nout))
    return fn, (
        f"@gluon.jit\ndef {fn}({', '.join(args)}):\n"
        f"    return tl.inline_asm_elementwise({asm!r}, {cons!r}, [{', '.join(args)}], "
        f"dtype=(tl.float32,)*{nout}, is_pure=True, pack=1)\n"
    )


def _packed_index(axis, columns):
    """Original column to fragment position. Omitted columns publish zero."""
    index = "-1"
    for packed, original in reversed(list(enumerate(columns))):
        index = f"tl.where({axis} == {original}, {packed}, {index})"
    return index


GLUON_HELPERS = {
    "_view_table_base": (
        "@gluon.jit\n"
        "def _view_table_base(N: tl.constexpr):\n"
        '    return tl.inline_asm_elementwise(".shared .align 16 .b32 '
        '_dmap_views[$1]; mov.u32 $0, _dmap_views;", "=r,n", [N], '
        "dtype=tl.int32, is_pure=False, pack=1)\n"
    ),
    "_warp_any": (
        "@gluon.jit\n"
        "def _warp_any(mask, B: tl.constexpr):\n"
        "    live = mask.to(tl.int32)\n"
        "    if B < 32:\n"
        "        # Hardware lane masks differ across replicas of a narrow logical "
        "row.\n"
        "        # Vote on the entire physical warp before contracting the logical "
        "axis.\n"
        '        live = tl.inline_asm_elementwise("{ .reg .pred p; setp.ne.u32 '
        'p,$1,0; vote.sync.any.pred p,p,-1; selp.u32 $0,1,0,p; }",\n'
        '                                        "=r,r", [live], dtype=tl.int32, '
        "is_pure=True, pack=1)\n"
        "    return tl.max(live, 1)[:, None]\n"
    ),
    "_warp_sum": (
        "@gluon.jit\n"
        "def _warp_sum(warp, partial, tile):\n"
        "    if tile.dtype == tl.float32:\n"
        '        widen: tl.constexpr = "cvt.f64.f32 x, $3;"\n'
        '        constraints: tl.constexpr = "=&d,r,d,f"\n'
        "    else:\n"
        "        tl.static_assert(tile.dtype == tl.float64)\n"
        '        widen: tl.constexpr = "mov.b64 x, $3;"\n'
        '        constraints: tl.constexpr = "=&d,r,d,d"\n'
        "    return tl.inline_asm_elementwise(\n"
        '        "{ .reg .pred p; .reg .f64 x; mov.b64 $0,$2; setp.ne.u32 p,$1,0; @p '
        'bra.uni cost_end; "\n'
        '        + widen + " add.rn.f64 $0,$0,x; cost_end: }", constraints, [warp, '
        "partial, tile],\n"
        "        dtype=tl.float64, is_pure=True, pack=1)\n"
    ),
    "_product": """@gluon.jit
def _product(a, b, seed, PREC: tl.constexpr, SEEDED: tl.constexpr):
    if PREC == "ieee":
        M: tl.constexpr = seed.type.layout
    elif len(seed.shape) == 3:
        M: tl.constexpr = tl.NVMMADistributedLayout(
            version=[2, 0], warps_per_cta=[tl.num_warps(), 1, 1],
            instr_shape=[1, 16, 8])
    else:
        MW: tl.constexpr = min(tl.num_warps(), max(1, seed.shape[0] // 16))
        M: tl.constexpr = tl.NVMMADistributedLayout(
            version=[2, 0], warps_per_cta=[MW, tl.num_warps() // MW],
            instr_shape=[16, 8])
    al = tl.convert_layout(a, tl.DotOperandLayout(0, M, 0 if PREC == "ieee" else 1))
    bl = tl.convert_layout(b, tl.DotOperandLayout(1, M, 0 if PREC == "ieee" else 1))
    if SEEDED:
        t = tl.convert_layout(seed, M)
    else:
        t = tl.zeros(seed.shape, tl.float32, M)
    if PREC == "ieee":
        t = tl.dot_fma(al, bl, t)
    elif PREC == "tf32":
        t = mma_v2(al, bl, t, input_precision="tf32")
    else:
        ah = tl.inline_asm_elementwise("cvt.rna.tf32.f32 $0, $1;", "=f,f", [al],
                                       dtype=tl.float32, is_pure=True, pack=1)
        bh = tl.inline_asm_elementwise("cvt.rna.tf32.f32 $0, $1;", "=f,f", [bl],
                                       dtype=tl.float32, is_pure=True, pack=1)
        ar = ((al-ah).to(tl.int32, bitcast=True) & -8192).to(tl.float32, bitcast=True)
        br = ((bl-bh).to(tl.int32, bitcast=True) & -8192).to(tl.float32, bitcast=True)
        t = mma_v2(ar, bh, t, input_precision="tf32")
        t = mma_v2(ah, br, t, input_precision="tf32")
        t = mma_v2(ah, bh, t, input_precision="tf32")
    rounded = tl.convert_layout(t, seed.type.layout)
    if SEEDED:
        return rounded
    return seed + rounded
""",
    "_pool_base": (
        "@gluon.jit\n"
        "def _pool_base(N: tl.constexpr):\n"
        '    return tl.inline_asm_elementwise(".shared .align 16 .b32 '
        '_dmap_pool[$1]; mov.u32 $0, _dmap_pool;", "=r,n", [N], dtype=tl.int32, '
        "is_pure=False, pack=1)\n"
    ),
    "_put64": (
        "@gluon.jit\n"
        "def _put64(addr, val):\n"
        '    tl.inline_asm_elementwise("st.shared.f64 [$1], $2; mov.u32 $0, 0;", '
        '"=r,r,d,~{memory}", [addr, val], dtype=tl.int32, is_pure=False, pack=1)\n'
    ),
    "_get64": (
        "@gluon.jit\n"
        "def _get64(addr):\n"
        '    return tl.inline_asm_elementwise("ld.shared.f64 $0, [$1];", '
        '"=d,r,~{memory}", [addr], dtype=tl.float64, is_pure=False, pack=1)\n'
    ),
    "_warp_sync": (
        "@gluon.jit\n"
        "def _warp_sync(token):\n"
        '    tl.inline_asm_elementwise("bar.warp.sync -1; mov.u32 $0, $1;", '
        '"=r,r,~{memory}", [token], dtype=tl.int32, is_pure=False, pack=1)\n'
    ),
    "_exchange_base": (
        "@gluon.jit\n"
        "def _exchange_base():\n"
        '    return tl.inline_asm_elementwise(".shared .align 8 .b64 '
        '_dmap_ready; mov.u32 $0, _dmap_ready;", "=r", [], '
        "dtype=tl.int32, is_pure=False, pack=1)\n"
    ),
    "_exchange_init": (
        "@gluon.jit\n"
        "def _exchange_init(ready, tid, COUNT: tl.constexpr):\n"
        '    tl.inline_asm_elementwise("{ .reg .pred p; setp.eq.u32 p,$2,0; '
        '@p mbarrier.init.shared.b64 [$1],$3; mov.u32 $0,0; }", '
        '"=r,r,r,n,~{memory}", [ready, tid, COUNT], dtype=tl.int32, '
        "is_pure=False, pack=1)\n"
    ),
    "_exchange_arrive": (
        "@gluon.jit\n"
        "def _exchange_arrive(ready, tid):\n"
        '    return tl.inline_asm_elementwise("mbarrier.arrive.shared.b64 '
        '$0,[$1];", "=l,r,r,~{memory}", [ready, tid], dtype=tl.int64, '
        "is_pure=False, pack=1)\n"
    ),
    "_exchange_wait": (
        "@gluon.jit\n"
        "def _exchange_wait(ready, token):\n"
        '    tl.inline_asm_elementwise("{ .reg .pred p; exchange_wait: '
        "mbarrier.test_wait.shared.b64 p,[$1],$2; @!p bra.uni exchange_wait; "
        'mov.u32 $0,0; }", "=r,r,l,~{memory}", [ready, token], dtype=tl.int32, '
        "is_pure=False, pack=1)\n"
    ),
    "_lane_id": (
        "@gluon.jit\n"
        "def _lane_id(x):\n"
        '    return tl.inline_asm_elementwise("mov.u32 $0, %tid.x; and.b32 $0, $0, '
        '31;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1)\n'
    ),
    "_vec_addr": (
        "@gluon.jit\n"
        "def _vec_addr(base, row, lane):\n"
        "    return base + ((row // 8) * 288 + (lane // 16) * 144 + (row % 8) * 16 + "
        "(lane % 4) * 4 + (lane % 16) // 4) * 4\n"
    ),
    "_smem_put_m": (
        "@gluon.jit\n"
        "def _smem_put_m(addr, val, mask):\n"
        '    tl.inline_asm_elementwise("{ .reg .pred p; setp.ne.u32 p, $3, 0; @p '
        'st.shared.f32 [$1], $2; mov.u32 $0, 0; }", "=r,r,f,r,~{memory}", [addr, '
        "val, mask.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1)\n"
    ),
    "_smem_get": (
        "@gluon.jit\n"
        "def _smem_get(addr):\n"
        '    return tl.inline_asm_elementwise("ld.shared.f32 $0, [$1];", '
        '"=f,r,~{memory}", [addr], dtype=tl.float32, is_pure=False, pack=1)\n'
    ),
    "_put_row_m": (
        "@gluon.jit\n"
        "def _put_row_m(base, row, lane, val, mask):\n"
        "    _smem_put_m(_vec_addr(base, row, lane), val, mask)\n"
    ),
    "_add_row_m": (
        "@gluon.jit\n"
        "def _add_row_m(base, row, lane, val, mask):\n"
        '    tl.inline_asm_elementwise("{ .reg .pred p; .reg .f32 t; setp.ne.u32 p, '
        '$3, 0; @p atom.shared.add.f32 t, [$1], $2; mov.u32 $0, 0; }", '
        '"=r,r,f,r,~{memory}", [_vec_addr(base, row, lane), val, mask.to(tl.int32)], '
        "dtype=tl.int32, is_pure=False, pack=1)\n"
    ),
    "_add_row_w0": (
        "@gluon.jit\n"
        "def _add_row_w0(base, row, lane, val, mask):\n"
        '    tl.inline_asm_elementwise("{ .reg .pred p; .reg .f32 t; setp.ne.u32 p, '
        "$3, 0; @p ld.shared.f32 t, [$1]; @p add.rn.f32 t, t, $2; @p st.shared.f32 "
        '[$1], t; mov.u32 $0, 0; }", "=r,r,f,r,~{memory}", [_vec_addr(base, row, '
        "lane), val, mask.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1)\n"
    ),
    "_get_row": (
        "@gluon.jit\n"
        "def _get_row(base, row, lane):\n"
        "    return _smem_get(_vec_addr(base, row, lane))\n"
    ),
    "_support_max": (
        "@gluon.jit\n"
        "def _support_max(x):\n"
        "    return tl.inline_asm_elementwise("
        '"{ .reg .pred p, q; setp.eq.f32 p, $1, 0f40000000; '
        "vote.sync.any.pred p, p, -1; setp.ne.f32 q, $1, 0f00000000; "
        "vote.sync.any.pred q, q, -1; "
        "selp.f32 $0, 0f3F800000, 0f00000000, q; "
        '@p mov.f32 $0, 0f40000000; }", '
        '"=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)\n'
    ),
    "_schur_tile_tf32x3": _schur_tile_helper("tf32x3"),
    "_schur_tile_tf32": _schur_tile_helper("tf32"),
    "_schur_tile_ieee": (
        "@gluon.jit\n"
        "def _schur_tile_ieee(base_a, base_b, r0, c0, lane, active, s0, s1, s2, s3):\n"
        "    ra0, cb0 = r0 + lane // 4, c0 + (lane % 4) * 2\n"
        "    p0 = tl.full(s0.shape, 0.0, tl.float32, s0.type.layout)\n"
        "    p1, p2, p3 = p0, p0, p0\n"
        "    for k in tl.static_range(32):\n"
        "        a0, a1 = _get_row(base_a, tl.where(active, ra0, 0), k), "
        "_get_row(base_a, tl.where(active, ra0 + 8, 0), k)\n"
        "        b0, b1 = _get_row(base_b, tl.where(active, cb0, 0), k), "
        "_get_row(base_b, tl.where(active, cb0 + 1, 0), k)\n"
        "        p0, p1, p2, p3 = p0 + a0 * b0, p1 + a0 * b1, p2 + a1 * b0, p3 + a1 "
        "* b1\n"
        "    return tl.where(active, s0 + p0, s0), tl.where(active, s1 + p1, s1), "
        "tl.where(active, s2 + p2, s2), tl.where(active, s3 + p3, s3)\n"
    ),
    "_direct_gram_16_tf32x3": _direct_gram_helper("tf32x3", True),
    "_direct_gram_8_tf32x3": _direct_gram_helper("tf32x3", False),
    "_direct_gram_16_tf32": _direct_gram_helper("tf32", True),
    "_direct_gram_8_tf32": _direct_gram_helper("tf32", False),
}


def _gluon_refuse(ir, operation):
    raise refuse_setting(
        "Gluon member", ir.name, f"no lowering for {operation}", "use the stock member"
    )


def _gluon_expand(x, axis):
    suffix = "[:, None]" if axis == 1 else "[None, :]"
    return f"tl.convert_layout({x}, tl.SliceLayout({axis}, Layout)){suffix}"


GLUON_OPS = OPS | {
    "bcast": lambda v, a: _gluon_expand(a[0], int(v.attrs == "row")),
    **{
        op: lambda v, a: _gluon_refuse(_STATE.get().ir, v.op)
        for op in ("lane_scan", "lane_or")
    },
    "arange": lambda v, a: f"tl.arange({a[0]}, {a[1]}, layout=Lanes)",
    "div_rn": lambda v, a: f"tl.div_rn({a[0]}, {a[1]})",
}


def _gluon_zeros(ir, s, ind):
    rank = len(s.shape)
    if rank > 2:
        _gluon_refuse(ir, f"rank-{rank} Zeros")
    layout = ("", ", Lanes", ", Layout")[rank]
    yield (
        s,
        f"{ind}{s.name} = tl.zeros({_shape(s.shape)}, {dtype(s.dtype)}{layout})",
    )


def _shared_storage(ir, s, tile):
    if reasons := s.check_tile(tile):
        _gluon_refuse(ir, ", ".join(reasons))
    if s.pitch & (s.pitch - 1):
        _gluon_refuse(ir, f"SharedRows pitch {s.pitch}")
    shape = list(tile.shape)
    shape[s.minor] = s.pitch
    order = [s.minor, 1 - s.minor]
    return (
        f"tl.allocate_shared_memory({dtype(tile.dtype)}, {shape}, "
        f"tl.SwizzledSharedLayout(1, 1, 1, {order}))"
    )


def _gluon_shared(ir, s, ind):
    tile = ir.types[s.source]
    buf = f"shared_{s.name}"
    yield s, f"{ind}{buf} = {_shared_storage(ir, s, tile)}"
    width = tile.shape[s.minor]
    view = buf if width == s.pitch else f"{buf}.slice(0, {width}, {s.minor})"
    yield s, f"{ind}{view}.store({s.source})"
    yield s, f"{ind}tl.barrier()"
    yield s, f"{ind}{s.name} = {view}.load(Layout)"


def _gluon_precision(ir, precision):
    if precision not in ("tf32x3", "tf32", "ieee"):
        _gluon_refuse(ir, f"dot precision {precision!r}")
    _STATE.get().helpers.add("_product")
    return repr(precision)


def _gluon_dot(ir, s, ind):
    if not isinstance(s.prec, K.Literal) or ir.types[s.acc.name].dtype != "f32":
        _gluon_refuse(ir, "DotAccum with dynamic precision or non-FP32 accumulator")
    precision = _gluon_precision(ir, s.prec.value)
    a, b = str(s.a), str(s.b)
    if s.trans == "a":
        a = f"tl.permute({a}, (1, 0))"
    else:
        b = f"tl.permute({b}, (1, 0))"
    yield (
        s,
        (
            f"{ind}{s.acc} = _product({a}, {b}, {s.acc}, {precision}, "
            f"{s.order == 'seeded'})"
        ),
    )


def _gluon_sum(ir, s, ind):
    if s.order == "tree":
        _gluon_refuse(ir, "fixed tree RowSum")
    yield (
        s,
        (
            f"{ind}{s.name} = tl.convert_layout(tl.sum({value(s.value)}, "
            f"axis={s.axis}), Lanes)"
        ),
    )


def _gluon_gram(ir, gram, ind, place=None):
    """A batch adds a view axis to the same per-view weighted Gram."""
    if gram.arithmetic != "f32":
        _gluon_refuse(ir, f"Gram with {gram.arithmetic} accumulator")
    precision = _gluon_precision(ir, gram.precision)
    pad, mask = gram.pad, name(gram.mask, ir)
    scale = name(gram.scale, ir)
    order, shape, layout = (1, 0), (pad, pad), "Layout"
    if place:
        w = place.warps
        mask = f"({mask} & (warp_lane % 32 < {place.points}))"
        order, shape, layout = (0, 2, 1), (w, pad, pad), "Batch"
    zero = f"tl.zeros({shape}, tl.float32, {layout})"
    terms = []
    for i, row in enumerate(gram.cols):
        if place:
            packed = []
            for c in range(pad):
                entry = name(row[c], ir) if c in row else "0."
                lane = f"col_{c}"
                yield gram, f"{ind}{lane} = tl.where({mask}, {entry} * {scale}, 0.)"
                packed.append(lane)
            # Join the two halves at each level. In the result each point lane
            # owns one contiguous row of weighted Jacobian entries.
            while len(packed) > 1:
                half = len(packed) // 2
                for c in range(half):
                    joined = f"tl.join({packed[c]}, {packed[c + half]})"
                    label = f"part_{half}_{c}"
                    dims = (w * 32, pad // half)
                    yield gram, f"{ind}{label} = tl.reshape({joined}, {dims})"
                    packed[c] = label
                del packed[half:]
            yield gram, f"{ind}x = tl.reshape({packed[0]}, ({w}, 32, {pad}))"
        else:
            cols = _tile_columns(ir, gram, row, scale, expand=_gluon_expand("{}", 1))
            yield gram, f"{ind}x = tl.where({_gluon_expand(mask, 1)}, {cols}, 0.)"
        terms.append(f"product_{i}")
        yield (
            gram,
            (
                f"{ind}product_{i} = _product(tl.permute(x, {order}), x, {zero}, "
                f"{precision}, True)"
            ),
        )
    yield gram, f"{ind}{gram.name} = " + " + ".join(terms)


def _shared_buffer(dt, count):
    layout = "tl.SwizzledSharedLayout(1, 1, 1, [0])"
    return f"tl.allocate_shared_memory({dt}, [{count}], {layout})"


def _need_helpers(state, *names):
    deps = {
        "_put_row_m": ("_vec_addr", "_smem_put_m"),
        "_add_row_m": ("_vec_addr",),
        "_add_row_w0": ("_vec_addr",),
        "_get_row": ("_vec_addr", "_smem_get"),
        "_schur_tile_ieee": ("_get_row", "_vec_addr", "_smem_get"),
    }
    stack = list(names)
    while stack:
        h = stack.pop()
        if h not in state.helpers:
            state.helpers.add(h)
            stack.extend(deps.get(h, ()))


def _gram_offsets(lane):
    return [
        f"({lane} // 4 + {8 * ((i // 2) % 2)}) * 16 + "
        f"({lane} % 4 * 2 + {8 * (i // 4) + (i % 2)})"
        for i in range(8)
    ]


def _active_gram_rows(ir, grams, producers, consumers, lines, points):
    """Slice the common SSA graph at the direct mask. Loads, mask dependencies
    and values observed by another consumer keep their original evaluation."""
    outside = set().union(*(e.rw(ir)[0] for e in consumers))
    controls = set().union(*(K.names((g.mask, g.scale), ir) for g in grams))
    outside |= controls
    # Distinct masks need separate live regions. Only share a region when all
    # of its columns have the same proof of liveness.
    common = grams and all(g.mask is grams[0].mask for g in grams)
    guard = grams[0].mask if common else None

    # A select's true operand may be arbitrarily nonfinite. Its literal false
    # arm is nevertheless exact. Vote on that select's predicate when the
    # Gram mask implies it. A broader vote preserves rows with other masks.
    def conjuncts(v):
        yield v
        if v.op == "and":
            for a in v.args:
                yield from conjuncts(a)

    selects = {}
    protected = controls.copy()
    cost_sums = _STATE.get().nest["cost_sums"]
    cost_inputs = {
        str(e.src)
        for e in consumers
        if isinstance(e, K.TileAccum) and str(e.dst) in cost_sums
    }
    for e in consumers:
        if isinstance(e, K.Let) and str(e.name) in cost_inputs:
            protected |= e.rw(ir)[0]
    for e in reversed(producers):
        reads, writes = e.rw(ir)
        if writes & protected:
            protected |= reads
        elif common and isinstance(e, K.Compute) and e.val.op == "where":
            pred, _, neutral = e.val.args
            if (
                neutral.op == "const"
                and neutral.attrs == 0
                and pred in conjuncts(guard)
            ):
                selects.setdefault(pred, set()).add(e)
    if selects:
        guard = max(selects, key=lambda pred: len(selects[pred]))
    boundaries = selects.get(guard, set())
    inner = set()
    for e in reversed(producers):
        reads, writes = e.rw(ir)
        if (
            common
            and isinstance(e, K.Compute)
            and (not outside & writes or e in boundaries)
        ):
            inner.add(e)
        else:
            outside |= reads
    # A value shared with a differently masked row can feed an unguarded
    # multiply (including 0 * NaN). Keep such consumers after the conditional
    # and preserve their arithmetic, even when their input select returns 0.
    guarded, delayed, post = set(), set(), []
    for e in producers:
        reads, writes = e.rw(ir)
        if e in inner and not reads & delayed:
            guarded |= writes
        elif reads & (guarded | delayed):
            inner.discard(e)
            post.append(e)
            delayed |= writes
        else:
            lines.extend(line for _, line in _effect(ir, e, "    "))
    if grams:
        _need_helpers(_STATE.get(), "_warp_any")
    for g in grams:
        lines.append(
            f"    _on_{g.name} = _warp_any(({name(g.mask, ir)}) & _active & "
            f"(_hw_lane < {points}), {points})"
        )
    if not inner:
        return
    outputs = {name(v, ir) for g in grams for row in g.cols for v in row.values()}
    outputs |= set().union(*(e.rw(ir)[0] for e in [*post, *consumers]))
    outputs = sorted(outputs & guarded)
    if not outputs:
        return
    # One CSE pass has already scheduled all consumers. Only materialize the
    # direct slice reaching these outputs (other dead producers need no work).
    needed, body = set(outputs), []
    for e in reversed(producers):
        if e in inner and e.name in needed:
            needed.remove(e.name)
            needed |= e.rw(ir)[0]
            body.append(e)
    args = sorted(needed)
    fn = "_active_columns_" + ir.name
    code = ["@gluon.jit", f"def {fn}({', '.join(['on', *args])}):", "    if on:"]
    for e in reversed(body):
        code.extend(line for _, line in _effect(ir, e, "        "))
    result = ", ".join(outputs)
    # Direct columns enter the declared FP32 product. The neutral value only
    # reaches that product under its false mask.
    neutral = {
        e.name: (
            f"tl.full((), {name(e.val.args[2], ir) if e in boundaries else '0'}, "
            f"{dtype(e.val.ty.dtype)})"
        )
        for e in body
        if e.name in outputs
    }
    code += [
        f"        return {result}",
        "    else:",
        "        return " + ", ".join(neutral[o] for o in outputs),
    ]
    state = _STATE.get()
    state.definitions[fn] = "\n".join(code)
    _need_helpers(state, fn)
    vote = f"_on_{grams[0].name}"
    if guard is not grams[0].mask:
        vote = "_on_shared"
        lines.append(
            f"    {vote} = _warp_any(({name(guard, ir)}) & _active & "
            f"(_hw_lane < {points}), {points})"
        )
    operands = ", ".join([vote, *args])
    lines.append(f"    {result} = tl.map_elementwise({fn}, {operands})")
    for e in post:
        lines.extend(line for _, line in _effect(ir, e, "    "))


def _row_banks(ir, block, rb, rp, persistent):
    """Check the cheap parts of row_reuse_only; other shared lifetimes are hinted."""
    walked, h = list(K.walk(block.body)), block.header
    rows = [e for e in walked if isinstance(e, (K.RowBuf, K.RowProducts))]
    banked = next((e for e in rows if e.banks != 1), None)
    hint = next(
        (e for e in rows if isinstance(e, K.RowProducts) and e.row_reuse_only), None
    )
    if banked is None and hint is None:
        return
    unconditional = list(block.body)
    for e in unconditional:
        if isinstance(e, K.Block) and e.header is None:
            unconditional.extend(e.body)
    valid = (
        rb is not None
        and rp is not None
        and rb.banks == rp.banks == 2
        and rows == [rb, rp]
        and rb in unconditional
        and rp in unconditional
        and rb.name == rp.buf
        and rb.width == rp.width
        and rb.pitch == rp.pitch
        and not rp.lean
        and persistent
        and isinstance(h, K.Loop)
        and (h.step is None or h.step is K.const(1))
        and all(
            walked.index(rb) < i < walked.index(rp)
            for i, e in enumerate(walked)
            if isinstance(e, K.RowAccum)
        )
        and all(
            isinstance(e, (K.Block, K.RowBuf, K.RowAccum, K.RowProducts))
            or rb.name not in set.union(*e.rw(ir))
            for e in walked
        )
    )
    if not valid:
        raise refuse_setting(
            "row_reuse_only" if hint else "RowBuf.banks",
            (hint or banked).banks,
            "needs one matching persistent row buffer, unconditional row operations, "
            "unique writers before their products, and consecutive tiles",
            "keep one bank and its reuse barrier",
        )


def _gluon_view_loop(ir, block, ind):
    """Evaluate independent scalar expressions on (view warp, point lane) with a \
persistent
    CTA shared pool, carry-free view-ordered exchange, and direct MMA Gram."""
    place = block.placement
    if not place:
        yield from _block(ir, block, ind)
        return
    h, state = block.header, _STATE.get()
    if block.kind == "nest":
        warps, points = place.warps, place.points
        walked = list(K.walk(block.body))
        rb = next((e for e in walked if isinstance(e, K.RowBuf)), None)
        rp = next((e for e in walked if isinstance(e, K.RowProducts)), None)
        grams = [e for e in walked if isinstance(e, K.Gram)]
        vloop = next(
            (
                e
                for e in walked
                if isinstance(e, K.Block) and e.kind == "loop" and e.placement
            ),
            None,
        )
        nred = (
            sum(1 for e in vloop.body if isinstance(e, K.TileAccum) and not e.column)
            if (vloop and place.slots)
            else 0
        )
        vh = vloop.header.n if (vloop and place.slots) else None
        const_ext = (
            vh.attrs
            if (isinstance(vh, K.Val) and vh.op == "const" and type(vh.attrs) is int)
            else 0
        )
        b1 = 0 < const_ext <= warps
        exchange = place.exchange and place.exchange_applicable
        split_exchange = place.split and place.exchange_applicable
        per_view = exchange and const_ext > warps
        if (exchange or split_exchange) and not (const_ext and nred):
            requested = "fold.exchange" if exchange else "fold.split"
            _gluon_refuse(ir, f"{requested}: a constant view extent and reductions")
        rn = rb.width * rb.pitch if rb else 0
        rows_a_off = rn if (rp and rp.lean) else 0
        pool_n = 2 * rn if (rp and rp.lean) else rn
        exch_off, bcast_off, gram_info, need_scratch = pool_n, pool_n, {}, False
        exch_n = nred * warps * 32
        recover = {}
        if place.slots:
            bcast_off = exch_off + exch_n
            pool_n = bcast_off + nred * 32
            # (the walk's rows and exchange are dead between the recovery's barriers:
            # its scratch takes them when they are large enough)
            dead, free = pool_n, 0
            for g in grams:
                if (
                    g.pad != 16
                    or g.precision not in ("tf32x3", "tf32")
                    or g.arithmetic != "f32"
                ):
                    _gluon_refuse(
                        ir,
                        f"Gram(pad={g.pad}, {g.precision}, "
                        f"{g.arithmetic}) in warp rows",
                    )
                columns = g.packed_columns()
                full = (
                    len(columns) > 8
                    if columns
                    else max((c for row in g.cols for c in row), default=0) >= 8
                )
                gslots = const_ext or place.slots
                gn = gslots * g.pad**2
                if pool_n + gn <= 12288:
                    gram_info[g.name.name] = ("static", pool_n, gslots, full, b1)
                    pool_n += gn
                else:
                    gram_info[g.name.name] = ("split", 0, place.slots, full, False)
                    need_scratch = True
                for r in walked:
                    if isinstance(r, K.CongruenceRecover) and r.src.name == g.name.name:
                        # (each warp's FP64 rows of its view, `_gluon_recovered`, none
                        # when its second pass reads the fp32 tile; split buffers'
                        # views first unpacked to row-major tiles, both in the walk's
                        # dead region: (scratch, tiles or none))
                        need = 64 * warps * _halves(len(columns) * len(r.latent))
                        need = 0 if r.fp32 else need
                        split = gram_info[g.name.name][0] != "static"
                        tiles = place.slots * g.pad**2 if split else 0
                        if free + tiles + need <= dead:
                            recover[r.name.name] = (
                                free + tiles,
                                free if split else None,
                            )
                            free += tiles + need
                        elif split:
                            _gluon_refuse(ir, "a recovered Gram in split buffers")
                        else:
                            pool_n += pool_n % 2
                            recover[r.name.name], pool_n = (pool_n, None), pool_n + need
            if need_scratch and exch_n < 256:
                exch_off, pool_n = pool_n, pool_n + 256
        bank_stride = pool_n
        if rb is not None and rb.banks == 2:
            pool_n += rn
        dynamic_pool = per_view or (rb is not None and rb.banks == 2 and pool_n > 12288)
        if pool_n > 12288 and not dynamic_pool:
            _gluon_refuse(ir, f"static shared pool {pool_n * 4} bytes exceeds 48 KB")
        _need_helpers(state, "_lane_id")
        for ln in (
            f"tl.static_assert({points} <= 32)",
            f"_wid1 = tl.arange(0, {warps}, layout=WarpAxis)",
            f"_wid, _lane32 = _wid1[:, None], tl.arange(0, 32, layout=Lanes)[None, :]",
            f"_lane_b = tl.arange(0, {points}, layout=Lanes)[None, :]",
            f"_hw_lane = _lane_id(tl.full([{warps}, {points}], "
            f"0, tl.int32, RowLayout))",
            f"_z32 = tl.full([{warps}, 32], 0.0, tl.float32, RowLayout)",
        ):
            yield block, f"{ind}{ln}"
        if pool_n:
            if dynamic_pool:
                from .shared import SharedPool

                # Keep the walk's prefix, including publication scratch, in place.
                # A post-walk recovery can still alias its dead rows and broadcast.
                view_n = nred * const_ext * 32 if per_view else 0
                pool = SharedPool(4 * (pool_n + view_n))
                yield block, f"{ind}# dynamic shared pool: {pool.nbytes} bytes"
                yield block, f"{ind}_pool = {pool.address()}"
                if per_view:
                    yield block, f"{ind}_view_base = _pool + {pool_n * 4}"
            else:
                _need_helpers(state, "_pool_base")
                yield block, f"{ind}_pool = _pool_base({pool_n})"
            if rb is not None:
                yield (
                    block,
                    f"{ind}_rows_base, _rows_a = _pool, _pool + {rows_a_off * 4}",
                )
            if place.slots and (nred or need_scratch):
                yield block, f"{ind}_exch_base = _pool + {exch_off * 4}"
            if place.slots and nred:
                yield block, f"{ind}_bcast_base = _pool + {bcast_off * 4}"
        if split_exchange:
            _need_helpers(
                state,
                "_exchange_base",
                "_exchange_init",
                "_exchange_arrive",
                "_exchange_wait",
            )
            rounds = (const_ext + warps - 1) // warps if per_view else 1
            yield block, f"{ind}_ready = _exchange_base()"
            yield (
                block,
                (
                    f"{ind}_exchange_init(_ready, _wid * 32 + _lane32, "
                    f"{rounds * warps * 32})"
                ),
            )
            yield block, f"{ind}tl.barrier()"
        for g in grams if place.slots else ():
            mode, off, gslots, full, gb1 = gram_info[g.name.name]
            nout = 8 if full else 4
            if mode == "static":
                yield g, f"{ind}sum_{g.name}_base = _pool + {off * 4}"
                if gb1:
                    for i in range(nout):
                        yield g, f"{ind}_dg_{g.name}_{i} = _z32"
                else:
                    _need_helpers(state, "_smem_put_m")
                    gn = gslots * g.pad**2
                    yield g, f"{ind}_tid = _wid * 32 + _lane32"
                    yield g, f"{ind}for _gi in tl.static_range(0, {gn}, {warps * 32}):"
                    yield (
                        g,
                        f"{ind}    _smem_put_m(sum_{g.name}_base + (_gi + _tid) * 4, "
                        f"_z32, (_gi + _tid) < {gn})",
                    )
                    yield g, f"{ind}tl.barrier()"
            else:
                sn = place.slots * 32
                for i in range(nout):
                    yield (
                        g,
                        f"{ind}sum_{g.name}_{i} = {_shared_buffer('tl.float32', sn)}",
                    )
                    yield (
                        g,
                        f"{ind}sum_{g.name}_{i}.store(tl.zeros("
                        f"({sn},), tl.float32, FlatLanes))",
                    )
        info = dict(
            separate_rows=bool(rows_a_off),
            bank_stride=bank_stride * 4,
            tile=h.var,
            checked_rounding=place.checked_rounding,
            mma_chains=place.mma_chains,
            warp_cost=place.warp_cost,
            warps=warps,
            points=points,
            width=rb.width if rb else 0,
            nred=nred,
            batches_one=b1,
            grams=gram_info,
            exchange=(
                (pool_n * 4, pool.nbytes)
                if per_view
                else (exch_off * 4, (exch_off + exch_n) * 4)
            ),
            per_view=per_view,
            split=split_exchange,
            exchange_views=const_ext if per_view else warps,
        )
        writers = [e for e in walked if isinstance(e, K.RowAccum)]
        info["persistent"] = bool(
            rb
            and rb.invariant_writers
            and rp
            and not rp.lean
            and place.slots
            and writers
            and all(e.unique and e.buf == rb.name for e in writers)
        )
        _row_banks(ir, block, rb, rp, info["persistent"])
        if recover:
            info["recover"] = recover
            # (names the walk's loop writes: a publication reading none is deferred
            # to the range's end, `_gluon_recovered`)
            info["inside"] = {h.var}.union(
                *(e.rw(ir)[1] for e in walked if not isinstance(e, K.Block)),
                *(x.rw(ir)[1] for e in walked if isinstance(e, K.Block) for x in e.pre),
            )
            info["after"], info["defs"] = [], {}
            for e in walked:
                if isinstance(e, K.Layout) and isinstance(e.item, K.Def):
                    for n in e.rw(ir)[1]:
                        info["defs"].setdefault(n, []).append(e)
        info["cost_sums"] = {e.acc.name for e in walked if isinstance(e, K.BlockSum)}
        if rp is not None:
            bands, tri = rp.width // 16, rp.triangular or not rp.lean
            panels = rp.paired_panels()
            slots = len(panels) if panels else bands * (bands + 1 if tri else 2 * bands)
            info["panels"] = panels
            rounds = (slots + warps - 1) // warps
            reg_rounds = min(rounds, max(0, place.registers - 112) // 4)
            info.update(tri=tri, slots=slots, rounds=rounds, reg_rounds=reg_rounds)
            for k in range((rp.width + warps - 1) // warps):
                shape = f"[{warps}, {points}]" if rp.reassociate else f"[{warps}]"
                layout = "RowLayout" if rp.reassociate else "WarpAxis"
                yield rp, f"{ind}_vacc_{k} = tl.zeros({shape}, tl.float32, {layout})"
            for j in range(reg_rounds):
                yield (
                    rp,
                    f"{ind}_s_{j}_0, _s_{j}_1, _s_{j}_2, _s_{j}_3 = "
                    f"_z32, _z32, _z32, _z32",
                )
            if rounds > reg_rounds:
                sbuf_n = 1 << ((rounds - reg_rounds) * warps * 128 - 1).bit_length()
                yield rp, f"{ind}_sbuf = {_shared_buffer('tl.float32', sbuf_n)}"
                yield (
                    rp,
                    f"{ind}_sbuf.store(tl.zeros(({sbuf_n},), tl.float32, FlatLanes))",
                )
        state.nest, state.last_tile = info, text(K.eq(K.sym(h.var) + 1, h.n))
        sums = [
            (K.pointer_base(e.ptr, ir.types), e)
            for e in walked
            if isinstance(e, K.BlockSum) and e.split_slot is not None
        ]
        for ptr, e in sums:
            shape = f"[{points}]" if e.lane_partial else f"[{warps}]"
            layout = "Lanes" if e.lane_partial else "WarpAxis"
            if e.lane_partial and place.warp_cost:
                shape, layout = f"[{warps}, {points}]", "RowLayout"
            yield e, f"{ind}_split_{ptr} = tl.full({shape}, 0., tl.float64, {layout})"
        carried = [
            e for e in walked if isinstance(e, K.BlockSum) and e.range_ptr is not None
        ]
        for e in carried:
            if e.range_add:
                shape = f"[{points}]" if e.lane_partial else f"[{warps}]"
                layout = "Lanes" if e.lane_partial else "WarpAxis"
                yield (
                    e,
                    f"{ind}{e.range_acc} = tl.full({shape}, 0., "
                    f"{dtype(e.dtype)}, {layout})",
                )
        if info["persistent"]:
            yield from _gluon_row_buf(ir, rb, ind, initial=True)
            yield rb, f"{ind}_rows_dirty = False"
        yield from _block(ir, block, ind)
        for e in carried:
            yield e, f"{ind}if {value(h.lo)} < {value(h.n)}:"
            yield e, f"{ind}    if {value(e.range_mask)}:"
            yield (
                e,
                f"{ind}        tl.atomic_add({value(e.range_ptr)}, "
                f"tl.sum({e.range_acc}, 0))",
            )
        for ptr, e in sums:
            if e.lane_partial:
                if place.warp_cost:
                    yield e, f"{ind}_split_{ptr} = tl.sum(_split_{ptr}, 1)"
                else:
                    yield e, f"{ind}_split_{ptr} = tl.sum(_split_{ptr}, 0) + 0 * _wid1"
            if e.split_guard:
                yield e, f"{ind}if {e.split_guard}:"
            scope = ind + ("    " if e.split_guard else "")
            yield (
                e,
                f"{scope}tl.store({ptr} + ({value(e.split_slot)}) + 0 * _wid1, "
                f"_split_{ptr}, mask=_wid1 == 0)",
            )
        if info.get("after"):
            lo = "0" if h.lo is None else value(h.lo)
            yield block, f"{ind}if {lo} < {value(h.n)}:"
            for owner, ln in info["after"]:
                yield owner, f"{ind}    {ln}"
        return
    if not place.slots:
        yield from _block(ir, block, ind)
        return
    if block.kind != "loop" or h.lo or h.step or h.static:
        _gluon_refuse(ir, "warp placement on a non-unit loop")
    warps, points, view = place.warps, place.points, h.var
    producers = [e for e in block.body if isinstance(e, (K.Compute, K.LoadIn))]
    grams = [e for e in block.body if isinstance(e, K.Gram)]
    consumers = [e for e in block.body if e not in producers and e not in grams]
    row_accums = [e for e in consumers if isinstance(e, K.RowAccum)]
    lets = {str(e.name): e for e in consumers if isinstance(e, K.Let)}
    reductions = [e for e in consumers if isinstance(e, K.TileAccum) and not e.column]
    publications = [e for e in consumers if isinstance(e, K.TileAtomic)]
    recovers = [e for e in consumers if isinstance(e, K.CongruenceRecover)]
    fields = {str(e.src) for e in reductions} | {
        next(iter(K.names(e.src))) for e in row_accums
    }
    gram_names = {str(g.name) for g in grams}
    if (
        fields != lets.keys()
        or len(lets)
        + len(row_accums)
        + len(reductions)
        + len(publications)
        + len(recovers)
        != len(consumers)
        or any(
            not K.names(e.src) <= gram_names | {str(r.name) for r in recovers}
            for e in publications
        )
        or any(str(r.src) not in gram_names for r in recovers)
    ):
        _gluon_refuse(ir, "unplaced warp-row consumer")
    incoming = set().union(*(K.names(e.vals(), ir) for e in [*grams, *lets.values()]))
    for r in row_accums:
        incoming |= K.names((r.pos, r.mask))
    for e in reductions:
        incoming |= K.names(e.mask)
    for effect in reversed(producers):
        reads, writes = effect.rw(ir)
        incoming = (incoming - writes) | reads
    addresses = []
    for effect in reversed(block.pre):
        reads, writes = effect.rw(ir)
        if incoming & writes:
            if not isinstance(effect, K.Layout) or not isinstance(effect.item, K.Def):
                _gluon_refuse(ir, "non-elementwise warp address")
            addresses.append(effect)
            incoming = (incoming - writes) | reads
    outer = sorted(incoming - {n for n, _, _ in ir.params} - {view})
    if incoming & set().union(*(e.rw(ir)[1] for e in consumers)):
        _gluon_refuse(ir, "loop-carried operand in warp rows")
    args = sorted((incoming | K.names(h.n) | {points}) - {view})
    constants = {n for n, ann, _ in ir.params if ann == "constexpr"}
    signature = [n + (": tl.constexpr" if n in constants else "") for n in args]
    info = state.nest
    b1, nred = info["batches_one"], len(reductions)
    per_view, views = info["per_view"], info["exchange_views"]
    exch_rounds = (nred + warps - 1) // warps if nred else 0
    ws = (["_rows_base"] if row_accums else []) + (["_exch_base"] if nred else [])
    ret_names = [f"_acc_{k}" for k in range(exch_rounds)]
    ws.extend(ret_names)
    if info["split"]:
        ws.append("_ready")
        if per_view:
            ret_names.append("_exchange_token")
    for g in grams:
        mode, _, _, full, gb1 = info["grams"][g.name.name]
        nout = 8 if full else 4
        if mode == "static" and gb1:
            nms = [f"_dg_{g.name}_{i}" for i in range(nout)]
            ws.extend(nms)
            ret_names.extend(nms)
        elif mode == "static":
            ws.append(f"sum_{g.name}_base")
        else:
            ws.extend(f"sum_{g.name}_{i}" for i in range(nout))
    fn = "_rows_" + ir.name
    _need_helpers(state, "_lane_id")
    lines = [
        "@gluon.jit",
        f"def {fn}(view_base, {', '.join([*signature, *ws])}):",
        *GLUON_ROW_PROLOGUE,
        f"    _wid, _lane32 = tl.arange(0, {warps}, layout=WarpAxis)[:, None], "
        f"tl.arange(0, 32, layout=Lanes)[None, :]",
        f"    _lane_b = tl.arange(0, {points}, layout=Lanes)[None, :]",
        f"    _hw_lane = _lane_id(tl.full([{warps}, {points}], "
        f"0, tl.int32, RowLayout))",
        f"    {view}, _active = tl.minimum(view_base + _wid, {value(h.n)} - 1), "
        f"view_base + _wid < {value(h.n)}",
    ]
    for n in outer:
        lines += [
            f"    if len(tl.to_tensor({n}).shape) == 1:",
            f"        {n} = {n}[None, :]",
        ]
    for effect in reversed(addresses):
        lines.extend(line for _, line in _effect(ir, effect, "    "))
    _active_gram_rows(ir, grams, producers, consumers, lines, points)
    for r in row_accums:
        v = name(lets[next(iter(K.names(r.src)))].value, ir)
        mask = f"({value(r.mask)}) & "
        if info["persistent"]:
            v, mask = f"tl.where({value(r.mask)}, {v}, 0.0)", ""
        rfn = "_put_row_m" if r.unique else "_add_row_m"
        _need_helpers(state, rfn)
        lines += [
            f"    _col = ({value(r.pos)}).to(tl.int32)",
            f"    _live = {mask}(_col >= 0) & (_col < {info['width']}) "
            f"& _active & (_hw_lane < {points})",
            f"    {rfn}(_rows_base, _col, _hw_lane, "
            f"tl.broadcast({v}, _live)[0].to({dtype(r.dtype)}), _live)",
        ]
    if nred:
        _need_helpers(state, "_smem_put_m", "_smem_get")
        lines.append("    _box = _active & (_lane_b >= 0)")
        for i, e in enumerate(reductions):
            vec = name(lets[str(e.src)].value, ir)
            lines += [
                f"    _send = tl.where(_active & ({value(e.mask)}), "
                f"tl.broadcast({vec}, _box)[0], 0.0)",
                f"    _smem_put_m(_exch_base + "
                + (
                    f"(({i} * {views} + view_base + _wid) * 32 + _hw_lane) * 4, "
                    f"_send, (_hw_lane < {points}) & _active)"
                    if per_view
                    else f"(({i * warps} + _wid) * 32 + _hw_lane) * 4, "
                    f"_send, _hw_lane < {points})"
                ),
            ]
    if info["split"]:
        lines.append(
            "    _exchange_token = _exchange_arrive(_ready, _wid * 32 + _lane32)"
        )
    goffs = _gram_offsets("_lane32")
    for g in grams:
        mode, _, _, full, _ = info["grams"][g.name.name]
        if mode == "split":
            lines.append(
                f"    _gidx = tl.reshape((view_base + _wid) * 32 + _lane32, "
                f"({warps * 32},))"
            )
            lines += [
                f"    _dg_{g.name}_{i} = tl.reshape(sum_{g.name}_{i}.gather(_gidx, 0), "
                f"({warps}, 32))"
                for i in range(8 if full else 4)
            ]
    wait = []
    rendezvous = K.Barrier(regions=(info["exchange"],))
    gram_regions = tuple(
        (off * 4, (off + slots * g.pad**2) * 4)
        for g in grams
        for mode, off, slots, _, _ in (info["grams"][g.name.name],)
        if mode == "static"
    )
    reduced = {str(e.dst) for e in reductions}
    independent = rendezvous.independent(gram_regions, gram_regions) and not any(
        K.names(g.vals(), ir) & reduced for g in grams
    )
    if nred:
        wait.append(
            "    _exchange_wait(_ready, _exchange_token)"
            if info["split"]
            else "    tl.barrier()"
        )
        for k in range(exch_rounds):
            wait += [
                f"    _rs = tl.where({k * warps} + _wid < {nred}, "
                f"{k * warps} + _wid, 0)",
                f"    for _sl in tl.static_range({views}):",
                f"        _acc_{k} += _smem_get(_exch_base + "
                f"((_rs * {views} + _sl) * 32 + _lane_b) * 4)",
            ]
    # The loop's rw check above excludes carried operands. Each lowered Gram
    # uses only its own view's slots, disjoint from the exchange; the broadcast
    # barrier below orders all reads before the next tile reuses those slots.
    if (per_view or info["split"]) and not independent:
        requested = "fold.split" if info["split"] else "fold.exchange"
        _gluon_refuse(ir, f"{requested}: Gram independence check failed")
    if not independent:
        lines.extend(wait)
    for g in grams:
        mode, _, _, full, gb1 = info["grams"][g.name.name]
        nout, gfn = (
            (8 if full else 4),
            f"_direct_gram_{16 if full else 8}_{g.precision}",
        )
        columns = g.packed_columns()
        if columns:
            gfn, definition = _symmetric_gram_helper(columns)
            state.definitions[gfn] = definition
        _need_helpers(state, gfn, "_smem_get", "_smem_put_m")
        if mode == "static" and not gb1:
            lines += [
                f"    _dg_{g.name}_{i} = _smem_get(sum_{g.name}_base + "
                f"({view} * 256 + {goffs[i]}) * 4)"
                for i in range(nout)
            ]
        gmask, gscale = (
            f"({name(g.mask, ir)} & _active & (_hw_lane < {points}))",
            name(g.scale, ir),
        )
        lines += [
            f"    if {points} < 32:",
            f"        _pad32 = {_shared_buffer('tl.float32', warps * 32)}",
            f"        _pad32.store(tl.zeros(({warps * 32},), tl.float32, FlatLanes))",
        ]
        lines.append(f"    _z32 = tl.full([{warps}, 32], 0.0, tl.float32, RowLayout)")
        tile_words = [f"_tile_g_{i}" for i in range(nout)]
        tile_args = ", ".join(tile_words)
        lines.append(f"    {tile_args} = " + ", ".join(["_z32"] * nout))
        for r_i, row in enumerate(g.cols):
            cnames = []
            width = (16 if full else 8) if columns else 16
            for packed in range(width):
                c = (
                    (columns[packed] if packed < len(columns) else -1)
                    if columns
                    else packed
                )
                cn = f"_gc_{r_i}_{packed}"
                if c not in row:
                    lines.append(
                        f"    {cn} = tl.full([{warps}, 32], 0.0, tl.float32, RowLayout)"
                    )
                else:
                    lines += [
                        f"    {cn} = tl.where({gmask}, "
                        f"{name(row[c], ir)} * {gscale}, 0.0)",
                        f"    if {points} < 32:",
                        f"        _pad32.scatter(tl.reshape({cn}, "
                        f"({warps} * {points},)), "
                        f"tl.reshape(_wid * 32 + _lane_b, ({warps} * {points},)), 0)",
                        f"        {cn} = tl.reshape(_pad32.gather("
                        f"tl.reshape(_wid * 32 + _lane32, "
                        f"({warps * 32},)), 0), "
                        f"({warps}, 32))",
                    ]
                cnames.append(cn)
            lines.append(
                f"    {tile_args} = {gfn}(_lane32, _on_{g.name}, "
                f"{', '.join(cnames)}, {tile_args})"
            )
        lines.extend(
            f"    _dg_{g.name}_{i} += {word}" for i, word in enumerate(tile_words)
        )
        if mode == "static" and not gb1:
            lines += [
                f"    _smem_put_m(sum_{g.name}_base + ({view} * 256 + {goffs[i]}) * 4, "
                f"_dg_{g.name}_{i}, _active)"
                for i in range(nout)
            ]
        elif mode == "split":
            lines += [
                f"    sum_{g.name}_{i}.scatter("
                f"tl.reshape(_dg_{g.name}_{i}, ({warps * 32},)), _gidx, 0)"
                for i in range(nout)
            ]
    if independent and not per_view:
        lines.extend(wait)
    if not b1 and nred and not per_view:
        lines.append("    tl.barrier()")
    if ret_names:
        lines.append(f"    return {', '.join(ret_names)}")
    state.definitions[fn] = "\n".join(lines)
    state.helpers.add(fn)
    body = ind + "    "
    for k in range(exch_rounds):
        yield (
            block,
            f"{ind}_acc_{k} = tl.zeros([{warps}, {points}], tl.float32, RowLayout)",
        )
    if per_view and info["split"]:
        yield (
            block,
            (f"{ind}_exchange_token = tl.full([{warps}, 32], 0, tl.int64, RowLayout)"),
        )
    operands = ["_view_base" if per_view and n == "_exch_base" else n for n in ws]
    call = (
        f"{', '.join(ret_names) + ' = ' if ret_names else ''}"
        f"{fn}({'0' if b1 else 'view_base'}, "
        f"{', '.join([*args, *operands])})"
    )
    if b1:
        yield block, f"{ind}{call}"
    else:
        yield block, f"{ind}for view_base in range(0, {value(h.n)}, {warps}):"
        yield block, f"{body}{call}"
    if per_view:
        for line in wait:
            yield block, ind + line[4:].replace("_exch_base", "_view_base")
    if nred:
        _need_helpers(state, "_smem_put_m", "_smem_get")
        for k in range(exch_rounds):
            ri = f"({k * warps} + _wid)"
            yield (
                block,
                f"{ind}_smem_put_m(_bcast_base + ({ri} * 32 + _hw_lane) * 4, "
                f"_acc_{k}, ({ri} < {nred}) & "
                f"(_hw_lane < {points}))",
            )
        yield block, f"{ind}tl.barrier()"
        for i, e in enumerate(reductions):
            yield (
                e,
                f"{ind}{e.dst} = _smem_get(_bcast_base + "
                f"({i * 32} + tl.arange(0, {points}, layout=Lanes)) * 4)",
            )
    if recovers:
        _gluon_recovered(ir, block, grams, recovers, publications)
        return
    if grams:
        yield block, f"{ind}if {state.last_tile}:"
        for g in grams:
            mode, _, _, full, gb1 = info["grams"][g.name.name]
            if mode == "static" and gb1:
                _need_helpers(state, "_smem_put_m")
                nout = 8 if full else 4
                for i in range(8):
                    vi = f"_dg_{g.name}_{i}" if i < nout else "_z32"
                    yield (
                        g,
                        f"{body}_smem_put_m(sum_{g.name}_base + "
                        f"(_wid * 256 + {goffs[i]}) * 4, "
                        f"{vi}, _wid < {value(h.n)})",
                    )
                yield g, f"{body}tl.barrier()"
        yield block, f"{body}for {view} in range({value(h.n)}):"
        inner = body + "    "
        for e in block.pre:
            yield from _effect(ir, e, inner)
        for g in grams:
            mode, _, _, full, _ = info["grams"][g.name.name]
            n = g.pad**2
            if mode == "static":
                _need_helpers(state, "_smem_get")
                tile = (
                    f"_smem_get(sum_{g.name}_base + "
                    f"({view} * {n} + tl.arange(0, {n}, layout=FlatLanes)) * 4)"
                )
            else:
                _need_helpers(state, "_smem_put_m", "_smem_get")
                nout = 8 if full else 4
                yield (
                    g,
                    f"{inner}_gvi = tl.reshape({view} * 32 + _lane32 + _wid * 0, "
                    f"({warps * 32},))",
                )
                for i in range(8):
                    vi = (
                        f"tl.reshape(sum_{g.name}_{i}.gather(_gvi, 0), ({warps}, 32))"
                        if i < nout
                        else "_z32"
                    )
                    yield (
                        g,
                        f"{inner}_smem_put_m(_exch_base + ({goffs[i]}) * 4, "
                        f"{vi}, _wid == 0)",
                    )
                yield g, f"{inner}tl.barrier()"
                tile = (
                    f"_smem_get(_exch_base + tl.arange(0, {n}, layout=FlatLanes) * 4)"
                )
            columns = g.packed_columns()
            if columns and columns != tuple(range(len(columns))):
                yield g, f"{inner}_entry = tl.arange(0, {n}, layout=FlatLanes)"
                yield g, f"{inner}_pr = {_packed_index('_entry // 16', columns)}"
                yield g, f"{inner}_pc = {_packed_index('_entry % 16', columns)}"
                base = (
                    f"sum_{g.name}_base + {view} * {n * 4}"
                    if mode == "static"
                    else "_exch_base"
                )
                lookup = (
                    f"_smem_get({base} + (tl.maximum(_pr, 0) * 16 + "
                    f"tl.maximum(_pc, 0)) * 4)"
                )
                tile = f"tl.where((_pr >= 0) & (_pc >= 0), {lookup}, 0.0)"
            yield (
                g,
                f"{inner}{g.name} = tl.convert_layout(tl.reshape({tile}, "
                f"({g.pad}, {g.pad})), Layout)",
            )
        for effect in publications:
            yield from _effect(ir, effect, inner)


def _halves(n):
    return (n + 31) // 32


# How far a view's relation premise may sit off zero (the sum of its values'
# magnitudes, R^T R - I's upper triangle): what a rotation stored in fp32 can reach.
# Each stored entry is R_ij (1 + e), |e| <= u = 2^-24, so entry (i, j) of R^T R - I is
# at most (2u + u^2) sum_k |R_ki R_kj|; over the six entries that sum is at most 2 a
# row of R, so 6 (2u + u^2) ~ 7.15e-7 (12 u). 2^-48 covers the fp64 evaluation: the
# products of fp32 values are exact, each cell rounds twice.
RECOVERY_PREMISE = 6 * (2 * 2.0**-24 + 2.0**-48) + 2.0**-48
# The guard's one rule (review R2-1): a view is admitted when q (1 + KAPPA d / U) <= the
# tolerance, q = m^2 / n its cancellation, d its premise, U its Gram's unit (one
# product's loss: ieee one rounding, tf32 two operand roundings, tf32x3 the split
# 2^-22 + 2^-20 and six fp32 steps). KAPPA, derived: off O(3), `transfer`'s host
# columns are J_b A + r'(X) Q R [ray]x, as (R v) x (R w) = cof(R) (v x w), Q = det(R)
# (R R^T)^-1 - I, to first order |Q| <= 3/2 |R^T R - I| <= 3/2 d (a row of R^T R - I
# sums three of d's six values). A diagonal reads it twice: |dD_ii| <= 3 d D_ii <= 3 d
# q D_ii (q >= 1), beside G's rounding U q D_ii. Assumed: rows homogeneous in X
# (r'(X) X = 0) and conformal on X's normal plane, the host's columns in that plane
# (no parallax): else KAPPA scales by r'(X)'s condition there over that angle's cosine.
RECOVERY_KAPPA = 3.0
RECOVERY_UNIT = {"ieee": 2.0**-24, "tf32": 2.0**-10, "tf32x3": 26 * 2.0**-24}


def _tile_cell(base, row, col, pad):
    """The shared address of entry (`row`, `col`) of a view's carried Gram tile at
    `base`: the one logical-to-physical map the recovery and its publication read
    (row-major: the hook of a fragment-major carried tile)."""
    return f"{base} + ({row} * {pad} + {col}) * 4"


def _wanted(ir, pre, names):
    """The `pre` effects that define `names` (in order), and the names they read."""
    out = []
    for e in reversed(pre):
        reads, writes = e.rw(ir)
        if names & writes:
            out.append(e)
            names = (names - writes) | reads
    return out[::-1], names


def _gluon_recovered(ir, block, grams, recovers, publications):
    """Each `CongruenceRecover`'s tile, then the publications that read it. One warp
    per view: lanes over the (kept, latent) entries N = G[:, sources] A, kept FP64 in
    the warp's scratch, then over the (latent, latent) entries A^T N[sources, :],
    each narrowed once to the fp32 tile at the latent slots after the Gram's packed
    columns. Deferred to the range's end (after the walk), its reads restated there:
    one the walk writes without a restatement is refused."""
    state, view, n = _STATE.get(), block.header.var, value(block.header.n)
    info, out = state.nest, []
    warps, goffs = info["warps"], _gram_offsets("_lane32")
    wide = ("_put64", "_get64") if any(not r.fp32 for r in recovers) else ()
    _need_helpers(state, "_smem_put_m", "_smem_get", *wide, "_warp_sync")
    staged = {r.src.name: info["recover"][r.name.name][1] for r in recovers}
    if any(at is not None for at in staged.values()):  # (the walk's region: read)
        out.append((block, "tl.barrier()"))
    for g in grams:
        mode, _, _, full, gb1 = info["grams"][g.name.name]
        if mode == "split" and staged.get(g.name.name) is not None:
            at = f"{staged[g.name.name]} + _uw * {g.pad**2}"
            out += [
                (g, f"for _uv in range(0, {n}, {warps}):"),
                (g, "    _uw = _uv + _wid + _lane32 * 0"),
                (g, f"    _ulive, _uw = _uw < {n}, tl.minimum(_uw, {n} - 1)"),
                (g, f"    _gvi = tl.reshape(_uw * 32 + _lane32, ({warps * 32},))"),
                *(
                    (
                        g,
                        f"    _smem_put_m(_pool + ({at} + {goffs[i]}) * 4, tl.reshape("
                        f"sum_{g.name}_{i}.gather(_gvi, 0), ({warps}, 32)), _ulive)",
                    )
                    for i in range(8 if full else 4)
                ),
            ]
        for i in range(8 if gb1 else 0):
            vi = f"_dg_{g.name}_{i}" if i < (8 if full else 4) else "_z32"
            out.append(
                (
                    g,
                    f"_smem_put_m(sum_{g.name}_base + (_wid * 256 + {goffs[i]}) * 4, "
                    f"{vi}, _wid < {n})",
                )
            )
    out.append((block, "tl.barrier()"))
    reads = set()
    for r in recovers:
        g = next(g for g in grams if g.name.name == r.src.name)
        columns = g.packed_columns()
        nb, nl = len(columns), len(r.latent)
        if nb + nl > g.pad:
            _gluon_refuse(ir, f"{nb} + {nl} recovered columns in a {g.pad} tile")
        slots = [columns.index(c) for c in r.sources]
        cell = partial(_tile_cell, pad=g.pad)
        scratch, stage = info["recover"][r.name.name]
        tiles = f"sum_{g.name}_base" if stage is None else f"_pool + {stage} * 4"

        def pick(k, axis, a="_ra"):
            entry = "0.0"
            for c in reversed(range(nl)):
                if not isinstance(r.coefficient[k][c], int):
                    entry = f"tl.where({axis} == {c}, {a}_{k}_{c}, {entry})"
            return entry

        pre, outer = _wanted(ir, block.pre, K.names([v for _, v in r.inputs], ir))
        reads |= outer
        lines = [
            f"# kir CongruenceRecover {r.name} <- {r.src}: relation {r.relation}",
            f"for _rv in range(0, {n}, {warps}):",
            f"    {view} = tl.minimum(_rv + _wid, {n} - 1)",
            f"    _ract = _rv + _wid < {n}",
            *(ln[1] for e in pre for ln in _effect(ir, e, "    ")),
            *(f"    {nm} = ({value(v)}).to(tl.float64)" for nm, v in r.inputs),
            f"    _rt = {tiles} + {view} * {g.pad**2 * 4}",
        ]
        if not r.fp32:  # (pass 1's FP64 rows, which pass 2 reads)
            rows = 64 * _halves(nb * nl)
            lines.append(f"    _rs = _pool + ({scratch} + _wid * {rows}) * 4")
        for k, row in enumerate(r.coefficient):
            for c, x in enumerate(row):
                if isinstance(x, int):
                    continue
                v = (
                    f"tl.full([{warps}, 32], {float(x.attrs)!r}, tl.float64, RowLayout)"
                    if x.op == "const"
                    else f"({value(x)}).to(tl.float64)"
                )
                lines.append(f"    _ra_{k}_{c} = {v}")
                if r.fp32:  # (narrowed once)
                    lines.append(f"    _rf_{k}_{c} = _ra_{k}_{c}.to(tl.float32)")
        off = [f"tl.abs(({value(x)}).to(tl.float64))" for x in r.premise]
        off = off if r.guard else []
        if off:
            lines.append(f"    _rp = {' + '.join(off)}")
        a, wide = ("_rf", "") if r.fp32 > 1 else ("_ra", ".to(tl.float64)")
        for half in range(_halves(nb * nl)):
            terms = [
                f"_smem_get({cell('_rt', '_rq', slot)}){wide} * {pick(k, '_rl', a)}"
                for k, slot in enumerate(slots)
            ]
            lines += [
                f"    _re = _lane32 + {half * 32}",
                f"    _rq, _rl = tl.minimum(_re // {nl}, {nb - 1}), _re % {nl}",
                f"    _rn = {' + '.join(terms)}",
                *([] if r.fp32 else ["    _put64(_rs + _re * 8, _rn)"]),
                f"    _rlive = _ract & (_re < {nb * nl})",
                f"    _smem_put_m({cell('_rt', '_rq', f'{nb} + _rl')}, "
                f"_rn.to(tl.float32), _rlive)",
                f"    _smem_put_m({cell('_rt', f'({nb} + _rl)', '_rq')}, "
                f"_rn.to(tl.float32), _rlive)",
            ]
        lines.append("    _warp_sync(_lane32)")
        # The guards: G's rounding reaches a recovered diagonal at most as
        # (sum_k |A_ki| sqrt(G_kk))^2 (Cauchy-Schwarz), the ordinary route's as the
        # diagonal itself. A diagonal under that over the hint's tolerance (its
        # premise's error counted, RECOVERY_KAPPA) has cancelled, a view off its premise
        # is no rotation, breaking the proof: the diagonal is poisoned, so the step is
        # refused, and the refusal recorded (bit 1, bit 2) by name. Under
        # `schur.recover_guard` alone: off, the entries are published as formed.
        lines += [
            f"    _rd_{k} = tl.sqrt(_smem_get({cell('_rt', s, s)})).to(tl.float64)"
            for k, s in enumerate(slots)
            if r.guard
        ]
        bound = " + ".join(
            f"tl.abs({pick(k, '_ri')}) * _rd_{k}"
            for k in range(len(slots))
            if pick(k, "_ri") != "0.0"
        )
        premise = f"((_ri == _rj) & (_rp > {RECOVERY_PREMISE}))"
        counted = RECOVERY_KAPPA / RECOVERY_UNIT[g.precision]
        counted = f" * (1.0 + {counted!r} * _rp)" if off else ""
        for half in range(_halves(nl * nl)):
            terms = [  # (from pass 1's fp32 tile under `schur.recover_fp32`)
                f"{pick(k, '_ri', '_rf')} * "
                f"_smem_get({cell('_rt', slot, f'{nb} + _rj')})"
                if r.fp32
                else f"{pick(k, '_ri')} * _get64(_rs + ({slot * nl} + _rj) * 8)"
                for k, slot in enumerate(slots)
            ]
            guard = [
                # (`_rk`: the row buffer's first clear leaves its `_rc` a constexpr)
                f"    _rk = (_ri == _rj) & (_rm * _rm{counted} > "
                f"{float(r.tolerance)} * _rn)",
                f"    _rb = _rk{f' | {premise}' if off else ''}",
                *(["    _rz = _rlive.to(tl.int32) * 0"] if r.refused else []),
                *(
                    f"    tl.atomic_or({r.refused} + _rz, _rz + {bit}, mask={x} & "
                    '_rlive, sem="relaxed")'
                    for bit, x in ((1, "_rk"), (2, premise))
                    if r.refused and (bit == 1 or off)
                ),
                '    _rn = tl.where(_rb, float("nan"), _rn)',
            ]
            lines += [
                f"    _re = _lane32 + {half * 32}",
                f"    _ri, _rj = tl.minimum(_re // {nl}, {nl - 1}), _re % {nl}",
                f"    _rn = {' + '.join(terms)}",
                *([f"    _rm = {bound or '0.0'}"] if r.guard else []),
                f"    _rlive = _ract & (_re < {nl * nl}) & (_re // {nl} <= _rj)",
                *(guard if r.guard else []),
                f"    _smem_put_m({cell('_rt', f'({nb} + _ri)', f'{nb} + _rj')}, "
                f"_rn.to(tl.float32), _rlive)",
                f"    _smem_put_m({cell('_rt', f'({nb} + _rj)', f'{nb} + _ri')}, "
                f"_rn.to(tl.float32), _rlive)",
            ]
        lines.append("    _warp_sync(_lane32)")
        out += [(r, ln) for ln in lines]
    out.append((block, "tl.barrier()"))
    wanted = set().union(*(e.rw(ir)[0] for e in publications))
    pre, outer = _wanted(ir, block.pre, wanted - {str(r.name) for r in recovers})
    reads |= outer
    out.append((block, f"for {view} in range({n}):"))
    out += [(e, ln[1]) for e in pre for ln in _effect(ir, e, "    ")]
    for r in recovers:
        g = next(g for g in grams if g.name.name == r.src.name)
        columns, size = (*g.packed_columns(), *r.latent), g.pad**2
        stage = info["recover"][r.name.name][1]
        tiles = f"sum_{g.name}_base" if stage is None else f"_pool + {stage} * 4"
        at = _tile_cell(
            f"{tiles} + {view} * {size * 4}",
            "tl.maximum(_pr, 0)",
            "tl.maximum(_pc, 0)",
            g.pad,
        )
        out += [
            (r, f"    _entry = tl.arange(0, {size}, layout=FlatLanes)"),
            (r, f"    _pr = {_packed_index(f'_entry // {g.pad}', columns)}"),
            (r, f"    _pc = {_packed_index(f'_entry % {g.pad}', columns)}"),
            (
                r,
                f"    {r.name} = tl.convert_layout(tl.reshape(tl.where((_pr >= 0) & "
                f"(_pc >= 0), _smem_get({at}), 0.0), "
                f"({g.pad}, {g.pad})), Layout)",
            ),
        ]
    for e in publications:
        out += [(e, ln[1]) for ln in _effect(ir, e, "    ")]
    restated = _invariant(ir, info, reads)
    if restated is None:  # (its scratch lies over rows the last tile still reads)
        _gluon_refuse(ir, "a recovery its walk's last tile would have to hold")
    info["after"] += [(e, ln[1]) for e in restated for ln in _effect(ir, e, "")]
    info["after"] += out


def _invariant(ir, info, names):
    """The walk's definitions (in order) that restate the `names` its loop writes
    after the loop, each defined once in the walk from names the loop does not
    write, or none."""
    found, todo = {}, set(names) & info["inside"]
    walked = [e for ds in info["defs"].values() for e in ds]
    while todo:
        ds = info["defs"].get(todo.pop(), ())
        if len(ds) != 1:
            return None
        found[id(ds[0])] = ds[0]
        todo |= (ds[0].rw(ir)[0] & info["inside"]) - {
            n for e in found.values() for n in e.rw(ir)[1]
        }
    return sorted(
        found.values(), key=lambda e: next(i for i, x in enumerate(walked) if x is e)
    )


def _gluon_row_buf(ir, s, ind, initial=False):
    state, warps = _STATE.get(), _STATE.get().nest["warps"]
    if s.dtype != "f32" or s.pitch != 36:
        _gluon_refuse(ir, f"RowBuf({s.dtype}, pitch={s.pitch})")
    _need_helpers(state, "_put_row_m")
    if s.banks == 2:
        stride = state.nest["bank_stride"]
        if not initial:
            yield s, f"{ind}_rows_base = _pool + ({state.nest['tile']} % 2) * {stride}"
            yield s, f"{ind}_rows_a = _rows_base"
            yield s, f"{ind}if _rows_dirty:"
            ind += "    "
            # A reset touches both slabs, including the preceding tile's readers.
            yield s, f"{ind}tl.barrier()"
        for bank in range(s.banks):
            yield s, f"{ind}for _rc in tl.static_range(0, {s.width}, {warps}):"
            yield (
                s,
                f"{ind}    _put_row_m(_pool + {bank * stride}, _rc + _wid, "
                f"_lane32, _z32, (_rc + _wid) < {s.width})",
            )
        yield s, f"{ind}tl.barrier()"
        return
    if state.nest["persistent"] and not initial:
        # Normalization leaves zero padding intact only for finite scales.
        # Clear again after an exceptional tile, before any of its successor's writers.
        yield s, f"{ind}if _rows_dirty:"
        ind += "    "
    yield s, f"{ind}for _rc in tl.static_range(0, {s.width}, {warps}):"
    yield (
        s,
        f"{ind}    _put_row_m(_rows_base, _rc + _wid, _lane32, "
        f"_z32, (_rc + _wid) < {s.width})",
    )
    if state.nest["separate_rows"]:
        yield s, f"{ind}    if {state.nest['points']} < 32:"
        yield (
            s,
            f"{ind}        _put_row_m(_rows_a, _rc + _wid, _lane32, "
            f"_z32, ((_rc + _wid) < {s.width}) & "
            f"(_lane32 >= {state.nest['points']}))",
        )
    yield s, f"{ind}tl.barrier()"


def _gluon_row_accum(ir, s, ind):
    state = _STATE.get()
    if s.dtype != "f32":
        _gluon_refuse(ir, f"RowAccum({s.dtype})")
    _need_helpers(state, "_lane_id", "_put_row_m", "_add_row_w0")
    width, points = state.nest["width"], state.nest["points"]
    pos_s = f"({value(s.pos)})" + (
        "[None, :]" if len(K.type_of(s.pos, ir.types).shape or ()) == 1 else ""
    )
    mask, entry = f"({value(s.mask)})[None, :] & ", value(s.src)
    if state.nest["persistent"]:
        mask, entry = "", f"tl.where({value(s.mask)}, {entry}, 0.0)"
    yield s, f"{ind}_col = ({pos_s}).to(tl.int32)"
    yield (
        s,
        f"{ind}_live = {mask}(_col >= 0) & (_col < {width}) "
        f"& (_wid == 0) & (_hw_lane < {points})",
    )
    yield (
        s,
        f"{ind}_entry = tl.broadcast(({entry})[None, :], _live)[0].to(tl.float32)",
    )
    yield (
        s,
        f"{ind}{'_put_row_m' if s.unique else '_add_row_w0'}(_rows_base, "
        f"_col, _hw_lane, _entry, _live)",
    )


def _gluon_row_products(ir, s, ind):
    state, info = _STATE.get(), _STATE.get().nest
    if s.dtype != "f32" or s.pitch != 36:
        _gluon_refuse(ir, f"RowProducts({s.dtype}, pitch={s.pitch})")
    warps, points, width, bands = info["warps"], info["points"], s.width, s.width // 16
    tri, slots, rounds, reg_rounds = (
        info["tri"],
        info["slots"],
        info["rounds"],
        info["reg_rounds"],
    )
    v_rounds, vec_set = (width + warps - 1) // warps, set(s.vectors)
    _need_helpers(state, "_get_row", "_put_row_m", "_lane_id")
    band_e = (
        " + ".join(f"(_tl >= {b * (b + 1)}).to(tl.int32)" for b in range(1, bands))
        or "0 * _tl"
    )
    pub = lambda v: (
        f"-{v}"
        if s.reduction == "sum"
        else f"tl.abs({v})"
        if s.reduction == "abs"
        else f"1.0 + {v} * 0.0"
    )

    def select(index, values):
        bits = max(1, max(values).bit_length())
        if bits * warps <= 64:
            packed = sum(v << (i * bits) for i, v in enumerate(values))
            ty = "uint32" if bits * warps <= 32 else "uint64"
            return (
                f"(({packed} >> ({index}.to(tl.{ty}) * {bits})) & "
                f"{(1 << bits) - 1}).to(tl.int32)"
            )
        out = str(values[-1])
        for i in range(len(values) - 2, -1, -1):
            out = f"tl.where({index} == {i}, {values[i]}, {out})"
        return out

    paired = bool(info["panels"])
    rbase, cbase = ("8 * _ga", "8 * _gb") if paired else ("16 * _bd", "8 * _c8")
    second = "_r8" if paired else "_r0 + 8"

    def geom(j, p):
        yield s, f"{p}_tl = _wid + {j * warps}"
        if info["panels"]:
            for axis, values in zip(("ga", "gh", "gb"), zip(*info["panels"])):
                # Each round can reach only its own warp-sized panel slice.
                values = values[j * warps : (j + 1) * warps]
                yield s, f"{p}_{axis} = {select('_wid', values)}"
        elif tri:
            yield s, f"{p}_bd = {band_e}"
            yield s, f"{p}_c8 = _tl - _bd * (_bd + 1)"
        else:
            yield s, f"{p}_bd, _c8 = _tl // {2 * bands}, _tl % {2 * bands}"

    def load_s(j, p):
        if j < reg_rounds:
            return [f"_s_{j}_{i}" for i in range(4)], []
        out = [f"{p}_sbo = ((({j - reg_rounds}) * {warps} + _wid) * 32 + _lane32) * 4"]
        return [f"_st_{i}" for i in range(4)], out + [
            f"{p}_st_{i} = tl.reshape(_sbuf.gather(tl.reshape(_sbo + {i}, "
            f"({warps * 32},)), 0), ({warps}, 32))"
            for i in range(4)
        ]

    # Non-lean rows normalize in place, after *all* writers (including
    # stable, aliased and prior columns). Each 8-row panel has 16 spare
    # words between its two 128-word lane halves. Publish one flag per row
    # there, across the existing normalization-to-contraction barrier.
    support = s.skip_zero_tiles and not info["separate_rows"] and s.precision != "ieee"

    if support:
        # _kind below constructs exactly 0/1/2. GLUON_ROW places each row
        # in one physical warp; both calls are outside divergent control.
        _need_helpers(state, "_support_max")

    def flag_address(row):
        return f"_rows_a + (({row}) // 8 * 288 + 128 + ({row}) % 8) * 4"

    if info["persistent"]:
        yield (
            s,
            f"{ind}_rows_dirty = tl.sum((~(tl.abs({value(s.scale)}) < "
            f'float("inf"))).to(tl.int32), 0) != 0',
        )
    yield s, f"{ind}tl.barrier()"
    for k in range(v_rounds):
        r, ok = f"({k * warps} + _wid)", f"({k * warps} + _wid < {width})"
        rs = f"tl.where({ok}, {r}, 0)"
        yield (
            s,
            f"{ind}_rl = tl.where(_hw_lane < {points}, "
            f"_get_row(_rows_base, {rs}, _lane_b) * {value(s.scale)}[None, :], "
            f"0.0)",
        )
        yield (
            s,
            f"{ind}_put_row_m(_rows_a, {rs}, "
            f"_hw_lane, _rl, {ok} & (_hw_lane < {points}))",
        )
        if support:
            # Treat nonfinite values and values near TF32 overflow as
            # exceptional. In particular 0 * infinity must execute its MMA.
            yield (
                s,
                f"{ind}_kind = tl.where(tl.abs(_rl) < 2.0**127, "
                f"(_rl != 0).to(tl.int32), 2)",
            )
            yield s, f"{ind}_flag = _support_max(_kind.to(tl.float32))"
            yield (
                s,
                f"{ind}_smem_put_m({flag_address(rs)}, _flag, {ok} & (_hw_lane == 0))",
            )
        term = f"tl.where(_hw_lane < {points}, _rl * {value(s.gradient)}[None, :], 0.0)"
        if not s.reassociate:
            term = f"tl.sum({term}, 1)"
        yield s, f"{ind}_vacc_{k} += {term}"
    yield s, f"{ind}tl.barrier()"
    coords = [
        (b, c) for b in range(bands) for c in range(2 * (b + 1) if tri else 2 * bands)
    ]
    for j in range(rounds):
        yield from geom(j, ind)
        sv, lds = load_s(j, ind)
        for ln in lds:
            yield s, ln
        sa, act = ", ".join(sv), f"(_tl < {slots})"
        if support:
            for axis, size, stripe in (("a", 16, "_bd"), ("b", 8, "_c8")):
                row = f"tl.minimum({size} * {stripe} + _lane32 % {size}, {width - 1})"
                if paired:
                    stripe = (
                        "tl.where(_lane32 % 16 < 8, _ga, _gh)" if axis == "a" else "_gb"
                    )
                    row = f"tl.minimum(8 * ({stripe}) + _lane32 % 8, {width - 1})"
                yield (
                    s,
                    f"{ind}_flag_{axis} = _support_max(_smem_get({flag_address(row)}))",
                )
            act += (
                " & (((_flag_a != 0) & (_flag_b != 0)) | "
                "(_flag_a == 2) | (_flag_b == 2))"
            )
        vmask = sum(
            1 << w
            for w in range(warps)
            if j * warps + w < slots
            and vec_set
            and s.precision != "ieee"
            and any(
                16 * coords[j * warps + w][0] <= v < 16 * coords[j * warps + w][0] + 16
                or 8 * coords[j * warps + w][1] <= v < 8 * coords[j * warps + w][1] + 8
                for v in vec_set
            )
        )
        if s.precision == "ieee":
            _need_helpers(state, "_schur_tile_ieee")
            yield (
                s,
                f"{ind}{sa} = _schur_tile_ieee(_rows_a, _rows_base, "
                f"16 * _bd, 8 * _c8, _lane32, {act}, {sa})",
            )
        else:
            fn = f"_schur_tile{'_pair' if paired else ''}_{s.precision}"
            checked = support and s.precision == "tf32x3" and info["checked_rounding"]
            chains = info["mma_chains"] and s.precision == "tf32x3"
            if checked:
                fn += "_checked"
            if chains:
                fn += "_chains"
            if paired or checked or chains:
                state.definitions[fn] = _schur_tile_helper(
                    s.precision, paired, checked, chains
                )
            tail = ", ((_flag_a == 2) | (_flag_b == 2))" if checked else ""
            if paired:
                yield (
                    s,
                    f"{ind}_a2 = _rows_a + 4 * (tl.minimum(_gh, {width // 8 - 1}) "
                    f"* 288 + _lane32 * 4)",
                )
            _need_helpers(state, fn)
            yield (
                s,
                f"{ind}_ap, _bp = _rows_a + 4 * ({rbase} * 36 + _lane32 * 4), "
                f"_rows_base + 4 * ({cbase} * 36 + _lane32 * 4)",
            )
            if vmask:
                _need_helpers(state, "_schur_tile_ieee")
                yield s, f"{ind}_vt = ((1 << _wid) & {vmask}) != 0"
                mma = [f"_mma_{i}" for i in range(4)]
                scalar = [f"_ieee_{i}" for i in range(4)]
                yield s, f"{ind}{', '.join(mma)} = {fn}(_ap, {act}, _bp, {sa}{tail})"
                yield (
                    s,
                    f"{ind}{', '.join(scalar)} = _schur_tile_ieee(_rows_a, _rows_base, "
                    f"16 * _bd, 8 * _c8, _lane32, {act} & _vt, "
                    f"{sa})",
                )
                for i, dest in enumerate(sv):
                    row = f"(16 * _bd + _lane32 // 4 + {8 * (i // 2)})"
                    col = f"(8 * _c8 + (_lane32 % 4) * 2 + {i % 2})"
                    mask = " | ".join(
                        f"({axis} == {v})"
                        for v in sorted(vec_set)
                        for axis in (row, col)
                    )
                    yield s, f"{ind}{dest} = tl.where({mask}, {scalar[i]}, {mma[i]})"
            else:
                tail = (", _a2" if paired else "") + tail
                yield s, f"{ind}{sa} = {fn}(_ap, {act}, _bp, {sa}{tail})"
        if j >= reg_rounds:
            for i in range(4):
                yield (
                    s,
                    f"{ind}_sbuf.scatter(tl.reshape({sv[i]}, ({warps * 32},)), "
                    f"tl.reshape(_sbo + {i}, ({warps * 32},)), 0)",
                )
    yield s, f"{ind}if {state.last_tile}:"
    body = ind + "    "
    yield s, f"{body}_pbase, _pstride = {value(s.base)}, {value(s.stride)}"
    for k in range(v_rounds):
        r, ok = f"({k * warps} + _wid1)", f"({k * warps} + _wid1 < {width})"
        yield (
            s,
            f"{body}_vc = tl.load({s.col_ptr} + _pbase + {r}, "
            f"mask={ok}, other=-1).to(tl.int32)",
        )
        yield (
            s,
            body
            + _atomic_add(
                s,
                s.vector_atomic,
                "_pbase + _vc",
                pub(f"tl.sum(_vacc_{k}, 1)" if s.reassociate else f"_vacc_{k}"),
                f"{ok} & (_vc >= 0)",
            ),
        )
    for j in range(rounds):
        yield from geom(j, body)
        sv, lds = load_s(j, body)
        for ln in lds:
            yield s, ln
        act = f"(_tl < {slots})"
        yield (
            s,
            f"{body}_r0, _c0 = {rbase} + _lane32 // 4, {cbase} + (_lane32 % 4) * 2",
        )
        if paired:
            yield s, f"{body}_r8 = 8 * _gh + _lane32 // 4"
        for nm, off in (
            ("_ca0", "_r0"),
            ("_ca1", second),
            ("_cb0", "_c0"),
            ("_cb1", "_c0 + 1"),
        ):
            mask = act
            if paired and nm == "_ca1":
                mask += f" & (_gh < {(s.live_rows + 7) // 8})"
            yield (
                s,
                f"{body}{nm} = tl.load({s.col_ptr} + _pbase + {off}, "
                f"mask={mask}, other=-1).to(tl.int32)",
            )
        for i, (ca, cb, ro, co) in enumerate(
            (
                ("_ca0", "_cb0", "_r0", "_c0"),
                ("_ca0", "_cb1", "_r0", "_c0 + 1"),
                ("_ca1", "_cb0", second, "_c0"),
                ("_ca1", "_cb1", second, "_c0 + 1"),
            )
        ):
            out, ok = pub(sv[i]), f"({act} & ({ca} >= 0) & ({cb} >= 0))"
            offset = f"(_pbase + {ca}) * _pstride + {cb}"
            lower, strict = f"({ro}) >= ({co})", f"({ro}) > ({co})"
            if paired and s.row_support is not None:
                cross = f"(({ro}) // 8 != ({co}) // 8)"
                lower, strict = f"{cross} | ({lower})", f"{cross} | ({strict})"
            yield (
                s,
                body
                + _atomic_add(
                    s,
                    s.square_atomic,
                    offset,
                    out,
                    ok + (f" & ({lower})" if tri else ""),
                ),
            )
            if tri:
                mirror = f"(_pbase + {cb}) * _pstride + {ca}"
                yield (
                    s,
                    body
                    + _atomic_add(
                        s, s.square_atomic, mirror, out, f"{ok} & ({strict})"
                    ),
                )
    if not s.row_reuse_only:
        yield s, f"{ind}tl.barrier()"


def _gluon_block_sum(ir, s, ind):
    if s.lane_partial:
        if s.range_ptr is None or s.range_add:
            acc = s.range_acc or f"_split_{K.pointer_base(s.ptr, ir.types)}"
            info = _STATE.get().nest
            if info["warp_cost"] and s.split_slot is not None:
                if s.dtype != "f64":
                    _gluon_refuse(ir, "single-warp cost requires FP64 partials")
                # RowLayout assigns (warp, lane) to (row, column). At B == 32
                # each thread owns exactly one element and _wid is warp-uniform.
                shape = f"[{info['warps']}, {info['points']}]"
                yield (
                    s,
                    (
                        f"{ind}tl.static_assert({info['points']} == 32, "
                        "'single-warp cost requires B == 32')"
                    ),
                )
                _need_helpers(_STATE.get(), "_warp_sum")
                yield (
                    s,
                    (
                        f"{ind}{acc} = _warp_sum(_wid + "
                        f"tl.zeros({shape}, tl.int32, RowLayout), {acc}, "
                        f"tl.broadcast({s.acc}[None, :], {acc})[0])"
                    ),
                )
            else:
                yield s, f"{ind}{acc} += {s.acc}.to({dtype(s.dtype)})"
        return
    if s.range_ptr is not None:
        if s.range_add:
            _need_helpers(_STATE.get(), "_warp_sum")
            yield (
                s,
                f"{ind}{s.range_acc} = _warp_sum(_wid1, {s.range_acc}, "
                f"tl.sum({s.acc}, 0))",
            )
        return
    if s.split_slot is None:
        yield from _emit_BlockSum(ir, s, ind)
        return
    ptr = K.pointer_base(s.ptr, ir.types)
    _need_helpers(_STATE.get(), "_warp_sum")
    yield s, f"{ind}_split_{ptr} = _warp_sum(_wid1, _split_{ptr}, tl.sum({s.acc}, 0))"


def _gluon_view_table(ir, s, ind):
    _need_helpers(_STATE.get(), "_view_table_base", "_smem_put_m")
    yield s, f"{ind}{s.name} = _view_table_base({s.extent * s.stride})"
    scope = ind
    yield s, f"{ind}if {value(s.guard)}:"
    ind += "    "
    yield s, f"{ind}_vt_wid = tl.arange(0, {s.warps}, layout=WarpAxis)[:, None]"
    yield s, f"{ind}_vt_lane = tl.arange(0, 32, layout=Lanes)[None, :]"
    yield (
        s,
        f"{ind}for _vt_pass in tl.static_range({(s.extent + s.warps - 1) // s.warps}):",
    )
    yield (
        s,
        f"{ind}    _vt_view = tl.minimum(_vt_pass * {s.warps} + _vt_wid, "
        f"{s.extent - 1})",
    )
    for slot, addr in enumerate(s.addresses):
        yield (
            s,
            (
                f"{ind}    _smem_put_m({s.name} + "
                f"(_vt_view * {s.stride} + {slot}) * 4, "
                f"tl.load({value(addr)}).to(tl.float32), "
                f"(_vt_pass * {s.warps} + _vt_wid < {s.extent}) & (_vt_lane == 0))"
            ),
        )
    yield s, f"{scope}tl.barrier()"


def _gluon_window_all(ir, s, ind):
    yield (
        s,
        f"{ind}if tl.max((({value(s.mask)}) & ~({name(s.valid, ir)}))"
        f".to(tl.int32), 0) != 0:",
    )
    yield s, f'{ind}    tl.atomic_and({s.ptr}, 0, sem="relaxed")'


GLUON_EFFECTS = {
    e: EFFECTS[e]
    for e in (
        K.Block,
        K.Compute,
        K.LoadIn,
        K.Layout,
        K.Let,
        K.Store,
        K.Accum,
        K.TileAccum,
        K.TileAtomic,
        K.TileOrdered,
        K.Return,
        K.BlockSum,
        K.TileLoad,
        K.TileStore,
    )
} | {
    K.ViewTable: _gluon_view_table,
    K.BlockSum: _gluon_block_sum,
    K.WindowAll: _gluon_window_all,
    K.Block: _gluon_view_loop,
    K.Gram: _gluon_gram,
    K.CongruenceRecover: lambda ir, s, ind: _gluon_refuse(ir, "an unplaced recovery"),
    K.DotAccum: _gluon_dot,
    K.SharedRows: _gluon_shared,
    K.RowBuf: _gluon_row_buf,
    K.RowAccum: _gluon_row_accum,
    K.RowProducts: _gluon_row_products,
    K.Zeros: _gluon_zeros,
    K.RowSum: _gluon_sum,
}


def gluon_source(ir, disabled=frozenset()):
    from . import passes

    ir = passes.run(fresh(ir), disabled)
    for effect in K.walk(ir.blocks):
        if type(effect) not in GLUON_EFFECTS:
            _gluon_refuse(ir, type(effect).__name__)
    if ir.helpers or ir.keep_nan:
        _gluon_refuse(ir, sorted(ir.helpers) or "NaN-propagating extrema")
    state = _RenderState(GLUON_OPS, GLUON_EFFECTS)
    state.ir = ir
    state.definitions = dict(GLUON_HELPERS)
    placed = any(isinstance(e, K.Block) and e.placement for e in K.walk(ir.blocks))
    return kernel_text(
        ir,
        state=state,
        decorator="@gluon.jit",
        definitions=state.definitions,
        prologue=GLUON_ROW_PROLOGUE if placed else GLUON_PROLOGUE,
    )


def gluon_module(header, *texts):
    return module(
        header,
        *texts,
        imports=GLUON_IMPORTS,
        library_import=(
            "from triton.experimental.gluon.language.extra import libdevice\n"
        ),
    )
