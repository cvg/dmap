# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The Triton literal sites the printers do not spell exactly: the guard of the
literal-precision policy (`dsolve.expr.interp.literal_precision`: how Triton types a float
literal, and where the printers spell one in its operand's precision). Six sites round
the literal and are not rewritten, so a printed kernel must not hold one where the
operand is fp64:

    load_other   tl.load(..., other=c)        the fill, in the loaded array's element
                                              type
    store        tl.store(ptr, c)             the value, in the pointer's element type
                                              (a kernel-IR Store's is spelled typed:
                                              this finds one printed otherwise)
    clamp        tl.clamp(x, c, ...)          a bound, in x's type
    constexpr    a float tl.constexpr parameter
                                              its value is inlined as a literal (the
                                              default the text shows)
    scalar_arg   a float scalar parameter     Triton types every Python float argument
                                              fp32: a parameter declared f64 (or T, an
                                              fp64 instance) never receives one
    select       x = tl.where(c, c1, c2)      both value operands literals: x is fp32
                                              whatever reads it (the printer spells such
                                              a literal in its readers' precision);
                                              a site where a
                                              reader's other operand is fp64 (through
                                              readers that select x against a literal)

`sites(text, types)` finds them on the text's AST (every `@triton.jit` function): c a
float literal fp32 does not represent, the operand fp64 or possibly fp64 -- its dtype
from `types` (a kernel's kernel IR: its declared parameter types and `KernelIR.types`),
else inferred from the text (casts, zero / full tiles, loads through a typed pointer,
arithmetic's promotion); an operand whose dtype stays unknown counts as fp64 in a
function that computes in fp64 (names tl.float64, or a type f64 / T). Without `types` (a
corpus of texts alone) a scalar parameter is flagged where it meets a known fp64
operand. The printer (`printer.kernel_text`) refuses a kernel with a site
(`VerifyError`).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Optional

from dsolve.expr.interp.literal_precision import FLOAT_TOKEN, fp32_inexact

_RANK = {"f32": 0, "T": 1, "f64": 2}
_TL = {
    "float32": "f32",
    "float64": "f64",
    "float16": "f16",
    "bfloat16": "bf16",
    "int1": "i1",
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "uint8": "u8",
    "uint32": "u32",
    "uint64": "u64",
}
_SAME = {
    "sum",
    "max",
    "min",
    "cumsum",
    "reshape",
    "trans",
    "broadcast_to",
    "expand_dims",
    "view",
    "abs",
    "sqrt",
    "sqrt_rn",
    "exp",
    "log",
    "log1p",
    "sin",
    "cos",
    "atan",
    "rsqrt",
    "floor",
    "ceil",
    "maximum",
    "minimum",
    "fma",
    "dot",
    "join",
    "div_rn",
    "mul_rn",
    "clamp",
    "atomic_add",
    "permute",
    "split",
}
_ADDR = {
    "load",
    "store",
    "atomic_add",
    "atomic_max",
    "atomic_min",
    "atomic_xchg",
    "atomic_cas",
    "atomic_and",
    "atomic_or",
    "make_tensor_descriptor",
    "make_block_ptr",
}


@dataclass(frozen=True)
class Site:
    function: str
    form: str
    line: int
    text: str

    def __str__(self) -> str:
        return f"{self.function}:{self.line} {self.form}: {self.text}"


def _literal(node) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _literal(node.operand)
        return None if v is None else (-v if isinstance(node.op, ast.USub) else v)
    return None


def _is_jit(fn: ast.FunctionDef) -> bool:
    for d in fn.decorator_list:
        d = d.func if isinstance(d, ast.Call) else d
        if isinstance(d, ast.Attribute) and d.attr == "jit":
            return True
    return False


def _tl_call(node) -> Optional[str]:
    """`tl.<name>(...)` / `tl.math.<name>` / `libdevice.<name>`: the name, else None."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    base = node.func.value
    while isinstance(base, ast.Attribute):
        base = base.value
    return (
        node.func.attr
        if isinstance(base, ast.Name) and base.id in ("tl", "libdevice")
        else None
    )


def _promote(ds: list) -> Optional[str]:
    floats = [d for d in ds if d in _RANK]
    if floats:
        return max(floats, key=_RANK.get)
    real = [d for d in ds if d not in ("weak", "wint")]
    if any(d is None for d in real):
        return None
    if "weak" in ds:
        return "f32"
    return real[0] if real else "i32"


class _Fn:
    """One jit function: its parameters, the dtype of every expression (`dt`), and the
    sites."""

    def __init__(self, fn: ast.FunctionDef, types: Optional[dict], src: str):
        self.fn, self.typed = fn, types is not None
        self.types = dict(types or {})
        self.env: dict = {}
        args = fn.args.args
        defaults = [None] * (len(args) - len(fn.args.defaults)) + list(fn.args.defaults)
        self.params = [(a.arg, a.annotation, d) for a, d in zip(args, defaults)]
        self.constexpr = {
            n
            for n, ann, _ in self.params
            if ann is not None and "constexpr" in ast.unparse(ann)
        }
        self.fp64 = "float64" in src or any(
            str(d).lstrip("*") in ("f64", "T") for d in self.types.values()
        )
        self.out: list = []

    # ---- dtypes ----
    def name_dt(self, n: str) -> Optional[str]:
        if n in self.types:
            return self.types[n]
        if n in self.constexpr:
            return "constexpr"
        return self.env.get(n)

    def ptr_elem(self, addr) -> Optional[str]:
        for n in ast.walk(addr):
            if isinstance(n, ast.Name):
                d = self.name_dt(n.id)
                if isinstance(d, str) and d.startswith("*"):
                    return d[1:]
        return None

    def dtype_arg(self, node) -> Optional[str]:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "tl"
        ):
            return _TL.get(node.attr)
        if isinstance(node, ast.Attribute) and node.attr == "dtype":
            return self.dt(node.value)
        return None

    def dt(self, node) -> Optional[str]:
        if isinstance(node, ast.Constant):
            return (
                "i1"
                if isinstance(node.value, bool)
                else "weak"
                if isinstance(node.value, float)
                else "wint"
            )
        if isinstance(node, ast.Name):
            return self.name_dt(node.id)
        if isinstance(node, ast.UnaryOp):
            return "i1" if isinstance(node.op, ast.Not) else self.dt(node.operand)
        if isinstance(node, ast.BinOp):
            return _promote([self.dt(node.left), self.dt(node.right)])
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return "i1"
        if isinstance(node, ast.IfExp):
            return _promote([self.dt(node.body), self.dt(node.orelse)])
        if isinstance(node, ast.Subscript):
            return self.dt(node.value)
        if not isinstance(node, ast.Call):
            return None
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "to" and node.args:
            return self.dtype_arg(node.args[0])
        name = _tl_call(node)
        if name == "load":
            return self.ptr_elem(node.args[0]) if node.args else None
        if name in ("zeros", "full"):
            kw = {k.arg: k.value for k in node.keywords}
            d = kw.get(
                "dtype",
                node.args[-1]
                if len(node.args) >= (2 if name == "zeros" else 3)
                else None,
            )
            return None if d is None else self.dtype_arg(d)
        if name == "reduce" and node.args:
            return self.dt(node.args[0])
        if name == "where" and len(node.args) == 3:
            return _promote([self.dt(node.args[1]), self.dt(node.args[2])])
        if name in ("arange", "program_id", "num_programs"):
            return "i32"
        if name == "cast" and len(node.args) == 2:
            return self.dtype_arg(node.args[1])
        if name in _SAME and node.args:
            return _promote(
                [self.dt(a) for a in node.args if not isinstance(a, ast.Constant)]
                or ["weak"]
            )
        return None

    def may_f64(self, d: Optional[str]) -> bool:
        return d in ("f64", "T") or (d is None and self.fp64)

    # ---- sites ----
    def site(self, form: str, node) -> None:
        self.out.append(
            Site(
                self.fn.name,
                form,
                getattr(node, "lineno", self.fn.lineno),
                ast.unparse(node)[:160],
            )
        )

    def call(self, node: ast.Call) -> None:
        name = _tl_call(node)
        kw = {k.arg: k.value for k in node.keywords}
        if name == "load":
            other = kw.get("other", node.args[2] if len(node.args) > 2 else None)
            v = None if other is None else _literal(other)
            if (
                v is not None
                and fp32_inexact(v)
                and node.args
                and self.may_f64(self.ptr_elem(node.args[0]))
            ):
                self.site("load_other", node)
        elif name == "store" and len(node.args) >= 2:
            v = _literal(node.args[1])
            if (
                v is not None
                and fp32_inexact(v)
                and self.may_f64(self.ptr_elem(node.args[0]))
            ):
                self.site("store", node)
        elif name == "clamp" and node.args:
            bounds = list(node.args[1:3]) + [kw[k] for k in ("min", "max") if k in kw]
            lits = [_literal(b) for b in bounds]
            other = [self.dt(node.args[0])] + [
                self.dt(b) for b, v in zip(bounds, lits) if v is None
            ]
            if any(v is not None and fp32_inexact(v) for v in lits) and self.may_f64(
                _promote(other)
            ):
                self.site("clamp", node)

    def scalar_uses(self) -> None:
        """Text alone: a parameter never in an address (a scalar) meeting a known fp64
        operand."""
        addr = set()
        for node in ast.walk(self.fn):
            if _tl_call(node) in _ADDR and node.args:
                addr |= {
                    n.id for n in ast.walk(node.args[0]) if isinstance(n, ast.Name)
                }
        scalars = {n for n, _, _ in self.params} - addr - self.constexpr
        for node in ast.walk(self.fn):
            ops = (
                (node.left, node.right)
                if isinstance(node, ast.BinOp)
                else (
                    [node.left] + node.comparators
                    if isinstance(node, ast.Compare)
                    else node.args
                    if _tl_call(node) in ("maximum", "minimum", "where", "fma")
                    else ()
                )
            )
            names = [o for o in ops if isinstance(o, ast.Name) and o.id in scalars]
            if names and any(self.dt(o) == "f64" for o in ops if o not in names):
                self.site("scalar_arg", node)

    def selects(self) -> None:
        """x = tl.where(c, c1, c2) with two literals, one fp32 does not represent, read
        beside a possibly-fp64 operand (`may_f64`; through y = tl.where(c, x, literal)
        in turn)."""
        lits, sel = {}, {}
        for node in ast.walk(self.fn):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and _tl_call(node.value) == "where"
                and len(node.value.args) == 3
            ):
                vs = [_literal(a) for a in node.value.args[1:]]
                name = node.targets[0].id
                if all(v is not None for v in vs) and any(fp32_inexact(v) for v in vs):
                    lits[name] = node
                elif any(v is not None for v in vs):
                    sel[name] = [
                        a.id for a in node.value.args[1:] if isinstance(a, ast.Name)
                    ]
        for name, node in lits.items():
            names = {name}
            while True:
                more = {y for y, xs in sel.items() if names & set(xs)} - names
                if not more:
                    break
                names |= more
            if any(self.may_f64(d) for d in self.read_as(names)):
                self.site("select", node)

    def read_as(self, names: set) -> list:
        """The dtypes `names` meet: the other operands of every arithmetic, comparison
        and value-selecting call reading one, a store's element type."""
        out = []
        for node in ast.walk(self.fn):
            ops = (
                [node.left, node.right]
                if isinstance(node, ast.BinOp)
                else [node.left] + node.comparators
                if isinstance(node, ast.Compare)
                else node.args[1:]
                if _tl_call(node) == "where"
                else node.args
                if _tl_call(node) in ("maximum", "minimum", "fma")
                else []
            )
            mine = [isinstance(o, ast.Name) and o.id in names for o in ops]
            if any(mine):
                out += [
                    self.dt(o)
                    for o, m in zip(ops, mine)
                    if not m and _literal(o) is None
                ]
            if (
                _tl_call(node) == "store"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Name)
                and node.args[1].id in names
            ):
                out.append(self.ptr_elem(node.args[0]))
        return out

    def run(self) -> list:
        for n, ann, d in self.params:
            v = None if d is None else _literal(d)
            if n in self.constexpr and v is not None and fp32_inexact(v) and self.fp64:
                self.site("constexpr", d)
            if (
                self.typed
                and n not in self.constexpr
                and self.types.get(n) in ("f64", "T")
            ):
                self.out.append(
                    Site(
                        self.fn.name,
                        "scalar_arg",
                        self.fn.lineno,
                        f"{n}: a float scalar parameter declared {self.types[n]}",
                    )
                )
        self.body(self.fn.body)
        self.selects()
        if not self.typed:
            self.scalar_uses()
        return self.out

    def body(self, stmts) -> None:
        for s in stmts:
            for node in (
                ast.walk(s)
                if not isinstance(s, (ast.For, ast.While, ast.If, ast.With))
                else (
                    [s.iter]
                    if isinstance(s, ast.For)
                    else [s.test]
                    if isinstance(s, (ast.While, ast.If))
                    else []
                )
            ):
                if isinstance(node, ast.Call):
                    self.call(node)
            if (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
            ):
                self.env[s.targets[0].id] = self.dt(s.value)
            elif isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                self.env[s.target.id] = _promote(
                    [self.env.get(s.target.id), self.dt(s.value)]
                )
            for inner in ("body", "orelse"):
                if isinstance(s, (ast.For, ast.While, ast.If, ast.With)) and getattr(
                    s, inner, None
                ):
                    self.body(getattr(s, inner))


def sites(
    text: str, types: Optional[dict] = None, kernel: Optional[str] = None
) -> list:
    """Every site of the six forms (module docstring) in `text`'s jit functions;
    `types`: name -> kernel-IR dtype ('f32', 'T', 'f64', '*f64', 'i32',
    'constexpr', ...) of the parameters and variables of the function `kernel` (None: of
    every function), the others read as text alone."""
    out, lines = [], text.splitlines()
    for fn in ast.parse(text).body:
        if isinstance(fn, ast.FunctionDef) and _is_jit(fn):
            src = "\n".join(lines[fn.lineno - 1 : fn.end_lineno])
            out += _Fn(
                fn, types if kernel is None or fn.name == kernel else None, src
            ).run()
    return out


_POSITIONS = ("other=", "tl.store(", "tl.clamp(", "constexpr", "tl.where(")


def _statements(text: str):
    """The text's lines joined while a bracket is open (a statement spanning lines is
    one item)."""
    cur, depth = [], 0
    for ln in text.splitlines():
        cur.append(ln)
        depth += sum(ln.count(c) for c in "([{") - sum(ln.count(c) for c in ")]}")
        if depth <= 0:
            yield "\n".join(cur)
            cur, depth = [], 0
    if cur:
        yield "\n".join(cur)


def printed_sites(text: str, ir) -> list:
    """The printer's check of a kernel it printed (`printer.kernel_text`): `sites` with
    its kernel-IR types. The five literal forms need a float literal fp32 does not
    represent in a statement that names their position (tl.load's other=, tl.store,
    tl.clamp, a constexpr parameter, tl.where), so a text without such a statement
    (comments included: the filter only lets more through) is not parsed; the scalar
    form reads the signature."""
    types = kir_types(ir)
    if any(
        any(k in st for k in _POSITIONS)
        and any(fp32_inexact(float(t)) for t in FLOAT_TOKEN.findall(st))
        for st in _statements(text)
    ):
        return sites(text, types, ir.name)
    return [
        Site(
            ir.name,
            "scalar_arg",
            0,
            f"{n}: a float scalar parameter declared {types[n]}",
        )
        for n, ann, _ in (ir.params or ())
        if not (ann and "constexpr" in str(ann)) and types.get(n) in ("f64", "T")
    ]


def kir_types(ir) -> dict:
    """A printed kernel's types for `sites`: its declared parameter types and every
    variable's inferred dtype."""
    out = {n: t.dtype for n, t in (ir.types or {}).items() if t.dtype is not None}
    out.update({n: d for n, d in (ir.param_types or {}).items() if d is not None})
    return out


__all__ = ["Site", "kir_types", "printed_sites", "sites"]
