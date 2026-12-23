# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The step's kernels beside an elimination: the block step, the back-substitution,
the bounded retraction, the stopping gradient and the damping.
"""

from __future__ import annotations

from functools import reduce

from dsolve import expr as ex
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.generator import pivot
from dsolve.expr.interp.build import Eager
from dsolve.ir import types
from dsolve.solver import lm

from .choices import Form, OperationPrecision
from .elimination import factor_of
from .kernels import MEMBER, Gen, total


def block_step(d, width, form=Form(), rebase=False, columns=False):
    """One owned packed block's E*dx, stored in global block/member order. `rebase`: one
    64-bit row address a block, its elements at constant offsets (sign-extended once).
    `columns`: a block's first column from its own contiguous table, not from the
    (owner, column) pairs."""
    z = Gen(
        "gen_block_step",
        dict(
            E="*f64",
            DX="*f64",
            Out="*f64",
            Slots=form.table,
            Ids=form.table,
            Base="i32",
            N="i32",
        ),
        ("B",),
    )
    z.lanes()
    o = K.sym("o")
    z.pre += [
        K.Def(
            "col", K.load(K.sym("Slots") + (o if columns else o * 2 + 1), K.sym("m"), 0)
        ),
        K.Def("id", K.load(K.sym("Ids") + o, K.sym("m"), 0)),
    ]
    if rebase:
        dx = [
            z.read(f"dx{c}", "DX", K.const(c), base=K.sym("col")) for c in range(width)
        ]
        row = K.sym("Base") + o * (d * width)
        for i in range(d):
            values = [
                z.read(f"e{i}_{c}", "E", K.const(i * width + c), base=row)
                for c in range(width)
            ]
            z.put(
                "Out",
                K.const(i),
                total(v * x for v, x in zip(values, dx)),
                base=K.sym("id") * d,
            )
        return z.finish()
    dx = [z.read(f"dx{c}", "DX", K.sym("col") + c) for c in range(width)]
    for i in range(d):
        values = [
            z.read(f"e{i}_{c}", "E", K.sym("Base") + (o * d + i) * width + c)
            for c in range(width)
        ]
        z.put("Out", K.sym("id") * d + i, total(v * x for v, x in zip(values, dx)))
    return z.finish()


def backsub(
    d,
    form,
    precision=OperationPrecision(),
    *,
    storage="f64",
    arithmetic=None,
    fold_constant=False,
):
    """Per lane: its step dl = -P^-1 (q + E dx) and its share of the model decrease.
    E dx is the fold of the block step's stored products (`block_step`), the layout's
    block width `BW` an argument or (`fold_constant`) a compile-time constant."""
    z = Gen(
        "gen_backsub",
        dict(
            E="*f64",
            F="*f64",
            P="*f64",
            DL="*f64",
            Model="*f64",
            N="i32",
            Solved="*f64",
            Ptr=form.table,
            Owners=form.table,
            Bound=form.table,
        )
        | ({} if fold_constant else dict(BW="i32")),
        ("B", "BW") if fold_constant else ("B",),
        precision,
        storage=storage,
        arithmetic=arithmetic,
    )
    z.lanes()
    o = K.sym("o")
    # Ptr and Bound count padded columns; BW is the bound layout's block width.
    z.pre += [
        K.Def("o", K.load(K.sym("Owners") + o, K.sym("m"), 0)),
        K.Def("base", K.load(K.sym("Ptr") + o, K.sym("m"), 0)),
        K.Def("end", K.load(K.sym("Ptr") + o + 1, K.sym("m"), 0)),
        K.Def("limit", K.load(K.sym("Bound") + K.program_id(0))),
    ]
    D = [z.read(f"D{i}", "P", o * d * (d + 2) + i * (d + 2) + d + 1) for i in range(d)]
    z.pre += [
        K.Def("base", K.sym("base") // K.sym("BW")),
        K.Def("end", K.sym("end") // K.sym("BW")),
        K.Def("limit", K.sym("limit") // K.sym("BW")),
    ]
    pos = K.sym("base") + K.sym("k")
    mask = K.sym("m") & (pos < K.sym("end"))
    e = [z.read(f"e{i}", "E", pos * d + i, "mc", level=MEMBER) for i in range(d)]
    Edx = [z.acc(f"r{i}") for i in range(d)]
    z.walk([K.Def("mc", mask)], {f"r{i}": e[i] for i in range(d)}, "limit")
    solved = z.read("solved", "Solved", K.const(0), None)
    L, q = factor_of(z, d, o)
    rhs = [q[i] + Edx[i] for i in range(d)]
    dl = [-v * solved for v in pivot.solve_lt(L, rhs)]
    model = total(q[i] * q[i] + D[i] * dl[i] * dl[i] for i in range(d))
    for i in range(d):
        z.put("DL", o * d + i, dl[i])
    if precision.partial == "f32":
        z.program_sum("Model", ex.where(z.var("model_mask", "m"), model, 0.0))
    else:
        z.put("Model", o, model)
    return z.finish()


def steps(z, vt, ptr, comps, at=None):
    """A row's tangent entries read from `ptr`: its own (`comps` None; `at`: where entry
    c lies) or its free components `comps` of a reduced vector whose first column is
    F."""
    o, nt = K.sym("o"), vt.tangent
    if comps is None:
        return [z.read(f"t{c}", ptr, at(c) if at else o * nt + c) for c in range(nt)]
    return [
        z.read(f"t{c}", ptr, K.sym("F") + o * len(comps) + comps.index(c))
        if c in comps
        else z.g.const(0.0)
        for c in range(nt)
    ]


LISTED = {"Idx": "*i32", "Cnt": "*i32"}  # (a lane list's params, `Gen.lanes`)


def bound_offset(shape, row, component):
    if len(shape) == 1:
        return K.const(0 if shape[0] == 1 else component)
    return (K.const(0) if shape[0] == 1 else row) * shape[1] + (
        0 if shape[1] == 1 else component
    )


def retraction(
    field,
    name,
    comps=None,
    first=None,
    bounds=(),
    held=None,
    packed_norms=False,
    alpha=False,
    listed=False,
    precision=OperationPrecision(),
):
    """A field's candidate rows by its own chart (`types.View.retract`, the one the
    torch stage calls), no box, and its two norm shares per row. `comps` None: an
    eliminated field (its rows' own steps, every one free); else a retained one: its
    free components of the reduced step, a row held whole (M) left out of the values'
    norm. `alpha`: the step scaled by the number at Alpha (a line search's trial).
    `listed`: over the lanes of a lane list (`Gen.lanes`)."""
    vt = types.View(field.type)
    ns, nt = len(vt.storage), vt.tangent
    params = dict(
        X="*f64",
        D="*f64",
        M="*i1",
        Mask="*i1",
        Lo="*f64",
        Hi="*f64",
        Out="*f64",
        Xsq="*f64",
        Ssq="*f64",
        Norm="*f64",
        N="i32",
        F="i32",
    )
    params |= (dict(Alpha="*f64") if alpha else {}) | (LISTED if listed else {})
    z = Gen(name, params, ("B",), precision)
    z.kb.keep_nan = True
    z.lanes(listed)
    o = K.sym("o")
    x = [z.read(f"x{c}", "X", o * ns + c) for c in range(ns)]
    step = (
        steps(z, vt, "D", comps)
        if first is None
        else [
            z.read(f"t{c}", "D", first + o * len(comps) + comps.index(c))
            if c in comps
            else z.g.const(0.0)
            for c in range(nt)
        ]
    )
    if alpha:
        a = z.read("alpha", "Alpha", K.const(0), None)
        step = [s if s.op == "const" else a * s for s in step]
    moved = list(vt.retract(list(x), step))
    for c in range(ns):
        for shape, ptr, op in zip(bounds, ("Lo", "Hi"), (ex.maximum, ex.minimum)):
            if shape is not None:
                mask = "m" if len(shape) == 2 and shape[0] != 1 else None
                moved[c] = op(
                    moved[c], z.read(f"{ptr}{c}", ptr, bound_offset(shape, o, c), mask)
                )
        value = moved[c]
        if precision.arithmetic != "f64":
            still = reduce(
                ex.land, [ex.land(ex.le(s, 0.0), ex.ge(s, 0.0)) for s in step]
            )
            still = ex.land(still, ex.land(ex.le(value, x[c]), ex.ge(value, x[c])))
            original = z.read(f"kept{c}", "X", o * ns + c, dtype="f64")
            value = ex.where(still, original, ex.cast(value, "f64"))
        z.put("Out", o * ns + c, value)
    xsq = total(v * v for v in x)
    mask_rows = held if held is not None else comps is not None
    if mask_rows:
        mask = "Mask" if packed_norms else "M"
        held_row = reduce(
            ex.land, [z.read(f"held{c}", mask, o * nt + c) for c in range(nt)]
        )
        xsq = ex.where(held_row, 0.0, xsq)
    ssq = total((moved[c] - x[c]) * (moved[c] - x[c]) for c in vt.step_components)
    z.put("Norm" if packed_norms else "Xsq", o * 2 if packed_norms else o, xsq)
    z.put("Norm" if packed_norms else "Ssq", o * 2 + 1 if packed_norms else o, ssq)
    return z.finish()


def stopping(
    field,
    name,
    comps=None,
    bounds=(),
    precision=OperationPrecision(),
    gradient=None,
    held=None,
    listed=False,
):
    """A field's stopping increments by its chart (`types.View.stopping_increment`),
    their magnitudes per row and tangent component, 0 at a held one. `comps` None: an
    eliminated field, its gradient the pivots' column; else a retained one's free
    components of the raw reduced gradient. `gradient`: (stride, column), a row's entry
    c at o nt stride + c stride + column of G (None: the pivots' [P | g | D]); `held`:
    M holds components (None: where `comps` is given). The host takes the largest (a
    NaN stays one: no maximum here). `listed`: over the lanes of a lane list."""
    vt = types.View(field.type)
    ns, nt = len(vt.storage), vt.tangent
    z = Gen(
        name,
        dict(
            X="*f64",
            G="*f64",
            M="*i1",
            Inc="*f64",
            Lo="*f64",
            Hi="*f64",
            N="i32",
            F="i32",
        )
        | (LISTED if listed else {}),
        ("B",),
        precision,
    )
    z.kb.keep_nan = True
    z.g.build = Eager(z.g)
    if precision.arithmetic == "f64":
        z.float_reads.remove("G")  # The chart sees the gradient in its stored dtype.
    z.lanes(listed)
    o = K.sym("o")
    x = [z.read(f"x{c}", "X", o * ns + c) for c in range(ns)]
    stride, column = gradient or (nt + 2, nt)
    g = steps(z, vt, "G", comps, lambda c: o * nt * stride + c * stride + column)

    def project(values):
        for c in range(len(values)):
            for shape, ptr, op in zip(bounds, ("Lo", "Hi"), (ex.maximum, ex.minimum)):
                if shape is not None:
                    mask = "m" if len(shape) == 2 and shape[0] != 1 else None
                    bound = z.read(f"{ptr}{c}", ptr, bound_offset(shape, o, c), mask)
                    value = values[c]
                    # Keep the original signed zero on a tie with the bound.
                    inside = ex.ge(value, bound) if ptr == "Lo" else ex.le(value, bound)
                    values[c] = ex.where(inside, value, op(value, bound))
        return values

    inc = vt.stopping_increment(
        list(x), g, project if any(s is not None for s in bounds) else None
    )
    for v in ex.toposort([z.g.lift(v) for v in inc]):
        z.kb.val(v).from_chart = True
    for c in range(nt):
        value = ex.cast(inc[c], "f64")
        size = ex.where(ex.gt(value, 0.0), value, -value)
        if comps is not None if held is None else held:
            size = ex.where(z.read(f"held{c}", "M", o * nt + c), 0.0, size)
        z.put("Inc", o * nt + c, size)
    return z.finish()


def damping_values(tr, landmark=False):
    """The common LM law, one generated vector kernel per retained field."""
    z = Gen(
        "gen_damping_values",
        dict(Diag="*f64", Scale="*f64", D="*f64", Mu="*f64", N="i32", F="i32"),
        ("B",),
    )
    z.lanes()
    at = K.sym("o") + K.sym("F")
    diag = z.read("diag", "Diag", at)
    scale = z.read("scale", "Scale", at)
    mu = z.read("mu", "Mu", K.const(0), None)
    ops = lm.DampingOps(ex.sqrt, ex.maximum, ex.minimum)
    s = lm.jacobi_scale(scale, ops) if tr.jacobi_scaling else 1.0
    lo, hi = lm.diagonal_bounds(s, tr.min_lm_diagonal, tr.max_lm_diagonal)
    value = lm.damping(diag, lo, hi, mu, ops)
    if landmark and tr.landmark_damping:
        value += tr.landmark_damping * diag
    z.put("D", at, value)
    return z.finish()


def damping_matrix(lower=False):
    """Full symmetric consumer, or lower-only storage for a lower-aware gather."""
    z = Gen(
        "gen_damping_matrix",
        dict(H="*f64", D="*f64", Out="*f64", N="i32", R="i32"),
        ("B",),
    )
    z.lanes()
    o, R = K.sym("o"), K.sym("R")
    a, b = o // R, o % R
    h = z.read("h", "H", o)
    if not lower:
        h = 0.5 * (h + z.read("ht", "H", b * R + a))
    diag = z.read("d", "D", a)
    z.pre.append(K.Def("same", K.eq(a, b)))
    same = z.var("same")
    z.put("Out", o, h + ex.where(same, diag, 0.0))
    return z.finish()
