# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The eliminated pivot's kernels: its factor, the cross rows, the stored products and
their contraction.

Dimensions are generator arguments, including the pivot's width d.
"""

from __future__ import annotations

from dataclasses import dataclass

from dsolve import expr as ex
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.generator import pivot
from dsolve.solver import lm

from .choices import STORED, Form, OperationPrecision
from .kernels import MEMBER, Gen, total


def factor_rows(d):
    """The entries of a lane's factor row: the packed factor, then y = L^-1 q."""
    return pivot.rows(d) + d


def pivot_kernel(
    d,
    tr,
    landmark,
    form=STORED,
    tail=False,
    precision=OperationPrecision(),
    normpad=0,
    *,
    storage="f64",
    arithmetic=None,
    raw=False,
    scale_type,
):
    """Per lane: the damped pivot [P | q | D] as the plan's Pivots buffer, then its
    inverse (Inv) or its factor and y (F); a failed pivot's are 0 (OK 0). `raw`
    (a row-form stage, `local`): PRaw holds what the passes took of the pivot's
    diagonal and gradient, the unreduced ones are written back and damped.
    `scale_type`: the type Scale is stored in (the pivot rows', `launch.linearize`)."""
    z = Gen(
        "gen_pivot",
        dict(
            Own="*f64",
            P="*f64",
            Inv="*f64",
            F="*f64",
            Scale="*f64",
            OK="*f64",
            Mu="*f64",
            N="i32",
            E="*f64",
            NormE="*" + precision.dtype("E"),
            W="i32",
            M="i32",
        )
        | (dict(PRaw="*f64") if raw else {}),
        ("B", "TAKE"),
        precision,
        storage=storage,
        arithmetic=arithmetic,
    )
    z.lanes()
    o = K.sym("o")
    h = own_rows(z, o, d)
    point = point_pivot(z, o, h, tr, landmark, form, tail, raw, scale_type)
    if normpad and form.solve != "sqrt":
        # (admitted: `Setup.specialize` decides schur.upstream on A.scalar_pivot)
        assert d == 1
        z.body += [
            z.kb.let(
                "normalizer",
                1.0
                / ex.sqrt(
                    ex.cast(point.rows[0][0], precision.arithmetic) + lm.SCALAR_REG
                ),
            ),
            K.Layout(K.Def("normscale", K.rows(K.sym("normalizer")))),
            K.Layout(K.Def("nm", K.rows(K.sym("m")))),
        ]
        address = K.rows(o) * normpad + K.cols(K.arange(0, normpad))
        value = z.read("normcross", "E", address, "nm") * z.var("normscale")
        z.put("NormE", address, ex.cast(value, precision.arithmetic), "nm")

    return z.finish()


def own_rows(z, o, d):
    """Read completed [H | g] rows at the pivot operation's arithmetic precision."""
    return [
        [
            z.read(f"h{i}_{j}", "Own", o * d * (d + 1) + i * (d + 1) + j)
            for j in range(d + 1)
        ]
        for i in range(d)
    ]


@dataclass
class PointPivot:
    """Expression rows [H+D | g | D], inverse columns, verdict and stored scales."""

    rows: list
    inverse: list
    ok: object
    scale: list


def point_pivot(
    z,
    o,
    h,
    tr,
    landmark,
    form,
    tail,
    raw,
    scale_type,
    store_inverse=True,
    damping_column=True,
    mu_at=None,
    record_flags=True,
):
    """Emit one damped point block per lane from bound [H | g] and Mu (a lane's own
    at `mu_at`, a trust region per landmark, else Mu's one value).
    Publish P = [H + D | g | D], first/reused Scale and the positive-finite OK.
    Scale rounds to scale_type before damping. P, Inv (or F) round at their
    stores. A consumer forwarding rows or inverse casts at that same storage boundary.
    Arithmetic and contraction follow the pivot operation's compile options.
    """
    d = len(h)
    mu = (
        z.read("mu", "Mu", K.const(0), None)
        if mu_at is None
        else z.read("mu", "Mu", mu_at, "m")
    )
    ops = lm.DampingOps(ex.sqrt, ex.maximum, ex.minimum)
    D, rows, scales = [], [], []
    for i in range(d):
        diag, at = h[i][i], o * 2 * d + 2 * i
        for j in range(2 if raw else 0):  # (the reduced blocks added)
            u = z.read(f"praw{i}_{j}", "PRaw", at + j) + h[i][i if j == 0 else d]
            z.put("PRaw", at + j, u)
            diag = u if j == 0 else diag
        old = z.read(f"old{i}", "Scale", o * d + i)
        took = ex.where(z.var("take", "TAKE"), diag, old)
        scale = z.kept("Scale", o * d + i, took, scale_type)
        scales.append(scale)
        s = lm.jacobi_scale(scale, ops) if tr.jacobi_scaling else 1.0
        lo, hi = lm.diagonal_bounds(s, tr.min_lm_diagonal, tr.max_lm_diagonal)
        dd = lm.damping(diag, lo, hi, mu, ops)
        D.append(dd + (tr.landmark_damping * diag if landmark else 0.0))
        row = []
        for j in range(d + 2):
            v = D[i] if j == d + 1 else h[i][j] + (D[i] if j == i else 0.0)
            row.append(v)
            if damping_column or j <= d:
                z.put("P", o * d * (d + 2) + i * (d + 2) + j, v)
        rows.append(row)
        # (the walk takes the gradient from the pivot, a class row has no tail column)
        if tail and form.layout not in ("classpos", "classrow"):
            z.put("E", form.at(d, i, K.sym("M"), o), h[i][d])
    a = [
        h[i][j] + (D[i] + (lm.SCALAR_REG if d == 1 else 0.0) if i == j else 0.0)
        for i in range(d)
        for j in range(i + 1)
    ]
    factor, ps = pivot.factor(a)
    ok = ex.gt(ps[0], 0.0)
    for p in ps:
        ok = ex.land(ok, ex.land(ex.gt(p, 0.0), ex.finite(p)))
    if record_flags:
        z.put("OK", o, ex.where(ok, 1.0, 0.0))
    if form.solve == "sqrt":
        y = pivot.solve_l(factor, [h[i][d] for i in range(d)])
        for k, v in enumerate(factor + y):
            z.put("F", o * factor_rows(d) + k, ex.where(ok, v, 0.0))
        return PointPivot(rows, [], ok, scales)
    # The scalar policy uses one reciprocal, exactly as plan.torch._inverse.
    lower = [
        pivot.solve_l(factor, [z.g.const(float(i == j)) for i in range(d)])
        for j in range(d)
    ]
    inverse = []
    for j in range(d):
        column = []
        for i in range(d):
            v = (
                1.0 / a[0]
                if d == 1
                else total(lower[i][k] * lower[j][k] for k in range(max(i, j), d))
            )
            column.append(ex.where(ok, v, 0.0))
            if store_inverse:
                z.put("Inv", (i * d + j) * K.sym("N") + o, column[-1])
        inverse.append(column)
    return PointPivot(rows, inverse, ok, scales)


def factor_of(z, d, o, mask="m"):
    """(the packed factor, y) of the lanes `o`, read from their factor rows."""
    n = pivot.rows(d)
    return (
        [z.read(f"l{k}", "F", o * factor_rows(d) + k, mask) for k in range(n)],
        [z.read(f"y{k}", "F", o * factor_rows(d) + n + k, mask) for k in range(d)],
    )


def cross(d, form=Form(), storage="f64", *, columns=True):
    """Per lane and position of its cross row: the solved row, and its share of the
    reduced gradient at the position's column (atomic). The positions are a walk of the
    lane's program (`Form.row`), or the second axis of the grid."""
    z = Gen(
        "gen_cross",
        dict(
            E="*f64",
            X="*f64",
            Inv="*f64",
            F="*f64",
            P="*f64",
            G="*f64",
            Col=form.table,
            Slots=form.table,
            Base="i32",
            N="i32",
            W="i32",
        ),
        ("B",),
        storage=storage,
    )
    z.lanes()
    o, n, walk = K.sym("o"), K.sym("N"), form.row == "walk"
    c, level, stores = (
        (K.sym("k"), MEMBER, []) if walk else (K.program_id(1), ("lane",), None)
    )
    if not walk and columns:
        z.pre += [K.Def("k", c), *z.position()]
    position = z.position()
    slot = o
    if form.packed:
        z.pre.append(K.Def("pivot", K.load(K.sym("Slots") + o * 2, K.sym("m"), 0)))
        o = K.sym("pivot")
        position = [
            K.Def("col", K.load(K.sym("Slots") + slot * 2 + 1, K.sym("m"), 0) + c),
            K.Def("mc", K.sym("m")),
        ]
    address = lambda j: (
        K.sym("Base") + (slot * d + j) * K.sym("W") + c
        if form.packed
        else form.at(d, j, c, o)
    )
    mask = "mc" if columns else "m"
    e = [z.read(f"e{j}", "E", address(j), mask, level=level) for j in range(d)]
    own = "m" if walk else mask  # the pivot: the lane's, read once a walk
    if form.solve == "sqrt":
        L, q = factor_of(z, d, o, own)
        x = pivot.solve_l(L, e)
    else:
        x = [
            total(
                z.read(f"i{i}_{j}", "Inv", (i * d + j) * n + o, own) * e[j]
                for j in range(d)
            )
            for i in range(d)
        ]
        q = [
            z.read(f"q{j}", "P", o * d * (d + 2) + j * (d + 2) + d, own)
            for j in range(d)
        ]
    for j in range(d):
        z.put(form.right, address(j), x[j], mask, into=stores)
    if form.gradient == "cross":
        z.put(
            "G",
            K.sym("col"),
            -total(x[j] * q[j] for j in range(d)),
            "mc",
            atomic=True,
            into=stores,
        )
    if walk:
        z.walk(position, {}, "W", stores)
    return z.finish()


def cross_solve(d, storage="f64"):
    return cross(d, STORED, columns=False, storage=storage)


def products(d, w, k, lanes, set_axis=1, storage="f64"):
    """One set per CTA; choose its axis by extent, reduce pairs across lanes."""
    z = Gen(
        "gen_products",
        dict(
            E="*f64",
            X="*f64",
            P="*f64",
            Members="*i64",
            S="*f64",
            V="*f64",
            N="i32",
            W="i32",
        ),
        ("B", "T"),
        storage=storage,
    )
    width = k * w
    z.pre += [
        K.Def(
            "pair", K.program_id(1 - set_axis) * K.sym("T") + K.arange(0, K.sym("T"))
        ),
        K.Def("a", K.sym("pair") // (width + 1)),
        K.Def("b", K.sym("pair") % (width + 1)),
        K.Def("l", K.arange(0, K.sym("B"))),
        K.Def(
            "lane",
            K.load(
                K.sym("Members") + K.program_id(set_axis) * lanes + K.sym("l"),
                K.sym("l") < lanes,
                -1,
            ),
        ),
        K.Def("m", (K.rows(K.sym("a")) < width) & (K.cols(K.sym("lane")) >= 0)),
    ]
    lane, a, b = K.cols(K.sym("lane")), K.rows(K.sym("a")), K.rows(K.sym("b"))
    terms = []
    for j in range(d):
        x = z.read(
            f"x{j}",
            "X",
            (j * K.sym("W") + K.where(K.eq(b, width), a, b)) * K.sym("N") + lane,
        )
        e = z.read(f"e{j}", "E", (j * K.sym("W") + a) * K.sym("N") + lane)
        q = z.read(f"q{j}", "P", lane * d * (d + 2) + j * (d + 2) + d)
        terms.append(x * ex.where(z.var("isvec", "vec"), q, e))
    z.pre.append(K.Def("vec", K.eq(b, width)))
    z.body += [z.kb.let("terms", total(terms)), z.kb.row_sum("sum", "terms")]
    aa, bb = K.sym("a"), K.sym("b")
    dest = (
        K.program_id(set_axis) * k * k * w * w
        + ((aa // w) * k + bb // w) * w * w
        + (aa % w) * w
        + bb % w
    )
    z.body += [
        z.kb.store_tile(K.sym("S") + dest, "sum", (aa < width) & (bb < width)),
        z.kb.store_tile(
            K.sym("V") + K.program_id(set_axis) * width + aa,
            "sum",
            (aa < width) & K.eq(bb, width),
        ),
    ]
    z.outputs |= {"S", "V"}
    return z.finish()


def products_rows(d, w, k):
    """A class whose sets hold one eliminated row each: the tile runs over the sets, the
    grid's second axis over the output rows; the cross solve Inv E is formed in
    registers, column by column, so no X is stored."""
    width = k * w
    z = Gen(
        f"gen_products_rows_d{d}",
        dict(
            E="*f64",
            Inv="*f64",
            P="*f64",
            Members="*i64",
            S="*f64",
            V="*f64",
            N="i32",
            L="i32",
            W="i32",
        ),
        ("B",),
    )
    z.lanes()
    z.pre += [
        K.Def("lane", K.load(K.sym("Members") + K.sym("o"), K.sym("m"), 0)),
        K.Def("a", K.program_id(1)),
    ]
    o, lane, a, n = K.sym("o"), K.sym("lane"), K.sym("a"), K.sym("L")
    inv = [
        [z.read(f"i{i}_{j}", "Inv", (i * d + j) * n + lane) for j in range(d)]
        for i in range(d)
    ]
    ea = [z.read(f"ea{j}", "E", (j * K.sym("W") + a) * n + lane) for j in range(d)]
    q = [z.read(f"q{j}", "P", lane * d * (d + 2) + j * (d + 2) + d) for j in range(d)]
    base = o * k * k * w * w + (a // w) * k * w * w + (a % w) * w
    for b in range(width):
        eb = [
            z.read(f"e{b}_{j}", "E", (j * K.sym("W") + b) * n + lane) for j in range(d)
        ]
        xb = [total(inv[i][j] * eb[j] for j in range(d)) for i in range(d)]
        z.put(
            "S", base + (b // w) * w * w + b % w, total(xb[j] * ea[j] for j in range(d))
        )
    xa = [total(inv[i][j] * ea[j] for j in range(d)) for i in range(d)]
    z.put("V", o * width + a, total(xa[j] * q[j] for j in range(d)))
    return z.finish()


def contract(d, wr, wc, form=Form(), sparse=False):
    """The Schur contraction, destination-major: a lane is one wr x wc block of the
    reduced system's lower triangle (this program's own), its members the items
    (eliminated lane, position of the row block, of the column block) that meet there.
    The block is subtracted there and, off the diagonal, at its transpose."""
    from .destination import PARAMS

    z = Gen(
        "gen_contract",
        dict(
            E="*f64",
            X="*f64",
            S="*f64",
            F="*f64",
            P="*f64",
            Grad="*f64",
            Ptr=form.table,
            Bound=form.table,
            Item=form.table,
            Dest=form.table,
            N="i32",
            W="i32",
            R="i32",
            G="i32",
        )
        | (PARAMS if sparse else {}),
        ("B",),
    )
    g, m, k = K.sym("g"), K.sym("m"), K.sym("k")
    dr, dc = K.sym("dr"), K.sym("dc")
    z.pre += [
        K.Def("g", K.program_id(0) * K.sym("B") + K.arange(0, K.sym("B"))),
        K.Def("m", g < K.sym("G")),
        K.Def("lo", K.load(K.sym("Ptr") + g, m, 0)),
        K.Def("cnt", K.load(K.sym("Ptr") + g + 1, m, 0) - K.sym("lo")),
        K.Def("kmax", K.load(K.sym("Bound") + K.program_id(0))),
        K.Def("dr", K.load(K.sym("Dest") + g * 2, m, 0)),
        K.Def("dc", K.load(K.sym("Dest") + g * 2 + 1, m, 0)),
        K.Def("mo", m & K.ne(dr, dc)),
    ]
    item, mk = K.sym("Item") + K.sym("it") * 3, K.sym("mk")
    members = [
        K.Def("mk", m & (k < K.sym("cnt"))),
        K.Def("it", K.sym("lo") + k),
        K.Def("lane", K.load(item, mk, 0)),
        K.Def("pa", K.load(item + 1, mk, 0)),
        K.Def("pb", K.load(item + 2, mk, 0)),
    ]
    lane, pa, pb = K.sym("lane"), K.sym("pa"), K.sym("pb")
    if form.pair_address == "block":
        pa, pb = pa * (d * wr), pb * (d * wc)
    a = [
        [
            z.read(
                f"a{j}_{i}",
                "E",
                pa + j * wr + i if form.packed else form.at(d, j, pa + i, lane),
                "mk",
                level=MEMBER,
            )
            for i in range(wr)
        ]
        for j in range(d)
    ]
    b = [
        [
            z.read(
                f"b{j}_{c}",
                "X" if form.pair_address == "block" else form.right,
                pb + j * wc + c if form.packed else form.at(d, j, pb + c, lane),
                "mk",
                level=MEMBER,
            )
            for c in range(wc)
        ]
        for j in range(d)
    ]
    s = {(i, c): z.acc(f"s{i}_{c}") for i in range(wr) for c in range(wc)}
    sums = {f"s{i}_{c}": total(a[j][i] * b[j][c] for j in range(d)) for i, c in s}
    g = []
    if form.gradient == "contract" and wr == wc:
        # A diagonal block's items are each lane's own block (its two positions one):
        # the gradient is the contraction's one more column, the lane's solved right
        # side.
        z.pre.append(K.Def("md", m & K.eq(dr, dc)))
        members.append(K.Def("mg", mk & K.eq(dr, dc)))
        if form.solve == "sqrt":
            rhs = [
                z.read(
                    f"y{j}",
                    "F",
                    lane * factor_rows(d) + pivot.rows(d) + j,
                    "mg",
                    level=MEMBER,
                )
                for j in range(d)
            ]
        else:
            rhs = [
                z.read(
                    f"q{j}",
                    "P",
                    lane * d * (d + 2) + j * (d + 2) + d,
                    "mg",
                    level=MEMBER,
                )
                for j in range(d)
            ]
        g = [z.acc(f"g{c}") for c in range(wc)]
        sums |= {f"g{c}": total(b[j][c] * rhs[j] for j in range(d)) for c in range(wc)}
    z.walk(members, sums)
    R = K.sym("R")
    for (i, c), v in s.items():
        address = (dr + i) * R + dc + c
        if sparse:
            from .destination import address as sparse_address

            address = sparse_address(K.sym("g"), i, wr + c, dr + i, dc + c, wr + wc, m)
        z.put(
            "S",
            address,
            -v,
            m & (dr + i >= dc + c) if form.lower or sparse else "m",
            atomic=True,
        )
        if not form.lower and not sparse:
            z.put("S", (dc + c) * R + dr + i, -v, "mo", atomic=True)
    for c, v in enumerate(g):
        z.put("Grad", dc + c, -v, "md", atomic=True)
    return z.finish()
