# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The stored forms' kernels: the direct blocks reduced by class, the stored Schur
products scattered, the reduced pair, the clamped diagonal, and the fp32 whitened
products of the stored rows (fp64 pivots and scales apart).

Each direct class owns its member reduction. Only its reduced (column, column)
and gradient destinations are shared. Schur classes likewise scatter their already
reduced blocks atomically. Raw gradient and direct diagonal never receive Schur.
The whitening reads a lane's stored rows (`E`) and its pivot with the gradient
column (`P`) in fp64, solves them against the pivot's lower factor and writes fp32
rows (`Bp`, `Qp`). The rows product reads those fp32 rows, casts each to fp64
before it multiplies and sums in fp64 into the pair's blocks (`S`) and its vector
(`V`), so only the storage rounds.
"""

from __future__ import annotations

from dsolve import expr as ex
from dsolve.compiler.kernel import ir as I
from dsolve.compiler.generator import pivot
from dsolve.solver.lm import SCALAR_REG

from .kernels import Gen


def direct_kernel(nc, members, layout="aos"):
    z = Gen(
        "ppiv_direct_reduce",
        dict(
            D="*f64",
            Members="*i64",
            Col="*i64",
            S="*f64",
            G="*f64",
            Raw="*f64",
            Diag="*f64",
            N="i32",
            Rows="i32",
        ),
        ("B",),
    )
    z.pre += [
        I.Def("a", I.program_id(0) // (nc + 1) + I.arange(0, 1)),
        I.Def("b", I.program_id(0) % (nc + 1) + I.arange(0, 1)),
        I.Def("l", I.arange(0, I.sym("B"))),
        I.Def(
            "obs",
            I.load(
                I.sym("Members") + I.program_id(1) * members + I.sym("l"),
                I.sym("l") < members,
                -1,
            ),
        ),
        I.Def("m", I.cols(I.sym("obs")) >= 0),
        I.Def("ca", I.load(I.sym("Col") + I.program_id(1) * nc + I.sym("a"))),
        I.Def(
            "cb",
            I.load(
                I.sym("Col") + I.program_id(1) * nc + I.sym("b"), I.sym("b") < nc, 0
            ),
        ),
    ]
    obs, entry = (
        I.cols(I.sym("obs")),
        I.rows(I.sym("a")) * (nc + 1) + I.rows(I.sym("b")),
    )
    v = z.read(
        "v",
        "D",
        entry * I.sym("Rows") + obs if layout == "soa" else obs * nc * (nc + 1) + entry,
    )
    z.body += [z.kb.let("v", v), z.kb.row_sum("summed", "v")]
    s, ca, cb, b = z.var("summed"), I.sym("ca"), I.sym("cb"), I.sym("b")
    z.put(
        "S",
        ca * I.sym("N") + cb,
        s,
        (b < nc) & (ca < I.sym("N")) & (cb < I.sym("N")),
        True,
    )
    for ptr in ("G", "Raw"):
        z.put(ptr, ca, s, I.eq(b, nc) & (ca < I.sym("N")), True)
    z.put("Diag", ca, s, (b < nc) & I.eq(ca, cb) & (ca < I.sym("N")), True)
    return z.finish()


def schur_kernel(w, k):
    z = Gen(
        "ppiv_schur_scatter",
        dict(H="*f64", V="*f64", Col="*i64", S="*f64", G="*f64", N="i32", Count="i32"),
        ("B",),
    )
    width = w * k
    z.pre += [
        I.Def("o", I.program_id(0) * I.sym("B") + I.arange(0, I.sym("B"))),
        I.Def("set", I.sym("o") // (width * (width + 1))),
        I.Def("a", (I.sym("o") // (width + 1)) % width),
        I.Def("b", I.sym("o") % (width + 1)),
        I.Def(
            "ca",
            I.load(
                I.sym("Col") + I.sym("set") * width + I.sym("a"),
                I.sym("set") < I.sym("Count"),
                0,
            ),
        ),
        I.Def(
            "cb",
            I.load(
                I.sym("Col") + I.sym("set") * width + I.sym("b"),
                (I.sym("set") < I.sym("Count")) & (I.sym("b") < width),
                0,
            ),
        ),
        I.Def("m", (I.sym("set") < I.sym("Count")) & (I.sym("ca") < I.sym("N"))),
    ]
    a, b, s = I.sym("a"), I.sym("b"), I.sym("set")
    offset = s * k * k * w * w + ((a // w) * k + b // w) * w * w + (a % w) * w + b % w
    h = z.read("h", "H", offset, I.sym("m") & (b < width) & (I.sym("cb") < I.sym("N")))
    v = z.read("v", "V", s * width + a)
    z.put(
        "S",
        I.sym("ca") * I.sym("N") + I.sym("cb"),
        -h,
        I.sym("m") & (b < width) & (I.sym("cb") < I.sym("N")),
        True,
    )
    z.put("G", I.sym("ca"), -v, I.sym("m") & I.eq(b, width), True)
    return z.finish()


def clamp_kernel():
    z = Gen("ppiv_direct_diagonal", dict(Diag="*f64", N="i32"), ("B",))
    z.lanes()
    z.put("Diag", I.sym("o"), ex.maximum(z.read("x", "Diag", I.sym("o")), 0.0))
    return z.finish()


def reduced_kernel(direct):
    """Map's already-reduced pair; each launch owns every destination entry."""
    z = Gen(
        "ppiv_reduced_pair",
        dict(H="*f64", V="*f64", S="*f64", G="*f64", Raw="*f64", Diag="*f64", N="i32"),
        ("B",),
    )
    z.pre += [
        I.Def("o", I.program_id(0) * I.sym("B") + I.arange(0, I.sym("B"))),
        I.Def("m", I.sym("o") < I.sym("N") * I.sym("N")),
        I.Def("v", I.sym("o") < I.sym("N")),
    ]
    o, sign = I.sym("o"), 1.0 if direct else -1.0
    z.put("S", o, z.read("s", "S", o) + sign * z.read("h", "H", o))
    v = z.read("vector", "V", o, "v")
    z.put("G", o, z.read("g", "G", o, "v") + sign * v, "v")
    if direct:
        z.put("Raw", o, z.read("raw", "Raw", o, "v") + v, "v")
        z.put(
            "Diag",
            o,
            z.read("diag", "Diag", o, "v")
            + z.read("hd", "H", o * (I.sym("N") + 1), "v"),
            "v",
        )
    return z.finish()


def whiten(d, width, lanes, storage="f64", arithmetic="f64"):
    z = Gen(
        "ppiv_whiten",
        dict(
            P="*f64",
            E="*f64",
            Members="*i64",
            Bp="*f32",
            Qp="*f32",
            N="i32",
            L="i32",
            W="i32",
        ),
        ("B",),
        storage=storage,
        arithmetic=arithmetic,
    )
    z.lanes()
    o, c = I.sym("o"), I.program_id(1)
    z.pre += [
        I.Def("lane", I.load(I.sym("Members") + o, I.sym("m"), -1)),
        I.Def("active", I.sym("m") & (I.sym("lane") >= 0)),
    ]
    p = [
        z.read(
            f"p{i}_{j}",
            "P",
            I.sym("lane") * d * (d + 2) + i * (d + 2) + j,
            "active",
            float(i == j),
        )
        + (SCALAR_REG if d == 1 else 0.0)
        for i in range(d)
        for j in range(i + 1)
    ]
    factor, _ = pivot.factor(p)
    rhs = []
    for j in range(d):
        e = z.read(
            f"e{j}",
            "E",
            (j * I.sym("W") + c) * I.sym("L") + I.sym("lane"),
            I.sym("active") & (c < width),
        )
        q = z.read(
            f"q{j}", "P", I.sym("lane") * d * (d + 2) + j * (d + 2) + d, "active"
        )
        z.pre.append(I.Def(f"vec{j}", I.eq(c, width)))
        rhs.append(ex.where(z.var(f"vec{j}"), q, e))
    for j, v in enumerate(pivot.solve_l(factor, rhs)):
        v = ex.where(z.var("active"), v, 0.0)
        z.put(
            "Bp",
            ((o // lanes) * width + c) * (d * lanes) + j * lanes + o % lanes,
            v,
            I.sym("m") & (c < width),
        )
        z.put(
            "Qp",
            (o // lanes) * (d * lanes) + j * lanes + o % lanes,
            v,
            I.sym("m") & I.eq(c, width),
        )
    return z.finish()


def rows_product(w, k, n):
    width = w * k
    z = Gen(
        "ppiv_rows32_products",
        dict(Bp="*f32", Qp="*f32", S="*f64", V="*f64"),
        ("B", "T"),
    )
    z.pre += [
        I.Def("p", I.program_id(0) * I.sym("T") + I.arange(0, I.sym("T"))),
        I.Def("a", I.sym("p") // (width + 1)),
        I.Def("b", I.sym("p") % (width + 1)),
        I.Def("r", I.arange(0, I.sym("B"))),
        I.Def("m", (I.rows(I.sym("a")) < width) & (I.cols(I.sym("r")) < n)),
        I.Def("vec", I.eq(I.rows(I.sym("b")), width)),
    ]
    a, b, r, s = (
        I.rows(I.sym("a")),
        I.rows(I.sym("b")),
        I.cols(I.sym("r")),
        I.program_id(1),
    )
    left = z.read("left", "Bp", (s * width + a) * n + r)
    right = z.read("right", "Bp", (s * width + b) * n + r, I.sym("m") & (b < width))
    q = z.read("q", "Qp", s * n + r)
    v = ex.cast(left, "f64") * ex.cast(ex.where(z.var("vec"), q, right), "f64")
    z.body += [z.kb.let("v", v), z.kb.row_sum("sum", "v")]
    a, b = I.sym("a"), I.sym("b")
    dest = s * k * k * w * w + ((a // w) * k + b // w) * w * w + (a % w) * w + b % w
    z.body += [
        z.kb.store_tile(I.sym("S") + dest, "sum", (a < width) & (b < width)),
        z.kb.store_tile(
            I.sym("V") + s * width + a, "sum", (a < width) & I.eq(b, width)
        ),
    ]
    z.outputs |= {"S", "V"}
    return z.finish()
