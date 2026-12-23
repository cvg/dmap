# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The row-form stage in a generated fold (`plan.local` is its reference): a pass over
ONE observation's rows (r, J, W), after the loss and before the normal products
(`kernels.observation`). It takes the rows with the local columns last and gives rows of
the same kind without them, so every product after it is the one the route already has.
It sees no layout, no pivot width and no products mode: a local row is the observation's
own row index of the input (`ix`), the retained columns are a number of them. An
owner's back-substitution recomputes the rows: it runs the pass again and writes nothing
(`back`), whatever its step (a contracted one reads the reduced rows, a tangent one's
J dx is one more column of the pass).

    Stage       a factor's locals: their trace inputs and components, each scalar's
                stage and place in it, a record row's width, whether the factor's
                unreduced direct block is an output
    stage(node, k, env) -> Stage, or None where factor `k` reads no stage
    reduce(z, r, J, W, cols, d, st, reduced, pad, back) -> (r', J'): the pass and its
                outputs
    record_at(o, w, width, q, j)   where a record holds an entry: the one layout of
                the tape, which the pass writes and the stage's Backsub reads
    recover(free, nt, width, nc, d, later, col) -> the stage's Backsub kernel over one
                factor's records (`plan.local.recover`'s)
    make(setup, node, a), bind(work, node, a), arguments(node, a, f, bufs), take(...)
                the buffers, the launch's bindings and arguments

Each output is a port of the plan (`plan.nodes`, "A row-form stage"), bound by the
launch, so a later reader (a backward, a problem axis) reads it by name:
    records     per local scalar [inv | g | D | its cross row], zero-padded: the
                locally reduced blocks. The inverse is the status: 0 held, -1 a free
                scalar whose damped diagonal is not positive and finite (a device
                select: its rows stay as they are)
    gradients, references
                the local rows' unreduced gradient, the phase's first diagonal
    raws        a factor's direct block from its unreduced rows
    raw         the pivot rows' unreduced [diagonal | gradient]: what each pass took
                (`PRaw`, atomic), to which the pivot kernel adds the reduced blocks
                and from which it damps the pivot (`elimination.pivot_kernel`)
    the assembly's diagonal and raw gradient: the reduced system's plus what each pass
                took from the retained columns (`Lift`), summed as the system sums
                them (a column two inputs share coalesces), at each column's key:
                the lane's (`Col`), or the class tile's (`LCol`, the fold's own
                `DCol` before a class-local sum renames it)
The damping is the loop number's (`Mu`, read on the device), the phase's first outer
a device flag (`LTake`): the pass reads nothing on the host.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce as fold
from operator import add, mul

from dsolve import expr as ex
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.plan.trace import traced
from dsolve.ir import types
from dsolve.solver import lm

HOST, FOLD, PIVOT = ("host",), ("linearize",), ("inverse",)
REFERENCES = "f64"  # (the type the references are kept in: `make`, `reduce`)


@dataclass(frozen=True)
class Stage:
    wrt: tuple  # ((input, components), ...): the local columns, last in J
    scalars: tuple  # ((stage, place in it, input, component), ...), in order
    sizes: dict  # stage: (its free count, its field's tangent, landmark)
    width: int
    solver: object
    raws: bool


def stage(node, k, env):
    """Factor `k`'s locals in the order `plan.local.Fold` takes them, or None."""
    if not node.stages:
        return None
    t, stages = traced(node.factors[k]), node.stages
    at = {x.at.field: i for i, x in enumerate(t.ins)}
    mine = [(s, at[x.field]) for s, x in enumerate(stages) if x.field in at]
    if not mine:
        return None
    direct = node.direct[k]
    n = 0 if direct is None else direct.block[0]
    free = [(s, i, stages[s].free) for s, i in mine]
    scalars = tuple((s, q, i, c) for s, i, cs in free for q, c in enumerate(cs))
    sizes = {
        s: (len(cs), types.tangent(stages[s].field.type), stages[s].field in env.damped)
        for s, _, cs in free
    }
    width = 3 + n + types.tangent(node.eliminate.type) + len(scalars) - 1
    wrt = tuple((i, cs) for _, i, cs in free)
    return Stage(wrt, scalars, sizes, width, env.solver, node.raws[k] is not None)


def reduce(z, r, J, W, cols, d, st, reduced, pad=None, back=False, **of):
    """(r', J' over the retained columns) of one observation, the locals eliminated in
    order as `plan.local.reduce` does, its outputs written (module docstring). `back`:
    the owner's mode. Under "jvp" the rows' J dx (`z.tangent`) is one more column of the
    pass: by linearity it leaves it as J' dx, the reduced columns' own. `of`: the fold's
    `folded` columns (a packed tile holds the columns it keeps) and `owned` (an owner
    fold with proved reads: its lanes are the eliminated rows, `lane`)."""
    nc = sum(len(cs) for _, cs in cols)
    keep, o, tr = nc + d, K.sym("o"), st.solver
    # (a row broadcast to the lanes: a class read's is one a program and member)
    lanes = 0 * o
    params = {p: "*f64" for p in ("LMu", "LTake", "PRaw", "Lift", "RawD")}
    for s in st.sizes:
        params |= {f"{p}{s}": "*f64" for p in ("LRec", "LGrad")}
        params[f"LRef{s}"] = "*" + REFERENCES
        params[f"LMask{s}"] = "*i1"
    params |= {"LCol": "*i64"} if pad else {}
    z.kb.vocab += [(p, None, None) for p in params]
    z.kb.param_types.update(params)
    z.float_reads |= {p for p, t in params.items() if t.startswith("*f")}

    def gram(a, b):  # (the normal products' own: the same nodes)
        return fold(add, ((W * x) * y for x, y in zip(a, b)))

    mu = z.read("lmu", "LMu", K.const(0), None)
    take = ex.gt(z.read("ltake", "LTake", K.const(0), None), 0.5)
    ops = lm.DampingOps(ex.sqrt, ex.maximum, ex.minimum)
    put = (lambda *a, **k: None) if back else z.put  # (`back`: no output)
    cols0, r0 = [list(c) for c in zip(*J)], list(r)
    J, held, D = [list(c) for c in cols0], [], []
    J += [list(z.tangent)] if back == "jvp" else []  # (after the locals)
    for t, (s, q, i, c) in enumerate(st.scalars):
        x, (w, nt, landmark), row = J[keep + t], st.sizes[s], K.sym(f"ix{i}") + lanes
        h0 = gram(x, x)
        first = ex.where(take, h0, z.read(f"lref{t}", f"LRef{s}", row * w + q))
        if not back:
            first = z.kept(f"LRef{s}", row * w + q, first, REFERENCES)
        put(f"LGrad{s}", row * nt + c, gram(x, r0))
        held.append(z.read(f"lheld{t}", f"LMask{s}", row * nt + c))
        scale = lm.jacobi_scale(first, ops) if tr.jacobi_scaling else 1.0
        lo, hi = lm.diagonal_bounds(scale, tr.min_lm_diagonal, tr.max_lm_diagonal)
        damp = lm.damping(h0, lo, hi, mu, ops)
        if landmark and tr.landmark_damping:
            damp = damp + tr.landmark_damping * h0
        D.append(ex.where(held[t], 0.0, damp))
        # (a select of a constant column is a weak fp32, a product of two fp32: in the
        # arithmetic the pass's reads take)
        cast = z.precision.arithmetic
        J[keep + t] = [ex.cast(ex.where(held[t], 0.0, v), cast) for v in x]
    for t, (s, q, _, _) in enumerate(st.scalars):
        x, rest = J[keep + t], [*range(keep), *range(keep + t + 1, len(J))]
        h, g, hs = gram(x, x), gram(x, r), [gram(x, J[j]) for j in rest]
        den = ex.where(held[t], 1.0, h + D[t])
        free = ex.lt(ex.where(held[t], 1.0, 0.0), 0.5)  # (no negation op: a test)
        use = ex.land(free, ex.land(ex.gt(den, 0.0), ex.finite(den)))
        inv = ex.where(use, 1.0 / den, ex.where(held[t], 0.0, -1.0))
        c = ex.where(use, inv / (1.0 + ex.sqrt(ex.maximum(D[t] * inv, 0.0))), 0.0)
        for j, v in enumerate([inv, g, D[t], *hs]):
            put(f"LRec{s}", record_at(o, st.sizes[s][0], st.width, q, j), v)
        for j, hc in zip(rest, hs):
            J[j] = [ex.where(use, a - b * (c * hc), a) for a, b in zip(J[j], x)]
        r = [ex.where(use, a - b * (c * g), a) for a, b in zip(r, x)]

    def unreduced(i, j, at):  # (the unreduced rows' product, j == at: the gradient)
        return gram(cols0[i], r0 if j == at else cols0[j])

    def took(i, j):  # (what the pass took of the retained block)
        return unreduced(i, j, keep) - gram(J[i], r if j == keep else J[j])

    if back == "jvp":
        z.tangent = J.pop()
    if back:
        return r, [list(v) for v in zip(*J[:keep])]
    for i in range(nc if st.raws else 0):  # (the unreduced direct block, at its row)
        for j in range(nc + 1):
            z.put("RawD", o * nc * (nc + 1) + i * (nc + 1) + j, unreduced(i, j, nc))

    # (an owned fold's lane table is the host's: `tables.host`)
    lane = K.load(K.sym("Lane") + o, K.sym("m"), 0)
    z.pre.append(K.Def("slane", K.sym("lane") if of["owned"] else lane))
    for i in range(d):
        for j, v in enumerate((took(nc + i, nc + i), took(nc + i, keep))):
            z.put("PRaw", K.sym("slane") * 2 * d + 2 * i + j, v, atomic=True)
    roles = [x for x, cs in cols for _ in cs]
    # (unreachable: a stage's fold is the stored route's or a padded class tile's)
    assert reduced or pad, "a stage's fold without its columns' keys"
    tile = K.sym("LCol") + K.sym("cls") * (pad or 0)
    # (a class tile's key: one, broadcast to its lanes. A folded column's is the
    # column it is folded into: a packed tile holds only those)
    at = dict(of["folded"])
    key = [K.load(tile + (at[i] if i in at else i)) + lanes for i in range(nc)]
    key = [K.sym(f"c{i}") for i in range(nc)] if reduced else key
    for i, ci in enumerate(key):  # (coalesced as the system's sums)
        m = K.sym("m") & (ci >= 0)  # (a class tile's pad: no column)
        z.put("Lift", ci * 2 + 1, took(i, keep), m, atomic=True)
        for j in range(nc):
            if i == j or roles[i] != roles[j]:
                same = m & K.eq(ci, key[j]) if i != j else m
                z.put("Lift", ci * 2, took(i, j), same, atomic=True)
    return r, [list(v) for v in zip(*J[:keep])]


def record_at(o, w, width, q, j):
    """Entry `j` of observation `o`'s record row of its local scalar `q`, in a stage's
    record of `w` scalars a row `width` wide (the tape, `plan.nodes`): the fold writes
    it (`reduce`), the stage's Backsub reads it (`recover`)."""
    return o * (w * width) + q * width + j


def recover(free, nt, width, nc, d, later, col="*i64"):
    """A stage's Backsub over one factor's records (`plan.local.recover`), a lane an
    observation: its scalars' steps ds = -inv (g + h . what was solved after it), the
    last first, from the reduced step at the factor's `nc` columns (`Col`), the pivot's
    step at its row and the later stages' at theirs (`later`: (their free components,
    tangent) each). Its field's row is written whole (`Out` at `ORow`, 0 at a component
    the stage does not free), [its share of the model | its failed scalars] at `Sums`
    (two rows of N)."""
    from .kernels import Gen  # (the kernels' module reads this one's `reduce`)

    params = dict(Rec="*f64", DX="*f64", Col=col, PS="*f64", PRow="*i64")
    params |= dict(Out="*f64", ORow="*i64", Sums="*f64", N="i32")
    for j in range(len(later)):
        params |= {f"LS{j}": "*f64", f"LRow{j}": "*i64"}
    z = Gen("gen_stage_backsub", params, ("B",))
    z.lanes()
    o, m = K.sym("o"), K.sym("m")
    rows = [("prow", "PRow"), ("orow", "ORow")]
    rows += [(f"lrow{j}", f"LRow{j}") for j in range(len(later))]
    z.pre += [K.Def(name, K.load(K.sym(t) + o, m, 0)) for name, t in rows]
    z.pre += [
        K.Def(f"c{i}", K.load(K.sym("Col") + o * nc + i, m, 0)) for i in range(nc)
    ]
    step = [z.read(f"dx{i}", "DX", K.sym(f"c{i}")) for i in range(nc)]
    step += [z.read(f"ps{c}", "PS", K.sym("prow") * d + c) for c in range(d)]
    after = [
        z.read(f"ls{j}_{c}", f"LS{j}", K.sym(f"lrow{j}") * n + c)
        for j, (comps, n) in enumerate(later)
        for c in comps
    ]
    w = len(free)
    ds, share, bad = [None] * w, [], []
    for q in reversed(range(w)):
        tail = [*step, *ds[q + 1 :], *after]
        inv, g, D, *h = (
            z.read(f"rec{q}_{j}", "Rec", record_at(o, w, width, q, j))
            for j in range(3 + len(tail))
        )
        use = ex.gt(inv, 0.0)
        ds[q] = ex.where(use, -inv * (g + fold(add, map(mul, h, tail))), 0.0)
        share.append(ex.where(use, g * inv * g + D * (ds[q] * ds[q]), 0.0))
        bad.append(ex.where(ex.lt(inv, 0.0), 1.0, 0.0))
    for c in range(nt):
        v = ds[free.index(c)] if c in free else z.g.const(0.0)
        z.put("Out", K.sym("orow") * nt + c, v)
    z.put("Sums", o, fold(add, share))
    z.put("Sums", K.sym("N") + o, fold(add, bad))
    return z.finish()


def make(setup, node, a) -> None:
    """The stage's buffers on an elimination's `a`, each bound port its spec's shape."""
    specs = setup.buffers.specs

    def port(name, b, readers, writers=FOLD, dtype="float64"):
        shape, life = specs[b].shape, specs[b].lifetime
        return setup.own(name, shape, readers, writers, dtype, life=life)

    a["praw"] = port("PRaw", node.raw, PIVOT + HOST, FOLD + PIVOT)
    a["lift"] = setup.own("Lift", (a["R"], 2), HOST, FOLD)
    a["take"] = setup.own("LTake", (1,), FOLD, HOST)
    a["clear"] += ["praw", "lift"]
    pairs = zip(node.references, node.gradients, strict=True)
    a["stage"] = [
        (
            port(f"LRef{s}", ref, FOLD, "float" + REFERENCES[1:]),
            port(f"LGrad{s}", grad, HOST),
        )
        for s, (ref, grad) in enumerate(pairs)
    ]
    for x in a["factors"]:
        k = x["k"]
        x["records"] = {
            s: port(f"LRec{s}.{k}", out[k], HOST)
            for s, out in enumerate(node.records)
            if out[k] is not None
        }
        if node.raws[k] is not None:
            x["raws"] = port(f"RawD.{k}", node.raws[k], HOST)


def bind(work, node, a) -> None:
    work.bound(node.raw, a["praw"])
    for s, (ref, grad) in enumerate(a["stage"]):
        work.bound(node.references[s], ref)
        work.bound(node.gradients[s], grad)
    for x in a["factors"]:
        for s, rec in x["records"].items():
            work.bound(node.records[s][x["k"]], rec)
        if "raws" in x:
            work.bound(node.raws[x["k"]], x["raws"])


def take(a, first) -> None:
    """Pass the site's phase-entry fact to the fold."""
    a["take"].fill_(first)


def publish(node, a, bufs) -> None:
    """Publish completed rows so a fixed reader can copy them in its own dtype."""
    bufs[node.raw] = a["praw"]
    for s, (ref, grad) in enumerate(a["stage"]):
        bufs[node.references[s]], bufs[node.gradients[s]] = ref, grad
    for x in a["factors"]:
        for s, rec in x["records"].items():
            bufs[node.records[s][x["k"]]] = rec
        if "raws" in x:
            bufs[node.raws[x["k"]]] = x["raws"]


def arguments(node, a, f, bufs) -> dict:
    """Factor `f`'s fold arguments of the stage."""
    out = dict(LMu=a["mu"], LTake=a["take"], PRaw=a["praw"], Lift=a["lift"])
    out |= dict(RawD=f.get("raws"), LCol=f.get("dcol"))
    for s, (ref, grad) in enumerate(a["stage"]):
        out |= {f"LRef{s}": ref, f"LGrad{s}": grad}
        records = f["records"] if "records" in f else {}  # (a rebuilt walk's: none)
        out[f"LRec{s}"] = records.get(s)
        out[f"LMask{s}"] = bufs[node.stage_masks[s]]
    return out


__all__ = ["Stage", "arguments", "bind", "make", "reduce", "stage"]
__all__ += ["record_at", "recover", "take"]
