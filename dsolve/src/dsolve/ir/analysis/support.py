# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The read closure, the support lattice and the legality facts that read them.

`reads(factor, code)` is what a factor reads, transitively: the one closure every
analysis of a factor's reads consumes (support, elimination, keying, the column table),
{leaf: components}. A leaf is a read of a variable or a landmark in normal form from
the factor's space (`normal.leaves`: through every derived field, a path's maps and a
join's agreement); its components are the tangent components the residual can reach
through it:

- an input of a variable or a landmark: those its function's trace reaches
  (`residual.traced`, the one symbolic run of the function over its inputs by position);
- any other input the residual reads at all (a derived field's value, data a derived
  field computes): every component of each of its leaves, whatever the derived field's
  own declared tangent; an input the residual never reads: none;
- a weight term: every component of each of its leaves;
- in the alias kind `code` of a factor reading one derived field at two paths through
  their relative cut (`relative`, `facts.aliases`): the cut's live blocks in place of
  the two inputs' leaves (the identity's: none).

`operands(factor)` is the same leaves with the data's, unclaimed: what an evaluation of
the factor's function takes.

`support(pb, factor, phase, code, holds)` meets it with the holds per phase (`free`): a
component held in every row is no column (a per-row hold is input data and keeps the
pattern). The legality facts, `eliminable` and `keyed`, read it for every factor.

It is sound when no component claimed zero is nonzero on any data and no claimed
independence couples (the check: a
finite-difference Jacobian in every component of every declared variable and landmark).

`data_reads(factor)` is the data an evaluation of the factor reads, from the same trace
(its validity's reads too): what must be supplied as inputs.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from dsolve.errors import Refusal
from dsolve.expr import toposort
from dsolve.expr.memo import weak_memo
from dsolve.geometry.prims import relative_pose

from .. import types
from ..nodes import Data, Factor, Join, Landmark, Phase, Term, Var, refuse
from ..nodes import slot, where
from ..nodes import traced as trace
from .facts import aliases, level
from .holds import free, held
from .normal import leaves, read


def traced(factor) -> tuple:
    """The factor's trace as its first reader took it: (the rows and weight, an object
    whose `declared` lists each image extent the residual reads, ("image_size", the
    input's name, component))."""
    t = trace(factor)
    ins = zip(factor.inputs, t.reach)
    asked = [("image_size", a.name, k) for a, r in ins if r.extent for k in (0, 1)]
    return (*t.rows, t.weight), SimpleNamespace(declared=dict(enumerate(asked)))


def relative(factor, i: int, j: int) -> bool:
    """Whether every trace output (rows, weight and validity) reads inputs `i` and `j`
    only through
    their relative pose inverse(j) i (`geometry.prims.relative_pose`, built where the
    function builds it: hash-consing finds its nodes)."""
    t = trace(factor)
    p, q = t.ins[i].value, t.ins[j].value
    R, s = relative_pose(p, q)
    through = {p[0].g.lift(e) for e in [*R[0], *R[1], *R[2], *s]}
    seen = set(toposort((*t.rows, t.weight, t.valid), skip=lambda e: e in through))
    return not seen & set(p + q)


def _full(reads) -> dict:
    """{leaf: every component} of the variables' and landmarks' among `reads`."""
    blocks = (Var, Landmark)
    return {
        x: frozenset(range(x.field.type.tangent))
        for x in reads
        if isinstance(x.field, blocks)
    }


def stepped(factor) -> frozenset:
    """The inputs of `factor`, by position, whose step its residual reads (`trace`):
    an input read only for its value is none."""
    return frozenset(i for i, r in enumerate(trace(factor).reach) if r.step)


def data_reads(factor) -> tuple:
    """((input position, leaf), ...): each data leaf an evaluation of `factor` reads
    (its residual rows, weight and validity, by its trace), once, with the first input
    reaching it (None: a weight term): the data of every input the trace reads (a
    datum, a derived field's data) and of every weight term."""
    ins = zip(factor.inputs, trace(factor).reach)
    ats = [(i, a) for i, (a, r) in enumerate(ins) if r.value or r.step]
    ats += [(None, w.at) for w in factor.weight if isinstance(w, Term)]
    out = {}
    for i, at in ats:
        for x in leaves(at):
            if isinstance(x.field, Data):
                out.setdefault(x, i)
    return tuple((i, x) for x, i in out.items())


@weak_memo(1024)
def _closure(factor) -> tuple:
    """(((input position or None for a weight term, paired, {leaf: components}), ...),
    the alias classes) of `factor`: each read once, the closure of its leaves."""
    out, pairs = [], aliases(None, factor, relative)
    paired = {id(x) for al in pairs for x in (al.a, al.b)}
    for i, (a, r) in enumerate(zip(factor.inputs, trace(factor).reach)):
        if isinstance(a.field, (Var, Landmark)):  # its step, as the trace reads it
            got = {read(a.field, a.path): r.step}
        elif r.value or r.step:  # read at all
            got = _full(leaves(a))
        else:
            got = {}
        out.append((i, id(a) in paired, got))
    terms = [w.at for w in factor.weight if isinstance(w, Term)]
    pairs = tuple(replace(al, factor=None) for al in pairs)  # reads needs only the cuts
    return tuple(out) + tuple((None, False, _full(leaves(at))) for at in terms), pairs


def reads(factor, code=None) -> dict:
    """{leaf: components} of `factor` (module docstring) in its alias kind `code` (None:
    any); a code is refused (not built) unless the factor has one alias class and the
    code is one of its kinds."""
    ins, pairs = _closure(factor)
    if code is not None and (len(pairs) != 1 or code not in pairs[0].kinds):
        refuse(
            "not_built",
            factor,
            f"the alias kind {code!r}",
            f"a kind is a code of one alias class's (it has {len(pairs)})",
            "pass a code `facts.classify` gives, or None",
        )
    got, out = [g for _, paired, g in ins if code is None or not paired], {}
    if code is not None:
        got.append(_full(pairs[0].live(code)))
    for g in got:
        for x, s in g.items():
            out[x] = out.get(x, frozenset()) | s
    return out


def operands(factor) -> tuple:
    """Every leaf `factor`'s inputs reach (`normal.leaves`: variables', landmarks' and
    data's), each once in first-reach order: what an evaluation of its function takes.
    Its variables and landmarks are the leaves `reads` claims at most."""
    return tuple(dict.fromkeys(x for a in factor.inputs for x in leaves(a)))


def support(pb, factor, phase=None, code=None, holds: bool = True) -> dict:
    """{block: components} of `factor`: its reads in the alias kind `code` (`reads`),
    met with the holds in `phase` (None: over the solve) unless `holds` is False."""
    out = reads(factor, code)
    if holds:
        out = {x: s & free(pb, x.field, phase) for x, s in out.items()}
    return out


def readers(pb, field) -> tuple:
    """Every resolved read of `field`, across factors and through every derived
    field: ((factor, its input's position (None: a weight term), the leaf), ...)."""
    return tuple(
        (f, i, x)
        for f in pb.of(Factor)
        for i, _, got in _closure(f)[0]
        for x in got
        if x.field is field
    )


def elimination(pb, eliminated=None) -> tuple:
    """The fields eliminated: `eliminated`, a schedule's; where it says none (None)
    every field of a type naming a landmark chart (`types.chart`). A schedule's word
    (`ownership.AUTO`) names the same fields: what it nests in them is read by one
    factor at its own input, so no derived field hides it (`ownership.nested`)."""
    if eliminated is not None and not isinstance(eliminated, str):
        return tuple(eliminated)
    kinds = ((f, slot(f)[0]) for f in pb.of(Var, Landmark))
    return tuple(f for f, t in kinds if types.chart(t) is not t)


def eliminable(pb, field, pivots, masked=False, eliminated=None) -> Refusal | None:
    """Why `field` cannot be eliminated beside `eliminated` (`elimination`; None
    returned: it can): it is a variable, its tangent has a pivot in the Eliminate
    generator (`pivots`, its widths), no factor reading it reads another eliminated
    row (a derived field's too) or reads it through two inputs, and nothing holds
    it (`held`: its own holds, the gauge's rows, or a phase's), unless the
    generator's pivot masks held rows (`masked`)."""
    out, why = {field, *elimination(pb, eliminated)}, None
    if not isinstance(field, (Var, Landmark)):
        why = f"a {type(field).__name__}", "a variable"
    elif field.type.tangent not in pivots:
        why = f"a tangent of {field.type.tangent}", f"pivots of width {pivots}"
    for f in pb.of(Factor):
        lms = [x.field for _, _, got in _closure(f)[0] for x in got]
        lms = [x for x in lms if x in out]
        if len(lms) > 1 and any(x is field for x in lms):
            why = (
                f"{where(f)} reads landmarks {len(lms)} times",
                "each observation reads one landmark row through one input",
            )
    hold, phased = held(pb, field), (h for p in pb.of(Phase) for h in p.holds)
    if hold.always or hold.rows or any(h.field is field for h in phased):
        why = why if masked else ("a hold", "a landmark is eliminated, never held")
    if why is None:
        return None
    change = "declare it a variable, or drop what the reason names"
    return Refusal("landmark", where(field), why[0], why[1], change)


def keyed(pb, factor, eliminated=None, factors=None) -> bool:
    """Whether the observations of `factor`, over a join, split by its key (False:
    refused): every factor whose reads reach its landmarks (the fields eliminated,
    `elimination`; a variable: any other) is over a join of `j.b` by the same key
    (`factor` itself, another on its rows or on a join of its own), reading them at
    that join's `b` row and every variable at a level within its `a`, or a factor over
    `j.b` reading them at its own row and every variable at the key's level (none), so
    the landmarks of one key touch one block set (the key's). `factors`: the factors
    read (None: those `pb` declares; a cut's: its rewrites, whose reads may sit at
    another level than the reads they replace). `factor` is one of them: another's (a
    cut's rewrite asked against `pb`'s own) is a caller's error, raised."""
    j, out = factor.space, elimination(pb, eliminated)
    fs = pb.of(Factor) if factors is None else tuple(factors)
    if not any(f is factor for f in fs):
        why = "ask of the factors it is one of (a cut's rewrites: `factors`)"
        raise ValueError(
            f"keyed: {where(factor)} is not a factor of the problem as asked: {why}"
        )
    if not isinstance(j, Join):
        return False
    key = j.on[0][1]
    lm = {x.field for x in reads(factor) if x.field in out}
    for f in fs:
        got = reads(f)
        if f is not factor and not any(x.field in lm for x in got):
            continue
        h = None if f.space is j.b else f.space  # (`j.b` may be a join itself)
        if h is not None and not isinstance(h, Join):
            return False
        if h not in (None, j):
            if h.b is not j.b or len(h.on) != 1 or h.on[0][1] != key:
                return False
        top, own = (set(), ()) if h is None else ({h.a}, (h.right,))
        for x in got:
            if x.field in out and x.path.maps != own:
                return False
            if x.field not in out and not level(x, h or j) <= top:
                return False
    return True
