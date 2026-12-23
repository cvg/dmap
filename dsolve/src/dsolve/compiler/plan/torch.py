# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The plan's nodes on torch, fp64: one function per node kind, each reading and
writing the buffers its node names (`NODE_EVALUATORS`: node kind -> evaluate(node,
bufs, env)).
They are the plan's meaning: what an implementation of a node must compute.
`searched` is no node's: the rule that turns a phase's line search on.

A buffer's rows: a `Rows` buffer one block per observation, a `Pivots` one per
eliminated row, a `Reduced` one over the reduced columns (a field's rows in order, a
row's free components together), a `Blocks` one each block set's square of blocks, its
`Layout`'s classes in order.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections import ChainMap
from collections.abc import MutableMapping
from types import SimpleNamespace

import numpy as np
import torch
from torch.autograd import forward_ad

from ...errors import Refusal, Refused
from ...expr import evaluate, replace as swap, strip_implicit
from ...expr.memo import weak_memo
from ...factors import TrivialLoss
from ...factors.loss import LossValues, recorded
from ...ir import types
from ...ir.inputs import read_rows, side
from ...ir.nodes import Factor, Phase, TableSchema, slot, where
from ...ir.analysis import classify
from ...ir.residual import jacobian
from ...solver import lm as LM
from ...solver import trust_region as TR
from ...solver.linear import Chol32IR, backward_error, policy_type
from ..reduced import damping
from dsolve.compiler.registry import Implementation, register
from . import local
from .buffers import FROZEN, touched
from .extent import Env
from .cut import Boundary
from .schedule import FactorKind, System
from .nodes import (
    Assemble,
    Backsub,
    Damp,
    Evaluate,
    Factorize,
    Linearize,
    Map,
    Products,
    Pushforward,
    Reduced,
    Refresh,
    Retract,
    Sample,
    Scalar,
    Solve,
    Stop,
)
from .trace import traced

F64, I64 = torch.float64, torch.int64


def _derivatives(n) -> tuple:
    """((a derivative buffer of a step's node `finite_linearization` reads, or a tuple
    of them, its held mask or None), ...): a row-form stage's gradient under its rows'
    holds, as Stop reads it; an Assemble's reduced vectors (raw gradient, gradient,
    diagonal) as one tuple under their columns' holds (`_held_columns`)."""
    if isinstance(n, Assemble):
        return (((n.raw, n.gradient, n.diagonal), COLUMNS),)
    if isinstance(n, Stop):  # (an eliminated field: under a stage its unreduced rows)
        raws = n.raws or (None,) * len(n.pivots)
        held = n.masks[len(n.masks) - len(n.stages) :]
        return (
            *zip(n.gradients, held),
            *((p if r is None else r, None) for r, p in zip(raws, n.pivots)),
        )
    return ()


COLUMNS = "columns"  # (`_derivatives`: held where its reduced columns are)


def _held_masks(nodes) -> dict:
    """{a retained field: its held mask buffer (rows, tangent)} of a step's nodes, as
    Factorize and Stop read them."""
    out = {}
    for n in nodes:
        if isinstance(n, Factorize):
            out.update((f, m) for m, (f, _) in zip(n.mask, n.damped.port.columns))
        elif isinstance(n, Stop):
            kept = n.values[: len(n.masks) - len(n.stages)]
            out.update((b.port.field, m) for b, m in zip(kept, n.masks))
    return out


def _components(m: torch.Tensor, comps: tuple) -> torch.Tensor:
    """m[:, comps] by slices (a view where they are consecutive): no index tensor, so
    no host copy inside a CUDA graph capture."""
    if comps == tuple(range(comps[0], comps[0] + len(comps))):
        return m[:, comps[0] : comps[0] + len(comps)]
    return torch.cat([m[:, c : c + 1] for c in comps], 1)


def _held_columns(b, held: dict, bufs) -> torch.Tensor | None:
    """The reduced vector `b`'s held entries (its port's columns in order, a field's
    rows by its free components, as Factorize gathers them), None where a field's mask
    is not among the step's nodes."""
    cols = getattr(b.port, "columns", None)
    if not cols or any(f not in held for f, _ in cols):
        return None
    parts = [_components(bufs[held[f]], tuple(c)).reshape(-1) for f, c in cols]
    return torch.cat(parts) if len(parts) > 1 else parts[0]


def finite_linearization(nodes, bufs):
    """`TR.Step.finite` of a step's nodes (a region's Rate.STEP ones) at their buffers,
    before any projection onto the bounds (which can hide a non-finite gradient from
    Stop's g_max): max |v| (0-dim, finite where they are) over each Assemble's raw
    gradient, reduced gradient and diagonal at their free columns, and the row-form
    stages' gradients at their free rows and eliminated fields' pivot rows Stop reads;
    None where the nodes read no derivative. A held component's derivative is not read
    (the step does not move it). Every tensor it makes is made on the device from the
    buffers (an outer a CUDA graph records)."""
    parts, held = [], None
    for b, m in (d for n in nodes for d in _derivatives(n)):
        if m is COLUMNS:
            held = _held_masks(nodes) if held is None else held
            first, *rest = b
            h, v = _held_columns(first, held, bufs), bufs[first]
            same = [r for r in rest if _alike(bufs[r], v) and r.port == first.port]
            if same:  # (one stack, one fill and one reduction over the alike ones)
                v = torch.stack([v, *(bufs[r] for r in same)])
            if h is not None and h.shape == bufs[first].shape:
                v = v.masked_fill(h, 0.0)
            parts += _norms([v, *(bufs[r] for r in rest if r not in same)])
            continue
        v = bufs[b]
        if m is not None:  # (a held row's: 0, no host sync)
            h = bufs[m]
            v = v.masked_fill(h.reshape(h.shape + (1,) * (v.dim() - h.dim())), 0.0)
        parts += _norms([v])
    return functools.reduce(torch.maximum, parts) if parts else None


def _alike(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether a and b stack (one shape and dtype)."""
    return a.shape == b.shape and a.dtype == b.dtype


def _norms(vs: list) -> list:
    """[max |v|, ...] of the nonempty `vs` (an inf norm has no identity)."""
    return [torch.linalg.vector_norm(v, math.inf) for v in vs if v.numel()]


def to_torch(value, at: str) -> torch.Tensor:
    """`value`, admitted host rows (`at` names them), as the CPU tensor an upload
    takes: torch's own reading of the array (`torch.from_numpy`: no copy), else, where
    torch refuses it, its reading of one native C-ordered copy. A tensor passes as it
    is. Torch refusing the copy too (a dtype torch has none for) is the refusal by
    name. No test of the array's layout here: torch, which consumes it, decides. A
    read-only array is read as it is (the plan writes no input), its warning
    silenced. The plan site stages in its structure every input its fill uploads
    (`interpret.inputs`), so a refusal comes before any release, and the fill uploads
    what was staged."""
    if torch.is_tensor(value):
        return value
    a = np.asarray(value)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The given NumPy array is not writable")
        try:
            return torch.from_numpy(a)
        except (TypeError, ValueError):  # (a layout or a dtype torch takes no view of)
            copy = np.array(a, dtype=a.dtype.newbyteorder("="), order="C")
        try:
            return torch.from_numpy(copy)
        except (TypeError, ValueError):
            why = "torch has no dtype for it"
            change = "supply a dtype torch has (float64 its rows' own)"
            got = f"{a.dtype}{a.shape}"
            raise Refused([Refusal("data", at, got, why, change)]) from None


#: the fp64-residual corrections of a solve by an fp32 factor
REFINE = 2
#: torch's dense factorization as the guard of an fp32 factor reads it (`Chol32IR`)
DENSE = SimpleNamespace(
    factor=lambda A, dtype: torch.linalg.cholesky_ex(A.to(dtype)),
    solve=lambda L, b: torch.cholesky_solve(b.to(L.dtype)[:, None], L)[:, 0],
    error=lambda A, x, b: backward_error(A, x, b, DENSE),
    takes=lambda A, x: False,  # (its A~ is `backward_error`'s n x n temporary)
    accepted=lambda A, x, b: torch.isfinite(x).all(),
    keeps_factor=False,
)


class ExecutionContext:
    """The checked inputs as the evaluators read them: their counts and layouts
    (`extent.Env`), a path's rows, a field's box and each factor's roots, made once;
    `solver`: the trust region's settings; `damped`: the fields its landmark damping
    names; `device`: where its tables and every tensor an evaluator makes lie;
    `menu`: a class's kernels (`compiled.Menu`, set by the plan site's `launch`),
    None where an implementation's kernels are its own; `cache`: the engine's compile
    cache (`CompileCache`, set by the plan site), None where none is handed."""

    def __init__(self, checked_inputs, solver, damped: tuple, device="cpu"):
        self.device = torch.device(device)
        env = Env(checked_inputs)
        self.checked_inputs, self.pb, self.size, self.layout = (
            checked_inputs,
            env.pb,
            env.size,
            env.layout,
        )
        self.solver, self.damped, self.memo = solver, damped, {}
        self.size_runs = None  # dry launches registered during plan admission
        self.menu = None
        self.proofs = []  # (the memos of its attempt, `proof_memo`: None once ended)
        self.frozen = {}  # (the arrays they froze and their facts, shared: `freeze`)
        self.logical_visits = set()
        self.phase_first = None
        self.committed_cost_live = True
        self.loss_args = {}
        self.bind_losses()

    def bind_losses(self, own=lambda f: f):
        losses = [own(f).loss for f in self.pb.of(Factor)]
        phases = [own(p) for p in self.pb.of(Phase)]
        self.losses = LossValues(losses, phases)

    def loss_phase(self, k):
        self.losses.enter(k)
        self.fill_losses(self.losses.feed)

    def fill_losses(self, feed):
        """Every loss scalar at `feed`'s value: the readers' (`losses.feed`, in place)
        and the launches' (`loss_args`)."""
        self.losses.feed.update(feed)
        for name, tensor in self.loss_args.items():
            tensor.fill_(self.losses.feed[name])

    def proof_memo(self) -> dict | None:
        """This attempt's memo of host proofs, sharing the inputs' joins and rows and
        what prepare froze (`buffers.freeze`) while it is open: None once it ended."""
        if self.proofs is not None:
            self.proofs.append(memo := self.checked_inputs.proof_memo())
            memo[FROZEN] = self.frozen
            return memo

    def prepared(self) -> None:
        """Every launch prepared: the proofs verified, released and ended (`ended`)."""
        self.checked_inputs.release_proofs()  # (a change refused: `launch` discards)
        self.ended()

    def ended(self) -> None:
        """End the attempt: its memos emptied, read as None (`shared`), rows dropped."""
        for memo in self.proofs or ():
            memo.clear()
            memo.open = False
        self.proofs = None
        self.frozen.clear()
        self.checked_inputs.drop_proofs()

    def first_outer(self, node):
        """The prepared site's flag, or the first visit to a logical phase node.
        interpret.run has one context per solve. A closing entry reuses the
        preceding phase's nodes (lower.transition).
        """
        if self.phase_first is not None:
            return self.phase_first
        first = node not in self.logical_visits
        self.logical_visits.add(node)
        return first

    def release(self) -> None:
        """Free the execution context's per-plan memo of device tables."""
        self.loss_args.clear()
        self.memo.clear()

    def once(self, key, make):
        if key not in self.memo:
            self.memo[key] = make()
        return self.memo[key]

    def rows(self, path) -> torch.Tensor:
        """The rows of `path` on the plan's device, from `checked_inputs.resolve`, the
        path's one traversal, and memoized for the plan. On a CPU plan NumPy composes
        the rows and torch views the resulting array, so a launch allocates no tensor
        for them (`test_mapped_choices`). On a device plan each map's table moves to
        the device on the first read and torch composes them there, keeping only the
        composed rows."""

        def read(table):  # (a table as given, read by torch)
            at = to_torch(read_rows(table), f"{path}")
            return at.to(device=self.device, dtype=I64)

        def identity(n):
            return torch.arange(n, device=self.device, dtype=I64)

        def make():
            if self.device.type == "cpu":
                return read(self.checked_inputs.resolve(path)).contiguous()
            return self.checked_inputs.resolve(path, read, identity).contiguous()

        return self.once(path, make)

    def box(self, field) -> tuple | None:
        def make():  # a side with no finite entry: None
            if field.bounds is None:
                return None
            sides = (side(self.pb, field, *s) for s in (("lower", -1), ("upper", 1)))
            at = f"{where(field)} bounds"
            sides = (
                to_torch(read_rows(v), at).to(device=self.device, dtype=F64)
                for v in sides
            )
            return tuple(
                v.contiguous() if bool(v.isfinite().any()) else None for v in sides
            )

        return self.once(("box", field), make)

    def spans(self, port) -> dict:
        """{field: (its first column, its free components)} of a reduced buffer, and
        under None its number of columns."""

        def make():
            out, n = {}, 0
            for f, comps in port.columns:
                out[f], n = (n, comps), n + self.size(f.space) * len(comps)
            return out | {None: n}

        return self.once(("spans", port.columns), make)

    def columns(self, port, reduced) -> torch.Tensor:
        """(observations, columns): the reduced column of each column of a `Rows`
        buffer."""
        t, spans, out = traced(port.factor), self.spans(reduced), []
        for i, comps in port.cols:
            first, free = spans[t.ins[i].at.field]
            local = torch.tensor(
                [free.index(c) for c in comps], dtype=I64, device=self.device
            )
            out.append(first + self.rows(t.ins[i].at.path)[:, None] * len(free) + local)
        return torch.cat(out, 1)


def _col(v, n: int, device) -> torch.Tensor:
    """A column of `n` rows of `v`, a tensor or a number: bool, else fp64. The one
    constructor of a constant: a number never passes through torch's default dtype."""
    kind = torch.bool if isinstance(v, bool) else F64
    v = v if torch.is_tensor(v) else torch.tensor(v, dtype=kind, device=device)
    return torch.broadcast_to(v if v.dtype == torch.bool else v.to(F64), (n,))


def _stack(cols: list, n: int, device) -> torch.Tensor:
    return torch.stack([_col(c, n, device) for c in cols], 1)


def _loss(f, env=None):
    loss = TrivialLoss() if f.loss is None else f.loss
    trace = recorded(loss)
    return trace.bound(env.losses.feed) if env is not None and trace.scalars else trace


def _feed(t, gathers, read):
    feed = {}
    for x, g in zip(t.ins, gathers):
        if isinstance(grid := slot(x.at.field)[1], TableSchema):
            feed.update((s.val, n) for s, n in zip(x.value[1:], grid.extents))
            feed[x.value[0].val] = read(g, table=True)
            continue
        rows = read(g)
        feed.update((s.val, rows[:, k]) for k, s in enumerate(x.value))
        feed.update((s.val, rows.new_zeros(())) for s in x.step or ())
    return feed


COLUMN_BATCH = 65536


def _columns(env, t, gathers, bufs, roots, n, kept=(), at=None):
    """Evaluate a computed read in bounded batches over the original physical ports."""
    limit = COLUMN_BATCH
    batches = []
    for start in range(0, max(n, 1), limit):
        count = min(n - start, limit)
        selected = np.arange(start, start + count) if t.results else None
        if selected is not None and at is not None:
            selected = at[start : start + count].cpu().numpy()

        def rows(g, table=False):
            idx = (
                env.rows(g.path)
                if selected is None
                else torch.as_tensor(
                    env.checked_inputs.take(g.path, selected),
                    dtype=I64,
                    device=env.device,
                )
            )
            if selected is None:
                part = slice(start, start + count)
                idx = idx[part if at is None else at[part]]
            if table:
                return bufs[g.buffer].flatten(1), idx
            return bufs[g.buffer][idx].to(F64)

        feed = _feed(t, gathers, rows)
        for g, nodes, h in kept:
            value = rows(g)
            feed.update((h + str(k), value[:, k]) for k in range(len(nodes)))
        batches.append([_col(v, count, env.device) for v in evaluate(roots, feed)])
    return batches[0] if len(batches) == 1 else [torch.cat(v) for v in zip(*batches)]


def refresh(node: Refresh, bufs: dict, env: ExecutionContext) -> None:
    p, n = node.out.buffer.port, env.size(node.out.path.start)
    if isinstance(p, Boundary):
        return _boundary(node, bufs, env)
    roots = env.once(p, lambda: strip_implicit(list(p.nodes)))
    cols = _columns(env, traced(p.factor), node.gathers, bufs, roots, n)
    out = torch.zeros(env.size(p.space), len(cols), dtype=F64, device=env.device)
    out[env.rows(node.out.path)] = _stack(cols, n, env.device)
    bufs[node.out.buffer] = out


def _boundary(node, bufs, env):
    p = node.out.buffer.port
    n, width = env.size(p.field.space), p.width
    out = torch.zeros(n, *p.block, dtype=F64, device=env.device)
    values = [bufs[g.buffer][env.rows(g.path)] for g in node.gathers]
    offsets, k = [], 0
    for a in p.sources:
        offsets.append(k)
        k += types.tangent(slot(a.field)[0])
    codes = None if p.alias is None else classify(env.checked_inputs, p.alias)[1]
    for code, param, positions, _ in p.variants:
        at = (
            torch.arange(n, device=env.device)
            if code is None
            else torch.tensor(
                (codes == code).nonzero()[0], dtype=I64, device=env.device
            )
        )
        feed = {
            name: values[positions[int(key)]][at, c]
            for name, (key, _, c) in param.inputs.items()
        }
        roots = list(param.values) + [
            v for rows in param.maps.values() for row in rows for v in row
        ]
        got = _stack(
            evaluate(env.once((p, code), lambda: strip_implicit(roots)), feed),
            len(at),
            env.device,
        )
        out[at, : p.storage] = got[:, : p.storage]
        K, start = out[:, p.storage :].reshape(n, width, k), p.storage
        for key, rows in param.maps.items():
            src = positions[int(key)]
            cols = len(rows[0])
            K[at, :, offsets[src] : offsets[src] + cols] = got[
                :, start : start + width * cols
            ].reshape(-1, width, cols)
            start += width * cols
    bufs[node.out.buffer] = out


def _evaluated(env, f, wrt: tuple, gathers: tuple, bufs, stored=(), at=None) -> tuple:
    """A factor's trace at its gathered rows (`at`: those of its rows, in order): (the
    residual rows as evaluated, valid, the weight (its terms' product), the trace's
    outputs, the row count). Its `stored` nodes are read, not computed."""
    t = traced(f)
    n = env.size(f.space) if at is None else len(at)
    kept = [(g, g.buffer.port.nodes, f"h{i}.") for i, g in enumerate(stored)]

    def roots():
        jac = ((c, jacobian(t, i)) for i, c in wrt)
        jac = [row[k] for c, rows in jac for row in rows for k in c]
        g = t.valid.g
        loads = {
            e.id: g.input(h + str(k)) for _, ns, h in kept for k, e in enumerate(ns)
        }
        weights = [t.ins[i].value[0] for i, _, _ in t.terms]
        return strip_implicit(swap([*t.rows, t.valid, t.weight, *jac], loads)) + weights

    out = _columns(
        env, t, gathers, bufs, env.once((f, wrt, stored), roots), n, kept, at
    )
    k = len(t.rows)
    r, valid, w = torch.stack(out[:k], 1), out[k].bool(), out[k + 1]
    for term, (_, coeff, power) in zip(out[len(out) - len(t.terms) :], t.terms):
        w = w * coeff * term**power
    return r, valid, w, out, n


def _terms(env, f, wrt: tuple, gathers: tuple, fixed, bufs, stored=()) -> tuple:
    """A factor at its gathered rows: (the residual rows, d rows / d the step of each
    input of `wrt` ((input, components), ...), the observations that count, their
    weight, the loss at them, each one's cost: none where every block the observation
    reads is held, `fixed`). Its `stored` nodes are read, not computed."""
    r, valid, w, out, n = _evaluated(env, f, wrt, gathers, bufs, stored)
    k = r.shape[1]
    jac, at = [], k + 2
    for _, c in wrt:
        jac.append(torch.stack(out[at : at + k * len(c)], 1).reshape(n, k, len(c)))
        at += k * len(c)
    r, active, w, rho, term = _loss(f, env).weighted_rows(r, valid, w)
    jac = [torch.where(active[:, None, None], j, 0.0) for j in jac]
    if fixed is not None:
        held = torch.ones(n, dtype=torch.bool, device=env.device)
        for g in fixed:
            held &= bufs[g.buffer][env.rows(g.path)].all(1)
        term = torch.where(held, 0.0, term)
    return r, jac, active, w, rho, term


def _weighted(loss, r, jac: list, active, w, rho, device) -> tuple:
    """A factor's rows as the normal equations weight them: (r, jac, W, the IRLS weight
    weight rho' where active). W is the IRLS weight (rule "irls"), or, for a curved loss
    under rule "corrector", 1 where active, with Ceres' Corrector applied to r and J."""
    n = len(r)
    W = irls = torch.where(active, w * _col(rho[1], n, device), 0.0)
    if loss.rule == "corrector" and loss.curved and jac:
        cols = [torch.cat([j[:, i] for j in jac], 1) for i in range(r.shape[1])]
        cols = [list(c.unbind(1)) for c in cols]
        rr, jj = loss.correct(list(r.unbind(1)), cols, active, w)
        r, W = _stack(rr, n, device), active.to(F64)
        jj = torch.stack([_stack(row, n, device) for row in jj], 1)
        jac = list(jj.split([j.shape[2] for j in jac], 2))
    return r, jac, W, irls


def _blocks(cols: int, pivot: bool, r, jac: list, W) -> tuple:
    """A factor's blocks from its rows (`jac`: its `cols` retained inputs', then
    its pivot's where `pivot`): (its direct block [J'WJ | J'Wr], its pivot's the
    same, the retained Jacobian, the pivot's weighted one), None where it has none."""
    Wr, direct, own, J, WJl = W[:, None] * r, None, None, None, None
    if cols:
        J = torch.cat(jac[:cols], 2)
        WJ = W[:, None, None] * J
        b = torch.einsum("crt,cr->ct", J, Wr)[:, :, None]
        direct = torch.cat([torch.einsum("crt,cru->ctu", WJ, J), b], 2)
    if pivot:
        WJl = W[:, None, None] * jac[-1]
        b = torch.einsum("crd,cr->cd", jac[-1], Wr)[:, :, None]
        own = torch.cat([torch.einsum("crd,cre->cde", WJl, jac[-1]), b], 2)
    return direct, own, J, WJl


def against(node: Linearize, k: int) -> tuple:
    """`_described(node, k)`, made once a node: the weak memo keeps it as the node."""
    return _against(node)[k]


@weak_memo(256)
def _against(node: Linearize) -> tuple:
    return tuple(_described(node, k) for k in range(len(node.factors)))


def _described(node: Linearize, k: int) -> tuple:
    """What `node` differentiates its factor `k` against, as `linearize` runs it: (wrt
    ((input, its columns), ...), `mine`, `staged` ((stage, input), ...), the reads
    ((wrt entry, a field it belongs to, along a map, None or (the path to its rows, the
    K column)), ...): a derived map's at its image, its sources' (`Map`))."""
    t, e, direct = traced(node.factors[k]), node.eliminate, node.direct[k]
    wrt = () if direct is None else direct.port.cols
    mine = [i for i, x in enumerate(t.ins) if x.at.field is e]
    wrt += tuple((i, tuple(range(types.tangent(e.type)))) for i in mine)
    staged = local.Fold.inputs(node, t) if node.stages else ()  # (the last)
    wrt += tuple((i, node.stages[s].free) for s, i in staged)
    reads = []
    for a, (i, _) in enumerate(wrt):
        x, p, at = t.ins[i], node.gathers[k][i].buffer.port, 0
        for s in p.sources if isinstance(p, Boundary) else (x.at,):
            via = None if s is x.at else (s.path, at)
            reads.append((a, s.field, bool(x.at.path.maps or s.path.maps), via))
            at += 0 if via is None else types.tangent(slot(s.field)[0])
    return wrt, mine, staged, tuple(reads)


def linearize(node: Linearize, bufs: dict, env: ExecutionContext) -> None:
    e, total = node.eliminate, 0.0
    d = 0 if e is None else types.tangent(e.type)
    own = torch.zeros(
        0 if e is None else env.size(e.space), d, d + 1, dtype=F64, device=env.device
    )
    take = e is not None and env.first_outer(node)
    fold = local.Fold(node, bufs, env, take) if node.stages else None
    raw = torch.zeros_like(own) if fold else None  # (the pivot's unreduced blocks)
    for k, f in enumerate(node.factors):
        t, direct, loss = traced(f), node.direct[k], _loss(f, env)
        wrt, mine, staged, _ = against(node, k)
        fixed = node.fixed[k]
        read = (node.gathers[k], fixed, bufs, node.stored[k])
        r, jac, active, w, rho, term = _terms(env, f, wrt, *read)
        total = total + float(term.sum())
        r, jac, W, _ = _weighted(loss, r, jac, active, w, rho, env.device)
        cols, first = 0 if direct is None else len(direct.port.cols), None
        if staged:  # the rows without their local columns, after the loss
            first = _blocks(cols, bool(mine), r, jac[: len(jac) - len(staged)], W)
            r, jac = fold.reduce(k, t, r, jac, W, bufs)
        block, pivot, J, WJl = _blocks(cols, bool(mine), r, jac, W)
        if direct is not None:
            bufs[direct] = block
        if mine:
            at = env.rows(t.ins[mine[0]].at.path)
            own.index_add_(0, at, pivot)
            if node.rows[k] is not None:
                bufs[node.rows[k]] = torch.einsum("crd,crt->cdt", WJl, J)
        if fold and mine:  # the blocks an unstaged plan has of these rows
            first = first or (block, pivot)
            raw.index_add_(0, at, first[1])
            if node.raws[k] is not None:
                bufs[node.raws[k]] = first[0]
    if e is not None:
        diag, mu = own[:, :, :d].diagonal(dim1=1, dim2=2), bufs[node.damping]
        if fold:  # damped as unreduced: an unstaged plan's diagonal of its rows
            diag = raw[:, :, :d].diagonal(dim1=1, dim2=2)
            fold.close(bufs)
            bufs[node.raw] = torch.stack([diag, raw[:, :, d]], 2)
        if take:
            bufs[node.scale] = diag.clone()
        D = damping(diag, bufs[node.scale], mu, env.solver, landmark=e in env.damped)
        damped = own[:, :, :d] + torch.diag_embed(D)
        bufs[node.pivots] = torch.cat([damped, own[:, :, d:], D[:, :, None]], 2)
    bufs[node.cost] += 0.5 * total


def merit(node: Evaluate, bufs: dict, env: ExecutionContext) -> None:
    total = 0.0
    for k, f in enumerate(node.factors):
        read = (node.gathers[k], node.fixed[k], bufs, node.stored[k])
        total += float(_terms(env, f, (), *read)[-1].sum())
    bufs[node.merit] += 0.5 * total


def rows(env, f, gathers: tuple, bufs, at=None) -> dict:
    """The row query of the factor `f` at its gathered rows (`at`: those of its rows,
    in order; None: every row), the plan's meaning of `Prepared.residuals`: {"r": the
    rows as evaluated, "valid", "weight": its terms' product (not clamped), "rho1":
    rho' where valid with a positive weight else 0, "cost": the merit's half term of
    the row (`_terms`', its invalid charge included)}, fp64."""
    r, valid, w, _, _ = _evaluated(env, f, (), gathers, bufs, at=at)
    return _loss(f, env).weighted_rows(r, valid, w, projection=True)


#: the landmark charts the statistics are defined on: (d alpha / d tangent)^2 of a row
LOG_DEPTH = {"InvDepth": lambda a: a * a, "LogInvDepth": torch.ones_like}
#: the statistics (`solution.STATISTICS`): the rows, in this order, of a landmark's sums
#: ((6, N) fp64, which every implementation that linearizes a factor of it adds its own
#: into, `Implementation.statistics`)
STATISTICS = (
    "log_depth_information",
    "data_log_depth_information",
    "irls_weighted_ssr",
    "irls_weight_sum",
    "weight_sum",
    "count",
)


def statistics(launch, node: Linearize, landmarks):
    """`Implementation.statistics` of the torch Linearize: `node`'s factors by the
    functions its linearization runs (`_terms`, `_weighted`, `_blocks`) over its own
    gathers and stored rows, whole. Per factor and landmark of `landmarks` it moves,
    into the landmark's sums at each row it reads (`STATISTICS`' order): its undamped
    block J'WJ as `linearize` makes it, zero at a `held` row ({landmark: (N,) bool});
    and where it observes the landmark (`against`), over the observations active
    there (valid, weight > 0): weight |J|^2 (zero at a held row), weight rho' s, weight
    rho', the weight and the count. An observation that reads one landmark row twice
    (two maps, or a direct read beside a mapped one) counts once, its J the sum of the
    two reads' before it is squared. In the landmark's tangent (the site scales the two
    curvatures to log depth). A factor's are added in its call, which alone holds what
    it makes: a query's peak is one factor's in this Linearize's outer and the outputs,
    and one more copy of the landmark's Jacobian where a factor reads it twice."""

    def run(sums, bufs, env, held):
        def factor_sums(k, f):
            t, loss, (cols, _, _, of) = traced(f), _loss(f, env), against(node, k)
            for lm in dict.fromkeys(x for _, x, _, _ in of if x in landmarks):
                mine = [(a, via) for a, x, _, via in of if x is lm]
                observes = any(m for _, x, m, _ in of if x is lm)
                wrt = tuple(cols[a] for a, _ in mine)
                read = (node.gathers[k], None, bufs, node.stored[k])
                r, jac, active, w, rho, _ = _terms(env, f, wrt, *read)
                cr, cj, W, irls = _weighted(loss, r, jac, active, w, rho, env.device)
                at = [env.rows(t.ins[i].at.path) for i, _ in wrt]
                for a, (_, via) in enumerate(mine):  # (a map's at its image: by its K)
                    if via is not None:
                        b, c, o = node.gathers[k][wrt[a][0]].buffer, wrt[a][1], via[1]
                        K = bufs[b][at[a], b.port.storage :]
                        K = K.unflatten(1, (b.port.width, -1))[:, list(c), o : o + 1]
                        cj, jac, at[a] = [*cj], [*jac], env.rows(via[0])[at[a]]
                        cj[a], jac[a] = cj[a] @ K, jac[a] @ K
                for a, rows in enumerate(at):
                    # (`one`: the observations whose first read of the row this is)
                    same = [x == rows for x in at] if len(at) > 1 else None
                    one = ~functools.reduce(torch.logical_or, same[:a]) if a else None
                    free = ~held[lm][rows] if lm in held else None
                    free = one if free is None else free if one is None else free & one

                    def add(j, v, mask, rows=rows):
                        v = v if mask is None else torch.where(mask, v, 0.0)
                        sums[lm][j].index_add_(0, rows, v)

                    J, raw = (cj[a], jac[a]) if same is None else (None, None)
                    J = _summed(same, cj) if J is None else J
                    add(0, _blocks(0, True, cr, [J], W)[1][:, 0, 0], free)
                    if not observes:
                        continue
                    del J
                    raw = _summed(same, jac) if raw is None else raw
                    weight = torch.where(active, w, 0.0)
                    add(1, weight * raw[:, :, 0].square().sum(1), free)
                    add(2, irls * r.square().sum(1), one)
                    add(3, irls, one)
                    add(4, weight, one)
                    add(5, active.to(F64), one)

        for k, f in enumerate(node.factors):
            factor_sums(k, f)

    return run


def _summed(same: list, jac: list) -> torch.Tensor:
    """The columns of `jac` (a read's each) summed where `same` (bool (n,) each)."""
    return sum(torch.where(s[:, None, None], j, 0.0) for s, j in zip(same, jac))


def _inverse(P: torch.Tensor) -> tuple:
    """(the damped pivots' inverses, whether every one factored): a failed factor's is
    0. A scalar pivot adds `solver.lm.SCALAR_REG` in the products, model and
    back-substitution. The safeguard belongs to eliminating a scalar field: a
    retained one is an ordinary reduced column, its damping alone."""
    if P.shape[1] == 1:
        return 1.0 / (P + LM.SCALAR_REG), True
    L, info = torch.linalg.cholesky_ex(P)
    if bool((info != 0).any()):
        return torch.zeros_like(P), False
    return torch.cholesky_inverse(L), True


def _via(port, e):
    """The path of `port`'s factor to the row of the eliminated field `e` it reads."""
    return next(x.at.path for x in traced(port.factor).ins if x.at.field is e)


def products(node: Products, bufs: dict, env: ExecutionContext) -> None:
    blocks, vector = node.out
    batch, w, e = blocks.port.batch, blocks.block[0], node.pivots.port.field
    lay, piv = env.layout(batch), bufs[node.pivots]
    d, most = piv.shape[1], lay.block.shape[1]
    inv, ok = _inverse(piv[:, :, :d])
    bufs[node.solved] &= ok
    slots = {(s.at, s.via): s for s in batch.slots}
    E, k = (
        piv.new_zeros(len(piv), d, most * w),
        torch.arange(d, device=env.device)[None, :],
    )
    for b in node.rows:
        t, via, at = traced(b.port.factor), _via(b.port, e), 0
        rows = env.rows(via)[:, None]
        for i, comps in b.port.cols:
            s = slots[t.ins[i].at, via]
            first = (
                torch.tensor(lay.place(s), dtype=I64, device=env.device)[:, None] * w
            )
            for c in comps:
                to = (rows, k, first + s.comps.index(c))
                E.index_put_(to, bufs[b][:, :, at], accumulate=True)
                at += 1
    X, sets, n = (
        inv @ E,
        env.rows(batch.key),  # (a join's key: its table as given, read by torch)
        len(lay.block),
    )
    S = E.new_zeros(n, most * w, most * w)
    S.index_add_(0, sets, torch.einsum("ldi,ldj->lij", E, X))
    v = E.new_zeros(n, most * w)
    v.index_add_(0, sets, torch.einsum("ldi,ld->li", X, piv[:, :, d]))
    out, vec = [E.new_zeros(0, w, w)], [E.new_zeros(0, w)]
    for c in lay.classes:
        kk, at = c.blocks, torch.tensor(c.sets, dtype=I64, device=env.device)
        B = S[at, : kk * w, : kk * w].reshape(-1, kk, w, kk, w).permute(0, 1, 3, 2, 4)
        out.append(B.reshape(-1, w, w))
        vec.append(v[at, : kk * w].reshape(-1, w))
    bufs[blocks], bufs[vector] = torch.cat(out), torch.cat(vec)


def _collect(port, direct, products, bufs, env, subtract=False):
    spans = env.spans(port)
    n = spans[None]
    S, g = (
        torch.zeros(n + 1, n + 1, dtype=F64, device=env.device),
        torch.zeros(n + 1, dtype=F64, device=env.device),
    )
    for b in direct:
        if isinstance(b, tuple):
            S[:n, :n] += bufs[b[0]]
            g[:n] += bufs[b[1]]
            continue
        col, B = env.columns(b.port, port), bufs[b]
        S.index_put_((col[:, :, None], col[:, None, :]), B[:, :, :-1], accumulate=True)
        g.index_put_((col,), B[:, :, -1], accumulate=True)
    A, raw = S[:n, :n].clone(), g[:n].clone()
    if not subtract:
        S.zero_()
        g.zero_()
    sign = -1 if subtract else 1
    for blocks, vector in products:
        if isinstance(blocks.port, Reduced):
            S[:n, :n] += sign * bufs[blocks]
            g[:n] += sign * bufs[vector]
            continue
        lay, w, at, av = env.layout(blocks.port.batch), blocks.block[0], 0, 0
        first = torch.tensor(
            [spans[f][0] for f in lay.fields], dtype=I64, device=env.device
        )
        width = torch.tensor(
            [len(spans[f][1]) for f in lay.fields], dtype=I64, device=env.device
        )
        for c in lay.classes:
            k, sets = c.blocks, c.sets
            field, row = torch.tensor(
                lay.block[sets, :k], dtype=I64, device=env.device
            ).unbind(2)
            local, wide = torch.arange(w, device=env.device), width[field][:, :, None]
            col = first[field][:, :, None] + row[:, :, None] * wide + local
            # (a padded block of a class's set: no column)
            col = torch.where((local < wide) & (field >= 0)[:, :, None], col, n)
            B = bufs[blocks][at : at + len(sets) * k * k].reshape(-1, k, k, w, w)
            to = (col[:, :, None, :, None], col[:, None, :, None, :])
            S.index_put_(to, sign * B, accumulate=True)
            V = bufs[vector][av : av + len(sets) * k].reshape(-1, k, w)
            g.index_put_((col,), sign * V, accumulate=True)
            at, av = at + len(sets) * k * k, av + len(sets) * k
    return A, raw, S[:n, :n], g[:n]


def assemble(node: Assemble, bufs: dict, env: ExecutionContext) -> None:
    A, raw, S, g = _collect(
        node.system.port, node.direct, node.products, bufs, env, True
    )
    if node.raws:  # under a stage: the same sum, over the unreduced blocks
        swap = dict(node.raws)
        unreduced = [swap.get(b, b) for b in node.direct]
        A, raw = _collect(node.system.port, unreduced, (), bufs, env)[:2]
    bufs[node.diagonal], bufs[node.raw] = A.diagonal().clamp_min(0.0), raw
    bufs[node.system], bufs[node.gradient] = S.contiguous(), g  # (S is a padded view)


def _mapping(maps, before, after, bufs, env):
    old, new = env.spans(before), env.spans(after)
    K = torch.zeros(old[None], new[None], dtype=F64, device=env.device)
    for f, comps in before.columns:
        if f in new:
            start, free = new[f]
            rows = torch.arange(env.size(f.space), device=env.device)[:, None]
            local = torch.tensor(
                [free.index(c) for c in comps], dtype=I64, device=env.device
            )
            K[
                old[f][0]
                + rows * len(comps)
                + torch.arange(len(comps), device=env.device),
                start + rows * len(free) + local,
            ] = 1.0
    for b in maps:
        p, at = b.port, old[b.port.field][0]
        n = env.size(p.field.space)
        rows = (
            torch.arange(n, device=env.device)[:, None] * p.width
            + torch.arange(p.width, device=env.device)[None, :]
            + at
        )
        local, offset = bufs[b][:, p.storage :].reshape(n, p.width, -1), 0
        for a in p.sources:
            width = types.tangent(slot(a.field)[0])
            if a.field in new:
                start, comps = new[a.field]
                cols = (
                    start
                    + env.rows(a.path)[:, None] * len(comps)
                    + torch.arange(len(comps), device=env.device)[None, :]
                )
                K.index_put_(
                    (rows[:, :, None], cols[:, None, :]),
                    local[:, :, [offset + c for c in comps]],
                    accumulate=True,
                )
            offset += width
    return K


def map_blocks(node: Map, bufs: dict, env: ExecutionContext) -> None:
    before = Reduced(1, node.columns)
    K = _mapping(node.maps, before, node.out[0].port, bufs, env)
    A, a, G, v = _collect(before, node.direct, node.products, bufs, env)
    for b, value in zip(node.out, (K.T @ A @ K, K.T @ a, K.T @ G @ K, K.T @ v)):
        bufs[b] = value


def pushforward(node: Pushforward, bufs: dict, env: ExecutionContext) -> None:
    if node.step is None:
        bufs[node.out] = torch.zeros(
            env.spans(node.out.port)[None], dtype=F64, device=env.device
        )
        return
    K = _mapping(node.maps, node.out.port, node.step.port, bufs, env)
    bufs[node.out] = K @ bufs[node.step]


def damp(node: Damp, bufs: dict, env: ExecutionContext) -> None:
    diag, mu, (damped, added) = bufs[node.diagonal], bufs[node.damping], node.out
    if env.first_outer(node):
        bufs[node.scale] = diag.clone()
    scale, spans = bufs[node.scale], env.spans(node.system.port)
    D = torch.empty_like(diag)
    for f, comps in node.system.port.columns:
        at = slice(spans[f][0], spans[f][0] + env.size(f.space) * len(comps))
        D[at] = damping(diag[at], scale[at], mu, env.solver, landmark=f in env.damped)
    S = bufs[node.system] + torch.diag_embed(D)
    bufs[damped], bufs[added] = 0.5 * (S + S.T), D


def factorize(node: Factorize, bufs: dict, env: ExecutionContext) -> None:
    columns = zip(node.mask, node.damped.port.columns)
    free = [(~bufs[m][:, list(c)]).reshape(-1) for m, (_, c) in columns]
    free = torch.cat(free).nonzero().squeeze(1)
    S = bufs[node.damped][free][:, free]
    single = policy_type(node.kind).fp32_factor
    L, info = torch.linalg.cholesky_ex(S.float() if single else S)
    bufs[node.solved] &= single or not (free.numel() and int(info))  # (its guard's)
    bufs[node.out] = (L, S, free) + (info,) * single  # (an fp32 factor's status)


def solve(node: Solve, bufs: dict, env: ExecutionContext) -> None:
    (L, S, free, *info), g = bufs[node.factor], bufs[node.gradient]
    dx = torch.zeros_like(g)
    if bufs[node.solved] and free.numel():
        b = -g[free][:, None]
        x = torch.cholesky_solve(b.to(L.dtype), L).to(F64)
        for _ in range(REFINE if L.dtype != F64 else 0):
            x = x + torch.cholesky_solve((b - S @ x).to(L.dtype), L).to(F64)
        if L.dtype != F64:  # the guard, and its fp64 re-solve where it trips
            P, ok = Chol32IR, torch.tensor(True, dtype=torch.bool)
            out = SimpleNamespace(x=x[:, 0], valid=ok, failed=~ok)
            # ((L, S, free) from a factorizer that checked its own: status 0)
            info = info or [0]
            if bool(P.tripped(DENSE, S, out.x, b[:, 0], *info)[1]):
                P.fp64_retry(DENSE, S, b[:, 0], out)  # (in place: x's own storage)
            bufs[node.solved] &= bool(ok)
        dx[free] = x[:, 0]
    bufs[node.step] = dx
    bufs[node.decrease] += 0.5 * float((bufs[node.added] * dx * dx - g * dx).sum())


def backsub(node: Backsub, bufs: dict, env: ExecutionContext) -> None:
    if node.stages:
        return local.backsub(node, bufs, env)
    piv, e = bufs[node.pivots], node.pivots.port.field
    d = piv.shape[1]
    P, q, D = piv[:, :, :d], piv[:, :, d], piv[:, :, d + 1]
    rhs = q.clone()
    for b in node.rows:
        dx = bufs[node.step][env.columns(b.port, node.step.port)]
        rhs.index_add_(
            0, env.rows(_via(b.port, e)), (bufs[b] @ dx[:, :, None])[:, :, 0]
        )
    inv, ok = _inverse(P)
    bufs[node.solved] &= ok
    dl = -(inv @ rhs[:, :, None])[:, :, 0] * float(bufs[node.solved])
    bufs[node.out] = dl
    model = torch.einsum("ld,lde,le->", q, inv, q) + (D * dl * dl).sum()
    bufs[node.decrease] += 0.5 * float(model)


def _project(x: torch.Tensor, box: tuple | None) -> torch.Tensor:
    lo, hi = box or (None, None)
    x = x if lo is None else torch.maximum(x, lo)
    return x if hi is None else torch.minimum(x, hi)


def _spread(env: ExecutionContext, b, f, x: torch.Tensor, bufs: dict) -> torch.Tensor:
    """The reduced vector `b` over the rows `x` of `f`, (rows, tangent): its free
    components' entries, zero at the others."""
    first, comps = env.spans(b.port)[f]
    n, k = len(x), len(comps)
    rows = bufs[b][first : first + n * k].reshape(n, k)
    out = x.new_zeros(n, types.View(f.type).tangent)
    return out.index_copy_(1, torch.tensor(comps, dtype=I64, device=env.device), rows)


def stop(node: Stop, bufs: dict, env: ExecutionContext) -> None:
    under = [(node.masks, node.out)]
    under += [(node.before, node.closing)] * (node.closing is not None)
    retained = len(node.masks) - len(node.stages)
    for i, b in enumerate(node.values):
        f, x = b.port.field, bufs[b]
        vt, n, box = types.View(f.type), len(x), env.box(f)
        if i < retained:  # the raw gradient, zero at a held component
            g = _spread(env, node.raw, f, x, bufs)
        elif i < len(node.masks):  # a row-form stage: its rows' own
            g = bufs[node.gradients[i - retained]]
        else:  # eliminated: its pivots' gradient column, every component free
            j = i - len(node.masks)
            raw = node.raws[j] if node.raws else None  # (under a stage: unreduced)
            g = bufs[node.pivots[j] if raw is None else raw]
            g = g[:, :, vt.tangent if raw is None else 1]
        project = box and (
            lambda y: list(_project(_stack(y, n, env.device), box).unbind(1))
        )
        cols = list(x.unbind(1))
        inc = _stack(
            vt.stopping_increment(cols, list(g.unbind(1)), project), n, env.device
        )
        for masks, out in under:
            free = inc[~bufs[masks[i]]] if i < len(masks) else inc
            if free.numel():
                bufs[out] = TR.nan_max(bufs[out], float(free.abs().max()), TR.HOST)


def _step(env, f, x, step, mask, staged, bufs) -> tuple:
    """(the step of each row `x` of `f`, its moving rows), as a Retract names them
    (`step`, `mask`, `stages`)."""
    if mask is None:  # an eliminated field: its rows' own steps, every one free
        return bufs[step], slice(None)
    if staged:  # a row-form stage: its rows' own steps, some held
        return bufs[step], (~bufs[mask]).any(1)
    return _spread(env, step, f, x, bufs), (~bufs[mask]).any(1)


def retract(node: Retract, bufs: dict, env: ExecutionContext) -> None:
    f, x = node.field, bufs[node.values]
    vt, n, box = types.View(f.type), len(x), env.box(f)
    d, moving = _step(env, f, x, node.step, node.mask, node.stages, bufs)
    moved = _project(
        _stack(vt.retract(list(x.unbind(1)), list(d.unbind(1))), n, env.device), box
    )
    x_sq, step_sq = node.norms
    bufs[x_sq] += float((x[moving] ** 2).sum())
    bufs[step_sq] += float(((moved - x)[:, list(vt.step_components)] ** 2).sum())
    bufs[node.out] = moved


def _moves(node, bufs, env):
    """(a moved field, its committed rows, its step a row), ... in the node's order."""
    staged = {s.field for s in node.stages}
    for f, values, step, mask in zip(node.fields, node.values, node.steps, node.masks):
        x = bufs[values]
        yield f, x, _step(env, f, x, step, mask, f in staged, bufs)[0]


def sample(node: Sample, bufs: dict, env: ExecutionContext) -> None:
    """A line search's trial point. Each moved field's trial rows P(x + alpha d): its
    committed rows retracted by `alpha` times its step and projected on its box, as
    its Retract does at 1. Then the merit there and its derivative along the steps:
    ONE function of eps gives both, the merit with each trial row at the step eps d
    (d the whole step, unprojected: Ceres' LineSearchFunction), its value at 0 and
    its tangent there by forward differentiation. So the slope holds whatever of the
    merit a moved input reaches: the rows, the weight, the loss. Last the trial
    step's squared norm and the steps' largest entry."""
    alpha, moves, step_sq, most = bufs[node.alpha], [], 0.0, 0.0
    for (f, x, d), out in zip(_moves(node, bufs, env), node.trial):
        vt, n = types.View(f.type), len(x)
        at = vt.retract(list(x.unbind(1)), list((alpha * d).unbind(1)))
        moved = _project(_stack(at, n, env.device), env.box(f))
        bufs[out] = moved
        moves.append((vt, out, moved, d))
        step_sq += float(((moved - x)[:, list(vt.step_components)] ** 2).sum())
        most = max(most, float(d.abs().max())) if d.numel() else most
    one = torch.ones((), dtype=F64, device=env.device)
    # (a caller's inference mode would switch the differentiation off)
    with torch.inference_mode(False), forward_ad.dual_level():
        eps, along = forward_ad.make_dual(torch.zeros_like(one), one), {}
        for vt, out, moved, d in moves:
            at = vt.perturb(list(moved.unbind(1)), list((eps * d).unbind(1)))
            along[out] = _stack(at, len(moved), env.device)
        reads, total = ChainMap(along, bufs), 0.0 * eps
        for k, f in enumerate(node.factors):
            terms = _terms(env, f, (), node.gathers[k], node.fixed[k], reads)
            total = total + terms[-1].sum()
        merit, slope = (float(v) for v in forward_ad.unpack_dual(0.5 * total))
    for b, v in zip(node.sampled, (merit, slope, step_sq, most)):
        bufs[b] = v


def searched(node: Sample, bufs, env) -> bool:
    """Ceres' rule at a phase's entry, which turns its line search on: a row a factor
    reads has a finite bound and a component the phase frees."""
    reads = {}
    for g in (g for gs in node.gathers for g in gs):
        reads.setdefault(g.buffer, []).append(g.path)
    for f, values, out, mask in zip(node.fields, node.values, node.trial, node.masks):
        box, x = env.box(f), bufs[values]
        sides = [s for s in box or () if s is not None]
        if not sides or out not in reads:
            continue
        sides = [torch.broadcast_to(s.isfinite(), x.shape) for s in sides]
        rows = torch.stack(sides).any(0).any(1)
        rows = rows if mask is None else rows & (~bufs[mask]).any(1)
        if any(bool(rows[env.rows(path)].any()) for path in reads[out]):
            return True
    return False


NODE_EVALUATORS = {
    Refresh: refresh,
    Linearize: linearize,
    Products: products,
    Map: map_blocks,
    Pushforward: pushforward,
    Assemble: assemble,
    Stop: stop,
    Damp: damp,
    Factorize: factorize,
    Solve: solve,
    Backsub: backsub,
    Retract: retract,
    Evaluate: merit,
    Sample: sample,
}


def _run(evaluate):
    """`evaluate` as an implementation builds it: run(bufs, env) of its one node."""
    return lambda nodes, plan: functools.partial(evaluate, *nodes)


class Numbers(MutableMapping):
    """The plan site's buffers (`buffers.Buffers`) as an evaluator reads them: the
    loop's numbers, held there as 0-d device tensors, read as Python numbers (`solved`
    a bool) and written back, as `interpret.run` holds them. `ops`: the operations on
    what it hands (`trust_region.Ops`), `TR.HOST` that law. The torch ones are the
    device law (`launch.device_scalars`): a loop number is handed as its tensor and
    nothing is read on the host, `x += t` adds into it in place (`Buffers.put` keeps
    it), and `number` keeps a device value where the host law reads it."""

    def __init__(self, bufs, loop, ops=TR.HOST):
        self.bufs, self.loop, self.ops = bufs, loop, ops
        self.device = ops is not TR.HOST

    def __getitem__(self, b):
        x = self.bufs[b]
        if self.device or not isinstance(b.port, Scalar) or not torch.is_tensor(x):
            return x
        return bool(x) if b is self.loop.solved else float(x)

    def number(self, t):
        """`t`, a device value of one element, as the law holds a loop number: read
        on the host, else a 0-d fp64 tensor of the device."""
        return t.to(F64).reshape(()) if self.device else float(t)

    def __setitem__(self, b, value):
        self.bufs.put(b, value)

    def __delitem__(self, b):
        raise TypeError(f"{b.port}: an evaluator deletes no buffer")

    def __iter__(self):
        return iter(self.bufs)

    def __len__(self):
        return len(self.bufs)


class _Launch:
    """A torch evaluator as the plan site launches it (`buffers.Launch`): eager, its
    work read back to the host (never capturable), no workspace of its own, every
    buffer as the registry specs it."""

    capturable, workspace, private, reads_host = False, 0, frozenset(), True

    def __init__(self, evaluate, node, loop):
        self.evaluate, self.node, self.loop = evaluate, node, loop
        self.reads, self.writes = map(frozenset, touched(node))

    def __call__(self, bufs, env) -> None:
        self.evaluate(self.node, Numbers(bufs, self.loop), env)

    def release(self) -> None:
        """Nothing to drop: an evaluator holds no state of its own."""


def _launch(evaluate):
    """`evaluate` as the plan site prepares it (`Implementation.prepare`)."""

    def prepare(nodes, *, plan, env, buffers, cache):
        (node,) = nodes
        return _Launch(evaluate, node, plan.graph.loop)

    return prepare


#: the schedule options off their defaults a torch run honours (`Implementation
#: .honours`): the lowering's, the cover's and the driver's, a dense factor and system;
#: its shared sums run in a fixed order on the host, the hardware's on a GPU (`ordered`)
HONOURS = (
    ("Schedule.eliminate", None),
    ("Schedule.replays", None),
    ("Schedule.derived", None),
    ("Execution.factor", (FactorKind.CHOL64, FactorKind.CHOL32IR)),
    ("Execution.ordered", None),
    ("Execution.unfused", None),
    ("Execution.capture", ("eager",)),
    ("Execution.deterministic", None),
    ("Storage.batch", None),
    ("Storage.reduced", (System.DENSE,)),
)


for (
    _kind,
    _evaluate,
) in NODE_EVALUATORS.items():  # each tried last: after every generator's
    register(
        Implementation(
            "torch",
            (_kind,),
            _run(_evaluate),
            prepare=_launch(_evaluate),
            allocated=lambda nodes: (),  # no private allocations
            ordered=lambda arch: None if arch in (None, "cpu") else False,
            honours=HONOURS,
            stages=True,
            statistics=statistics if _kind is Linearize else None,
            about="CPU reference (PyTorch, double precision)",
        ),
        last=True,
    )
