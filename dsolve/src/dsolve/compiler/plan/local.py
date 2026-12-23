# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A row-form stage on torch, fp64: what an implementation of one must compute.

The stage eliminates the columns one observation owns inside that observation's rows,
after the loss and before anything is contracted (`reduce`): it takes rows (r, J, W)
with the local columns last and returns rows of the same kind without them, so every
contraction after it is the one the plan already has. It sees no layout, no pivot
width and no block.

With s a local scalar's column, h = W s.s, D its damping and inv = 1 / (h + D):

    J' = J - s (c W s.J),   r' = r - s (c W s.r),   c = inv / (1 + sqrt(D inv))

so that J'^T W J' = J^T W J - (J^T W s) inv (s^T W J) and the same for the gradient:
the damped Schur complement, at the residual's own height. Several scalars are
eliminated one after another. Each is damped on its diagonal in the UNREDUCED rows,
as the joint system damps it. A held scalar forms nothing (inv = 0, its column read
as zero: what its derivative is reaches no other row). A free one whose damped
diagonal is not positive and finite FAILED (inv = -1): its rows stay as they are and
its `Backsub` clears the step's `solved`.

    reduce(r, J, W, keep, free, first, mu, solver, landmark) -> (r', J', record)
    recover(record, step, later) -> (the local steps, the model share, any failed)
    Fold        a Linearize's stages over its factors (`torch.linearize`'s hook)
    backsub     a stage's Backsub

What the UNREDUCED rows give beside the locals' own diagonals is not made here: the
blocks of a factor's rows before `reduce` are made and summed by the lines that
make and sum an unstaged plan's (`torch.linearize`, `torch.assemble`).
"""

from __future__ import annotations

import torch

from ...ir import types
from ..reduced import damping
from .trace import traced

F64 = torch.float64


def reduce(r, J, W, keep: int, free, first, mu, solver, landmark) -> tuple:
    """(r', J' over its first `keep` columns, the record) of rows (observations, rows)
    and (observations, rows, columns): the columns past `keep` eliminated in order.
    `free`: (observations, scalars). `first`: the phase's first unreduced diagonal of
    each scalar. `landmark`: per scalar, whether its field takes the landmark damping.
    The record: per scalar [inv | gradient | damping | its cross row over the columns
    after it], zero-padded to one width."""
    k = J.shape[2] - keep
    r, J = r.clone(), J.clone()
    J[:, :, keep:] = torch.where(free[:, None, :], J[:, :, keep:], 0.0)
    raw = torch.einsum("n,nmk,nmk->nk", W, J[:, :, keep:], J[:, :, keep:])
    record = J.new_zeros(len(r), k, 3 + keep + k - 1)
    for t in range(k):
        s, rest = J[:, :, keep + t], [*range(keep), *range(keep + t + 1, keep + k)]
        Ws = W[:, None] * s
        h, g = (Ws * s).sum(1), (Ws * r).sum(1)
        hs = torch.einsum("nm,nmc->nc", Ws, J[:, :, rest])
        D = damping(raw[:, t], first[:, t], mu, solver, landmark=landmark[t])
        D = torch.where(free[:, t], D, 0.0)
        den = torch.where(free[:, t], h + D, 1.0)
        use = free[:, t] & (den > 0) & den.isfinite()
        inv = torch.where(use, 1.0 / den, torch.where(free[:, t], -1.0, 0.0))
        c = torch.where(use, inv / (1.0 + (D * inv).clamp_min(0.0).sqrt()), 0.0)
        record[:, t, 0], record[:, t, 1], record[:, t, 2] = inv, g, D
        record[:, t, 3 : 3 + len(rest)] = hs
        on = use[:, None]  # (a scalar that formed nothing leaves its rows)
        less = s[:, :, None] * (c[:, None] * hs)[:, None, :]
        J[:, :, rest] -= torch.where(on[:, :, None], less, 0.0)
        r -= torch.where(on, s * (c * g)[:, None], 0.0)
    return r, J[:, :, :keep], record


def recover(record, step, later: list) -> tuple:
    """(a stage's steps (observations, scalars), each observation's share of the
    model in twice-model units, whether a scalar failed): ds = -inv (g + h . what
    was solved after it), last scalar first. `step`: the remaining columns' step.
    `later`: the steps of the stages after this one."""
    k = record.shape[1]
    ds, share = record.new_zeros(len(record), k), record.new_zeros(len(record))
    for t in reversed(range(k)):
        inv, g, D = record[:, t, :3].unbind(1)
        tail = torch.cat([step, ds[:, t + 1 :], *later], 1)
        rhs = g + (record[:, t, 3 : 3 + tail.shape[1]] * tail).sum(1)
        use = inv > 0
        ds[:, t] = torch.where(use, -inv * rhs, 0.0)
        share += torch.where(use, g * inv * g + D * ds[:, t] ** 2, 0.0)
    return ds, share, bool((record[:, :, 0] < 0).any())


def _whole(part, comps: tuple, width: int):
    """`part` (rows, the components `comps`) over a tangent of `width`: zero at the
    others."""
    out = part.new_zeros(len(part), width)
    out[:, list(comps)] = part
    return out


class Fold:
    """The stages of one Linearize over its factors: what they read of the phase's
    first diagonals and write of their own, each field's rows by the one observation
    that owns them."""

    def __init__(self, node, bufs, env, take):
        self.node, self.env, self.mu = node, env, bufs[node.damping]
        make = lambda *shape: torch.zeros(*shape, dtype=F64, device=env.device)  # noqa: E731
        sizes = [(env.size(s.field.space), s) for s in node.stages]
        self.take = take
        self.diagonal = [make(n, len(s.free)) for n, s in sizes]
        self.gradient = [make(n, types.tangent(s.field.type)) for n, s in sizes]

    @staticmethod
    def inputs(node, t) -> list:
        """((stage, the input of the trace `t` that reads its field), ...)."""
        at = {x.at.field: i for i, x in enumerate(t.ins)}
        stages = enumerate(s.field for s in node.stages)
        return [(s, at[f]) for s, f in stages if f in at]

    def reduce(self, k: int, t, r, jac: list, W, bufs) -> tuple:
        """Factor `k`'s rows without its local columns, (r, its Jacobians per
        retained input and of the pivot): its locals' unreduced diagonals and
        gradients kept, its records written. `k` reads a stage."""
        node, env, locs = self.node, self.env, self.inputs(self.node, t)
        widths = [j.shape[2] for j in jac]
        J, kept = torch.cat(jac, 2), widths[: len(jac) - len(locs)]
        keep = sum(kept)
        diag = torch.einsum("n,nmc,nmc->nc", W, J[:, :, keep:], J[:, :, keep:])
        grad = torch.einsum("nmc,nm->nc", J[:, :, keep:], W[:, None] * r)
        free, first, landmark, at = [], [], [], 0
        for s, i in locs:
            stage, rows = node.stages[s], env.rows(t.ins[i].at.path)
            w, to = len(stage.free), slice(at, at + len(stage.free))
            free.append(~bufs[node.stage_masks[s]][rows][:, list(stage.free)])
            first.append(diag[:, to] if self.take else bufs[node.references[s]][rows])
            self.diagonal[s].index_copy_(0, rows, diag[:, to])
            whole = _whole(grad[:, to], stage.free, self.gradient[s].shape[1])
            self.gradient[s].index_copy_(0, rows, whole)
            landmark += [stage.field in env.damped] * w
            at += w
        free, first = torch.cat(free, 1), torch.cat(first, 1)
        r, J, record = reduce(r, J, W, keep, free, first, self.mu, env.solver, landmark)
        at = 0
        for s, _ in locs:
            w = len(node.stages[s].free)
            bufs[node.records[s][k]] = record[:, at : at + w].contiguous()
            at += w
        return r, list(J.split(kept, 2))

    def close(self, bufs) -> None:
        """The stages' buffers written."""
        node = self.node
        for s in range(len(node.stages)):
            if self.take:
                bufs[node.references[s]] = self.diagonal[s]
            bufs[node.gradients[s]] = self.gradient[s]


def backsub(node, bufs, env) -> None:
    """A stage's Backsub (`nodes`): its field's step from its records."""
    stage, *after = node.stages
    field, pivot = stage.field, node.steps[0].port.field
    width = types.tangent(field.type)
    out = torch.zeros(env.size(field.space), width, dtype=F64, device=env.device)
    total, failed = 0.0, False
    for b in node.rows:
        record, at = bufs[b], {x.at.field: x.at.path for x in traced(b.port.factor).ins}
        step = [bufs[node.steps[0]][env.rows(at[pivot])]]
        if b.port.cols:
            step.insert(0, bufs[node.step][env.columns(b.port, node.step.port)])
        later = [
            bufs[s][env.rows(at[x.field])][:, list(x.free)]
            for s, x in zip(node.steps[1:], after)
            if x.field in at
        ]
        ds, share, bad = recover(record, torch.cat(step, 1), later)
        out.index_copy_(0, env.rows(at[field]), _whole(ds, stage.free, width))
        total, failed = total + float(share.sum()), failed or bad
    bufs[node.solved] &= not failed
    bufs[node.out] = out if bufs[node.solved] else torch.zeros_like(out)
    bufs[node.decrease] += 0.5 * total
