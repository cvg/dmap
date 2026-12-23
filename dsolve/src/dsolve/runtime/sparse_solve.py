# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The plan's lower CSR buffers solved by the sparse linear solve policy, eagerly.

The registry owns the system, damping, step, right-hand side and hold mask.
The policy owns its factor and outcome, with its guarded retry.
"""

from __future__ import annotations

from contextlib import ExitStack, nullcontext

import torch

from dsolve.compiler.buffers import ADMISSION_CREDIT
from dsolve.compiler.registry import Implementation, register
from dsolve.compiler.plan import nodes as N
from dsolve.compiler.plan.buffers import BufferSpec, Held, Lifetime, Residency, touched
from dsolve.compiler.plan.schedule import System
from dsolve.compiler.plan.select import SPARSE_MIN_COLUMNS
from dsolve.compiler.reduced import damping
from dsolve.compiler.reduced_csr import LowerCSR
from dsolve.errors import Refusal, Refused

from dsolve.solver import linear as policies

from .linear_solve import Chol32IR, CuDSS64

NAME = "block_solve"
RUN = "Damp+Factorize+Solve"

#: cuDSS's own memory, its analysis and factor: held while the policy keeps its factor
CUDSS = "cuDSS's analysis and factor"


HONOURS = (
    ("Schedule.replays", None),
    ("Storage.reduced", (System.BLOCK_CSR,)),
    ("Execution.factor", None),
    ("Execution.refinement", None),
    ("Execution.capture", None),
    ("Execution.ordered", None),
)


def allocated(nodes):
    """The plan buffers the block solve holds at fixed addresses."""
    damp, _, solve = nodes
    return (*damp.out, solve.step)


def storage(spec):
    """The launch's tables and writable buffers at their actual types and extents."""
    p = spec.pattern
    tables = dict(rowptr=p.rowptr, col=p.col, diag=p.rowptr[1:])
    writable = dict(
        free=("bool", (p.n,), Lifetime.PHASE),
        pinned=("bool", (p.nnz,), Lifetime.PHASE),
        rhs=("float64", (p.n,), Lifetime.OUTER),
    )
    return f"{NAME}#{spec.writers[0][0]}", tables, writable


class Analyses:
    """Share measurements across a prepare's trials. Keep only the winner's."""

    def __init__(self):
        self.cache, self.used = {}, {}
        self.active = None

    def enter(self, policy, kind):
        """Keep one large numeric factor. A repeated pattern reuses its
        active policy. After eviction the policy analyses on its next solve."""
        f = policy.analysis
        if f is None or f.n < SPARSE_MIN_COLUMNS:
            return policy
        if self.active is not None:
            previous, linear = self.active
            if previous is f:
                return linear
            linear.close()
            previous.close()
            self.active = None
        if f.pattern is None:
            policy = linear_policy(kind, f.n, f.device, self.execution)
        self.active = f, policy
        return policy

    @classmethod
    def trial(cls, analyses):
        """A standalone structure or a retry after prepare owns a new scope."""
        if analyses is None or analyses.cache is None:
            return cls()
        analyses.used.clear()
        return nullcontext(analyses)

    def credit(self, device):
        if not self.cache:
            return 0
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return sum(f.live_bytes for f in self.cache.values() if f.device == device)

    def __enter__(self):
        self.token = ADMISSION_CREDIT.set(self.credit)
        return self

    def __exit__(self, kind, *_):
        ADMISSION_CREDIT.reset(self.token)
        del self.token
        if kind is not None:
            self.used.clear()
        with ExitStack() as cleanup:
            for f in self.cache.values():
                if f not in self.used:
                    cleanup.callback(f.close)
            self.cache = None

    def release(self):
        # A discarded allocation can still be followed by another ladder trial.
        if self.cache is None:
            with ExitStack() as cleanup:
                for f in self.used:
                    cleanup.callback(f.close)
                self.used.clear()
                self.active = None


class _Launch:
    """One eager policy over one phase's registered lower pattern."""

    capturable, private = False, frozenset()

    def __init__(self, nodes, linear, buffers, workspace):
        self.workspace = workspace
        self.policy = linear
        self.damp, self.factor, self.solve = nodes
        self.linear, self.count, self.outcome = linear, None, None
        seen = [touched(n) for n in nodes]
        self.reads = frozenset(b for r, _ in seen for b in r)
        self.writes = frozenset(b for _, w in seen for b in w)
        owner, tables, writable = storage(buffers.specs[self.factor.damped])
        indices = {}
        if linear.analysis is not None:
            indices["rowptr"], indices["col"] = linear.analysis.pattern
        tables["diag"] = tables["diag"] - 1  # Each diagonal ends its row.
        for name, values in tables.items():
            dtype = values.dtype.name
            values = indices.get(name, values)
            value = buffers.table(
                owner, name, values, Lifetime.PREPARED, (RUN,), dtype=dtype
            )
            setattr(self, name, value)
        for name, layout in writable.items():
            setattr(self, name, buffers.own(owner, name, *layout, (RUN,), (RUN,)))
        buffers.allocate(allocated(nodes))

    def __call__(self, bufs, env):
        d, f, s = self.damp, self.factor, self.solve
        hd, D = bufs[d.diagonal], bufs[d.out[1]]
        if env.first_outer(d):
            bufs.put(d.scale, hd.clone())
        spans = env.spans(d.system.port)
        for field, comps in d.system.port.columns:
            first = spans[field][0]
            at = slice(first, first + env.size(field.space) * len(comps))
            D[at] = damping(
                hd[at],
                bufs[d.scale][at],
                bufs[d.damping],
                env.solver,
                landmark=field in env.damped,
            )
        free = self.free
        dx, g = bufs[s.step], bufs[s.gradient]
        dx.zero_()
        self.outcome = None
        if self.count:
            S = bufs[d.out[0]]
            S.copy_(bufs[d.system]).masked_fill_(self.pinned, 0.0)
            S.index_add_(0, self.diag, torch.where(free, D, 1.0))
            self.rhs.copy_(torch.where(free, -g, 0.0))
            csr = LowerCSR(self.rowptr, self.col, S)
            self.linear.prepare(free=self.free)
            out = self.outcome = self.linear.solve(csr, self.rhs)
            self.linear.host_branch(
                csr, self.rhs, out, screen=lambda: (D[free], hd[free])
            )
            bufs[f.solved].logical_and_(out.valid)
            dx.copy_(torch.where(bufs[f.solved].ne(0) & free, out.x, 0.0))
        bufs[s.decrease].add_(0.5 * (D * dx * dx - g * dx).sum())

    def phase(self, bufs, env):
        """Build the phase's masks after the site changes its holds."""
        if self.policy.analysis is not None:
            self.linear = env.memo[Analyses].enter(self.policy, self.factor.kind)
        at = 0
        for m, (_, c) in zip(self.factor.mask, self.factor.damped.port.columns):
            free = (~bufs[m][:, list(c)]).reshape(-1)
            self.free[at : at + free.numel()].copy_(free)
            at += free.numel()
        self.count = self.free.nonzero().numel()
        rows = torch.repeat_interleave(
            ~self.free,
            (self.rowptr[1:] - self.rowptr[:-1]).long(),
            output_size=self.pinned.numel(),
        )
        torch.logical_or(rows, ~self.free[self.col], out=self.pinned)

    def release(self):
        if self.linear is not None:
            self.linear.close()
        self.policy = self.linear = self.free = self.outcome = None
        self.rowptr = self.col = self.diag = self.pinned = self.rhs = None


def admit_device(device):
    """The production sparse factor requires a GPU, before any registry allocation."""
    if device.type != "cuda":
        raise Refused(
            [
                Refusal(
                    "not_built",
                    NAME,
                    f"device={str(device)!r}",
                    "the sparse policy requires a GPU",
                    "use a CUDA device",
                )
            ]
        )


def linear_policy(kind, n, device, execution):
    """The sparse policy of the factor `kind` by its declared facts (`policy_type`):
    a policy with an fp32 factor on cuDSS's fp32 factor, under "auto" with its adaptive
    refinement, else cuDSS's fp64 one. An unknown `kind` is refused by its lookup."""
    refine = (
        execution.refinement if execution.refinement in ("adaptive", "cg") else False
    )
    if not policies.policy_type(kind).fp32_factor:
        return CuDSS64(n, device, refine)
    from .extern.cudss import SparseFactors

    refine = refine or execution.refinement == "auto"
    return Chol32IR(n, device, refine, factorization=SparseFactors(n, device))


def peak(nodes, *, plan, env, specs):
    """Admit the policy and declare the storage live alongside the fixed outputs."""
    admit_device(env.device)
    damp, factor, solve = nodes
    p = specs[factor.damped].pattern
    policy = linear_policy(factor.kind, p.n, env.device, plan.schedule.execution)
    why = list(policy.refusals(plan.schedule.execution))
    capture = plan.schedule.execution.capture
    if capture == "require_graph" and not _Launch.capturable:
        why.append(
            Refusal(
                "not_built",
                "Execution.capture",
                capture,
                f"{RUN} cannot be captured",
                "use capture='graph'",
            )
        )
    if why:
        raise Refused(why)
    env.memo[NAME, factor] = policy
    held = {}
    live = {
        b: specs[b] for b in (damp.system, damp.diagonal, damp.scale, solve.gradient)
    }
    owner, tables, writable = storage(specs[factor.damped])
    workspace = policy.workspace_bytes(nnz=p.nnz)
    writable["policy workspace"] = ("uint8", (workspace,), Lifetime.LAUNCH)
    # (cuDSS's own memory: `measured`, once the rest is admitted)
    layouts = {k: (v.dtype.name, v.shape, Lifetime.PREPARED) for k, v in tables.items()}
    for name, (dtype, shape, life) in (layouts | writable).items():
        key = Held(owner, name, "table" if name in tables else "buffer")
        writers = () if name in tables else (RUN,)
        destination = live if life is Lifetime.LAUNCH else held
        destination[key] = BufferSpec(
            key, dtype, shape, life, Residency.DEVICE, (RUN,), writers
        )
    env.memo["peak", factor] = sum(s.nbytes for s in live.values())
    return held, live


def measured(nodes, *, plan, env, specs):
    """cuDSS's own memory, its analysis and factor, held while the policy keeps its
    factor. Large patterns coexist at analysis, then only the active one
    keeps its numeric factor. Charge all analyses plus the largest factor."""
    from .extern.cudss import held_bytes

    _, factor, _ = nodes
    spec = specs[factor.damped]
    p, linear = spec.pattern, env.memo[NAME, factor]
    analyses = env.memo[Analyses]
    at = p.rowptr, p.col, env.device, linear.analysis_dtype
    n = held_bytes(*at, cache=analyses.cache, bind=linear.bind_analysis)
    if linear.analysis is None:
        return {}
    # Equal phase patterns borrow one descriptor. Its charge has one owner.
    key = Held(storage(spec)[0], CUDSS, "buffer")
    key = analyses.used.setdefault(linear.analysis, key)
    if p.n >= SPARSE_MIN_COLUMNS:
        analyses.execution = plan.schedule.execution
        large = [f for f in analyses.used if f.n >= SPARSE_MIN_COLUMNS]
        key = analyses.used[large[0]]
        n = sum(f.allocator.held for f in large)
        n += max(f.held_bytes - f.allocator.held for f in large)
    life, home = Lifetime.PREPARED, Residency.DEVICE
    return {key: BufferSpec(key, "uint8", (n,), life, home, (RUN,), (RUN,))}


def prepare(nodes, *, plan, env, buffers, cache):
    """Prepare the policy already admitted at the structural entry."""
    return _Launch(nodes, env.memo[NAME, nodes[1]], buffers, env.memo["peak", nodes[1]])


register(
    Implementation(
        NAME,
        (N.Damp, N.Factorize, N.Solve),
        prepare=prepare,
        peak=peak,
        measured=measured,
        allocated=allocated,
        on_request=True,
        honours=HONOURS,
        about="a sparse Cholesky factorization of the camera system (cuDSS)",
    )
)
