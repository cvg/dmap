# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The reduced solve on the plan site: a plan's Factorize and its Solve run by the
linear solve policy the factor's kind names (`linear_solve.LinearSolve`: on a GPU
chol64 is the Triton fp64 factor and substitution, chol32ir the guarded fp32 factor
with its fp64 re-solve), where the torch stages factor with torch's Cholesky
(`plan.torch.factorize`, `solve`). The plan's factor rule (`lower`, its menu by the
reduced columns) names the kind.

Offered on request (`Implementation.on_request`): a hint names it on its run,
`Hints(use={"Factorize+Solve": "linear_solve"})`, or a record row does. This module
registers it when imported, which the plan site does (`plan_site`).

The phase's masks select the free columns, as in the torch stage. One policy and one
step buffer serve every outer of that phase. A system no factor accepts is
Ceres' invalid step: no step, `solved` false. The policy works in the plan's storage of
the reduced system (`Reduced`): a factor of another storage (cudss64's lower CSR) is
the torch stage's, said by `accepts`. It honours the same lowering, cover and
driver options and dense factor and storage as the torch stages it replaces.

    accepts(nodes)       None, or why the policy does not run the factor
    admit is None: accepts settles structural refusals and it keeps no buffers apart.
    prepare(nodes, ...)  the `buffers.Launch` of one Factorize and its Solve
"""

from __future__ import annotations

import functools

import torch

from dsolve.compiler.kernel.backend import get_backend

from dsolve.compiler.buffers import check_capacity
from dsolve.compiler.registry import Implementation, register
from dsolve.compiler.plan import nodes as N
from dsolve.compiler.plan.buffers import BufferSpec, Held, Lifetime, Residency, touched
from dsolve.compiler.plan.torch import HONOURS, ExecutionContext
from dsolve.solver.linear import SOLVES

from .capture import Capture
from .extern.cholesky import CholeskySolver
from .extern.internals import cublas_call_bytes, ensure_dynamo
from .linear_solve import LinearSolve

NAME = "linear_solve"


def accepts(nodes):
    """None where the policy runs the factor `nodes[0]` (module docstring)."""
    if nodes[0].kind not in SOLVES:  # (the solver's dense solves)
        return f"the factor {nodes[0].kind} works in another storage of the system"
    return None


@functools.lru_cache(maxsize=None)
def register_bands(device):
    """Prepare every auto band on this device through the launch backend."""
    from .extern import jacobi

    backend = get_backend("triton")
    with torch.cuda.device(device):
        backend.lowering(None, backend.current_arch())
        CholeskySolver.register_bands(backend.register_signature)
        jacobi.register_guard(backend.register_signature)


def phase_policy(kind, n, device, *, meta=False):
    """Build the phase policy on actual or meta storage using the same constructors."""
    target = "meta" if meta else device
    policy = LinearSolve(kind, n, target)
    if device.type == "cuda" and not policy.fp32_factor:
        if policy.library():
            with torch.cuda.device(target):
                torch.cuda.current_blas_handle()
        policy.chol = CholeskySolver(n, device=target)
    return policy.ready()


class _Specs:
    """Record the launch layouts without making their storage."""

    def __init__(self, specs):
        self.specs, self.owned = specs, {}

    def own(self, owner, name, dtype, shape, lifetime, readers, writers):
        key = Held(owner, name)
        self.owned[key] = BufferSpec(
            key,
            dtype,
            shape,
            lifetime,
            Residency.DEVICE,
            readers,
            writers,
            deferred=lifetime is not Lifetime.PREPARED,
        )
        return self.owned[key]


def peak(nodes, *, plan, env, specs):
    """All columns can be free. Each phase launch retains its own policy."""
    meta, calls = _Specs(specs), _Specs(specs)
    ctx = ExecutionContext(env.checked_inputs, env.solver, env.damped, "meta")
    launch = prepare(nodes, plan=plan, env=ctx, buffers=meta, cache=None)
    ports = {b: specs[b] for b in launch.reads | launch.writes}
    rhs = meta.own(*launch.rhs_layout)
    (n,) = rhs.shape
    if n:
        owner = str(rhs.buffer)
        uses = (Lifetime.PHASE, rhs.readers, rhs.writers)
        meta.own(owner, "free", "int64", (n,), *uses)
        native = LinearSolve(nodes[0].kind, n, env.device)
        inner = (
            env.device.type == "cuda"
            and native.capture(launch.execution.capture) == "graph"
        )
        tensors = {}
        if inner:
            vector = torch.empty(n, dtype=torch.float64, device="meta")
            ensure_dynamo()  # torch's comparisons on meta tensors use Dynamo
            outcome = LinearSolve(nodes[0].kind, n, "meta").solve(None, vector)
            tensors = vars(outcome)
        cold = native.library()
        for name, size in cold:  # The lifetime probe itself needs a cold workspace.
            check_capacity("plan buffers", name, size, env.device, "free device memory")
        # (a call may take the workspace beside its other temporaries, not keep it)
        call = cublas_call_bytes(env.device) if cold else 0
        for name, size in cold:
            if call:
                at = (owner, name, "uint8", (call,), Lifetime.LAUNCH)
                calls.own(*at, rhs.readers, rhs.writers)
                continue
            meta.own("solve stream", name, "uint8", (size,), *uses)
            if inner:
                meta.own(owner, name, "uint8", (size,), *uses)
        for name, size in native.buffers() or [("S", specs[nodes[0].damped].nbytes)]:
            meta.own(owner, name, "uint8", (size,), *uses)
        for name, t in tensors.items():
            if torch.is_tensor(t):
                meta.own(owner, name, str(t.dtype).split(".")[-1], t.shape, *uses)
    if not launch.reads_host:
        return ports | meta.owned, calls.owned
    fixed = set(plan.graph.inputs) | set(plan.graph.loop)
    return meta.owned, calls.owned | {b: s for b, s in ports.items() if b not in fixed}


class _Launch:
    """One phase's Factorize and Solve. An eager cover may replay the policy alone.
    `workspace`: the policy's at every column free."""

    private = frozenset()

    def __init__(self, factor, solve, n, device, rhs, execution):
        self.factor, self.solve = factor, solve
        # The factor stays inside the policy. Only these buffers cross the fused run.
        seen = [touched(factor), touched(solve)]
        self.reads = frozenset(b for r, _ in seen for b in r) - {factor.out}
        self.writes = frozenset(b for _, w in seen for b in w) - {factor.out}
        policy = LinearSolve(factor.kind, n, device)
        self.workspace = policy.workspace_bytes()
        self.reads_host = policy.host_reads
        self.capturable = False
        self.free = self.linear = self.rhs = self.outcome = None
        self.rhs_layout = rhs
        self.storage, self.execution, self.capture = None, execution, None

    @torch.inference_mode(False)
    def allocate(self, buffers, env):
        self.storage = env.once(
            (NAME, self.factor.damped), lambda: buffers.own(*self.rhs_layout)
        )
        if self.storage.is_cuda:
            register_bands(self.storage.device)
        self.capturable = buffers.device_scalars and not self.reads_host

    def __capture_children__(self) -> dict:
        """The phase policy, its free columns and the RHS it gathers in place."""
        return dict(
            linear=self.linear, free=self.free, rhs=self.rhs, storage=self.storage
        )

    @torch.inference_mode(False)
    def phase(self, bufs, env):
        """Size the policy under the phase's new holds, outside any graph."""
        factor = self.factor
        columns = zip(factor.mask, factor.damped.port.columns)
        free = [(~bufs[m][:, list(c)]).reshape(-1) for m, (_, c) in columns]
        indices = torch.cat(free).nonzero().squeeze(1)
        if self.solve.step not in bufs:
            bufs.put(self.solve.step, torch.empty_like(self.storage))
        n = indices.numel()
        if (
            env.memo.get("cover capturable")
            and self.free is not None
            and self.free.numel() == n
        ):
            self.free.copy_(indices)
            return
        if self.capture is not None:
            self.capture.close()
        self.free = self.linear = self.outcome = self.capture = None
        # An all-held outer still needs a binding that changes when columns reopen.
        self.rhs = self.storage[:n] if n else self.storage
        if n:
            self.linear = phase_policy(factor.kind, n, env.device)
            if (
                self.rhs.is_cuda
                and self.linear.capture(self.execution.capture) == "graph"
                and not env.memo.get("cover capturable")
            ):
                self.capture = Capture(self.rhs.device)
        self.free = indices

    def __call__(self, bufs, env) -> None:
        factor, solve, free = self.factor, self.solve, self.free
        g, dx = bufs[solve.gradient], bufs[solve.step]
        dx.zero_()
        if free.numel():
            self.linear.gather(bufs[factor.damped], free, g, self.rhs)
            if self.capture is None:
                outcome = self.linear.solve(None, self.rhs)
            else:
                with self.capture.on():
                    if self.outcome is None:
                        self._compute()  # warm libraries and kernels before capture
                    else:
                        roots = {"linear": self.linear, "rhs": self.rhs}
                        (graph,) = self.capture.regions([self._compute], roots, 0, ())
                        self.capture.replay(graph)
                outcome = self.outcome
            self.linear.retry(self.rhs, outcome)
            ok = (bufs[factor.solved] != 0) & outcome.valid
            bufs.put(factor.solved, ok)
            dx[free] = torch.where(ok, outcome.x, 0.0)
        bufs[solve.decrease].add_(0.5 * (bufs[solve.added] * dx * dx - g * dx).sum())

    def _compute(self):
        self.outcome = self.linear.solve(None, self.rhs)

    def release(self) -> None:
        """The policy dropped, and its factor's workspace with it."""
        if self.capture is not None:
            self.capture.close()
        self.free = self.linear = self.rhs = self.outcome = self.storage = None
        self.capture = None


def prepare(nodes, *, plan, env, buffers, cache):
    """The launch of `nodes` (one Factorize and its Solve). It compiles nothing through
    `cache`: the policy's kernels are the extern Cholesky's."""
    factor, solve = nodes
    n = buffers.specs[factor.damped].shape[0]
    uses = buffers.specs[factor.damped].readers
    at = str((uses, factor.damped))
    rhs = (NAME, at, "float64", (n,), Lifetime.PREPARED, uses, uses)
    return _Launch(factor, solve, n, env.device, rhs, plan.schedule.execution)


register(
    Implementation(
        NAME,
        (N.Factorize, N.Solve),
        accepts=accepts,
        prepare=prepare,
        peak=peak,
        on_request=True,
        honours=HONOURS,
        about="a dense Cholesky factorization of the camera system",
    )
)

__all__ = ["NAME", "accepts", "prepare"]
