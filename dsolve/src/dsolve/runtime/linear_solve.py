# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The linear solve policies of the reduced system H x = rhs (H: the damped reduced
Hessian, fp64): `chol64`, `chol32ir`, and `cudss64` for a system stored sparse.

    chol64     the fp64 Cholesky: `extern.cholesky.CholeskySolver` on a GPU (the Triton
               fp64 factor to n = 1536 and the Triton substitution to n = 512, cuSOLVER
               beyond: its measured thresholds), torch's on the CPU
    chol32ir   the fp32 Cholesky and two fp64 residual corrections, guarded: where the
               fp32 factor failed or the backward error on the Jacobi-scaled system
               (`backward_error`) is above IR_BACKWARD_TOL, a host branch re-solves in
               fp64, once; opt-in (`refine`), it first refines (`_refine32`), accepted
               only by the same guard.
               Dense factors are rebuilt; cuDSS retains its fp32 factor and retries
               only in sparse fp64 on the same pattern

A system the fp64 factor refuses is Ceres' invalid step (a linear-solver failure: no
step, the radius shrinks).

    LinearSolve(name, n, device, refine=False)  a Chol64 / Chol32IR / CuDSS64 policy;
                                     the workspace (made at its first
                                     gather or solve, kept; no allocation in a chol64
                                     solve); `refine`: chol32ir's adaptive refinement
                                     (`Execution.refinement`)
        .gather(H, idx, g, rhs)      the system H[idx, idx] and rhs = -g[idx] into
                                     the solve's input, one kernel
        .solve(H, rhs) -> Outcome    dense: device values, no host read;
                                     H None: the gathered system
        .host_branch(H, rhs, out, screen=None)  chol32ir's guarded fp64 re-solve, in
                                     place (reads the guard on the host)
    Chol32IR(..., factorization=...) dense or sparse factor and system operations;
                                     SparseFactors owns cuDSS contexts, CSR products,
                                     and free-column guards
    CuDSS64                          the solve of a lower-CSR system
                                     (`compiler.reduced_csr`'s storage): cuDSS's fp64
                                     factor accepted as a Cholesky's (`extern.cudss`,
                                     the optional extra)
    backward_error(A, x, b)          chol32ir's guard value: the normwise backward error
                                     of A x = b, Jacobi-scaled (one read of A on a GPU,
                                     `extern.jacobi`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

from dsolve.solver import linear as policies
from dsolve.solver.linear import IR_BACKWARD_TOL, policy_type
from dsolve.solver.linear import unit as _unit

from dsolve.compiler.buffers import blocks
from dsolve.errors import Refusal, Refused
from .extern import cholesky, jacobi
from .extern.cholesky import CholeskySolver, chol_solve, cholesky_ex_bytes
from .extern.internals import cublas_workspace_bytes, fp32_matmul

#: the adaptive refinement's most corrections on an fp32 factor, the device's two
#: included, and its stall fraction (a correction predicted above it of the last ends
#: it): measured early-retry heuristics, not a convergence proof
K_MAX_CORRECTIONS, IR_CONTRACTION = 8, 0.5
#: its screen's margin (`screened`), a cost heuristic and never a certificate, measured
#: on Gram-form reduced matrices (A + diag(D), A positive semidefinite in exact
#: arithmetic). Remeasured with CG: a weak-damping trip skips further IR for CG
SCREEN_MARGIN = 1.0


@dataclass
class Outcome:
    """One solve's result, device values (no host read): `x` the solution (zeros where
    no factor accepted the system), `valid` (a device bool: x exists and is finite;
    False is Ceres' invalid step), `fallback` (a device bool: the guarded rule asks for
    the fp64 re-solve; chol64: False), `backward_error` (after the corrections,
    chol32ir's `backward_error`; None: not measured), `failed` (a device bool: no
    factorisation accepted it), `iterations` (the refinement's count, fp64: the
    corrections run on an fp32 factor, + 1 where the fp64 retry ran; None without
    it)."""

    x: torch.Tensor
    valid: torch.Tensor
    fallback: torch.Tensor
    backward_error: Optional[torch.Tensor]
    failed: torch.Tensor
    iterations: Optional[torch.Tensor] = None


class SolvePolicy(policies.SolvePolicy):
    """One implementation's allocation-free policy and lazy workspace owner."""

    host_reads = False

    def __init__(self, n: int, device, refine: bool = False):
        self.n, self.device, self.refine = int(n), torch.device(device), bool(refine)
        self.chol = self.S = None

    def capture(self, requested):
        """How the solve runs under the schedule's `Execution.capture`."""
        return requested

    def library(self) -> list:
        """The library workspaces it makes: [(name, bytes)]."""
        return []

    def host_branch(self, H, rhs, out, screen=None):
        pass

    def prepare(self, *, free):
        """Supply the storage owner's free columns before a solve."""

    def retry(self, rhs, out, screen=None):
        """Retry the last gathered system, without exposing its workspace."""
        self.host_branch(self.S, rhs, out, screen)

    def gather(self, H, idx, g, rhs):
        """H[idx, idx] into the solve's input (`ready`) and rhs = -g[idx]. One kernel on
        a GPU (`extern.cholesky.gather`), torch's indexing off it."""
        if self.ready().chol is not None:
            self.chol.gather(H, idx, g, rhs)
        elif self.S.is_cuda:
            cholesky.gather(self.S, H, idx, g, rhs)
        else:
            self.S.copy_(H[idx[:, None], idx[None, :]])
            torch.index_select(g, 0, idx, out=rhs).neg_()

    def check_system(self, H, rhs):
        if rhs.dtype != torch.float64 or (
            H is not None and (H.dtype != torch.float64 or H.shape != (self.n, self.n))
        ):
            raise ValueError(
                f"solve: H {None if H is None else (tuple(H.shape), H.dtype)}, rhs "
                f"{rhs.dtype}: the fp64 ({self.n}, {self.n}) reduced system"
            )

    def solve(self, H, rhs) -> Outcome:
        self.check_system(H, rhs)
        o = self.compute(H, rhs)
        if self.refine:
            o.iterations = torch.zeros((), dtype=torch.float64, device=self.device)
        return o


class Chol64(policies.Chol64, SolvePolicy):
    """The fp64 factor and substitution."""

    def __init__(self, n, device, refine=False):
        if refine:  # (the refinement refines chol32ir's fp32 factor: never ignored)
            raise Refused(
                [
                    Refusal(
                        "setting",
                        "Execution.refinement",
                        f"refine={refine!r} with factor='chol64'",
                        "the refinement refines an fp32 factor, and chol64 factors "
                        "in fp64",
                        "name factor='chol32ir', or refine=False",
                    )
                ]
            )
        super().__init__(n, device, refine)

    def ready(self):
        if self.chol is None and self.S is None:
            if self.device.type == "cuda":
                if self.library():
                    with torch.cuda.device(self.device):
                        torch.cuda.current_blas_handle()
                self.chol = CholeskySolver(self.n, torch.float64, self.device)
            else:
                self.S = torch.zeros(
                    self.n, self.n, dtype=torch.float64, device=self.device
                )
        return self

    def workspace_bytes(self) -> int:
        return (
            CholeskySolver.workspace_bytes(self.n, device=self.device, library=False)
            if (self.device.type == "cuda")
            else 0
        )

    def buffers(self) -> list:
        return CholeskySolver.buffers(self.n) if self.device.type == "cuda" else []

    def library(self) -> list:
        if (
            self.device.type != "cuda"
            or CholeskySolver.impls(self.n, torch.float64, "auto", "auto")[1]
            != "cusolver"
        ):
            return []
        return [("cuBLAS workspace", cublas_workspace_bytes())]

    def compute(self, H, rhs):
        if H is None or self.device.type == "cuda":
            self.ready()
        return self._chol64(H, rhs)

    def _chol64(self, H, rhs) -> Outcome:
        if self.chol is not None:
            info = self.chol.factor(H)
            x = self.chol.solve(rhs)
        else:
            L, info = torch.linalg.cholesky_ex(self.S if H is None else H)
            x = chol_solve(rhs[:, None], L)[:, 0]
        ok = info == 0
        x = torch.where(ok, x, torch.zeros_like(rhs))
        no = torch.zeros((), dtype=torch.bool, device=rhs.device)
        return Outcome(x, ok & torch.isfinite(x).all(), no, None, ~ok)


class DenseFactorization:
    """Chol32IR's factor and system operations; tokens own dense factors.

    A second implementation supplies these operations in its own module. Dense
    tokens are released before the guard and rebuilt on a trip; a backend with
    `keeps_factor` may return its held token from `refactor` instead.
    """

    keeps_factor = sparse = False

    def factor(self, A, dtype):
        return torch.linalg.cholesky_ex(A.to(dtype))

    def refactor(self, A):
        return self.factor(A, torch.float32)

    def solve(self, L, rhs):
        return chol_solve(rhs.to(L.dtype)[:, None], L)[:, 0]

    def residual(self, A, x, b):
        return b - A @ x

    def diagonal(self, A):
        return A.diagonal()

    def project(self, v):
        return v

    def error(self, A, x, b):
        return backward_error(A, x, b)

    def accepted(self, A, x, b):
        return torch.isfinite(x).all()


class Chol32IR(policies.Chol32IR, SolvePolicy):
    """The fp32 factor, two corrections, guard and optional refinement."""

    host_reads = True

    def __init__(self, n, device, refine=False, *, factorization=None):
        super().__init__(n, device, refine)
        self.factorization = factorization or DenseFactorization()
        self.refinement = "cg" if refine == "cg" else "adaptive" if refine else "fixed"
        self.refinement_counts = {}

    @property
    def initial_corrections(self):
        return 0 if self.refine and self.refinement == "cg" else 2

    @property
    def sparse(self):
        return getattr(self.factorization, "sparse", False)

    analysis, analysis_dtype = None, torch.float32

    def bind_analysis(self, factor):
        self.analysis = factor
        self.factorization.bind_analysis(factor)

    def check_system(self, H, rhs):
        if self.sparse:
            self.factorization.check_system(H, rhs)
        else:
            super().check_system(H, rhs)

    def prepare(self, *, free):
        if self.sparse:
            self.factorization.prepare(free=free)

    def close(self):
        if self.sparse:
            self.factorization.close()

    def ready(self):
        if self.sparse:
            return self
        if self.S is None:
            # Materialize the declared, stream-owned library workspace before
            # transient factor/reduction buffers fragment the allocator's blocks.
            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.current_blas_handle()
            self.S = torch.zeros(
                self.n, self.n, dtype=torch.float64, device=self.device
            )
        return self

    def capture(self, requested):
        return "eager"

    def refusals(self, execution):
        return missing_bindings()

    def workspace_bytes(self, nnz=0) -> int:
        if self.sparse:
            return sum(blocks(b) for _, b in self.buffers(nnz)) + max(
                sum(blocks(b) for b in sizes)
                for _, sizes in self.factorization.made(nnz)
            )
        if self.device.type != "cuda":
            return 0
        n, dev = self.n, self.device
        return (
            blocks(8 * n * n)
            + max(
                4 * n * n + cholesky_ex_bytes(n, torch.float32, dev),
                cholesky_ex_bytes(n, torch.float64, dev),
            )
            + 64 * n
        )

    def buffers(self, nnz=0) -> list:
        if self.sparse:
            return self.factorization.buffers(nnz)
        return [("S", 8 * self.n * self.n)] if self.device.type == "cuda" else []

    def library(self) -> list:
        if self.sparse:
            return []
        return (
            [("cuBLAS workspace", cublas_workspace_bytes())]
            if (self.device.type == "cuda")
            else []
        )

    def compute(self, H, rhs):
        if H is None:
            self.ready()
        return self._chol32ir(self.S if H is None else H, rhs)

    def _chol32ir(self, A, b) -> Outcome:
        # the fp32 factor and substitutions at IEEE precision whatever the process's
        # TF32 setting (cuBLAS's trsm runs on torch's handle); the corrections' products
        # are fp64
        with fp32_matmul(tf32=False):
            f = self.factorization
            L, info = f.factor(A, torch.float32)
            x = f.solve(L, b).double()
            initial = self.initial_corrections
            for _ in range(initial):
                r = f.residual(A, x, b)
                x = x + f.solve(L, r).double()
        del L  # dense: released before the guard (its torch form's n x n temporary)
        berr, redo = self.tripped(f, A, x, b, info)
        return Outcome(
            x,
            torch.isfinite(x).all(),
            redo,
            berr,
            torch.zeros((), dtype=torch.bool, device=b.device),
        )

    def host_branch(
        self, H: torch.Tensor, rhs: torch.Tensor, out: Outcome, screen=None
    ) -> None:
        """chol32ir's guarded fp64 re-solve, in place in `out`: nothing where the guard
        held; the fp64 solution where it tripped; an invalid step (zeros, `valid` and
        `failed` set) where the fp64 factor fails too. chol64 has no host branch.
        `refine`: a trip first refines on its backend's fp32 factor (`_refine32`;
        `screen` () -> free columns' damping and own diagonal). `iterations` counts all
        IR/CG corrections, plus one where the fp64 retry runs."""
        self.refinement_counts = dict(
            ir=self.initial_corrections, cg=0, stalls=0, projected_misses=0, screen_cg=0
        )
        if self.refine:
            out.iterations.fill_(self.initial_corrections)
        if not bool(out.fallback):
            return
        if self.refine:
            if screen is None:
                raise ValueError("host_branch with refine: pass its `screen`")
            passed, k = _refine32(
                H, rhs, out, screen, self.factorization, self.refinement_counts
            )
            if passed:
                return
            out.iterations.fill_(k + 1)  # the fp64 retry counts one more
        self.fp64_retry(self.factorization, H, rhs, out)


class CuDSS64(policies.CuDSS64, SolvePolicy):
    """The qualified sparse fp64 policy; the optional library stays lazy."""

    host_reads = True

    def __init__(self, n, device, refine=False):
        super().__init__(n, device, refine)
        self.factor = None

    def ready(self):
        if self.factor is None:
            from .extern.cudss import SparseCholesky

            self.factor = SparseCholesky(self.n, self.device)
        return self

    def capture(self, requested):
        return "eager"

    def refusals(self, execution):
        why = missing_bindings()
        if execution.refinement == "adaptive":
            asked = "refinement='adaptive' on the block-CSR reduced system"
            said = "the adaptive refinement refines the dense system's fp32 factor"
            change = "Storage(reduced='dense'), or refinement='fixed'"
            why.insert(
                0, Refusal("not_built", "execution.refinement", asked, said, change)
            )
        return why

    def buffers(self, nnz=0):
        from .extern.cudss import SparseCholesky

        return SparseCholesky.buffers(self.n, nnz, self.device)

    def made(self, nnz):
        from .extern.cudss import SparseCholesky

        return SparseCholesky.made(self.n, nnz, self.device)

    def workspace_bytes(self, nnz=0):
        return sum(blocks(b) for _, b in self.buffers(nnz)) + max(
            (sum(blocks(b) for b in sizes) for _, sizes in self.made(nnz)), default=0
        )

    analysis, analysis_dtype = None, torch.float64

    def bind_analysis(self, factor):
        self.analysis = self.factor = factor

    def solve(self, csr, rhs):
        return self.ready().factor.solve(csr, rhs)

    def close(self):
        if self.factor is not None and self.analysis is None:
            self.factor.close()


def missing_bindings() -> list:
    """The refusals of the optional sparse library, empty where it is installed."""
    from .extern.cudss import bindings

    try:
        bindings()
    except Refused as err:
        return list(err.refusals)
    return []


def LinearSolve(name: str, n: int, device, refine: bool = False) -> SolvePolicy:
    """Public factory; `policy_type` exposes facts without a runtime instance."""
    implementations = {
        policies.Chol64.name: Chol64,
        policies.Chol32IR.name: Chol32IR,
        policies.CuDSS64.name: CuDSS64,
    }
    return implementations[policy_type(name).name](n, device, refine)


def _refine32(H, rhs, out: Outcome, screen, f, counts):
    """Guarded IR/PCG on the original fp64 system, with an eight-step CG cap.

    IR switches to CG on a stall or projected miss; a weak-damping trip starts
    CG immediately. Each step uses the fp32 factor once. Recursive residuals
    predict a pass; the original Jacobi guard alone
    accepts it. Failed confirmation restarts CG with the true residual.
    """
    k, e0 = counts["ir"], float(out.backward_error)
    if not math.isfinite(e0):
        return False, k
    with fp32_matmul(tf32=False):
        L, info = f.refactor(H)
        if int(info) != 0:
            return False, k
        x = out.x.clone()
        r = f.residual(H, x, rhs)
        e = (
            torch.frexp(f.diagonal(H))
            .exponent.div(2, rounding_mode="floor")
            .clamp(-511, 512)
        )
        s0, f0 = _scaled_norm(f.project(r), e)
        if not 0 < float(s0) < math.inf:
            return False, k
        previous, direction, rho = e0, None, None
        counts["screen_cg"] = int(not screened(f.diagonal(H), *screen()))
        cg = k == 0 or bool(counts["screen_cg"])
        while counts["cg"] < K_MAX_CORRECTIONS:
            z = f.solve(L, r).double()
            if cg:
                next_rho = torch.dot(r, z)
                direction = z if direction is None else z + (next_rho / rho) * direction
                product = -f.residual(H, direction, torch.zeros_like(rhs))
                curvature = torch.dot(direction, product)
                if not bool(
                    torch.isfinite(next_rho)
                    & (next_rho > 0)
                    & (curvature > 0)
                    & torch.isfinite(curvature)
                ):
                    return False, k
                alpha, rho = next_rho / curvature, next_rho
                x = x + alpha * direction
                r = r - alpha * product
                counts["cg"] += 1
            else:
                x = x + z
                r = f.residual(H, x, rhs)
                counts["ir"] += 1
            k += 1
            sk, fk = _scaled_norm(f.project(r), e)
            predicted = float(torch.ldexp(sk / s0, fk - f0) * e0)
            if not math.isfinite(predicted):
                return False, k
            if predicted <= IR_BACKWARD_TOL:
                if not f.keeps_factor:
                    del L
                g = f.error(H, x, rhs)
                if bool((g <= IR_BACKWARD_TOL) & torch.isfinite(x).all()):
                    out.x.copy_(x)
                    out.backward_error.copy_(g)
                    out.valid.fill_(True)
                    out.fallback.fill_(False)
                    out.iterations.fill_(k)
                    return True, k
                if not cg:
                    return False, k
                if not f.keeps_factor:
                    L, info = f.refactor(H)
                    if int(info) != 0:
                        return False, k
                r, direction = f.residual(H, x, rhs), None
            if not cg:
                stalled = predicted > IR_CONTRACTION * previous
                missed = (
                    predicted * (predicted / previous) ** (K_MAX_CORRECTIONS - k)
                    > IR_BACKWARD_TOL
                )
                if stalled or missed or k == K_MAX_CORRECTIONS:
                    counts["stalls"] += int(stalled)
                    counts["projected_misses"] += int(not stalled)
                    cg = True
            previous = predicted
    return False, k


def screened(s: torch.Tensor, D: torch.Tensor, hd: torch.Tensor) -> bool:
    """Choose further IR (True) or immediate CG (False) on a guard trip. This is
    an empirical cost heuristic, never a certificate: True where the system, of diagonal
    `s`, has its smallest damping ratio min_i D_i / S_ii above SCREEN_MARGIN
    max(thr64(n), tau): thr64(n) = n g / (1 - g), g = (n + 1) u / (1 - (n + 1) u), u =
    2^-53, and tau = u sum_i hd_i / S_ii (hd: the columns' own J'W J diagonal before the
    landmarks' elimination), a proxy for the assembly's cancellation, not a bound. A
    weakly damped trip starts CG, remeasured after adding the held-factor
    preconditioner. It does not show S positive definite; NaN selects CG too. Only the
    exact guard accepts a candidate; failed refinement retains the fp64 last resort."""
    n, u = s.numel(), 2.0**-53
    g = (n + 1) * u / (1 - (n + 1) * u)
    b, tau = torch.stack(((D / s).min(), u * (hd / s).sum())).tolist()
    return math.isfinite(tau) and b > SCREEN_MARGIN * max(n * g / (1 - g), tau)


def _scaled_norm(r: torch.Tensor, k: torch.Tensor) -> tuple:
    """|diag(2^-k) r| as (m, e), 0-dim device values: m 2^e, taken to power-of-two
    scales (`_unit`) so finite data neither overflow nor underflow."""
    rs, e0 = _unit(r)
    rs, e1 = _unit(rs.ldexp_(-k), inplace=True)
    return torch.linalg.vector_norm(rs), e0 + e1


def backward_error(A: torch.Tensor, x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The normwise backward error of A x = b on its Jacobi-scaled system, |b~ - A~ x~|
    / (|A~|_F |x~| + |b~|) with A~ = D A D, x~ = D^-1 x, b~ = D b, as a 0-dim device
    value (0 for b = x = 0; NaN where an input is not finite: a guard reading it trips).
    D = diag(2^-k), k_i = floor(e_i / 2) for a_ii = m 2^e_i (frexp): within a factor
    sqrt 2 of a_ii^-1/2, so A~'s diagonal lies in [1/2, 2) and the scaling is exact. Why
    scaled: unscaled, a badly column-scaled system's error in its small columns hides
    behind its large ones (a BAL-shaped system the unscaled 1e-14 accepted at scaled
    errors of 4.7e-13 .. 1.4e-10). A~, x~ and b~ are taken to power-of-two scales
    (`_unit`) and the quotient formed at the larger term's scale (`normwise_quotient`,
    as `extern.cudss.backward_error`), so finite inputs neither overflow nor underflow
    (torch's norms do not scale: |(1e200, 1e200)| reads inf). On a GPU (fp64, A's
    columns adjacent) A~ is formed in registers, its scale from one read of A and its
    norm and product from a second (`extern.jacobi`: no n x n temporary); else it is
    one n x n fp64 temporary. Both take A~ to the same power-of-two scale."""
    return policies.backward_error(A, x, b, jacobi)


__all__ = [
    "IR_CONTRACTION",
    "K_MAX_CORRECTIONS",
    "SCREEN_MARGIN",
    "Chol32IR",
    "Chol64",
    "CuDSS64",
    "LinearSolve",
    "Outcome",
    "SolvePolicy",
    "backward_error",
    "screened",
]
