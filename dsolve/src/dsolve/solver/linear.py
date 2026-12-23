# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Allocation-free reduced-solve policies shared by schedules and implementations.

Runtime implementations inherit these facts.
chol32ir's guard (`Chol32IR.tripped`, `fp64_retry`) serves each evaluator declaring it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class SolvePolicy:
    fp32_factor = False


class Chol64(SolvePolicy):
    name = "chol64"


class Chol32IR(SolvePolicy):
    name = "chol32ir"
    fp32_factor = True

    @staticmethod
    def tripped(f, A, x, b, info) -> tuple:
        """(the backward error of x, A x = b by an fp32 factor of status `info`, and
        whether the guard trips): device values by `f.error`, no host read."""
        berr = f.error(A, x, b)
        redo = (info != 0) | ~(berr <= IR_BACKWARD_TOL)
        return berr, redo

    @staticmethod
    def fp64_retry(f, H, rhs, out) -> None:
        """The tripped guard's fp64 re-solve of H x = rhs by the evaluator's
        factorization `f`, in place in `out` (its x, valid and failed)."""
        import torch

        L, info = f.factor(H, torch.float64)
        if int(info) != 0:
            out.x.zero_()
            out.valid.fill_(False)
            out.failed.fill_(True)
            return
        x = f.solve(L, rhs)
        ok = f.accepted(H, x, rhs)
        out.x.copy_(x)
        out.valid.copy_(ok)
        if f.keeps_factor and not bool(ok):
            out.x.zero_()
            out.failed.fill_(True)


class CuDSS64(SolvePolicy):
    name = "cudss64"


SOLVES = (Chol64.name, Chol32IR.name)
SPARSE_SOLVES = (CuDSS64.name,)
#: an undecided schedule takes the fp32 factor from this many reduced unknowns (every
#: column of the families with a tangent): below it the two corrections cost more than
#: the fp32 factor saves
FP32IR_MIN = 1024
#: the guarded refinement's bound on the normwise backward error of the Jacobi-scaled
#: system after its two corrections (`backward_error`). Why guarded: on synthetic SPD
#: systems of condition 1e7 the two corrections stop at 2e-4 .. 4e-2 relative error
#: while chol64 is at 2e-10; at condition 1e4 both are <= 2e-10.
IR_BACKWARD_TOL = 1e-14


def policy_type(name: str) -> type[SolvePolicy]:
    """The policy class and its facts, without a runtime solver instance."""
    policies = {p.name: p for p in (Chol64, Chol32IR, CuDSS64)}
    if name not in policies:
        raise ValueError(f"linear solve {name!r}: one of {tuple(policies)}")
    return policies[name]


def _unit(v: torch.Tensor, inplace: bool = False) -> tuple:
    """(v 2^-e, e): v scaled by a power of two (exact) to a largest magnitude below 1; e
    a 0-dim int32 device value (0 for v = 0), clamped to [-1021, 1024] so 2^-e is a
    normal fp64 scale or exact. No temporary of v's size."""
    import torch

    lo, hi = torch.aminmax(v)
    e = _exponent(torch.maximum(hi, -lo))
    return (v.ldexp_(-e) if inplace else torch.ldexp(v, -e)), e


def _exponent(m: torch.Tensor) -> torch.Tensor:
    """`_unit`'s e for a largest magnitude m (a 0-dim device value)."""
    import torch

    return torch.frexp(m).exponent.clamp(-1021, 1024)


#: `_unit`, the guard's power-of-two scaling, as the runtime's norms take it too
unit = _unit


def backward_error(A: torch.Tensor, x: torch.Tensor, b: torch.Tensor, jacobi):
    """chol32ir's guard value (`runtime.linear_solve.backward_error`): A~ by an
    evaluator's `jacobi` where it `takes` A, else an n x n fp64 temporary."""
    import torch

    k = (
        torch.frexp(A.diagonal())
        .exponent.div(2, rounding_mode="floor")
        .clamp(-511, 512)
    )
    xs, ex0 = _unit(x)
    xs, ex1 = _unit(torch.ldexp(xs, k))  # |x 2^-ex0| < 1, times 2^k <= 2^512: finite
    bs, eb0 = _unit(b)
    bs, eb1 = _unit(torch.ldexp(bs, -k))
    if jacobi.takes(A, xs):
        ea = _exponent(jacobi.amax(A, k))
        fro, axs = jacobi.norm_and_product(A, k, ea, xs)
    else:
        W, ea = _unit(torch.ldexp(A, -k[:, None]).ldexp_(-k[None, :]), inplace=True)
        fro, axs = torch.linalg.vector_norm(W), W @ xs
    ax, nb = fro * torch.linalg.vector_norm(xs), torch.linalg.vector_norm(bs)
    return normwise_quotient(ax, ea + ex0 + ex1, nb, eb0 + eb1, bs, axs)


def normwise_quotient(ax, e, nb, eb, bs, axs) -> torch.Tensor:
    """|b - A x| / (|A| |x| + |b|) from its terms at power-of-two scales (0-dim device
    values but bs, axs): |A| |x| = ax 2^e, |b| = nb 2^eb, b = bs 2^eb, A x = axs 2^e;
    formed at the larger nonzero term's scale (the top), a term below it shrunk or
    vanishing, so finite inputs neither overflow nor underflow (0 for b = x = 0).
    `backward_error`'s and `extern.cudss.backward_error`'s quotient."""
    import torch

    top = torch.where(nb == 0, e, torch.where(ax == 0, eb, torch.maximum(e, eb)))
    da, db = (e - top).clamp(-1100, 0), (eb - top).clamp(-1100, 0)
    res = torch.linalg.vector_norm(torch.ldexp(bs, db) - torch.ldexp(axs, da))
    return res / (torch.ldexp(ax, da) + torch.ldexp(nb, db)).clamp_min(
        torch.finfo(torch.float64).tiny
    )
