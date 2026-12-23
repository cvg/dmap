# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Dense Cholesky factorisation and solve for the small-to-medium reduced systems of BA
(n up to a few thousand).

cuSOLVER's potrf is latency-bound at these sizes on a consumer GPU (one CTA per 64x64
tile of the lower triangle, a chain of n dependent column steps) and its potrs adds two
latency-bound triangular solves; `CholeskySolver`'s thresholds are the measured
crossovers. This module is a blocked right-looking Cholesky in Triton, block size B:

    for k in 0 .. nb-1:
        panel     one program per block row i >= k: factor the diagonal block A_kk in
                  registers (every program redundantly) and, for i > k, solve L_ik =
                  A_ik L_kk^-T alongside it; L_kk goes to a side buffer
        update    one program per block (i, j), k < j <= i: A_ij -= L_ik L_jk^T
    place     one program per diagonal block: L_kk from the side buffer into the factor
    invert    one program per diagonal block: L_kk^-1 (the solve's diagonal steps become
              block products)

and a single-program block forward / back substitution (`CholeskySolver`, which can also
take cuSOLVER's factor, in place in the workspace's column-major view). No host sync, no
allocation after construction: capturable in a CUDA graph. The system is gathered into a
padded workspace (identity on the padding: `gather`, one kernel), so the factor kernels
are mask-free. `info` follows LAPACK: 0, or the 1-based column of the first non-positive
pivot. The kernels read no module global (a mode is a constexpr argument).

Every program of a panel launch loads A_kk, and nothing orders those loads before a
store into that block by another program of the same launch (CTAs are dispatched as SM
slots free up, in no promised order; Triton's interpreter runs them one after another):
so no program writes A_kk's block during its panel, and the factored diagonal blocks are
placed after the last panel (nothing reads one before the factor ends).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...compiler.tensors import check_rows
from dsolve.compiler.buffers import blocks
from .internals import cublas_call_bytes, potrf_workspace_bytes


@triton.jit(do_not_specialize=["ldH", "n", "ldW"])
def _gather_kernel(
    H,
    ldH,
    idx,
    g,
    rhs,
    n,
    W,
    ldW,
    SYM: tl.constexpr,
    BLK: tl.constexpr,
):
    """W[:n, :n] = H[i, i], i = idx (ascending; None: 0 .. n-1), identity on the padding
    (W is (ldW, ldW); the tiles may overhang it); SYM: H[max, min], its lower entries
    only (a tile above the diagonal loads the transposed tile); rhs = g[i] x -1 (None:
    none; x -1, not 0 - x: neg's -0.0)."""
    bi = tl.program_id(0)
    bj = tl.program_id(1)
    r = bi * BLK + tl.arange(0, BLK)
    c = bj * BLK + tl.arange(0, BLK)
    rm = r < n
    cm = c < n
    if idx is not None:
        gi = tl.load(idx + r, mask=rm, other=0)
        gj = tl.load(idx + c, mask=cm, other=0)
    else:
        gi = r
        gj = c
    inside = rm[:, None] & cm[None, :]
    if SYM and bi < bj:
        t = tl.load(
            H + gj[:, None] * ldH + gi[None, :],
            mask=cm[:, None] & rm[None, :],
            other=0.0,
        )
        v = tl.trans(t)
    elif SYM and bi == bj:
        hi = tl.maximum(gi[:, None], gj[None, :])
        lo = tl.minimum(gi[:, None], gj[None, :])
        v = tl.load(H + hi * ldH + lo, mask=inside, other=0.0)
    else:
        v = tl.load(H + gi[:, None] * ldH + gj[None, :], mask=inside, other=0.0)
    if rhs is not None and bj == 0:
        tl.store(rhs + r, tl.load(g + gi, mask=rm, other=0.0) * -1.0, mask=rm)
    v = tl.where(inside, v, tl.where(r[:, None] == c[None, :], 1.0, 0.0))
    tl.store(
        W + r[:, None] * ldW + c[None, :],
        v,
        mask=(r[:, None] < ldW) & (c[None, :] < ldW),
    )


@triton.jit(do_not_specialize=["ld", "k"])
def _panel_kernel(W, ld, k, Ld, info, B: tl.constexpr):
    """Block column k: L_kk (program 0, into Ld[k]: W's A_kk stays as every program
    loaded it) and L_ik = A_ik L_kk^-T (program i - k > 0, into W), both from the same
    in-register factorisation of A_kk (symmetric: its row j and column j are read from
    the running trailing block)."""
    pid = tl.program_id(0)
    i = k + pid
    r = tl.arange(0, B)
    rows = r[:, None]
    cols = r[None, :]
    kb = k * B
    A = tl.load(W + (kb + rows) * ld + kb + cols)
    P = tl.load(W + (i * B + rows) * ld + kb + cols)
    L = tl.zeros([B, B], W.dtype.element_ty)
    X = tl.zeros([B, B], W.dtype.element_ty)
    fail = B
    for j in tl.static_range(B):
        col = tl.sum(tl.where(cols == j, A, 0.0), axis=1)
        row = tl.sum(tl.where(rows == j, A, 0.0), axis=0)
        d = tl.sum(tl.where(r == j, col, 0.0), axis=0)
        fail = tl.where((fail == B) & ~(d > 0.0), j, fail)
        inv = 1.0 / tl.sqrt(d)
        lc = tl.where(r >= j, col * inv, 0.0)
        lr = tl.where(r >= j, row * inv, 0.0)
        L = tl.where(cols == j, lc[:, None], L)
        A = A - lc[:, None] * lr[None, :]
        pc = tl.sum(tl.where(cols == j, P, 0.0), axis=1) * inv
        X = tl.where(cols == j, pc[:, None], X)
        P = P - pc[:, None] * lr[None, :]
    if pid == 0:
        tl.store(Ld + k * B * B + rows * B + cols, L)
        old = tl.load(info)
        tl.store(info, tl.where((old == 0) & (fail < B), kb + fail + 1, old))
    else:
        tl.store(W + (i * B + rows) * ld + kb + cols, X)


@triton.jit(do_not_specialize=["ld", "k"])
def _update_kernel(W, ld, k, B: tl.constexpr):
    """A_ij -= L_ik L_jk^T for the trailing blocks k < j <= i (programs with j > i
    exit)."""
    bi = k + 1 + tl.program_id(0)
    bj = k + 1 + tl.program_id(1)
    if bj <= bi:
        r = tl.arange(0, B)
        kb = k * B
        acc = tl.load(W + (bi * B + r[:, None]) * ld + bj * B + r[None, :])
        for m in tl.static_range(B):
            a = tl.load(W + (bi * B + r) * ld + kb + m)
            b = tl.load(W + (bj * B + r) * ld + kb + m)
            acc = acc - a[:, None] * b[None, :]
        tl.store(W + (bi * B + r[:, None]) * ld + bj * B + r[None, :], acc)


@triton.jit(do_not_specialize=["ld"])
def _place_kernel(W, ld, Ld, B: tl.constexpr):
    """W's diagonal block k = Ld[k] (after the last panel: nothing reads a factored
    diagonal block before)."""
    k = tl.program_id(0)
    r = tl.arange(0, B)
    kb = k * B
    tl.store(
        W + (kb + r[:, None]) * ld + kb + r[None, :],
        tl.load(Ld + k * B * B + r[:, None] * B + r[None, :]),
    )


@triton.jit(do_not_specialize=["ld"])
def _diag_inv_kernel(W, ld, Dinv, B: tl.constexpr):
    """Dinv[k] = L_kk^-1 (lower triangular), right-looking on the identity."""
    k = tl.program_id(0)
    r = tl.arange(0, B)
    rows = r[:, None]
    cols = r[None, :]
    kb = k * B
    L = tl.load(W + (kb + rows) * ld + kb + cols)
    R = tl.where(rows == cols, 1.0, 0.0).to(W.dtype.element_ty)
    Inv = tl.zeros([B, B], W.dtype.element_ty)
    for j in tl.static_range(B):
        lcol = tl.sum(tl.where(cols == j, L, 0.0), axis=1)
        ljj = tl.sum(tl.where(r == j, lcol, 0.0), axis=0)
        rj = tl.sum(tl.where(rows == j, R, 0.0), axis=0) / ljj
        Inv = tl.where(rows == j, rj[None, :], Inv)
        R = R - tl.where(r > j, lcol, 0.0)[:, None] * rj[None, :]
    tl.store(Dinv + k * B * B + rows * B + cols, Inv)


@triton.jit(do_not_specialize=["nb"])
def _solve_kernel(W, Dinv, b, y, x, nb, B: tl.constexpr, CH: tl.constexpr):
    """x = (L L^T)^-1 b, one program: y_k = Dinv_k (b_k - L[kB:(k+1)B, :kB] y[:kB]),
    then x_k = Dinv_k^T (y_k - L[(k+1)B:, kB:(k+1)B]^T x[(k+1)B:]); the products in
    column / row chunks of CH (loads independent of each other, pipelined). b, y, x are
    (nb B,) with zero padding; accumulation in W's dtype. W's rows are npad = nb B
    apart: the row stride is a multiple of the constexpr B for every nb."""
    r = tl.arange(0, B)
    rows = r[:, None]
    cols = r[None, :]
    c = tl.arange(0, CH)
    npad = nb * B
    for k in range(nb):
        kb = k * B
        part = tl.zeros([B, CH], W.dtype.element_ty)
        for c0 in range(0, kb, CH):
            m = (c0 + c) < kb
            Lt = tl.load(
                W + (kb + rows) * npad + c0 + c[None, :], mask=m[None, :], other=0.0
            )
            yv = tl.load(y + c0 + c, mask=m, other=0.0)
            part += Lt * yv[None, :]
        acc = tl.load(b + kb + r).to(W.dtype.element_ty) - tl.sum(part, axis=1)
        Dk = tl.load(Dinv + k * B * B + rows * B + cols)
        tl.store(y + kb + r, tl.sum(Dk * acc[None, :], axis=1))
        tl.debug_barrier()
    for kk in range(nb):
        k = nb - 1 - kk
        kb = k * B
        part = tl.zeros([CH, B], W.dtype.element_ty)
        for r0 in range(kb + B, npad, CH):
            m = (r0 + c) < npad
            Lt = tl.load(
                W + (r0 + c[:, None]) * npad + kb + cols, mask=m[:, None], other=0.0
            )
            xv = tl.load(x + r0 + c, mask=m, other=0.0)
            part += Lt * xv[:, None]
        acc = tl.load(y + kb + r) - tl.sum(part, axis=0)
        Dk = tl.load(Dinv + k * B * B + rows * B + cols)
        tl.store(x + kb + r, tl.sum(Dk * acc[:, None], axis=0))
        tl.debug_barrier()


def chol_solve(b: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """x = (L L^T)^-1 b for a lower Cholesky factor `L` (its upper triangle is not read)
    and b (n, k): the two triangular solves `torch.cholesky_solve` does, without that
    wrapper's stream-ordered scratch allocation, which a CUDA-graph conditional node
    refuses (a MEM_ALLOC node: torch's cholesky_solve was the only one of torch / cuBLAS
    / cuSOLVER's solve entry points that allocated). The same result, 0.93-0.98x its
    time (graph-replayed, fp32 / fp64, n = 160 .. 2936)."""
    y = torch.linalg.solve_triangular(L, b, upper=False)
    return torch.linalg.solve_triangular(L.mT, y, upper=True)


def gather(W, H, idx=None, g=None, rhs=None, sym: bool = False) -> None:
    """W[:m, :m] = H[i, i] in one launch (`_gather_kernel`): i = idx
    (ascending; None: every row of H), m its count; identity on W's
    padding; `sym`: H's lower entries only, H[max, min]; rhs = -g[i] (None: none). W
    is contiguous: the kernel's row stride is also its extent."""
    m, ld = H.shape[0] if idx is None else idx.numel(), W.shape[0]
    if W.shape != (ld, ld) or W.stride() != (ld, 1) or H.stride(1) != 1 or m > ld:
        raise ValueError(
            f"gather: W {tuple(W.shape)} stride {W.stride()}, H stride {H.stride()}: "
            f"a contiguous square W of at least {m} rows"
        )
    t = triton.cdiv(ld, 32)
    _gather_kernel[(t, t)](
        H, H.stride(0), idx, g, rhs, m, W, W.stride(0), SYM=sym, BLK=32, num_warps=4
    )


def cholesky_ex_bytes(n: int, dtype, device) -> int:
    """The device bytes one `torch.linalg.cholesky_ex` of an (n, n) matrix makes on a
    CUDA device: its column-major copy (n^2 items) and cuSOLVER's potrf workspace by
    cuSOLVER's own size query (cusolverDnXpotrf_bufferSize, the call torch makes; the
    sum is the allocator's measured peak, fp32 and fp64, n = 100 .. 5000)."""
    dev = torch.device(device)
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    item = torch.empty((), dtype=dtype).element_size()
    return int(n) * int(n) * item + potrf_workspace_bytes(int(n), dtype, index)


class CholeskySolver:
    """Factor / solve SPD (n, n) matrices of one size; buffers allocated once, no host
    sync: capturable.

    factor  "cusolver" (torch.linalg.cholesky_ex in place in the padded workspace's
            column-major view `A`: no copy) or "triton"
            (the blocked kernels above, block `factor_block`; fp64 on the RTX 4090:
            factor 2.0-2.6x faster than cuSOLVER at n = 128 .. 1242, 1.4x at 2048, a tie
            at 3204, where both are fp64-throughput-bound; fp32: slower than cuSOLVER)
    solve   "cusolver" (two triangular solves of the whole padded factor's view `A`:
            no copy) or "triton" (the Triton factor's only): inverted
            diagonal blocks (block `block`) + one-program chunked substitution (n = 189
            fp32: 9 us vs potrs 27 us, CUDA-graph replayed; faster to n = 512, slower
            from n = 792)."""

    FACTOR_BLOCKS = (8, 16)
    SOLVE_BLOCK = 32
    SOLVE_CHUNK = 64
    TRITON_SOLVE_MAX_N = 512  # the one-program substitution beats potrs up to here
    TRITON_FACTOR64_MAX_N = 1536  # the blocked fp64 factor beats cuSOLVER up to here

    def __init__(
        self,
        n: int,
        dtype=torch.float64,
        device="cuda",
        factor: str = "auto",
        solve: str = "auto",
        block: int = SOLVE_BLOCK,
        factor_block: int | None = None,
        chunk: int = SOLVE_CHUNK,
    ):
        """factor / solve: "cusolver" | "triton" | "auto" (by n and dtype, the
        thresholds above)."""
        factor, solve = self.impls(n, dtype, factor, solve)
        self.solve_impl = solve
        self.n, self.B, self.CH = int(n), int(block), int(chunk)
        self.factor_impl = factor
        self.FB = self._factor_block(n, dtype, factor_block)
        if self.B % self.FB:
            raise ValueError(
                f"block {self.B} must be a multiple of factor_block {self.FB}"
            )
        self.nb = triton.cdiv(self.n, self.B)
        self.npad = self.nb * self.B
        self.check_extents(self.n, self.B)
        dev = torch.device(device)
        z = lambda *sh: torch.zeros(*sh, dtype=dtype, device=dev)  # noqa: E731
        self.W = z(self.npad, self.npad)
        self.Dinv = z(self.nb, self.B, self.B)
        # the panels' L_kk
        self.Ld = (
            z(self.npad // self.FB, self.FB, self.FB) if factor == "triton" else None
        )
        self.info = torch.zeros((), dtype=torch.int32, device=dev)
        self.bp, self.yp, self.xp = z(self.npad), z(self.npad), z(self.npad)

    @classmethod
    def buffers(
        cls,
        n: int,
        dtype=torch.float64,
        factor: str = "auto",
        solve: str = "auto",
        block: int = 32,
        factor_block: int | None = None,
    ) -> list:
        """(name, bytes) of the device buffers a solver of size n holds (W, the Triton
        factor's diagonal blocks, Dinv, info, the solve's three vectors): before the
        solver exists."""
        factor, solve = cls.impls(n, dtype, factor, solve)
        cls.check_extents(n, block)
        nb = -(-int(n) // block)
        npad, it = nb * block, torch.empty((), dtype=dtype).element_size()
        out = [("W", npad * npad * it), ("Dinv", nb * block * block * it)]
        if factor == "triton":
            out.append(("Ld", npad * cls._factor_block(n, dtype, factor_block) * it))
        return out + [("info", 4)] + [(v, npad * it) for v in ("bp", "yp", "xp")]

    @classmethod
    def workspace_bytes(
        cls,
        n: int,
        dtype=torch.float64,
        factor: str = "auto",
        solve: str = "auto",
        block: int = 32,
        potrf_bytes: int | None = None,
        factor_block: int | None = None,
        device=None,
        library=True,
    ) -> int:
        """The device bytes a solver of size n holds and makes: its `buffers`, each in
        the caching allocator's 512-byte blocks (`dsolve.compiler.buffers.blocks`), plus,
        on cuSOLVER's factor, its potrf workspace (`potrf_bytes`, or with `device`
        cuSOLVER's own size query at the padded size; one of them required there) and,
        on cuSOLVER's solve, the two padded vectors each solve makes (`solve`): before
        the solver exists."""
        out = sum(
            blocks(b)
            for _, b in cls.buffers(n, dtype, factor, solve, block, factor_block)
        )
        factor, solve = cls.impls(n, dtype, factor, solve)
        it = torch.empty((), dtype=dtype).element_size()
        if factor == "cusolver" and potrf_bytes is None and device is not None:
            dev = torch.device(device)
            potrf_bytes = potrf_workspace_bytes(
                -(-int(n) // block) * block,
                dtype,
                dev.index if dev.index is not None else torch.cuda.current_device(),
            )
        if factor == "cusolver":
            if potrf_bytes is None:
                raise ValueError(
                    "workspace_bytes with cuSOLVER's factor: pass potrf_bytes or the "
                    "device (cuSOLVER's size query)"
                )
            out += blocks(potrf_bytes) + blocks(4)
        if solve == "cusolver":
            out += 2 * blocks(-(-int(n) // block) * block * it)
            if device is not None and library:
                out += blocks(cublas_call_bytes(device))
        return out

    @staticmethod
    def check_extents(n: int, block: int = 32) -> None:
        """Refuse by name, before allocating, a size whose padded buffers the kernels
        address past int32: W npad x npad, the widest; Dinv and
        the Triton factor's L_kk npad x block at most."""
        check_rows(
            "Cholesky solve (W, npad x npad)",
            -(-int(n) // block) * block,
            -(-int(n) // block) * block,
        )

    @classmethod
    def _factor_block(cls, n: int, dtype, factor_block: int | None) -> int:
        """The Triton factor's block: `factor_block`, else 8 in fp64 to n = 512 and 16
        beyond / in fp32 (the measured block sweep)."""
        small, large = cls.FACTOR_BLOCKS
        return int(
            factor_block
            or (
                large if dtype == torch.float32 or n > cls.TRITON_SOLVE_MAX_N else small
            )
        )

    @classmethod
    def register_bands(cls, register):
        """The auto fp64 panel bands, substitution and plan gather signatures."""
        f, i, index = torch.float64, torch.int32, torch.int64
        scalar = 0  # an unspecialized i32 argument
        for block in cls.FACTOR_BLOCKS:
            register(_panel_kernel, (f, scalar, scalar, f, i, block), num_warps=1)
            register(_update_kernel, (f, scalar, scalar, block), num_warps=4)
            register(_place_kernel, (f, scalar, f, block), num_warps=1)
        register(_diag_inv_kernel, (f, scalar, f, cls.SOLVE_BLOCK), num_warps=2)
        register(
            _solve_kernel,
            (f, f, f, f, f, scalar, cls.SOLVE_BLOCK, cls.SOLVE_CHUNK),
            num_warps=4,
        )
        for symmetric in (False, True):
            register(
                _gather_kernel,
                (f, scalar, index, f, f, scalar, f, scalar, symmetric, 32),
                num_warps=4,
            )

    @classmethod
    def impls(cls, n: int, dtype, factor: str, solve: str) -> tuple:
        """The factor and solve implementations: "auto" by n and dtype (the measured
        thresholds above)."""
        if factor == "auto":
            factor = (
                "triton"
                if dtype == torch.float64 and n <= cls.TRITON_FACTOR64_MAX_N
                else "cusolver"
            )
        if solve == "auto":
            solve = (
                "triton"
                if n <= cls.TRITON_SOLVE_MAX_N and factor == "triton"
                else "cusolver"
            )
        if factor not in ("cusolver", "triton") or solve not in ("cusolver", "triton"):
            raise ValueError(
                f"factor {factor!r} / solve {solve!r}: 'cusolver', 'triton' or 'auto'"
            )
        if (factor, solve) == ("cusolver", "triton"):
            raise ValueError(
                "solve 'triton' reads the Triton factor's row-major W; cuSOLVER's "
                "factor is in place in its column-major view"
            )
        return factor, solve

    @property
    def A(self) -> torch.Tensor:
        """The factor's matrix: W, or its column-major view W.mT where cuSOLVER's factor
        runs (in place, its lower triangle read)."""
        return self.W.mT if self.factor_impl == "cusolver" else self.W

    def gather(self, H, idx, g, rhs) -> None:
        """The factor's input from the reduced system (`gather`: H[idx, idx], rhs =
        -g[idx]). cuSOLVER's factor reads A's lower triangle, H's lower entries: a
        row-major copy's. idx None: every column of H."""
        m = H.shape[0] if idx is None else idx.numel()
        if m != self.n:
            raise ValueError(f"gather: {m} columns for a solver of {self.n}")
        gather(self.W, H, idx, g, rhs, self.factor_impl == "cusolver")

    def factor(self, S: torch.Tensor | None = None) -> torch.Tensor:
        """Factor S ((n, n), read as symmetric, gathered into W; None: W as `gather`
        left it), in place in W. Returns info
        (device int32 scalar, LAPACK convention)."""
        n = self.n
        if S is not None and (
            S.shape != (n, n) or S.dtype != self.W.dtype or S.stride(1) != 1
        ):
            raise ValueError(
                f"S {tuple(S.shape)} {S.dtype} stride {S.stride()} vs ({n}, {n}) "
                f"{self.W.dtype}"
            )
        if S is not None:
            gather(self.W, S, sym=self.factor_impl == "cusolver")
        if self.factor_impl == "cusolver":
            torch.linalg.cholesky_ex(self.A, out=(self.A, self.info))
        else:
            fb, nfb = self.FB, self.npad // self.FB
            self.info.zero_()
            for k in range(nfb):
                _panel_kernel[(nfb - k,)](
                    self.W, self.npad, k, self.Ld, self.info, B=fb, num_warps=1
                )
                if k + 1 < nfb:
                    m = nfb - k - 1
                    _update_kernel[(m, m)](self.W, self.npad, k, B=fb, num_warps=4)
            _place_kernel[(nfb,)](self.W, self.npad, self.Ld, B=fb, num_warps=1)
        if self.solve_impl == "triton":
            _diag_inv_kernel[(self.nb,)](
                self.W, self.npad, self.Dinv, B=self.B, num_warps=2
            )
        return self.info

    def solve(self, b: torch.Tensor) -> torch.Tensor:
        """x = (L L^T)^-1 b for the last factor (b: (n,), any float dtype; x in the
        factor's dtype). Returns a view of an internal buffer: copy it before the next
        solve."""
        self.bp[: self.n].copy_(b)
        if self.solve_impl == "cusolver":  # the whole padded factor, column-major: no
            # copy (the padding's factor is the identity, its rhs zero)
            return chol_solve(self.bp[:, None], self.A)[: self.n, 0]
        _solve_kernel[(1,)](
            self.W,
            self.Dinv,
            self.bp,
            self.yp,
            self.xp,
            self.nb,
            B=self.B,
            CH=self.CH,
            num_warps=4,
        )
        return self.xp[: self.n]

    @property
    def L(self) -> torch.Tensor:
        """The factor (for tests)."""
        return torch.tril(self.A[: self.n, : self.n])
