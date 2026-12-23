# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Sparse factors of a symmetric positive definite system stored as its lower
scalar CSR (`compiler.reduced_csr.LowerCSR`): NVIDIA cuDSS through nvmath-python's
bindings, the optional extra `pydsolve[cudss]` (NVIDIA's wheels, never vendored), imported
where a solver is made; without it, or with a pair other than the qualified one
(`QUALIFIED`), the solver is refused by name.

    SparseCholesky(n, device, dtype=float64)  one precision context on one pattern
        .factor(csr), .substitute(rhs)
            numeric factor and held-factor solve; dtype-specific pivot thresholds
    SparseFactors(n, device)          Chol32IR's two contexts and sparse system view;
                                       fp32 ordering reused by fp64's analysis
    SparseCholesky's fp64 solve:
        .analyse(csr) -> dict
            the pattern (rowptr, col: the same tensors every later solve) checked and
            analysed, once; cuDSS's estimate of its factor's bytes (`memory`)
        .solve(csr, rhs) -> Outcome
            (analysed first if not yet) factor, read the factor's status on the host,
            solve only an accepted factor: `linear_solve.Outcome`, as chol64's
        .memory() -> dict
            cuDSS's estimate of its device and host bytes, after the analysis
        .close()
            the handle, its analysis and its factor released (also when collected
            unclosed)
        buffers(n, nnz, device), made(n, nnz, device)
            the device bytes it holds and makes in torch tensors, before it exists;
            cuDSS's own allocations are `analyse`'s estimate
    lower_rows(csr)                    each entry's row and each row's diagonal
                                       position, the pattern checked: each row's columns
                                       strictly ascending, its diagonal stored and last
    matvec(csr, x), backward_error(csr, x, b)   the symmetric product; |b - A x| /
                                                (|A|_F |x| + |b|) (no cuDSS needed)

The factor is cuDSS's LDL^T (matrix type SYMMETRIC), accepted only where it is a
Cholesky's: INFO 0, no negative pivot (INERTIA), no pivot replaced (NPIVOTS:
the pivot threshold is the factor dtype's smallest normal, so only a zero or subnormal
pivot is replaced), x finite and the backward error on the original system (the values
passed, not cuDSS's reordered factor) at most `linear_solve.IR_BACKWARD_TOL`; anything
else is Ceres' invalid step. Not the SPD type: cuDSS 0.8.0's SPD factorisation never
returns on some indefinite systems (every factorisation algorithm), and a damped LM
system can be indefinite. diag(1, -1) x = (1, 0) has the exact solution (1, 0) and a
zero residual: the negative pivot refuses it, not the residual.

INFO is reset before every factorisation: cuDSS keeps it set once one failed and then
skips the handle's later factorisations (measured with the SPD type), so a retry with
more damping would read the stale factor. No deterministic mode and no graph capture:
neither is qualified (cuDSS's deterministic mode has hung on indefinite systems), and
the status read is a host read: a route with this solve runs its outers eagerly. cuDSS
binds its stream at the analysis (a later set_stream does not move the factorisation or
the solve): a solve on another stream is refused by name.
"""

from __future__ import annotations

import weakref
from typing import Self

import numpy as np
import torch

from dsolve.compiler.buffers import blocks, check_capacity

from ...errors import Refusal, Refused
from ...solver.linear import IR_BACKWARD_TOL, normwise_quotient
from ...solver.linear import unit as _unit
from ..linear_solve import Outcome

F64 = torch.float64
#: the nvmath-python version and the cuDSS (major, minor, patch) the solver is qualified
#: on (pyproject's `cudss` extra)
QUALIFIED = {"nvmath-python": "1.0.0", "cuDSS": (0, 8, 0)}
_INSTALL = (
    "pip install 'pydsolve[cudss]' (nvmath-python 1.0.0 and NVIDIA's nvidia-cudss-cu13 "
    "0.8.0.10)"
)
#: a pivot smaller in magnitude cuDSS replaces (and counts in NPIVOTS); its default
#: (~1e-13) refuses SPD systems of condition beyond ~1e13 that a Cholesky factors
PIVOT_EPSILON = torch.finfo(F64).tiny
#: the failures of loading the cuDSS library or a function of it at nvmath's first call,
#: by class name (nvmath's is private), RuntimeErrors both: cuda.pathfinder's where it
#: finds no library, nvmath's where the library has no `cudssGetProperty`
_LOAD_FAILURES = ("DynamicLibNotFoundError", "FunctionNotFoundError")


def _refuse(requested: str, reason: str) -> Refused:
    return Refused(
        [
            Refusal(
                "setting",
                "cuDSS",
                requested,
                reason,
                f"{_INSTALL}, or the dense reduced storage",
            )
        ]
    )


def _load_failure(err: BaseException) -> bool:
    """`err`, raised by nvmath's first cuDSS call, is the library or a function of it
    not loading: one of `_LOAD_FAILURES`, or the dynamic loader's own OSError (no errno)
    where it cannot open the library. Not a worker deadline's TimeoutError (an OSError
    too), an I/O error or any other failure."""
    if type(err) is OSError:
        return err.errno is None
    names = {c.__name__ for c in type(err).__mro__}
    return isinstance(err, RuntimeError) and not names.isdisjoint(_LOAD_FAILURES)


def bindings():
    """nvmath's cuDSS bindings, of the qualified pair (`QUALIFIED`), or refused by
    name: also where nvmath imports but cannot load the cuDSS library (`_load_failure`
    at its first call). Any other failure propagates, a deadline's too: it ends the
    request, it is no missing library another storage may stand in for."""
    try:
        import nvmath
        from nvmath.bindings import cudss
    except ImportError as err:
        raise _refuse(
            "the sparse fp64 solve", f"the optional extra is not installed ({err})"
        ) from None
    try:
        major = cudss.get_property(0)  # (nvmath loads libcudss at its first call)
    except (RuntimeError, OSError) as err:
        if not _load_failure(err):
            raise
        first = str(err).splitlines()[0] if str(err) else ""
        raise _refuse(
            "the sparse fp64 solve",
            f"nvmath-python cannot load the cuDSS library ({type(err).__name__}: "
            f"{first})",
        ) from None
    version = (major, cudss.get_property(1), cudss.get_property(2))
    got = (nvmath.__version__, version)
    if got != (QUALIFIED["nvmath-python"], QUALIFIED["cuDSS"]):
        raise _refuse(
            f"nvmath-python {got[0]} with cuDSS {'.'.join(map(str, got[1]))}",
            f"qualified on nvmath-python {QUALIFIED['nvmath-python']} with cuDSS "
            f"{'.'.join(map(str, QUALIFIED['cuDSS']))} only",
        )
    return cudss


def lower_rows(csr) -> tuple:
    """(rows (nnz,) int32, diagonal (n,) int64): each entry's row, each row's diagonal
    position, for a lower CSR whose pattern is checked (one host read): int32 rowptr (n
    + 1,) from 0 to nnz and col (nnz,) on one device, each row's columns strictly
    ascending and its diagonal stored, so last."""
    rowptr, col = csr.rowptr, csr.col
    if (
        rowptr.dtype != torch.int32
        or col.dtype != torch.int32
        or rowptr.ndim != 1
        or col.ndim != 1
        or rowptr.device != col.device
        or rowptr.numel() < 2
    ):
        raise ValueError(
            f"lower CSR: rowptr {rowptr.dtype} {tuple(rowptr.shape)}, col {col.dtype} "
            f"{tuple(col.shape)}: int32 vectors on one device, at least one row"
        )
    n, counts = rowptr.numel() - 1, rowptr.diff()
    rows = torch.repeat_interleave(
        torch.arange(n, dtype=torch.int32, device=col.device), counts.clamp_min(0)
    )
    diagonal = (rowptr[1:] - 1).long()
    ok = (rowptr[0] == 0) & (rowptr[-1] == col.numel()) & (counts >= 1).all()
    if not bool(ok) or rows.numel() != col.numel():
        raise ValueError(
            "lower CSR: rowptr must start at 0, end at nnz and give every row an entry"
        )
    ascending = (col[1:] > col[:-1]) | (rows[1:] != rows[:-1])
    if not bool(
        ascending.all()
        & (col[diagonal] == torch.arange(n, device=col.device)).all()
        & (col >= 0).all()
    ):
        raise ValueError(
            "lower CSR: each row's columns must be strictly ascending and end at its "
            "diagonal"
        )
    return rows, diagonal


def matvec(csr, x: torch.Tensor, rows: torch.Tensor | None = None) -> torch.Tensor:
    """A x for the symmetric A of `csr`: every stored entry by its row and by its
    column, the diagonal counted once (`rows`: `lower_rows`' first, made here if
    None)."""
    rows = lower_rows(csr)[0] if rows is None else rows
    v, col = csr.values, csr.col
    y = torch.zeros_like(x).index_add_(0, rows, v * x[col])
    y.index_add_(0, col, v * x[rows])
    return y - v[csr.rowptr[1:].long() - 1] * x


def _exponent(v: torch.Tensor) -> torch.Tensor:
    """e with max |v| < 2^e (0-dim int32 device value; 0 for v = 0), clamped to [-1021,
    1024] so 2^-e is a normal fp64 scale or exact."""
    top = v.abs().max() if v.numel() else v.new_zeros(())
    return torch.frexp(top).exponent.clamp(-1021, 1024)


def backward_error(
    csr, x: torch.Tensor, b: torch.Tensor, rows: torch.Tensor | None = None
) -> torch.Tensor:
    """|b - A x| / (|A|_F |x| + |b|) as a 0-dim device value (A's Frobenius norm from
    its lower triangle; 0 for b = x = 0). A, x and b are scaled by powers of two (exact)
    to a largest entry below 1 and the quotient formed at the larger of the two terms'
    scales (`solver.linear.normwise_quotient`), so finite inputs neither overflow nor
    underflow (torch's norms do not scale: |(1e200, 1e200)| reads inf); where the
    unscaled formula's squares stay in fp64's normal range it is that formula, bit for
    bit."""
    v, ea, ex, eb = csr.values, _exponent(csr.values), _exponent(x), _exponent(b)
    w, xs, bs = torch.ldexp(v, -ea), torch.ldexp(x, -ex), torch.ldexp(b, -eb)
    fro = (2.0 * w.square().sum() - w[csr.rowptr[1:].long() - 1].square().sum()).sqrt()
    ax, nb = fro * torch.linalg.vector_norm(xs), torch.linalg.vector_norm(bs)
    return normwise_quotient(
        ax, ea + ex, nb, eb, bs, matvec(csr._replace(values=w), xs, rows)
    )


def jacobi_error(csr, x, b, rows=None, free=None):
    """Chol32IR's Jacobi-scaled guard on lower values, excluding held identities.

    Zero embedding the free system preserves its Frobenius and vector norms.
    No dense matrix is formed.
    """
    rows = lower_rows(csr)[0] if rows is None else rows
    diag = csr.rowptr[1:].long() - 1
    k = torch.frexp(csr.values[diag]).exponent.div(2, rounding_mode="floor")
    k = k.clamp(-511, 512)
    v = torch.ldexp(csr.values, -k[rows]).ldexp_(-k[csr.col])
    if free is not None:
        v = v.masked_fill(~(free[rows] & free[csr.col]), 0)
        x, b = x.masked_fill(~free, 0), b.masked_fill(~free, 0)
    w, ea = _unit(v, inplace=True)
    xs, ex0 = _unit(x)
    xs, ex1 = _unit(torch.ldexp(xs, k))
    bs, eb0 = _unit(b)
    bs, eb1 = _unit(torch.ldexp(bs, -k))
    fro = (2 * w.square().sum() - w[diag].square().sum()).sqrt()
    return normwise_quotient(
        fro * torch.linalg.vector_norm(xs),
        ea + ex0 + ex1,
        torch.linalg.vector_norm(bs),
        eb0 + eb1,
        bs,
        matvec(csr._replace(values=w), xs, rows),
    )


def _release(lib, device, held: dict) -> None:
    """Destroy what a solver holds, each entry dropped once destroyed (a failed destroy
    stays held: `close` retries): its matrix descriptors, its data (the analysis and the
    factor), its config, then its handle."""
    with torch.cuda.device(device):
        while held["matrices"]:
            lib.matrix_destroy(held["matrices"][-1])
            held["matrices"].pop()
        for key, destroy in (
            ("data", lambda d: lib.data_destroy(held["handle"], d)),
            ("config", lib.config_destroy),
            ("handle", lib.destroy),
        ):
            if held[key] is not None:
                destroy(held[key])
                held[key] = None
        held["allocator"].close()


class SparseCholesky:
    """cuDSS's fp32 or fp64 factor of n unknowns on one lower-CSR pattern,
    accepted as a Cholesky's (module docstring): the block-sparse reduced system's
    linear solve."""

    name = "cudss64"

    def __capture_children__(self):
        """Tensor and allocator inventory; raw library handles hold no tensors."""
        return {
            k: v
            for k, v in vars(self).items()
            if k not in ("lib", "_held", "_finalizer")
        }

    @staticmethod
    def buffers(n: int, nnz: int, device, dtype=F64) -> list:
        """(name, bytes) of the torch buffers a solver on `device` holds: x and b, and
        each entry's row (`analyse`)."""
        item = dtype.itemsize
        return (
            [("x", item * n), ("rhs", item * n), ("entry rows", 4 * nnz)]
            + ([("values32", 4 * nnz)] if dtype == torch.float32 else [])
            if torch.device(device).type == "cuda"
            else []
        )

    @staticmethod
    def made(n: int, nnz: int, device) -> list:
        """(name, [bytes]) of the torch transients beyond `buffers`: `analyse`'s pattern
        check (repeat_interleave's int64 index), a solve's backward error and the
        Outcome (measured: 0.5-0.7 of these)."""
        return (
            [("analyse", [8 * nnz + 32 * n]), ("solve", [24 * nnz + 40 * n])]
            if torch.device(device).type == "cuda"
            else []
        )

    def __init__(self, n: int, device, dtype=F64):
        self.n, self.device, self.dtype = int(n), torch.device(device), dtype
        if dtype not in (torch.float32, F64):
            raise ValueError("SparseCholesky: fp32 or fp64 factor")
        self.analysis_count = self.factor_count = self.solve_count = 0
        self.factored = False
        if self.device.type != "cuda":
            raise ValueError(
                f"SparseCholesky: {self.device}: cuDSS solves on a CUDA device"
            )
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.lib = lib = bindings()
        self._x = torch.zeros(self.n, dtype=dtype, device=self.device)
        self._b = torch.zeros_like(self._x)
        self._csr = self._pattern = self._rows = self._values = None
        #: the host buffers of the status reads: INFO, NPIVOTS, INERTIA (positive,
        #: negative), the bytes written
        self._info, self._npivots = (
            np.zeros(1, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
        )
        self._inertia, self._written = (
            np.zeros(2, dtype=np.int32),
            np.zeros(1, dtype=np.uint64),
        )
        #: the cuDSS objects, released by `close` or, unclosed, when this solver is
        #: collected (not at exit: the process's exit frees the device memory)
        self._held = held = {
            "matrices": [],
            "data": None,
            "config": None,
            "handle": None,
        }
        from .cudss_allocator import Allocator

        self.allocator = held["allocator"] = Allocator(self.device)
        self._finalizer = weakref.finalize(self, _release, lib, self.device, held)
        self._finalizer.atexit = False
        try:
            with torch.cuda.device(self.device):
                held["handle"] = lib.create()
                import ctypes

                lib.set_device_mem_handler(
                    held["handle"], ctypes.addressof(self.allocator.handler)
                )
                held["config"] = lib.config_create()
                eps = np.array([torch.finfo(dtype).tiny], dtype=np.float64)
                lib.config_set(
                    held["config"],
                    lib.ConfigParam.PIVOT_EPSILON,
                    eps.ctypes.data,
                    eps.nbytes,
                )
                held["data"] = lib.data_create(held["handle"])
                for v in (self._x, self._b):
                    held["matrices"].append(
                        lib.matrix_create_dn(
                            self.n,
                            1,
                            self.n,
                            v.data_ptr(),
                            self.data_type,
                            lib.Layout.COL_MAJOR,
                        )
                    )
                self._dense = tuple(held["matrices"])
        except BaseException:
            self.close()
            raise

    @property
    def data_type(self):
        return (
            self.lib.DataType.R_32F
            if self.dtype == torch.float32
            else self.lib.DataType.R_64F
        )

    def analyse(self, csr, *, ordering=None, rows=None) -> dict:
        """The pattern pinned (checked, its rows kept), its CSR descriptor made and
        analysed, once a solver (another pattern later is refused); returns
        `memory()`."""
        lib, held = self.lib, self._held
        if held["handle"] is None:
            raise RuntimeError(
                "SparseCholesky: closed (a new one analyses its pattern afresh)"
            )
        if self._csr is not None:
            if csr.rowptr is not self._pattern[0] or csr.col is not self._pattern[1]:
                raise ValueError(
                    "SparseCholesky: another pattern than the analysed one (a new "
                    "pattern, a new solver)"
                )
            return self.memory()
        if csr.rowptr.numel() != self.n + 1 or csr.rowptr.device != self.device:
            raise ValueError(
                f"SparseCholesky: a pattern of {csr.rowptr.numel() - 1} rows on "
                f"{csr.rowptr.device} for {self.n} unknowns on {self.device}"
            )
        with torch.cuda.device(self.device):
            self._rows = lower_rows(csr)[0] if rows is None else rows
            self._values = csr.values.to(self.dtype).contiguous()
            if ordering is not None:
                lib.data_set(
                    held["handle"],
                    held["data"],
                    lib.DataParam.USER_PERM,
                    ordering.ctypes.data,
                    ordering.nbytes,
                )
            lib.set_stream(held["handle"], torch.cuda.current_stream().cuda_stream)
            self._csr = lib.matrix_create_csr(
                self.n,
                self.n,
                csr.col.numel(),
                csr.rowptr.data_ptr(),
                0,
                csr.col.data_ptr(),
                self._values.data_ptr(),
                lib.DataType.R_32I,
                lib.DataType.R_32I,
                self.data_type,
                lib.MatrixType.SYMMETRIC,
                lib.MatrixViewType.LOWER,
                lib.IndexBase.ZERO,
            )
            held["matrices"].append(self._csr)
            self._pattern, self._stream = (
                (csr.rowptr, csr.col),
                torch.cuda.current_stream().cuda_stream,
            )
            try:
                self._execute(
                    held["handle"],
                    lib.Phase.ANALYSIS,
                    held["config"],
                    held["data"],
                    self._csr,
                    *self._dense,
                )
            except BaseException:  # (not analysed: the next call analyses again)
                self._csr = self._pattern = None
                raise
            self.analysis_count += 1
        mem = self.memory()
        self.allocator.host_estimate(mem["host peak"])
        return mem

    @property
    def pattern(self):
        """The two index tensors the descriptor pins for every numeric solve."""
        return self._pattern

    def memory(self) -> dict:
        """cuDSS's estimate after the analysis, in bytes: its device memory held from
        the factorisation on ("device") and at the factorisation's peak ("device peak"),
        the same on the host. Not in it: the analysis's own device memory (measured on
        the 4090: 19, 23, 36 MB at 0.2, 0.6, 1.2 M entries; with it the estimate is
        1.01-1.05 of what cuDSS holds after a factorisation)."""
        est = self._status(
            self.lib.DataParam.MEMORY_ESTIMATES, np.zeros(16, dtype=np.int64)
        )
        return {
            "device": int(est[0]),
            "device peak": int(est[1]),
            "host": int(est[2]),
            "host peak": int(est[3]),
        }

    def _status(self, param, buf: np.ndarray) -> np.ndarray:
        h = self._held
        self.lib.data_get(
            h["handle"],
            h["data"],
            param,
            buf.ctypes.data,
            buf.nbytes,
            self._written.ctypes.data,
        )
        return buf

    def ordering(self):
        """The symbolic row ordering, reusable via USER_PERM at another precision."""
        return self._status(
            self.lib.DataParam.PERM_REORDER_ROW, np.zeros(self.n, dtype=np.int32)
        )

    def diagnostics(self):
        """Library calls and allocator capacity peaks per precision."""
        return dict(
            analysis=self.analysis_count,
            factorization=self.factor_count,
            solve=self.solve_count,
            **self.allocator.diagnostics(),
        )

    def _execute(self, *args):
        """One call of the library. Failed, it is read by its own callbacks' errors
        only (an earlier call's do not name it): the memory they were refused, a
        refusal by capacity, any other of their errors, a setting's."""
        a = self.allocator
        a.short.clear()  # (the memory refused in this call's callbacks)
        first = len(a.errors)
        try:
            self.lib.execute(*args)
        except Exception as error:
            if a.short:
                why = f"the device refused it: {'; '.join(a.short)}"
                at = ("not_built", "device memory", "a cuDSS allocation", why)
                raise Refused([Refusal(*at, "provide more free memory")]) from error
            if errors := a.errors[first:]:
                raise _refuse("cuDSS allocation", "; ".join(errors)) from error
            raise

    def _stream_check(self):
        if self._held["handle"] is None:
            raise RuntimeError("SparseCholesky: closed")
        stream = torch.cuda.current_stream(self.device)
        if stream.cuda_stream != self._stream:
            raise _refuse(
                "a solve on another CUDA stream than its analysis's",
                "cuDSS factors and solves on the stream it analysed on",
            )
        return stream

    def factor(self, csr):
        """Numeric factor only; repeated right hand sides use `substitute`."""
        if self._held["handle"] is None:
            raise RuntimeError("SparseCholesky: closed")
        if (
            csr.values.dtype != F64
            or csr.values.shape != csr.col.shape
            or csr.values.device != self.device
        ):
            raise ValueError("SparseCholesky.factor: fp64 values on its device")
        if self._csr is None:
            self.analyse(csr)
        elif csr.rowptr is not self._pattern[0] or csr.col is not self._pattern[1]:
            raise ValueError("SparseCholesky: another pattern than the analysed one")
        with torch.cuda.device(self.device):
            stream = self._stream_check()
            if self.dtype == torch.float32:
                self._values.copy_(csr.values)
            else:
                self._values = csr.values.contiguous()
            self.factored = False
            # A finite fp64 matrix can overflow its fp32 representation. Do not
            # pass that matrix to the library; the policy retries original fp64.
            if not bool(torch.isfinite(self._values).all()):
                return 1
            lib, h = self.lib, self._held
            lib.matrix_set_values(self._csr, self._values.data_ptr())
            self._info[0] = 0  # a prior failed factor must not poison the next
            lib.data_set(
                h["handle"],
                h["data"],
                lib.DataParam.INFO,
                self._info.ctypes.data,
                self._info.nbytes,
            )
            self._execute(
                h["handle"],
                lib.Phase.FACTORIZATION,
                h["config"],
                h["data"],
                self._csr,
                *self._dense,
            )
            self.factor_count += 1
            stream.synchronize()
            self.factored = (
                int(self._status(lib.DataParam.INFO, self._info)[0]) == 0
                and int(self._status(lib.DataParam.NPIVOTS, self._npivots)[0]) == 0
                and int(self._status(lib.DataParam.INERTIA, self._inertia)[1]) == 0
            )
        return int(not self.factored)

    def substitute(self, rhs):
        """Solve on the held factor; refused factors never enter cuDSS SOLVE."""
        if rhs.shape != (self.n,) or rhs.device != self.device:
            raise ValueError("SparseCholesky.substitute: rhs shape or device")
        with torch.cuda.device(self.device):
            self._stream_check()
            if not self.factored:
                return torch.zeros_like(self._x)
            self._b.copy_(rhs)
            h, lib = self._held, self.lib
            self._execute(
                h["handle"],
                lib.Phase.SOLVE,
                h["config"],
                h["data"],
                self._csr,
                *self._dense,
            )
            self.solve_count += 1
        return self._x

    def solve(self, csr, rhs: torch.Tensor) -> Outcome:
        """Factor, solve and guard by the unscaled backward error."""
        if rhs.dtype != F64:
            raise ValueError("SparseCholesky.solve: fp64 rhs")
        info = self.factor(csr)
        x = self.substitute(rhs)
        berr = backward_error(csr, x, rhs, self._rows)
        ok = torch.isfinite(x).all() & (berr <= IR_BACKWARD_TOL) & (info == 0)
        x = torch.where(ok, x, torch.zeros((), dtype=F64, device=self.device))
        return Outcome(x, ok, torch.zeros_like(ok), berr, ~ok)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """The cuDSS objects destroyed (a failed destroy raises and stays held: the next
        `close` retries it); every later solve refuses."""
        _release(self.lib, self.device, self._held)
        self._finalizer.detach()
        self._pattern = self._rows = self._values = self._x = self._b = None


class SparseFactors:
    """Chol32IR's held cuDSS factors and fp64 lower-CSR system operations.

    FP64 is created and analysed only at the first fallback. USER_PERM reuses
    fp32's ordering; subsequent warm outers never repeat either analysis.
    """

    keeps_factor = sparse = True

    def __init__(self, n, device):
        self.n, self.device = int(n), torch.device(device)
        self.contexts, self.borrowed = {}, None
        self.free = None

    def prepare(self, *, free):
        if free.dtype != torch.bool or free.shape != (self.n,):
            raise ValueError("SparseFactors: free must be an (n,) bool mask")
        self.free = free

    def check_system(self, csr, rhs):
        if self.free is None:
            raise ValueError("SparseFactors: prepare(free=...) before solve")
        if (
            csr.values.dtype != F64
            or rhs.dtype != F64
            or rhs.shape != (self.n,)
            or csr.rowptr.numel() != self.n + 1
            or rhs.device != csr.values.device
            or self.free.device != rhs.device
        ):
            raise ValueError("SparseFactors: fp64 CSR system and rhs")

    def bind_analysis(self, factor):
        self.borrowed = self.contexts[torch.float32] = factor

    def context(self, csr, dtype):
        if dtype not in self.contexts:
            first = self.contexts.get(torch.float32)
            if first is not None:
                check_capacity(
                    "linear solve",
                    "the deferred sparse fp64 context at first fallback",
                    sum(blocks(b) for _, b in self.buffers(dtype=F64)),
                    self.device,
                    "a smaller problem",
                )
            f = SparseCholesky(self.n, self.device, dtype)
            try:
                f.analyse(
                    csr,
                    ordering=first and first.ordering(),
                    rows=first and first._rows,
                )
            except BaseException:
                f.close()
                raise
            self.contexts[dtype] = f
        return self.contexts[dtype]

    def factor(self, csr, dtype):
        f = self.context(csr, torch.float32)
        f = f if dtype == torch.float32 else self.context(csr, dtype)
        return f, f.factor(csr)

    def refactor(self, csr):
        f = self.contexts[torch.float32]
        return f, int(not f.factored)

    def solve(self, f, rhs):
        return f.substitute(rhs)

    def project(self, v):
        return v if self.free is None else v[self.free]

    def diagonal(self, csr):
        return self.project(csr.values[csr.rowptr[1:].long() - 1])

    def residual(self, csr, x, b):
        return b - matvec(csr, x, self.contexts[torch.float32]._rows)

    def error(self, csr, x, b):
        return jacobi_error(csr, x, b, self.contexts[torch.float32]._rows, self.free)

    def accepted(self, csr, x, b):
        return torch.isfinite(x).all() & (self.error(csr, x, b) <= IR_BACKWARD_TOL)

    def buffers(self, nnz=0, *, dtype=torch.float32):
        return [
            (f"{dtype} {name}", size)
            for name, size in SparseCholesky.buffers(self.n, nnz, self.device, dtype)
            if not (dtype == F64 and name == "entry rows")
        ]

    def made(self, nnz=0):
        # Lower-value scaling, symmetric products, free-column indexing, and the
        # correction vectors can coexist. No O(n^2) allocation or dense retry.
        return [
            ("analyse", [8 * nnz + 32 * self.n]),
            ("corrections and guard", [48 * nnz + 160 * self.n + 16 * 512]),
        ]

    def close(self):
        for f in self.contexts.values():
            if f is not self.borrowed:
                f.close()


def held_bytes(rowptr, col, device, dtype=torch.float32, *, cache=None, bind=None):
    """Analysis allocations and estimated factor peak, charged together at admission.
    With a prepare's cache, bind the very context measured to the policy. A
    standalone query closes its context. A host mirror measures nothing."""
    import hashlib

    device = torch.device(device)
    if device.type != "cuda" or not len(col) or not torch.cuda.is_available():
        return 0
    if bindings() is None:
        return 0
    digest = hashlib.blake2b(np.ascontiguousarray(rowptr), digest_size=16)
    digest.update(np.ascontiguousarray(col))
    key = (device, dtype, len(rowptr), len(col), digest.digest())
    try:
        f = cache.get(key) if cache is not None else None
        if f is None:
            f = _analysed(rowptr, col, device, dtype)
            if f is None:
                return 0
            if cache is None:
                with f:
                    return f.held_bytes
            cache[key] = f
        else:
            f._stream_check()
        bind(f)
        return f.held_bytes
    except torch.OutOfMemoryError as err:
        torch.cuda.empty_cache()
        what = f"cuDSS's analysis of {len(rowptr) - 1} unknowns, {len(col)} entries"
        why = f"the device refused it: {err}"
        at = ("not_built", "device memory", what, why, "provide more free memory")
        raise Refused([Refusal(*at)]) from err


def _analysed(rowptr, col, device, dtype):
    """The live primary context. Numeric factorization supplies the real values."""
    from dsolve.compiler.reduced_csr import LowerCSR

    rows, cols = (torch.tensor(np.asarray(a), device=device) for a in (rowptr, col))
    if rows.device.type != "cuda":
        return None
    f = SparseCholesky(rows.numel() - 1, device, dtype)
    try:
        values = torch.ones(cols.numel(), dtype=dtype, device=device)
        mem = f.analyse(LowerCSR(rows, cols, values))
        # factor() sets the descriptor's values before the next execution.
        if dtype == F64:
            f._values = None
        del values
        f.held_bytes = int(f.allocator.held + mem["device peak"])
        # Until the first factor the context pins these exact allocator blocks
        # beside the live callback allocations. Exclude cached space and peak.
        pinned = (rows, cols, f._x, f._b, f._rows, f._values)
        pointers = {t.data_ptr() for t in pinned if t is not None}
        pointers.update(f.allocator.live)
        live = {
            b["address"]: b["size"]
            for segment in torch.cuda.memory_snapshot(include_traces=False)
            if segment["device"] == f.device.index
            for b in segment["blocks"]
            if b["state"] == "active_allocated"
        }
        f.live_bytes = sum(live[ptr] for ptr in pointers)
        return f
    except BaseException:
        f.close()
        raise
    finally:
        torch.cuda.empty_cache()


__all__ = [
    "PIVOT_EPSILON",
    "QUALIFIED",
    "SparseCholesky",
    "SparseFactors",
    "jacobi_error",
    "backward_error",
    "bindings",
    "held_bytes",
    "lower_rows",
    "matvec",
]
