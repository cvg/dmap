# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The row Refresh and the fused symmetric damping, generated at their plan nodes.

A Refresh whose inputs have not changed since its buffer was last written returns at
once (`Memo`): the plan writes a step hoist's rows at the step and at the candidate
into one buffer (`lower.Streams.hoist`), so the step after an accepted candidate finds
them computed at its values."""

from __future__ import annotations

import torch

from dsolve import expr as ex
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.plan.buffers import BufferSpec, Lifetime
from dsolve.compiler.plan.trace import traced
from dsolve.compiler.kernel.ir import InBind as Bind
from dsolve.solver import lm

from .kernels import Gen


#: the threads of the memo's one program (`memo_ir`) and the rows of a Refresh program
MEMO_BLOCK, REFRESH_BLOCK = 512, 128


def memoized(lifetime: Lifetime, specs) -> bool:
    """Whether a Refresh into a buffer of `lifetime` takes a memo (`Memo`): a buffer
    the steps rewrite (a step's or an outer's) from compared inputs of known words
    (`specs`: their `buffers.BufferSpec`)."""
    steps = lifetime in (Lifetime.STEP, Lifetime.OUTER)
    return steps and bool(specs) and all(map(words, specs))


def compares(words: int, rows: int) -> bool:
    """Whether a memo's Refresh of `rows` rows compares its inputs' `words` 32-bit
    words before it runs, at its launch: where the memo's one program walks at most as
    many words as the Refresh has programs. Else the Refresh takes no memo: the kernel
    without its guard, launched as without the memo. Both kernels and the memo's are
    built at every size (a compiled class serves every scene of it)."""
    return 0 < words * REFRESH_BLOCK <= rows


def refresh_ir(port, active, precision=None, memo=False, runs=False, wide=False):
    """The Refresh of `port`'s rows from the `active` inputs. `memo`: a program
    returns at once where the memo found the inputs of the last write (`Skip` 1)."""
    trace = traced(port.factor)
    params = {"Out": "*f64", "Dest": "*i64", "N": "i32"}
    if memo:
        params["Skip"] = "*i32"
    params.update({f"V{i}": "*f64" for i in active})
    params.update({f"I{i}": "*i64" for i in active})
    if runs:
        for name in ("Dest", *(f"I{i}" for i in active)):
            params["Span" + name] = params["Step" + name] = "i32"

    def index(name):
        o = K.sym("o")
        at = o // K.sym("Span" + name) if runs else o
        start = K.load(K.sym(name) + at, K.sym("m"), 0)
        return start + o * K.sym("Step" + name) if runs else start

    z = Gen(
        "gen_refresh",
        params,
        ("B", *(f"S{i}" for i in active)),
        **({} if precision is None else dict(precision=precision)),
    )
    z.g = trace.valid.g
    if memo:
        z.pre.append(z.kb.nest(K.If(K.eq(K.load(K.sym("Skip")), 1)), [z.kb.ret()]))
    z.lanes(wide=wide)
    replace = {s.id: z.g.const(0.0) for x in trace.ins for s in x.step or ()}
    for i in active:
        x = trace.ins[i]
        z.pre.append(K.Def(f"ix{i}", index(f"I{i}")))
        for j, s in enumerate(x.value):
            name = s.val.replace(".", "_")
            replace[s.id] = z.g.input(name, ("lane",))
            z.kb.bind(
                {
                    name: Bind.load(
                        K.sym(f"V{i}") + K.sym(f"ix{i}") * K.sym(f"S{i}") + j, "m"
                    )
                }
            )
    roots = ex.strip_implicit(ex.replace(list(port.nodes), replace))
    if precision is not None:
        roots = precision.expressions(roots)
    dest = index("Dest")
    for j, v in enumerate(roots):
        z.put("Out", dest * len(roots) + j, v)
    return z.finish()


def memo_ir(n, precision=None):
    """The memo of a Refresh (`Memo`), one program: for each of its `n` compared
    inputs j, its N<j> 32-bit words X<j> against Last[O<j>:] (they differ: d<j>), Last
    := X; Skip = no Force and no word differs (compared by
    words)."""
    params = {f"X{j}": "*i32" for j in range(n)}
    params |= {"Last": "*i32", "Skip": "*i32", "Force": "i32"}
    params |= {f"{p}{j}": "i32" for p in ("N", "O") for j in range(n)}
    z = Gen(
        "gen_refresh_memo",
        params,
        ("B",),
        **({} if precision is None else dict(precision=precision)),
    )
    kb, s = z.kb, K.sym
    z.pre.append(kb.zeros("nd", (s("B"),), "f64"))
    for j in range(n):
        o, m, x, last = (s(f"{p}{j}") for p in ("o", "m", "x", "l"))
        at = s("Last") + s(f"O{j}") + o
        pre = [
            K.Def(f"o{j}", s(f"t{j}") + K.arange(0, s("B"))),
            K.Def(f"m{j}", o < s(f"N{j}")),
            K.Def(f"x{j}", K.load(s(f"X{j}") + o, m, 0)),
            K.Def(f"l{j}", K.load(at, m, 0)),
            K.Def(f"d{j}", (x < last) | (last < x)),
            K.Put(at, x, m),
        ]
        kb.bind({f"d{j}": Bind.var(f"d{j}")})
        d = z.g.input(f"d{j}", ("lane",), kind="b")
        body = [kb.accum("nd", ex.where(d, 1.0, 0.0))]
        z.loops.append(
            kb.loop(f"words{j}", K.Loop(f"t{j}", s(f"N{j}"), 0, s("B")), body, pre)
        )
    skip = K.Def("skip", (s("ndiff") < 0.5) & K.eq(s("Force"), 0))
    z.body += [kb.row_sum("ndiff", "nd", axis=0), kb.layout(skip)]
    z.body.append(kb.layout(K.Put(s("Skip"), s("skip").to("i32"))))
    z.outputs |= {"Last", "Skip"}
    return z.finish()


class Memo:
    """What a refreshed buffer was last computed from (`memo_ir`), in two registry
    buffers made at prepare (`Buffers.own`): its compared inputs' words at the last
    write (`last`) and whether the next launch skips (`skip`, on the device, read by
    `refresh_ir(memo=True)`; zeroed, it runs). Every Refresh writing the buffer shares
    it: the step's and the candidate's write the same rows of the same tables, which
    prepare checks (`admit`). A writer whose output, tables or kernel differ turns it
    off, as does a first launch inside a capture, and every launch then runs.
    `force`: a launch that runs whatever it compares (a phase's first outer,
    `Env.first_outer`: the data rows, never compared, move only at a bind)."""

    def __init__(self, kernel, skip, last):
        self.kernel, self.skip, self.last = kernel, skip, last
        self.mark, self.on, self.at = None, True, None  # (`at`: the output's address)
        self.launched, self.ran = set(), False  # (`ran`: a comparison launched)

    def __capture_children__(self) -> dict:
        """What a capture's inventory reads (`runtime.capture`): its tensors and the
        first writer's output and tables."""
        return dict(last=self.last, skip=self.skip, mark=self.mark)

    def admit(self, mark: tuple) -> None:
        """A writer's output, tables and kernel (`mark`), at its prepare: the memo
        stays on while every writer's equal the first's."""
        if self.mark is None:
            self.mark = mark
        elif not _same(self.mark, mark):
            self.on = False

    def __call__(self, writer, launch, inputs, out, force: bool):
        """`skip` for `writer`'s launch writing `out`, after the comparison of
        `inputs` (tensors), launched as `launch(kernel, grid, **args)`. An output at
        another address than the last launch's runs. Nothing is made: the inputs'
        words are views of them."""
        if writer not in self.launched:
            self.launched.add(writer)
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                self.on = False  # (a capture records no comparison it did not see)
        if self.on:
            fit = all(t.element_size() in (4, 8) and t.is_contiguous() for t in inputs)
            words = [t.reshape(-1).view(torch.int32) for t in inputs] if fit else ()
            self.on = fit and sum(w.numel() for w in words) == self.last.numel()
        if not self.on:
            if self.ran:  # (else `skip` holds its 0)
                self.skip.zero_()
                self.ran = False
            return self.skip
        self.ran = True
        force = force or out.data_ptr() != self.at
        self.at = out.data_ptr()
        args = dict(Last=self.last, Skip=self.skip, Force=int(force), B=MEMO_BLOCK)
        at = 0
        for j, w in enumerate(words):
            args |= {f"X{j}": w, f"N{j}": w.numel(), f"O{j}": at}
            at += w.numel()
        launch(self.kernel, (1,), **args)
        return self.skip


def compared(gathers, active, data) -> list:
    """The indices of a Refresh's `active` inputs its memo compares: all but its
    data rows (`data`: the ports of those), which move only at a bind."""
    return [i for i in active if not isinstance(gathers[i].buffer.port, data)]


_COMPARED = frozenset({"float32", "int32", "float64", "int64"})


def words(spec: BufferSpec) -> int:
    """Registered 32-bit words, zero for dtypes the memo cannot compare."""
    return spec.nbytes // 4 if spec.dtype in _COMPARED else 0


def _same(a, b) -> bool:
    """Whether two writers' marks (`Memo.admit`) are equal: their tensors by value,
    read at prepare (a meta tensor, a dry prepare's, by identity alone)."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if torch.is_tensor(x) or torch.is_tensor(y):
            ok = torch.is_tensor(x) and torch.is_tensor(y)
            ok = ok and (x is y or (x.shape == y.shape and x.dtype == y.dtype))
            real = ok and not (x.is_meta or y.is_meta)
            if not (ok and (x is y or (real and bool(torch.equal(x, y))))):
                return False
        elif x is not y and x != y:
            return False
    return True


def damp_ir(solver, vector=False):
    z = Gen(
        "gen_damp",
        dict(
            H="*f64",
            Diag="*f64",
            Scale="*f64",
            Mu="*f64",
            Land="*i1",
            S="*f64",
            D="*f64",
            N="i32",
        ),
        ("B",),
    )
    z.pre += [
        K.Def("o", K.program_id(0) * K.sym("B") + K.arange(0, K.sym("B"))),
        K.Def("m", K.sym("o") < K.sym("N") * K.sym("N")),
        K.Def("r", K.sym("o") // K.sym("N")),
        K.Def("c", K.sym("o") % K.sym("N")),
    ]
    o, r, c = K.sym("o"), K.sym("r"), K.sym("c")
    h, ht = z.read("h", "H", o), z.read("ht", "H", c * K.sym("N") + r)
    diag, scale = z.read("diag", "Diag", r), z.read("scale", "Scale", r)
    mu, land = z.read("mu", "Mu", K.const(0), None), z.read("land", "Land", r)
    ops = lm.DampingOps(ex.sqrt, ex.maximum, ex.minimum)
    s = lm.jacobi_scale(scale, ops) if solver.jacobi_scaling else 1.0
    lo, hi = lm.diagonal_bounds(s, solver.min_lm_diagonal, solver.max_lm_diagonal)
    d = lm.damping(diag, lo, hi, mu, ops) + ex.where(
        land, solver.landmark_damping * diag, 0.0
    )
    if vector:
        z.pre[1:4] = [K.Def("m", o < K.sym("N")), K.Def("r", o), K.Def("c", o)]
    z.pre.append(K.Def("diagonal", K.eq(r, c)))
    eq = z.var("diagonal")
    if not vector:
        z.put("S", o, 0.5 * (h + ht) + ex.where(eq, d, 0.0))
    z.put("D", r, d, K.sym("m") & K.eq(r, c))
    return z.finish()
