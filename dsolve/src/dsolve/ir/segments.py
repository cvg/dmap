# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A table that is an expansion of run facts, kept as those facts: the segment form.

    Segments(starts, A, B, W, C, T, off)
        the table of `starts[-1]` entries whose positions `starts[g] <= p <
        starts[g + 1]` are segment g, whole blocks of `W[g]` entries. With
        q = p - starts[g], the block i = q // W[g] and the place j = q % W[g]:

            value(p) = A[g] + B[g] * i + C[g] * j + T[off[g] + j]

        (`T`, `off`: each segment's own `W[g]` terms, or None for none). The facts
        are flat int64 arrays, an entry a segment, read on the host. A form of
        positions is made so: its values and its evaluators' fit as positions do
    Segments.of(...)                the form of the facts given, or None where a
                                    value or an intermediate of its evaluators
                                    would pass int64 (`_fits`): the entry of a form
                                    of a table's values
    pieces(lengths, first, step)    the form of affine pieces (W = 1 each), or None
    form_of(x)                      `x` where it is a form, else None: the one test
    whole(x, dtype)                 a form's table as an array of the caller's own,
                                    not kept, and `x` itself where it is no form:
                                    the one way to an array for a reader of arrays
    at(t, p)                        the values of a registered table `t` (a tensor,
                                    or a host form) on the host, at the positions `p`
                                    or all of them (None: `whole`)
    form.at(p, out)                 its values at the positions `p` written into the
                                    host array `out`, and returned (`values`: the
                                    formula at any positions)
    form.fill(xp, out, lo)          the values of [lo, lo + len(out)) written into
                                    `out` where it lies, and returned (`xp`: numpy,
                                    the formula a chunk at a time, or torch, which
                                    allocates nothing there)
    form.bounds()                   its least and greatest value, from the facts
    form.key                        a digest of the facts: one for equal tables of
                                    affine pieces however they are cut, and for
                                    equal facts of the others
    form.through(table)             `table[form]` as a form, where it holds one,
                                    else None

A form is a value of its own kind and no array: it implements no array protocol
(numpy's conversion, an index, an iteration and a ufunc each raise a TypeError), so
one that reaches a reader of arrays fails at its first use. It holds its read-only
facts and nothing else, and its numbers leave through `at`, `fill` and `whole`. The
work is in the facts' size and the blocks' widths, never in the table's, but for
`fill`.
"""

from __future__ import annotations

from hashlib import blake2b

import numpy as np

from dsolve.ir.shared import Made

CHUNK = 1 << 20  # the entries a check reads at a time (`plan.buffers`)


def values(facts, p):
    """The form's values at the positions `p` (module docstring), on the host."""
    starts, A, B, W, C, T, off = facts
    g = np.searchsorted(starts, p, side="right") - 1
    q = p - starts[g]
    w = W[g]
    i = q // w
    j = q - i * w
    v = A[g] + B[g] * i + C[g] * j
    return v if T is None else v + T[off[g] + j]


def _line(xp, o, first: int, step: int) -> None:
    """`o` written with `first + step * k` at its places k (`Segments.fill`)."""
    if step and len(o):
        xp.arange(first, first + step * len(o), step, out=o)
    elif len(o):
        o.fill_(first)


def _rows(dst, s, q: int, a: int, b: int, c: int, w: int) -> None:
    """`s` copied to `dst`'s rows a + b * i + c * j of the places q + k = i * w + j
    (`Segments.place`): a block's head, the whole blocks, a block's tail, each one
    strided view of `dst` (steps b and c not below 0)."""
    (i, j), head = divmod(q, w), min(len(s), -q % w)
    n, i1 = (len(s) - head) // w, i + (head > 0)
    parts = [(0, a + b * i + c * j, 1, head), (head, a + b * i1, n, w)]
    parts += [(head + n * w, a + b * (i1 + n), 1, len(s) - head - n * w)]
    for k, v, m, u in parts:  # (m blocks of u rows from row v on, from s[k])
        if m * u:
            _blocks(dst, s[k : k + m * u].unflatten(0, (m, u)), v, b, c)


def _blocks(dst, rows, v, b, c):
    rs = dst.stride(0)
    step = b * rs, c * rs, *dst.stride()[1:]
    size = (*rows.shape[:2], *dst.shape[1:])
    view = dst.as_strided(size, step, dst.storage_offset() + v * rs)
    view.copy_(rows)


def pieces(lengths, first, step=0) -> Segments | None:
    """The form of affine pieces: piece g is `first[g] + step[g] * q` over its
    `lengths[g]` entries (`Segments.of`)."""
    lengths = np.asarray(lengths, np.int64).reshape(-1)
    starts = np.concatenate([[0], np.cumsum(lengths)])
    step = np.broadcast_to(np.asarray(step, np.int64), lengths.shape)
    return Segments.of(starts, first, step)


def form_of(x) -> Segments | None:
    """`x` where it is a form (a subclass's too), else None."""
    return x if isinstance(x, Segments) else None


def whole(x, dtype="int64"):
    """The table of `x` where it is a form, as a host array of `dtype` that is the
    caller's own (not kept): what a reader of arrays is handed. `x` itself else."""
    form = form_of(x)
    return x if form is None else form.fill(np, np.empty(form.size, dtype))


def at(t, p=None):
    """The values of a table `t` on the host, at the positions `p` or all of them
    (None): a host form's off its facts, a tensor's of its host copy (`Buffers.table`,
    `forms`), an array's, a held value's (`shared.Made`). The one reader."""
    t = t.value if type(t) is Made else t
    if p is not None:  # (positions as NumPy reads them: a truth mask selects)
        p = np.asarray(p)
        p = np.flatnonzero(p) if p.dtype == bool else p
        if p.size and p.dtype.kind not in "iu":
            raise IndexError(f"a table's positions are integers, not {p.dtype}")
        p = p.astype(np.int64)
    if (form := form_of(t)) is None:
        t = t.cpu().numpy() if hasattr(t, "cpu") else np.asarray(t)
        return t if p is None else t[p]
    return whole(form) if p is None else form.at(p, np.empty(p.shape, np.int64))


class Segments:
    """A table as its run facts (module docstring), read-only: nothing else held."""

    __slots__ = ("facts", "size")
    dtype = np.dtype("int64")
    pure = True  # (its constructor reads its arguments alone: `shared.producer`)
    __array_ufunc__ = None  # (numpy's: no ufunc reads a form, its operators either)

    def __init__(self, starts, A, B=None, W=None, C=None, T=None, off=None):
        def flat(x, fill=0):
            x = np.asarray(np.full(count, fill) if x is None else x)
            if x.size and x.dtype.kind not in "iu":
                raise ValueError(f"facts of {x.dtype}: a form's are integers")
            return x.astype(np.int64).reshape(-1)

        count = np.size(A)
        starts, A, B, W, C = flat(starts), flat(A), flat(B), flat(W, 1), flat(C)
        n = np.diff(starts)
        sized = len(starts) == count + 1 == len(B) + 1 == len(W) + 1 == len(C) + 1
        sized = sized and (T is None or np.size(off) == count)
        sized = sized and not starts[0] and (n >= 0).all() and (W[n > 0] > 0).all()
        W = np.where(n > 0, W, 1) if sized else W  # (no width of an empty one is read)
        if not sized or (n % W).any():
            raise ValueError("segments of whole blocks, a row of facts each")
        if (T is None) != (off is None):
            raise ValueError("a segment's terms are a list and where it begins")
        full = n > 0  # (an empty segment holds no position)
        starts = np.concatenate([[0], np.cumsum(n[full])])
        A, W, C = A[full], W[full], C[full]
        B = np.where(n[full] == W, 0, B[full])  # (one block takes no step)
        if T is not None:
            T, off = flat(T), flat(off)[full]
            if (off < 0).any() or (off + W > len(T)).any():
                raise ValueError("a segment's terms lie outside the list")
        self.facts = (starts, A, B, W, C, T, off)
        for a in self.facts:
            if a is not None:
                a.setflags(write=False)
        self.size = int(starts[-1])

    @classmethod
    def of(cls, *facts) -> Segments | None:
        """The form of `facts` (`Segments`), or None where it does not fit int64."""
        form = cls(*facts)
        return form if form._fits() else None

    def _fits(self) -> bool:
        """Whether every value and every intermediate of the evaluators fits int64
        (`values`, `fill`, `bounds`, `through`: a sum of some of A, B * i, C * j and a
        term, i at most a block past a segment's last, j a place past its last):
        their magnitudes' sum does, in floats where that settles it (below 2^62),
        else in Python integers."""
        starts, A, B, W, C, T, off = self.facts
        n, first = np.diff(starts) // W + 1, np.cumsum(W) - W

        def most(a, b, c, w, n, t):
            return abs(a) + abs(b) * n + abs(c) * (w + 1) + t

        f, g, t = (lambda x: x.astype(float)), np.repeat(np.arange(len(W)), W), 0.0
        if T is not None and len(g):  # (each segment's largest term)
            terms = np.abs(f(T[off[g] + np.arange(len(g)) - first[g]]))
            t = np.maximum.reduceat(terms, first)
        for k in np.flatnonzero(most(f(A), f(B), f(C), f(W), f(n), t) >= 2.0**62):
            a, b, c, w, m = (int(x[k]) for x in (A, B, C, W, n))
            ts = () if T is None else T[off[k] : off[k] + w].tolist()
            if most(a, b, c, w, m, max(map(abs, ts), default=0)) >= 2**63:
                return False
        return True

    def __len__(self) -> int:
        return self.size

    def __array__(self, *_, **__):  # (numpy's conversion, and DLPack's for torch)
        raise TypeError("a form is no array: read it by `at`, `fill` or `whole`")

    __dlpack__ = __dlpack_device__ = __array__

    def at(self, p, out) -> np.ndarray:
        """`out` written with the values at the positions `p` (integers of the
        table's range, its shape), and returned."""
        p = np.asarray(p)
        if p.dtype.kind not in "iu":
            raise IndexError(f"positions of {p.dtype}: integers index a table")
        if p.size and not 0 <= int(p.min()) <= int(p.max()) < self.size:
            raise IndexError(f"positions outside the table's {self.size} entries")
        out[...] = values(self.facts, p.astype(np.int64, copy=False))
        return out

    def _blocks(self):
        """Combine equal-length affine pieces into blocks for a whole-table fill.
        Between changes of stride the first values form an arithmetic progression.
        Keep the original facts for any other reader, including partial fills.
        """
        starts, A, B, W, _, T, off = self.facts
        if len(A) < 2 or not (W == 1).all() or not (B == B[0]).all():
            return self
        width = starts[1]
        if not (np.diff(starts) == width).all():
            return self
        first = A if T is None else A + T[off]
        step = np.diff(first)
        cut = np.r_[0, 1 + np.flatnonzero(step[1:] != step[:-1])]
        if len(cut) * 2 > len(A):
            return self
        # The block evaluator uses the flat position and row stride in the
        # output dtype. Stay with pieces beyond the range of a narrow index.
        if self.size >= 2**31 or first.min() < 0 or first.max() >= 2**31:
            return self
        return Segments(
            np.r_[starts[cut], self.size],
            first[cut],
            step[cut],
            np.full_like(cut, width),
            B[cut],
        )

    def fill(self, xp, out, lo: int = 0):
        """`out` (an array of `xp`, in its dtype) written with the values at [lo, lo
        + len(out)) where it lies, and returned. numpy's: the formula a chunk of
        positions at a time. torch's: nothing is allocated there, a segment met at a
        time (`_segment`), its facts read on the host."""
        hi, base = lo + len(out), lo
        if not 0 <= lo <= hi <= self.size:
            raise IndexError(f"[{lo}, {hi}) outside the table's {self.size} entries")
        if xp is np:
            for s in range(lo, hi, CHUNK):
                part = np.arange(s, min(hi, s + CHUNK))
                out[s - base : s - base + len(part)] = values(self.facts, part)
            return out
        form = self._blocks() if len(out) == self.size else self
        starts = form.facts[0]
        g = int(np.searchsorted(starts, lo, side="right")) - 1
        while lo < hi:
            end = min(hi, int(starts[g + 1]))
            form._segment(xp, out[lo - base : end - base], g, lo - int(starts[g]))
            lo, g = end, g + 1
        return out

    def place(self, xp, dst, src, lo: int, at) -> None:
        """torch's `dst.index_copy_(0, v, src)` of `v` the values at [lo, lo +
        len(src)), with no index: a segment met at a time by at most three copies into
        strided views of `dst` (a block's head, the whole blocks, a block's tail)
        where its values are a view's rows (no terms but a piece's, no step below 0),
        else by its values written into `at` (room for as many, `_segment`)."""
        starts, A, B, W, C, T, off = self.facts
        if src.ndim == dst.ndim + 2:
            # One strided grid per whole segment, axes (block, place).
            n, m, w = src.shape[:3]
            g = int(np.searchsorted(starts, lo))
            part = slice(g, g + n)
            if (
                T is None
                and np.array_equal(starts[g : g + n + 1], lo + np.arange(n + 1) * m * w)
                and (W[part] == w).all()
                and (B[part] >= 0).all()
                and (C[part] >= 0).all()
            ):
                for j, rows in enumerate(src.unbind(), g):
                    _blocks(dst, rows, int(A[j]), int(B[j]), int(C[j]))
                return
            src = src.flatten(0, 2)
        hi, base = lo + len(src), lo
        if not 0 <= lo <= hi <= self.size:
            raise IndexError(f"[{lo}, {hi}) outside the table's {self.size} entries")
        g = int(np.searchsorted(starts, lo, side="right")) - 1
        while lo < hi:
            end, q = min(hi, int(starts[g + 1])), lo - int(starts[g])
            s, lo = src[lo - base : end - base], end
            a, b, c, w = (int(f[g]) for f in (A, B, C, W))
            if b < 0 or c < 0 or (T is not None and w > 1):
                self._segment(xp, at[: len(s)], g, q)
                dst.index_copy_(0, at[: len(s)], s)
            else:  # (a piece's one term in its first value)
                _rows(dst, s, q, a + (0 if T is None else int(T[off[g]])), b, c, w)
            g += 1

    def _segment(self, xp, o, g: int, q: int) -> None:
        """Segment `g`'s values from its place `q` on, as many as `o` holds (`fill`).
        A piece is an `arange` into `o`, and so are a block's places where it has no
        terms (else they are copied in). Whole blocks: the `arange` of their places,
        a row's first place made the row's number, the first block's other places
        added to it times the step over every other row, then each first value."""
        _, A, B, W, C, T, off = self.facts
        a, b, c, w = int(A[g]), int(B[g]), int(C[g]), int(W[g])
        t = None if T is None else T[off[g] : off[g] + w]
        first = a + (0 if t is None else int(t[0]))  # (block 0's first value)
        if w == 1:
            return _line(xp, o, first + b * q, b)

        def block(o, i, j):  # (block i's places from j on, as many as `o` holds)
            if t is None or not len(o):
                return _line(xp, o, a + b * i + c * j, c)
            k = np.arange(j, j + len(o))
            o.copy_(xp.from_numpy(a + b * i + c * k + t[k]))

        i, j = divmod(q, w)
        head = min(len(o), (w - j) % w)
        block(o[:head], i, j)
        i, n = i + (head > 0), (len(o) - head) // w
        if n:
            grid = o[head : head + n * w].view(n, w)
            xp.arange(0, n * w, out=grid.view(-1))
            row = grid[:, :1].div_(w, rounding_mode="floor")  # (each row's number)
            block(grid[0, 1:], i, 1)
            xp.add(grid[:1, 1:], row[1:], alpha=b, out=grid[1:, 1:])
            row.mul_(b).add_(first + b * i)
        block(o[head + n * w :], i + n, 0)

    def _places(self) -> tuple:
        """(each segment's terms by the place, `C * j + T[off + j]`, a segment's
        after another's; where each segment's begin; the segment of each)."""
        _, _, _, W, C, T, off = self.facts
        if (W == 1).all():
            g = np.arange(len(W))
            return (np.zeros_like(W) if T is None else T[off]), g, g
        first = np.cumsum(W) - W
        g = np.repeat(np.arange(len(W)), W)
        j = np.arange(len(g)) - first[g]
        return C[g] * j + (0 if T is None else T[off[g] + j]), first, g

    def bounds(self) -> tuple:
        """(the least value, the greatest), exact, (0, 0) of an empty table."""
        starts, A, B, W = self.facts[:4]
        if not len(A):
            return 0, 0
        terms, first, _ = self._places()
        by_block = B * (np.diff(starts) // W - 1)
        low = A + np.minimum(by_block, 0) + np.minimum.reduceat(terms, first)
        high = A + np.maximum(by_block, 0) + np.maximum.reduceat(terms, first)
        return int(low.min()), int(high.max())

    @property
    def key(self) -> bytes:
        """A digest of the facts (module docstring): a segment that is affine in its
        positions counts as a piece, and a table of pieces is keyed by its runs of
        equal differences, which no cut of it into pieces changes."""
        starts, A, B, W = self.facts[:4]
        if not len(A):
            return blake2b(b"pieces of none").digest()
        n, (terms, first, g) = np.diff(starts), self._places()
        base, terms = A + terms[first], terms - terms[first][g]
        slope = np.where(W > 1, terms[np.minimum(first + 1, len(terms) - 1)], B)
        j = np.arange(len(g)) - first[g]
        affine = np.logical_and.reduceat(terms == (slope * (W > 1))[g] * j, first)
        affine &= (W == 1) | (n == W) | (B == slope * W)
        if not affine.all():
            facts = (starts, base, B, W, terms)
            return blake2b(b"blocks" + b"".join(a.tobytes() for a in facts)).digest()
        steps = np.empty(2 * len(A) - 1, np.int64)
        steps[0::2], steps[1::2] = slope, base[1:] - (base + slope * (n - 1))[:-1]
        counts = np.ones(len(steps), np.int64)
        counts[0::2] = n - 1
        steps, counts = steps[counts > 0], counts[counts > 0]
        cut = np.flatnonzero(np.r_[True, steps[1:] != steps[:-1]])[: len(steps)]
        counts = np.add.reduceat(counts, cut) if len(cut) else counts
        facts = (np.array([self.size, base[0]]), steps[cut], counts)
        return blake2b(b"pieces" + b"".join(a.tobytes() for a in facts)).digest()

    def through(self, table) -> Segments | None:
        """`table[form]`, the table (a signed int64 array of one axis, or a form)
        read at this form's values, as a form: where no value depends on its block
        (`table` is read once a place), and where `table` is a form one segment of
        which holds each segment's values, a step of whole blocks of it apart (one
        place of it). Else None: `table` is read at the form's table (`whole`)."""
        starts, A, B, W, C, T, _ = self.facts
        form = form_of(table)
        if form is None and (table.dtype != np.int64 or np.ndim(table) != 1):
            return None
        if not B.any():
            terms, first, g = self._places()
            p = A[g] + terms
            read = table[p] if form is None else form.at(p, np.empty_like(p))
            return Segments.of(starts, 0 * A, None, W, None, read, first)
        if form is not None and T is None and not C.any() and len(A):
            ends = A + B * (np.diff(starts) // W - 1)
            low, high = np.minimum(A, ends), np.maximum(A, ends)
            ts, _, tB, tW = form.facts[:4]
            g = np.searchsorted(ts, low, side="right") - 1
            held = (low >= 0).all() and (high < form.size).all()
            if held and ((high < ts[g + 1]) & (B % tW[g] == 0)).all():
                first = form.at(A, np.empty_like(A))
                return Segments.of(starts, first, B // tW[g] * tB[g], W)
        return None
