# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A map table constructed from owned runs of equal row indices."""

from __future__ import annotations

import numpy as np

#: `distinct`'s bitmap spans at most this many entries a value (else it sorts them)
SPAN = 4


def distinct(values) -> bool:
    """Whether the integers `values` are pairwise distinct: one pass where they
    increase (a translated table's usual order), else a bitmap (`SPAN`), else a sort."""
    v = np.asarray(values)
    if v.dtype.kind not in "iu":  # (no index table: `ir.inputs` refuses it by name)
        return False
    if len(v) < 2 or bool(np.all(v[1:] > v[:-1])):
        return True
    low, high = int(v.min()), int(v.max())
    if high - low >= SPAN * len(v) + (1 << 16):
        return len(np.unique(v)) == len(v)
    seen = np.zeros(high - low + 1, np.bool_)
    seen[v - low if low else v] = True
    return int(np.count_nonzero(seen)) == len(v)


class Runs(np.ndarray):
    """Runs and their expanded table, constructed together from integer inputs."""

    def __new__(cls, values, lengths):
        values, lengths = np.asarray(values), np.asarray(lengths)
        if (
            values.ndim != 1
            or values.shape != lengths.shape
            or any(a.dtype.kind not in "iu" for a in (values, lengths))
            or any(
                a.size and a.max() > np.iinfo(np.int64).max for a in (values, lengths)
            )
            or np.any(lengths < 0)
        ):
            raise ValueError("runs require int64 values and nonnegative lengths")
        keep = lengths > 0
        values, lengths = values[keep].astype(np.int64), lengths[keep].astype(np.int64)
        start = np.cumsum(lengths) - lengths
        return cls.from_table(
            np.repeat(values, lengths), lambda _: (start, values, lengths)
        )

    @classmethod
    def from_table(cls, source, runs, *, storage=None):
        """Own a header and runs, sharing only bytes certified by the table owner.

        Without certified immutable storage, copy the current interpretation.
        """
        source = np.asarray(source)
        if source.ndim != 1 or source.dtype != np.int64:
            raise ValueError("run tables require one-dimensional int64 rows")
        facts = runs(source)
        table = (
            np.frombuffer(
                source.tobytes() if storage is None else storage, source.dtype
            )
            .reshape(source.shape)
            .view(cls)
        )
        table._runs = tuple(a.tobytes() for a in facts)
        table._metadata = table.shape, table.strides, table.dtype, table.ctypes.data
        return table

    def __array_finalize__(self, source):
        if isinstance(source, Runs) and np.shares_memory(self, source):
            self.__dict__.update(source.__dict__)

    def _trusted(self) -> bool:
        """Whether this is the original interpretation of the immutable table."""
        here = self.shape, self.strides, self.dtype, self.ctypes.data
        return self.__dict__.get("_metadata") == here

    def runs(self):
        """Run facts only on the original interpretation of the immutable table."""
        if self._trusted():
            return tuple(np.frombuffer(a, np.int64) for a in self._runs)
        table = np.asarray(self).reshape(-1)
        start = np.r_[0, np.flatnonzero(table[1:] != table[:-1]) + 1][: len(table)]
        return start, table[start], np.diff(np.r_[start, len(table)])

    def distinct(self) -> bool:
        """Whether the entries are pairwise distinct: each run one entry long, their
        values distinct (`distinct`), once per table (another interpretation: again)."""
        if "_distinct" in self.__dict__ and self._trusted():
            return self._distinct
        _, values, _ = self.runs()
        out = len(values) == len(self) and distinct(values)
        if self._trusted():
            self._distinct = out
        return out
