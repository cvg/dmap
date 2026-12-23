# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Incidence: which observations a factor family has, and the per-observation indices
its refs use.

- `Star(landmark, edges)`: every landmark of host view i is observed in every target
  view j of an edge (i, j). The dense BA's shape: a landmark is a host pixel's depth, an
  edge a matched view pair.
- `Star.hosts_only()`: one observation per landmark, by its own host (the depth prior's
  shape).
- `Tracks(landmark, landmark_index, indices, injective=())`: observation o sees
  landmark row landmark_index[o], with the named per-observation index tables
  indices[name][o] (e.g. "image"; not COLMAP's frames) (sparse BA's shape);
  `injective` the names of those its recipe declares injective (trusted: the default
  path does not check the declaration, and a false one gives a wrong result).
- `NoLandmark(count)`: `count` observations touching only retained variables (pose
  priors, scale ties).

Observation order (what a family's data arrays follow): a Star's observations are
landmark-major, and within one landmark the host's edges in the order `edges` lists
them; `hosts_only` has one observation per landmark, in landmark order; Tracks and
NoLandmark in their own order.

An `Index` names, per observation, a row of a family: a base index of the incidence
(`host`, `target`, `landmark`, `row`, a named index of Tracks) followed by table lookups
(`map`). Sharing is indexing: `cam[obs.host.map(camera_of_view)]`, and a datum's rows
are shared the same way: `(table, index)` (`Indexed`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from dsolve.errors import Collector, refuse_setting

from . import _arrays as A


@dataclass(frozen=True)
class Rows:
    """A datum or weight supplied by source at load. Give one row's shape and
    float dtype. Problem.add prefixes the observation count of its incidence.
    """

    shape: tuple
    dtype: object

    def __post_init__(self):
        name = str(self.dtype).removeprefix("torch.")
        try:
            kind = np.dtype(name if name.startswith("float") else self.dtype)
            shape = tuple(self.shape)
        except (TypeError, ValueError) as e:
            raise refuse_setting(
                "Rows",
                repr(self),
                str(e),
                'give a row shape and dtype like (2,), "float32"',
            ) from e
        object.__setattr__(self, "dtype", kind)
        object.__setattr__(self, "shape", shape)


@dataclass(frozen=True)
class ComputedRows:
    """Observation rows formed from a stored row and a camera role's image extent."""

    rows: object
    leaf: str
    units: str
    stored_dtype: str
    extent_role: str
    result_units: str
    result_dtype: str
    fn: object
    result_range: tuple | None = None

    @property
    def formula(self):
        from dsolve.expr import Graph, digest

        g = Graph()
        u, size = ([g.input(f"{name}{i}") for i in range(2)] for name in ("u", "size"))
        return digest(self.fn(u, size))


class Index:
    """A per-observation row index into a family: `base` of `incidence`, then each table
    of `tables` looked up in turn. `level`: the loop it varies over (a Star's host index
    is constant per landmark, its target per edge)."""

    def __init__(self, incidence, base: str, tables: tuple = ()):
        self.incidence, self.base, self.tables = incidence, base, tuple(tables)

    def map(self, table) -> "Index":
        """The index looked up through `table` (an integer array: table[i] is the row
        for base value i)."""
        return Index(self.incidence, self.base, self.tables + (table,))

    @property
    def level(self) -> tuple:
        return self.incidence.level_of(self.base)

    def base_values(self) -> np.ndarray:
        """The base index's values before the per-observation expansion, each at least
        once (a Star's host: per run of one host's landmarks, then per edge; target: per
        edge), as NumPy."""
        return self.incidence.base_values(self.base)

    def observed(self) -> np.ndarray:
        """The rows the observations reach, tables applied, each at least once,
        unsorted (`observed_rows` before its np.unique): enough for an any() over
        them."""
        v = self.incidence.observed_values(self.base)
        for t in self.tables:
            v = A.host(t).astype(np.int64)[v]
        return v

    def observed_rows(self) -> np.ndarray:
        """The distinct rows the observations reach, sorted, tables applied:
        np.unique(resolve()) without the per-observation expansion (a Star's host and
        target values per run of landmarks and per edge)."""
        return np.unique(self.observed())

    def resolve(self) -> np.ndarray:
        """The row index per observation (NumPy int64), tables applied."""
        v = self.incidence.per_observation(self.base)
        for t in self.tables:
            v = A.host(t).astype(np.int64)[v]
        return v

    def check(self, count: int, where: str, out: Collector) -> None:
        """Refusals for a base the incidence lacks, for tables that are not 1-D integer
        arrays or do not cover the base's values, and for rows outside [0, count) (the
        referenced family's row count)."""
        if self.base not in self.incidence.bases:
            out.add(
                "index",
                where,
                f"base {self.base!r}",
                f"a {self.incidence.kind} index's base is one of "
                f"{list(self.incidence.bases)}",
                "index with the incidence's own indices (obs.host, obs.indices[...])",
            )
            return
        v = self.base_values()
        for k, t in enumerate(self.tables):
            if not A.is_array(t) or A.dtype_kind(t) != "int" or len(A.shape(t)) != 1:
                out.add(
                    "index",
                    where,
                    f"map table {k}: {A.describe(t)}",
                    "a map table is a 1-D integer array",
                    "pass an integer array indexed by the base index",
                )
                return
            if v.size and (v.min() < 0 or v.max() >= A.shape(t)[0]):
                out.add(
                    "index",
                    where,
                    f"map table {k} of length {A.shape(t)[0]}",
                    f"the index reaches rows {v.min()}..{v.max()}",
                    "give the table one entry per base value",
                )
                return
            v = A.host(t).astype(np.int64)[v]
        if v.size and (v.min() < 0 or v.max() >= count):
            out.add(
                "index",
                where,
                f"rows {v.min()}..{v.max()}",
                f"the family has {count} rows",
                "index rows in [0, count)",
            )


class Indexed(NamedTuple):
    """A datum given as the rows of `table` and an `Index` naming each observation's row
    (`Problem.add(data={name: (table, index)})`: the constant points of
    `fixed_point_reprojection` per point), standing for the per-observation array
    `expand()`."""

    table: object
    index: Index

    def expand(self, table=None) -> np.ndarray:
        """The per-observation array (NumPy): `table` (None: its own) at each
        observation's row."""
        return A.host(self.table if table is None else table)[self.index.resolve()]


class PerObservation:
    """A number per observation that the incidence derives (`Star.views_per_host`), as
    coeff * q ** power; usable in a weight: `1.0 / obs.views_per_host`."""

    def __init__(self, incidence, name: str, power: int = 1, coeff: float = 1.0):
        self.incidence, self.name, self.power, self.coeff = (
            incidence,
            name,
            int(power),
            float(coeff),
        )

    def __rtruediv__(self, c):
        return PerObservation(
            self.incidence, self.name, -self.power, float(c) / self.coeff
        )

    def __mul__(self, c):
        return PerObservation(
            self.incidence, self.name, self.power, self.coeff * float(c)
        )

    __rmul__ = __mul__

    def resolve(self) -> np.ndarray:
        q = self.incidence.quantity(self.name).astype(np.float64)
        return self.coeff * q**self.power

    def per_landmark(self) -> np.ndarray:
        """Its value per landmark, where every observation of a landmark has one (the
        incidence's `landmark_quantity`), 1 for a landmark with no observation."""
        q = self.incidence.landmark_quantity(self.name).astype(np.float64)
        with np.errstate(divide="ignore"):
            return np.where(q > 0, self.coeff * q**self.power, 1.0)

    def describe(self) -> dict:
        return {"quantity": self.name, "power": self.power, "coeff": self.coeff}


def _check_int_array(
    x, name: str, ndim: int, out: Collector, width: int | None = None
) -> bool:
    if (
        not A.is_array(x)
        or A.dtype_kind(x) != "int"
        or len(A.shape(x)) != ndim
        or (width is not None and A.shape(x)[1] != width)
    ):
        want = (
            f"({'N' if ndim == 1 else 'E'}{', ' + str(width) if width else ''}) "
            "integer array"
        )
        out.add(
            "index", name, A.describe(x), f"{name} must be a {want}", f"pass a {want}"
        )
        return False
    return True


class Star:
    """Every landmark of host view i observed in every target view j of an edge (i, j)
    of `edges` (E, 2). The landmark family must name each landmark's host view
    (`Problem.landmarks(host=...)`). Indices: `host`, `target`, `landmark_index`;
    `views_per_host`: the host's edge count V (the dense weight's 1 / V). `only_hosts`:
    whether this is the `hosts_only()` incidence (the method makes it; `describe()`
    serializes it as "hosts_only")."""

    kind = "Star"

    def __init__(self, landmark, edges=None, *, _only_hosts: bool = False):
        out = Collector()
        self.landmark, self.edges, self.only_hosts = landmark, edges, bool(_only_hosts)
        if landmark.host is None:
            out.add(
                "landmark",
                f"Star({landmark.name})",
                "a Star over a landmark family without hosts",
                "a Star observes each landmark from its host view",
                "pass host= to Problem.landmarks",
            )
        if not self.only_hosts and _check_int_array(
            edges, f"Star({landmark.name}).edges", 2, out, width=2
        ):
            e = A.host(edges)
            if e.size and e.min() < 0:
                out.add(
                    "index",
                    f"Star({landmark.name}).edges",
                    "negative view indices",
                    "views are rows >= 0",
                    "pass view indices >= 0",
                )
            elif e.size and (e[:, 0] == e[:, 1]).any():
                out.add(
                    "index",
                    f"Star({landmark.name}).edges",
                    "an edge (i, i)",
                    "a view does not observe itself",
                    "drop self edges",
                )
            elif len(np.unique(e, axis=0)) != len(e):
                out.add(
                    "index",
                    f"Star({landmark.name}).edges",
                    "a repeated edge",
                    "a repeated edge counts its observations twice",
                    "list each edge once",
                )
        out.raise_any()
        # plain arrays: no reference back to the incidence
        self._obs = self._ranges = None
        self._src = (landmark.host, edges)

    #: what the cached structure was computed from (`_fresh`); None: a StarStructure,
    #: whose structure is its own immutable fields
    _src = None

    def _fresh(self) -> None:
        """The cached structure dropped when `landmark.host` or `edges` was replaced
        since (each a structure input: the next compile reads the new one)."""
        src = (self.landmark.host, self.edges)
        if self._src is not None and (
            src[0] is not self._src[0] or src[1] is not self._src[1]
        ):
            self._obs = self._ranges = None
            self._src = src

    @property
    def host(self):
        return Index(self, "host")

    @property
    def landmark_index(self):
        return Index(self, "landmark")

    @property
    def target(self):
        if self.only_hosts:
            raise AttributeError("a hosts_only Star has no target")
        return Index(self, "target")

    @property
    def views_per_host(self):
        if self.only_hosts:
            raise AttributeError("a hosts_only Star has no views_per_host")
        return PerObservation(self, "views_per_host")

    def hosts_only(self) -> "Star":
        """One observation per landmark, by its own host (no targets): the depth prior's
        incidence."""
        return Star(self.landmark, None, _only_hosts=True)

    # ---- the observation structure (NumPy, cached) ----
    @property
    def bases(self) -> tuple:
        """The bases its indices read (`Index.base`)."""
        return ("host", "landmark") + (() if self.only_hosts else ("target",))

    def level_of(self, base: str) -> tuple:
        return {"host": ("host",), "target": ("edge",), "landmark": ("landmark",)}[base]

    @property
    def observation_level(self) -> tuple:
        return ("landmark",) if self.only_hosts else ("landmark", "edge")

    def observations(self) -> tuple:
        """(obs_landmark, obs_edge) per observation, NumPy int64 (obs_edge is -1 under
        hosts_only)."""
        self._fresh()
        if self._obs is None:
            n = A.shape(self.landmark.host)[0]
            if self.only_hosts:
                self._obs = (
                    np.arange(n, dtype=np.int64),
                    np.full(n, -1, dtype=np.int64),
                )
            else:
                order, start, vp = self._edge_ranges()
                obs_lm = np.repeat(np.arange(n, dtype=np.int64), vp)
                first = np.cumsum(vp) - vp
                within = np.arange(len(obs_lm), dtype=np.int64) - np.repeat(first, vp)
                obs_edge = (
                    order[start[obs_lm] + within]
                    if len(obs_lm)
                    else np.zeros(0, dtype=np.int64)
                )
                self._obs = (obs_lm, obs_edge.astype(np.int64))
        return self._obs

    def _edge_runs(self) -> tuple:
        """(order, start, count, length): the edges by host (stable); per run of
        landmarks with one host (`_arrays.runs`), its host's run of edges in that order
        and its landmarks; structure, searched once."""
        self._fresh()
        if self._ranges is None:
            # Search the edges' distinct hosts: memory scales with table lengths, never
            # with a view index's value.
            hosts = A.host(self.edges)[:, 0]
            order = np.argsort(hosts, kind="stable")
            uh, first, n = np.unique(
                hosts[order], return_index=True, return_counts=True
            )
            _, r, rl = A.runs(self.landmark.host)
            # a host past the last edge's: k = len(uh), no edge
            k = np.searchsorted(uh, r)
            hit = np.append(uh, -1)[k] == r
            self._ranges = (
                order,
                np.append(first, len(hosts))[k],
                np.where(hit, np.append(n, 0)[k], 0),
                rl,
            )
        return self._ranges

    def _edge_ranges(self) -> tuple:
        """(order, start, count): the edges by host (stable), each landmark's run of its
        host's edges in that order."""
        order, start, count, length = self._edge_runs()
        return order, np.repeat(start, length), np.repeat(count, length)

    @property
    def count(self) -> int:
        return (
            self.landmark.count
            if self.only_hosts
            else int(np.dot(*self._edge_runs()[2:]))
        )

    def base_values(self, base: str) -> np.ndarray:
        if base == "host":
            h = A.runs(self.landmark.host)[1]
            return (
                h if self.only_hosts else np.concatenate((h, A.host(self.edges)[:, 0]))
            )
        if base == "target":
            return A.host(self.edges).astype(np.int64)[:, 1]
        if base == "landmark":
            return np.arange(self.landmark.count, dtype=np.int64)
        raise KeyError(base)

    def observed_values(self, base: str) -> np.ndarray:
        """The base's values some observation takes, each at least once: a host whose
        landmarks have edges, the target of an edge whose host has landmarks, a landmark
        whose host has edges (all of them under hosts_only)."""
        _, r, length = A.runs(self.landmark.host)
        seen = (
            np.ones(len(r), dtype=bool) if self.only_hosts else self._edge_runs()[2] > 0
        )
        if base == "host":
            return r[seen]
        if base == "target":
            e = A.host(self.edges).astype(np.int64)
            return e[np.isin(e[:, 0], r), 1]
        if base == "landmark":
            return np.flatnonzero(np.repeat(seen, length)).astype(np.int64)
        raise KeyError(base)

    def per_observation(self, base: str) -> np.ndarray:
        obs_lm, obs_edge = self.observations()
        if base == "host":
            return A.host(self.landmark.host)[obs_lm].astype(np.int64, copy=False)
        if base == "target":
            return A.host(self.edges).astype(np.int64)[obs_edge, 1]
        if base == "landmark":
            return obs_lm
        raise KeyError(base)

    def quantity(self, name: str) -> np.ndarray:
        return self.landmark_quantity(name)[self.per_observation("landmark")]

    def landmark_quantity(self, name: str) -> np.ndarray:
        """`quantity` per landmark, with no observation expanded (one host each)."""
        if name != "views_per_host":
            raise KeyError(name)
        return self._edge_ranges()[2]

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "landmark": self.landmark.name,
            "hosts_only": self.only_hosts,
        }


class Tracks:
    """Observation o sees landmark row `landmark_index[o]`, with the named
    per-observation index tables `indices[name][o]` (e.g. {"image": ...}; not COLMAP's
    frames, rig instances). The arrays are kept as `landmark_rows` and `index_arrays`;
    the Indices refs take: `landmark_index`, `indices[name]`."""

    kind = "Tracks"

    def __init__(self, landmark, landmark_index, indices: dict, injective=()):
        out, injective = Collector(), tuple(injective)  # (an iterator read once)
        where = f"Tracks({landmark.name})"
        if unknown := sorted(set(injective) - set(indices)):
            what, why = f"{where}.injective {unknown}", "it names its indices"
            out.add("index", what, "no such index", why, "name an index of `indices`")
        valid = _check_int_array(landmark_index, f"{where}.landmark_index", 1, out)
        if valid:
            rows = A.host(landmark_index)
            if rows.size and (rows.min() < 0 or rows.max() >= landmark.count):
                out.add(
                    "index",
                    f"{where}.landmark_index",
                    f"rows {rows.min()}..{rows.max()}",
                    f"the landmark family has {landmark.count} rows",
                    "index landmarks in [0, count)",
                )
        for k, v in indices.items():
            if _check_int_array(v, f"{where}.indices[{k!r}]", 1, out):
                if A.host(v).size and A.host(v).min() < 0:
                    out.add(
                        "index",
                        f"{where}.indices[{k!r}]",
                        "negative indices",
                        "indices are rows >= 0",
                        "pass indices >= 0",
                    )
                if valid and A.shape(v) != A.shape(landmark_index):
                    out.add(
                        "index",
                        f"{where}.indices[{k!r}]",
                        A.describe(v),
                        "each index table has one index per observation",
                        f"pass shape {A.shape(landmark_index)}",
                    )
        out.raise_any()
        self.landmark, self.landmark_rows, self.index_arrays = (
            landmark,
            landmark_index,
            dict(indices),
        )
        self.injective = tuple(sorted(injective))

    @property
    def landmark_index(self):
        return Index(self, "landmark")

    @property
    def indices(self):
        return {k: Index(self, f"index:{k}") for k in self.index_arrays}

    @property
    def bases(self) -> tuple:
        """The bases its indices read (`Index.base`)."""
        return ("landmark", *(f"index:{k}" for k in self.index_arrays))

    def level_of(self, base: str) -> tuple:
        return ("landmark",) if base == "landmark" else ("obs",)

    observation_level = ("obs",)

    @property
    def count(self) -> int:
        return A.shape(self.landmark_rows)[0]

    def base_values(self, base: str) -> np.ndarray:
        return self.per_observation(base)

    observed_values = base_values

    def per_observation(self, base: str) -> np.ndarray:
        if base == "landmark":
            return A.host(self.landmark_rows).astype(np.int64)
        return A.host(self.index_arrays[base.removeprefix("index:")]).astype(np.int64)

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "landmark": self.landmark.name,
            "indices": sorted(self.index_arrays),
        }


class NoLandmark:
    """`count` observations of retained variables only (no landmark). Index: `row`
    (observation o -> o)."""

    kind = "NoLandmark"
    landmark = None
    bases = ("row",)

    def __init__(self, count: int):
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 0
        ):
            out = Collector()
            out.add(
                "index",
                "NoLandmark",
                repr(count),
                "the observation count is an integer >= 0",
                "pass an integer count",
            )
            out.raise_any()
        self.n = int(count)

    @property
    def row(self):
        return Index(self, "row")

    @staticmethod
    def _base(base: str) -> None:
        """Its one base, `row` (an unknown one is refused, as Star's and Tracks'
        are)."""
        if base != "row":
            raise KeyError(base)

    def level_of(self, base: str) -> tuple:
        self._base(base)
        return ("obs",)

    observation_level = ("obs",)

    @property
    def count(self) -> int:
        return self.n

    def base_values(self, base: str) -> np.ndarray:
        self._base(base)
        return np.arange(self.n, dtype=np.int64)

    observed_values = base_values

    def per_observation(self, base: str) -> np.ndarray:
        self._base(base)
        return np.arange(self.n, dtype=np.int64)

    def describe(self) -> dict:
        return {"kind": self.kind}
