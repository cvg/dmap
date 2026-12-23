# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Derived families: read-only rows composed from other families' rows, a rig's image
poses from its frames and sensors (`Problem.images`).

Two domains. The parameter domain is the problem's variable families: they alone own
initial rows, holds (a held sensor is a fixed calibration, a held row the reference
sensor's identity), bounds, the gauge, phases, the retraction, the candidates, the
norms and the returned solution. A derived family is a value: `count` rows of `type`,
each its `expression` (`dsolve.geometry.transforms`) of its sources' rows, a source being
a variable family read through a table (derived row -> source row). It takes no initial
value, hold, bound or phase and is never solved for. `family[index]` is a `Ref` like a
variable family's; a factor reading it reads, per observation, the source rows its
tables name (`expand`: the physical refs), so holds, fixed cost and the line search's
bound rule follow the sources, and an executor differentiates the composed value with
respect to the sources' own steps.

A derived family whose expression is one source read in its own direction and type is
that source (`DerivedFamily.lowered`): indexing it gives the source's ref (through the
table, if one maps it), and the problem records no derived family. A rig of one camera
per frame is so the very problem of plain image poses.

Two roles of one factor reading one derived family can share source rows (a dense edge
inside one frame, or between two frames of one sensor): `aliases` classifies each pair
of rows by the sources they share, structure that a route lays out per class.
"""

from __future__ import annotations

import weakref

import numpy as np

from dsolve.errors import Collector
from dsolve.geometry import SE3
from dsolve.geometry.transforms import Compose, between, chain, describe, source

from . import _arrays as A
from .family import Ref, VariableFamily, _problem, held_mask
from .incidence import Index, Star
from .settings import Gauge


class DerivedFamily:
    """Read-only rows (module docstring): `count` rows of `type`, each `expression` of
    `sources` (key -> (variable family, table): the source row of each derived row,
    None for the identity)."""

    landmark = False
    problem = property(_problem)
    bounds = None  # a source's bounds bound it
    image_size = None

    def __init__(self, problem, name: str, type, expression, sources: dict, count: int):
        self._problem, self.name, self.type = weakref.ref(problem), name, type
        self.expression, self.sources, self.count = expression, dict(sources), count
        self.chain = chain(expression)

    @property
    def width(self) -> int:
        """A row's stored components (its type's storage)."""
        return len(self.type.storage)

    @property
    def constant(self):
        """None: a derived row holds nothing of its own; its sources' holds act."""
        return None

    @property
    def lowered(self) -> bool:
        """Whether the expression is one source read as it is stored, of this type."""
        if len(self.chain) != 1 or self.chain[0][1]:
            return False
        return self.sources[self.chain[0][0]][0].type == self.type

    def __getitem__(self, index: Index) -> Ref:
        if not isinstance(index, Index):
            raise TypeError(
                f"{self.name}[...]: index with an incidence's Index (obs.host, "
                f"obs.target.map(table)), not {type(index).__name__}"
            )
        if self.lowered:
            fam, table = self.sources[self.chain[0][0]]
            return Ref(fam, index if table is None else index.map(table))
        return Ref(self, index)

    def expand(self, role: str, ref: Ref) -> dict:
        """The physical refs of `ref` (a ref into this family) as role `role` reads it:
        "<role>.<source key>" -> the source family's ref, in the sources' order
        (`physical_refs` refuses a name another role of the factor declares)."""
        return {
            name: Ref(fam, ref.index if t is None else ref.index.map(t))
            for name, (fam, t) in zip(self.physical_names(role), self.sources.values())
        }

    def physical_names(self, role: str) -> list:
        """The physical refs' names of role `role` (`expand`), in the sources' order."""
        return [f"{role}.{k}" for k in self.sources]

    def tables(self) -> list:
        return [t for _, (_, t) in sorted(self.sources.items())]

    def __repr__(self):
        return (
            f"DerivedFamily({self.name!r}, {self.type.tag()}, "
            f"{describe(self.expression)}, count={self.count})"
        )


class Images:
    """A rig's images (`Problem.images`): `pose`, each image's world_from_cam (or
    cam_from_world, as asked), read-only (a factor reads `pose=images.pose[index]`);
    `frames`, `sensors` (None: one camera per frame), `image_frame`, `image_sensor`: as
    given, frozen."""

    def __init__(self, name, pose, frames, sensors, image_frame, image_sensor):
        self.name, self.pose = name, pose
        self.frames, self.sensors = frames, sensors
        self.image_frame, self.image_sensor = image_frame, image_sensor

    def __repr__(self):
        return f"Images({self.name!r}, {self.pose!r})"


def _table(where, x, count, rows, out: Collector):
    """`x` as a frozen (count,) int64 table into `rows` rows, or None (refused)."""
    if not A.is_array(x) or A.dtype_kind(x) != "int" or len(A.shape(x)) != 1:
        out.add(
            "index",
            where,
            A.describe(x),
            "an image table is a 1-D integer array, one row per image",
            "pass an integer array",
        )
        return None
    t = A.frozen(x).astype(np.int64)
    if count is not None and t.shape[0] != count:
        out.add(
            "index",
            where,
            f"{t.shape[0]} entries",
            f"the images are {count}",
            "give one entry per image",
        )
        return None
    if t.size and (t.min() < 0 or t.max() >= rows):
        out.add(
            "index",
            where,
            f"rows {t.min()}..{t.max()}",
            f"the family has {rows} rows",
            "index rows in [0, count)",
        )
        return None
    t.flags.writeable = False
    return t


def images(
    problem, name, frames, sensors, image_frame, image_sensor, pose, out
) -> Images:
    """`Problem.images`' work, its refusals into `out` (None then)."""
    where = f"images {name!r}"
    if pose not in ("world_from_cam", "cam_from_world"):
        out.add(
            "role",
            f"{where} pose",
            repr(pose),
            "an image pose is stored world_from_cam or cam_from_world",
            'pass pose="world_from_cam" (the default) or pose="cam_from_world"',
        )
    for key, fam in (("frames", frames), ("sensors", sensors)):
        if fam is None and key == "sensors":
            continue
        if (
            not isinstance(fam, VariableFamily)
            or problem.families.get(fam.name) is not fam
        ):
            out.add(
                "unknown_family",
                f"{where} {key}",
                repr(fam),
                "the images' frames and sensors are this problem's variable families",
                "declare them with this problem's variables()",
            )
        elif fam.type.kind != "SE3":
            out.add(
                "role",
                f"{where} {key}",
                f"a {fam.type.tag()} family",
                "a frame's or a sensor's row is an SE3 pose",
                f"declare {fam.name!r} as SE3(...)",
            )
    if sensors is None and image_sensor is not None:
        out.add(
            "index",
            f"{where} image_sensor",
            "image_sensor without sensors",
            "image_sensor names each image's sensors row",
            "pass sensors=, or drop image_sensor",
        )
    if sensors is not None and (image_frame is None or image_sensor is None):
        out.add(
            "index",
            where,
            "sensors without image_frame and image_sensor",
            "each image is one frame's row seen by one sensor's row",
            "pass image_frame and image_sensor, one entry per image",
        )
    if out:
        return None
    frame_table = (
        None
        if image_frame is None
        else _table(f"{where} image_frame", image_frame, None, frames.count, out)
    )
    count = frames.count if frame_table is None else frame_table.shape[0]
    sensor_table = (
        None
        if sensors is None
        else _table(f"{where} image_sensor", image_sensor, count, sensors.count, out)
    )
    if out:
        return None
    if sensors is None:
        if frame_table is not None and np.array_equal(frame_table, np.arange(count)):
            frame_table = None  # one image per frame row, in order: the identity
        expression = between(
            source("frame", frames.type, "cam", "world"), "world", "cam"
        )
        srcs = {"frame": (frames, frame_table)}
    else:
        expression = Compose(
            between(source("frame", frames.type, "rig", "world"), "world", "rig"),
            between(source("sensor", sensors.type, "cam", "rig"), "rig", "cam"),
        )
        srcs = {"frame": (frames, frame_table), "sensor": (sensors, sensor_table)}
    if pose == "cam_from_world":
        expression = between(expression, "cam", "world")
    derived = DerivedFamily(problem, name, SE3(pose), expression, srcs, count)
    return Images(name, derived, frames, sensors, frame_table, sensor_table)


def physical_refs(refs: dict, where: str, out: Collector | None = None) -> dict:
    """The parameter-domain refs of `refs` (role -> Ref), in their order: a derived
    role's as its sources' (`DerivedFamily.expand`), any other role's as it is. An
    expanded name that another role declares, or another expansion makes, is refused by
    name, whatever the order of the two (into `out`; raised without it): the two would
    read one input."""
    bad = Collector() if out is None else out
    taken, phys = set(refs), {}
    for k, r in refs.items():
        if not isinstance(r.family, DerivedFamily):
            phys[k] = r
            continue
        for key, ref in r.family.expand(k, r).items():
            if key in taken:
                bad.add(
                    "role",
                    f"{where} ref {k!r}",
                    f"role {key!r} beside the derived role {k!r}",
                    f"{k!r} reads {r.family.name!r} through its sources' roles "
                    f"{sorted(r.family.expand(k, r))}, and {key!r} names one of them",
                    f"rename the role {key!r}",
                )
            taken.add(key)
            phys[key] = ref
    if out is None:
        bad.raise_any()
    return phys


def source_families(problem) -> dict:
    """{name: variable family} of every family the problem's derived families read, by
    name: their rows are rotations as given (`family.check_source_rotations`, at
    `Problem.validate` and at every solve's rows)."""
    fams = {
        fam.name: fam
        for d in problem.derived_families.values()
        for fam, _ in d.sources.values()
    }
    return dict(sorted(fams.items()))


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each of `n` nodes' component label (its smallest node) under edges (a, b)."""
    label = np.arange(n)
    while True:
        new, m = label.copy(), np.minimum(label[a], label[b])
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        if np.array_equal(new := new[new], label):
            return label
        label = new


def _rows(rows) -> str:
    rows = np.asarray(rows).tolist()
    return str(rows) if len(rows) <= 8 else f"{rows[:8]} (first 8 of {len(rows)})"


def rig_keys(d: DerivedFamily) -> tuple | None:
    """(frame key, sensor key) of a rig's images, from the normal form of `d`: an SE3
    pose composed of two SE3 sources, the frame the one at its world end (the left of
    a world_from_cam chain, the right of a cam_from_world one); None for any other
    derived family. The keys' names play no part (`Problem.images` sets "frame" and
    "sensor")."""
    keys = [k for k, _ in d.chain]
    if (
        d.type.kind != "SE3"
        or len(keys) != 2
        or set(keys) != set(d.sources)
        or any(d.sources[k][0].type.kind != "SE3" for k in keys)
    ):
        return None
    return tuple(keys if d.type.convention == "right_world_from_cam" else keys[::-1])


def check_rigs(problem, out: Collector) -> None:
    """A rig's frame and sensor rows determined (`Problem.validate`, so every route,
    before compile). The rigs are the derived families of two SE3 sources (`rig_keys`),
    and a row's roles are the images': a frame row if an image reads it as its frame, a
    sensor row if one reads it as its sensor, refused if both ("role"). Image i reads
    frame F and sensor S as F*S, so for any rigid X the rows F*X and inverse(X)*S of
    one component of the frame-sensor graph (its edges the images the factors read)
    leave every image pose as it was. Refused by name: a frame or sensor row nothing
    reads ("index"), a component of at least one image that nothing anchors ("gauge");
    a row of no image has no such X, and its readers decide it, as any variable's. Only
    holds anchor, since they fix X for every data value: a sensor row held whole (its
    constant, or the gauge's row 0) fixes X = I. A frame row held whole fixes X only up
    to the world motion W (W*F*X = F): it anchors its component when the world is
    fixed, by the caller under Gauge("none"), by a gauge on another family, and a gauge
    on a rig's frames or sensors fixes it only through a component holding both kinds
    of anchor (X = I there, so W = I; refused otherwise, "gauge"). A row a factor reads
    outside a rig is read, never an anchor: a relative pose prior keeps every X that
    commutes with its measured motion."""
    rigs = {}  # rig name -> (rig, (frame key, sensor key))
    for d in problem.derived_families.values():
        if (keys := rig_keys(d)) is not None:
            rigs[d.name] = (d, keys)
    if not rigs:
        return
    fams = {f.name: f for d, _ in rigs.values() for f, _ in d.sources.values()}
    names = sorted(fams)
    start = dict(zip(names, np.cumsum([0] + [fams[k].count for k in names]).tolist()))
    span = {k: slice(start[k], start[k] + fams[k].count) for k in names}
    n, edges, direct = span[names[-1]].stop, ([], []), [np.zeros(0, np.int64)]

    def at(fam, table, rows):
        return start[fam.name] + (rows if table is None else A.host(table)[rows])

    kind = {r: np.zeros(n, bool) for r in ("frame", "sensor")}  # per row: its roles
    for d, keys in rigs.values():
        for r, key in zip(kind, keys):
            kind[r][at(*d.sources[key], np.arange(d.count))] = True

    def roles(k):
        return "/".join(r for r in kind if kind[r][span[k]].any()) or "source"

    for k in names:
        if len(both := np.flatnonzero((kind["frame"] & kind["sensor"])[span[k]])):
            out.add(
                "role",
                f"variables {k!r}",
                f"rows {_rows(both)} read as frames and as sensors",
                "a rig's rows anchor it by their role (a held sensor fixes its motion "
                "X, a held frame only up to the world's), so each row plays one",
                "split the family: frames and sensors in rows (or families) of their "
                "own",
            )
    for f in problem.factors.values():
        for r in f.refs.values():
            fam = r.family
            if fam.name not in start and not isinstance(fam, DerivedFamily):
                continue
            rows = r.index.observed_rows()
            if (rig := rigs.get(fam.name)) and rig[0] is fam:
                for side, key in zip(edges, rig[1]):
                    side.append(at(*fam.sources[key], rows))
            else:  # a family or a derived family (not a rig) read directly
                srcs = fam.sources.values() if isinstance(fam, DerivedFamily) else ()
                direct += [at(s, t, rows) for s, t in srcs if s.name in start]
                direct += [at(fam, None, rows)] if fam.name in start else []
    a, b = (np.concatenate(e or [np.zeros(0, np.int64)]) for e in edges)
    direct = np.concatenate(direct)
    used = np.zeros(n, bool)
    used[a] = used[b] = used[direct] = True
    for k in names:
        if len(unused := np.flatnonzero(~used[span[k]])):
            out.add(
                "index",
                f"variables {k!r}",
                f"rows {_rows(unused)} unread",
                f"a rig's {roles(k)} row that no factor reads, "
                "through an image or directly, is undetermined",
                "drop the rows, or read an image of each",
            )
    whole = np.concatenate([held_mask(fams[k], problem.gauge).all(1) for k in names])
    label = _components(n, a, b)
    fixed, tied, imaged = np.zeros((3, n), bool)  # per component label
    imaged[label[a]] = True
    np.logical_or.at(fixed, label, whole & kind["sensor"])
    np.logical_or.at(tied, label, whole & kind["frame"])
    g = problem.gauge
    on_rig = isinstance(g, Gauge) and g.kind != "none" and g.family in start
    world = not on_rig or (fixed & tied).any()
    if not world:
        out.add(
            "gauge",
            "gauge",
            f"{g.kind} on the rig's {roles(g.family)} {g.family!r}",
            "a held frame row fixes its rig component only up to the world motion, so "
            "the gauge fixes the world only in a component that also holds a sensor "
            "row whole, and none does",
            "hold a sensor row in the component of the gauge's row 0, or "
            "Gauge('none') when another factor fixes the world",
        )
    roots = np.flatnonzero(imaged & (label == np.arange(n)))
    loose = [c for c in roots if not fixed[c] and not (world and tied[c])]
    if loose:
        part = [
            ", ".join(
                f"{k!r} rows {_rows(np.flatnonzero(label[span[k]] == c))}"
                for k in names
                if (label[span[k]] == c).any()
            )
            for c in loose[:4]
        ]
        out.add(
            "gauge",
            "images " + ", ".join(repr(k) for k in rigs),
            f"{len(loose)} rig components no held row fixes: " + "; ".join(part),
            "a component's frames F and sensors S move as F*X and inverse(X)*S "
            "leaving every image pose unchanged: a sensor row held whole, or (with the "
            "world fixed) a frame row held whole fixes X. A factor reading a row "
            "directly does not: a relative pose prior keeps every X that commutes with "
            "its motion",
            "make the reference sensor explicit: a held identity sensor row "
            "(constant=) in each, or join it to a held sensor through an image",
        )


def pair_rows(incidence, a: Index, b: Index) -> tuple:
    """Rows of indices `a` and `b` at their pairing level: per edge for a Star's host
    and target, per base value for one base, else per observation."""
    if isinstance(incidence, Star) and {a.base, b.base} == {"host", "target"}:
        e = A.host(incidence.edges).astype(np.int64)
        v = {"host": e[:, 0], "target": e[:, 1]}
        va, vb = v[a.base], v[b.base]
    elif a.base == b.base:
        va = vb = a.base_values()
    else:
        va, vb = a.resolve(), b.resolve()
        return va, vb
    for t in a.tables:
        va = A.host(t).astype(np.int64)[va]
    for t in b.tables:
        vb = A.host(t).astype(np.int64)[vb]
    return va, vb


def aliases(factor) -> dict:
    """{"<role>,<role>": sorted classes}: for each two roles of `factor` reading one
    derived family, the classes of their row pairs, named by the sources the two rows
    share ("frame": one frame, two sensors; "sensor": one sensor, two frames;
    "frame+sensor": one image row; "distinct")."""
    roles = sorted(
        (k, r) for k, r in factor.refs.items() if isinstance(r.family, DerivedFamily)
    )
    out = {}
    for i, (ka, ra) in enumerate(roles):
        for kb, rb in roles[i + 1 :]:
            if ra.family is not rb.family:
                continue
            da, db = pair_rows(factor.incidence, ra.index, rb.index)
            shared = {}
            for key, (_, t) in sorted(ra.family.sources.items()):
                sa, sb = (da, db) if t is None else (t[da], t[db])
                shared[key] = sa == sb
            code = sum((m.astype(np.int64) << j) for j, m in enumerate(shared.values()))
            names = list(shared)
            out[f"{ka},{kb}"] = sorted(
                "+".join(n for j, n in enumerate(names) if c >> j & 1) or "distinct"
                for c in np.unique(code)
            )
    return out


__all__ = [
    "DerivedFamily",
    "Images",
    "aliases",
    "images",
    "pair_rows",
    "physical_refs",
    "source_families",
]
