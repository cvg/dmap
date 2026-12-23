# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The gauge rule of transform chains (`rigs`, by the normal form alone) and the
gauge's rank diagnostic (`nullity`, `gauge_rank`)."""

from __future__ import annotations

import numpy as np

from ..analysis import holds
from ..analysis.columns import rows_reached
from ..analysis.normal import chain, is_chain, through
from ..analysis.support import reads
from ..nodes import At, Derived, Factor, Path, Var, refuse, where
from .declarations import OUTER, live, rows_text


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


def _walk(b, at: At, chains: dict) -> None:
    """Mark the rows of every chain field of two or more items `at` reads (`chains`:
    {field: rows read})."""
    f = at.field
    if f in chains:
        chains[f][rows_reached(b, at)] = True
    elif is_chain(f):  # one item: the read of that item
        for x, _ in chain(at):
            _walk(b, x, chains)
    elif isinstance(f, Derived):
        for a in f.inputs:
            _walk(b, through(at, a), chains)


def _frames(items: dict, plan: list, ends: dict, whole: bool, skip=None) -> tuple:
    """The frame nodes' edges of the chains `plan` over the rows of `items` ({item
    field: (its first node, rows fixed)}): a fixed row joins its two frames, a chain
    row its items' frames end to end and its outer frames to WORLD and CAM; over the
    chain rows of at most two free items (`whole`: none of a chain with a row of more),
    without those of two that read a row `skip` marks ({item field: rows}).
    (ea, eb, the inner frames, each item row's sides facing the outer frame, the
    chains with a row of more than two free items and their free counts)."""
    ea, eb, inner, over = [], [], [], []
    faces = {f: np.zeros(len(fx), np.int64) for f, (_, fx) in items.items()}
    for f, (at, fixed) in items.items():  # a fixed row: its two frames one
        ea.append(at + 2 * np.flatnonzero(fixed))
        eb.append(ea[-1] + 1)
    for d, its, (left, right) in plan:
        free = np.stack([~items[f][1][r] for f, r, _ in its])
        count = free.sum(0)
        ok = count <= 2
        if not ok.all():
            over.append((d, count))
            if whole:  # none of the chain's rows
                ok[:] = False
        if skip is not None:  # no row of two free items reading a row `skip` marks
            for f, r, _ in its:
                ok &= ~(skip[f][r] & (count == 2))
        free, count, its = free[:, ok], count[ok], [(f, r[ok], v) for f, r, v in its]
        # a node: an item row's frame `to` (0) or `from` (1); an inverted item's left
        # frame is its `from`
        lefts = [items[f][0] + 2 * r + inv for f, r, inv in its]
        rights = [items[f][0] + 2 * r + 1 - inv for f, r, inv in its]
        ea += [np.full(len(lefts[0]), ends[left]), *rights]
        eb += [lefts[0], *lefts[1:], np.full(len(lefts[0]), ends[right])]
        inner += [*lefts[1:], *rights[:-1]]
        two, K = count == 2, len(its)
        first, last = free.argmax(0), K - 1 - free[::-1].argmax(0)
        for k, (f, r, inv) in enumerate(its):  # the side facing the outer frame
            np.bitwise_or.at(faces[f], r[two & (first == k)], 1 << int(inv))
            np.bitwise_or.at(faces[f], r[two & (last == k)], 2 >> int(inv))
    return ea, eb, inner, faces, over


def _determined(items: dict, plan: list, ends: dict, on: bool) -> dict:
    """`items` with the free rows the chains of at most two free items determine
    counted as held, in stages (joint calibration: a frame of a rig whose sensors are
    free but a reference, then an object read through that frame and sensor). A stage
    joins the frames over the chain rows of at most two free items, the rule's own
    case, and takes a free row whose two frames both join CAM as determined (the
    rule, which counts rigid frame motions alone, leaves it none), so the row counts
    as held in the next stage, where a chain row of three free items may have two. A
    stage leaves out the chain rows of two free items that read a row facing the outer
    frame on both sides (there the frames are not its freedoms: "role"). No stage runs
    when no chain row has more than two free items (the rule as before).

    The stages accept with three free items what the rule accepts once the determined
    rows are held (by enumeration: the same null
    motions where the gauge holds a scale component, one more where it holds row 0
    alone: the scale, which free sensor baselines no longer fix). So they inherit what
    the rule does not count: the scale under FirstFrame and Gauge(), the world under
    Gauge(), an object's own frame when none of its rows is held and the scale of
    an object read through one sensor; a determined row is fixed up to those."""
    world, cam = ends["world"], ends["cam"]
    while True:
        *_, faces, over = _frames(items, plan, ends, whole=False)
        if not over:
            return items
        both = {f: x == 3 for f, x in faces.items()}
        ea, eb, *_ = _frames(items, plan, ends, whole=False, skip=both)
        if not on:  # the world fixed by the data or by another field's gauge
            ea, eb = ea + [np.array([world])], eb + [np.array([cam])]
        label = _components(cam + 1, np.concatenate(ea), np.concatenate(eb))
        grown = {}
        for f, (at, fixed) in items.items():
            pin = (label[at + 2 * np.arange(len(fixed))] == label[cam]) & (
                label[at + 2 * np.arange(len(fixed)) + 1] == label[cam]
            )
            grown[f] = (at, fixed | pin)
        if all(np.array_equal(grown[f][1], x) for f, (_, x) in items.items()):
            return items
        items = grown


def rigs(pb, b, fields: list, out) -> None:
    """The gauge rule of the derived fields `fields` (transform expressions of two or
    more SE3 items, `declarations.sources`), by the normal form alone. A row of such a
    field is the product of its items' rows, item k (maybe inverted) mapping the frame
    F_{k+1} into F_k; F_0 and F_K are its outer frames, the world and the camera by its
    pose chart (world_from_cam: F_0 the world). At an inner frame any rigid X leaves
    the product as it was (item k-1 moves to T X, item k to inverse(X) T), so an item
    row's two frames are nodes, each inner frame of a row read joins two, a row held
    whole in every phase (its holds and the gauge's row 0) or of data joins its own two
    (X passes through it), and the outer frames join two nodes WORLD and CAM: the data
    fix the camera frame of every image read. Refused:

    - a row of more than two free items once the rows the chains of at most two
      determine count as held (`_determined`) ("not_built": more move in ways the
      frames do not count);
    - among the rows of two free items, a row whose frame faces the outer frame on one
      side in one row and on the other in another ("role": the frames would not be its
      freedoms);
    - a row of an item variable no residual reaches, through a chain or directly (the
      read closure, `support.reads`: a read none of whose components a residual
      reaches is none) ("index");
    - a gauge on an item variable when no held row joins WORLD to CAM ("gauge": its
      row 0 fixes its chain only up to the world motion); Gauge() (the data fix
      the world) and a gauge on another field join them (no gauge: refused as such);
    - an inner frame not joined to CAM ("gauge": its X leaves every image as it was).

    A factor reading an item variable directly anchors nothing: a relative pose prior
    keeps every X that commutes with its motion."""
    if not fields:
        return
    chains = {d: np.zeros(b.size(d.space), bool) for d in fields}
    for f in pb.of(Factor):
        for at in live(f):
            _walk(b, at, chains)
    items, n = {}, 0  # {item field: (its first node, rows fixed)}
    plan = []
    for d, mask in chains.items():
        rows, own = np.flatnonzero(mask), chain(At(d, Path(d.space)))
        for x, _ in own:
            if x.field not in items:
                f = x.field
                k = b.size(f.space)
                fixed = (
                    holds.mask(b, f).all(1) if isinstance(f, Var) else np.ones(k, bool)
                )
                items[f], n = (n, fixed), n + 2 * k
        its = [(x.field, b.resolve(x.path)[rows], inv) for x, inv in own]
        plan.append((d, its, OUTER[d.type.convention]))
    world, cam = n, n + 1
    ends = {"world": world, "cam": cam}
    (g,) = pb.gauges or (None,)  # none: refused as such (`declarations.held`)
    on = g is not None and g.field in items
    items = _determined(items, plan, ends, on)
    read = {f: np.zeros(len(fx), bool) for f, (_, fx) in items.items()}
    ea, eb, inner, faces, over = _frames(items, plan, ends, whole=True)
    for d, count in over:
        out.add(
            "not_built",
            where(d),
            f"{int((count > 2).sum())} rows of more than two free items",
            "the gauge rule decides chains of at most two free rows, and the rows "
            "they determine count as held: more move in ways it does not count",
            "hold rows (or read them as data), at most two free per row",
        )
    for f in pb.of(Factor):
        for x, k in reads(f).items():
            if k and x.field in read:
                read[x.field][rows_reached(b, x)] = True
    for f in items:
        if len(both := np.flatnonzero(faces[f] == 3)):
            out.add(
                "role",
                where(f),
                f"rows {rows_text(both)} face the outer frame on both sides",
                "a chain's row of two free rows is fixed by the side facing the outer "
                "frame (a held sensor fixes its motion X, a held frame only up to the "
                "world's), so each row faces one way",
                "split the field: rows of each side in rows (or fields) of their own",
            )
        if isinstance(f, Var) and len(unread := np.flatnonzero(~read[f])):
            out.add(
                "index",
                where(f),
                f"rows {rows_text(unread)} unread",
                "a chain's row that no residual reaches, through a chain or directly, "
                "is undetermined",
                "drop the rows, or read an image of each",
            )
    if not on:
        ea.append(np.array([world]))
        eb.append(np.array([cam]))
    cat = [np.concatenate(e or [np.zeros(0, np.int64)]) for e in (ea, eb, inner)]
    label = _components(n + 2, cat[0], cat[1])
    if on and label[world] != label[cam]:
        out.add(
            "gauge",
            where(g),
            f"{where(g)} on a chain's rows {where(g.field)}",
            "a held row fixes its chain only up to the world motion, so the gauge "
            "fixes the world only through held rows joining its row 0 to the camera, "
            "and none do",
            "hold a row across the chain from the gauge's row 0 (a sensor), or "
            "Gauge() when another factor fixes the world",
        )
    j = np.unique(cat[2])
    loose = j[label[j] != label[cam]]
    if len(roots := np.unique(label[loose])):
        part = [_named(items, loose[label[loose] == c]) for c in roots[:4]]
        out.add(
            "gauge",
            ", ".join(where(d) for d in fields),
            f"{len(roots)} chain components no held row fixes: " + "; ".join(part),
            "a component's rows move as T X and inverse(X) T, leaving every image as "
            "it was: a row held whole joining it to the camera (a sensor), or with "
            "the world fixed to the world (a frame), fixes X; a direct read does not",
            "make the reference explicit: a held row (a held identity sensor) in "
            "each, or join it to one through an image",
        )


def _named(items: dict, nodes: np.ndarray) -> str:
    """The rows of each item field (`items`: {field: (its first node, ...)}) whose
    frame nodes `nodes` holds."""
    got = []
    for f, (s, x) in items.items():
        if len(at := nodes[(nodes >= s) & (nodes < s + 2 * len(x))]):
            got.append(f"{where(f)} rows {rows_text(np.unique((at - s) // 2))}")
    return ", ".join(got)


def nullity(J, rtol: float = 1e-9, scale: float | None = None) -> int:
    """The dimension of the null space of `J` (rows, columns): its columns past its
    rank, the rank counting the singular values above `rtol` times `scale` (None: `J`'s
    largest singular value); refused ("data") unless `rtol` is finite and positive."""
    if not (np.isfinite(rtol) and rtol > 0):
        refuse(
            "data",
            "gauge",
            f"rtol {rtol}",
            "a rank counts the singular values above a positive fraction of a scale",
            "pass a finite rtol > 0",
        )
    J = np.asarray(J, dtype=np.float64)
    if not J.size:
        return J.shape[1]
    s = np.linalg.svd(J, compute_uv=False)
    return J.shape[1] - int((s > rtol * (s[0] if scale is None else scale)).sum())


def gauge_rank(J, gauge, rtol: float = 1e-9) -> int:
    """The gauge's numeric diagnostic of a replica's Jacobian `J` (rows, columns) over
    the columns its holds leave free, `gauge` a (columns,) bool mask of the gauge's:
    the number of the gauge's columns the data determine already (0: it holds only
    free motions; more bias a solve towards the initial rows). Both ranks count the
    singular values above `rtol` of `J`'s largest (one threshold: the count is in [0,
    the gauge's columns]). Refused ("gauge") when the columns the gauge leaves free have
    a null space (`nullity`: the motions no hold fixes); ("data") when `J` is not a
    finite 2-d float array, `gauge` no bool mask of its columns, or `rtol` not finite
    and positive."""
    J, g = np.asarray(J), np.asarray(gauge)
    if not (
        J.ndim == 2
        and J.dtype.kind == "f"
        and np.isfinite(J).all()
        and g.dtype == bool
        and g.shape == (J.shape[1],)
    ):
        refuse(
            "data",
            "gauge",
            f"J {J.dtype}{J.shape}, gauge {g.dtype}{g.shape}",
            "a finite (rows, columns) float Jacobian and a (columns,) bool mask",
            "pass the replica's Jacobian over its free columns and the gauge's mask",
        )
    s0 = np.linalg.svd(J, compute_uv=False)[0] if J.size else 0.0
    left = nullity(J[:, ~g], rtol, s0)
    if left:
        refuse(
            "gauge",
            "gauge",
            f"{left} motions of the columns the gauge leaves free",
            "the data and the holds determine every free column (the singular values "
            f"above {rtol:g} of the Jacobian's largest)",
            "hold or observe the motions: the gauge's kind, its field, a held row",
        )
    return int(g.sum()) - nullity(J, rtol, s0)
