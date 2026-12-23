# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The checks of the fields, factors, holds and the gauge (`ir.checks`)."""

from __future__ import annotations

import numpy as np

from dsolve.expr import Graph, evaluate
from dsolve.factors import Objective
from dsolve.geometry import AnchoredDepth, poses

from ..analysis.admission import inside_box, rows_text
from ..analysis.holds import mask
from ..analysis.normal import chain, is_chain, leaves
from ..analysis.support import data_reads, reads, stepped, trace
from .. import types
from ..inputs import InitialRows, read_rows, side
from ..nodes import computed
from ..nodes import At, Count, Data, Derived, Factor, Landmark, Path, Term, Var
from ..nodes import slot, where
from ..objective import charted

#: a row is valid where its type's `defect` is within this of zero: an fp32 row is
#: off by ~1e-7, a mislaid one by O(0.1) (`geometry.poses.ROTATION_TOL`)
DEFECT_TOL = 1e-3
#: a pose chart's outer frames: (its chain's left end's, its right end's)
OUTER = {
    "right_world_from_cam": ("world", "cam"),
    "left_cam_from_world": ("cam", "world"),
}


def _rows(pb, f, slot: str, width: int):
    """`f`'s supplied `slot` (init, value) as fp64 rows (n, width), rows on their
    carrier as they are (`InitialRows`: a rule reduces them there); None: not
    supplied."""
    v = pb.input_data.get((f, slot))
    if v is None or isinstance(v, InitialRows):
        return v
    return read_rows(v, dtype=np.float64).reshape(-1, width)


def _pose(at: str, x, out, tol=None) -> None:
    """The pose rule (`tol`: a source's, `poses.check_source_rotations`; None:
    `check_rotations`) of SE3 rows `x`: host numbers judged on the host, a carrier's
    rows where they live but those its device check does not certify
    (`poses.certified`), which alone are read (`read_rows`: the verdict, the rows,
    their indices) and judged on the host."""
    of, source = None, tol is not None
    if isinstance(x, InitialRows):
        ok = poses.certified(x.value, tol if source else poses.ROTATION_TOL, source)
        if (got := read_rows(x, dtype=np.float64, rows=~ok)) is None:
            return
        x, of = got[0], (got[1], len(ok))
    if source:
        poses.check_source_rotations(at, x, out, tol, of=of)
    else:
        poses.check_rotations(at, x, out, of=of)


def _se3(f) -> bool:
    """Whether `f`'s rows are SE3 poses: an SE3 variable's, an SE3 schema's data."""
    if isinstance(f, Var):
        t = f.type
    elif isinstance(f, Data):
        t = f.schema.vartype
    else:
        return False
    return getattr(t, "kind", None) == "SE3"


def _defect(f, t, x, out) -> None:
    """The rows `x` of `f` as given: one whose `t.defect` is off zero is refused (the
    engine projects none). The defect is evaluated on the host: rows on a device are
    read there (`InitialRows`), the one rule that reads them whole."""
    x = read_rows(x, dtype=np.float64).reshape(-1, len(f.type.storage))
    names = [str(k) for k in range(x.shape[1])]
    g = Graph()
    rows = [g.lift(r) for r in t.defect([g.input(n) for n in names])]
    got = evaluate(rows, dict(zip(names, x.T)))
    off = np.abs(np.broadcast_arrays(x[:, 0], *got)[1:]).max(0, initial=0.0)
    if (bad := np.flatnonzero(~(off <= DEFECT_TOL))).size:
        why = f"a row's defect is zero to {DEFECT_TOL:g} (here {off[bad].max():.3g})"
        change = "supply valid rows: the engine projects none"
        out.add("data", where(f), f"rows {rows_text(bad)}", why, change)


def fields(pb, b, out, only=None) -> None:
    """`only`: the fields checked (None: every one)."""
    for f in pb.of(Var, Landmark):
        if only is not None and f not in only:
            continue
        vt, w = f.type, len(f.type.storage)
        checked = _se3(f) or types.declares(vt, "defect") or f.bounds
        x = _rows(pb, f, "init", w) if checked else None
        if x is None and b.size(f.space) and checked:
            why = "the field's rows are checked as given"
            out.add("data", where(f), "no initial rows", why, "supply init=")
        if x is not None and _se3(f):
            _pose(where(f), x, out)
        elif x is not None and types.declares(vt, "defect"):
            _defect(f, vt, x, out)
        if f.bounds is not None:
            _bounds(pb, f, x, out)
        if isinstance(f, Var) and f.image_size is not None:
            s = f.image_size
            if not (
                isinstance(s, Data) and s.space is f.space and s.schema.shape == (2,)
            ):
                out.add(
                    "camera",
                    where(f),
                    f"image_size {where(s)}",
                    "one (width, height) per row: a (2,) data field over its space",
                    "pass image_size= a (rows, 2) array",
                )
    for f in pb.of(Data):  # unbound: refused where a factor reads it (`factors`)
        mine = only is None or f in only
        if mine and _se3(f) and (x := _rows(pb, f, "value", 12)) is not None:
            _pose(where(f), x, out)


def _bounds(pb, f, x, out) -> None:
    vt, w = f.type, len(f.type.storage)

    def wide(v):  # (1 or rows, width)
        v = read_rows(v)
        return v.reshape(-1, w) if v.ndim == 2 else np.broadcast_to(v, (1, w))

    box = (side(pb, f, "lower", -1), side(pb, f, "upper", 1))  # (each built once)
    lo, hi = map(wide, box)
    bounded = np.flatnonzero((np.isfinite(lo) | np.isfinite(hi)).any(0))
    try:  # (worded as `problem.family.check_bounds`)
        boundable, tag = set(types.read(vt, "boundable")), types.read(vt, "tag")()
        why = f"{tag} can bound only {[vt.storage[k] for k in sorted(boundable)]}"
        change = "bound only those components, or name `boundable` in the type"
    except ValueError as e:  # storage unlike the tangent, no `boundable` declared
        boundable, why = set(), str(e)
        change = "name `boundable` in the type's manifold, or drop the "
        change += "bounds"
    named = [vt.storage[k] for k in bounded if k not in boundable]
    if named:
        out.add("bounds", where(f), f"bounds on {named}", why, change)
    else:
        # (a carrier reduces against the box as declared: (1,), (width,) or a row's)
        inside_box(f, x, *(box if isinstance(x, InitialRows) else (lo, hi)), out)


def sources(pb, out, only=None) -> list:
    """The derived fields of transform expressions, each an SE3 pose of SE3 rows (any
    other refused, "not_built"), their rows rotations as given (`only`: those of these
    fields); the ones of two or more items."""
    chains = []
    for d in pb.of(Derived):
        if not is_chain(d):
            continue
        items = chain(At(d, Path(d.space)))
        known = types.read(d.type, "kind") == "SE3" and d.type.convention in OUTER
        if not known or not all(_se3(x.field) for x, _ in items):
            out.add(
                "not_built",
                where(d),
                f"a {types.read(d.type, 'tag')()} expression of "
                f"{[where(x.field) for x, _ in items]}",
                "a transform expression is an SE3 pose of SE3 variables' and data's "
                "rows",
                "compose SE3 rows into an SE3 pose, or declare another function",
            )
            continue
        for f in dict.fromkeys(x.field for x, _ in items):
            if only is not None and f not in only:
                continue
            x = _rows(pb, f, "init" if isinstance(f, Var) else "value", 12)
            if x is not None:  # unbound: refused where read (`fields`, `factors`)
                _pose(where(f), x, out, poses.SOURCE_INPUT_TOL)
        if len(items) > 1:
            chains.append(d)
    return chains


def live(f: Factor) -> list:
    """The reads of `f` (its inputs, then its weight terms') through which its read
    closure (`support.reads`) reaches a tangent component."""
    got = reads(f)
    ats = (*f.inputs, *(w.at for w in f.weight if isinstance(w, Term)))
    return [at for at in ats if any(got.get(x) for x in leaves(at))]


def factors(pb, b, out, only=None) -> None:
    """`only`: the data fields whose rows are checked (None: every one)."""
    need = {}  # {a data field an evaluation reads (`support.data_reads`): its place}
    for f in pb.of(Factor):
        got = dict(f.inputs)
        terms = [w for w in f.weight if isinstance(w, Term)]
        for i, x in data_reads(f):
            place = "weight" if i is None else f"input {f.inputs[i].name!r}"
            need.setdefault(x.field, f"{where(f)} {place}")
        for a, r in zip(f.inputs, trace(f).reach):
            if not r.extent:
                continue
            cam, at = a.field, f"{where(f)} input {a.name!r}"
            size = cam.image_size if isinstance(cam, Var) else None
            if isinstance(size, Data):
                need.setdefault(size, at)
            if size is None:
                out.add(
                    "camera",
                    at,
                    f"{where(cam)} without image sizes",
                    "the residual reads the image's extent (its visibility test)",
                    "declare the camera with image_size=, or a validity that reads "
                    "none",
                )
        if isinstance(f.fn, Objective):
            _objective(b, f, out)
            data = [(d.name, tuple(d.shape), d.vartype) for d in f.fn.data]
            if isinstance(charted(slot(a.field)[0] for a in f.inputs), AnchoredDepth):
                data.append(("anchor", (2,), None))
            for name, shape, vt in data:
                d, at = got[name].field, f"{where(f)} input {name!r}"
                ok = (isinstance(d, Data) or computed(d)) and tuple(
                    d.schema.shape
                ) == shape
                dtype = _dtype(pb, d) if ok else None
                if not ok or dtype is None or dtype.kind != "f":
                    out.add(
                        "data",
                        at,
                        f"{where(d)} of {dtype}",
                        f"one {shape or 'scalar'} float per row: a data field",
                        f"read a float data field of per-row shape {shape}",
                    )
                elif only is not None and d not in only:
                    continue
                elif vt is not None and vt.kind == "SE3" and not _se3(d):
                    if (x := _rows(pb, d, "value", 12)) is not None:  # else `need`
                        _pose(at, x, out)  # an SE3 schema's: `fields`
        for w in terms:
            if only is None or w.at.field in only:
                _weight(pb, f, w, out, replaced=only is not None)
        _loss(f, out)
    for d, at in need.items():
        if (d, "value") not in pb.input_data and d not in b.sources:
            out.add(
                "data",
                at,
                f"{where(d)} without a value",
                "a factor's data are supplied with the problem: none is supplied later",
                "supply value=",
            )


def _objective(b, f, out) -> None:
    """An objective's own contract on the IR: the types its roles read (its
    `check_types`) and the tangent contract (`factors.objectives.base`): a role that
    moves (a variable it reads has a component not held in every row) reaches a
    residual row through its tangent (`support.stepped`), unless declared
    moves=False."""
    fn, step = f.fn, stepped(f)
    lm = charted(slot(a.field)[0] for a in f.inputs)
    roles = fn.roles_for(lm)  # its first inputs, in order (`objective.parameters`)

    def at(role: str) -> str:
        return f"{where(f)} input {role!r}"

    types = {r.name: a.field.type for r, a in zip(roles, f.inputs)}
    fn.check_types(at, types, lm, out)
    for i, (r, a) in enumerate(zip(roles, f.inputs)):
        if not r.moves or not a.field.type.tangent or i in step:
            continue
        ins = [x.field for x in leaves(a) if isinstance(x.field, Var)]
        if any(not mask(b, v).all() for v in ins):
            out.add(
                "role",
                at(r.name),
                "a residual that never reads the role's tangent",
                f"{fn.name}'s rows read {r.name!r} but never apply its step, so this "
                "factor would never move it",
                f"read it at the step, x.perturbed({r.name!r}); or declare "
                f"Role({r.name!r}, ..., moves=False) for a value-only read",
            )


def _loss(f, out) -> None:
    """The loss's scale is in the unit its function declares for its residual (`unit`,
    an objective's; none declared: the loss's own), and its invalid rule is set where
    the residual can be invalid."""
    loss, at = f.loss, f"{where(f)} loss"
    if loss is not None and loss.kind != "trivial":
        unit = getattr(f.fn, "unit", loss.unit)
        if loss.unit != unit:
            why = f"the residual is in {unit or 'no unit'}, the scale in "
            why += f"{loss.unit or 'none'} (pixels or squared pixels is ambiguous)"
            change = "pass a=Pixels(...) for a residual in pixels, else a plain number"
            out.add("unit", at, f"{loss.kind} a={loss.a!r}", why, change)
    if getattr(loss, "invalid", None) is None and trace(f).valid.op != "const":
        why = "the residual can be invalid: an invalid row costs what the rule says"
        change = "pass a loss with invalid='zero' (it leaves the cost) or 'ceiling'"
        out.add("setting", at, "an invalid rule unset", why, change)


def _weight(pb, f, w: Term, out, *, replaced: bool) -> None:
    """A weight term reads one number per row. A data field's are finite and >= 0
    (nonzero under a negative power), its coefficient >= 0. A -0.0 is a zero: no
    weight carries a validity in its sign."""
    d, at = w.at.field, f"{where(f)} weight"
    if not _scalar(d):
        why = "a weight term reads one number per row"
        out.add("data", at, f"a term of {where(d)}", why, "weight by a scalar field")
        return
    v = pb.input_data.get((d, "value")) if isinstance(d, Data) else None
    carried = isinstance(v, InitialRows)  # (reduced on its carrier, as a solve's)
    reduced = (replaced or carried) and v is not None and w.coeff >= 0
    if reduced and not v.bad_weight(w.power < 0):
        return
    if carried:  # (a refusal's rows alone read on the host, by the owner)
        v = read_rows(v, dtype=np.float64)
    x = np.zeros(0) if v is None else np.asarray(v)
    if x.dtype.kind == "f" and x.itemsize <= 8 and x.size and w.coeff >= 0:  # (in a
        lo, hi = x.min(), x.max()  # dtype float64 holds exactly: its extremes decide,
        # a NaN their min, exactly as rows; a wider one rounds into float64 below)
        if np.isfinite(lo) and np.isfinite(hi) and lo >= 0 and (lo > 0 or w.power >= 0):
            return
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x) | (x < 0) | ((x == 0) & (w.power < 0))
    if bad.any() or w.coeff < 0:
        out.add(
            "data",
            at,
            f"{where(d)}: {int(bad.sum())} rows, coefficient {w.coeff}",
            "a weight is a finite number >= 0, never NaN, so are its terms",
            "weight by finite values >= 0 (0.0: the observation's weight is none)",
        )


def _dtype(pb, d: Data):
    """`d`'s dtype: its schema's, else its supplied value's; None: unknown."""
    if d.schema.dtype is not None:
        return np.dtype(d.schema.dtype)
    v = pb.input_data.get((d, "value"))  # a dtype read in place (a solve's rows)
    t = None if v is None else v.dtype if hasattr(v, "dtype") else np.asarray(v).dtype
    return None if t is None else np.dtype(str(t).removeprefix("torch."))


def _scalar(f) -> bool:
    if isinstance(f, Data):
        return f.schema.shape == ()
    return isinstance(f, Count) or len(f.type.storage) == 1


def held(pb, b, out) -> None:
    """A gauge is declared, and can say what it holds of its field's rows."""
    if not pb.gauges:
        out.add(
            "gauge",
            "gauge",
            "no gauge",
            "a solve's world is the gauge's, or the data's under Gauge()",
            "declare the gauge: Gauge() when the data fix the world",
        )
    for g in pb.gauges:  # asked of the rows the checks above passed
        if g.field is not None and not out:
            mask(b, g.field)
