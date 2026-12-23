# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""`Problem`: WHAT is solved -- every setting that can move a result.

    pb = Problem("dense_ba")
    pose = pb.variables("pose", SE3("world_from_cam"), init=...)  # retained families
    depth = pb.landmarks("depth", AnchoredDepth(InvDepth()), init=..., host=...,
                         pixel=..., bounds=lower(1e-6))
    obs = Star(depth, edges=...)
    pb.add("reproj", reprojection(), obs, refs=dict(host=pose[obs.host], ...),
           data=dict(uv=...), weight=(certainty, 1.0 / obs.views_per_host),
           loss=CauchyLoss(a=Pixels(2.0), invalid="ceiling"))
    pb.solver, pb.gauge, pb.phases = \
        TrustRegion(...), Gauge("first_frame_scale", "pose"), ()

`add` validates its factor at once and raises every reason together
(`dsolve.errors.Refused`); `validate` checks the whole problem (solver, gauge, phases,
coverage) and is what `compile` calls first. `signature()` is
derived from the inputs' binding times (`problem.bindtime.digests`).
"""

from __future__ import annotations

from collections.abc import Mapping

import math
from dataclasses import replace

import numpy as np

from dsolve.errors import Collector, Refusal, Refused
from dsolve.factors.loss import Loss, TrivialLoss, starts
from dsolve.expr import Expr, Graph, toposort
from dsolve.expr.memo import weak_memo
from dsolve.factors.objectives.base import Inputs, Objective
from dsolve.geometry.landmarks import AnchoredDepth

from . import _arrays as A
from . import derived as D
from .family import (
    SOURCE_INPUT_TOL,
    Bounds,
    CameraRows,
    LandmarkFamily,
    Ref,
    VariableFamily,
    check_landmarks,
    check_rotations,
    check_source_rotations,
    check_variable,
    held_mask,
)
from .incidence import ComputedRows, Rows
from .incidence import Index, Indexed, NoLandmark, PerObservation, Star, Tracks
from .settings import Gauge, Phase, TrustRegion


@weak_memo(256)
def _expression_digest(objective, roles: tuple, landmark, obs_level: tuple) -> str:
    """`objective.expression_digest` over the Inputs of `roles` ((role, VarType,
    level), ...), the landmark kind (None: no landmark) and the observation level:
    frozen settings and types, so built once per key."""
    return objective.expression_digest(_inputs(objective, roles, landmark, obs_level))


def _inputs(objective, roles: tuple, landmark, obs_level: tuple) -> Inputs:
    return Inputs(
        Graph(),
        types={k: t for k, t, _ in roles},
        free={k: t.tangent > 0 for k, t, _ in roles},
        levels={k: lv for k, _, lv in roles},
        datums=objective.data,
        landmark=landmark,
        landmark_free=landmark is not None,
        obs_level=obs_level,
        landmark_level=("landmark",),
    )


@weak_memo(256)
def _traced(objective, roles: tuple, landmark, obs_level: tuple) -> tuple:
    """(always valid, reached): what `Problem.add` reads from `objective`'s residual
    over symbolic inputs -- whether its validity is constant True, and the input names
    its rows reach -- keyed as `_expression_digest` (the same inputs: frozen settings
    and types), so traced once per key."""
    res = objective.residual(_inputs(objective, roles, landmark, obs_level))
    valid = res.valid
    always = valid is True or (
        isinstance(valid, Expr) and valid.kind == "b" and valid.is_const(True)
    )
    return always, frozenset(
        e.val
        for e in toposort([r for r in res.rows if isinstance(r, Expr)])
        if e.op == "in"
    )


def held_landmarks(problem, lf) -> Refusal | None:
    """Landmarks are eliminated, never held: the phases holding the landmark family `lf`
    (`Problem.validate`'s refusal)."""
    held = [k for k, p in enumerate(problem.phases) if lf.name in dict(p.hold)]
    if not held:
        return None
    return Refusal(
        "not_built",
        f"phases{held}.hold",
        f"landmarks {lf.name!r} held",
        "a phase holds variable families; landmarks are eliminated, never held",
        f"drop {lf.name!r} from the phases' holds "
        "(constant points: fixed_point_reprojection on NoLandmark)",
    )


def _check_tangents(where, objective, roles, refs, reached, out) -> None:
    """The tangent contract (`dsolve.factors.objectives.base`): a role whose family moves
    (a free component, a row not held) reaches a residual row through its tangent
    (`reached`: the input names the rows reach), unless the role is declared
    `moves=False` (read for its value)."""
    for role in roles:
        fam = refs[role.name].family
        if (
            not role.moves
            or not fam.type.tangent
            or fam.constant is not None
            and A.host(fam.constant).all()
        ):
            continue
        if not any(n.startswith(f"d.{role.name}.") for n in reached):
            out.add(
                "role",
                f"{where} ref {role.name!r}",
                "a residual that never reads the role's tangent",
                f"{objective.name}'s rows read {role.name!r} but never apply its step, "
                "so this factor would never move it",
                f"read it at the step, x.perturbed({role.name!r}); or declare "
                f"Role({role.name!r}, ..., moves=False) for a value-only read",
            )


def _check_landmark_step(where, objective, lm, reached, out) -> None:
    """The tangent contract for the observed landmark: rows that read its value reach
    its tangent too, else the solve would take them as independent of it."""
    values = {f"landmark.{c}" for c in lm.kind.chart.storage}
    if values & reached and not any(n.startswith("d.landmark.") for n in reached):
        out.add(
            "landmark",
            f"{where} landmark {lm.name!r}",
            "a residual that reads the landmark without its step",
            f"{objective.name}'s rows read {lm.name!r} but never apply its step, so "
            "the solve would treat them as independent of it",
            "read it at the step: x.inverse_depth()"
            if isinstance(lm.kind, AnchoredDepth)
            else "read it at the step: x.landmark_kind.chart.perturb(*x.landmark())",
        )


class FactorFamily:
    """One `Problem.add`: an objective over an incidence's observations, its refs, data,
    weight terms and loss."""

    def __init__(self, name, objective, incidence, refs, data, weight, loss):
        # Snapshot topology only after validation; callers retain ownership of their
        # input tables.
        lm = incidence.landmark  # its host table frozen once, by Problem.landmarks
        if isinstance(incidence, Star):
            inc = Star(lm, A.frozen(incidence.edges), _only_hosts=incidence.only_hosts)
        elif isinstance(incidence, Tracks):
            inc = Tracks(
                lm,
                A.frozen(incidence.landmark_rows),
                {k: A.frozen(v) for k, v in incidence.index_arrays.items()},
                incidence.injective,
            )
        else:
            inc = NoLandmark(incidence.count)
        self.name, self.objective, self.incidence = name, objective, inc
        held: list = []  # (a table given, its frozen copy): one copy per object given

        def once(t):
            hit = next((f for g, f in held if g is t), None)
            if hit is None:
                held.append((t, hit := A.frozen(t)))
            return hit

        # (one object at two references stays one: a map's identity, `to_ir`'s tag)
        rebind = lambda i: Index(inc, i.base, tuple(once(t) for t in i.tables))
        self.refs = {k: Ref(r.family, rebind(r.index)) for k, r in refs.items()}
        self.data = {
            k: Indexed(v[0], rebind(v[1])) if isinstance(v, tuple) else v
            for k, v in data.items()
        }
        self.loss = loss
        self.weight = tuple(
            PerObservation(inc, m.name, m.power, m.coeff)
            if isinstance(m, PerObservation)
            else m
            for m in weight
        )

    @property
    def count(self) -> int:
        return self.incidence.count

    @property
    def physical_refs(self) -> dict:
        """The parameter-domain refs (`problem.derived.physical_refs`: a derived ref as
        its sources'), derived from the current `refs` at every read, never a second
        copy of them."""
        return D.physical_refs(self.refs, f"factor {self.name!r}")

    @property
    def math(self) -> tuple:
        """What the signature reads that no attribute holds: the objective's math
        over its roles and the loss's (two classes alike in name and settings, not in
        formula, differ), and the row classes of two roles reading one derived family
        (`derived.aliases`)."""
        lm = self.incidence.landmark
        roles = tuple(
            sorted((k, r.family.type, r.index.level) for k, r in self.refs.items())
        )
        lm = None if lm is None else lm.kind
        obs = self.incidence.observation_level
        loss = self.loss.describe()
        return (
            _expression_digest(self.objective, roles, lm, obs),
            loss["curved"],
            loss["expression"],
            D.aliases(self),
        )

    def __repr__(self):
        return (
            f"FactorFamily({self.name!r}, {self.objective.name}, "
            f"{self.incidence.kind}, n={self.count})"
        )


class Problem:
    """WHAT is solved (module docstring). `solver`: the trust region (`TrustRegion`);
    `gauge`: a `Gauge` (default `Gauge("none")`: nothing held); `phases`: `Phase`s whose
    iterations sum to `solver.max_num_iterations` (empty: one phase)."""

    def __init__(
        self,
        name: str,
        *,
        observation_contract=None,
    ):
        self.observation_contract = observation_contract
        self.name = str(name)
        self.families: dict = {}  # retained: name -> VariableFamily
        self.landmark_families: dict = {}  # eliminated: name -> LandmarkFamily
        self.derived_families: dict = {}  # read-only: name -> DerivedFamily
        self.factors: dict = {}  # name -> FactorFamily
        self.solver = TrustRegion()
        self.gauge = Gauge("none")
        self.phases: tuple = ()

    # ------------------------------------------------------------------------- families
    def _taken(self, name: str, kind: str, out: Collector) -> None:
        if not isinstance(name, str) or not name.isidentifier():
            out.add(
                "duplicate_name",
                f"{kind} {name!r}",
                repr(name),
                "a name is a Python identifier",
                "use letters, digits and underscores",
            )
        elif (
            name in self.families
            or name in self.landmark_families
            or name in self.derived_families
            or name in self.factors
        ):
            out.add(
                "duplicate_name",
                f"{kind} {name!r}",
                name,
                "the name is already used",
                "choose another name",
            )

    def variables(
        self, name: str, type, init, *, constant=None, bounds: Bounds | None = None
    ) -> VariableFamily:
        """A retained family of `type` with initial rows `init` (count, width) in the
        type's storage order; a camera family takes
        `init=CameraRows(params, image_size)` (or bare params when no objective needs
        image sizes)."""
        out = Collector()
        self._taken(name, "variables", out)
        image_size = None
        if isinstance(init, CameraRows):
            init, image_size = init.params, init.image_size
        check_variable(self, name, type, init, constant, bounds, image_size, out)
        out.raise_any()
        fam = VariableFamily(self, name, type, init, constant, bounds, image_size)
        self.families[name] = fam
        return fam

    def landmarks(
        self,
        name: str,
        landmark,
        init,
        *,
        host=None,
        pixel=None,
        bounds: Bounds | None = None,
        ordered: bool = False,
    ) -> LandmarkFamily:
        """An eliminated family of `landmark` (AnchoredDepth: `host` (N,) views and
        `pixel` (N, 2) host pixels; Point3: neither) with initial values `init` in its
        chart's storage (an inverse depth alpha per landmark). `ordered`: the
        landmarks are grouped by host in view order (`host` nondecreasing), declared:
        a class whose kernels compute the owner and member addresses of the factors
        that eliminate them reads no table of them (EXPLAIN's "rows of": `regular`)."""
        out = Collector()
        self._taken(name, "landmarks", out)
        check_landmarks(name, landmark, init, host, pixel, bounds, out)
        out.raise_any()
        fam = LandmarkFamily(
            self, name, landmark, init, A.frozen(host), pixel, bounds, ordered
        )
        self.landmark_families[name] = fam
        return fam

    def images(
        self,
        name: str,
        *,
        frames,
        sensors=None,
        image_frame=None,
        image_sensor=None,
        pose: str = "world_from_cam",
    ) -> D.Images:
        """A rig's images: image i is frame row `image_frame[i]` of `frames` (SE3, a
        rig's pose: world_from_rig, or rig_from_world under "cam_from_world") seen by
        sensor row `image_sensor[i]` of `sensors` (SE3, a sensor's calibration:
        cam_from_rig, or rig_from_cam under "world_from_cam"). `images.pose` is each
        image's world_from_cam, world_from_rig * inverse(cam_from_rig) (`pose=
        "cam_from_world"`: its inverse, of that type): read-only
        (`dsolve.problem.derived`); factors read it as any pose family,
        `pose=images.pose[obs.indices["image"]]`. Fixed or free calibration is the
        sensors' holds; the reference sensor is a held identity row. Without `sensors`
        an image is a frame's camera (image_frame None: one per frame row, in order),
        and `images.pose` of the frames' own type indexes `frames` itself."""
        out = Collector()
        self._taken(name, "images", out)
        out.raise_any()
        imgs = D.images(
            self, name, frames, sensors, image_frame, image_sensor, pose, out
        )
        out.raise_any()
        if not imgs.pose.lowered:
            self.derived_families[name] = imgs.pose
        return imgs

    # -------------------------------------------------------------------------- factors
    def add(
        self,
        name: str,
        objective: Objective,
        incidence,
        *,
        refs: dict,
        data: dict | None = None,
        weight=1.0,
        loss: Loss | None = None,
    ) -> FactorFamily:
        """A factor family: `objective` over every observation of `incidence`, reading
        `refs` (role -> Ref) and `data` (name -> (n_obs, ...) array, or (table, index):
        a (rows, ...) table and an `Index` of `incidence` naming each observation's row,
        e.g. the constant points of `fixed_point_reprojection` per point). `weight`: a
        number, an (n_obs,) array, a per-observation quantity of the incidence (`1.0 /
        obs.views_per_host`) or a tuple of these, multiplied (Ceres' ScaledLoss; a
        weight <= 0 contributes nothing). `loss`: the robust loss (TrivialLoss() when
        None); its `invalid` rule must be set when the objective's residual can be
        invalid (a reprojection's point behind its camera, a depth prior's non-positive
        depth), and is recorded as "zero" when the residual is always valid. A role
        whose family moves must reach a residual row through its tangent (the tangent
        contract, `dsolve.factors.objectives.base`).

        On a Star with edges, a plain datum or weight array can instead be
        Rows(row_shape, dtype). Its count comes from the Star. Supply the
        missing rows with Prepared.load(sources=...) before solving."""
        out = Collector()
        where = f"factor {name!r}"
        self._taken(name, "factor", out)
        data = {} if data is None else dict(data)
        loss = TrivialLoss() if loss is None else loss
        if not isinstance(objective, Objective):
            out.add(
                "role",
                where,
                repr(objective),
                "the objective is a dsolve.factors objective",
                "pass reprojection(), log_depth_prior(), ...",
            )
        if not isinstance(incidence, (Star, Tracks, NoLandmark)):
            out.add(
                "landmark",
                where,
                repr(incidence),
                "the incidence is Star, Tracks or NoLandmark",
                "pass Star(landmarks, edges), Star.hosts_only(), Tracks(...) or "
                "NoLandmark(count)",
            )
        if not isinstance(objective, Objective) or not isinstance(
            incidence, (Star, Tracks, NoLandmark)
        ):
            out.raise_any()

        def sized(x: Rows):
            if (
                not isinstance(incidence, Star)
                or incidence.only_hosts
                or str(x.dtype) not in ("float16", "float32", "float64")
            ):
                out.add(
                    "data",
                    where,
                    repr(x),
                    "source rows need Star edges and float16, float32 or float64",
                    "supply complete rows",
                )
            return replace(x, shape=(incidence.count, *x.shape))

        def declared(x):
            if isinstance(x, ComputedRows) and isinstance(x.rows, Rows):
                return replace(x, rows=sized(x.rows))
            return sized(x) if isinstance(x, Rows) else x

        data = {k: declared(x) for k, x in data.items()}
        weight = (
            tuple(declared(x) for x in weight)
            if isinstance(weight, (tuple, list))
            else declared(weight)
        )
        sound = self._check_family(where, objective, incidence, refs, data, out)
        weight = self._check_weight(where, weight, incidence, out)
        self._check_loss(where, objective, loss, out)
        if sound:
            objective.check(where, refs, incidence, out)
        if not out:
            loss = self._invalid_rule(where, objective, loss, refs, incidence, out)
        out.raise_any()
        if loss.slots:
            starts([loss, *(f.loss for f in self.factors.values())])
        fam = FactorFamily(name, objective, incidence, dict(refs), data, weight, loss)
        self.factors[name] = fam
        return fam

    def _invalid_rule(self, where, objective, loss, refs, incidence, out) -> Loss:
        """`loss` with its invalid rule: "zero" where unset and every observation is
        valid (never read), refused where unset and the residual can be invalid; the
        expression's checks (`check_factor_expression`) into `out` too."""
        always = self.check_factor_expression(where, objective, refs, incidence, out)
        if loss.invalid is None and always:
            return replace(loss, invalid="zero")
        if loss.invalid is None:
            out.add(
                "setting",
                f"{where} loss",
                f"{loss.kind} loss with invalid unset",
                f"{objective.name}'s residual can be invalid, and an invalid "
                "observation costs what the loss's invalid rule says",
                "pass invalid='zero' (an invalid observation leaves the cost) or "
                "invalid='ceiling' (it "
                "costs 1/2 weight rho(25 a^2), the cost of a residual of norm 5 a)",
            )
        return loss

    @staticmethod
    def check_factor_expression(where, objective, refs, incidence, out):
        """Shared expression/tangent validation for complete and structural inputs."""
        lm = incidence.landmark
        roles = objective.roles_for(None if lm is None else lm.kind)
        always, reached = _traced(
            objective,
            tuple(sorted((k, r.family.type, r.index.level) for k, r in refs.items())),
            None if lm is None else lm.kind,
            incidence.observation_level,
        )
        _check_tangents(where, objective, roles, refs, reached, out)
        if lm is not None:
            _check_landmark_step(where, objective, lm, reached, out)
        return always

    def _check_landmark(self, where, objective, incidence, out) -> None:
        if not all(isinstance(c, type) for c in objective.landmarks):
            raise TypeError(
                f"{type(objective).__name__}.landmarks {objective.landmarks!r}: the "
                "landmark classes it observes (Point3, AnchoredDepth), not their names"
            )
        names = ", ".join(c.__name__ for c in objective.landmarks)
        lm = incidence.landmark
        if lm is None:
            if objective.landmarks:
                out.add(
                    "landmark",
                    where,
                    f"{objective.name} on NoLandmark",
                    f"{objective.name} observes a landmark ({names})",
                    "use a Star or Tracks incidence",
                )
            return
        if self.landmark_families.get(lm.name) is not lm:
            out.add(
                "unknown_family",
                where,
                f"landmarks {lm.name!r}",
                "the landmark family is another problem's",
                "build the incidence on this problem's landmark family",
            )
        if not isinstance(lm.kind, objective.landmarks):
            out.add(
                "landmark",
                where,
                f"{objective.name} observing {type(lm.kind).__name__}",
                f"{objective.name} observes {names or 'no landmark'}",
                "use an objective written for this landmark type (or NoLandmark)",
            )

    def _check_family(self, where, objective, incidence, refs, data, out) -> bool:
        """A factor's landmark, refs and data into `out` (at `add`, and again at
        `validate`: each may be changed in place after `add`). -> whether the landmark
        and the refs passed (`objective.check` reads them)."""
        landmark_checks, ref_checks = Collector(), Collector()
        self._check_landmark(where, objective, incidence, landmark_checks)
        out.extend(landmark_checks.refusals)
        if not landmark_checks:
            roles = objective.roles_for(
                None if incidence.landmark is None else incidence.landmark.kind
            )
            self._check_refs(where, roles, refs, incidence, ref_checks)
            if not ref_checks:
                D.physical_refs(refs, where, ref_checks)
            out.extend(ref_checks.refusals)
        self._check_data(where, objective, data, incidence, refs, out)
        return not landmark_checks and not ref_checks

    def _check_refs(self, where, roles, refs, incidence, out) -> None:
        want = {r.name: r for r in roles}
        if not isinstance(refs, Mapping):
            out.add(
                "role",
                where,
                repr(refs),
                "refs is a dict role -> family[index]",
                f"pass refs for {sorted(want)}",
            )
            return
        for k in sorted(set(want) - set(refs)):
            out.add(
                "role",
                f"{where} ref {k!r}",
                "missing",
                f"the objective reads the role {k!r}",
                f"pass {k}=<family>[<index>]",
            )
        for k in sorted(set(refs) - set(want)):
            out.add(
                "role",
                f"{where} ref {k!r}",
                "unexpected",
                f"the objective's roles are {sorted(want)}",
                f"drop {k!r}",
            )
        for k in sorted(set(refs) & set(want)):
            ref, rw = refs[k], f"{where} ref {k!r}"
            if not isinstance(ref, Ref):
                out.add(
                    "role",
                    rw,
                    repr(ref),
                    "a ref is family[index]",
                    "index a family with an incidence's Index",
                )
                continue
            fam = ref.family
            if (
                self.families.get(fam.name) is not fam
                and self.derived_families.get(fam.name) is not fam
            ):
                out.add(
                    "unknown_family",
                    rw,
                    f"family {fam.name!r}",
                    "the family is not this problem's",
                    "declare it with this problem's variables()",
                )
                continue
            if not want[k].binds(fam.type):
                out.add(
                    "role",
                    rw,
                    f"a {fam.type.tag()} family",
                    f"the role {k!r} reads a {want[k].describe()}",
                    f"pass a {want[k].describe()} family",
                )
            if ref.index.incidence is not incidence:
                out.add(
                    "index",
                    rw,
                    f"an index of another incidence ({ref.index.incidence.describe()})",
                    "an index names rows per observation of this factor's incidence",
                    "index with this incidence's obs.host / obs.target / ...",
                )
                continue
            ref.index.check(fam.count, rw, out)

    def _check_data(self, where, objective, data, incidence, refs, out) -> None:
        want = {d.name: d for d in objective.data}
        for k in sorted(set(want) - set(data)):
            out.add(
                "data",
                f"{where} data {k!r}",
                "missing",
                f"{objective.name} reads {k!r}",
                f"pass data={{{k!r}: array}}",
            )
        for k in sorted(set(data) - set(want)):
            out.add(
                "data",
                f"{where} data {k!r}",
                "unexpected",
                f"{objective.name} reads {sorted(want)}",
                f"drop {k!r}",
            )
        n, physical = incidence.count, {}
        for k in sorted(set(want) & set(data)):
            x, shp, w = data[k], (n,) + tuple(want[k].shape), f"{where} data {k!r}"
            if isinstance(x, ComputedRows):
                cam = getattr(refs.get(x.extent_role), "family", None)
                name_ok = isinstance(x.leaf, str) and x.leaf and x.leaf not in data
                first = physical.setdefault(x.leaf, x) if name_ok else x
                dtype = str(getattr(x.rows, "dtype", None)).removeprefix("torch.")
                if (
                    not name_ok
                    or first.rows is not x.rows
                    or first.units != x.units
                    or getattr(cam, "image_size", None) is None
                    or want[k].units != x.result_units
                    or shp[1:] != (2,)
                    or dtype != x.stored_dtype
                ):
                    want_read = (
                        "named native rows and a camera extent in declared units"
                    )
                    out.add("data", w, "computed rows", want_read, "check its operands")
                x = x.rows
            if isinstance(x, tuple):
                rows = (
                    x[0]
                    if self._check_indexed(w, x, tuple(want[k].shape), incidence, out)
                    else None
                )
            elif not A.is_array(x) or A.dtype_kind(x) != "float" or A.shape(x) != shp:
                out.add(
                    "data",
                    w,
                    A.describe(x),
                    f"one {want[k].shape or 'scalar'} float per observation "
                    f"({n} observations)",
                    f"pass a float array of shape {shp}",
                )
                rows = None
            else:
                rows = x
            if rows is not None and want[k].vartype is not None:
                if isinstance(rows, Rows):
                    out.add(
                        "data",
                        w,
                        repr(rows),
                        "typed poses need their values at prepare",
                        "supply complete rows",
                    )
                else:
                    check_rotations(w, want[k].vartype, rows, out)

    @staticmethod
    def _check_indexed(where, x, shape, incidence, out) -> bool:
        """(table, index): a (rows,) + `shape` float table and an `Index` of `incidence`
        reaching rows of it. -> whether the table is well-formed (its rows are then
        checked as the datum's type)."""
        if len(x) != 2 or not isinstance(x[1], Index):
            got = ", ".join(
                A.describe(v) if A.is_array(v) else type(v).__name__ for v in x
            )
            out.add(
                "data",
                where,
                f"a tuple ({got})",
                "an indexed datum is (table, index): an Index of the incidence per "
                "observation",
                "pass (table, obs.indices[...].map(...))",
            )
            return False
        if (
            not A.is_array(x[0])
            or A.dtype_kind(x[0]) != "float"
            or tuple(A.shape(x[0])[1:]) != shape
            or len(A.shape(x[0])) != 1 + len(shape)
        ):
            out.add(
                "data",
                where,
                f"table {A.describe(x[0])}",
                f"a table of {shape or 'scalar'} float rows",
                f"pass a float array of shape (rows,) + {shape}",
            )
            return False
        if x[1].incidence is not incidence:
            out.add(
                "index",
                where,
                f"an index of another incidence ({x[1].incidence.describe()})",
                "an index names rows per observation of this factor's incidence",
                "index with this incidence's obs.indices[...]",
            )
        else:
            x[1].check(A.shape(x[0])[0], where, out)
        return True

    def _check_weight(self, where, weight, incidence, out) -> tuple:
        terms = tuple(weight) if isinstance(weight, (tuple, list)) else (weight,)
        n, checked = incidence.count, []
        for m in terms:
            if isinstance(m, PerObservation):
                if m.incidence is not incidence:
                    out.add(
                        "index",
                        f"{where} weight",
                        m.name,
                        "a quantity of another incidence",
                        "use this incidence's quantity",
                    )
                checked.append(m)
            elif isinstance(m, (int, float)) and not isinstance(m, bool):
                if not math.isfinite(m):
                    out.add(
                        "setting",
                        f"{where} weight",
                        repr(m),
                        "a weight is finite",
                        "pass a finite number",
                    )
                checked.append(float(m))
            elif A.is_array(m) and A.dtype_kind(m) == "float" and A.shape(m) == (n,):
                checked.append(m)
            else:
                out.add(
                    "data",
                    f"{where} weight",
                    A.describe(m),
                    f"a weight term is a number, a ({n},) float array or a "
                    "per-observation quantity",
                    f"pass a ({n},) float array",
                )
        return tuple(checked)

    def _check_loss(self, where, objective, loss, out) -> None:
        if not isinstance(loss, Loss):
            out.add(
                "setting",
                f"{where} loss",
                repr(loss),
                "a loss is a dsolve.factors Loss",
                "pass CauchyLoss(...), HuberLoss(...), TrivialLoss(), ...",
            )
            return
        if loss.kind == "trivial":
            return
        if objective.unit == "pixels" and loss.unit != "pixels":
            out.add(
                "unit",
                f"{where} loss",
                f"{loss.kind} a={loss.a!r}",
                f"{objective.name}'s residual is in original-image pixels; a unitless "
                "scale is ambiguous (pixels or squared pixels)",
                f"pass a=Pixels({loss.params[0]!r}) (the scale in pixels)",
            )
        if objective.unit is None and loss.unit == "pixels":
            out.add(
                "unit",
                f"{where} loss",
                f"{loss.kind} a={loss.a!r}",
                f"{objective.name}'s residual is unitless",
                "pass a plain number",
            )

    # ------------------------------------------------------------------------ the whole
    def validate(self) -> None:
        """Every factor's checks of `add` again (its landmark, refs, indices and data,
        each changeable in place after `add`), then the problem-wide refusals, all at
        once (`_check_whole`)."""
        out = Collector()
        for f in self.factors.values():
            where = f"factor {f.name!r}"
            if self._check_family(where, f.objective, f.incidence, f.refs, f.data, out):
                f.objective.check(where, f.refs, f.incidence, out)
        out.raise_any()
        self._check_whole()

    def _check_whole(self) -> None:
        """The problem-wide refusals (all at once): the solver's type, the gauge, the
        phases, unobserved landmarks, a landmark scope over dependent landmarks, a rig
        row the problem leaves undetermined (`derived.check_rigs`), a row a derived
        family reads that is not a rotation as given
        (`family.check_source_rotations`)."""
        out = Collector()
        if not isinstance(self.solver, TrustRegion):
            out.add(
                "setting",
                "solver",
                repr(self.solver),
                "the solver is a TrustRegion",
                "set problem.solver = TrustRegion(...)",
            )
        elif self.solver.use_projected_line_search and any(
            isinstance(f.incidence, Star)
            and isinstance(f.incidence.landmark.kind, AnchoredDepth)
            for f in self.factors.values()
        ):
            out.add(
                "setting",
                "solver",
                "use_projected_line_search=True on dense anchored-depth stars",
                "the dense route does not use projected line search",
                "set TrustRegion(use_projected_line_search=False)",
            )
        observed = {
            f.incidence.landmark.name
            for f in self.factors.values()
            if f.incidence.landmark is not None
        }
        for name in sorted(set(self.landmark_families) - observed):
            out.add(
                "landmark",
                f"landmarks {name!r}",
                "a landmark family no factor observes",
                "its landmarks are undetermined",
                "add a factor on it or drop it",
            )
        g = self.gauge
        if not isinstance(g, Gauge):
            out.add(
                "gauge",
                "gauge",
                repr(g),
                "the gauge is a Gauge; Gauge('none') holds nothing",
                "set problem.gauge = Gauge('none') or Gauge(kind, family)",
            )
        elif g.kind != "none":
            fam = self.families.get(g.family)
            if g.family in self.derived_families:
                out.add(
                    "gauge",
                    "gauge",
                    f"{g.kind} on derived {g.family!r}",
                    "the gauge holds a variable family's rows; a derived family's are "
                    "read-only",
                    "name its frames family",
                )
            elif fam is None:
                out.add(
                    "unknown_family",
                    "gauge",
                    f"family {g.family!r}",
                    "no such variable family",
                    f"name one of {sorted(self.families)}",
                )
            elif fam.type.kind != "SE3":
                out.add(
                    "gauge",
                    "gauge",
                    f"{g.kind} on {fam.type.tag()}",
                    "the gauge holds an SE3 family's rows",
                    "name the pose family",
                )
        if not isinstance(self.phases, tuple) or not all(
            isinstance(p, Phase) for p in self.phases
        ):
            out.add(
                "phase",
                "phases",
                repr(self.phases),
                "phases is a tuple of Phase",
                "set a tuple of Phase(...)",
            )
        elif self.phases:
            total = sum(p.iterations for p in self.phases)
            if (
                isinstance(self.solver, TrustRegion)
                and total != self.solver.max_num_iterations
            ):
                out.add(
                    "phase",
                    "phases",
                    f"{total} iterations in phases",
                    f"solver.max_num_iterations is {self.solver.max_num_iterations}",
                    "make the phases' iterations sum to max_num_iterations",
                )
            for k, p in enumerate(self.phases):
                for fam_name, names in p.hold:
                    fam = self.families.get(fam_name)
                    if fam is None and fam_name in self.landmark_families:
                        continue  # held_landmarks below
                    if fam_name in self.derived_families:
                        out.add(
                            "phase",
                            f"phases[{k}].hold",
                            f"derived {fam_name!r}",
                            "a phase holds variable families; a derived family's rows "
                            "are read-only",
                            "hold its source families (frames, sensors)",
                        )
                        continue
                    if fam is None:
                        out.add(
                            "unknown_family",
                            f"phases[{k}].hold",
                            f"family {fam_name!r}",
                            "no such variable family",
                            f"name one of {sorted(self.families)}",
                        )
                        continue
                    bad = [n for n in names if n not in fam.type.tangent_names]
                    if bad:
                        out.add(
                            "phase",
                            f"phases[{k}].hold",
                            f"{fam_name}: {bad}",
                            f"{fam.type.tag()} moves {fam.type.tangent_names}",
                            "hold components it moves",
                        )
            out.extend(
                r
                for lf in self.landmark_families.values()
                if (r := held_landmarks(self, lf)) is not None
            )
        if isinstance(self.solver, TrustRegion) and self.solver.scope == "landmark":
            self._check_landmark_scope(out)
        D.check_rigs(self, out)
        for name, fam in D.source_families(self).items():
            check_source_rotations(
                f"variables {name!r}", fam.type, fam.init, out, SOURCE_INPUT_TOL
            )
        out.raise_any()

    def _check_landmark_scope(self, out: Collector) -> None:
        """TrustRegion(scope="landmark") decides each landmark alone: refused unless the
        landmarks are independent -- scalar (an observation reads one landmark row),
        every variable family a factor reads held in every phase that runs (each column
        held by its constant row or component, the gauge's row 0, or the phase holding
        its component -- the union, as the solve holds them: a moving pose, camera,
        scale or per-observation family couples the landmarks it touches) -- and without
        the projected line search (it searches the whole step)."""
        lm = "under TrustRegion(scope='landmark')"
        if not self.landmark_families:
            out.add(
                "setting",
                "solver",
                f"no landmark family {lm}",
                "the landmark scope decides each landmark",
                "scope='global'",
            )
        for f in self.landmark_families.values():
            if f.type.tangent != 1:
                out.add(
                    "not_built",
                    f"landmarks {f.name!r}",
                    f"a {f.type.tangent}-dimensional landmark {lm}",
                    "the landmark scope decides scalar landmarks",
                    "a scalar landmark (AnchoredDepth), or scope='global'",
                )
        if self.solver.use_projected_line_search:
            out.add(
                "not_built",
                "solver",
                f"use_projected_line_search=True {lm}",
                "the projected line search searches the whole step",
                "use_projected_line_search=False, or scope='global'",
            )
        if not isinstance(self.phases, tuple) or not all(
            isinstance(p, Phase) for p in self.phases
        ):
            return  # refused above
        runs = [
            (k, p)
            for k, p in enumerate(
                self.phases or (Phase(self.solver.max_num_iterations),)
            )
            if p.iterations > 0
        ]
        g = self.gauge
        for name in sorted(
            {
                r.family.name
                for fam in self.factors.values()
                for r in fam.physical_refs.values()
            }
        ):
            f = self.families[name]
            rows = held_mask(f, g)  # (count, tangent): constant rows, components, gauge
            free = [
                k
                for k, p in runs
                if not (rows | np.isin(f.type.tangent_names, p.held(name))).all()
            ]
            if free:
                out.add(
                    "setting",
                    f"variables {name!r}",
                    ("moves" if not self.phases else f"moves in phases {free}")
                    + f" {lm}",
                    "a moving variable a factor reads couples the landmarks it touches",
                    f"hold {name!r} (constant rows, or every component in each phase), "
                    "or scope='global'",
                )

    def signature(self) -> str:
        """A digest (hex) of every setting: every input but a STRUCTURE one, an array
        by its KERNEL contents only (`bindtime.digests`)."""
        from .bindtime import digests

        return digests(self, fp=False)[0]

    def __repr__(self):
        return (
            f"Problem({self.name!r}: variables {sorted(self.families)}, landmarks "
            f"{sorted(self.landmark_families)}, factors {sorted(self.factors)})"
        )


__all__ = ["Problem", "FactorFamily", "Refused"]
