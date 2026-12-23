# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The translator from a recipe's problem (a `dsolve.Problem`, or the structure it
declares before its data arrives) to the problem IR.

    to_ir(problem, placement=None, data=True) -> (ir problem, extras)
        data    True: every datum's rows bound (their host copy). False: every
                datum declared by its shape alone, initial rows on their carrier.
                "dtypes": by its shape and
                its array's dtype, no row read, nor a field's initial rows (the
                IR and its keys data=True's, its input data without a datum's
                rows or an initial value's)
                "declaration": a class's (`compiler.declaration`): "dtypes"'
                nodes, no table read (each map declared not injective but as
                its recipe declares it: `Tracks.injective`), no input data

Every declaration is written as IR: each family's rows are a space, its index tables
maps between spaces, a Star's observations the join of its edges and its landmarks on
(host, owner), a Tracks' observations a space with a map per index, a NoLandmark
factor's rows a space. Two spaces are one when one is read through the other without a
table (a family read by a base index as stored, a derived family's source without a
table); a NoLandmark factor of fewer rows than the family it reads so reads the
family's first rows, a map. Two references are one map when they hold the same table
object the problem holds (an index's table, a landmark family's host, a Star's edges),
two objects of equal entries two maps: no entry is compared, at any `data`. A factor
copies a writable table where it takes it, once (`FactorFamily`): one writable array
given to two factors is two maps, an immutable one (`dsolve.problem.arrays.frozen`) one.
A per-observation quantity (`views_per_host`) is the host map's in-degree read
at the host, the constant mask a hold (every row, or one component pattern in every
row: structure; other masks: rows or components at bind), the gauge and the phases hold
variables by object, and the placement a hint. A datum, a weight or a pixel
declared by its schema alone (its rows arrive at the handoff) is a data field of that
shape with no rows bound, and with `data` off every one is: what a caller asks that
reads no datum's rows, so that a problem's IR is its structure's, key for key. A field
of no rows declares no dtype (a bound one: its array's). With data=True an array is
bound as its host copy, a datum's tensor on a device as it lies (`InitialRows`, checked
and loaded there). With data=False initial rows stay on their carrier and admission
reads them there. Gauges explicitly read only their own fields on the host.
The observations' contract is declared on the data schemas. `extras` holds the name and
solver.

It stands here, not in `dsolve.ir`: the IR's own package reads no name of
`dsolve.problem`.
"""

from __future__ import annotations


from dataclasses import replace

import numpy as np

from ..errors import Refusal, Refused
from ..ir.builder import Problem, is_array
from ..ir.tables import Runs, distinct
from ..ir.inputs import CARRIED, InitialRows
from ..ir.nodes import Schema, FirstFrame, FirstFrameScale, Gauge, Path, Phase, Term
from ..ir.objective import parameters
from ..problem import DerivedFamily, LandmarkFamily, PerObservation, Star, Tracks
from ..problem import arrays as A
from ..problem.incidence import ComputedRows, Indexed, NoLandmark, Rows

#: the problem's gauge kinds, each the IR's gauge
GAUGES = {
    "none": Gauge,
    "first_frame": FirstFrame,
    "first_frame_scale": FirstFrameScale,
}


class _Spaces:
    """Union-find over space keys, each class with at most one size."""

    def __init__(self):
        self.parent, self.size, self.order = {}, {}, []

    def find(self, k):
        if k not in self.parent:
            self.parent[k] = k
            self.order.append(k)
        while self.parent[k] != k:
            k = self.parent[k]
        return k

    def sized(self, k, n: int | None):
        r = self.find(k)
        if n is None:
            return k
        if self.size.setdefault(r, n) != n:
            name = repr(k[-1]) if isinstance(k[-1], str) else "a table's codomain"
            what = f"the space {name} at {n} rows and at {self.size[r]}"
            why = "it writes a space at one count: rows read with no table are one, "
            why += "and two tables of one content share theirs"
            change = "read one of them through an index table"
            raise Refused([Refusal("not_built", "the translator", what, why, change)])
        return k

    def fewer(self, a, b) -> int | None:
        """`a`'s count where it is below `b`'s, both counted (else None)."""
        n, m = (self.size.get(self.find(k)) for k in (a, b))
        return n if None not in (n, m) and n < m else None

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra
            if rb in self.size:
                self.sized(ra, self.size.pop(rb))


def _fam(f) -> tuple:
    kinds = ((LandmarkFamily, "lm"), (DerivedFamily, "der"))
    return (next((k for t, k in kinds if isinstance(f, t)), "var"), f.name)


def _host(x):
    """`x` on the host (None: none)."""
    return None if x is None else A.host(x)


def _schema(a):
    """An empty array of `a`'s row shape and dtype: its schema, no row read."""
    if a is None:
        return None
    dtype = np.dtype(str(a.dtype).removeprefix("torch."))
    return np.empty((0, *a.shape[1:]), dtype)


def to_ir(pb, placement=None, data: bool | str = True) -> tuple:
    if data not in (True, False, "dtypes", "declaration"):
        why = 'True (rows bound), False (shapes), "dtypes" or "declaration"'
        raise Refused([Refusal("setting", "to_ir data", repr(data), why, "name one")])
    shapes = data in ("dtypes", "declaration")  # (no datum's rows, no initial row)
    U, maps, steps, tags = _Spaces(), {}, {}, []  # maps: (dom, tag, cod) -> table
    # Only a NoLandmark read of a family's first rows needs counts to declare
    # its map (table_path). Otherwise the spaces stay symbolic until bind.
    symbolic = data == "declaration" and not any(
        isinstance(f.incidence, NoLandmark) for f in pb.factors.values()
    )

    def content(a, part=None) -> tuple:
        """A table's tag: the table object the problem holds (an index's table, a
        landmark family's host, a Star's edges, `part` a column of them), numbered by
        first appearance. One object at two references is one map, two objects of
        equal entries are two: no entry is read, and the problem holds each object for
        its whole life."""
        n = next((i for i, (b, q) in enumerate(tags) if b is a and q == part), None)
        if n is None:
            n = len(tags)
            tags.append((a, part))
        return ("table", n)

    def table_path(start, tables, end) -> list:
        """The map steps from key `start` through `tables` to key `end` (no table:
        the two are one space, or a factor's rows are the first of `end`'s)."""
        first = U.fewer(start, end) if start[0] == "rows" and not tables else None
        cs = [content(*t) if isinstance(t, tuple) else content(t) for t in tables]
        if first is not None:
            tables, cs = (np.arange(first),), [("first", start, end)]
        out, at = [], start
        for i, (t, c) in enumerate(zip(tables, cs)):
            nxt = end if i == len(tables) - 1 else ("via", c)
            if not symbolic and isinstance(t, tuple):
                t = t[0][:, t[1]]  # (a column of a table)
            U.sized(at, None if symbolic else len(t))
            maps.setdefault((at, c, nxt), t)
            out.append(("map", at, c, nxt))
            at = nxt
        if not tables:
            U.union(start, end)
        return out

    for f in pb.families.values():
        U.sized(_fam(f), None if symbolic else f.count)
    for lf in pb.landmark_families.values():
        U.sized(_fam(lf), None if symbolic else lf.count)
        if lf.host is not None:
            table_path(_fam(lf), (lf.host,), ("views", lf.name))
    sources = {}
    for d in pb.derived_families.values():
        U.sized(_fam(d), None if symbolic else d.count)
        sources[d.name] = {
            k: table_path(_fam(d), () if t is None else (t,), _fam(src))
            for k, (src, t) in d.sources.items()
        }
    for f in pb.factors.values():
        inc, lm = f.incidence, f.incidence.landmark
        if isinstance(inc, Star) and not inc.only_hosts:
            edges = ("edges", lm.name, content(inc.edges))
            e = U.sized(edges, None if symbolic else len(inc.edges))
            views = ("views", lm.name)
            host, target = (table_path(e, ((inc.edges, i),), views) for i in (0, 1))
            space = ("join", e, lm.name)
            base = {
                "host": (views, [("left",), *host]),
                "target": (views, [("left",), *target]),
                "landmark": (_fam(lm), [("right",)]),
            }
        elif isinstance(inc, Star):
            owner = [("map", _fam(lm), content(lm.host), ("views", lm.name))]
            space = _fam(lm)
            base = {"host": (("views", lm.name), owner), "landmark": (space, [])}
        elif isinstance(inc, Tracks):
            space = ("tracks", f.name)
            U.sized(space, None if symbolic else inc.count)
            base = {
                "landmark": (
                    _fam(lm),
                    table_path(space, (inc.landmark_rows,), _fam(lm)),
                )
            }
            for k, t in inc.index_arrays.items():
                at = ("index", f.name, k)
                base[f"index:{k}"] = (at, table_path(space, (t,), at))
        else:
            space = U.sized(("rows", f.name), inc.count)
            base = {"row": (space, [])}
        reads = {}
        for name, r in f.refs.items():
            at, path = base[r.index.base]
            reads[name] = (
                _fam(r.family),
                path + table_path(at, r.index.tables, _fam(r.family)),
            )
        for name, v in f.data.items():
            if isinstance(v, Indexed):
                at, path = base[v.index.base]
                rows = None if symbolic else len(v.table)
                tab = U.sized(("table", f.name, name), rows)
                reads[name] = (tab, path + table_path(at, v.index.tables, tab))
        steps[f.name] = (space, base, reads)

    out, spaces = Problem(pb.name), {}
    out.solver = pb.solver  # the damped fields: `out.landmark`'s

    def space(k):
        r = U.find(k)
        if r not in spaces:
            label = "/".join(str(x) for x in r if isinstance(x, str))
            spaces[r] = out.space(label, size=U.size.get(r))
        return spaces[r]

    for k in U.order:
        if U.find(k) == k and k[0] != "join":
            space(k)
    made = {}
    # (a family's declared host order: its owner key map is `sorted`, the generated
    # route's ordered owner runs, `generator.regular`)
    ordered = {
        (U.find(_fam(lf)), content(lf.host), U.find(("views", lf.name)))
        for lf in pb.landmark_families.values()
        if lf.ordered and lf.host is not None
    }
    # (a track's index declared injective: its map's, trusted, no row read)
    injective = {
        (U.find(("tracks", f.name)), content(t), U.find(("index", f.name, k)))
        for f in pb.factors.values()
        if isinstance(f.incidence, Tracks)
        for k, t in f.incidence.index_arrays.items()
        if k in f.incidence.injective
    }
    for (dom, c, cod), t in maps.items():
        key = (U.find(dom), c, U.find(cod))
        if key not in made and data == "declaration":
            label = cod[-1] if cod[0] in ("views", "index") else ""
            made[key] = out.map(
                space(dom),
                space(cod),
                label=label,
                sorted=key in ordered,  # (a declared host order: the data's, `ordered`)
                declared_injective=key in injective,
            )
        elif key not in made:
            label = cod[-1] if cod[0] in ("views", "index") else ""
            table = A.host(t)
            if table.ndim == 1 and table.dtype == np.int64:
                table = Runs.from_table(table, A.runs, storage=A.run_storage(table))
            size = U.size.get(key[2])
            read = (
                key not in injective
                and table.ndim == 1
                and (size is None or len(table) <= size)
                and (table.distinct() if isinstance(table, Runs) else distinct(table))
            )
            made[key] = out.map(
                space(dom),
                space(cod),
                table=table,
                label=label,
                table_injective=read,
                sorted=key in ordered,
                declared_injective=key in injective,
            )
    joins = {}
    for f in pb.factors.values():
        sp = steps[f.name][0]
        if sp[0] == "join" and sp not in joins:
            e, lm = sp[1], sp[2]
            host = made[U.find(e), content(f.incidence.edges, 0), U.find(("views", lm))]
            owner = made[
                U.find(("lm", lm)),
                content(pb.landmark_families[lm].host),
                U.find(("views", lm)),
            ]
            joins[sp] = out.join(
                space(e), space(("lm", lm)), on=(host, owner), label=f.name
            )

    def path(start, items):
        p = Path(start)
        for s in items:
            if s[0] == "map":
                m = made[U.find(s[1]), s[2], U.find(s[3])]
            else:
                m = start.left if s[0] == "left" else start.right
            p = p.then(m)
        return p

    def datum(at, v, label: str, **schema):
        """`v` over `at`: its rows bound, or declared by its shape alone (the
        problem declares its schema, or `data` is off), or by its shape and its array's
        dtype (`data` "dtypes": the builder's dtype of its host copy, no row read).
        Bound rows on a device stay there (`InitialRows`: the one place that decides
        where a datum's bytes come from, its consumers reading the carrier as given):
        a torch tensor itself (no subclass), strided, on a CUDA device, of a dtype
        the carrier lists (`CARRIED`). Any other's host copy, refused there."""
        if not (data and is_array(v)):
            return out.data(at, shape=tuple(v.shape[1:]), label=label, **schema)
        if shapes or isinstance(v, Rows):
            schema["dtype"] = str(np.dtype(str(v.dtype).removeprefix("torch.")))
            field = out.data(at, shape=tuple(v.shape[1:]), label=label, **schema)
            if not shapes:
                out.input_data[field, "sources"] = v
            return field
        import torch

        on = torch.is_tensor(v) and type(t := v.detach()) is torch.Tensor
        on = on and t.layout == torch.strided and t.device.type == "cuda"
        on = on and str(t.dtype).removeprefix("torch.") in CARRIED
        rows = InitialRows(t) if on else A.host(v)
        return out.data(at, value=rows, label=label, **schema)

    def start(x):
        # Reuse the shapes/dtypes mode's no-initial-row binding. The
        # shape-only mode binds current rows on their carrier for admission.
        if shapes or x is None:
            return None
        return InitialRows(x) if data is False and hasattr(x, "detach") else _host(x)

    def field(make, family, *args, **kw):
        bounds, saved = family.bounds, {}
        carried = data is False and hasattr(family.init, "detach")
        if bounds is not None and (carried or data == "declaration"):
            # Preserve the builder's NumPy binding refusals before wrapping a view.
            saved = {
                s: InitialRows(np.asarray(getattr(bounds, s)))
                if carried
                else _schema(getattr(bounds, s))
                for s in ("lower", "upper")
                if is_array(getattr(bounds, s)) and len(getattr(bounds, s).shape) == 2
            }
            # The builder declares per-row bounds from empty headers. Bind the
            # actual rows afterwards, just as shapes/dtypes omits datum rows.
            bounds = replace(
                bounds,
                **{s: np.empty((0, a.shape[1]), a.dtype) for s, a in saved.items()},
            )
        f = make(*args, init=start(family.init), bounds=bounds, **kw)
        out.input_data.update({(f, s): a for s, a in saved.items()})
        return f

    fields = {}
    for f in pb.families.values():
        image_size = (_host if data != "declaration" else _schema)(f.image_size)
        fields[_fam(f)] = field(
            out.var,
            f,
            space(_fam(f)),
            f.type,
            image_size=image_size,
            label=f.name,
        )
    pixels = {}
    for lf in pb.landmark_families.values():
        fields[_fam(lf)] = field(
            out.landmark,
            lf,
            space(_fam(lf)),
            lf.kind,
            label=lf.name,
        )
        if lf.pixel is not None:
            pixels[lf.name] = datum(space(_fam(lf)), lf.pixel, "pixel")
    for d in pb.derived_families.values():
        at = space(_fam(d))
        inputs = {
            k: fields[_fam(src)] @ path(at, sources[d.name][k])
            for k, (src, _) in d.sources.items()
        }
        fields[_fam(d)] = out.derived(at, d.type, d.expression, inputs, label=d.name)
    # (the observations' declared ranges (`Schema.range`), where the producer contract
    # declares the weight's: certainty_range the weight's and its pixel domain the
    # pixels', on a factor's weight and its "uv". A contract is any object, a field it
    # has not declares nothing)
    contract = pb.observation_contract
    weights = getattr(contract, "certainty_range", None)
    pixels_in, domain = None, getattr(contract, "domain", None)
    if weights is not None and domain is not None:
        pixels_in = (min(domain.lo), max(domain.hi))
    for f in pb.factors.values():
        sp, base, reads = steps[f.name]
        declarations = {d.name: d for d in f.objective.data}
        observed = weights is not None and any(
            d.units == "pixels" for d in declarations.values()
        )
        at = joins[sp] if sp[0] == "join" else space(sp)
        inputs = {
            k: fields[fk] @ path(at, p) for k, (fk, p) in reads.items() if k in f.refs
        }
        lm = f.incidence.landmark
        if lm is not None:
            lpath = path(at, base["landmark"][1])
            inputs["landmark"] = fields[_fam(lm)] @ lpath
            if lm.name in pixels and "anchor" in parameters(f.objective, [lm.kind]):
                inputs["anchor"] = pixels[lm.name] @ lpath
        computed = {}
        for name, v in f.data.items():
            units = declarations[name].units
            ranged = {"range": pixels_in} if observed and units == "pixels" else {}
            if isinstance(v, ComputedRows):
                if isinstance(v.rows, Rows):
                    from ..expr.observations import normalized_pixels

                    if v.result_range is not None or v.fn is not normalized_pixels:
                        why = "ComputedRows needs complete rows for this result"
                        fix = "prepare a complete scene"
                        error = Refusal("not_built", f.name, v.leaf, why, fix)
                        raise Refused([error])
                cam = inputs[v.extent_role]
                result = tuple(declarations[name].shape), v.result_dtype, v.result_units
                schema = Schema(*result, range=v.result_range)
                if v.leaf not in computed:
                    computed[v.leaf] = datum(
                        at, v.rows, v.leaf, units=v.units, dtype=v.stored_dtype
                    )
                args = computed[v.leaf], cam.field.image_size @ cam.path
                operands = dict(zip(parameters(v.fn), args, strict=True))
                inputs[name] = out.derived(at, schema, v.fn, operands, label=name)
            elif isinstance(v, Indexed):
                tab, p = reads[name]
                d = datum(space(tab), v.table, name)
                inputs[name] = d @ path(at, p)
            else:
                inputs[name] = datum(at, v, name, **ranged)
        weight = []
        for w in f.weight:
            if isinstance(w, PerObservation):  # the host map's in-degree
                host = base["host"][1]
                count = out.count(path(at, host).maps[-1])
                weight.append(Term(count @ path(at, host), w.power, w.coeff))
            elif isinstance(w, float):
                weight.append(w)
            else:  # rows, or their schema
                ranged = {"range": weights} if observed else {}
                weight.append(datum(at, w, "weight", **ranged))
        out.factor(
            at, f.objective, inputs, loss=f.loss, weight=tuple(weight), label=f.name
        )
    for f in pb.families.values():
        c, names = f.constant, f.type.tangent_names
        if c is None:
            continue
        c = A.host(c)
        # (every row held, or one component pattern in every row: structure. The
        # two values a declaration reads, the named debt of the identity
        # rule: the API states a held family or pattern by no spelling but a mask)
        if c.ndim == 1 and len(c) and c.all():
            out.hold(fields[_fam(f)])
        elif c.ndim == 2 and len(c) and c[0].any() and (c == c[:1]).all():
            held = tuple(n for n, h in zip(names, c[0]) if h)
            out.hold(fields[_fam(f)], components=held)
        else:  # rows, or components per row: bind data
            out.hold(fields[_fam(f)], **{("rows", "components")[c.ndim - 1]: c})
    g = pb.gauge
    out.gauge(GAUGES[g.kind](None if g.family is None else fields["var", g.family]))
    if pb.phases:
        out.phases(
            *(
                Phase(
                    p.iterations,
                    {fields["var", k]: v for k, v in p.hold},
                    p.values,
                    p.restart,
                )
                for p in pb.phases
            )
        )
    if placement is not None:
        out.hint(require=(placement,))
    if data == "declaration":
        out.input_data = {}
    extras = {
        "name": pb.name,
        "solver": pb.solver,
    }
    return out, extras
