# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The public entry: `prepare` a problem once, `solve` it many times with new inputs.

    prepare(problem, hints=None, device="cuda", *, cache=None, allocate=True,
            arrays="owned", store_bytes=None) -> Prepared

`problem` is an IR problem (`dsolve.ir.Problem`) or a recipe's `dsolve.Problem` (`to_ir`
makes its IR). In order: every refusal of the arguments
alone (`admitted`: before anything reads the problem), an IR problem's declarations
and inputs checked (`ir.checks.check`) on a private snapshot of it, a recipe's IR
read by its structure and its data's formats alone (`to_ir`'s "dtypes": no datum's
rows read nor an initial value's, none copied to the host) and its structural inputs
checked (`ir.check_input_data`: sizes, tables, bounds); then an implementation per run
(`compiler.plan.select`: a hint, else the default). The rule: a run a hint's `use`
names is a request, kept or
refused by name, never dropped. Everything else is a proposal: a declared default, the
default elimination order (`Schedule.orders`) and what a request brings unasked (its
class's other covers, its companions: `Implementation.brings`). Under each order (the
default, then, where its plan nests a field, the pivots alone) each default is tried,
then the plan without one; then, under each order tried, the requests alone
(`select.proposals`): a plan the proposals before them admit is never theirs. One is
taken where its whole outcome holds: every admission below, what the hint names held
at each place its run matches (absolute, on the candidate alone: `cover.hold`), what
it brings at each node where the plan without a default under the same order runs it,
where that plan is admitted (relative, a default's: `cover.placed`), and, allocating,
its allocation (the device's out-of-memory error there is a refusal, `_allocate`). Else
the next is tried, its refusal kept as records, never the exception,
and what follows a failed allocation admitted after one collection (`_collected`).
EXPLAIN says once, in order, each not taken and why (an order under which none is
taken: one line), rendered from the loop's record (`_said`). Where none holds
the refusal is that of the plan without a default under the last order, never a
proposal's. One that none deciding another plan follows (`_decides`) is final: refused
as raised. Deferred
(`allocate=False`), the identity is handed out: `allocate()` refused names the
proposal taken and how to fall back where one follows it. Called again, it starts from
the structure (`_allocate`).
Each proposal takes a recipe's IR with its rows (`to_ir`) and its declarations checked
(`ir.checks.check`), the logical plan (`lower`), the physical plan
(`compiler.plan.prepare`), every run's launch (`plan_site.PlanStages`: each kernel a
run compiles goes through `cache`), the registered buffers allocated and the inputs
loaded, the driver (`driver.Engine`, its trust region's kernels loaded through the same
cache).
`allocate=False` is the structural phase alone: everything up to the cover, the
registered buffers' sizes, the identities and EXPLAIN, with no launch prepared, nothing
compiled and no buffer allocated. It holds the owned snapshot (by the
ownership rule: with arrays "owned" the plan's own copy of every input, a tensor's
cloned) and the inputs staged as the CPU tensors its fill uploads
(a datum's rows on a device: its tensor there)
(`compiler.plan.torch.to_torch`: torch's own view of each array, one copy where torch
takes no view of it, refused by name where torch has no dtype for it). The prepared
plan then explains, and
refuses `solve` until `allocate()` makes it ready (the allocating prepare is the
structural phase, then `allocate`). A refusal an implementation makes at its launch's
prepare (a generated class's: its record on the architecture, its choices, a buffer it
keeps apart that another run touches) comes at `allocate`, with the allocation and the
driver. On the
CPU a generated class's run (`compiler.generator`) is refused by name: Triton runs a
generated kernel there through its interpreter alone, which calls no libdevice
function. `device` None is torch's default device (`torch.get_default_device`, the CPU
unless the caller set one), resolved without making a tensor: so the refusal comes
before anything is made but the owned snapshot. A refusal names what to change.

`cache` (`compile_key.kernel_cache`): the instance given, else the process's instance
on the directory given, else the user's. A prepared plan hands one instance to its
launches and its driver. The plans of one process on one directory share
its modules: a second prepare of the same class prints and keys its kernels' texts
again, then imports, builds and writes none (the instance's memo), and Triton compiles
none again. Processes share the directory (`compiler.kernel.cache`). The tables a later prepare
of the same structure finds stay in the process's store (`CompileCache.shared`): one
plan's whole, within `store_bytes` bytes where given (0: none, nothing kept or found).

    Prepared
        identity    Identity(logical, physical, compiled), three keys, never one: the
                    logical plan's (the problem's content: no size, no value), the
                    physical instance's (plus the sizes and
                    tables, the run's implementations, the
                    architecture, the device), the code's (the implementations and
                    their versions; "not compiled"
                    with allocate=False)
        key         the physical key
        allocate()  a structural plan (allocate=False) made ready to solve (refused
                    on an allocated or a closed one)
        required_bytes   resident device bytes of the prepared plan (also available
                    before allocation). Excludes later solve workspaces.
        load(values)    new rows, the baseline of every solve from now (below)
        load(sources=...)    fill dsolve.Rows once, in view order (see load)
        solve(params=None) -> Solution    one solve from the baseline under `Params`
                    (below), values keyed as the problem was declared: an IR problem's
                    by its fields, a recipe's by its families' names, in their shapes
        residuals(values=None, *, factor=None, fields=None, rows=None,
                  dtype=torch.float64, loss=None) -> {factor: Residuals}   the row
                    query (below)
        placed_dtype(factor, name)   the dtype of a recipe's datum's registered buffer
        explain()   the source of the selection, then per run its implementation, the
                    source of the choice and whether it reads the host (its launch:
                    "launch not prepared" with allocate=False), the registered bytes
                    (known before any allocation)
        close()     releases every tensor it holds (no tensor is reachable from a
                    closed plan); a closed plan refuses `solve`

`load(values)` makes new rows the baseline of every later solve, each kept until
another load replaces it: `values` {"initial": starting rows, "data": data rows,
"weights": a weight term's rows}, by a recipe's names ("initial" {family:
rows}, "data" {(factor, name): rows}, an anchored landmark family's pixels (family,
"pixel")), by an IR problem's nodes ("initial" {Var or Landmark: rows},
"data" {Data: rows}), and a weight term by its factor (its name, or its node) and its
ordinal in the factor's weight ("weights" {(factor, ordinal): rows}, a term of rows
alone; an indexed datum's (table, ids): refused). Each is a host array or a device
tensor, admitted by the rules that admitted its declaration at `prepare`
(`ir.checks.replaced`): its shape and kind, then the checks that read rows (an SE3
field's or datum's, a defect type's, a box's, a weight's, an initial value's
finiteness, as at `prepare`), a host array's rows each read once, a tensor's reduced
where they live and read for a refusal alone (no data row is read for its finiteness);
every refusal by name before anything is loaded. Then each is loaded once (uploaded
from the host, copied on its device: `PlanStages.load`), the writers of the ones
loaded run once, and the admission of a later solve reads the starting rows loaded
(`PlanFacts.loaded`). A size, a table, a hold's rows or a bound
is structure: a new `prepare`.

A solve takes `Params`, its runtime parameters alone: `solver`, its trust region (it
may differ from the problem's in its data fields alone, and in fewer iterations
without phases), and `statistics`, the landmarks' statistics. It starts from the
baseline, restored on the device: each
field's rows at `prepare` (`arrays`) or a load's, never an earlier answer. A solve
lowers, plans, compiles, loads and allocates no registered buffer (a torch run's
temporaries it does: EXPLAIN's "host boundary").

`residuals` is the row query: each factor's rows at `values` (keyed as a solve's
values are, a field not named at the baseline a solve starts from; admitted as a load's
starting rows are) and the data loaded, `solution.Residuals` a factor (by its name on
the recipe path, its node on the IR path): the rows as evaluated, their validity, base
weight, masked rho', half cost, landmark and observation ids, in input order (`rows`:
those observation ids of the one `factor` named, in their order), the `fields` named
alone (the others None) at the float `dtype`, under `loss` (the resolved Runtime names
of one phase, a solution's last `Provenance.loss_values`: `Scene.residuals` passes its
solution's; None: the scene's current loss, `Params`). No Jacobian, no solve: it writes
nothing of the plan, the scene's loss restored after, and a refusal leaves it as it
was. The implementation that evaluates a factor's merit evaluates its rows
(`PlanStages.residuals`).

`arrays` says who owns the problem's input data while the plan lives, EXPLAIN's line
(`_OWNS`). "owned" (the default): the plan's own copy of every input datum the engine
enumerates, an IR problem's input data or a recipe's array inputs (`problem.bindtime`),
made before anything reads them (`_own`: a tensor cloned, a `Runs` table rebuilt by its
constructor, a number or a text kept, any other value the array numpy reads of it,
copied, refused by name if that array holds objects). A change of the caller's array
after `prepare` changes no plan. A recipe datum's tensor on a CUDA device is cloned
there, C-ordered, the one copy the plan makes of it: `to_ir` binds it there
(`InitialRows`, a tensor of the closed set its `datum` names), every check a host
datum gets reduces it there (a refusal's rows read on the host, and of a pose row the
device's certificate leaves undecided, an accepted one's too, its 12 numbers). At
`allocate` its exact device buffer may serve as snapshot. A released tensor whose
writers can all read it in place stays there too. Otherwise the snapshot moves to
the host unless every reader asks for `storage.snapshot` "device". A field's
initial rows, a bound's, an image size's, a hold's and a table's are read on the
host, as `to_ir` binds them (an indexed pose datum's all, when its recipe is built:
`A.host`). Shared with the caller, and to
be treated as immutable after `prepare`: the declarations, the problem's definition (an
IR problem's nodes and gauges with the type, loss, camera and gauge objects they hold,
the handles a load names), and the caller's code (classes, functions, what they close
over: a recipe's deep copy has its own instances, not its own classes). "borrowed": the
input data are shared too, the caller promising that they do not change. A released
datum is read in place only when its rows are the caller's own contiguous storage on the
plan's device and every writer that reads it borrows it (`borrows`). Any other is copied
to the host at `allocate`, as under "owned". One read in place is read at each refresh
that reads it: a write after `prepare` changes the solves from the next refresh of a
writer of it (the first solve, a solve given one of that writer's sources, and the solve
after one), and a clean repeat reuses the writer's copy. The plan keeps the caller's
tensor alive while the plan lives.
"donated": the caller gives the plan exclusive use of the inputs. When reload
is impossible (sources or "donated_once"), an exact tensor can itself be a
read-only buffer. A retry after a failed allocation copies as usual.
A schedule's option off its
default that no run of the cover honours (`Implementation.honours`) is refused by name,
`deterministic` on the GPU by the cover (a torch run's sums: the hardware's order). A
Solution's `Provenance` carries the logical and physical keys as its
signature and fingerprint, the schedule as the driver ran it (`Engine.ran` of the
schedule's `describe`), the driver's arch and deterministic flag. The schedule says the
route (`_route`): "source" (the selection's) and "covers" (the kernels of the cover's
runs by name).

A prepared plan serves the problem it was prepared from and no other: `prepare` takes
its snapshot, and a load carries values and data rows alone.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import weakref
from functools import partial
from itertools import tee
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

import dsolve.ir.checks  # noqa: F401 (`ir.checks` below: `dsolve.ir` does not import it)
from dsolve import __version__, ir
from dsolve.compiler.kernel.backend import cuda_arch
from dsolve.compiler.kernel.cache import key
from dsolve.compiler.declaration import admit_storage, bind
from dsolve.compiler.problem_to_ir import to_ir
from dsolve.compiler.generator.members import Serving, member_scope, select, wide
from dsolve.compiler.plan.buffers import reads_host
from dsolve.compiler.plan.extent import Env
from dsolve.compiler.plan.cover import honoured, placed
from dsolve.compiler.plan.lower import lower
from dsolve.compiler.plan.prepare import covers, prepare as prepare_plan, system_pattern
from dsolve.compiler.plan.schedule import Proposed, Schedule, System
from dsolve.compiler.plan.select import REQUESTS, Hints, class_key, known, lines
from dsolve.compiler.plan.select import Default, choose, proposals, sparse_reason
from dsolve.compiler.plan.select import sparse_request, statistics, storage_options
from dsolve.compiler.buffers import capacity, check_capacity, free_memory
from dsolve.compiler.plan.select import aimed, budgets, counted, ladder, least, wider
from dsolve.compiler.plan.select import WIDEN_SLACK, WIDEN_TRIES
from dsolve.compiler.plan.select import with_budget
from dsolve.compiler.kernel.internals import release_cached
from dsolve.compiler.plan.trace import traced
from dsolve.compiler.products import made
from dsolve.errors import Collector, Refusal, Refused
from dsolve.ir.analysis import chain, mask
from dsolve.ir.analysis.normal import is_chain
from dsolve.ir.checks.declarations import OUTER
from dsolve.ir.inputs import PREFERENCE, attempt
from dsolve.ir.nodes import At, Data, Derived, Factor, Landmark, Path, Phase, Term, Var
from dsolve.ir.nodes import where
from dsolve.ir.tables import Runs
from dsolve.ir.inputs import entry, read_rows
from dsolve.problem import PerObservation, Problem, arrays as A, bindtime
from dsolve.problem.incidence import ComputedRows
from dsolve.solver import TrustRegion

from dsolve.runtime.sparse_solve import Analyses
from .driver import Engine
from .facts import PlanFacts
from dsolve.runtime.plan_stages import PlanStages
from .plan_storage import COUNTING, check_minimum
from .release import After
from .solution import RESIDUAL_FIELDS, Provenance, Residuals, Solution

#: what `ir.checks.check` does not test of a gauge (ruling 6.2), in EXPLAIN: the
#: rule's limits, not a verdict on the problem
_TRUSTS = {
    "first_frame": " -- row 0 alone: check() does not count the scale, which a held "
    "baseline fixes (a sensor's or a second row's translation held; none: "
    "FirstFrameScale)",
    "none": " -- no row: check() does not test whether the held rows and the data fix "
    "the world, its motion and its scale (ir.checks.gauge_rank on a replica's "
    "Jacobian tells)",
    "first_frame_scale": " -- row 0 and, unless a second row is held whole, one "
    "translation component of the row farthest from it: check() does not test "
    "whether a held baseline fixes the scale already, where that component holds the "
    "scale as it starts (FirstFrame holds row 0 alone); its field's rows a solve gives "
    "on a device are read on the host (the scale's evaluation is NumPy's)",
}
#: a transform chain whose outer item on the world side has a free row and is not
#: the gauge's field (`_outer`): the rule joins that item's outer frame to the world
_OUTER = (
    " -- the rule takes its outer frame for the world, so it does not count an "
    "object's own frame nor its scale: hold one row of each object, and an object "
    "read through one sensor needs a second sensor or a prior on its depths"
)
#: who owns the problem's input data while a plan lives (module docstring)
ARRAYS = ("owned", "borrowed", "donated", "donated_once")
#: EXPLAIN's line of each: what the plan owns, what it shares (module docstring)
_OWNS = {
    "owned": "arrays owned: the plan's own copy of every input datum. Shared with the "
    "caller, immutable after prepare: the declarations and the caller's code",
    "borrowed": "arrays borrowed: the input data, the declarations and the code the "
    "caller's, immutable while the plan lives",
    "donated": "arrays donated: the plan has exclusive use of the inputs",
    "donated_once": "arrays donated for a single call without reloads",
}
#: EXPLAIN's end of a run by its launch's (`capturable`, `reads_host`): eager without
#: a host read where its buffers are not the plan's fixed ones
_END = {
    (True, False): "  device",
    (False, False): "  device, eager",
    (False, True): "  host boundary",
    (True, True): "  host boundary",  # (a capturable launch that does not say)
}
#: the input data a load may replace (`load`); every other slot is structure
_VALUES = ("init", "value", "sources", "lower", "upper")
#: the values no caller can change, an owned plan's as they are (`_own`)
_IMMUTABLE = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    np.number,
    np.bool_,
    dsolve.Rows,
)


@dataclass(frozen=True)
class Params:
    """The runtime parameters of one solve of a prepared plan: `solver` its trust
    region (None: the problem's), `statistics` the landmarks' statistics, `values` the
    starting values by Runtime name.
    A phase overrides just the names it gives, for itself and following phases.
    A name overridden before use is refused. Queries use the declared defaults
    until the first solve, then the last phase's loss, even across a load, except a
    query given a loss (`residuals(loss=)`, a solution's own)."""

    solver: TrustRegion | None = None
    statistics: bool = False
    values: dict | None = None


@dataclass(frozen=True)
class Identity:
    """A prepared plan's three keys (module docstring)."""

    logical: str
    physical: str
    compiled: str


def _own(v, path: str):
    """`v` materialized, the plan's alone (module docstring)."""
    if isinstance(v, ir.inputs.InitialRows):
        return ir.inputs.InitialRows(_own(v.value, path))
    if torch.is_tensor(v):  # (strided ones C-ordered: the snapshot views it, one copy)
        strided = v.layout == torch.strided
        return v.detach().clone(
            memory_format=torch.contiguous_format if strided else None
        )
    if isinstance(v, Runs) and v.ndim == 1 and v.dtype == np.int64:
        return Runs(*v.runs()[1:])
    if isinstance(v, _IMMUTABLE):
        return v
    a = read_rows(v)
    if a.dtype.hasobject:
        why = "an owned plan holds arrays of numbers alone: numpy reads objects of it"
        change = "prepare it borrowed, or hand the array itself"
        raise _refused("data", path, type(v).__name__, why, change)
    return np.array(a, copy=True)


def _device(dev) -> torch.device:
    """`dev` as torch places a tensor there (None: torch's default device, a CUDA
    device without an index: the current one), resolved without making a tensor."""
    d = torch.get_default_device() if dev is None else torch.device(dev)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


def _outer(checked) -> list:
    """[(a chain, its outer item on the world side)] of `_OUTER`'s condition."""
    pb, out = checked.pb, []
    for d in (d for d in pb.of(Derived) if is_chain(d)):
        items = [x.field for x, _ in chain(At(d, Path(d.space)))]
        if len(items) < 2:
            continue
        x = items[0 if OUTER[d.type.convention][0] == "world" else -1]
        mine = any(g.field is x for g in pb.gauges)
        if isinstance(x, Var) and not mine and not mask(checked, x).all():
            out.append((d, x))
    return out


def _snapshot(pb):
    """`pb` deep-copied, its nodes kept, each of its input data `_own`ed."""
    memo = {id(n): n for n in (*pb.nodes, *pb.gauges)}
    for (n, slot), v in pb.input_data.items():
        memo[id(v)] = _own(v, f"{where(n)}.{slot}")
    return copy.deepcopy(pb, memo)


def _owned(recipe):
    """`recipe` deep-copied (module docstring), each of its array inputs `_own`ed, each
    family's weak reference to its problem the copy's (deepcopy keeps the caller's)."""
    ins = bindtime.inputs(recipe)
    memo = {id(v): _own(v, "/".join(map(str, p))) for p, _, v in ins if A.is_array(v)}
    out = copy.deepcopy(recipe, memo)
    for held in (out.families, out.landmark_families, out.derived_families):
        for f in held.values():
            f._problem = weakref.ref(out)
    return out


def _topology(pb) -> tuple:
    """The sizes and the digests of every structural input (a table, a hold's rows): a
    run table by the runs it was made from (`Runs.runs`: its rows are those runs, no
    row read again, and a landmark table's runs are its hosts')."""
    out = []
    for (_, slot), v in pb.input_data.items():
        if slot in _VALUES:
            continue
        if isinstance(v, int):
            out.append((slot, v))
        elif isinstance(v, Runs):  # (start, value, length): one length each
            digest = hashlib.sha256(b"".join(a.tobytes() for a in v.runs()))
            out.append((slot, ("runs", v.shape, digest.hexdigest())))
        else:
            x = v if hasattr(v, "dtype") else np.asarray(v)
            out.append((slot, A.structure(x, contents=True)))
    return tuple(out)


def _refused(code: str, where: str, asked: str, why: str, change: str) -> Refused:
    return Refused([Refusal(code, where, asked, why, change)])


def _bound(problem) -> dict:
    """The (family, name) of each datum, weight term of rows and anchor's pixels of a
    recipe's `problem`."""
    out = {
        (f.name, "pixel"): f.pixel
        for f in problem.landmark_families.values()
        if f.pixel is not None
    }
    for f in problem.factors.values():
        for k, x in f.data.items():
            out[f.name, x.leaf if isinstance(x, ComputedRows) else k] = x
        for k, x in enumerate(f.weight):
            if not isinstance(x, (float, PerObservation)):
                out[f.name, k] = x
    return out


def _exclusive(problem, device, offers):
    """Whole, disjoint tensor allocations of donated inputs on this device.
    Inspect the original arrays before detach can hide a view. Check against
    every binding, including fields that will be copied, cast or released."""
    spans = []
    for _, _, x in bindtime.inputs(problem):
        if torch.is_tensor(x) and x.device == device:
            if type(x) is not torch.Tensor or x.layout != torch.strided:
                return {}
            storage = x.untyped_storage()
            lo = storage.data_ptr()
            spans.append((lo, lo + storage.nbytes()))
        elif device.type == "cpu" and isinstance(x, np.ndarray):
            spans.append(np.lib.array_utils.byte_bounds(x))

    def alone(x):
        if type(x) is not torch.Tensor or x.device != device or not x.numel():
            return False
        if x.requires_grad or x._base is not None or not x.is_contiguous():
            return False
        lo, hi = x.data_ptr(), x.data_ptr() + x.nbytes
        return (
            not x.storage_offset()
            and x.nbytes == x.untyped_storage().nbytes()
            and sum(a < hi and lo < b for a, b in spans) == 1
        )

    return {f: x.detach() for f, x in offers.items() if alone(x)}


def _generated_on_the_cpu(covers) -> None:
    """Refuse a generated class's run on the CPU (module docstring)."""
    from dsolve.compiler.generator.classes import GENERATED

    runs = [x.implementation for c in covers for on in c for x in c[on]]
    named = sorted({i.named for i in runs if i.name in GENERATED})
    if named:
        why = (
            "Triton runs a generated kernel on the CPU through its interpreter alone, "
            "which calls no libdevice function (a pose chart's sin and cos)"
        )
        change = "prepare on a CUDA device, or drop the hint"
        raise _refused("not_built", "the CPU", ", ".join(named), why, change)


def _why(why) -> str:
    """Why a proposal is not taken: its refusal's first, or the reason given."""
    return why if isinstance(why, str) else str(why[0])


def _kept(tried, said) -> list:
    """The records of the proposals refused before the plan without rows that the
    storage ladder reads (`select.least`, `select.counted`): a window's least budget
    and a count by capacity, which the plan without rows wraps in its own refusal under
    a sparse request (`select._select`). Each once: one `said` holds is not repeated,
    nor one that two rows' refusals hold."""
    kept = (
        r
        for _, row, why in tried
        if row is not None and not isinstance(why, str)
        for r in why or ()
        if r not in said
        and (
            r.where == "plan buffers" or r.where.startswith("Storage.workspace_bytes=")
        )
    )
    return list(dict.fromkeys(kept))


def _decides(offer) -> tuple:
    """What decides a plan of the selection `offer` makes: the implementations
    tried, each preference's name and strictness (no source, no line of EXPLAIN)."""
    sel = offer()
    return sel.candidates, {r: (u, s) for r, (u, _, s) in sel.prefer.items()}


def _order(schedule) -> str:
    """An elimination order by the word that asks for it (`Schedule.eliminate`)."""
    asked = schedule.eliminate
    return f"order {(asked.order if isinstance(asked, Proposed) else asked)!r}"


def _said(orders, tried) -> list:
    """EXPLAIN's lines of the loop's record `tried` (an attempt: the order's place, the
    row, None, the plan without rows, or `REQUESTS`, and why not, None: taken), in the
    order tried: a row not taken, an order under which none is taken in one line (its
    plan's refusal without rows), the requests alone, or, taken, what they leave. A plan
    without rows refused before a later row of its order is taken (a bundle an
    implementation declares, proposed after it) keeps its own line."""
    took, plain, out = {i for i, _, why in tried if why is None}, {}, []
    later = {i for i, row, why in tried if why is None and row not in (None, REQUESTS)}
    for i, row, why in tried:
        if row is None:
            plain[i], what = why, i not in took and _order(orders[i])
            if why is not None and i in later:
                what = f"{_order(orders[i])}, the plan without rows"
        elif row is REQUESTS:
            alone = why and f"{_order(orders[i])}, the requests alone"
            what, why = alone or "what the hint brings", why or plain[i]
        else:
            what = i in took and why is not None and row.source
        if what:
            out.append(f"{what}: not taken, {_why(why)}")
    return out


def admitted(problem, hints, arrays, store_bytes=None) -> Hints:
    """`hints` (`Hints()` for None) once every refusal of prepare's arguments alone is
    made, before anything reads the problem: `problem` of no problem type, `arrays` not
    one of `ARRAYS`, `store_bytes`
    no count of bytes (an int, 0 or more), a hint naming no registered implementation
    (`select.known`), a schedule of another type. A refusal that reads the problem's
    structure or its data comes after (`Prepared`)."""
    if not isinstance(problem, (ir.Problem, Problem)):
        what = type(problem).__name__
        raise _refused(
            "setting", "prepare", what, "not a problem", "pass an ir.Problem"
        )
    if arrays not in ARRAYS:
        why = f"one of {list(ARRAYS)}"
        raise _refused("setting", "prepare arrays", repr(arrays), why, "name one")
    if store_bytes is not None and (type(store_bytes) is not int or store_bytes < 0):
        why, change = "a count of bytes, 0 or more", "give an int, or None"
        raise _refused("setting", "prepare store_bytes", repr(store_bytes), why, change)
    hints = Hints() if hints is None else hints
    known(hints)
    if not isinstance(hints.schedule, (Schedule, type(None))):
        what, kind = type(hints.schedule), Schedule.__module__
        what, why = f"a {what.__module__} schedule", f"a {kind}.Schedule"
        raise _refused("setting", "Hints.schedule", what, why, "pass that one")
    return hints


@member_scope()
def prepare(
    problem,
    hints=None,
    device="cuda",
    *,
    cache=None,
    allocate=True,
    arrays="owned",
    store_bytes=None,
):
    """`problem` prepared for solves on `device` (module docstring); `cache` the compile
    cache of the kernels (`compile_key.kernel_cache`: default the user's). Given the
    problem and the device alone, against the process's class of its declaration
    where it is one's scene, its own values placed (`runtime.compiled_class.default`); else,
    or that class refusing it, by the selection's loop below."""
    asked = dict(hints=hints, cache=cache, allocate=allocate, arrays=arrays)
    asked.update(store_bytes=store_bytes)
    if isinstance(problem, Problem) and _device(device).type != "cuda":
        problem.validate()  # (a recipe on the CPU: before the cut, its compile's first)
    hints = admitted(problem, hints, arrays, store_bytes)
    if _device(device).type == "cuda":
        admit_storage(problem)
    from dsolve.runtime.compiled_class import default  # (the class tier imports this module)

    declined = ()  # (the class's refusals, in the loop's record and its route)
    if (cls := default(problem, device, **asked)) is not None:  # (arrays "owned")
        problem = _snapshot(problem)  # (an IR scene's: the call's one read of it)
        try:  # (each attempt of the call takes it: the class's, the loop's after)
            return cls._take(problem, True, "owned", None, copied=True)
        except Refused as refused:  # (the loop's: its own, or a plan of its own)
            why = refused.refusals
            declined = tuple(f"class {cls.key}: not taken, {r}" for r in why)
    at = hints, device, cache, allocate, arrays, store_bytes
    p = Prepared(problem, *at, _copied=cls is not None)
    if declined:  # (before it is returned: what EXPLAIN reads of the loop's record)
        p._declined, said = declined, (*declined, *p.selection.said)
        p.selection = replace(p.selection, said=said)
    return p


class _PreferDense(Exception):
    """The covered pattern rules out sparse storage before stage admission."""


def _device_bytes(device):
    """The card's whole memory, which a dense reduced system must fit
    (`compiler.plan.select.choose`); None off a visible CUDA device."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(device).total_memory


class _Windows(Exception):
    """Rebind the chosen sparse cover at its window target before making stages."""


class _Learn(Exception):
    """A sparse trial takes a class whose members it has not learned (`Class.learn`)."""


class Prepared:
    """A problem prepared once for many solves (module docstring). Caller-owned: `close`
    it, or use it as a context manager. After close the handles are None. Only the key,
    device, arch, identity, receipt text, cover names and saved explanation survive.
    Operations requiring an open plan refuse by name. Close is idempotent."""

    stages = physical = _explanation = None
    _spent = False  # (an allocation failed: what follows starts anew, `_collected`)
    _reduced_reason = None
    _class = None  # (a class's scene: `runtime.compiled_class.Class.prepare`, `_bind`)
    _names = None  # (an IR scene of a class: {class node: the scene's}, `_bind`)
    _declined = ()  # (a class's refusals of its scene: its record and route, `prepare`)
    _serving = None  # (a class's members its sites see, from `_bind` on)
    _screened = False  # (minimum refused before building any stages)
    _aim = None  # (first workspace to try for the sparse cover)
    _budget = None  # (a bound class's budget, `_bind`)
    ladder = ()  # (each storage tried after a refusal by capacity)

    @member_scope()
    def __init__(
        self,
        problem,
        hints,
        device,
        cache,
        allocate,
        arrays,
        kept=None,
        klass=None,
        _copied=False,  # (`problem` the call's copy, arrays "owned": `prepare`'s alone)
    ):
        self.closed, self.engine = False, None
        self._kept = kept  # (`store_bytes`: the tables kept, `PlanStages`)
        self.arrays, owned = arrays, arrays == "owned"
        self._retry = False
        self.device = _device(device)
        if cuda := self.device.type == "cuda":
            admit_storage(problem)
        self.arch = cuda_arch(self.device) if cuda else "cpu"
        if owned and not _copied:  # the plan's own copy, made before anything reads it
            problem = (_owned if isinstance(problem, Problem) else _snapshot)(problem)

        def prepare(option, launch, trial=False):
            try:
                return bind_scene(option, launch, trial)
            except _Windows:
                self._prefer_windows = False
            self._budget = self._aim.budget()
            try:
                return bind_scene(with_budget(option, self._budget), launch, False)
            except Refused:
                # The whole cover may still serve the scene, in particular
                # when the class keeps no declaration for windows.
                self._budget = None
            bind_scene(option, launch, False)

        def bind_scene(option, launch, trial):
            if klass is None:
                self._prepare(problem, option, cache, launch)
            else:
                target = (
                    klass.sparse if sparse_request(option) and klass.sparse else klass
                )
                if self._budget is not None and target is klass.sparse:
                    target = klass.windowed(self._budget)  #
                self._serving = None
                if target.members:
                    mine = select(target.members, problem, target.key)
                    if not trial:  # (a trial learns once it takes it: `_Learn`)
                        target.learn(mine)
                    if not any(m.open for m in mine) or not trial:
                        self._serving = Serving(mine, target.key)
                with member_scope(self._serving):
                    self._bind(target, problem, launch)

        fixed, sparse = storage_options(hints)
        self._prefer_windows = bool(sparse and self._steps(hints, klass, False))
        self._screen = bool(klass and self._prefer_windows)
        tried = False  # (block_csr tried first: an auto storage's)
        with Analyses() as self._analyses, attempt(problem):
            self._reduced_reason = getattr(klass, "reason", None) if sparse else None
            self._trying_sparse = sparse is not None and self._reduced_reason is None
            if self._trying_sparse:
                try:
                    try:
                        prepare(sparse, False, trial=True)
                    except _Learn:  # (taken: its members learned, bound again)
                        prepare(sparse, False)
                    if allocate:
                        self._allocate()
                    return
                except _PreferDense:
                    pass
                except Refused as error:
                    self._budget = None
                    self._reduced_reason = sparse_reason(error)
                    tried = True
                self._trying_sparse = False
            steps = self._steps(hints, klass, tried)
            try:
                prepare(fixed, allocate)
                return
            except Refused as error:
                if not (steps and capacity(error.refusals)):
                    raise
                refused = error
            self._climb(prepare, steps, allocate, refused)

    def _steps(self, hints, klass, tried) -> list:
        """The storage ladder's steps (`select.ladder`) this prepare can take on a GPU:
        a scene bound to a class (`_bind`) the ones its sparse class serves."""
        if self.device.type != "cuda":
            return []
        steps = ladder(hints, tried)
        if klass is not None and klass.sparse is None:
            return []
        return steps

    def _climb(self, prepare, steps, allocate, refused) -> None:
        """After `refused`, the storage as asked refused by capacity, each
        step of `steps` in turn, a step whose budget is the free memory's at each of
        `select.budgets` while the count is refused by capacity, then the windows'
        least (`select.least`) where a budget is below it and the least below the
        last budget refused by capacity. A budget taken below one refused by capacity is
        widened once (`_widen`). The first prepared ends it, every step tried recorded
        (`ladder`: EXPLAIN's and the receipt's). Every step refused: the request's
        refusal, each step's after it. A step's budgets after its first attempt are
        counted from that attempt's (`plan_storage.Counts`, `_count`): refused or
        admitted by their count as an attempt's admission would be, and only the budget
        taken prepared (`_widen`), its own count deciding."""
        said = [f"as asked: refused, {_why(refused.refusals)}"]
        for name, option, budget in steps:
            tries, above, at_above = (
                [None],
                None,
                None,
            )  # (the last refused by capacity)
            counts = None  # (the step's first attempt's)
            if budget:
                release_cached()
                tries = aimed(list(budgets(free_memory(self.device))), self._aim)
            while tries:
                w = tries.pop(0)
                step = name if w is None else f"{name}, {w / 2**30:.3f} GiB"
                self._budget = w
                lines = ()  # (a budget's widening, `_widen`'s)
                try:
                    at = None  # (`w`'s count, where counted and not prepared)
                    if w is not None and counts is not None:
                        at = self._count(counts, w)
                    else:
                        hints = option if w is None else with_budget(option, w)
                        # (the step's first attempt at a budget: its counts kept)
                        token = COUNTING.set(w is not None)
                        try:
                            prepare(hints, allocate and w is None)
                        finally:
                            COUNTING.reset(token)
                    if w is not None:
                        stages = getattr(self, "stages", None)  # (its attempt's)
                        counts = counts or getattr(stages, "counts", None)
                        at = (w, above, at_above, counts, at)
                        lines = [*self._widen(prepare, option, name, *at)]
                        if allocate:  # (the device's refusal of it, as a prepare's)
                            self._allocated_at(prepare, option, name, w, lines)
                except Refused as error:
                    if w is not None and counts is None:
                        counts = getattr(error, "counts", None)
                    if self._budget not in (None, w):
                        step = f"{name}, {self._budget / 2**30:.3f} GiB, widened"
                    said.extend(lines[:-1])
                    said.append(f"{step}: refused, {_why(error.refusals)}")
                    if capacity(error.refusals):
                        above, at_above = w, counted(error.refusals)
                        continue
                    low = None if w is None else least(error.refusals)
                    if low is not None and low > w and (above is None or low < above):
                        tries = [low]
                        continue
                    break
                said.extend(lines or (f"{step}: taken",))
                self._taken(tuple(said))
                return
        why = "every storage of the ladder was refused"
        rows = [
            Refusal("not_built", "the storage ladder", s, why, "provide more memory")
            for s in said[1:]
        ]
        raise Refused([*refused.refusals, *rows])

    def _widen(
        self, prepare, option, name, w, above, at_above, counts=None, at=None
    ) -> tuple:
        """`_climb`'s budget `w`, admitted without allocating (prepared, or counted
        at `at` bytes), widened below `above`, the last budget refused by capacity
        (`at_above` bytes counted), on the line through the two counts
        (`select.wider`): the wider budget counted from `counts` where given (refused
        by its count: not prepared), prepared where admitted, taken where its count
        leaves `WIDEN_SLACK` of the free memory. One refused by capacity is the next
        `above`, at most `WIDEN_TRIES` widenings: the climb takes the widest budget
        admitted, never one below `w`, else `w`, prepared where it is not. The ladder's
        lines of it."""
        step = f"{name}, {w / 2**30:.3f} GiB"
        prepared = at is None
        if prepared:
            at = getattr(getattr(self, "stages", None), "counted", None)
        lines = []
        for _ in range(WIDEN_TRIES if above is not None else 0):
            release_cached()
            free = free_memory(self.device)
            b = wider(w, above, at, at_above, free)
            if b is None:
                break
            wide = f"{name}, {b / 2**30:.3f} GiB, widened"
            try:
                if counts is not None:
                    self._count(counts, b, int(WIDEN_SLACK * free))
                self._budget = b
                prepare(with_budget(option, b), False)
                stages = getattr(self, "stages", None)  # (`b`'s)
                self._left(getattr(stages, "counted", None), free)
                return (f"{step}: admitted", *lines, f"{wide}: taken")
            except Refused as error:
                lines.append(f"{wide}: refused, {_why(error.refusals)}")
                prepared = prepared and self._budget == w  # (`b` not prepared)
                if not capacity(error.refusals):
                    break
                above, at_above = b, counted(error.refusals)
        self._budget = w
        if not prepared:
            prepare(with_budget(option, w), False)
        return (*lines, f"{step}: taken")

    def _count(self, counts, w, slack: int = 0) -> int:
        """`w`'s count from `counts` (`plan_storage.Counts`), refused as an attempt's
        admission would be: by the windows (their least, their checks), then by the
        device's free memory before cuDSS's bytes and with them (`check_capacity`'s
        refusal, whose head the ladder reads, `select.counted`), `slack` bytes of it
        left. -> the count."""
        first, whole = counts.count(w)
        change = "reduce the problem size or provide more free memory"
        left = f", {slack} bytes left free" if slack else ""
        for need in (first, whole):
            what = f"{need} bytes on {self.device}, counted at this budget{left}"
            check_capacity("plan buffers", what, need + slack, self.device, change)
        return whole

    def _left(self, need, free: int) -> None:
        """A widened budget's prepared count `need` refused where it leaves less than
        `WIDEN_SLACK` of `free`, the free memory its widening read (`_widen`), as
        `check_capacity` refuses (by capacity, `select.counted` reads `need`)."""
        slack = int(WIDEN_SLACK * free)
        if need is not None and need + slack > free:
            what = f"{need} bytes on {self.device}, {slack} bytes left free"
            asked = f"{what} ({(need + slack) / 2**30:.3f} GiB) [sized buffers]"
            why = f"above the device's free memory ({free / 2**30:.3f} GiB)"
            change = "reduce the problem size or provide more free memory"
            raise Refused([Refusal("not_built", "plan buffers", asked, why, change)])

    def _allocated_at(self, prepare, option, name, w, lines) -> None:
        """`_climb`'s budget allocated. A widened budget the device refuses falls back
        to `w`, the admitted budget it widened from, once the refused attempt's buffers
        are freed. `lines`, the ladder's lines of the budget, rewritten in place: the
        widening refused, `w` taken. `w` refused in turn is the step's refusal, as a
        prepare's."""
        try:
            self._allocate()
            return
        except Refused as error:
            if self._budget in (None, w):
                raise
            wide = f"{name}, {self._budget / 2**30:.3f} GiB, widened"
            step = f"{name}, {w / 2**30:.3f} GiB"
            lines[-1:] = [f"{wide}: refused, {_why(error.refusals)}", f"{step}: taken"]
        # (out of the handler: its exception's frames held the refused attempt's
        # buffers, freed now, and the allocator's cache of them released)
        release_cached()
        self._budget = w
        prepare(with_budget(option, w), False)
        self._allocate()

    def _taken(self, steps) -> None:
        """The ladder's `steps` recorded: EXPLAIN's lines and the plan's receipt."""
        self.ladder = steps
        lines = tuple(f"storage ladder: {s}" for s in steps)
        self.selection = replace(self.selection, said=(*self.selection.said, *lines))
        if self.physical is not None:
            receipt = replace(self.physical.receipt, ladder=steps)
            self.physical = replace(self.physical, receipt=receipt)

    def _bind(self, klass, problem, allocate) -> None:
        """`__init__`'s for a scene of the class `klass` (`runtime.compiled_class`): the
        class's selection, schedule and logical plan under the scene's trust region,
        the scene bound to the class (`compiler.declaration.bind`); no proposal, no
        lowering."""
        recipe = problem if isinstance(problem, Problem) else None
        previous = self._class
        self.recipe, self._class = recipe is not None, klass
        pb = checked = env = None
        if (
            self._screened
            and previous.declaration.nodes is klass.declaration.nodes
            and previous.kept == klass.kept
        ):
            # One immutable input binding for these covers in this attempt.
            # No stage was built, so no snapshot or allocation could change it.
            pb, checked, env = self.pb, self.checked, Env(self.checked)
        elif recipe is None:  # (a recipe's: bound when its IR is made, `_structure`)
            pb, self._names = bind(klass.declaration, problem, klass.kept)
            checked = ir.checks.check(pb)
            env = Env(checked)
        self._screened = False
        self._cc = klass.cc  # (the class's compile cache, on a GPU)
        sel = klass.selection
        at = recipe, pb, checked, env, problem.solver
        schedule = klass.schedule  # (a budget's: the windowed class's, `_at_budget`)
        self._structure(*at, (), schedule, lambda: sel)
        self._tried, self._after = [(0, None, None)], None
        self._identify()
        if allocate:
            self._allocate()

    def _prepare(self, problem, hints, cache, allocate) -> None:
        """`__init__`'s, one attempt of `problem` (`ir.inputs.attempt`)."""
        cuda = self.device.type == "cuda"
        recipe = problem if isinstance(problem, Problem) else None
        self.recipe = recipe is not None  # a recipe's names (`inputs`, `solve`)
        # a recipe's selection reads no datum's rows (module docstring)
        pb = problem
        if recipe:
            pb = made("mixed problem", to_ir, recipe, data="dtypes")[0]
        checked = ir.check_input_data(pb) if recipe else ir.checks.check(pb)
        solver, env = pb.solver, Env(checked)
        cls = class_key(pb, solver)  # (once: every proposal's)
        from .compile_key import kernel_cache

        # one cache, the launches' and the driver's (module docstring)
        self._cc = kernel_cache(cache, self.arch) if cuda else None
        build = partial(self._structure, recipe, pb, checked, env, solver)
        at = dict(recipe=self.recipe, env=env, cls=cls)
        menu = partial(proposals, pb, solver, self.arch, hints, **at)
        orders = (Schedule() if hints.schedule is None else hints.schedule).orders()
        tried, alone, last, nests = [], {}, [], False  # (tried: `_said`'s record)

        def them():
            """The proposals as tried: the order's place, the row (None: the plan
            without rows, `REQUESTS`), its selection and the rest of its pass."""
            plain = None
            for i, rows in enumerate(tee(menu(), len(orders))):  # (rows read as tried)
                for row, offer in rows:
                    if row is REQUESTS:  # (the last proposal, after every order's)
                        last.append((i, row, offer))
                        break
                    plain = offer
                    yield i, row, offer, copy.copy(rows)
                    if isinstance(row, Default) and i + 1 < len(orders) and nests:
                        break  # (a declared class refused: the next order's first)
                if i + 1 == len(orders) or not nests:
                    break
            for k, (i, row, offer) in enumerate(last):
                if _decides(offer) != _decides(plain):  # (else the plan without rows)
                    yield i, row, offer, last[k + 1 :]

        def follows(i, row, offer, rest) -> bool | str:
            """Whether a proposal that decides another plan follows this one, else
            final: another order's (this order's name), one of the rest of its pass
            (`REQUESTS`: a hint's)."""
            if row is REQUESTS or (i + 1 < len(orders) and (nests or self._nests())):
                return (row is not REQUESTS or bool(rest)) and _order(orders[i])
            rest = [o for r, o in copy.copy(rest) if hints.use or r is not REQUESTS]
            return any(_decides(o) != _decides(offer) for o in rest)

        for i, row, offer, rest in them():
            after = partial(follows, i, row, offer, rest)
            now = [*tried, (i, row, None)]
            said = _said(orders, now)
            try:
                build(said, orders[i], offer)
                memo = alone.setdefault(i, {})  # (the plan without rows, the order's)
                why = "it moves a run the hint decides"
                if self._keeps(row, hints, build, menu, memo, said, orders[i], offer):
                    self._identify()
                    if allocate:  # (its allocation decides it too)
                        self._allocate()
                    if row is None:  # (no row follows in its pass: read, the IR freed)
                        rest = [x for x in rest if hints.use or x[0] is not REQUESTS]
                        after = partial(follows, i, row, offer, rest)
                    later = rest or follows(i, row, offer, ())  # (a row's: its pass)
                    self._tried, self._after = now, after if later else None
                    return
            except Refused as refused:  # (the proposal's: the next one is tried)
                if row is not REQUESTS and not after():
                    raise  # (none follows it: refused as raised)
                why = refused.refusals  # (its records: the exception holds its frames)
            nests = nests or self._nests()  # (else the next order's is this one)
            tried.append((i, row, why))
        plain = [why for _, row, why in tried if row is None][-1]
        if not isinstance(plain, str):  # (what the ladder reads of the rows before)
            plain = [*plain, *_kept(tried, plain)]
        raise Refused(plain)  # (the last order's: refused as without proposals)

    @property
    def _proposal(self) -> str | None:
        """The proposal taken by the name a refused `allocate()` hands out, None where
        an allocating prepare takes none after it: read off the loop's record
        when asked, at no prepare."""
        (_, row, _), sel = self._tried[-1], self.selection
        after = self._after and self._after()
        mine = None if row in (None, REQUESTS) else row.source
        if not after:
            return None
        if mine in (sel.source, *(source for _, source, _ in sel.prefer.values())):
            return mine
        return "what the hint brings" if after is True else after

    def _identify(self) -> None:
        """The identities of the plan just built (`allocate` sets the code's)."""
        logical, runs = self._logical
        at = (_topology(self.pb), runs, self.arch, str(self.device))
        self.identity = Identity(logical, key("physical", logical, *at), "not compiled")
        self.key = self.identity.physical

    def _nests(self) -> bool:
        """Whether the plan just lowered is other than the pivots' (`lower`: a default
        order whose plan is theirs reads None)."""
        plan = vars(self).get("_plan")
        return plan is not None and plan.schedule.eliminate is not None

    def _keeps(self, row, hints, build, made, memo, *at) -> bool:
        """Whether the row's plan of `at` just built keeps what the hint brings (what
        it names, each place, is the cover's: `cover.hold`): each node a brought run
        runs in the hint's plan without rows under this order runs the same
        implementation here (`cover.placed`), or that plan is refused. Its cover of
        this plan's regions (`prepare.covers`), the plan itself built only where they
        differ (`memo`: the order's), then the row's again where it is refused."""
        if row in (None, REQUESTS) or not hints.use:
            return True
        try:
            sel = next(offer for _, offer in made(recipe=False))()  # (without rows)
            brought = {
                source for _, source, strict in sel.prefer.values() if not strict
            }
            if not brought:
                return True
            other = covers(self.physical, sel, self.arch, Env(self.checked))
            ran = other, self.physical.regions
            mine = placed(self.physical.covers, self.physical.regions)
            if all(mine[k] == v for k, v in placed(*ran, brought).items()):
                return True
        except Refused:  # (its selection's, its cover's)
            return True
        if "admitted" not in memo:
            try:
                memo["admitted"] = build((), at[1], lambda: sel) is None
            except Refused:
                memo["admitted"] = False
                build(*at)  # (the row's plan again, which is taken)
        return not memo["admitted"]

    def _minimum(self, size, aim, name):
        if aim is not None:
            self._aim = aim
        # A narrow class must first make its own index-width refusals.
        if not self._screen or not any(map(wide, self._class.members)):
            return
        try:
            check_minimum(self.device, size, name)
        except Refused:
            self._screened = True
            raise

    def _structure(self, recipe, pb, checked, env, solver, said, sched, offer):
        """The plan of `sched` under the selection `offer` makes (`said`: EXPLAIN's
        lines) through every admission before the allocation: the cover pass, the CPU's,
        the stages' (`PlanStages.structural`) and the schedule's. It sets every
        attribute it reads (a structural plan's are new each call), so a refused
        proposal leaves the next call nothing (`__init__`)."""
        self._collected()  # (what follows a failed allocation: admitted after it)
        sel = offer()
        self.physical = self.stages = None
        self.selection = sel = replace(sel, said=(*said, *sel.said))
        boxed = None  # (the host rows `check` holds in their boxes here, `admit`'s)
        if recipe:
            if self._class is None or checked is None:
                pb = self._ir(recipe)
                checked = ir.checks.check(pb, preference=PREFERENCE.get())
                env = Env(checked)
            rows = ((f, pb.input_data.get((f, "init"))) for f in pb.of(Var, Landmark))
            boxed = {f: x for f, x in rows if f.bounds and isinstance(x, np.ndarray)}
        self.pb, self.solver, self.checked = pb, solver, checked
        self._source_state = "missing" if checked.sources else None
        self.statistics = statistics(pb, env)
        # the recipe's names: its families (`to_ir`'s labels), its data
        # (`_bound`), each its factor's input of that name (an anchor: its
        # landmark family's pixels), a weight its factor's term of that ordinal
        self.fields, self.data, self.shapes = {}, {}, {}
        if recipe:
            taken = _bound(recipe)
            self.fields = {self._own(x).label: x for x in pb.of(Var, Landmark)}
            fam = {**recipe.families, **recipe.landmark_families}
            self.shapes = {n: tuple(fam[n].init.shape) for n in self.fields}
            for x in pb.of(Factor):
                name = self._own(x).label
                lm = recipe.factors[name].incidence.landmark
                for at, its in zip(x.inputs, self._own(x).inputs, strict=True):
                    k = (lm.name, "pixel") if its.name == "anchor" else (name, its.name)
                    if ir.nodes.computed(at.field):
                        for a in at.field.inputs:
                            leaf = (name, self._own(a.field).label)
                            if leaf in taken:
                                self.data[leaf] = a.field
                    if k in taken:
                        self.data[k] = at.field
                for k, w in enumerate(x.weight):
                    if (name, k) in taken:
                        self.data[name, k] = w.at.field
        self._outer = _outer(checked)
        self.schedule = sched
        if self._class is None:
            plan = made("mixed lowering", lower, pb, sched, solver)
        else:  # (a class's scene: its plan, under the scene's trust region)
            plan = replace(self._class.plan, solver=solver)  # (its budget's)
        self._plan = plan
        kw = dict(selection=sel, trusted=self._class is not None)  # (`_bind`'s)
        kw["boxed"] = boxed
        donors = {}
        fixed = self.arrays == "donated_once" or (
            self.arrays == "donated" and checked.sources
        )
        if recipe and fixed and not self._retry:
            offers = {f: taken[k] for k, f in self.data.items()}
            offers.update({f: fam[n].init for n, f in self.fields.items()})
            donors = _exclusive(recipe, self.device, offers)
        sparse = sched.storage.reduced is System.BLOCK_CSR
        target = sparse and self._prefer_windows and self._budget is None
        if target:
            self._aim = None
        if target or (self._screen and self._budget is None):
            kw.update(check_minimum=self._minimum, offered=donors.keys())
        at = plan, env, self.arch
        self.physical = made("mixed cover", prepare_plan, *at, **kw)
        if self.device.type != "cuda":
            _generated_on_the_cpu(self.physical.covers)
        room = _device_bytes(self.device)
        if self._trying_sparse:
            # A refused window target survives for the storage ladder only.
            windowed = sched.storage.workspace_bytes is not None or (
                target and self._aim is not None
            )
            take, self._reduced_reason = choose(self.physical.pattern, room, windowed)
            if not take:
                raise _PreferDense
        elif self._class and self._class.reason:
            # The sparse class failed at compile, before it could see this scene.
            take, reason = choose(system_pattern(env, self.physical.regions), room)
            self._reduced_reason = self._class.reason if take else reason
        if target and self._aim and self._aim.applies(self.physical.pattern):
            self._screened = True
            raise _Windows
        if (
            self._trying_sparse
            and self._serving is None
            and getattr(self._class, "members", None)
        ):
            raise _Learn
        if donors:
            self._stages(donors)
        else:
            self._stages()
        runs = tuple(
            (k, on.value, x.name, x.implementation.name, x.implementation.version)
            for k, c in enumerate(self.physical.covers)
            for on in c
            for x in c[on]
        )
        self._logical = plan.key, runs
        self._made = tuple(sorted({r[3:] for r in runs}))
        honoured(sched, self.physical.covers)

    def allocate(self) -> None:
        """A structural plan (`allocate=False`) made ready to solve: what an allocating
        prepare does after the structure (module docstring): every
        run's launch prepared through the cache, the registered buffers allocated, the
        inputs loaded and the driver made. Then `identity.compiled` is set. Refused on a
        closed or an allocated plan. Failed, it may be called again: every attempt
        starts from the structure (`_allocate`)."""
        self._open("allocate")
        if self.engine is not None:
            why = "it is allocated already"
            raise _refused("setting", "Prepared", "allocate", why, "solve it")
        try:
            self._allocate()
        except Refused as refused:  # (a proposal's: named, with the way back)
            name = self._proposal  # (asked here alone: no prepare pays for it)
            if name is None:
                raise
            why = "prepare took it on its structure (allocate=False)"
            change = "prepare with allocate=True, which takes the next proposal"
            more = Refusal("not_built", name, "allocate()", why, change)
            raise Refused([*refused.refusals, more]) from refused
        if self._class is not None:
            self._class.menu.sealed = True  # (deferred Class.prepare)

    def _collected(self) -> bool:
        """Whether an allocation failed since the last admission, then after ONE
        collection: what follows (the next proposal, the next `allocate()`) is judged
        against the device memory the failed one must hold no longer. Released and its
        exception dropped, what it made is unreachable but for a reference cycle its
        launches may be in (a setup and its writer are in none: `owned.Refresh`), the
        collector's. None failed: none."""
        spent, self._spent = self._spent, False
        if spent:
            gc.collect()
        return spent

    def _allocate(self) -> None:
        """The allocation (`allocate`), from the structure: an attempt after a failed
        one collects (`_collected`), then makes the structural stages again. Failed (any
        exception), its stages released (`_allocated`), the plan is spent until then.
        The device's out-of-memory error, whatever allocation raised it, is a refusal of
        the attempt as an admission's is (the loop takes the next proposal, `allocate()`
        names it): its message names the bytes asked and the bytes held."""
        try:
            with member_scope(self._serving):
                if self._collected():
                    self._stages()
                self._allocated()
        except BaseException as err:
            self._spent = self._retry = True
            if isinstance(err, torch.OutOfMemoryError):
                why = f"the device refused it: {err}"
                at = ("device memory", "an allocation of the prepare", why)
                raise _refused("not_built", *at, "provide more free memory") from err
            raise

    def _stages(self, donors=None) -> None:
        """Build the structural stages for this attempt."""
        at = self.physical, self.checked, self.device, self._cc, self._kept
        menu = self._class and self._class.menu
        self.stages = PlanStages.structural(*at, menu, self._analyses, donors)
        self.stages.arrays = self.arrays  # ownership before allocation (required_bytes)
        if self._names is not None:
            self.stages.env.bind_losses(self._own)
        if self._reduced_reason:
            self.stages.resolved = {"reduced_reason": self._reduced_reason}

    def _allocated(self) -> None:
        st, ex = self.stages, self.schedule.execution
        c = self._class  # (its menu of kernels, the carrier's)
        try:  # (what it makes is the stages' once made: refused, they release it)
            st.launch(self._cc, c and c.menu)
            st.allocate(self.arrays)
            engine = Engine(
                PlanFacts(self._plan, self.checked),
                st,
                device=self.device,
                cache=self._cc,
                arch=self.arch,
                trust=c and c.menu.trust,
                deterministic=ex.deterministic,
                capture=ex.capture in ("graph", "require_graph"),
            )
            # (a class: all it declares made before it is sealed)
            if c and c.declaration.statistics and not c.menu.sealed:
                st.check_statistics(admit=False)
            if c and c.declaration.residuals and not c.menu.sealed:
                st.warm_residuals()  # (its query's kernels, none launched)
            self.engine = engine  # (all of it made: refused, none published)
        except BaseException:
            st.discard()
            raise
        self.identity = replace(self.identity, compiled=key("compiled", self._made))

    # -- solves ------------------------------------------------------------------------

    def _open(self, method: str) -> None:
        if self.closed:
            raise _refused(
                "setting",
                f"Prepared.{method}",
                "a closed plan",
                "close() released it",
                "prepare again",
            )

    def _live(self, method="solve") -> None:
        self._open(method)
        if self._source_state:
            missing = ", ".join(where(f) for f in self.checked.sources)
            raise _refused(
                "data",
                "Prepared",
                method,
                f"{self._source_state} sources for {missing}",
                "load(sources=...) first"
                if self._source_state == "missing"
                else "prepare another scene",
            )
        if self.engine is None:
            why = "prepared with allocate=False: it explains until allocate()"
            raise _refused("setting", "Prepared", "solve", why, "call allocate()")

    def _solver(self, out: Collector, solver):
        """This solve's trust region: the problem's, or one admitted against it
        (`check_solver`: its data fields, fewer iterations without phases)."""
        from .solve_checks import check_solver

        if solver is not None:
            check_solver(solver, self.solver, self.pb.of(Phase), out)
        return self.solver if solver is None else solver

    def _check(self, out: Collector, values, data) -> tuple:
        """{field: rows} of `values` and `data`, each an input of the plan, admitted by
        the rules that admitted its declaration (`ir.checks.replaced`). Data rows fit
        the dtype their writer holds (`PlanStages.holds`), and released inputs also
        admit their placed dtype (`PlanStages.placed`). Returns values, data and the
        starting rows admission read once on the host (`PlanFacts`)."""
        st, given = self.stages, {}
        values, data = self._ours(values), self._ours(data)
        for kind, mine, ours, slot in (
            ("initial", values, st.moves, "init"),
            ("data", data, st.data, "value"),
        ):
            fields = {b.port.field for b in ours}
            for f, x in mine.items():
                if f in fields:
                    given[f, slot] = x
                else:
                    name = where(f) if isinstance(f, (Var, Landmark, Data)) else repr(f)
                    why = f"not an input of the prepared plan's {kind}"
                    out.add("data", f"load {kind}", name, why, "prepare it")
        placed = {b.port.field: str(st.placed(b))[6:] for b in st.released}
        held = {b.port.field: st.holds(b) for b in st.data if b.port.field in data}
        read = ir.checks.replaced(self.pb, self.checked, given, out, placed, held)
        return values, data, {f: x for (f, s), x in read.items() if s == "init"}

    @property
    def required_bytes(self) -> int:
        """Device bytes held by prepare, including the driver and restart state.
        Excludes caller inputs, transient workspaces and later solve allocations, but
        for cuDSS's own memory: counted at once for every phase (`block_solve.measured`,
        the bound its admission checks), though the library allocates it at a solve.
        CUDA sizes include the native allocator's request rounding."""
        self._open("required_bytes")
        if self.stages is None:
            why = "the scene has no plan inventory"
            raise _refused(
                "setting", "Prepared", "required_bytes", why, "prepare a plan scene"
            )
        with member_scope(self._serving):
            return self.stages.required_bytes

    def load(
        self,
        values: dict | None = None,
        *,
        donate: bool | None = None,
        sources=None,
    ) -> None:
        """`values` the baseline of every solve from now (module docstring); each
        refusal by name, before anything is loaded.

        A values load inherits prepare's ownership unless donate is set.
        For a problem with Rows, pass only sources. Yield (host, values) in
        increasing view order. Give all declared fields in landmark-major order
        on the scene's device, in their declared dtypes. Hosts with no rows may
        be skipped. CUDA rows must be ready on the current stream. Exhaustion
        commits the load. Allocation can be retried before iteration begins.
        After iteration starts, prepare another scene for any further load,
        including initial values alone. No replay copy is kept."""
        self._open("load")
        if sources is not None:
            if (
                donate is not None
                or values is not None
                or self._source_state != "missing"
            ):
                raise _refused(
                    "setting",
                    "Prepared.load",
                    "sources",
                    "expected only outstanding source rows",
                    "prepare with Rows",
                )
            from .sources import load

            if self.engine is None:
                self.allocate()
            self._source_state = "loading"
            try:
                load(self, sources)
            except BaseException:
                self._source_state = "failed"
                raise
            self._source_state = None
            return
        self._live("load")
        if self.arrays == "donated_once":
            raise _refused(
                "setting", "Prepared.load", "reload", "fixed inputs", "prepare again"
            )
        if self.checked is not None and self.checked.sources:
            raise _refused(
                "setting",
                "Prepared.load",
                "reload",
                "source rows have no replay copy",
                "prepare another scene",
            )
        if values is None:
            raise _refused(
                "setting",
                "Prepared.load",
                "no inputs",
                "expected values or sources",
                "supply rows",
            )
        arrays = None if donate is None else ("donated" if donate else "owned")
        initial, data, weights = self._given(values)
        out = Collector()
        data.update(weights.values())
        initial, data, rows = self._check(out, initial, data)
        out.raise_any()
        st, facts = self.stages, self.engine.facts
        given = {
            f: rows[f] if f in rows else entry(x, carried=True)
            for f, x in initial.items()
            if f in facts.read
        }  # (the rows a check read on the host: read once)
        if given:  # (admitted before any write: refused, none loaded)
            masks = facts.admit(given, self.device, facts.solver)
        st.load(initial, data, arrays=arrays)
        for b in st.moves:  # (what a later admission reads: the plan's own copy)
            if b.port.field in given:
                facts.loaded[b.port.field] = entry(st.start[b], carried=True)
        if given:
            facts.admitted = facts.solver, masks

    def _ir(self, recipe):
        """`recipe`'s IR with its rows as the plan binds it (`to_ir`, a class's
        scene to its class: `bind`)."""
        pb = made("mixed problem", to_ir, recipe)[0]
        if self._class is not None:
            pb, self._names = bind(self._class.declaration, pb, self._class.kept)
        return pb

    def _given(self, values) -> tuple:
        """`values` (`load`) as ({field: starting rows}, {datum: rows}, {(factor,
        ordinal): (datum, rows)}) on the plan's nodes (module docstring), refused by
        name."""
        out, initial, data, weights = Collector(), {}, {}, {}
        parts = {"initial": {}, "data": {}, "weights": {}}
        for kind, x in dict(values).items():
            if kind in parts:
                parts[kind] = x
            else:
                why = 'a load names "initial", "data" and "weights"'
                out.add("setting", "Prepared.load", repr(kind), why, "name one")
        nodes = {id(n) for n in (*self.fields.values(), *self.data.values())}
        for k, x in parts["initial"].items():
            if not self.recipe or id(k) in nodes:
                initial[k] = x  # (a node: `_check` admits it)
            elif k in self.fields:
                initial[self.fields[k]] = x
            else:
                why = f"no family {k!r}: one of {sorted(self.fields)}"
                out.add("unknown_family", repr(k), "load initial", why, "name one")
        for k, x in parts["data"].items():
            if not self.recipe or id(k) in nodes:
                data[k] = x
            elif type(k) is tuple and k in self.data and type(k[1]) is str:
                if isinstance(x, tuple):
                    why = "an indexed datum's (table, ids)"
                    out.add("data", "load data", repr(k), why, "pass plain rows")
                data[self.data[k]] = x
            else:
                why = "no datum of the recipe by that (factor, name)"
                out.add("data", "load data", repr(k), why, "name one")
        for k, x in parts["weights"].items():
            f = self._weight(k)
            if f is None:
                why = "no term of rows of that ordinal in the factor's weight"
                change = "name (factor, ordinal) of a term of rows"
                out.add("data", "load weights", repr(k), why, change)
            else:
                weights[k] = f, x
        out.raise_any()
        return initial, data, weights

    def _weight(self, k) -> Data | None:
        """The datum of the weight term `k`, (factor, ordinal): a factor by its name
        (or, on the IR path, its node), the term's ordinal in the factor's weight; None
        where it names none or the term is not of rows."""
        if type(k) is not tuple or len(k) != 2 or type(k[1]) is not int:
            return None
        if self.recipe:
            return self.data[k] if k in self.data else None
        factor, n = next(iter(self._ours({k[0]: None}))), k[1]
        for x in self.pb.of(Factor):
            if (x is factor or x.label == factor) and 0 <= n < len(x.weight):
                w = x.weight[n]
                rows = isinstance(w, Term) and type(w.at.field) is Data
                return w.at.field if rows else None
        return None

    def _own(self, node):
        """The scene's own node of `node` (a class's scene's: its labels, `_names`)."""
        return node if self._names is None else self._names[node]

    def _ours(self, given: dict) -> dict:
        """`given` {node: x} by the class's nodes (a class's IR scene names its own)."""
        if self._names is None:
            return dict(given)
        mine = {id(n): k for k, n in self._names.items()}
        return {mine[id(f)] if id(f) in mine else f: x for f, x in given.items()}

    def solve(self, params: Params | None = None) -> Solution:
        """One solve from the baseline under `params` (module docstring); each
        refusal by name. For cuDSS, solve on the CUDA stream used to prepare."""
        self._live()
        params = Params() if params is None else params
        self.stages.env.losses.schedule(params.values or {})
        out = Collector()
        solver = self._solver(out, params.solver)
        if params.statistics:
            from .solve_checks import check_statistics

            lms = [(self._own(f).label or where(f), f) for f in self.pb.of(Landmark)]
            check_statistics(lms, out)
        out.raise_any()
        if params.statistics:  # (the query, made and admitted before it)
            self.stages.check_statistics()
        self.stages.solver = solver
        stats = {} if params.statistics else None
        values, summary, phases = self.engine.solve({}, {}, stats, solver)
        summary.ran_on = self.engine.ran_on
        if self.recipe:  # keyed and shaped as declared (module docstring)
            label = {f: self._own(f).label for f in values}
            values = {
                label[f]: v.reshape(self.shapes[label[f]]) for f, v in values.items()
            }
            if stats is not None:
                stats = {self._own(f).label: st for f, st in stats.items()}
        elif self._names is not None:  # (a class's IR scene: by its own nodes)
            values = {self._names[f]: v for f, v in values.items()}
            if stats is not None:
                stats = {self._names[f]: st for f, st in stats.items()}
        e, ident = self.engine, self.identity
        prov = Provenance(
            ident.logical,
            ident.physical,
            e.ran(self.schedule),
            e.arch,
            e.deterministic,
            __version__,
            asdict(solver),
            loss_values=tuple(
                dict(v) for v in self.stages.env.losses.ran[: len(phases)]
            ),
        )
        return self._route(Solution(values, summary, phases, prov, statistics=stats))

    def _row_selection(self, factor=None, fields=None, rows=None, dtype=torch.float64):
        """Validate a row query before evaluation."""
        out, keys = Collector(), {}
        for f in self.pb.of(Factor):
            keys[f] = self._own(f).label if self.recipe else self._own(f)
        label = lambda k: getattr(k, "label", k)
        named = [f for f, k in keys.items() if factor in (None, f, k, label(k))]
        fields = RESIDUAL_FIELDS if fields is None else tuple(fields)
        asked = "Prepared.residuals"
        if not named:
            why = f"no factor {factor!r}: one of {sorted(map(str, keys.values()))}"
            out.add("unknown_family", asked, repr(factor), why, "name one")
        for k in set(fields) - set(RESIDUAL_FIELDS):
            why = f"no field {k!r}: of {RESIDUAL_FIELDS}"
            out.add("setting", asked, "fields", why, "name those")
        if dtype not in (torch.float64, torch.float32):
            why = "its floats are fp64 or fp32"
            out.add("setting", asked, f"dtype {dtype}", why, "name one")
        if rows is not None and factor is None:
            why = "observation ids name the rows of one factor"
            out.add("setting", asked, "rows", why, "name its factor")
        out.raise_any()
        at, dev = None, self.device
        if rows is not None:
            at = torch.as_tensor(rows, device=dev).reshape(-1)
            at = at if at.numel() else at.long()  # (no row: of no dtype)
            n = self._observations(named[0])
            if (
                at.dtype.is_floating_point
                or at.is_complex()
                or at.dtype == torch.bool
                or (at.numel() and not 0 <= int(at.min()) <= int(at.max()) < n)
            ):
                why = f"observation ids are integers in [0, {n})"
                out.add("index", asked, "rows", why, "pass ids of the factor's rows")
            at = at.to(torch.int64)
        out.raise_any()
        return keys, named, fields, at

    def residuals(
        self,
        values=None,
        *,
        factor=None,
        fields=None,
        rows=None,
        dtype=torch.float64,
        loss=None,
    ) -> dict:
        """The row query (module docstring); each refusal by name, before anything is
        evaluated."""
        self._live("residuals")
        keys, named, fields, at = self._row_selection(factor, fields, rows, dtype)
        out, dev = Collector(), self.device
        st = self.stages
        feed = None if loss is None else st.env.losses.at(loss)
        initial = self._given({"initial": values or {}})[0]
        initial = self._check(out, initial, {})[0]
        out.raise_any()
        given = {
            b.port.field: st._staged(b, initial[b.port.field]).to(dev).contiguous()
            for b in st.moves
            if b.port.field in initial
        }
        want = set(fields) | ({"r"} if "finite" in fields else set())
        if feed is None:
            evaluated = st.residuals(given, named, tuple(want), at, dtype)
        else:
            kept = dict(st.env.losses.feed)
            st.env.fill_losses(feed)
            try:
                evaluated = st.residuals(given, named, tuple(want), at, dtype)
            finally:
                st.env.fill_losses(kept)
        res = {}
        for f, got in evaluated.items():
            lm = next(
                (x.at.path for x in traced(f).ins if isinstance(x.at.field, Landmark)),
                None,
            )
            if "landmark" in fields and lm is not None:
                ids = st.env.rows(lm)
                got["landmark"] = ids.clone() if at is None else ids[at]
            if "observation" in fields:
                n = st.env.size(f.space)
                got["observation"] = torch.arange(n, device=dev) if at is None else at
            full = Residuals(**dict.fromkeys(RESIDUAL_FIELDS) | got)
            res[keys[f]] = full.select(fields)
        return res

    def _observations(self, f) -> int:
        """The factor `f`'s observation count."""
        return self.stages.env.size(f.space)

    def _route(self, sol: Solution) -> Solution:
        """`sol`, its provenance's schedule saying the route that produced it: the
        selection's `source`, the `covers` (the kernels of the cover's runs by name),
        `class` the key of the class its scene was prepared against (`runtime.compiled_class`),
        else None, `declined` the refusals of a class that did not take it
        (`prepare`)."""
        runs = self.physical.receipt.runs
        route = {
            "source": self.selection.source,
            "covers": sorted({named.partition("@")[0] for _, _, named in runs}),
            "class": self._class and self._class.key,
        }
        if (
            self._declined
        ):  # (none: the route a call that met no refusal of a class has)
            route["declined"] = self._declined
        schedule = {**sol.provenance.schedule, **route}
        sol.provenance = replace(sol.provenance, schedule=schedule)
        return sol

    def placed_dtype(self, factor: str, name: str) -> torch.dtype:
        """The dtype a recipe's datum `name` of factor `factor` (an anchor: its
        landmark family and "pixel") is placed at: its registered buffer's (a solve's
        rows are cast to it, a released input at the one its writers read it in:
        `PlanStages.placed`). KeyError: no such datum."""
        self._live("placed_dtype")
        f = self.data.get((factor, name))
        if f is None:
            raise KeyError(f"placed_dtype: {factor!r} has no datum {name!r}")
        st = self.stages
        b = next(b for b in st.data if b.port.field is f)
        if b in st.released:
            return st.placed(b)
        return st.bufs[b].dtype

    # -- EXPLAIN -----------------------------------------------------------------------

    def explain(self) -> str:
        """The prepared plan as text (module docstring)."""
        if self.closed and self._explanation is not None:
            return self._explanation
        self._open("explain")
        sel, ident = self.selection, self.identity
        out = [
            f"prepared plan {self.key[:8]} on {self.device} ({self.arch}) "
            f"[{sel.source}]",
            _OWNS[self.arrays],
            f"identity: logical {ident.logical[:8]}, physical {ident.physical[:8]}, "
            f"compiled {ident.compiled[:8]}",
            *(f"  {s}" for s in sel.said),
            f"statistics: {self.statistics['observations']} observations, "
            f"{self.statistics['columns']} columns",
            *(f"gauge: {where(g)}" + _TRUSTS.get(g.kind, "") for g in self.pb.gauges),
            *(
                f"gauge rule: {where(d)}, {where(x)} on the world side" + _OUTER
                for d, x in self._outer
            ),
        ]
        st = self.stages
        reason = self._reduced_reason
        if reason is None:
            if self.schedule.replays is not None:
                reason = "receipt replay"
            elif self.schedule.storage.reduced is not None:
                reason = "named by the schedule"
            else:
                reason = "default"
        out.append(f"reduced storage: {self.physical.reduced.value} ({reason})")
        runs = [x for c in self.physical.covers for on in c for x in c[on]]
        every = [x for ph in st.launches or () for on in ph for x in ph[on]]
        host = [reads_host(x) for x in every]
        ends = [_END[x.capturable, h] for x, h in zip(every, host, strict=True)]
        if st.launches is None:  # (allocate=False: no launch prepared)
            ends = ["  launch not prepared"] * len(runs)
        for line, end, run in zip(lines(self.physical.covers), ends, runs, strict=True):
            out.append(line + end)
            if choices := run.implementation.registration_choices:
                out.append(f"      registered choices: {choices}")
            out += [f"      {w}" for w in run.why.split("; ") if w]
        out += [f"  {owner}: {line}" for owner, line in st.bufs.settled]
        sized = sum(s.nbytes for s in st.specs.values())
        held = (
            "not allocated" if st.allocated is None else f"{st.allocated} B allocated"
        )
        host = sum(host)
        capture = (
            "capture: not known, no launch prepared (allocate=False)"
            if st.launches is None
            else f"capture: {'possible' if st.capturable else 'off'}, {host} runs read "
            "the host"
        )
        if self.schedule.execution.capture == "require_graph":
            capture += " (Execution.capture='require_graph', generated device scalars)"
        return "\n".join(
            out
            + [
                f"buffers: {len(st.specs)} registered, {sized} B sized, {held}",
                *st.bufs.lines(),
                *st.bufs.store_lines(),
                capture,
            ]
        )

    def close(self) -> None:
        """Release the buffers and the runs' tables (a second close does nothing)."""
        if self.closed:
            return
        kept = {k: vars(self)[k] for k in ("key", "device", "arch", "identity")}
        try:
            receipt = self.physical.receipt if self.physical else None
            kept["receipt"] = receipt.text() if receipt else None
            kept["cover_names"] = receipt.runs if receipt else ()
            kept["_explanation"] = self.explain()
        finally:
            self._release(kept)

    def _release(self, kept):
        with After(self._finish_close, kept):
            if self.engine is not None:
                self.engine.close()
            else:
                self.stages.release()

    def _finish_close(self, kept):
        if self.engine is None or self.engine.stages is None:
            vars(self).update(dict.fromkeys(vars(self)), **kept, closed=True)

    def __enter__(self):
        """`with dsolve.prepare(problem) as prepared:` closed when the block ends."""
        self._open("__enter__")
        return self

    def __exit__(self, *exc) -> None:
        """Close it; an exception raised in the block propagates."""
        self.close()


__all__ = ["Hints", "Identity", "Params", "Prepared", "prepare"]
