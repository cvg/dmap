# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The plan's buffers as the plan site holds them, and what an implementation of that
site makes of its run.

    named(x, out, numbers=True)   the buffers a node's field names (`cover`'s too)
    specs(plan, regions, covers, env, pattern=None) -> {Buffer: BufferSpec}
                every buffer the decided `regions` of the logical `plan` name and the
                graph's inputs, once each: its entries' dtype as held, its shape at the
                checked sizes (`extent.extent`), how long it lives, where, and the runs
                that read and write it (`covers`: per region {rate: (cover.Run, ...)}).
                `pattern`: the physical plan's of a block-sparse reduced system
                (`prepare.Pattern`): a system's values are then its phase's lower
                entries
    BufferSpec(buffer, dtype, shape, lifetime, residency, readers, writers, shares,
               pattern, form)
        nbytes  its bytes (a `Resource`'s: its implementation's, shape None, 0;
                a host table held as its form, `form`: 0, as none is made)
        shares  the held buffer whose storage it lies in (None: its own)
        pattern the lower pattern its values lie in (of the phase's
                columns, shape (nnz,)): a reduced system's values in
                block-sparse storage. None: dense. What writes or reads the system
                takes its storage from here
    Lifetime    PREPARED (the structure), SOLVE (a solve's inputs and what only they
                set), PHASE (a phase's masks, its Jacobi scale, the closing gradient),
                OUTER (a candidate's), STEP (a linearization's), LAUNCH (a scratch's:
                inside one launch of its one reader), WINDOW (a windowed run's
                declared buffer: a window's, or carried from a scope's first window
                to its last, inside one launch)
    Residency   DEVICE, HOST, PINNED
    Held(owner, name, kind)   an implementation's own buffer as the registry names
                it: `owner` the implementation (`Implementation.named`), `kind` a
                "buffer", a "table" (an index table: host integers, never written
                after) or a "scratch"
    Buffers(specs, device)   the workspace: a buffer to its tensor. `allocate(bufs)`
                makes those at fixed addresses (a write copies into them, `put`); a
                buffer not allocated holds the tensor its last writer published.
                An implementation publishes each tensor contiguous in its declared
                shape (`writer`: the plan site's check of each value `put` binds)
        own(owner, name, dtype, shape, lifetime, readers, writers, residency=)
        table(owner, name, values, lifetime, readers, narrow=, share=, ...)
        scratch(owner, name, dtype, shape, reader, share=)
        plan_windows(owner, declaration, budget, change="") -> windows.Windows
        enter_windows(owner, planned)   the same, planned at an admission
        window(owner, windows, name, readers, writers)
                the ONE place a plan-site implementation allocates: each registers
                the buffer in `owned` ({Held: BufferSpec}) with its readers, dtype,
                lifetime and residency, makes it and returns its tensor. A lifetime
                and the readers are what the maker reads off the plan's nodes, never
                a record of launches
                A run's windows under the schedule's workspace bytes
                (`plan.windows`) are planned here, each declared buffer made once at
                its largest window: `lines()` are EXPLAIN's, and what the registry
                holds of them is what they say
        seal()  prepare is over: a later maker is refused, and a declared window
                buffer that was never made
        holds(tensor)   whether it lies in a registered buffer's storage
    Launch      (protocol) what a plan-site implementation's `prepare` returns
    crossing(kept)  the first buffer one run keeps apart (its admission's, or its
                launch's `Launch.private`) that a run of another implementation
                needs: one that reads or writes it where the keeper writes it, one
                that writes it where the keeper reads it. -> (buffer, the keeper's
                run, the other run); None: none. `kept`: (cover.Run, the buffers
                it keeps apart) pairs
    freeze(memo, a)   a host array prepare made, read-only, recorded in prepare's
                proof memo when it owns its memory (`owned._once`, an inverse order)
    frozen_fact(memo, what, array, make)   `make(array)` once per array prepare froze
                while its attempt is open (`ExecutionContext.proof_memo`), else at
                every call (an order's digest, its inverse, a table's affine piece)

A held dtype is torch's name of it: a buffer's own (`nodes.Dtype`), a mask's `bool` (one
byte, as U8), a loop number's `float64` (0-d). Readers and writers are each
(phase, rate, run name); a run that adds into a buffer (a cost, a decrease, the
solved flag, a norm) both reads and writes it.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import Protocol

from ...ir.inputs import shared
from ...ir.segments import CHUNK, Segments, form_of, pieces, whole
from ...ir.shared import Made
from ..buffers import check_capacity
from .extent import extent
from .nodes import ENTRY, Buffer, Gather, Mask, Rate, Reduced
from .nodes import Resource, Scalar
from .nodes import SEARCH, DataRows, Values
from .windows import plan as windows_plan

Lifetime = Enum("Lifetime", "PREPARED SOLVE PHASE OUTER STEP LAUNCH WINDOW")
Residency = Enum("Residency", "DEVICE HOST PINNED")
INSIDE = {Lifetime.PHASE, Lifetime.OUTER, Lifetime.STEP}  # (a phase's, or shorter)

#: per node kind, the fields it writes; of them those it adds into (read and written)
WRITES = {
    "Refresh": ("out",),
    "Linearize": ("direct", "rows", "pivots", "cost", "scale")
    + ("references", "gradients", "records", "raws", "raw", "out"),
    "Products": ("out", "solved"),
    "Map": ("out",),
    "Pushforward": ("out",),
    "Assemble": ("system", "gradient", "diagonal", "raw"),
    "Stop": ("out", "closing"),
    "Damp": ("out", "scale"),
    "Factorize": ("out", "solved"),
    "Solve": ("step", "decrease", "solved"),
    "Backsub": ("out", "decrease", "solved"),
    "Retract": ("out", "norms"),
    "Evaluate": ("merit",),
    "Sample": ("trial", "sampled"),
}
ADDS = {"cost", "scale", "solved", "decrease", "norms", "merit", "closing"}
ADDS |= {"references"}  # (a row-form stage's first diagonal: as `scale`)
ADDS_TO = {("Stop", "out")}  # (the stopping gradient: a maximum taken into it)


HELD = ("buffer", "table", "scratch")


@dataclass(frozen=True)
class Held:
    owner: str
    name: str
    kind: str = "buffer"

    def __post_init__(self):
        if self.kind not in HELD:
            raise ValueError(f"{self}: a held buffer is one of {HELD}")

    def __str__(self) -> str:
        return f"{self.owner}.{self.name} ({self.kind})"


@dataclass(frozen=True)
class BufferSpec:
    buffer: Buffer | Held
    dtype: str | None
    shape: tuple | None
    lifetime: Lifetime
    residency: Residency
    readers: tuple
    writers: tuple
    shares: Held | None = None
    pattern: object = None
    form: bool = False
    deferred: bool = False  # storage acquired after prepare

    @property
    def nbytes(self) -> int:
        if self.shape is None or self.form:
            return 0
        size = {"bool": 1, "uint8": 1, "int8": 1, "int16": 2, "uint16": 2}
        size |= {"float16": 2, "float32": 4, "int32": 4, "float64": 8, "int64": 8}
        return math.prod(self.shape) * size[self.dtype]


def named(x, out: list, numbers: bool = True) -> list:
    """`out` with the buffers `x` (a node's field) names, a gather's for it; a loop
    number's (a `Scalar` port) only with `numbers`."""
    if isinstance(x, Gather):
        out.append(x.buffer)
    elif isinstance(x, Buffer) and (numbers or not isinstance(x.port, Scalar)):
        out.append(x)
    elif isinstance(x, tuple):
        for y in x:
            named(y, out, numbers)
    return out


def touched(node) -> tuple:
    """(the buffers `node` reads, those it writes): `WRITES`, `ADDS`."""
    kind, reads, writes = type(node).__name__, [], []
    for f in dataclasses.fields(node):
        some = named(getattr(node, f.name), [])
        written = f.name in WRITES[kind]
        writes += some * written
        both = f.name in ADDS or (kind, f.name) in ADDS_TO
        reads += some * (not written or both)
    return tuple(reads), tuple(writes)


def _shape(b: Buffer, env, inputs, lower=None) -> tuple | None:
    p = b.port
    if isinstance(p, Resource):
        return None
    if isinstance(p, Scalar):
        return ()
    if lower is not None:
        return (lower.nnz,)
    n = extent(b).at(env)
    if isinstance(p, Reduced):
        return (math.isqrt(n),) * 2 if p.rank == 2 else (n,)
    if b in inputs or isinstance(p, (Values, DataRows)):
        return (n, math.prod(b.block))
    return (n, *b.block)


def _dtype(b: Buffer) -> str | None:
    if isinstance(b.port, Resource):
        return None
    return "bool" if isinstance(b.port, Mask) else b.dtype.value


def specs(plan, regions, covers, env, pattern=None) -> dict:
    graph, inputs, lowers = plan.graph, set(plan.graph.inputs), {}

    def lower(b):
        """The lower pattern of a reduced system's values in block-sparse storage."""
        p = b.port
        if pattern is None or not isinstance(p, Reduced) or p.rank != 2:
            return None
        if p.columns not in lowers:
            lowers[p.columns] = pattern.phase(p.columns, env)
        return lowers[p.columns]

    loop, seen = graph.loop, {b: [[], [], None] for b in (*graph.inputs, *graph.loop)}
    scales = {  # a phase's Jacobi scales, its first diagonal's (Linearize, Damp)
        b
        for at in regions
        for ns in at.values()
        for n in ns
        for b in (getattr(n, "scale", None), *getattr(n, "references", ()))
        if b is not None
    }
    for k, (at, cover) in enumerate(zip(regions, covers)):
        for on, runs in cover.items():
            for run in runs:
                label = (k, on.value, run.name)
                for node in run.nodes:
                    if not any(node is n for n in at[on]):
                        continue  # (a slower rate's node a kernel computes again)
                    reads, writes = touched(node)
                    for b in reads:
                        seen.setdefault(b, [[], [], None])[0].append(label)
                    for b in writes:
                        s = seen.setdefault(b, [[], [], None])
                        s[1].append(label)
                        s[2] = on if s[2] in (None, ENTRY) else s[2]
    out = {}
    for b, (readers, writers, on) in seen.items():
        out[b] = BufferSpec(
            b,
            _dtype(b),
            _shape(b, env, inputs, lower(b)),
            Lifetime.PHASE if b in scales else _lifetime(b, on, inputs, loop),
            Residency.DEVICE,
            tuple(dict.fromkeys(readers)),
            tuple(dict.fromkeys(writers)),
            pattern=lower(b),
        )
    return out


def _source(b, regions):
    for phase, region in enumerate(regions):
        for nodes in region.values():
            for n in nodes:
                kind = type(n).__name__
                for field in WRITES[kind]:
                    outputs = named(getattr(n, field, None), [])
                    if b in outputs:
                        index = f"[{outputs.index(b)}]" if len(outputs) > 1 else ""
                        return f"phase {phase} {kind}.{field}{index}"
    port = b.port
    return getattr(getattr(port, "field", port), "label", "") or type(port).__name__


def check_sizes(specs, device, regions=()):
    """Check each physical memory's sized storage once, naming its largest buffer."""
    by_device = {}
    for name, s in specs.items():
        if s.shape is not None and s.shares is None:
            target = str(device) if s.residency is Residency.DEVICE else "cpu"
            target = "cpu" if target.startswith("cpu:") else target
            by_device.setdefault(target, []).append((s.nbytes, name, s))
    required = 0
    for target, rows in by_device.items():
        size, name, s = max(rows, key=lambda row: row[0])
        port = getattr(s.buffer, "port", None)
        if isinstance(name, Buffer):
            name = _source(name, regions)
        elif isinstance(name, str):
            name = " and ".join(k for n, k, _ in rows if n == size)
        kind = type(port).__name__ if port is not None else s.buffer.kind
        need = sum(row[0] for row in rows)
        what = (
            f"{need} bytes on {target}, largest {name}, port {kind} {s.shape}, {size} B"
        )
        change = "reduce the problem size or provide more free memory"
        if isinstance(port, Reduced) and port.rank == 2 and s.pattern is None:
            what += f", dense square of {s.shape[0]} columns"
            change = "use fewer boundary columns, or sparse reduced storage once a "
            change += "class serving this plan supports it"
        check_capacity("plan buffers", what, need, target, change)
        if target == str(device) or (target == "cpu" and str(device).startswith("cpu")):
            required = need
    return required


def _lifetime(b: Buffer, on, inputs: set, loop) -> Lifetime:
    """A buffer's lifetime: an input's by its port (a count's: the structure), a loop
    number's (the closing gradient a phase's), a mask's the phase's, else its writer's
    rate (a Jacobi scale's: the phase's, `specs`)."""
    p = b.port
    if b in inputs:
        if isinstance(p, Mask):
            return Lifetime.PHASE
        counted = isinstance(p, DataRows) and type(p.field).__name__ == "Count"
        return Lifetime.PREPARED if counted else Lifetime.SOLVE
    if b is loop.g_prev or isinstance(p, Mask):
        return Lifetime.PHASE
    if isinstance(p, Scalar):
        return Lifetime.STEP
    if on is ENTRY:
        return Lifetime.PHASE
    if on in (Rate.CANDIDATE, SEARCH):
        return Lifetime.OUTER
    if on is Rate.STEP:
        return Lifetime.STEP
    return Lifetime.SOLVE if on is None else Lifetime.PHASE


def in_layout(t, shape) -> bool:
    """Whether a kernel reading `shape`'s entries in a row from the tensor `t`'s address
    reads its values: strided, in `shape`, contiguous, no negative or conjugate bit. A
    storage is judged when it becomes what kernels read: adopted (`allocate`, in the
    layout the registry would make, its dtype `adopted`'s), or held from user code
    (`plan_site._layout`)."""
    import torch

    plain = t.layout == torch.strided and not (t.is_neg() or t.is_conj())
    return plain and t.shape == shape and t.is_contiguous()


#: a proof memo's arrays prepare froze ({id: the array}) and their facts ({(what, id):
#: the fact}), shared by every memo of one prepare (`ExecutionContext.proof_memo`)
FROZEN = ("frozen arrays",)


def freeze(memo, a):
    """`a`, a host array prepare made, read-only. One that owns its memory is recorded
    in prepare's `memo` while its attempt is open (`shared`): no one writes it, as
    prepare's generated setup alone holds it and a table copies it (`table`)."""
    a.setflags(write=False)
    if (memo := shared(memo)) is not None and a.flags.owndata:
        memo.setdefault(FROZEN, {})[id(a)] = a
    return a


def frozen_fact(memo, what, array, make):
    """`make(array)`, the fact `what` of a host array's bytes, made once per array
    prepare froze (`freeze`) while its `memo`'s attempt is open (`shared`: an ended
    one is empty). Any other array, read-only or not (a caller's, the inputs' rows,
    which a torch stage reads without a copy), is read at every call."""
    facts = {} if memo is None else memo.get(FROZEN, {})
    if facts.get(id(array)) is not array:
        return make(array)
    if (what, id(array)) not in facts:
        facts[what, id(array)] = make(array)
    return facts[what, id(array)]


def _line(a, span) -> tuple | None:
    """(first, step) of a signed integer table that is one affine piece (`first +
    step * p`), else None, decided exactly: by its endpoints, then by every
    difference, taken in int64 a chunk at a time (`span`, its greatest value less
    its least, leaves no wrap). Of no entry (0, 0), of one (it, 0)."""
    import numpy as np

    if a.size < 2:
        return (int(a[0]) if a.size else 0), 0
    first, step = int(a[0]), int(a[1]) - int(a[0])
    if span >= 2**63 or int(a[-1]) - first != step * (a.size - 1):
        return None
    for lo in range(0, a.size - 1, CHUNK):
        part = a[lo : lo + CHUNK + 1]
        if (np.subtract(part[1:], part[:-1], dtype=np.int64) != step).any():
            return None
    return first, step


def _bytes(entries, unit: int, windows) -> int:
    """A table's bytes under `windows` (`Buffers.table`'s `again`)."""
    return entries(windows) * unit


INT32_LIMIT = 2**31


def fits32(low, high):
    return -INT32_LIMIT <= low and high < INT32_LIMIT


def _narrowed(entries, bounds, windows) -> int:
    """A narrowed int64 table's bytes under `windows` (`Buffers.table`'s `again` with
    its values' bounds there): 4 an entry where they fit int32, as `_read` narrows
    them, else 8."""
    return entries(windows) * (4 if fits32(*bounds(windows)) else 8)


def _differ(a, b) -> bool:
    """Whether two tables' host values differ, a form's made whole (`whole`): a
    check's own read."""
    return bool((whole(a) != whole(b)).any())


def _narrower(dtype, than) -> bool:
    """Whether the float `dtype` holds fewer bytes than the float `than`."""
    floats = dtype.is_floating_point and than.is_floating_point
    return floats and dtype.itemsize < than.itemsize


class Buffers(Mapping):
    """One prepared plan's workspace on `device` (module docstring): the tensors of the
    registered buffers `specs`, each present once written (`put`) or allocated."""

    def __init__(self, specs: dict, device, store=None, cap=None):
        self.specs, self.device, self._held, self._fixed = specs, device, {}, set()
        #: the process's `shared.Store` and the bytes it may keep of this plan's tables
        #: (`cap`, None: whatever its size); its keys this plan's tables have: whether
        #: found there (`table`); of those it did not keep, a table and its bytes
        #: (`refused`); EXPLAIN's line of them (`allocate`); a table by its first
        #: name, by its key (`named`)
        self.store, self.cap, self.taken, self.refused = store, cap, {}, {}
        self.said, self.named = None, {}
        #: the tables whose values came as forms (`table`): {Held: "facts", held as
        #: them on the host, "device", made there, or "host", made whole on the host};
        #: `whole`: {Held: the expansions of a form the registry made on the host}
        self.forms, self.whole = {}, Counter()
        self.writer = None  # (the site's check of a value put to be held: `put`)
        self.device_scalars = False  # set by generated launches using the device law
        #: the implementations' own: {Held: BufferSpec}; `notes`: {Held: why a table
        #: choice was not applied to it}
        self.owned, self.notes, self.distinct = {}, {}, {}
        self._own, self._content, self._pool, self._sealed = {}, {}, {}, False
        self._values = {}  # (a shared array table's host values until `seal`, `_equal`)
        self._phased = {}  # (`_phase_storage`)
        #: the runs' windows: [(the owner, its `windows.Windows`)]
        self.windowed = []
        # (each window buffer of its own storage, (key, windows, name), and each
        # table the windows split, (key, windows, its bytes under others): what a
        # count at another budget sizes again, `plan_storage.Counts`)
        self.held_windows = []
        #: what each run's admission settled of its tables, EXPLAIN's: [(the owner, a
        #: line)] (a fold's classes and the proof that formed them)
        self.settled = []

    def adopted(self, at, narrow=frozenset()):
        """The offered addresses that match the registry's own allocation. One of
        `narrow` is adopted at a narrower float dtype too: the buffer is private to
        launches built for that tensor (`plan_site._capture_storage`). Anything else
        reads and writes a buffer at its declared dtype."""
        import torch

        adopted = {}
        if at:
            device = torch.empty(0, device=self.device).device
            for b, t in at.items():
                s = self.specs[b]
                want = getattr(torch, s.dtype)
                if (
                    torch.is_tensor(t)
                    and in_layout(t, s.shape)
                    and t.device == device
                    and (t.dtype == want or (b in narrow and _narrower(t.dtype, want)))
                    and t.stride() == torch.empty(s.shape, device="meta").stride()
                ):
                    adopted[b] = t
        return adopted

    def phase_values(self, b):
        """Bind a fixed sparse candidate matrix to its phase storage."""
        from .select import SPARSE_MIN_COLUMNS

        s = self.specs[b]
        if s.lifetime is Lifetime.OUTER and s.pattern is not None:
            if s.pattern.n >= SPARSE_MIN_COLUMNS:
                at = s.dtype, s.shape, s.lifetime, s.residency, s.readers, s.writers
                first = self._phase_storage(b, *at)
                if first is not None:
                    return self._own[first][: s.shape[0]]

    def allocate(self, which, at=None, narrow=frozenset()) -> int:
        """Allocate `which` at fixed addresses (zeroed): -> their bytes. Once, at
        prepare: refused after `seal` (an address the launches hold never moves). One
        `at` maps is adopted only if it matches the tensor the registry would make
        (`adopted`: or one of `narrow` at a narrower float dtype)."""
        import torch

        if self._sealed:
            raise ValueError(
                "allocate after prepare: the plan's buffers are allocated once"
            )
        if self.store is not None:  # (it keeps this plan's tables, no other's)
            for key, n in self.store.keep(self.taken, self.cap):  # (the cap's out)
                self.refused.setdefault(key, (self.named[key], n))
            found, kept = sum(self.taken.values()), self.store.nbytes()
            self.said = f"shared tables: {found} of {len(self.taken)} found in the "
            self.said += f"process's store, which keeps {kept} bytes on the host"
            if self.refused:  # (a table by its first name)
                over = ", ".join(f"{h} of {n} bytes" for h, n in self.refused.values())
                self.said += f"; not kept under the cap of {self.cap} bytes: {over}"
        which = tuple(which)
        adopted = self.adopted(at, narrow)
        for b in which:
            if b not in adopted and (values := self.phase_values(b)) is not None:
                adopted[b] = values
        distinct = {b: self.specs[b] for b in which if b not in adopted}
        check_sizes(distinct, self.device)
        self.distinct.update(distinct)
        total = 0
        for b in which:
            s = self.specs[b]
            if s.shape is None:
                raise ValueError(f"{b.port} has no shape: its implementation holds it")
            dtype = getattr(torch, s.dtype)
            self._fixed.add(b)
            if b in adopted:
                self._held[b] = adopted[b]
                continue
            self._held[b] = torch.zeros(s.shape, dtype=dtype, device=self.device)
            total += s.nbytes
        return total

    def resident(self):
        """Fixed allocations and launch storage. An adopted address counts once."""
        return self.distinct | self.owned

    def __capture_children__(self) -> dict:
        """The live logical buffers and the storage owned by prepared launches."""
        return dict(logical=self._held, owned=self._own)

    def fixed(self, b: Buffer) -> bool:
        return b in self._fixed

    def owned_named(self, name: str) -> list:
        """The prepared launches' own buffers named `name` (after a setup's prefix)."""
        return [t for h, t in self._own.items() if h.name.endswith(name)]

    def put(self, b: Buffer, value) -> None:
        """`value` into `b`: copied into an allocated one (a number filled), else
        held as given. Only a hold makes `value` what kernels read, so only a hold
        meets the site's check (`writer`): a copy or fill writes storage allocated
        in its layout and binds nothing."""
        if b not in self._fixed:
            if self.writer is not None:
                self.writer(b, value)
            self._held[b] = value
            return
        t = self._held[b]
        if t is value:
            return
        if hasattr(value, "shape"):
            if tuple(value.shape) != tuple(t.shape):
                raise ValueError(
                    f"{b.port}: a value of shape {tuple(value.shape)} into the "
                    f"allocated {tuple(t.shape)}"
                )
            t.copy_(value)
        else:
            t.fill_(value)

    def drop(self, keep) -> None:
        """Forget every buffer not allocated but those of `keep`."""
        self._held = {
            b: t for b, t in self._held.items() if b in self._fixed or b in keep
        }

    def __getitem__(self, b: Buffer):
        return self._held[b]

    def __iter__(self):
        return iter(self._held)

    def __len__(self) -> int:
        return len(self._held)

    def release(self) -> None:
        self._held, self._fixed, self.distinct = {}, set(), {}
        self.owned, self.notes, self.forms, self.whole = {}, {}, {}, Counter()
        self._own, self._content, self._pool, self._sealed = {}, {}, {}, False
        self._phased, self.windowed, self._values = {}, [], {}
        self.held_windows = []

    # -- the implementations' own buffers --------------------------------------------

    def _enter(
        self, held, dtype, shape, life, residency, readers, writers, shares, form=False
    ):
        if self._sealed:
            raise ValueError(f"{held}: made after prepare (a plan allocates there)")
        if residency is Residency.PINNED:
            raise ValueError(f"{held}: a pinned residency is not built (HOST is)")
        if held in self.owned:
            raise ValueError(f"{held} is registered: one buffer a name")
        if not readers:
            raise ValueError(f"{held}: no reader (a buffer nothing reads is not made)")
        spec = BufferSpec(
            held,
            dtype,
            tuple(shape),
            life,
            residency,
            tuple(readers),
            tuple(writers),
            shares,
            form=form,
        )
        if self.device != "meta":
            check_sizes({held: spec}, self.device)
        self.owned[held] = spec
        return spec

    def _make(self, spec):
        import torch

        on_device = spec.residency is Residency.DEVICE
        t = torch.zeros(
            spec.shape,
            dtype=getattr(torch, spec.dtype),
            device=self.device if on_device else "cpu",
        )
        self._own[spec.buffer] = t
        return t

    def own(
        self,
        owner: str,
        name: str,
        dtype: str,
        shape: tuple,
        lifetime: Lifetime,
        readers: tuple,
        writers: tuple,
        residency: Residency = Residency.DEVICE,
        holds: Buffer | None = None,
        again=None,
    ):
        """A buffer of `owner`, zeroed: `readers` and `writers` the runs that read and
        write it (on a host residency it lies on the host). `holds`: the plan buffer
        whose values it holds, at its lifetime, in the storage it shares with the
        holders of that buffer's likes (`_phase_storage`). `again`: (the windows its
        size follows, its entries under other windows), as `table`'s."""
        if not writers:
            raise ValueError(f"{owner}.{name}: no writer (host integers are a table)")
        if again is not None and holds is not None:
            raise ValueError(f"{owner}.{name}: a held buffer's storage is its likes'")
        held = Held(owner, name)
        lifetime = lifetime if holds is None else self.specs[holds].lifetime
        at = (dtype, tuple(shape), lifetime, residency, readers, writers)
        first = None if holds is None else self._phase_storage(holds, *at)
        spec = self._enter(held, *at, first)
        if first is None:
            made = self._make(spec)
            if again is not None and residency is Residency.DEVICE:
                entries = partial(_bytes, again[1], made.element_size())
                self.held_windows.append((held, again[0], entries))
            return made
        self._own[held] = self._own[first][: math.prod(spec.shape)].view(spec.shape)
        return self._own[held]

    def _phase_storage(self, b, dtype, shape, lifetime, residency, *uses):
        """The storage of the holders of the plan buffer `b` and of its likes: buffers
        of other phases the same runs read and write (their labels but the phase),
        declared alike, that live inside their phase (the plan site forgets them when
        the next is entered). Made at the largest. None: `b` has no like."""

        def like(s):  # (its phase, and what it is in any phase)
            # ENTRY finishes the preceding phase before its buffers are
            # dropped. Its system can share the next phase's storage.
            from .select import SPARSE_MIN_COLUMNS

            if s.pattern is not None and s.pattern.n >= SPARSE_MIN_COLUMNS:
                uses = (*s.readers, *s.writers)
                phases = {k - (rate == ENTRY.value) for k, rate, _ in uses}
                if len(phases) == 1 and s.lifetime in INSIDE:
                    return phases.pop(), (s.lifetime.name, s.dtype, "sparse")
            on = {label[0] for label in (*s.readers, *s.writers)}
            if len(on) != 1 or s.shape is None or s.lifetime not in INSIDE:
                return None, None
            runs = tuple(tuple(x[1:] for x in xs) for xs in (s.readers, s.writers))
            return on.pop(), (s.lifetime.name, s.dtype, len(s.shape), runs)

        k, key = like(self.specs[b])
        likes = [s for s in self.specs.values() if key and like(s)[1] == key]
        if len({like(s)[0] for s in likes}) < 2:
            return None
        # Sizing visits fixed candidates last, launch visits them phase by phase.
        # Both the capacity and the name must depend only on the kind and slot.
        size = max(math.prod(s.shape) for s in likes)
        if math.prod(shape) > size:
            return None
        kind = dtype, residency.name, key
        slots = self._phased.setdefault(kind, [])
        for first, phases in slots:
            if k not in phases:
                phases.add(k)
                return first
        first = Held("phase storage", f"{kind} {len(slots)}")
        self._make(self._enter(first, dtype, (size,), lifetime, residency, *uses, None))
        slots.append((first, {k}))
        return first

    def table(
        self,
        owner: str,
        name: str,
        values,
        lifetime: Lifetime,
        readers: tuple,
        *,
        dtype: str = "int64",
        narrow: bool = False,
        share: bool = False,
        residency: Residency = Residency.DEVICE,
        memo: dict | None = None,
        forms: bool = False,
        again=None,
        shape_only=False,
        reach=0,
    ):
        """The caller gives up a finished index tensor and all its aliases. The
        registry may use its storage directly. Tensor tables cannot be shared
        or narrowed. A meta registry keeps only their shapes. With `shape_only`
        it also skips filling device tables from host data. Bounds, narrowing and
        alias decisions still use the real values or their proven form.
        The registry copies host integers or a mask of host booleans
        (`dtype` "bool"). `narrow`: int32 only if both the stored values and
        the addresses they form (entries up to `reach`, exclusive) fit. Include
        those addresses in `again`'s bounds too. `share`: a table
        equal to a registered one in its final content, dtype, lifetime and residency
        is that table. `memo`: prepare's (`frozen_fact`), where `values` prepare froze
        (`freeze`) are digested once. A refusal (a dtype, a range, a byte order not
        native) comes before anything is digested or registered. `values` a
        `shared.Made` on a registry with a store (`store`): what `_read` gives of them
        is what the store keeps under their key and these choices (the host values,
        read-only, the store's own array), then not made again; the table is this
        plan's own tensor of them either way.
        Values that are a form (`segments`, given or a `Made`'s) are read off their
        facts (`bounds`, `key`): a device table is written from them into its own
        storage (`Segments.fill`, which allocates nothing), and a host one is held as
        the form for a registrant that reads forms (`forms`: the form is returned, 0
        bytes of the registry), else written into its own storage on the host (made
        whole by the registry: `store_lines`). A registrant is handed a tensor of the
        final dtype but there, whatever was registered before it. A share's key is a
        function of the content and of what the registry holds (a host form and a
        host array do not share): the key of its one-piece form where the content is
        one affine piece (`_line`, a form's `key`), the form's `key`, else its
        values, compared with each array's before it (`_equal`: no digest). The
        store keeps a form at the facts' bytes. `again`: (the windows that split a
        device table, its entries under other windows[, its values' bounds there: a
        narrowed table's width, `_narrowed`]), what a count at another budget sizes
        again (`held_windows`)."""
        import numpy as np
        import torch

        held, store = Held(owner, name, "table"), self.store
        # (a key: the values' and all `_read` is given beside them)
        how = (dtype, narrow and fits32(0, reach - 1), share)
        at = store is not None and type(values) is Made and (values.key, how)
        kept = store.get(at) if at else None
        if at:
            self.named.setdefault(at, held)
        if kept is None or store.verify:
            read = frozen_fact(
                memo, ("table", how), values, lambda v: self._read(held, v, *how, memo)
            )
            if kept and (read[0] != kept[0] or _differ(read[1], kept[1])):
                raise RuntimeError(f"{held}: the process's store keeps another table")
        facts, host = kept or read
        if torch.is_tensor(host) and host.is_meta and self.device != "meta":
            raise ValueError(f"{held}: a meta tensor has no index values")
        (final, shape, low, high, content), first = facts, None
        form, on_device = form_of(host), residency is Residency.DEVICE
        facts_held = form is not None and forms and not on_device  # (`spec.form`)
        if share:
            key = (final, shape, lifetime, residency, content, facts_held)
            first = self._content.get(key)
            if content is None:  # (an array's values: compared, `_equal`)
                first, key = self._equal(key, low, high, host)
        spec = (held, final, shape, lifetime, residency, readers, (), first)
        self._enter(*spec, form=facts_held)
        if narrow and final == "int64":
            high = max(high, reach - 1)
            self.notes[held] = f"not narrowed: values in [{low}, {high}] pass int32"
        if first is not None:
            self._own[held] = self._own[first]
        else:
            where = self.device if on_device and self.device != "meta" else "cpu"
            held_as = getattr(torch, final)
            if shape_only and self.device == "meta" and on_device:
                self._own[held] = torch.empty(shape, dtype=held_as, device="meta")
            elif torch.is_tensor(host):
                self._own[held] = host.to(
                    device="meta" if self.device == "meta" else where, dtype=held_as
                )
            elif form is None:
                self._own[held] = torch.tensor(host, dtype=held_as, device=where)
            elif facts_held:  # (its own: not the values' readers', nor the store's)
                self._own[held], self.forms[held] = Segments(*form.facts), "facts"
            else:  # (written into its own storage where it lies)
                made = torch.empty(form.size, dtype=held_as, device=where)
                self._own[held] = form.fill(torch, made)
                self.forms[held] = "device" if on_device else "host"
                if not on_device:
                    self.whole[held] += 1
                verify = on_device and store is not None and store.verify
                if verify and _differ(made.cpu().numpy(), form):
                    raise RuntimeError(f"{held}: not its form's table on {where}")
            if share:
                self._content[key] = held
                if content is None:  # (its values, the next one's compare: bytes the
                    # buffers own, a copy of a view, a map, the caller's array)
                    owned = host.base is None and host.flags.owndata
                    owned = owned and host is not values  # (not the caller's)
                    self._values[held] = host if owned else host.copy()
        if at and self.taken.setdefault(at, kept is not None) is False and not kept:
            if form is not None:  # (the store's own form: a copy of its facts)
                host = Segments(*form.facts)
                size = sum(a.nbytes for a in host.facts if a is not None)
            else:
                if np.may_share_memory(host, values.value):  # (not narrowed: the value)
                    host = host.copy()  # (the store's own: none of the values' readers)
                host.setflags(write=False)  # (a guard: the store's readers copy out)
                size = host.nbytes
            if not store.put(at, (facts, host), size, self.taken, self.cap):
                self.refused.setdefault(at, (held, size))
        if again is not None and first is None and on_device:
            if len(again) > 2 and narrow and dtype == "int64":  # (its width there too)
                entries = partial(_narrowed, again[1], again[2])
            else:
                entries = partial(_bytes, again[1], self._own[held].element_size())
            self.held_windows.append((held, again[0], entries))
        return self._own[held]

    def _equal(self, key, low, high, values) -> tuple:
        """(the shared array table under `key` whose values equal `values`, read
        exactly, else None; the key they are registered under): its bounds, then a
        number in each distinct content's order of registration."""
        for k in itertools.count():
            at = (*key[:4], ("values", low, high, k), key[5])
            first = self._content.get(at)
            if first is None or not _differ(self._values[first], values):
                return first, at

    @staticmethod
    def _read(held, source, dtype, narrow, share, memo):
        """A table's host values read (`table`): ((its final dtype, its shape, its
        least and greatest value, its content's digest where shared), the values as
        held). A form uses its facts. A tensor's bounds are read on its device."""
        import numpy as np
        import torch

        tensor = torch.is_tensor(source)
        if tensor:
            if share or narrow:
                raise ValueError(
                    f"{held}: share and narrow are unsupported for tensors"
                )
            if dtype not in ("int32", "int64") or source.dtype not in (
                torch.int32,
                torch.int64,
            ):
                raise ValueError(f"{held}: expected a {dtype} index tensor")
            if not in_layout(source, source.shape):
                raise ValueError(f"{held}: expected a contiguous index tensor")
            low, high = (0, 0)
            if source.numel() and not source.is_meta:
                low, high = torch.stack(torch.aminmax(source)).tolist()
        else:
            form = form_of(source.value if type(source) is Made else source)
            made = form is None  # (a form: read off its facts, none made)
            values = np.ascontiguousarray(source) if made else form
            if values.dtype.kind not in ("b" if dtype == "bool" else "iu"):
                raise ValueError(f"{held}: an index table of {values.dtype} values")
            low, high = (0, 0) if made else form.bounds()
            if made and values.size:
                low, high = int(values.min()), int(values.max())

        def fits(t) -> bool:
            return np.iinfo(t).min <= low and high <= np.iinfo(t).max

        final = np.dtype(dtype)
        if not final.isnative:  # (torch holds none: refused before anything is kept)
            raise ValueError(f"{held}: {final.str} is not in the native byte order")
        if final.kind != "b" and not fits(final):
            raise ValueError(f"{held}: values in [{low}, {high}] do not fit {final}")
        if tensor:
            return (dtype, tuple(source.shape), low, high, None), source
        if narrow and final == np.int64 and fits32(low, high):
            final = np.dtype("int32")
        if not made:
            content = form.key if share else None
            return (final.name, (form.size,), low, high, content), form
        values, content = values.astype(final, copy=False), None
        if share:

            def line(_):  # (`values` is `source` as `final`, C order)
                a = values.reshape(-1)
                line = _line(a, high - low) if final.kind == "i" else None
                one = None if line is None else pieces(a.size, *line)
                # (one affine piece: its form's key. Else None: no digest, the
                # values compared where they share, `_equal`)
                return None if one is None else one.key

            what = ("table line", final.name)
            content = frozen_fact(memo, what, source, line)
        return (final.name, values.shape, low, high, content), values

    def scratch(
        self,
        owner: str,
        name: str,
        dtype: str,
        shape: tuple,
        reader,
        share: bool = False,
    ):
        """A scratch of the run `reader`, live inside each launch of it alone: what it
        holds at a launch's start is undefined. `share`: it lies in the storage the
        scratches of its dtype share, two runs never running at once (a second one of
        the same reader, or one larger than every one before, in its own)."""
        held, shape = Held(owner, name, "scratch"), tuple(shape)
        pooled = share and dtype in self._pool
        first, users = self._pool[dtype] if pooled else (None, ())
        if first is not None:
            fits = math.prod(shape) <= math.prod(self.owned[first].shape)
            first = first if fits and reader not in users else None
        spec = self._enter(
            held,
            dtype,
            shape,
            Lifetime.LAUNCH,
            Residency.DEVICE,
            (reader,),
            (reader,),
            first,
        )
        if first is not None:
            flat = self._own[first].view(-1)[: math.prod(shape)]
            self._own[held] = flat.view(shape)
            self._pool[dtype] = (first, (*users, reader))
            return self._own[held]
        if share and reader not in users:
            self._pool[dtype] = (held, (reader,))
        return self._make(spec)

    def plan_windows(self, owner: str, declaration, budget, change: str = ""):
        """The windows of `owner`'s run under `budget` bytes (`windows.plan`: refused by
        name where its least does not fit), before any of its buffers is made."""
        if self._sealed:
            raise ValueError(f"{owner}: windows planned after prepare")
        return self.enter_windows(owner, windows_plan(declaration, budget, change))

    def enter_windows(self, owner: str, planned):
        """Windows planned at `owner`'s admission (`windows.plan`, nothing registered
        there), entered at its prepare: `window` then makes their buffers."""
        if self._sealed:
            raise ValueError(f"{owner}: windows planned after prepare")
        self.windowed.append((owner, planned))
        return planned

    def window(
        self,
        owner: str,
        windows,
        name: str,
        readers: tuple,
        writers: tuple,
        like=None,
        capacity=None,
    ):
        """The declared buffer `name` of `windows`, zeroed, at its largest window's
        entries (a carried one: its slots). `like`: another phase's buffer of the same
        declaration, whose storage it shares (`Setup.held`). With `capacity` each
        phase contributes its own required length at every budget."""
        if not any(o == owner and w is windows for o, w in self.windowed):
            what = "windows the registry did not plan for it"
            raise ValueError(f"{owner}.{name}: {what}")
        if not writers:
            raise ValueError(f"{owner}.{name}: no writer")
        declared = windows.declaration.buffers
        if name not in declared:
            raise ValueError(f"{owner}.{name}: not a buffer its windows declare")
        dtype, shape = declared[name].dtype, windows.shape(name)
        if capacity is not None:
            if len(shape) != 1 or capacity < shape[0]:
                raise ValueError(
                    f"{owner}.{name}: capacity {capacity} cannot hold {shape}"
                )
            shape = (capacity,)
        at = (Held(owner, name), dtype, shape, Lifetime.WINDOW, Residency.DEVICE)
        if like is None:
            self.held_windows.append((at[0], windows, name))
            return self._make(self._enter(*at, readers, writers, None))
        first = self.owned[like]
        if (first.dtype, first.shape) != (dtype, tuple(shape)):
            raise ValueError(f"{owner}.{name}: shares {like}, declared otherwise")
        self._enter(*at, readers, writers, like)
        self.held_windows.append((like, windows, name))
        self._own[at[0]] = self._own[like]
        return self._own[like]

    def lines(self) -> list:
        """EXPLAIN's lines of the runs' windows."""
        return [line for owner, w in self.windowed for line in w.lines(owner)]

    def store_lines(self) -> list:
        """EXPLAIN's line of this plan's tables found in the process's store, and its
        line of those that came as forms: how many are held as their facts on the
        host, how many were made on the device, and each the registry made whole on
        the host (`forms`, `whole`). A reader's own expansion is not the registry's,
        and the line says nothing of it."""
        lines = [self.said] * bool(self.taken and self.said)
        if self.forms:
            how = Counter(self.forms.values())
            whole = [f"{h} ({n} times)" for h, n in self.whole.items()]
            said = f"table forms: {how['facts']} held as their facts on the host, "
            said += f"{how['device']} made on the device; made whole on the host by "
            lines.append(said + f"the registry: {', '.join(whole) or 'none'}")
        return lines

    def tensor(self, held: Held, forms: bool = False):
        """The table or the buffer `held`. A host table held as its form: the form
        to a reader that reads forms (`forms`), else a host tensor of its table made
        for that reader alone (`whole`, counted as the registry's), not kept."""
        import torch

        t = self._own[held]
        if forms or form_of(t) is None:
            return t
        self.whole[held] += 1
        return torch.from_numpy(whole(t, self.owned[held].dtype))

    def seal(self) -> None:
        for owner, w in self.windowed:
            missing = [n for n in w.entries if Held(owner, n) not in self.owned]
            if missing:
                raise ValueError(f"{owner}: declared window buffers not made {missing}")
        self._sealed, self._values = True, {}

    def holds(self, tensor) -> bool:
        mine = (*self._held.values(), *self._own.values())
        at = {t.untyped_storage().data_ptr() for t in mine if hasattr(t, "shape")}
        return tensor.untyped_storage().data_ptr() in at


class Launch(Protocol):
    """What a plan-site implementation's `prepare(nodes, *, plan, env, buffers, cache)`
    returns, made once at prepare: `reads`, `writes` the plan buffers it reads and
    writes (checked against the registry at prepare); `capturable`: it reads nothing on
    the host and allocates nothing (False: an eager run), and the site holds at fixed
    addresses what it reads or writes but what it keeps apart or holds (an eager
    run's write copied in, so that it may bind them); `held`, optional (read by `held`:
    none when absent): of its nodes' buffers, those it binds in the registry's shape to
    a tensor it made at prepare, the same every outer (a dict's keys: the fixed buffer
    may adopt that tensor, `mapping`, if dtype, shape, strides and device match, or a
    narrower float dtype where each launch that writes it holds the tensor and each
    that reads it names its dtype, `operands`). `operands`, optional (none when absent):
    of the buffers it reads, those it reads at a narrower float dtype it was built for,
    to that dtype.
    `reads_host`, optional (a launch that does not say does): it reads the device
    inside an outer (EXPLAIN names it a host boundary, else an eager run of the device);
    `workspace`: its bytes beyond the registered buffers. Called
    with the `Buffers` and the evaluators' context, it enqueues its work on the current
    stream. A loop number (`nodes.Loop`) it writes is a 0-d float64 device tensor.
    `private`: of its nodes' buffers, those it passes in its implementation's own state
    or layout rather than as the registry specs them (another shape, or no tensor bound:
    a narrower dtype is the record's accuracy class, read as it is), or reads from its
    implementation's state rather than from the registry's buffer: only a run of its
    own implementation may read what it keeps, or write what it reads there
    (`crossing`). `release()`: it drops what it holds (its prepared state, every tensor
    it captured), the site's release calls it, and the launch is not called after.
    `refreshes` (optional, none where absent): the writers of what its implementation
    makes of input values, each with its `sources` and the `releases` among them,
    called with the sources' values at the start of a solve that loaded one
    (`PlanStages.begin`). A source a writer releases that no launch `reads` is not
    held on the device, and is placed at the one dtype `placed(b)` its writers name
    (optional, a dtype's name such as "float32", None: the registered one,
    `PlanStages.placed`). Writers that all name that one dtype are handed its rows as
    the caller gave them (any admitted dtype, on any device), each casting them where
    it copies them. Otherwise every writer is handed them at the registered dtype.
    A writer `borrows` (optional, none where absent) those of its releases it reads
    where they lie, on the plan's device or the host: a borrowed datum on the plan's
    device that every writer sourcing it borrows stays there (`PlanStages._borrows`),
    the base of any other is handed as host rows. A datum given at a solve is handed
    where the caller gave it. A writer of source rows implements
    span({buffer: (logical offset, rows)}, checks, snapshots), placing just
    those rows. Optional finish_spans(checks) flushes shared blocks before solve.
    Device verdicts join the load's checks (data_rows.resolve). Optional
    rows(buffer) reads a placement in logical order for a row query."""

    reads: frozenset
    writes: frozenset
    private: frozenset
    capturable: bool
    workspace: int

    def __call__(self, bufs: Buffers, env) -> None: ...

    def release(self) -> None: ...


def reads_host(launch) -> bool:
    """Whether `launch` reads the device on the host inside an outer (`Launch`)."""
    return getattr(launch, "reads_host", True)


def held(launch) -> dict:
    """The buffers `launch` binds to tensors it made at prepare (`Launch`), to them."""
    import torch

    named = getattr(launch, "held", ())
    if torch.is_tensor(named):
        raise TypeError("launch.held must name buffers, got a tensor")
    return dict(getattr(named, "mapping", None) or dict.fromkeys(named))


def operands(launch) -> dict:
    """The buffers `launch` reads at a dtype it was built for (`Launch`), to it."""
    return dict(getattr(launch, "operands", None) or {})


def _sides(nodes) -> tuple:
    """(the buffers `nodes` read, those they write)."""
    reads, writes = set(), set()
    for node in nodes:
        r, w = touched(node)
        reads, writes = reads | set(r), writes | set(w)
    return reads, writes


def crossing(kept) -> tuple | None:
    """The first buffer kept apart by one implementation and touched by another's run
    (module docstring). `kept`: [(a run, the buffers it keeps apart)]."""
    sides = [(run, _sides(run.nodes)) for run, _ in kept]
    for (run, (_, writes)), (_, private) in zip(sides, kept, strict=True):
        for b in private:
            for other, (r, w) in sides:
                needs = b in w or (b in r and b in writes)
                foreign = other.implementation.physical != run.implementation.physical
                if needs and foreign:
                    return b, run, other
    return None


__all__ = [
    "ADDS",
    "WRITES",
    "BufferSpec",
    "Buffers",
    "Held",
    "Launch",
    "Lifetime",
    "Residency",
    "crossing",
    "specs",
    "named",
    "touched",
]
