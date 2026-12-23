# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The stored route of the generated classes (`schur.products` "destination", the class
`ragged1`): an eliminated row's cross blocks packed by their width, each block stored
once at its own length (`E`), the pivot's products contracted block by block into the
plan's reduced system, and the block step of the back-substitution.

A row holds the blocks its observations write (`plan.extent.Layout`, the incidence): a
dense star and a sparse track are one layout to it, and the pivot's width is an
argument of every kernel. A block is stored at its field's free columns whatever
columns each factor writes of it (a depth row writes 3 of a pose's 6): a factor's
entries sit at their columns, the others keep the cleared zero.

    ragged_tables(h, opt, device)
                    pack each row's blocks by width, order their products by
                    destination, then expand the folds' addresses
    screen(choices), sized(form, blocks, w, d, n, R)
                    the route's admission as functions of plain facts: why it does
                    not run a plan, [(name, asked, why, change)]
    admit(choices)  the record's refusals at the class's ONE entry (`Setup`),
                    before anything else, whatever node kinds a run holds
    structure(setup, node, lay, d, n, w)
                    an elimination's admission: every refusal, then its run facts
                    (built once, nothing registered). A factor that writes part of a
                    block: its fold kernel's text, refused by name where it does not
                    verify (a record row then gives way to the next proposal)
    eliminate(setup, node)
                    its buffers, registered tables and kernels
    lanes(setup, node, a)
                    the back-substitution's kernels and buffers
    reduce(work, a, fold), assemble(work, node, a), backsub(work, node)
                    the launches

The logical system is symmetric. The dense destination holds both triangles.
For block CSR, the folds and contractions address the plan's lower pattern.

What runs here: fp64, the root solve, packed ragged blocks, the block step. Every other
form, an operation record, a choice of the fold, the products or the
back-substitution that no kernel of the route reads (`READS`) are refused by name, from
the record alone, before any table is built. A number the route reads is admitted by
its domain where the record is made (`choices.Domain`).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from dsolve.compiler.kernel.backend import get_backend
from dsolve.compiler.kernel.ir import VerifyError
from dsolve.compiler.plan.trace import traced
from dsolve.compiler.plan.windows import whole
from dsolve.ir import segments
from dsolve.ir.inputs import run_offsets

from . import applicable as A
from . import destination, local, regular
from . import kernels as K
from .choices import declared, refuse
from .elimination import contract, cross, factor_rows, pivot_kernel
from .steps import backsub as backsub_ir
from .steps import block_step
from .tables import columns, proved, retained_reads

#: the kernels that read or write a table or buffer of the stored route
HOST, FOLD, PIVOT = ("host",), ("linearize",), ("inverse",)
SOLVE, CONTRACT, STEP, LANES = ("cross",), ("contract",), ("block_step",), ("backsub",)
#: the form the route is built for: (a field, its value, what another one would need)
FORM = (
    ("layout", "pos", "a stored row is addressed by its blocks, not by a row layout"),
    ("packed", True, "the stored route keeps each cross block packed at its width"),
    ("ragged", True, "the stored route keeps each row at its own length"),
    ("solve", "sqrt", "the stored route solves by the pivot's root, in place"),
    ("row", "walk", "a packed row's blocks are walked"),
    ("backsub", "block", "the scalar walk over packed rows is not built here"),
    ("pair_address", "offset", "the block pair addresses are not built here"),
    (
        "lower",
        False,
        "the plan's reduced system is a full square, which a brought solve reads "
        "as it is: no solve declares the lower triangle alone",
    ),
)
#: the sections whose choices are the fold's, the products' and the back-substitution's,
#: and those of them a kernel or a table of the route reads
SECTIONS = ("fold", "schur", "backsub", "merit", "storage", "tables")
READS = ("fold.block", "fold.observation_block", "fold.index32", "schur.products")
READS += ("schur.chunk", "schur.pair_order", "backsub.rebase")
READS += ("backsub.fold_constant", "backsub.step_columns")
_ELSEWHERE = "run the elimination on another implementation (Hints.use)"


# Aim for 256 KiB of boolean pair comparisons per batch. One run stays whole.
_PAIR_COMPARISONS = 1 << 18
# Expand repeated pairs in slices of at most 8 MiB per int64 scratch vector.
_SCATTER_ROWS = 1 << 20


def _product_runs(h, block):
    """Consecutive rows with the same ordered blocks share all products.

    For a batch key without maps, set i is row i and each run is one row.
    Only then can adjacent sets stand for adjacent rows and runs.
    Fold positions still come from the individual rows.
    """
    if h.lay.batch.key.maps or not h.n or not (len(h.runs[0]) == h.n == len(block)):
        return h.runs
    changed = (block[1:] != block[:-1]).any(dim=(1, 2))
    start = np.r_[0, torch.where(changed)[0].cpu().numpy() + 1]
    return start, np.diff(np.r_[start, h.n]), h.runs[2][start]


def _pairs(h, runs, heads, starts, widths):
    """One occurrence per run of identical rows. Preserve first encounter order
    of width classes by degree, batch of rows and width code."""
    _, length, per = runs
    radix = h.w + 1
    for count in np.unique(per[per > 0]):
        of_count = np.flatnonzero(per == count)
        batch = max(1, _PAIR_COMPARISONS // int(count) ** 2)
        batch_id = (np.cumsum(length[of_count]) - length[of_count]) // batch
        # Keep rows of one batch together for width class registration.
        cuts = np.searchsorted(batch_id, batch_id[batch::batch])
        for part in np.split(np.arange(len(of_count)), cuts):
            ids = of_count[part]
            head = torch.tensor(ids, device=heads.device)
            pos = heads[head, None] + torch.arange(int(count), device=heads.device)
            s = starts[pos]
            i, a, b = torch.where(s[:, :, None] >= s[:, None, :])
            a, b = pos[i, a], pos[i, b]
            code = widths[a] * radix + widths[b]
            priority = torch.tensor(batch_id[part], device=heads.device)
            # Batch before code preserves the release order of width classes.
            seen = (priority[i] * radix**2 + code).unique().tolist()
            weight = torch.tensor(length[ids], device=heads.device)[i]
            for c in dict.fromkeys(k % radix**2 for k in seen):
                take = torch.where(code == c)[0]
                left, right = a[take], b[take]
                key = starts[left] * h.R + starts[right]
                yield divmod(c, radix), key, weight[take], left, right


def _columns(dest, of, R):
    """Starting columns of the two blocks for each contraction chunk."""
    return torch.stack((dest // R, dest % R), 1)[of]


def _products(h, opt, *, runs, heads, starts, widths, owner, counts, address):
    """Count by destination, then fill each destination's range in encounter
    order. Only the final tables and the destination counts span batches."""
    destinations = {}
    for k, key, weight, _, _ in _pairs(h, runs, heads, starts, widths):
        if k in destinations:
            old, number = destinations[k]
            key, weight = torch.cat((old, key)), torch.cat((number, weight))
        dest, ix = key.unique(return_inverse=True)
        destinations[k] = dest, torch.zeros_like(dest).scatter_add_(0, ix, weight)

    classes = {}
    chunk, block = opt.schur.chunk, opt.fold.block
    for k, (sorted_dest, number) in destinations.items():
        dest = sorted_dest
        total = int(number.sum())
        if total > torch.iinfo(address.dtype).max:
            raise ValueError(f"pair offsets up to {total} do not fit {address.dtype}")
        item = address.new_empty((total, 3))
        order = None
        if opt.schur.pair_order != "column":
            order = number.argsort(descending=True, stable=True)
            number, dest = number[order], dest[order]
        parts = (number + chunk - 1) // chunk
        if address.is_meta:
            n = int(parts.sum())
            at = address.new_empty(n + 1)
            bound = address.new_empty((n + block - 1) // block)
            if opt.solve.destination == "block_csr":
                dest = _columns(dest, torch.repeat_interleave(parts), h.R).to(
                    address.dtype
                )
            else:
                dest = address.new_empty((n, 2))
            classes[k] = at, item, dest, bound
            continue
        # Cursors are indexed by ascending column even in count order.
        cursor = number.cumsum(0) - number
        if order is not None:
            cursor = cursor[order.argsort()]
        destinations[k] = sorted_dest, cursor
        of = torch.repeat_interleave(parts)
        within = (
            torch.arange(len(of), device=heads.device) - (parts.cumsum(0) - parts)[of]
        )
        size = (number[of] - within * chunk).clamp_max(chunk)
        at = torch.nn.functional.pad(size.cumsum(0), (1, 0))
        dest = _columns(dest, of, h.R)
        bound = torch.nn.functional.pad(size, (0, -len(size) % block)).view(-1, block)
        classes[k] = tuple(t.to(address.dtype) for t in (at, item, dest, bound.amax(1)))

    if address.is_meta:
        return classes

    # Enumerate again so only one batch of pair indices lives beside the output.
    for k, key, weight, left, right in _pairs(h, runs, heads, starts, widths):
        dest, cursor = destinations[k]
        item = classes[k][1]
        ix, order = torch.searchsorted(dest, key).sort(stable=True)
        end = weight[order].cumsum(0)
        targets, inverse = ix.unique_consecutive(return_inverse=True)
        number = torch.zeros_like(targets).scatter_add_(0, inverse, weight[order])
        # Translate a batch-local prefix into a position in its destination.
        base = cursor[targets] - (number.cumsum(0) - number)
        cursor[targets] += number
        total = int(end[-1])
        for i in range(0, total, _SCATTER_ROWS):
            row = torch.arange(i, min(i + _SCATTER_ROWS, total), device=heads.device)
            at = torch.searchsorted(end, row, right=True)
            part = order[at]
            lane = owner[left[part]]
            delta = weight[part] - (end[at] - row)
            step = counts[lane] * delta
            out = base[inverse[at]] + row
            item[out, 0] = (lane + delta).to(item.dtype)
            item[out, 1] = address[left[part] + step]
            item[out, 2] = address[right[part] + step]
    return classes


def ragged_tables(h, opt, device):
    """Pack live blocks once. Both the products and folds index the same
    addresses. Only row pointers and limits retain the padded stride.
    On meta, count runs by destination for exact shapes. Only the sparse
    pattern check needs destination values."""
    dry = torch.device(device).type == "meta"
    work = "cpu" if dry else device
    dtype = torch.int32 if opt.form.index == "i32" else torch.int64

    def tensor(x):
        return torch.tensor(x, device=work, dtype=torch.long)

    def empty(*shape):
        return torch.empty(shape, device=device, dtype=dtype)

    block = tensor(h.lay.block)
    product_runs = _product_runs(h, block)
    start, length, per = product_runs
    # Sizing only visits the head of each run. The launch packs every row.
    repeats = tensor(length)
    if dry:
        counts, sets = tensor(per), tensor(segments.at(h.lay.set, start))
    else:
        counts = torch.repeat_interleave(tensor(per), repeats, output_size=h.n)
        sets = tensor(h.lay.set)
    ptr = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
    owner = torch.repeat_interleave(counts)
    local = torch.arange(len(owner), device=work) - ptr[owner]
    field, row = block[sets[owner], local].T
    widths = tensor([len(h.spans[f][1]) for f in h.lay.fields])[field]
    starts = tensor([h.spans[f][0] for f in h.lay.fields])[field] + row * widths
    del local, field, row, block, sets
    address = empty(len(owner))
    count, packed = 0, []
    for width in widths.unique().tolist():
        ids = torch.where(widths == width)[0]
        if dry:
            slots = empty(int(repeats[owner[ids]].sum()), 2)
        else:
            slots = torch.stack((ids, starts[ids]), 1).to(dtype)
            address[ids] = count + torch.arange(
                len(ids), device=device, dtype=dtype
            ) * (h.d * width)
        packed.append((width, count, slots))
        count += len(slots) * h.d * width
    heads = ptr[:-1] if dry else ptr[tensor(start)]
    classes = _products(
        h,
        opt,
        runs=product_runs,
        heads=heads,
        starts=starts,
        widths=widths,
        owner=owner,
        counts=counts,
        address=address,
    )
    if dry:
        owner = empty(sum(len(slots) for _, _, slots in packed))
        owners = empty(h.n)
        limits = empty((h.n + opt.fold.block - 1) // opt.fold.block)
        rowptr = empty(h.n + 1)
    else:
        owners = counts.argsort(stable=True, descending=True).to(dtype)
        limits = (counts[owners[:: opt.fold.block]] * h.w).to(dtype)
        rowptr = (ptr * h.w).to(dtype)
    result = SimpleNamespace(
        count=count,
        packed=packed,
        owner=owner.to(dtype),
        owners=owners,
        limits=limits,
        ptr=rowptr,
        classes=classes,
        folds=[],
    )
    del owner, counts, widths

    def expand(values):
        if segments.form_of(values) is None:
            return torch.tensor(values, device=device, dtype=dtype)
        return values.fill(torch, torch.empty(values.size, device=device, dtype=dtype))

    for x in h.folds:
        via, n = x["via"], x["n"]
        size = (n, sum(len(cs) for _, cs in x["place"]))
        if dry:
            result.folds.append(
                dict(x, lane=empty(n), place=empty(*size), col=empty(*size))
            )
            continue
        checked = h.lay.checked_inputs
        path = checked.lazy(via, forms=h.compact, ordered=h.compact)
        lane = expand(regular.held(path))
        if h.compact:
            if via.maps:
                joined = checked.join_runs(via.start)
                offsets, _ = run_offsets(joined)
                fan_in = joined[3]
            else:
                offsets, fan_in = h.runs[0], np.ones_like(h.runs[0])
            # Each row repeats its run's row of regular.Places.
            base = np.arange(len(offsets)) * fan_in.max(initial=0)
            member = expand(
                segments.Segments(
                    np.r_[offsets, n], base, W=fan_in, C=np.ones_like(fan_in)
                )
            )
        place, col = (lane.new_empty(size) for _ in range(2))
        j = 0
        for slot, cs in x["place"]:
            at = h.places[slot]
            pos = tensor(at.at.ravel())[member] if h.compact else tensor(at)
            ids = ptr[lane] + pos
            offset = tensor(cs).to(dtype)
            for dest, values in ((col, starts), (place, address)):
                torch.add(
                    values[ids, None].to(dtype), offset, out=dest[:, j : j + len(cs)]
                )
            j += len(cs)
        result.folds.append(dict(x, lane=lane, place=place, col=col))
    return result


def _compact(lay, folds):
    """First reason a fold needs explicit positions, or None for run places."""
    key = lay.batch.key
    if not regular.declared(key):
        return "the batch key is not declared sorted"
    for x in folds:
        via = x["via"]
        reads = (slot.at for slot, _ in x["place"])
        why = retained_reads(key, via, reads, join=bool(via.maps))
        if not why and via.maps and lay.checked_inputs.join_runs(via.start) is None:
            why = "the join has no compact runs"
        if why:
            return f"{x['f'].label}: {why}"


def screen(choices) -> list:
    """Why the stored route does not run a plan, from its record alone: [(name, asked,
    why, change)], empty where it runs. A factor may write some of a block's columns:
    the block is stored whole, at its field's free columns, and the entries no factor
    writes are the cleared zero (`structure`)."""
    form, out = choices.form, []
    for name, built, why in FORM:
        if getattr(form, name) != built:
            change = f"set it to {built!r}"
            out.append((f"form.{name}", getattr(form, name), why, change))
    if choices.operations:
        why = "the stored route is built in fp64 alone"
        out.append(("operations", "an operation record", why, "drop it"))
    if choices.solve.destination not in ("dense", "block_csr"):
        why = "the stored route contracts into the plan's dense square"
        out.append(("solve.destination", choices.solve.destination, why, "dense"))
    for name, general, *_ in declared():
        mine = name.partition(".")[0] in SECTIONS and name not in READS
        if mine and choices.get(name) != general:
            why = "no kernel or table of the stored route reads it"
            out.append((name, choices.get(name), why, "leave it at its general value"))
    return out


def sized(form, blocks, w, d, n, R) -> list:
    """Why the stored route does not run a plan of these sizes (`blocks`: the cross
    blocks of every row): its tables address a block's columns and entries in 32 bits
    whatever `Form.index` is, and under "i32" so do its kernels the reduced system and
    the pivot rows."""
    out = []
    why = A.below31("the packed cross blocks", blocks * w * d)
    if why:
        why += ", and the route's tables hold their addresses in 32 bits"
        out.append(("schur.products", "destination", why, _ELSEWHERE))
    for what, entries in (
        ("the reduced system", R * R),
        ("the pivot rows", n * d * (d + 2)),
    ):
        why = A.below31(what, entries) if form.index == "i32" else None
        if why:
            out.append(("form.index", "i32", why, "set it to i64"))
    return out


def admit(choices) -> None:
    """`screen` of the record alone, on the stored route's record."""
    if choices.schur.products == "destination":
        _refuse(screen(choices))


def _refuse(said) -> None:
    for name, asked, why, change in said[:1]:
        refuse(name, asked, why, change)


def structure(setup, node, lay, d, n, w):
    """An elimination's admission on the stored route: the refusals of its record, then
    of its sizes, then its run facts, each built once
    from the layout's blocks and the checked rows. Nothing is registered or compiled.
    -> what `eliminate` makes it from."""
    env, opt = setup.env, setup.choices
    checked, port = env.checked_inputs, setup.asm[node.pivots].system.port
    spans, batch = env.spans(port), setup.products[node.pivots].out[0].port.batch
    # (a class is a statement about the plan, as on the class rows' route)
    shape = opt.launch.shape
    outside = shape and A.shape_class(shape, "destination", d, opt.form, 0, ())
    if outside:
        why = f"does not apply: {outside}"
        refuse("launch.shape", shape, why, "name the plan's class")
    if setup.budget is not None:  # (a window is a range of a class's rows)
        why = "no window of the stored rows is built, under "
        why += f"Storage.workspace_bytes={setup.budget}"
        refuse("schur.products", "destination", why, "drop the budget")
    reads = [
        (k, f, traced(f), () if direct is None else direct.port.cols)
        for k, (f, direct) in enumerate(zip(node.factors, node.direct, strict=True))
    ]
    _refuse(screen(opt))
    start, keys, length = checked.runs(batch.key)
    per = (lay.block[:, :, 0] >= 0).sum(1)[keys]
    _refuse(sized(opt.form, int(per @ length), w, d, n, spans[None]))
    slots, writers, folds = {(s.at, s.via): s for s in batch.slots}, [], []
    whole = True  # (every factor writes every free column of each block it writes)
    for k, f, t, cols in reads:
        mine = next(i for i, x in enumerate(t.ins) if x.at.field is node.eliminate)
        via = t.ins[mine].at.path
        place = []
        widths = {i: len(spans[t.ins[i].at.field][1]) for i, _ in cols}
        whole &= all(len(cs) == widths[i] for i, cs in cols)
        for i, cs in cols:
            slot = slots[t.ins[i].at, via]
            place.append((slot, [slot.comps.index(c) for c in cs]))
            writers.append(((k, i), slot))
        fixed = (
            None
            if node.fixed[k] is None
            else tuple(g.buffer.block[0] for g in node.fixed[k])
        )
        folds.append(
            dict(
                f=f,
                cols=cols,
                widths=widths,
                mine=mine,
                fixed=fixed,
                k=k,
                n=env.size(f.space),
                via=via,
                place=place,
                storage=dict.fromkeys(("Own", "E", "Direct"), opt.partial_dtype),
                # (the cost write `launch.fold` keeps: no fold card on this route)
                keep_cost=opt.fold.keep_cost,
            )
        )
    why = _compact(lay, folds)
    compact = why is None
    if why:
        setup.buffers.settled.append((setup.owner, f"explicit fold positions: {why}"))
    if compact:
        from .setup import run_places

        places = {s: regular.Places(run_places(lay, s, s.via)) for s in batch.slots}
        stores = [(name, places[s]) for name, s in writers]
    else:
        places = {s: lay.place(s) for s in batch.slots}
        stores = [
            (name, checked.resolve(s.via) * lay.block.shape[1] + places[s])
            for name, s in writers
        ]
    owned = proved(stores) if opt.form.own == "proved" else set()
    for x in () if whole else folds:  # (its fold's kernel text, as `eliminate`'s)
        try:
            args, opts = fold_args(setup, node, x, owned)
            get_backend("triton").source(K.observation(*args, **opts))
        except VerifyError as e:
            why = f"{x['f'].label} writes part of a packed block and its fold kernel "
            why += f"does not verify ({e})"
            refuse("schur.products", "destination", why, _ELSEWHERE)
    return SimpleNamespace(
        at=setup.at,
        d=d,
        n=n,
        w=w,
        R=spans[None],
        port=port,
        lay=lay,
        spans=spans,
        runs=(start, length, per),
        places=places,
        compact=compact,
        folds=folds,
        owned=owned,
        # (E is not cleared where each entry has one store: a block a factor writes
        # in part keeps the cleared zero in the columns it does not write)
        plain=bool(writers) and len(owned) == len(writers) and whole,
    )


def fold_args(setup, node, x, owned):
    """Factor `x`'s fold kernel (`K.observation`), as `eliminate` compiles it."""
    at = dict(fixed_widths=x["fixed"], widths=x["widths"])
    opts = setup.fold_options(node, x, owned)
    return (x["f"], x["cols"], x["mine"]), at | opts


def eliminate(setup, node):
    """An elimination's buffers, tables and kernels on the stored route, from its
    admitted run facts (`structure`): each table registered once."""
    env, opt, h = setup.env, setup.choices, setup.admitted[node]
    d, n, R, back = h.d, h.n, h.R, opt.backsub
    index = "int32" if opt.form.index == "i32" else "int64"
    asm, specs = setup.asm[node.pivots], setup.buffers.specs
    lower = specs[asm.system].pattern
    shape = (R, R) if lower is None else (lower.nnz,)
    tables = ragged_tables(h, opt, setup.buffers.device)
    setup.at = h.at

    def table(name, values, readers):
        return setup.table(name, values, readers, index)

    a = dict(
        d=d,
        n=n,
        w=h.w,
        W=h.w,
        width=h.w,
        R=R,
        windows=whole(n),  # (one: the linearization's fold runs a window)
        field=node.eliminate,
        reductions=(),  # (the composed cover alone carries range reductions)
        product=setup.products[node.pivots],
        inv=None,
        raw=None,
        diag=None,
        own=setup.own("Own", (n, d, d + 1), PIVOT + LANES, FOLD),
        P=setup.own("P", (n, d, d + 2), SOLVE + CONTRACT + LANES, PIVOT),
        ok=setup.own("ok", (n,), HOST, PIVOT),
        mu=setup.own("mu", (1,), PIVOT, HOST),
        F=setup.own("F", (n, factor_rows(d)), SOLVE + CONTRACT + LANES, PIVOT),
        E=setup.own("E", (tables.count,), SOLVE + CONTRACT + STEP, FOLD + SOLVE),
        # (the first elimination's is the plan's system, a later one's its own, added
        # into it at the assembly: each run clears its own, `launch.linearize`. Of an
        # assembly another implementation runs, every one a part, `Setup.part`)
        S=setup.own("S", shape, HOST, FOLD + CONTRACT, holds=asm.system)
        if setup.assembled(asm)[0] is node.pivots and setup.assembles(asm)
        else setup.own("S", shape, HOST, FOLD + CONTRACT),
        G=setup.own(
            "G", (R,), HOST, FOLD + CONTRACT, life=specs[asm.gradient].lifetime
        ),
        # (the diagonal and the gradient before the pivot's products, the plan's)
        before=(
            setup.own("Diagonal", (R,), HOST, HOST, life=specs[asm.diagonal].lifetime),
            setup.own("Raw", (R,), HOST, HOST, life=specs[asm.raw].lifetime),
        ),
        # (a block's product with the step, by the block)
        steps=setup.own("EDX", (len(tables.owner), d), LANES, STEP),
        rowptr=table("rowptr", tables.ptr, LANES),
        owners=table("owners", tables.owners, LANES),
        limits=table("limits", tables.limits, LANES),
        packed=[],
        classes=[],
        factors=[],
    )
    a["clear"] = ["own"] + ([] if h.plain else ["E"]) + ["S", "G"]
    if lower is not None:
        a["diagonal_at"] = table("diagonal", lower.rowptr[1:] - 1, HOST)
    for width, first, slots in tables.packed:
        setup.at = h.at + f"w{width}."
        ids = slots[:, 0].clone()
        cols = slots[:, 1].clone() if back.step_columns else None
        slots[:, 0] = tables.owner[ids]  # (a block's pivot row)
        a["packed"].append(
            SimpleNamespace(
                width=width,
                first=first,
                n=len(slots),
                slots=table(
                    "slots", slots, SOLVE + (() if back.step_columns else STEP)
                ),
                ids=table("ids", ids, STEP),
                cols=table("cols", cols, STEP) if back.step_columns else None,
            )
        )
    for (wr, wc), (ptr, item, dest, bound) in tables.classes.items():
        setup.at = h.at + f"{wr}x{wc}."
        fn = setup.built("contract", contract, d, wr, wc, opt.form, lower is not None)
        sparse = {}
        if lower is not None:
            dest_host = dest.cpu().numpy()
            pair_columns = np.concatenate(
                (dest_host[:, :1] + np.arange(wr), dest_host[:, 1:] + np.arange(wc)),
                axis=1,
            )
            sparse = destination.arguments(
                lambda k, v: setup.table(k, v, CONTRACT),
                destination.block_table(lower, pair_columns),
            )
        a["classes"].append(
            dict(
                fn=fn,
                blocks=len(dest),
                ptr=table("ptr", ptr, CONTRACT),
                item=table("item", item, CONTRACT),
                dest=table("dest", dest, CONTRACT),
                bound=table("bound", bound, CONTRACT),
                destination=sparse,
            )
        )
    a["cost"], at = setup.own("cost", (sum(x["n"] for x in h.folds),), HOST, FOLD), 0
    for x in tables.folds:
        setup.at = h.at + f"{x['k']}."
        f, cols = x["f"], x["cols"]
        x = dict(
            x,
            shared={},
            scope={},
            cost=a["cost"][at : at + x["n"]],
            lane=table("lane", x["lane"], FOLD),
            place=table("place", x["place"], FOLD),
            col=table("col", x["col"], FOLD) if cols else None,
        )
        if lower is not None and cols:
            # Reuse the live fold's columns. Only sizing has to derive them
            # from the reads because its fold table has no values.
            fold_columns = (
                columns(env, node.direct[x["k"]].port, h.port)
                if x["col"].is_meta
                else x["col"].cpu().numpy()
            )
            x["destination"] = destination.arguments(
                lambda k, v: setup.table(k, v, FOLD),
                destination.block_table(lower, fold_columns),
            )
        args, opts = fold_args(setup, node, x, h.owned)
        x["fns"] = [setup.built("linearize", K.observation, *args, factor=f, **opts)]
        setup.narrow(node, x["k"], x["fns"])
        a["factors"].append(x)
        at += x["n"]
    setup.at = h.at
    a["inverse"] = setup.built(
        "inverse",
        pivot_kernel,
        d,
        env.solver,
        node.eliminate in env.damped,
        opt.form,
        False,
        opt.operation("pivot"),
        normpad=0,
        storage=opt.partial_dtype,
        arithmetic=opt.pivot_dtype,
        raw=bool(node.stages),
        scale_type=f"f{8 * a['own'].element_size()}",
    )
    a["cross"] = setup.built("cross", cross, d, opt.form, storage=opt.partial_dtype)
    if node.stages:  # (a row-form stage's buffers)
        local.make(setup, node, a)
    setup.data[node.pivots] = a
    return a


def lanes(setup, node, a):
    """The back-substitution dl = -P^-1 (q + E dx) of the stored rows: a block step a
    width (a packed block's product with the step, stored), then a row's fold of its
    blocks' products: (the steps' kernels, the rows' kernel, the model's shares, the
    solved flag)."""
    opt, d = setup.choices, a["d"]
    back = opt.backsub
    steps = [
        setup.built(
            "block_step",
            block_step,
            d,
            p.width,
            opt.form,
            back.rebase,
            back.step_columns,
        )
        for p in a["packed"]
    ]
    fn = setup.built(
        "backsub",
        backsub_ir,
        d,
        opt.form,
        opt.operation("backsub"),
        storage=opt.partial_dtype,
        arithmetic=opt.backsub_dtype,
        fold_constant=back.fold_constant,
    )
    model = setup.own("Model", (a["n"],), HOST, LANES)
    return (
        steps,
        fn,
        model,
        setup.own("Solved", (1,), LANES, HOST),
    )


def reduce(work, a, fold):
    """The class's fold and pivots (`fold`, `launch.linearize`'s), then the stored
    route's own: the diagonal and the gradient before the pivot's products kept, each
    width's blocks solved by their pivot's root, each class of block pairs contracted
    into the reduced system."""
    B = work.setup.choices.fold.block
    diagonal, raw = a["before"]

    def run(bufs, env):
        fold(bufs, env)
        diagonal.copy_(
            a["S"].diagonal() if "diagonal_at" not in a else a["S"][a["diagonal_at"]]
        )  # (clamped by the assembly)
        raw.copy_(a["G"])
        if "lift" in a:  # (a stage's: what its passes took, `local`)
            diagonal.add_(a["lift"][:, 0])
            raw.add_(a["lift"][:, 1])
        for p in a["packed"]:
            args = dict(E=a["E"], F=a["F"], G=a["G"])
            args |= dict(Slots=p.slots, Base=p.first, N=p.n, W=p.width, B=B)
            work.kernel(a["cross"], ((p.n + B - 1) // B,), **args)
        for c in a["classes"]:
            args = dict(E=a["E"], S=a["S"], F=a["F"], Grad=a["G"])
            args |= dict(Ptr=c["ptr"], Bound=c["bound"], Item=c["item"], Dest=c["dest"])
            args |= dict(R=a["R"], G=c["blocks"], B=B)
            args |= c["destination"]
            work.kernel(c["fn"], ((c["blocks"] + B - 1) // B,), **args)

    return run


def assemble(work, node, a):
    """The reduced system, its gradient, and the two taken before the pivot's products,
    bound as the linearization's launch left them. The diagonal is clamped here, after
    the direct blocks other runs wrote are added to it (`launch.assemble`, which keeps
    the elimination's own apart: they are folded into the system)."""
    binds = dict(zip((node.diagonal, node.raw), a["before"], strict=True))
    binds |= {node.system: a["S"], node.gradient: a["G"]}
    for b, t in binds.items():
        work.bound(b, t)

    def run(bufs, env):
        a["before"][0].clamp_min_(0.0)
        for b, t in binds.items():
            bufs[b] = t

    return run


def backsub(work, node):
    setup = work.setup
    a, B = setup.data[node.pivots], setup.choices.fold.block
    steps, fn, model, solved = setup.made[node]
    spec = setup.buffers.specs[node.out]
    dl = setup.own("DL", spec.shape, HOST, LANES, life=spec.lifetime)
    work.keeps(node.rows, node.pivots)  # (read as the class's elimination holds them)
    work.bound(node.out, dl)

    def run(bufs, env):
        solved.fill_(bufs[node.solved])
        step = bufs[node.step]
        for p, block in zip(a["packed"], steps, strict=True):
            args = dict(E=a["E"], DX=step, Out=a["steps"], Ids=p.ids, Base=p.first)
            args |= dict(Slots=p.slots if p.cols is None else p.cols, N=p.n, B=B)
            work.kernel(block, ((p.n + B - 1) // B,), **args)
        args = dict(E=a["steps"], F=a["F"], P=a["P"], Ptr=a["rowptr"], BW=a["w"], B=B)
        args |= dict(Owners=a["owners"], Bound=a["limits"], N=a["n"], Solved=solved)
        work.kernel(fn, ((a["n"] + B - 1) // B,), DL=dl, Model=model, **args)
        bufs[node.out] = dl
        bufs[node.decrease] += 0.5 * bufs.number(model.sum())  # (as `launch.backsub`)

    return run


__all__ = ["READS", "assemble", "backsub", "eliminate", "lanes"]
__all__ += ["ragged_tables", "reduce", "screen", "sized", "structure"]
