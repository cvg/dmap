# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Read-only input placement from address closure and compiled resource evidence."""

from __future__ import annotations

from dataclasses import fields, replace

from ..expr import toposort
from dsolve.compiler.kernel import ir as K


def definitions(block):
    return {
        item.name: item.value
        for e in (*block.pre, *block.body)
        if isinstance(e, K.Layout)
        for item in K._items(e.item)
        if isinstance(item, K.Def)
    }


def closure(value, defs, terminals, active=frozenset()):
    """Expand layout aliases without crossing a cycle or a named scope boundary."""
    value = K.lift(value)
    if value.op == "var":
        n = value.attrs
        if n in terminals or n not in defs or n in active:
            return value
        return closure(defs[n], defs, terminals, active | {n})
    return K.mk(
        value.op,
        tuple(closure(a, defs, terminals, active) for a in value.args),
        value.attrs,
    )


def owner_loads(ir, writes):
    """Lane inputs after the view loop, addressed by its owner row and at most
    one read-only index load, masked by the owner mask. Rebind their addresses
    to the prologue's names so materialize can put them in the hoist block.
    """
    params = {n for n, _, _ in ir.vocab}
    terminals = params | {"owner_row", "owner_m"}
    defs, out, after = {}, [], False
    for block in ir.blocks:
        if block.kind == "loop":
            after = True
            continue
        defs.update(definitions(block))
        if not after or block.kind != "section":
            continue
        roots = [v for e in K.walk([block]) for v in e.vals()]
        for n in toposort(roots):
            if n.op != "in" or n.level != frozenset({"lane"}):
                continue
            b = ir.binds[n.attrs]
            if b.kind != "load" or b.mask is None:
                continue
            addr = closure(b.addr, defs, terminals)
            mask = closure(K.sym(b.mask), defs, terminals)
            chain = [v for v in toposort([addr]) if v.op == "load"]
            reads = {
                K.pointer_base(a, ir.types) for a in [addr, *(v.args[0] for v in chain)]
            }
            if (
                mask is not K.sym("owner_m")
                or not K.tnames(addr) <= terminals
                or "owner_row" not in K.tnames(addr)
                or len(chain) > 1
                or None in reads
                or reads & writes
                or any(not v.attrs[0] or v.args[1] is not mask for v in chain)
            ):
                continue
            ir.binds[n.attrs] = replace(b, addr=addr, mask="owner_m", late=False)
            out.append(n)
    return out


def substitute(v, replacements):
    if v in replacements:
        return replacements[v]
    args = tuple(substitute(a, replacements) for a in v.args)
    return v if args == v.args else K.mk(v.op, args, v.attrs)


def guarded(v, guard):
    """Guard every read, retaining each index load's original inactive value."""
    args = tuple(guarded(a, guard) for a in v.args)
    if v.op == "load":
        mask = guard & args[1] if v.attrs[0] else guard
        return K.load(args[0], mask, args[-1] if v.attrs[1] else 0)
    return K.mk(v.op, args, v.attrs)


def range_end(ir):
    """Reuse a scalar read-only range end in the loop and its final predicates."""
    from dsolve.compiler.kernel.passes import access, effects

    nests = [b for b in ir.blocks if b.placement and "rend" in b.placement.loads]
    if not nests:
        return ir
    ir.types = K.infer_types(ir)
    memory = access(ir)
    params = {n for n, _, _ in ir.vocab}
    changed = set().union(*(e.rw(ir)[1] for e in effects(ir.blocks)))
    for slot, nest in enumerate(nests):
        h = nest.header
        if nest.kind != "nest" or not isinstance(h, K.Loop) or h.static:
            continue
        stop = h.n
        if (
            memory.opaque
            or stop.op != "load"
            or stop.attrs[0]
            or not K.tnames(stop) <= params - changed
            or K.ARANGE in K.atoms(stop)
            or any(v.op == "load" for v in toposort([stop.args[0]]))
            or K.pointer_base(stop.args[0], ir.types)
            not in memory.reads - memory.writes
        ):
            continue
        name = f"_range_end{slot}"
        replacements = {stop: K.sym(name)}

        def rewritten(item):
            if isinstance(item, K.Val):
                return substitute(item, replacements)
            if isinstance(item, tuple):
                return tuple(rewritten(x) for x in item)
            if isinstance(item, (*K.STATEMENTS, K.Loop, K.If)):
                return replace(
                    item,
                    **{f.name: rewritten(getattr(item, f.name)) for f in fields(item)},
                )
            return item

        for e in effects(ir.blocks):
            for f in fields(e):
                value = getattr(e, f.name)
                if isinstance(value, K.Val) or f.name in ("item", "header"):
                    setattr(e, f.name, rewritten(value))
        ir.blocks[0].body.insert(0, K.Layout(K.Def(name, stop)))
    return ir


def tile_prefetch(ir):
    """Carry read-only, scalar tile-entry loads one iteration ahead, masked at
    both ends of the declared range. Lane-varying addresses never qualify.
    """
    from dsolve.compiler.kernel.passes import access

    if not any(b.placement and "tile" in b.placement.loads for b in ir.blocks):
        return ir
    ir.types = K.infer_types(ir)
    memory = access(ir)
    if memory.opaque:
        return ir
    params = {n for n, _, _ in ir.vocab}
    for nest in ir.blocks:
        if (
            nest.kind != "nest"
            or not nest.placement
            or "tile" not in nest.placement.loads
        ):
            continue
        h, prologue = nest.header, nest.body[0]
        if not isinstance(h, K.Loop) or h.step is not None or h.static:
            continue
        values = toposort(list(definitions(prologue).values()))
        loads = [
            v
            for v in values
            if v.op == "load"
            and not v.attrs[0]
            and h.var in K.tnames(v.args[0])
            and K.ARANGE not in K.atoms(v.args[0])
            and not any(a.op == "load" for a in toposort([v.args[0]]))
            and K.tnames(v.args[0]) <= params | {h.var}
            and K.pointer_base(v.args[0], ir.types) in memory.reads - memory.writes
        ]
        if not loads:
            continue
        start, stop, index = K.syms("_tile_start _tile_stop " + h.var)
        init = [K.Def("_tile_start", h.lo), K.Def("_tile_stop", h.n)]
        repl = {v: K.sym(f"_tile_prefetch{i}") for i, v in enumerate(loads)}
        for e in prologue.body:
            if isinstance(e, K.Layout):

                def changed(item):
                    return (
                        replace(item, value=substitute(item.value, repl))
                        if isinstance(item, K.Def)
                        else item
                    )

                e.item = (
                    tuple(changed(x) for x in e.item)
                    if isinstance(e.item, tuple)
                    else changed(e.item)
                )
        for v, carried in repl.items():
            first = substitute(v.args[0], {index: start})
            following = substitute(v.args[0], {index: index + 1})
            init.append(K.Def(carried.attrs, K.load(first, start < stop, 0)))
            prologue.body.append(
                K.Layout(K.Def(carried.attrs, K.load(following, index + 1 < stop, 0)))
            )
        ir.blocks[0].body.extend(K.Layout(d) for d in init)
        nest.header = replace(h, lo=start, n=stop)
    return ir


def value_prefetch(ir):
    """Carry direct owner-row hoist inputs; issue the next tile after the view
    loop. Keep each current value at its old load site, before any carried update.
    """
    from dsolve.compiler.kernel.passes import access

    if not any(b.placement and "value" in b.placement.loads for b in ir.blocks):
        return ir
    ir.types = K.infer_types(ir)
    memory = access(ir)
    if memory.opaque:
        return ir
    params = {n for n, _, _ in ir.vocab}
    for nest in ir.blocks:
        p = nest.placement
        if nest.kind != "nest" or not p or "value" not in p.loads:
            continue
        prologue = nest.body[0]
        defs = definitions(prologue)
        carried = {n for n in defs if n.startswith("_tile_prefetch")}
        if not carried:
            continue
        # Before the loop these names hold its first entry; after its prologue,
        # they hold the following entry. Do not expand those loop-carried names.
        terminals = params | carried | {"l"}
        row = closure(K.sym("owner_row"), defs, terminals)
        mask = closure(K.sym("owner_m"), defs, terminals)
        if not K.tnames(row) <= terminals or not K.tnames(mask) <= terminals:
            continue
        hoist = next((b for b in nest.body if b.kind == "hoist"), None)
        if hoist is None:
            continue
        initial, following = [], []
        for n in toposort(hoist.roots):
            if n.op != "in":
                continue
            b = ir.binds[n.attrs]
            if b.kind != "load" or b.mask != "owner_m":
                continue
            addr = closure(b.addr, defs, params | {"owner_row"})
            if not K.tnames(addr) <= params | {"owner_row"}:
                continue
            if any(v.op == "load" for v in toposort([addr])):
                continue
            addr = substitute(addr, {K.sym("owner_row"): row})
            loads = [
                addr,
                *(v.args[0] for v in toposort([row, mask]) if v.op == "load"),
            ]
            reads = {K.pointer_base(a, ir.types) for a in loads}
            if None in reads or reads & memory.writes:
                continue
            v = K.load(addr, mask, b.other)
            if b.load_dtype:
                v = v.to(b.load_dtype)
            name = f"_value_prefetch{len(initial)}"
            ir.binds[n.attrs] = replace(b, addr=addr, prefetch=name)
            first = substitute(v, {K.sym("l"): K.arange(0, K.sym(p.points))})
            first = guarded(first, K.sym("_tile_start") < K.sym("_tile_stop"))
            next_live = K.sym(nest.header.var) + 1 < nest.header.n
            initial.append(K.Layout(K.Def(name, first)))
            following.append(K.Layout(K.Def(name, guarded(v, next_live))))
        if initial:
            ir.blocks[0].body.extend(initial)
            last = max(i for i, b in enumerate(nest.body) if b.kind == "loop")
            nest.body.insert(
                last + 1, K.Block("section", name="next tile inputs", body=following)
            )
    return ir


def range_loads(ir):
    """Read-only unmasked hoist inputs invariant over a whole point range.
    Empty ranges mask both the value and every index load in its address.
    """
    from dsolve.compiler.kernel.passes import access

    if not any(b.placement and "range" in b.placement.loads for b in ir.blocks):
        return ir
    ir.types = K.infer_types(ir)
    memory = access(ir)
    if memory.opaque:
        return ir
    params = {n for n, _, _ in ir.vocab}
    for nest in list(ir.blocks):
        p = nest.placement
        if nest.kind != "nest" or not p or "range" not in p.loads:
            continue
        defs, moved = definitions(nest.body[0]), []
        hoist = next((b for b in nest.body if b.kind == "hoist"), None)
        if hoist is None:
            continue
        for n in toposort(hoist.roots):
            if n.op != "in":
                continue
            b = ir.binds[n.attrs]
            if b.kind != "load" or b.mask is not None:
                continue
            addr = closure(b.addr, defs, params)
            chain = [v for v in toposort([addr]) if v.op == "load"]
            reads = {
                K.pointer_base(a, ir.types) for a in [addr, *(v.args[0] for v in chain)]
            }
            if not K.tnames(addr) <= params or None in reads or reads & memory.writes:
                continue

            ir.binds[n.attrs] = replace(
                b, addr=guarded(addr, K.sym("_range_live")), guard="_range_live"
            )
            moved.append(n)
        if moved:
            live = K.Layout(
                K.Def("_range_live", K.lift(nest.header.lo) < nest.header.n)
            )
            block = K.Block("hoist", name="range invariant inputs", roots=moved)
            # materialize owns a hoist's body; the predicate belongs to the prologue.
            ir.blocks[0].body.append(live)
            ir.blocks.insert(ir.blocks.index(nest), block)
    return ir


def view_tables(ir):
    """Stage view-only read-only inputs whose every consumer casts to FP32.
    The owner must resolve to a definition outside the range, not a tile load.
    """
    from dsolve.compiler.kernel.passes import access, effects

    if not any(b.placement and "view" in b.placement.loads for b in ir.blocks):
        return ir
    ir.types = K.infer_types(ir)
    memory = access(ir)
    if memory.opaque:
        return ir
    params = {n for n, _, _ in ir.vocab}
    outer = definitions(ir.blocks[0])
    roots = [v for e in effects(ir.blocks) for v in e.vals()]
    users = toposort(roots)
    for nest in ir.blocks:
        p = nest.placement
        if nest.kind != "nest" or not p or "view" not in p.loads or not p.extent:
            continue
        loops = [b for b in nest.body if b.kind == "loop"]
        if (
            len(loops) != 1
            or loops[0].header.var != "view"
            or loops[0].header.lo not in (None, K.const(0))
            or loops[0].header.step is not None
            or loops[0].header.n is not K.const(p.extent)
        ):
            continue
        defs = definitions(nest.body[0])
        owner = closure(K.sym("owner_cls"), defs, params | set(outer))
        if owner.op != "var" or owner.attrs not in outer:
            continue
        if any(owner.attrs in e.rw(ir)[1] for e in effects(nest.body)):
            continue
        terminals = params | {owner.attrs, "view"}
        nodes = toposort([v for e in effects(nest.body) for v in e.vals()])
        staged = []
        for block in nest.body:
            if block.kind != "loop":
                continue
            local = defs | definitions(block)
            for n in nodes:
                if n.op != "in" or n.level != frozenset({"view"}):
                    continue
                b = ir.binds[n.attrs]
                consumers = [v for v in users if any(a is n for a in v.args)]
                if (
                    b.kind != "load"
                    or b.mask is not None
                    or b.load_dtype not in (None, "f32")
                    or n in roots
                    or not consumers
                    or any(v.op != "cast" or v.attrs != "f32" for v in consumers)
                ):
                    continue
                addr = closure(b.addr, local, terminals)
                chain = [v for v in toposort([addr]) if v.op == "load"]
                reads = {
                    K.pointer_base(a, ir.types)
                    for a in [addr, *(v.args[0] for v in chain)]
                }
                if (
                    not K.tnames(addr) <= terminals
                    or not {owner.attrs, "view"} <= K.tnames(addr)
                    or None in reads
                    or reads & memory.writes
                ):
                    continue
                ir.binds[n.attrs] = replace(b, addr=addr)
                staged.append(
                    (
                        n,
                        closure(
                            addr, {"view": K.sym("_vt_view")}, terminals - {"view"}
                        ),
                    )
                )
        if staged:
            table = K.ViewTable(
                "_view_table",
                tuple(a for _, a in staged),
                p.extent,
                p.warps,
                K.lift(nest.header.lo) < nest.header.n,
            )
            ir.blocks[0].body.append(table)
            for slot, (n, _) in enumerate(staged):
                addr = K.sym(table.name) + (K.sym("view") * table.stride + slot) * 4
                ir.binds[n.attrs] = replace(ir.binds[n.attrs], table=addr)
    return ir


def candidates(placement, *, tile_prefetch=False):
    """Speculative carries need a class's measured latency-hiding hint."""
    inputs = placement.registers > 128
    return (
        *(("owner",) if inputs else ()),
        *(("view",) if inputs and placement.warps >= 8 else ()),
        *(("range",) if inputs else ()),
        *(("tile", "value") if tile_prefetch else ()),
        *(("rend",) if placement.warps >= 8 else ()),
    )


def candidate_sets(placement, *, tile_prefetch=False):
    """Low-budget input and range-end carries are profitable together."""
    if placement.registers <= 128:
        return (
            *((("owner", "rend"),) if placement.warps >= 8 else ()),
            *((("tile",), ("value",)) if tile_prefetch else ()),
        )
    return tuple((load,) for load in candidates(placement, tile_prefetch=tile_prefetch))


def preserves_resources(before, after, load=None):
    """Keep CTAs and spills; range hoists may not extend register pressure."""
    return (
        bool(before)
        and len(before) == len(after)
        and all(
            b.ctas_per_sm > 0
            and a.ctas_per_sm >= b.ctas_per_sm
            and a.spills <= b.spills
            and (load != "range" or a.registers <= b.registers)
            for b, a in zip(before, after, strict=True)
        )
    )
