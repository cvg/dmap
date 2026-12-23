# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Load one logical span per source. A consecutive range holds equal spans,
each (blocks, places, *row) in logical order, with any physical strides. Only a
released input whose writers accept blocks can keep these axes for placement.
"""

from collections.abc import Mapping
from numbers import Integral

import torch

from dsolve.errors import Collector, Refusal, Refused
from dsolve.ir import checks as admission
from dsolve.ir.nodes import Factor, Term, where
from dsolve.compiler.data_rows import resolve
from dsolve.compiler.plan.torch import to_torch
from dsolve.runtime.plan_stages import _in_range


def refuse(host, reason):
    change = "yield the declared fields, shapes and dtypes once per view in order"
    raise Refused([Refusal("data", "Prepared.load", f"source {host}", reason, change)])


def load(scene, sources):
    iterator = iter(sources)
    try:
        consume(scene, iterator)
    except BaseException as error:
        try:
            if hasattr(iterator, "close"):
                iterator.close()
        except BaseException as secondary:
            error.add_note(f"closing sources failed: {secondary!r}")
        raise


def consume(scene, iterator):
    st, offsets = scene.stages, scene.checked.sources
    buffers = {b.port.field: b for b in st.data if b.port.field in offsets}
    blocked = {
        b
        for b in buffers.values()
        if b in st.released
        and all(getattr(w, "block_spans", False) for w in st.writers if b in w.sources)
    }
    terms = {}
    for factor in scene.pb.of(Factor):
        for w in factor.weight:
            if isinstance(w, Term):
                f = w.at.field
                terms[f] = terms.get(f, False) or w.power < 0
    checks = []
    n = max(map(len, offsets.values())) - 1
    if any(len(v) != n + 1 for v in offsets.values()):
        refuse("order", "the fields have different view domains")
    active = [any(v[i + 1] != v[i] for v in offsets.values()) for i in range(n)]
    start = 0
    end = object()
    while True:
        item = next(iterator, end)
        scene._open("load")
        if item is end:
            break
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            refuse(start, "expected (host, values)")
        host, values = item
        hosts = host if isinstance(host, range) else None
        if hosts is not None:
            if hosts.step != 1 or not 0 <= hosts.start < hosts.stop <= n:
                refuse(hosts, "expected a consecutive range of hosts")
            host = hosts.start
        if (
            not isinstance(host, Integral)
            or isinstance(host, bool)
            or not 0 <= host < n
        ):
            refuse(host, "unexpected host")
        host = int(host)
        if host < start:
            refuse(host, "repeated or out of order")
        for i in range(start, host):
            if active[i]:
                refuse(i, f"missing before source {host}")
        start = hosts.stop if hosts is not None else host + 1
        if (
            not isinstance(values, Mapping)
            or values.keys() - {"data", "weights"}
            or not all(isinstance(v, Mapping) for v in values.values())
        ):
            refuse(host, "expected a mapping of data and weights")
        if not any(active[host:start]) and not any(values.values()):
            continue
        try:
            initial, data, weights = scene._given(values)
        except Refused as error:
            refuse(host, str(error.refusals[0]))
        data.update(weights.values())
        data = scene._ours(data)
        if initial or data.keys() != offsets.keys():
            missing = [where(f) for f in offsets.keys() - data.keys()]
            refuse(host, f"unexpected fields or missing {missing}")
        spans = {}
        for f, x in data.items():
            lo, hi = int(offsets[f][host]), int(offsets[f][start])
            at = f"source {host} {where(f)}"
            x = to_torch(x, at)
            if x.device != scene.device or x.layout != torch.strided:
                refuse(host, f"{where(f)} needs strided rows on {scene.device}")
            if x.is_cuda:
                x.record_stream(torch.cuda.current_stream(x.device))
            blocks = None
            if hosts is not None:
                if x.ndim < 3 or len(x) != len(hosts):
                    refuse(hosts, f"{where(f)} needs one grid per host")
                stride = x.shape[1] * x.shape[2]
                if any(offsets[f][i + 1] - offsets[f][i] != stride for i in hosts):
                    refuse(hosts, f"{where(f)} needs equal spans, one per host")
                blocks = x
                # Shape, bounds and weight reductions are invariant to row order.
                x = blocks.transpose(1, 2).flatten(0, 2)
            out = Collector()
            admission.source(
                scene.checked, f, x, hi - lo, out, terms.get(f), checks, at
            )
            if out:
                refuse(host, str(out.refusals[0]))
            if hi > lo and f in buffers:
                b = buffers[f]
                _in_range(b, x, checks, host)
                if blocks is not None and b in blocked:
                    spans[b] = lo, blocks.reshape(*blocks.shape[:3], -1)
                else:
                    x = x if blocks is None else blocks
                    spans[b] = lo, x.reshape(hi - lo, -1)
            del blocks
        with torch.no_grad():
            st.place(spans, checks)
        del item, values, data, weights, x, spans  # before the producer resumes
    for i in range(start, n):
        if active[i]:
            refuse(i, "missing at end of input")
    with torch.no_grad():
        st.finish_sources(checks)
    resolve(checks)
