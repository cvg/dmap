# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The process's compile caches.

    kernel_cache(cache, arch)   `compile`'s cache as a `CompileCache`
    cache(directory)            the process's one `CompileCache` on `directory`: a
                                generated module is admitted and imported once per
                                process (`compiler.kernel.cache`'s rule), not once per compile,
                                so a class compiled again launches the kernels the last
                                one loaded, already resident in Triton's memory
    clear()                     drops them

At most `MEMO_CAP` caches are kept, the least recently used evicted first. An evicted
one is made again on its next use: its modules are imported again from the directory's
index, unbuilt. A bound changes what is imported again, never a result."""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path

from dsolve import __version__

#: the caches kept (module docstring)
MEMO_CAP = 64
#: by directory, the newest last. Not thread-safe: callers serialize access.
_CACHES: OrderedDict = OrderedDict()


def cache(directory):
    """The process's `CompileCache` on `directory` (made on first use)."""
    from dsolve.compiler.kernel.cache import CompileCache

    d = str(directory)
    if d not in _CACHES:
        _CACHES[d] = CompileCache(d)
    _CACHES.move_to_end(d)
    while len(_CACHES) > MEMO_CAP:
        _CACHES.popitem(last=False)
    return _CACHES[d]


def kernel_cache(given, arch: str):
    """`compile`'s cache as a `CompileCache`: the one given, one on the directory given,
    else the persistent one, <root>/<dsolve version>/<arch> (warm across processes),
    <root> DMAP_CACHE_DIR when it is set and not empty, else the user's ~/.cache/dsolve
    (HOME, through `Path.home()`). Those two are the environment read here: the
    cache's location only, never numerics. Triton keeps its binaries apart, in
    TRITON_CACHE_DIR, else ~/.triton/cache."""
    from dsolve.compiler.kernel.cache import CompileCache

    if isinstance(given, CompileCache):
        return given
    if given is not None:
        return cache(given)
    root = os.environ.get("DMAP_CACHE_DIR") or Path.home() / ".cache" / "dsolve"
    return cache(Path(root) / __version__ / arch)


def clear() -> None:
    """Drops every memo's entries (a type's content's too: `ir.residual.clear`, the
    match stores' transforms and caches: `compiler.store.clear`, and the process's
    store of tables: `CompileCache.shared`)."""
    from dsolve.compiler import store
    from dsolve.compiler.kernel.cache import CompileCache
    from dsolve.ir import residual

    CompileCache.shared.keep(())
    residual.clear()
    store.clear()
    _CACHES.clear()
