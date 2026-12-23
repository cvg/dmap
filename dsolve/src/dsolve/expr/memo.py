# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
from collections import OrderedDict
from functools import wraps
from threading import RLock
from weakref import ref


def _key(x, drop=None):
    if type(x) is tuple:
        return tuple(_key(v, drop) for v in x)
    return x if x is None or type(x) is str else ref(x, drop)


def weak_memo(limit):
    """Bound a memo over live declarations. Results must be independent of the keys."""

    def decorate(build):
        entries, lock = OrderedDict(), RLock()

        @wraps(build)
        def call(*args):
            with lock:
                try:
                    key = _key(args)
                    if key in entries:
                        entries.move_to_end(key)
                        return entries[key][0]
                except TypeError:
                    return build(*args)
                value = build(*args)
                watches = _key(args, lambda _: entries.pop(key, None))
                entries[key] = value, watches
                if len(entries) > limit:
                    entries.popitem(last=False)
                return value

        def cache_clear():
            """Empty the store, as `functools.lru_cache`'s: every key recomputes."""
            with lock:
                entries.clear()

        call.cache_clear = cache_clear
        return call

    return decorate
