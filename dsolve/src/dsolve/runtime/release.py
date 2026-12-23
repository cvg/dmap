# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
from contextlib import AbstractContextManager
from functools import partial


class After(partial, AbstractContextManager):
    """Run the call when the block returns or raises an Exception.
    Skip it while anything else propagates."""

    def __exit__(self, kind, *_):
        if kind is None or issubclass(kind, Exception):
            self()
