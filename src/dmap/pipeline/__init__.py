# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Images to a dense bundle adjustment: a feed-forward front end (initial cameras and
depth, dense matches on a view graph) written as a dense-BA bundle and solved by
`dmap.ba`.

The models are not part of dmap: `frontend` holds the protocols and plain-tensor types a
front end implements, and a front end is found by name when a run starts
(`frontend.resolve`).
"""
