# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""ASAP-3R's sparse global attention, vendored from https://github.com/ry-lu/asap3r at
commit 68ef5880c6aadc9f81841b0ddb83ac39905fc18e: the "improved" method
(improved_attention.py, improved_kernels.py: per-head query k-means, water-filled PPS
key samples with a ratio correction, Triton).
dmap.matcher.backends.numerics binds it on the trunks ("asap3r").
This package is imported only there, and needs Triton and CUDA.

Changes by dmap: improved_kernels.attend takes `out` (a head-major [H, M, D] tensor,
q itself allowed) and runs its TMA kernel only on compute capability 9.0 and up, with
Triton's allocator set for that launch only, and its k-means
(_assign_clusters, assign_to_centroids) sums the Lloyd step in int64 fixed point,
the same in any order. Every other line is upstream's, and each file names its
source. The changed lines are marked "dmap:".

MIT License

Copyright (c) 2026 The ASAP-3R Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
