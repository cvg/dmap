# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Observation units and thresholds, shared by preparation and producer stores.

Inputs have the stored fp32 precision. Comparisons and pixel arithmetic use fp64;
the destination cast happens once. NaNs survive non-binary thresholds, while binary
conversion maps them to +0. A rejected certainty, including -0, becomes +0.
"""

from .core import cast, gt, le, lor, lt, where


def codec_values(u, q, codec_floor):
    """Zero both normalized coordinates and certainty strictly below the codec floor.
    `q` broadcasts over `u`; None leaves the stored values unchanged."""
    u, q = cast(u, "f32"), cast(q, "f32")
    if codec_floor is not None:
        low = lt(cast(q, "f64"), float(codec_floor))
        u, q = where(low, 0.0, u), where(low, 0.0, q)
    return u, q


def store_values(u, q, codec_floor, floor, binary):
    """Codec, certainty floor, then optional binary conversion, in that order."""
    u, q = codec_values(u, q, codec_floor)
    q = where(le(cast(q, "f64"), max(float(floor), 0.0)), 0.0, q)
    return u, cast(gt(q, 0.0), "f32") if binary else q


def normalized_pixels(u, size, dtype="f64"):
    """Stored normalized coordinates -> original-image pixels -> placed precision."""
    if isinstance(u, (list, tuple)):
        return [normalized_pixels(x, w, dtype) for x, w in zip(u, size, strict=True)]
    return cast((cast(cast(u, "f32"), "f64") + 1.0) / 2.0 * size, dtype)


def in_image_certainty(x, y, q):
    """Inclusive normalized image bounds; only certainty changes, to positive zero."""
    outside = lor(lor(lt(x, -1.0), gt(x, 1.0)), lor(lt(y, -1.0), gt(y, 1.0)))
    return where(outside, 0.0, q)
