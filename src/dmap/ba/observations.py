# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The floors a match store has passed (`ObservationContract`)."""

from dsolve.dense import ObservationContract

#: the match store's floor: a certainty below it zeroes the cell
CODEC_FLOOR = 0.05


def observation_contract(preset) -> ObservationContract:
    """The floors of `preset`'s matches."""
    return ObservationContract(CODEC_FLOOR, preset.min_certainty)
