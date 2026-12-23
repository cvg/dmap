#!/bin/sh
# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
# For photos with lens distortion, add --camera-model SIMPLE_RADIAL.
# For one camera per subfolder, add --cameras per-folder.
# Run from the repository root.
dmap reconstruct photos/ --out result/ --weights weights/ --config examples/large_scene.yaml
