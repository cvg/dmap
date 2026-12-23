# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The problem IR: spaces, maps, paths, joins, fields (variables, landmarks, derived and
data fields), factors over `field @ path`, holds, the gauge, phases and hints, declared
through `Problem` (`ir.builder`), keyed by structure alone (`ir.key`), their input data
checked by `ir.check_input_data`. `star`, `tracks` and `images` (`ir.shapes`) write the
same declarations."""

from .inputs import CheckedInputs, check_input_data
from .builder import Problem
from .functions import canon, function_key
from .key import key, records
from .nodes import FROM_INPUTS, At, Box, Count, Data, Derived, Factor, Field, FirstFrame
from .nodes import Gauge, Hint, Hold, Join, Landmark, Map, Path, Phase, Schema, Space
from .nodes import FirstFrameScale, TableSchema, Term, Var, as_path
from dsolve.ir.shapes import images, star, tracks
