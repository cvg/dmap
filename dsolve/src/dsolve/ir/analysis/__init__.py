# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The analysis over the problem IR: what the compiler infers from structure alone,
never from a name, a size or a value (input data is read by the functions that say so).

- `normal`: the normal form of a read (its path, a derived field's chain, a cut);
- `facts`: levels, change rates, alias classes; `holds`: what a solve holds;
- `support`: the read closure over a function's one symbolic run (`traced`, the
  residual protocol's): `reads`, what every analysis of a factor's reads consumes, and
  `operands`, what an evaluation takes; the support lattice and the legality facts
  (elimination, keying);
- `columns`: the column-block table of a factor over a join.
- `ownership`: a schedule's ordered eliminations, each field's kind (in an
  observation's rows, or the pivot) and the proof of a row-form claim on input
  data.
"""

from ..nodes import traced
from .admission import Projection, admit
from .columns import Block, ColumnTable, Lane, Slot, column_table, join_factors
from .facts import RATES, Alias, aliases, classify, level, rate
from .normal import chain, cut, leaves, path, read
from .holds import Held, box_part, box_ties, entered, entered_phases, free, held, mask
from dsolve.ir.analysis.elimination import AUTO, TABLES, Certificate, Kind, Ownership
from dsolve.ir.analysis.elimination import certify, nested, order
from .support import eliminable, elimination, keyed, operands, readers, reads
from .support import relative, support

__all__ = [
    "AUTO",
    "RATES",
    "TABLES",
    "Certificate",
    "Kind",
    "Ownership",
    "Projection",
    "admit",
    "Alias",
    "Held",
    "Block",
    "ColumnTable",
    "Lane",
    "Slot",
    "aliases",
    "box_part",
    "box_ties",
    "certify",
    "chain",
    "classify",
    "column_table",
    "cut",
    "eliminable",
    "elimination",
    "entered",
    "entered_phases",
    "free",
    "held",
    "join_factors",
    "keyed",
    "leaves",
    "level",
    "mask",
    "nested",
    "operands",
    "order",
    "path",
    "rate",
    "read",
    "readers",
    "reads",
    "relative",
    "support",
    "traced",
]
