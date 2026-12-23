# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The kernel generator of the plan site: the implementations it registers build their
kernels from a plan's nodes under one record of choices.

    choices      the record: one section a plan node or pipeline, the specialization
                 records, an operation's types
    applicable   the applicability tests, the rules between choices, the shape classes
    card_rows    the measurements: the card table and each class's recorded defaults
    cards        the card table as the generator reads it, a class's version
    policy       the settled choices of one prepared implementation, EXPLAIN's lines
    compiled     compilation: a kernel is its text under its options
"""
