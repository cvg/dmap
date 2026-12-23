# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Reconstruct cameras and depths from images or video."""

import argparse
import logging

from dmap.pipeline import reconstruct


def build_parser():
    parser = argparse.ArgumentParser(prog="dmap", description=__doc__)
    reconstruct.add_parser(parser.add_subparsers(dest="command", required=True))
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    return reconstruct.command(args)
