# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The static verifier: hard gates before a generated module is used, with localised
diagnostics (rule, where, message, fix hint).

    admission       the checks the loader runs on every generated module's text before
                    it is imported (a schedule knob the target arch cannot honour; a
                    Gram precision that fails the fp64 reference)

A generated kernel is verified on its kernel IR, against its declared contract, by the
pass pipeline's verify pass (`passes.verify`: outputs written, atomic ownership, mode
switches constexpr, types), before it is printed.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Diagnostic:
    """One rule a module breaks (every diagnostic is an error: the module is
    refused)."""

    rule: str
    where: str  # module:function[:line] / schedule field / factor.primitive
    message: str
    hint: str = ""

    def __str__(self) -> str:
        return f"{self.rule} @ {self.where}: {self.message}" + (
            f"  -> {self.hint}" if self.hint else ""
        )


# ---------------------------------------------------------------------------- admission
def _arch_below(arch: Optional[str], major: int) -> bool:
    """The module is compiled for a known arch older than sm_<major>0 (None: unknown,
    e.g. a CPU process: passes)."""
    return arch is not None and int(arch[3:]) < major * 10


def _terminal(node) -> str | None:
    """A name or attribute node's terminal name (None: neither)."""
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else None


# Single-pass TF32 fails the fp64 reference on the folded Gram (camera blocks,
# camera-point coupling and gradient) and the radial Schur reduce; three-pass tf32x3
# passes it. A dot without a precision silently selects TF32 for fp32, so every site
# needs a literal.
def _dot_precision(node, src, loc, arch) -> Diagnostic | None:
    # The terminal name, independently of whitespace, parentheses, qualification and
    # nesting.
    if not (
        isinstance(node, ast.Call) and _terminal(node.func) in {"dot", "dot_scaled"}
    ):
        return None
    prec = next((k.value for k in node.keywords if k.arg == "input_precision"), None)
    if isinstance(prec, ast.Constant) and prec.value in ("ieee", "tf32x3"):
        return None
    tf32 = isinstance(prec, ast.Constant) and prec.value == "tf32"
    return Diagnostic(
        "single_pass_tf32" if tf32 else "dot_precision",
        loc,
        f"{ast.get_source_segment(src, node)}: input_precision must be a string "
        "literal 'ieee' or 'tf32x3'",
        "print the stage's precision as a literal on every dot; single-pass TF32 "
        "fails the reference",
    )


# On sm_89 descriptors lower to ld.global (no TMA) and warp-specialized partitions are
# not emitted. tma_needs_sm90 and warp_specialize_needs_sm90 guard constructs no
# template emits today. They are kept for templates that may.
def _tma_needs_sm90(node, src, loc, arch) -> Diagnostic | None:
    name = _terminal(node)
    if name not in {"make_tensor_descriptor", "TensorDescriptor"}:
        return None
    if not _arch_below(arch, 9):
        return None
    return Diagnostic(
        "tma_needs_sm90",
        loc,
        f"tensor-descriptor (TMA) loads compiled for {arch}: no TMA unit before sm_90",
        "drop the descriptor loads on this arch",
    )


def _warp_specialize_needs_sm90(node, src, loc, arch) -> Diagnostic | None:
    # Unknown flags can enable specialization too: only a literal False is safe on
    # older architectures.
    flag = None
    if isinstance(node, ast.keyword) and node.arg == "warp_specialize":
        flag = node.value
    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(t, ast.Name) and t.id == "warp_specialize" for t in targets):
            flag = node.value
    if flag is None or isinstance(flag, ast.Constant) and flag.value is False:
        return None
    if not _arch_below(arch, 9):
        return None
    return Diagnostic(
        "warp_specialize_needs_sm90",
        loc,
        f"a warp-specialized loop compiled for {arch}: Triton partitions warps on "
        "sm_90+ only",
        "drop warp_specialize on this arch",
    )


# The admission rules, in the order a node's diagnostics are reported: each takes
# (node, src, loc, arch) and returns the `Diagnostic` the node breaks, or None. A new
# construct's rule is one entry here.
ADMISSION = (_dot_precision, _tma_needs_sm90, _warp_specialize_needs_sm90)


def admission(src: str, *, where: str, arch: Optional[str], tree=None) -> list:
    """Admit every product and architecture-dependent construct in a generated module's
    AST (`tree`: the parse of `src`, when the caller has one): the rules (`ADMISSION`)
    it breaks, as `Diagnostic`s (none: admitted)."""
    try:
        tree = ast.parse(src) if tree is None else tree
    except SyntaxError as exc:
        return [
            Diagnostic(
                "module_syntax",
                f"{where}:{exc.lineno}",
                str(exc),
                "emit a complete Python module",
            )
        ]
    out = []
    for node in ast.walk(tree):
        loc = f"{where}:{node.lineno}" if hasattr(node, "lineno") else where
        out += [
            d for rule in ADMISSION if (d := rule(node, src, loc, arch)) is not None
        ]
    return out
