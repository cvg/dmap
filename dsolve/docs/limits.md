# Limits

## Refusals

When dsolve cannot do what you ask, it raises `dsolve.Refused` before the solve starts. A refusal says where the problem is, what was asked, why it is not possible and what to change. `Refused` is a `ValueError`.

```python
import dsolve
from dsolve import Camera

try:
    Camera("EUCM")
except dsolve.Refused as refused:
    for refusal in refused.refusals:
        print(refusal.code, refusal.where, refusal.requested)
        print(refusal.reason)
        print(refusal.change)
```

Wrong array shapes or types in `dense.Inputs` raise a plain `ValueError` that names each wrong array.

## What this release does not solve

| Request | Why | What to do |
|---|---|---|
| **tracks**: one 3D point seen in many views | this release only has landmarks that belong to a pixel of one view | give each pixel its own depth |
| **camera rigs**: several cameras with fixed relative poses | every view has its own pose | give each view a pose, and add an own factor on pairs of poses if you know the relative pose |
| **positioning**: camera centres from directions, without depths | not in this release | |
| a landmark seen in one view only, without an edge | a landmark's host needs at least one edge | leave these pixels out |
| a combination of settings that no generated kernel serves, on CUDA | the message names each set of kernels and why it does not fit | change what it names, or use `device="cpu"` for a small problem |
| an own factor that composes a callable transform of an object with depth landmarks, on CUDA, where the ragged kernels serve it | the kernel that linearizes the scene can grow past a million characters, and the kernel compiler does not finish it. The solve then hangs at its first step, with the card idle | keep the composition small, or use `device="cpu"` for a small problem |

Tracks and rigs are refused on the CPU too, so that a problem that runs on the CPU does not turn out to be unsupported later.

Camera models with the names of COLMAP that are not in [the list](dense-ba.md#cameras) are refused, `FULL_OPENCV` and `EUCM` among them. You can [write them](own-factors.md#an-own-camera).

## Cards

| Card | Status |
|---|---|
| RTX 4090, RTX 5090, H100, GH200 | supported |
| other NVIDIA cards from the Ampere generation on | not tested. The settings measured on these cards do not apply |
| older NVIDIA cards, cards of other makers | not supported. Use `device="cpu"` for small problems |

The packaged solver has run on the RTX 4090, the RTX 5090 and the GH200. The H100 has yet to be checked with the public package.

dsolve uses one card. It does not split a problem over several.

## Memory

A problem must fit on one card. See [planning memory](reuse.md#planning-memory).

## Precision

- **Results differ a little from run to run on CUDA.** Many threads add to the same sums, in an order that changes. Do not test for equal bits.
- **A solve may stop later on CUDA than on the CPU.** Single precision puts a floor under how small a step can become, so a stop on a small step can come later or not at all.
- **Very small residuals.** On data without noise, the Cauchy loss in single precision reads as exactly 0 for residuals below about 0.0005 pixels at a scale of 2 pixels. Check known answers on the CPU.
- **Large coordinates.** Keep the scene near the origin and at a moderate scale. Subtract a common offset from map coordinates before you solve.
- **Badly scaled own factors.** Very large weights or residuals in small units lose digits in single precision. Compare with the CPU on a small scene.

- **Inverse depth is at least 1e-6.** Depths beyond a million scene units are not represented.

## What is checked and what is not

- **The camera system's form is chosen by its unknowns, not by its views.** With separate free intrinsics per view, 419 views can have more than 3,500 unknowns and take the sparse form.
- **The check that a factor reads a depth at its step looks at the factor as a whole.** A factor whose one row reads the depth at its step and whose other row reads it without the step passes the check, so the derivative of that other row is not checked.

## One solve at a time

Run one solve at a time in a process. Some steps change a setting of PyTorch that holds for the whole process and restore it afterwards. Use one process per card.
