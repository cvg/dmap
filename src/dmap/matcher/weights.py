# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The weights registry: every file the models load, with its size, sha256, source,
licence and whether it is gated.

The library takes explicit paths and downloads nothing. A loader checks a registry
file's size always and its sha256 when asked (`verify=True`); a file the registry does
not know loads unchecked, and `verify=True` refuses it. Fetching is explicit, from the
command line:

    python -m dmap.matcher.weights list
    python -m dmap.matcher.weights fetch vggt_omega_1b_512 --dest DIR
        # a gated Hugging Face file: your own token
    python -m dmap.matcher.weights verify DIR/vggt_omega_1b_512.pt
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Weights:
    """One file. `url`: a direct download; `hf`: (repo, revision) of a Hugging Face file
    (gated: the user's token); neither: not released (the file is made locally,
    `source` says how). `hf_file`: the file's name in its Hugging Face repository when
    that differs from `filename`."""

    name: str
    filename: str
    size: int
    sha256: str
    licence: str
    source: str
    url: str | None = None
    hf: tuple[str, str] | None = None
    gated: bool = False
    hf_file: str | None = None


FAIR_NC = "FAIR Noncommercial Research License"
CC_BY_NC = "CC BY-NC 4.0"
#: our matchers: the adaptor and the heads, without the model they read
OURS = ("ETH-CVG/dmap", "572f05a7f21c199fe65536573caea706eaa1dcab")
REGISTRY = {
    w.name: w
    for w in (
        Weights(
            "vggt_omega_1b_512",
            "vggt_omega_1b_512.pt",
            4576706117,
            "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934",
            FAIR_NC,
            "VGGT-Omega 1B (Meta), Hugging Face facebook/VGGT-Omega",
            hf=("facebook/VGGT-Omega", "1041e80fc0e911235d3426b0a3d9a81075111a53"),
            gated=True,
        ),
        Weights(
            "dmap_vggt_omega",
            "dmap_vggt_omega.pt",
            204370201,
            "0024e5a985fc910cb04d013d1b1811f8181d39ce077b55056dce15a3099e02d3",
            f"{FAIR_NC} (trained on frozen VGGT-Omega tokens, its adaptor initialised "
            "from VGGT-Omega block 17)",
            "our matcher for VGGT-Omega (the paper's), Hugging Face " + OURS[0],
            hf=OURS,
        ),
        Weights(
            "pi4",
            "model.safetensors",
            1995767812,
            "fefacac1fb3d23d33c628c41f40d3ce3be98ca064c271948371805db7b5a0e69",
            CC_BY_NC,
            "Pi4 (yyfz/Pi4), Hugging Face yyfz233/Pi4",
            hf=("yyfz233/Pi4", "85d14bbed019398a5841af5b1cec54fae1f5ca9e"),
        ),
        Weights(
            "dmap_pi4",
            "dmap_pi4.pt",
            160557781,
            "3ee426b8f0941a3ca7019ee1fa61533f923dab95d29fd895992e5a0f96269607",
            f"{CC_BY_NC} (trained on frozen Pi4 tokens, its adaptor initialised from "
            "Pi4's geometry-decoder blocks)",
            "our matcher for Pi4 (lens warp and fisheye data), Hugging Face " + OURS[0],
            hf=OURS,
        ),
        Weights(
            "loopmap",
            "loopmap.safetensors",
            4584798212,
            "7ac34169981e2846142595f1a4080a22134b68b6a9e8f41e391d103ed3621e57",
            FAIR_NC,
            "LoopMap (Meta), Hugging Face facebook/loopmap (its model.safetensors, "
            "kept as loopmap.safetensors: Pi4's file has that name too)",
            hf=("facebook/loopmap", "d589868d43a94fa8fa4a319ecc423726b85bea34"),
            hf_file="model.safetensors",
            gated=True,
        ),
        Weights(
            "dmap_loopmap",
            "dmap_loopmap.pt",
            204369949,
            "1a675e1c089a12793856b221c8bf66be27614b954244bfab62f3997749ff2d54",
            f"{FAIR_NC} (trained on frozen LoopMap tokens of four passes, its adaptor "
            "initialised from LoopMap block 17)",
            "our matcher for LoopMap, Hugging Face " + OURS[0],
            hf=OURS,
        ),
        Weights(
            "romaomega",
            "romaomega.pth",
            500764405,
            "c26409ab0f322b276a2ae571f469c2346c8ccdd95c113edfc9ff048dbb2ffe4d",
            "MIT",
            "the RoMa-Omega release (refiners and VGG19-BN features are read from it)",
            url=(
                "https://github.com/davnords/storage/releases/download/romaomega/romaomega.pth"
            ),
        ),
    )
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def entry_of(path: Path) -> Weights | None:
    """The registry entry whose file name `path` has, or None."""
    return next((w for w in REGISTRY.values() if w.filename == Path(path).name), None)


def check_file(path: str | Path, *, sha256: bool = False) -> Weights | None:
    """`path` exists; a registry file has its size, and its sha256 when `sha256`.
    Returns its entry (None: unknown)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"weights file {path} does not exist (python -m dmap.matcher.weights list: where "
            "to get it)"
        )
    w = entry_of(path)
    if w is None:
        if sha256:
            raise ValueError(
                f"{path}: not a registry file (dmap.matcher.weights.REGISTRY), so it has no "
                "sha256 to verify"
            )
        return None
    return _check_bytes(path, w, sha256=sha256)


def _check_bytes(path: Path, w: Weights, *, sha256: bool) -> Weights:
    """`path` has the size of entry `w`, and its sha256 when `sha256`."""
    size = path.stat().st_size
    if size != w.size:
        raise ValueError(
            f"{path}: {size} bytes, registry {w.name!r} has {w.size}: a truncated or "
            "different file"
        )
    if sha256 and _sha256(path) != w.sha256:
        raise ValueError(
            f"{path}: sha256 differs from registry {w.name!r} ({w.sha256})"
        )
    return w


MODELS_TO_LOAD = {
    "loopmap": ("loopmap", ("loopmap",), "dmap_loopmap"),
    "pi4": ("pi4", ("pi4",), "dmap_pi4"),
    "vggt-omega": ("vggt_omega", ("vggt_omega_1b_512",), "dmap_vggt_omega"),
}


def model_trunks() -> dict:
    """The trunk loader of each model `pipeline_files` takes."""
    from .backends import BACKENDS

    return {name: BACKENDS[row[0]] for name, row in MODELS_TO_LOAD.items()}


def pipeline_files(model: str, weights: Path) -> dict:
    """Check every file before loading any model, including the matcher."""
    from .backends import BACKENDS

    backend, trunk, matcher = MODELS_TO_LOAD[model]

    def checked(key):
        w = REGISTRY[key]
        path = weights / w.filename
        if not path.is_file():
            how = w.source
            if w.hf or w.url:
                how = f"python -m dmap.matcher.weights fetch {key} --dest {weights}"
            raise FileNotFoundError(f"Missing {path}. {how} (see THIRD_PARTY.md)")
        check_file(path)
        return path

    paths = [checked(key) for key in trunk]
    return {
        "trunk": BACKENDS[backend],
        "trunk_weights": paths[0] if len(paths) == 1 else weights,
        "matcher_weights": checked(matcher),
        "refiner_weights": checked("romaomega"),
    }


def _replace_checked(staged: Path, out: Path, w: Weights) -> None:
    """Replace `out` with `staged` once its bytes are entry `w`'s (size and sha256):
    refused otherwise, `staged` removed and `out` (the last checked file, or none)
    kept."""
    try:
        _check_bytes(staged, w, sha256=True)
    except ValueError:
        staged.unlink(missing_ok=True)
        raise
    os.replace(staged, out)


def fetch(name: str, dest: str | Path) -> Path:
    """Download registry file `name` into `dest` and check its sha256 (a gated one
    through huggingface_hub, with the user's own token: the `match` extra). A file
    downloaded under another name (`hf_file`) or from a URL is checked before it
    replaces `dest`'s file: a failed or interrupted download keeps the last checked
    file, and a failed first fetch leaves none. A known limit: overlapping fetches of
    one Hugging Face entry kept under another name share its staging folder
    (`dest/.fetch-<name>`), so run one fetch of such an entry at a time."""
    w = REGISTRY[name]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / w.filename
    if w.hf is not None:
        from huggingface_hub import hf_hub_download

        if w.hf_file is None:
            got = Path(
                hf_hub_download(w.hf[0], w.filename, revision=w.hf[1], local_dir=dest)
            )
            if got.resolve() != out.resolve():
                shutil.move(got, out)
        else:
            # a file kept under another name downloads into a folder of its own: `dest`
            # may hold another model's file of its Hugging Face name (Pi4's
            # model.safetensors). An interrupted download stays there to resume.
            stage = dest / f".fetch-{name}"
            got = Path(
                hf_hub_download(w.hf[0], w.hf_file, revision=w.hf[1], local_dir=stage)
            )
            try:
                _replace_checked(got, out, w)
            finally:
                shutil.rmtree(stage, ignore_errors=True)
            return out
    elif w.url is not None:
        # each download writes into a folder of its own in `dest`, removed after: an
        # overlapping fetch never writes the file this one checks and replaces `out`
        # with, and an interrupted one leaves no file
        with tempfile.TemporaryDirectory(
            dir=dest, prefix=f".fetch-{name}-", ignore_cleanup_errors=True
        ) as stage:
            part = Path(stage) / out.name
            with urllib.request.urlopen(w.url) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 24)
            _replace_checked(part, out, w)
        return out
    else:
        raise ValueError(
            f"{name}: not released ({w.source}): there is nothing to fetch"
        )
    check_file(out, sha256=True)
    return out


def load_to_device(
    module,
    state_dict,
    device,
    *,
    slots=4,
    slot_bytes=64 * 2**20,
    workers=4,
):
    """Strictly assign a CPU checkpoint, then upload through a bounded pinned ring.

    The complete module schema is required, its dtypes included.
    Nonpersistent buffers must already contain CPU values (not meta placeholders).
    Storage aliases, offsets and strides survive upload, including buffer aliases.
    This mutates `module`; a failed load must not be used. CPU uses ordinary `.to`.
    """
    import torch

    if slots < 1 or slot_bytes < 1 or workers not in (2, 3, 4):
        raise ValueError("upload needs positive slots/slot_bytes and 2–4 workers")
    expected = module.state_dict()
    errors = []
    for name in expected.keys() - state_dict.keys():
        errors.append(f"missing key {name}")
    for name in state_dict.keys() - expected.keys():
        errors.append(f"unexpected key {name}")
    for name, value in state_dict.items():
        if name not in expected:
            continue
        want = expected[name]
        if not isinstance(value, torch.Tensor):
            errors.append(f"mis-typed key {name}: expected a tensor")
            continue
        if value.shape != want.shape:
            errors.append(f"mis-shaped key {name}: {value.shape} != {want.shape}")
        if value.dtype != want.dtype:
            errors.append(f"mis-typed key {name}: {value.dtype} != {want.dtype}")
        if value.device.type != "cpu" or value.layout != torch.strided:
            errors.append(f"{name}: checkpoint must be strided CPU tensors")
    if errors:
        raise ValueError("checkpoint refused: " + "; ".join(sorted(errors)))
    module.load_state_dict(state_dict, strict=True, assign=True)
    tensors = dict(
        [
            *module.named_parameters(remove_duplicate=False),
            *module.named_buffers(remove_duplicate=False),
        ]
    )
    for name, value in tensors.items():
        if (
            value.device.type != "cpu"
            or value.layout != torch.strided
            or value.is_conj()
            or value.is_neg()
        ):
            raise ValueError(f"{name}: upload needs materialized strided CPU state")
    device = torch.device(device)
    if device.type != "cuda":
        return module.to(device)
    # Transfer each backing storage once, then rebuild all registered views. Unlike
    # to_empty, this includes the initialized nonpersistent buffers and keeps ties.
    sources, views = {}, {}
    for value in tensors.values():
        storage = value.untyped_storage()
        key = storage._cdata
        if key not in sources:
            sources[key] = torch.empty(0, dtype=torch.uint8).set_(
                storage, 0, (storage.nbytes(),), (1,)
            )
        views[id(value)] = (key, value)
    try:
        ring = [
            torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(slots)
        ]
    except RuntimeError as error:
        raise RuntimeError(
            f"cannot allocate pinned upload ring: {slots} x {slot_bytes} bytes"
        ) from error
    # Storage belongs to the caller's stream, whose queued reads may outlive the
    # module. Only the bounded uploads belong to the temporary side stream.
    targets = {
        key: torch.empty_like(src, device=device) for key, src in sources.items()
    }
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.device(device), torch.cuda.stream(stream):
        events = [torch.cuda.Event() for _ in ring]
        chunks = iter(_upload_chunks(sources, slot_bytes))
        pending = deque()
        try:
            with ThreadPoolExecutor(workers, thread_name_prefix="weight-copy") as pool:

                def submit(slot, event=None):
                    chunk = next(chunks, None)
                    if chunk is not None:
                        future = pool.submit(_stage_upload, ring[slot], chunk, event)
                        pending.append((slot, chunk, future))

                for slot in range(slots):
                    submit(slot)
                while pending:
                    slot, chunk, future = pending.popleft()
                    future.result()
                    offset = 0
                    for key, source, start, count in chunk:
                        targets[key][start : start + count].copy_(
                            ring[slot][offset : offset + count], non_blocking=True
                        )
                        offset += count
                    events[slot].record(stream)
                    submit(slot, events[slot])
        finally:
            # Also join after a worker/copy failure, before pinned donors can die.
            stream.synchronize()
        converted = {
            identity: torch.empty(0, dtype=value.dtype, device=device).set_(
                targets[key].untyped_storage(),
                value.storage_offset(),
                value.size(),
                value.stride(),
            )
            for identity, (key, value) in views.items()
        }
    # Module's own conversion machinery retains parameter/buffer registrations,
    # requires_grad and nonpersistent-buffer membership.
    return module._apply(lambda value: converted[id(value)])


def _upload_chunks(sources, slot_bytes):
    chunk, used = [], 0
    for key, source in sources.items():
        start = 0
        while start < source.numel():
            count = min(source.numel() - start, slot_bytes - used)
            chunk.append((key, source, start, count))
            start += count
            used += count
            if used == slot_bytes:
                yield chunk
                chunk, used = [], 0
    if chunk:
        yield chunk


def _stage_upload(slot, chunk, event):
    import numpy as np

    if event is not None:
        event.synchronize()
    offset = 0
    for _, source, start, count in chunk:
        # numpy's memcpy releases the GIL without starting torch's intra-op pool.
        np.copyto(
            slot[offset : offset + count].numpy(), source[start : start + count].numpy()
        )
        offset += count


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m dmap.matcher.weights",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    f = sub.add_parser("fetch")
    f.add_argument("name", choices=sorted(REGISTRY))
    f.add_argument("--dest", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("paths", type=Path, nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for w in REGISTRY.values():
            where = (
                f"hf {w.hf[0]}@{w.hf[1][:12]}" + (" (gated)" if w.gated else "")
                if w.hf
                else w.url or "not released"
            )
            print(
                f"{w.name:30s} {w.filename:34s} {w.size:>12d}  {where}\n{'':30s} "
                f"licence: {w.licence}"
            )
    elif a.cmd == "fetch":
        print(fetch(a.name, a.dest))
    else:
        for p in a.paths:
            print(f"{p}: ok ({check_file(p, sha256=True).name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
