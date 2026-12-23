# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""CPU checks for the Gradio page, on this machine and as a Space. Run with demo extras
installed."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import pickle
import shutil
import signal
import stat
import sys
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import numpy as np
import pycolmap
import pytest
from demo import app
from PIL import Image


def archive(root, *names):
    data = io.BytesIO()
    Image.new("RGB", (32, 24)).save(data, "JPEG")
    source = root / "photos.zip"
    with ZipFile(source, "w") as z:
        for name in names:
            z.writestr(name, data.getvalue())
    return source


def test_tree(tmp_path):
    names = ["left/x.jpg", "right/sub/x.jpg"]
    source = archive(tmp_path, *names)
    with ZipFile(source, "a") as z:
        z.writestr(app.TABLE, "left/ a\nright/ b")
    out = app.stage([source], tmp_path, 40, print)
    assert list(app.photo_headers(out)) == names
    assert (tmp_path / "uploads" / app.TABLE).exists()


@pytest.mark.parametrize(
    "name",
    [
        "/a.jpg",
        "../a.jpg",
        "a/../../b.jpg",
        "C:/a.jpg",
        r"..\a.jpg",
        "__MACOSX/../a.txt",
        "link.jpg",
    ],
)
def test_refuse(tmp_path, name):
    if name == "link.jpg":
        name = ZipInfo(name)
        name.external_attr = stat.S_IFLNK << 16
    with pytest.raises(ValueError):
        app.unpack(archive(tmp_path, name), tmp_path / "zip")


@pytest.mark.parametrize("limit", ["MAX_FILE", "MAX_STAGED"])
def test_limit(tmp_path, limit, monkeypatch):
    monkeypatch.setattr(app, limit, 0.0001 if limit == "MAX_FILE" else 0.001)
    with pytest.raises(ValueError, match="size limit"):
        app.unpack(archive(tmp_path, "a.jpg", "b.jpg"), tmp_path / "zip")


def test_demo_models(tmp_path, monkeypatch, space):
    def present(model, weights):
        if model == "loopmap":
            raise ImportError("install LoopMap")

    monkeypatch.setattr(app, "model_files", present)
    monkeypatch.setattr(space, "model_files", present)
    models, missing = app.available(tmp_path)
    assert models == ["pi4", "vggt-omega"] and "install LoopMap" in missing
    assert space.available(tmp_path) == (["pi4"], "")


def test_preview(tmp_path):
    (tmp_path / "runs").mkdir()
    source = archive(tmp_path, "left/a.jpg", "right/a.jpg")

    def check(sharing, rules=""):
        return app.preview([source], None, 40, sharing, "RADIAL", rules, root=tmp_path)

    assert len(check("per-folder")[0]) == 2
    assert check("auto", "left/ a\nright/ a")[0] == [["a", "RADIAL", 2, "left/a.jpg"]]
    assert "unknown model" in check("auto", "left/ a FOO")[1]
    with ZipFile(source, "a") as z:
        z.writestr(app.TABLE, "left/ L PINHOLE\nright/ R PINHOLE")
    assert check("auto")[0][1] == ["R", "PINHOLE", 1, "right/a.jpg"]
    assert "only one" in check("auto", "a b")[1]
    assert not list((tmp_path / "runs").iterdir())
    app.page(None, tmp_path)


def test_example(tmp_path):
    scene = tmp_path / "examples" / "room"
    photos = scene / "photos"
    photos.mkdir(parents=True)
    (scene / "example.txt").write_text("My room\nCC0\n")
    for name in ("a.jpg", "b.jpg"):
        Image.new("RGB", (32, 24)).save(photos / name)
    (photos / app.TABLE).write_text("a.jpg L PINHOLE\nb.jpg R RADIAL")
    with app.claimed(tmp_path / "work") as root:
        page = app.page(None, root, scene.parent)
        # A click on the example's picture selects it, then runs it as the button does.
        blocks, calls = page.blocks.values(), page.fns.values()
        (tiles,) = (b for b in blocks if "click one" in (getattr(b, "label", "") or ""))
        assert [cover["caption"] for cover in tiles.value] == ["My room, 2 photos"]
        (pick,) = (f for f in calls if (tiles._id, "select") in f.targets)
        assert pick.fn(SimpleNamespace(index=0)) == "room"
        (then,) = (f for f in calls if f.trigger_after == pick._id)
        (button,) = (f for f in calls if f.api_name == "reconstruct")
        assert (then.inputs, then.outputs) == (button.inputs, button.outputs)
        groups, error = app.preview(
            None,
            None,
            40,
            "auto",
            "PINHOLE",
            "",
            "room",
            root=root,
            scenes={"room": scene},
        )
        assert not error and groups == [
            ["L", "PINHOLE", 1, "a.jpg"],
            ["R", "RADIAL", 1, "b.jpg"],
        ]


def test_finder_zip(tmp_path):
    source = archive(tmp_path, "a.jpg", "b.jpg", "__MACOSX/._a.jpg", ".hidden.jpg")
    with ZipFile(source, "a") as z:
        for name in (".DS_Store", "Thumbs.db", "desktop.ini", "notes.txt", "bad.jpg"):
            z.writestr(name, "other")
    log = []
    out = app.stage([source], tmp_path, 40, log.append)
    assert sorted(app.photo_headers(out)) == ["a.jpg", "b.jpg"]
    assert log == ["Skipped 2 non-photo files"]
    uploads = tmp_path / "uploads"
    assert sorted(p.name for p in uploads.iterdir()) == ["a.jpg", "b.jpg"]


def test_no_photos(tmp_path):
    with pytest.raises(ValueError, match="at least two"):
        app.stage([archive(tmp_path, "notes.txt")], tmp_path, 40, print)


@pytest.mark.parametrize("most,expected", [(1, 2), (3.0, 3), (9999, app.MAX_IMAGES)])
def test_preview_limit(tmp_path, most, expected):
    (tmp_path / "runs").mkdir()
    source = archive(tmp_path, *(f"{i}.jpg" for i in range(app.MAX_IMAGES + 1)))
    groups, _ = app.preview([source], None, most, "auto", "PINHOLE", "", root=tmp_path)
    assert sum(row[2] for row in groups) == expected


@pytest.mark.parametrize("name", ["../outside", "a/../../outside", "/outside", "C:/x"])
def test_stored_escape(tmp_path, name):
    np.savez(tmp_path / "poses.npz", names=[name], world_from_cam=[np.eye(4)])
    with pytest.raises(ValueError, match="Unsafe stored"):
        app.stored(tmp_path)


def test_bad_example(tmp_path, capsys):
    scene = tmp_path / "broken"
    scene.mkdir()
    (scene / "example.txt").write_text("Missing licence")
    app.page(None, tmp_path, tmp_path)
    assert "broken/example.txt" in capsys.readouterr().out


def test_view_is_upright():
    # Cameras that look around a level scene, in a world turned by any rotation.
    turned = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    turned *= np.sign(np.linalg.det(turned))
    poses = {}
    for i, a in enumerate(np.linspace(0, 1, 5)):
        ahead = np.array([np.sin(a), 0, -np.cos(a)])
        down = np.array([0, -1.0, 0])
        axes = np.stack([np.cross(down, ahead), down, ahead], 1)
        poses[f"{i}.jpg"] = np.r_[(turned @ axes).ravel(), np.zeros(3)]
    view = app.upright(SimpleNamespace(poses=poses))
    assert np.allclose(view, turned.T)


def test_unpacked_kernels_are_found(tmp_path, monkeypatch):
    # The caches name their files by full path: a Space's home is another folder.
    built, home = tmp_path / "built", tmp_path / "home"
    module = built / ".cache/dsolve/0.1.0/sm_120/gen_x.py"
    kernel = built / ".triton/cache/KEY/k.json"
    for path, note, text in (
        (
            module,
            module.parent / "index/a.json",
            {"stem": "gen_x", "path": str(module)},
        ),
        (
            kernel,
            kernel.with_name("__grp__k.json"),
            {"child_paths": {"k": str(kernel)}},
        ),
    ):
        note.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        note.write_text(json.dumps(text))
    manifest = built / ".cache/dmap/demo-prebuild.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"cache": str(built / ".triton/cache")}))
    with tarfile.open(tmp_path / "kernels.tar.xz", "w:xz") as packed:
        for name in (".cache", ".triton"):
            packed.add(built / name, name)
    shutil.rmtree(built)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(app, "PREBUILT", home / ".cache/dmap/demo-prebuild.json")
    home.mkdir()
    app.unpack_kernels(tmp_path / "kernels.tar.xz")
    found = json.loads((home / ".cache/dsolve/0.1.0/sm_120/index/a.json").read_text())
    group = json.loads((home / ".triton/cache/KEY/__grp__k.json").read_text())
    assert Path(found["path"]).exists() and Path(group["child_paths"]["k"]).exists()
    assert json.loads(app.PREBUILT.read_text())["cache"] == str(home / ".triton/cache")


GPU_CALLS, GPU_SIZES = [], []


def lend(duration, size="large"):
    """What spaces.GPU does with a generator, without a fork: the arguments are pickled
    to a worker, each value comes back, and closing the page closes the worker's."""

    def wrap(function):
        def call(*args, **kwargs):
            args, kwargs = pickle.loads(pickle.dumps((args, kwargs)))
            GPU_CALLS.append(duration(*args, **kwargs))
            GPU_SIZES.append(size)
            yield from function(*args, **kwargs)

        return call

    return wrap


def load(monkeypatch, **env):
    """demo/app.py imported afresh with a Space's ID and these variables."""
    monkeypatch.setitem(sys.modules, "spaces", SimpleNamespace(GPU=lend))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("SYSTEM", raising=False)
    for name, value in {"SPACE_ID": "someone/somewhere", **env}.items():
        monkeypatch.setenv(name, value)
    GPU_CALLS.clear()
    GPU_SIZES.clear()
    spec = importlib.util.spec_from_file_location("space_app", app.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def space(monkeypatch):
    """demo/app.py imported as a Space imports it."""
    return load(monkeypatch, SYSTEM="spaces")


def reconstruct(
    source, *, out, progress, model, config, max_images, save_initial, weights
):
    """The output folder of a run of two photos, in place of the engine's."""
    assert model == "pi4" and max_images == 40 and save_initial
    assert config == {
        "camera": {"model": "PINHOLE", "sharing": "auto"},
        "ba": {"loss": "gnc"},
    }
    names = sorted(p.name for p in source.iterdir())
    progress(f"Read {len(names)} photos")
    options = pycolmap.SyntheticDatasetOptions(num_rigs=2, num_points3D=20)
    scene = pycolmap.synthesize_dataset(options)
    for i, image in enumerate(scene.images.values()):
        image.name = names[i % len(names)]
    for folder in (out, out / "initial"):
        (folder / "sparse/0").mkdir(parents=True)
        (folder / "depth").mkdir()
        scene.write(folder / "sparse/0")
        rows = [np.r_[np.eye(3).ravel(), 0, 0, i] for i in range(len(names))]
        np.savez(folder / "poses.npz", names=names, world_from_cam=rows)
        for name in names:
            np.save(folder / "depth" / f"{name}.npy", np.ones((8, 8)))
        images = {name: {"registered": True} for name in names}
        metrics = {"registered": len(names), "total": len(names), "images": images}
        metrics |= {"camera_splits": [], "fused_points": None}
        (folder / "metrics.json").write_text(json.dumps(metrics))
        settings = {"orientation": {"turned": []}, "model": model}
        (folder / "settings.json").write_text(json.dumps(settings))
        (folder / "timings.json").write_text("{}")


def request(module, root, *names):
    source = [archive(root, *names)] if names else None
    settings = "pi4", "gnc", 40, "auto", None, "PINHOLE"
    return module.run(source, *settings, weights=root, root=root)


@pytest.fixture
def root(tmp_path):
    for name in ("runs", "results"):
        (tmp_path / name).mkdir()
    return tmp_path


def test_space_run(space, root, monkeypatch):
    """The Space's path from the button to the files: only the reconstruction is in the
    GPU call, whose worker process hands back text."""
    monkeypatch.setattr(space, "reconstruct", reconstruct)
    seen = []
    for step in request(space, root, "a.jpg", "b.jpg"):
        seen.append(step)
        if isinstance(step[2], str):
            assert Path(step[2]).stat().st_size
            assert Path(step[4]).stat().st_size and len(step[3]) == 2
    assert "Read 2 photos" in seen[-1][0]
    assert seen[-1][1].startswith("Registered 2 of 2 images")
    assert len(GPU_CALLS) == 1 and 0 < GPU_CALLS[0] <= 80 and GPU_SIZES == ["large"]
    assert not list((root / "runs").iterdir()) and not list(
        (root / "results").iterdir()
    )


def test_space_many_photos(space, root, monkeypatch):
    """More photos than half a card holds run on a whole one."""
    monkeypatch.setattr(space, "reconstruct", reconstruct)
    monkeypatch.setattr(space, "HALF_CARD", 1)
    *_, last = request(space, root, "a.jpg", "b.jpg")
    assert last[1].startswith("Registered 2 of 2 images") and GPU_SIZES == ["xlarge"]


def test_space_refusal(space, root, monkeypatch):
    def refuse(*_, **__):
        raise ValueError("No overlap")

    monkeypatch.setattr(space, "reconstruct", refuse)
    *_, last = request(space, root, "a.jpg", "b.jpg")
    assert last[1] == "Refused. No overlap"
    assert not list((root / "runs").iterdir())


def test_space_timeout(space, root, monkeypatch):
    """A GPU call that ends at its time limit raises through the page, which by then
    shows no result of an earlier run."""

    def aborted(*_):
        yield "Read 2 photos"
        raise RuntimeError("GPU task aborted")

    monkeypatch.setattr(space, "on_gpu", aborted)
    seen = []
    with pytest.raises(RuntimeError, match="aborted"):
        seen.extend(request(space, root, "a.jpg", "b.jpg"))
    assert seen[0][1:] == ("", None, [], None)
    assert not list((root / "runs").iterdir())


def test_space_page_closed(space, root, monkeypatch):
    """A page closed during a run stops the run, which would hold the visitor's GPU
    time, and its files go."""
    stopped = threading.Event()

    def endless(*_, progress, **__):
        try:
            while True:
                progress("Working")
                time.sleep(0.01)
        finally:
            stopped.set()

    monkeypatch.setattr(space, "reconstruct", endless)
    run = request(space, root, "a.jpg", "b.jpg")
    assert next(run)[2] is None and "Working" in next(run)[0]
    run.close()
    assert stopped.is_set() and not list((root / "runs").iterdir())


@pytest.mark.parametrize("on_space", [False, True])
def test_address(tmp_path, monkeypatch, on_space):
    """The Space listens for its proxy and fetches its weights. The local command, also
    with a Space's ID exported, listens on this machine only and stays offline."""
    module = load(monkeypatch, **({"SYSTEM": "spaces"} if on_space else {}))
    launched, fetched = {}, []
    monkeypatch.setattr(module, "prepare", lambda: fetched.append(1) or tmp_path)
    assert os.environ.get("HF_HUB_OFFLINE") == (None if on_space else "1")
    page = module.page

    def recorded(*args):
        blocks = page(*args)
        blocks.launch = lambda **kwargs: launched.update(kwargs)
        return blocks

    monkeypatch.setattr(module, "page", recorded)
    monkeypatch.setattr(sys, "argv", ["app.py", "--work", str(tmp_path)])
    before = signal.getsignal(signal.SIGTERM)
    try:
        module.main()
    finally:
        signal.signal(signal.SIGTERM, before)
    assert launched["server_name"] == ("0.0.0.0" if on_space else "127.0.0.1")
    assert launched["share"] is False and bool(fetched) == on_space
