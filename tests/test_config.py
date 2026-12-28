# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Camera sharing for video and sequential photos."""

import pytest

from dmap.config import load
from dmap.pipeline.resolution import CameraOptions


@pytest.mark.parametrize("video", [False, True])
def test_colmap_model_supplies_frame_cameras(tmp_path, video):
    (tmp_path / "cameras.txt").write_text(
        "1 PINHOLE 640 480 500 500 320 240\n2 PINHOLE 640 480 600 600 320 240\n"
    )
    (tmp_path / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 2 a.png\n\n2 1 0 0 0 1 0 0 1 b.png\n\n"
    )
    flags = {} if video else {"--sequential": True}
    cfg = load(flags={**flags, "--intrinsics": tmp_path}, video=video)
    headers = {name: ((640, 480), ()) for name in ("a.png", "b.png")}
    photos, _, known = CameraOptions.from_config(cfg.camera).configure(headers)
    assert photos.labels == [1, 0]
    assert known[:, 0].tolist() == [500, 600]


def test_video_cameras_txt_keeps_single_camera_default(tmp_path):
    path = tmp_path / "cameras.txt"
    path.write_text("1 PINHOLE 640 480 500 500 320 240\n")
    assert load(flags={"--intrinsics": path}, video=True).camera.sharing == "single"


def test_colmap_model_does_not_override_explicit_sharing(tmp_path):
    cfg = load(flags={"--intrinsics": tmp_path, "--cameras": "single"}, video=True)
    with pytest.raises(ValueError, match="use --cameras auto"):
        CameraOptions.from_config(cfg.camera).configure({})
