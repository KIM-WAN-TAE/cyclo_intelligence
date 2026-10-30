import json

import numpy as np

from cyclo_data.converter.depth_video import (
    discover_depth_bundles,
    quantize_depth_mm,
)
from cyclo_data.recorder.depth_format import MANIFEST_FORMAT_VERSION


def _bundle(tmp_path, camera, status="promoted", width=848, height=512):
    directory = tmp_path / "depth" / "0_0" / camera
    directory.mkdir(parents=True)
    (directory / "depth.mkv").touch()
    (directory / "timestamps.parquet").touch()
    (directory / "manifest.json").write_text(json.dumps({
        "format_version": MANIFEST_FORMAT_VERSION,
        "status": status,
        "camera_name": camera,
        "width": width,
        "height": height,
    }))


def test_depth_quantizer_preserves_zero_and_clips_to_12_bits():
    depth = np.array([[0, 500, 1_000, 10_000, 65_535]], dtype=np.uint16)

    quantized = quantize_depth_mm(
        depth,
        depth_min_m=0.0,
        depth_max_m=10.0,
        shift_m=3.5,
        use_log=True,
    )

    assert quantized.dtype == np.uint16
    assert quantized[0, 0] == 0
    assert quantized[0, -2] == 4095
    assert quantized[0, -1] == 4095
    assert np.all(np.diff(quantized[0]) >= 0)


def test_depth_discovery_selects_only_promoted_requested_cameras(tmp_path):
    _bundle(tmp_path, "head_depth")
    _bundle(tmp_path, "left_wrist_depth")
    _bundle(tmp_path, "right_wrist_depth", status="failed")

    bundles = discover_depth_bundles(
        tmp_path,
        segment_stem="0_0",
        selected_cameras=["left_wrist_depth"],
    )

    assert list(bundles) == ["left_wrist_depth"]
    assert bundles["left_wrist_depth"].width == 848
    assert bundles["left_wrist_depth"].height == 512
