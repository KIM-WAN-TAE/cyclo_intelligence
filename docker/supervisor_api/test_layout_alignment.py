import importlib.util
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest


MODULE_PATH = Path(__file__).resolve().with_name("layout_alignment.py")
SPEC = importlib.util.spec_from_file_location(
    "supervisor_api.layout_alignment_test_target",
    MODULE_PATH,
)
alignment = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = alignment
SPEC.loader.exec_module(alignment)


def _synthetic_scene(*, table_dy=0, board_dy=0):
    image = np.full((480, 640, 3), 155, dtype=np.uint8)
    cv2.line(image, (180, 132 + table_dy), (635, 106 + table_dy), (230, 230, 230), 5)
    cv2.rectangle(image, (250, 145 + board_dy), (470, 450 + board_dy), (175, 190, 205), -1)
    cv2.line(image, (240, 420 + board_dy), (470, 450 + board_dy), (35, 35, 35), 4)
    # High-texture robot-fixed anchor ROI.
    for y in range(220, 410, 20):
        for x in range(465, 630, 20):
            color = 25 if ((x + y) // 20) % 2 else 235
            cv2.rectangle(image, (x, y), (x + 12, y + 12), (color,) * 3, -1)
    return image


def test_identical_workspace_passes_all_geometry_gates():
    image = _synthetic_scene()

    result = alignment.analyze_alignment(
        image,
        image.copy(),
        alignment.REFERENCE_SPECS[alignment.REFERENCE_ID],
    )

    assert result["geometry_verdict"] == "PASS"
    assert result["metrics"]["camera"]["status"] == "PASS"
    assert result["metrics"]["table"]["status"] == "PASS"
    assert result["metrics"]["board"]["status"] == "PASS"
    assert set(result["views"]) == {"alpha", "edges", "live"}


def test_workspace_shift_fails_without_misclassifying_camera_anchor():
    reference = _synthetic_scene()
    live = _synthetic_scene(table_dy=-12, board_dy=-20)

    result = alignment.analyze_alignment(
        reference,
        live,
        alignment.REFERENCE_SPECS[alignment.REFERENCE_ID],
    )

    assert result["geometry_verdict"] == "FAIL"
    assert result["metrics"]["camera"]["status"] == "PASS"
    assert result["metrics"]["table"]["status"] == "FAIL"
    assert result["metrics"]["board"]["status"] == "FAIL"
    assert result["metrics"]["table"]["vertical_error_cm"] == pytest.approx(-2.4)
    assert result["metrics"]["board"]["vertical_error_cm"] == pytest.approx(
        result["metrics"]["board"]["vertical_error_px"] * 0.20
    )
    assert "Move the table toward the robot about 2.4 cm." in result["guidance"]


def test_wrong_camera_shape_makes_workspace_unknown():
    reference = _synthetic_scene()
    live = reference[:400, :].copy()

    result = alignment.analyze_alignment(
        reference,
        live,
        alignment.REFERENCE_SPECS[alignment.REFERENCE_ID],
    )

    assert result["geometry_verdict"] == "UNKNOWN"
    assert result["reason_code"] == "LIVE_SHAPE_MISMATCH"
    assert result["metrics"]["table"]["status"] == "UNKNOWN"


def test_geometry_only_receipt_requires_thirty_stable_samples(monkeypatch):
    reference = _synthetic_scene()
    manager = alignment.AlignmentManager()
    monkeypatch.setattr(alignment, "_load_reference", lambda _spec: reference.copy())
    session_id = manager.start(alignment.REFERENCE_ID)["session_id"]

    result = None
    for index in range(30):
        result = manager.sample(session_id, live=reference)
        if index < 29:
            assert result["overall_verdict"] == "UNKNOWN"

    assert result["overall_verdict"] == "PASS"
    assert result["stable_count"] == 30
    assert result["receipt"]["advisory_only"] is True
    assert result["receipt"]["geometry_only"] is True
    assert result["receipt"]["reference_sha256"] == alignment.REFERENCE_VIDEO_SHA256


def test_reference_catalog_offers_single_and_five_part_models():
    metadata = [
        alignment._reference_metadata(spec)
        for spec in alignment.REFERENCE_SPECS.values()
    ]

    assert [item["model_name"] for item in metadata] == [
        "OMX single-part model",
        "OMX five-part model",
    ]
    assert metadata[1]["reference_id"] == alignment.FIVE_PART_REFERENCE_ID
    assert metadata[1]["distance_estimate"] == {
        "vertical_cm_per_px": 0.20,
        "quality": "approximate",
    }
    assert metadata[0]["package_path"].endswith(
        "/layout_reference_models/task_000388_ep1_seg4_head_v1"
    )


def test_reference_package_registration_validates_and_adds_model(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    video = workspace / "rosbag2" / "custom" / "cam_head.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"test reference video")
    package_root = tmp_path / "reference_models"
    package = package_root / "custom_head_v1"
    package.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "reference_id": "custom_head_v1",
        "model_name": "Custom operator reference",
        "task": "Task_Custom",
        "episode": 2,
        "segment": "2_0",
        "camera": "head",
        "topic": alignment.HEAD_TOPIC,
        "video_relative_path": "rosbag2/custom/cam_head.mp4",
        "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        "frame_time_s": 2.5,
        "width": 640,
        "height": 480,
        "anchor_roi": [455, 210, 640, 420],
        "vertical_cm_per_px": 0.2,
    }
    (package / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv("CYCLO_LAYOUT_WORKSPACE_ROOT", str(workspace))
    monkeypatch.setenv("CYCLO_LAYOUT_REFERENCE_ROOTS", str(package_root))
    loaded = []
    monkeypatch.setattr(
        alignment,
        "_load_reference",
        lambda spec: loaded.append(spec) or _synthetic_scene(),
    )

    try:
        metadata = alignment.register_reference_package(str(package))

        assert metadata["reference_id"] == "custom_head_v1"
        assert metadata["package_path"] == str(package.resolve())
        assert metadata["available"] is True
        assert loaded[0].video_sha256 == manifest["video_sha256"]
        assert alignment.REFERENCE_SPECS["custom_head_v1"].frame_time_s == 2.5
    finally:
        with alignment._reference_specs_lock:
            alignment.REFERENCE_SPECS.pop("custom_head_v1", None)
        alignment._reference_cache.pop("custom_head_v1", None)


def test_reference_package_registration_rejects_path_outside_allowed_root(
    tmp_path,
    monkeypatch,
):
    allowed_root = tmp_path / "allowed"
    outside_package = tmp_path / "outside" / "reference"
    allowed_root.mkdir()
    outside_package.mkdir(parents=True)
    monkeypatch.setenv("CYCLO_LAYOUT_REFERENCE_ROOTS", str(allowed_root))

    with pytest.raises(ValueError, match="must be under"):
        alignment.register_reference_package(str(outside_package))
