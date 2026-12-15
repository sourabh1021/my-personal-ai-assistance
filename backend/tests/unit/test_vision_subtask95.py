"""Unit tests for Phase 9 Subtask 9.5: Webcam Vision, YuNet Face Detection & Tracking."""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path

import numpy as np
import pytest

from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.tool_registry import PermissionDeniedError, build_default_tool_registry
from config import Settings
from security.permissions import PermissionManager
from vision.face_detection import (
    DetectedFace,
    EphemeralFaceTracker,
    FaceDetectionError,
    FaceDetectionService,
)
from vision.webcam import CameraDeviceInfo, WebcamError, WebcamService


def _fake_yunet_outputs(
    faces_spec: list[tuple[float, float, float, float, float]],
) -> dict[str, np.ndarray]:
    """Build synthetic YuNet ONNX dictionary tensors on stride 8 for deterministic tests."""
    outs: dict[str, np.ndarray] = {}
    for stride in (8, 16, 32):
        n = (640 // stride) * (640 // stride)
        outs[f"cls_{stride}"] = np.zeros((1, n, 1), dtype=np.float32)
        outs[f"obj_{stride}"] = np.zeros((1, n, 1), dtype=np.float32)
        outs[f"bbox_{stride}"] = np.zeros((1, n, 4), dtype=np.float32)
        outs[f"kps_{stride}"] = np.zeros((1, n, 10), dtype=np.float32)

    for idx, (cx, cy, w, h, score) in enumerate(faces_spec):
        anchor = idx * 10
        gx = anchor % 80
        gy = anchor // 80
        outs["cls_8"][0, anchor, 0] = score
        outs["obj_8"][0, anchor, 0] = score
        outs["bbox_8"][0, anchor, 0] = (cx / 8.0) - gx
        outs["bbox_8"][0, anchor, 1] = (cy / 8.0) - gy
        outs["bbox_8"][0, anchor, 2] = math.log(max(w, 8.0) / 8.0)
        outs["bbox_8"][0, anchor, 3] = math.log(max(h, 8.0) / 8.0)
    return outs


class _FakeCapture:
    def __init__(self, frames: list[np.ndarray] | None = None, *, opened: bool = True) -> None:
        self._opened = opened
        self.released = False
        self._frames = frames or [np.zeros((480, 640, 3), dtype=np.uint8)]
        self._idx = 0

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def get(self, prop_id: int) -> float:
        return 640.0 if prop_id == 3 else 480.0

    def read(self):
        if self.released:
            return False, None
        frame = self._frames[self._idx % len(self._frames)]
        self._idx += 1
        return True, frame.copy()

    def release(self) -> None:
        self.released = True


def test_yunet_face_detector_decodes_multiple_faces_and_handles_missing_model(
    tmp_path: Path,
) -> None:
    missing = FaceDetectionService(tmp_path / "empty_models")
    assert missing.model_available is False
    with pytest.raises(FaceDetectionError):
        missing.detect_frame(np.zeros((240, 320, 3), dtype=np.uint8))

    outputs = _fake_yunet_outputs(
        [
            (180.0, 200.0, 90.0, 110.0, 0.92),
            (460.0, 210.0, 85.0, 105.0, 0.87),
        ]
    )
    detector = FaceDetectionService(
        tmp_path, runner=lambda _inp, dev: (outputs, f"Mock({dev})")
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    faces, provider, _ms = detector.detect_frame(frame, score_threshold=0.6)
    assert provider == "Mock(auto)"
    assert len(faces) == 2
    assert faces[0].confidence >= 0.85
    assert faces[0].bbox_xyxy[2] > faces[0].bbox_xyxy[0]
    assert faces[0].frame_region == "middle-left"
    assert faces[1].frame_region == "middle-right"


def test_ephemeral_face_tracker_maintains_and_expires_temporary_ids() -> None:
    tracker = EphemeralFaceTracker(expiry_seconds=0.4)
    f1 = DetectedFace(
        track_id=None,
        bbox_xyxy=[100, 100, 200, 220],
        normalized_xyxy=[0.15, 0.2, 0.31, 0.45],
        confidence=0.9,
        center=[150, 160],
        normalized_center=[0.23, 0.33],
        frame_region="top-left",
    )
    f2 = DetectedFace(
        track_id=None,
        bbox_xyxy=[380, 120, 480, 240],
        normalized_xyxy=[0.59, 0.25, 0.75, 0.5],
        confidence=0.88,
        center=[430, 180],
        normalized_center=[0.67, 0.37],
        frame_region="middle-right",
    )

    t0 = 100.0
    out1 = tracker.update([f1, f2], frame_width=640, frame_height=480, now=t0)
    assert [f.track_id for f in out1] == [1, 2]

    # Slightly shifted face #1 keeps track ID 1; face #2 temporarily absent
    f1_moved = DetectedFace(
        track_id=None,
        bbox_xyxy=[112, 108, 212, 228],
        normalized_xyxy=[0.17, 0.22, 0.33, 0.47],
        confidence=0.91,
        center=[162, 168],
        normalized_center=[0.25, 0.35],
        frame_region="middle-left",
    )
    out2 = tracker.update([f1_moved], frame_width=640, frame_height=480, now=t0 + 0.15)
    assert [f.track_id for f in out2] == [1]

    # After expiry > 0.4s without sightings, track #2 expires and new face gets ID #3
    out3 = tracker.update([f2], frame_width=640, frame_height=480, now=t0 + 0.7)
    assert out3[0].track_id == 3

    tracker.reset()
    assert tracker.active_track_ids(now=t0 + 0.8) == []


@pytest.mark.asyncio
async def test_webcam_service_discovery_start_stop_queue_and_shutdown(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "face_detection_yunet_2023mar.onnx").write_bytes(b"mock")

    outputs = _fake_yunet_outputs([(320.0, 240.0, 100.0, 120.0, 0.91)])
    detector = FaceDetectionService(models_dir, runner=lambda _i, _d: (outputs, "MockCPU"))

    # No-camera discovery & invalid index rejection
    no_cam_svc = WebcamService(detector, probe_fn=lambda: [], capture_factory=lambda *_: None)
    assert no_cam_svc.discover_devices() == []
    with pytest.raises(WebcamError):
        no_cam_svc.start(device_index=-1)
    with pytest.raises(WebcamError):
        no_cam_svc.start(device_index=0)

    fake_cap = _FakeCapture()
    svc = WebcamService(
        detector,
        probe_fn=lambda: [CameraDeviceInfo(0, "Mock USB Cam", "DSHOW", 640, 480)],
        capture_factory=lambda _i, _w, _h: fake_cap,
    )
    svc.bind_loop(asyncio.get_running_loop())

    # Off by default; snapshot must reject while inactive
    assert svc.status()["active"] is False
    with pytest.raises(WebcamError):
        svc.latest_snapshot()

    started = svc.start(device_index=0, target_fps=15)
    assert started["active"] is True
    assert started["device_name"] == "Mock USB Cam"

    # Wait briefly for worker loop to detect 1 face
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and svc.status()["face_count"] == 0:
        await asyncio.sleep(0.05)

    snap = svc.latest_snapshot()
    assert snap["face_present"] is True
    assert snap["face_count"] == 1
    assert snap["active_track_ids"] == [1]
    assert len(snap["frame_jpeg_b64"]) > 100

    # Stop & shutdown immediately release capture handle and wipe tracks/frames
    stopped = svc.stop()
    assert stopped["active"] is False
    assert fake_cap.released is True
    with pytest.raises(WebcamError):
        svc.latest_snapshot()


@pytest.mark.asyncio
async def test_webcam_tool_registry_permissions_and_voice_intents(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "face_detection_yunet_2023mar.onnx").write_bytes(b"mock")
    detector = FaceDetectionService(
        models_dir, runner=lambda _i, _d: (_fake_yunet_outputs([]), "MockCPU")
    )
    fake_cap = _FakeCapture()
    webcam = WebcamService(
        detector,
        probe_fn=lambda: [CameraDeviceInfo(0, "Mock USB Cam", "DSHOW", 640, 480)],
        capture_factory=lambda _i, _w, _h: fake_cap,
    )

    perms = PermissionManager()
    reg = build_default_tool_registry(perms, webcam_service=webcam)

    # Starting webcam requires confirmation; stopping is immediate
    with pytest.raises(PermissionDeniedError):
        await reg.execute("camera_capture", {"action": "start"}, user_confirmed=False)

    start_res = await reg.execute("camera_capture", {"action": "start"}, user_confirmed=True)
    assert start_res.success is True
    assert webcam.status()["active"] is True

    stop_res = await reg.execute("webcam_stop", {}, user_confirmed=False)
    assert stop_res.success is True
    assert webcam.status()["active"] is False
    assert fake_cap.released is True

    face_off = await reg.execute("face_detect", {}, user_confirmed=True)
    assert face_off.success is False
    assert "off" in face_off.message.lower()

    recognizer = IntentRecognizer()
    assert (await recognizer.recognize("Start webcam.")).intent == IntentType.CAMERA
    assert (await recognizer.recognize("Turn on camera vision.")).intent == IntentType.CAMERA
    assert (await recognizer.recognize("Stop webcam.")).intent == IntentType.WEBCAM_STOP
    assert (await recognizer.recognize("Turn off camera.")).intent == IntentType.WEBCAM_STOP
    assert (await recognizer.recognize("Detect faces.")).intent == IntentType.FACE_DETECT
    assert (
        await recognizer.recognize("How many people are in front of the camera?")
    ).intent == IntentType.FACE_DETECT
    # Unrelated question must NOT trigger webcam activation
    assert (await recognizer.recognize("What is a DSLR camera?")).intent == IntentType.CHAT


def test_real_yunet_model_detects_face_on_character_reference() -> None:
    """Verify real local YuNet ONNX model detects a face on main.png."""
    import cv2

    settings = Settings()
    detector = FaceDetectionService(
        settings.vision_models_dir, default_device=settings.detection_device
    )
    ref = Path(r"d:\python\jarvis 3.0\frontend\public\models\jarvis-reference\main.png")
    if not (detector.model_available and ref.exists()):
        pytest.skip("YuNet ONNX model or reference image missing.")

    frame = cv2.imread(str(ref))
    faces, exec_prov, infer_ms = detector.detect_frame(frame, score_threshold=0.6)
    assert len(faces) >= 1
    assert exec_prov in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
    assert infer_ms >= 0.0
