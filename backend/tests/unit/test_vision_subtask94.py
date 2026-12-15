"""Unit tests for Phase 9 Subtask 9.4: Local Object Detection & Scene Recognition."""

from __future__ import annotations

import asyncio
import io
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.tool_registry import PermissionDeniedError, build_default_tool_registry
from config import Settings
from security.permissions import PermissionManager
from vision.image_understanding import ImageUnderstandingService
from vision.object_detection import (
    COORDINATE_CONVENTION,
    ObjectDetectionError,
    ObjectDetectionService,
    resolve_ort_providers,
)
from vision.scene_recognition import SceneRecognitionError, SceneRecognitionService
from vision.screenshot import MonitorBounds, ScreenshotService
from vision.vision_provider import VisionProvider


def _png_bytes(size: tuple[int, int] = (640, 640), color=(35, 95, 165)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _copy_coco_labels(dst_dir: Path) -> None:
    src = Path(r"d:\python\jarvis 3.0\data\models\vision\coco_classes.txt")
    if src.exists():
        (dst_dir / "coco_classes.txt").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        (dst_dir / "coco_classes.txt").write_text("person\nbicycle\ncar\n", encoding="utf-8")


def _fake_yolox_tensor(
    boxes_spec: list[tuple[int, float, float, float, float, float]],
) -> np.ndarray:
    """Build (1, 8400, 85) YOLOX raw grid predictions for stride-8 anchors cleanly."""
    out = np.zeros((1, 8400, 85), dtype=np.float32)
    for idx, (cls_id, cx, cy, w, h, conf) in enumerate(boxes_spec):
        anchor = idx * 4
        gx = anchor % 80
        gy = anchor // 80
        out[0, anchor, 0] = (cx / 8.0) - gx
        out[0, anchor, 1] = (cy / 8.0) - gy
        out[0, anchor, 2] = math.log(max(w, 8.0) / 8.0)
        out[0, anchor, 3] = math.log(max(h, 8.0) / 8.0)
        out[0, anchor, 4] = conf
        out[0, anchor, 5 + cls_id] = 1.0
    return out


def test_resolve_ort_providers_enforces_gpu_preference_without_silent_cpu_fallback(
    monkeypatch,
) -> None:
    import vision.object_detection as od_mod

    monkeypatch.setattr(od_mod.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert resolve_ort_providers("cpu") == (["CPUExecutionProvider"], "CPUExecutionProvider")
    assert resolve_ort_providers("auto") == (["CPUExecutionProvider"], "CPUExecutionProvider")

    with pytest.raises(ObjectDetectionError):
        resolve_ort_providers("gpu")


def test_detection_boxes_threshold_filtering_counting_and_deletion(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    _copy_coco_labels(models_dir)

    # Box 0: person (cls 0, conf 0.90), Box 1: chair=56 (conf 0.72), Box 2: cup=41 (conf 0.35)
    raw_tensor = _fake_yolox_tensor(
        [
            (0, 200.0, 220.0, 120.0, 240.0, 0.90),
            (56, 460.0, 320.0, 90.0, 110.0, 0.72),
            (41, 100.0, 480.0, 40.0, 50.0, 0.35),
        ]
    )

    svc = ObjectDetectionService(
        tmp_path / "captures",
        models_dir,
        session_runner=lambda _inp, dev: (raw_tensor, f"Mock({dev})"),
    )

    img = _png_bytes((640, 640))
    rec = svc.detect_bytes(img, source_name="room.png", confidence_threshold=0.5, device="cpu")
    assert rec.coordinate_convention == COORDINATE_CONVENTION
    assert rec.execution_provider == "Mock(cpu)"
    assert rec.total_count == 2  # Cup (0.35) filtered below 0.50
    assert rec.counts_by_class == {"chair": 1, "person": 1}
    assert rec.detections[0].object_index == 1
    assert rec.detections[0].class_name == "person"
    assert len(rec.detections[0].bbox_xyxy) == 4
    assert rec.detections[0].bbox_xyxy[2] > rec.detections[0].bbox_xyxy[0]

    # Annotated preview saved cleanly inside detections/ and readable as PNG
    png_out = svc.get_annotated_png(rec.id)
    assert png_out.startswith(b"\x89PNG\r\n\x1a\n")

    # Class filtering limits output to requested class
    filtered = svc.detect_bytes(img, confidence_threshold=0.2, class_filter=["cup"])
    assert filtered.total_count == 1
    assert filtered.counts_by_class == {"cup": 1}

    # Invalid image rejected cleanly
    with pytest.raises(ObjectDetectionError):
        svc.detect_bytes(b"corrupt-bytes")

    # Deletion removes preview PNG
    assert svc.delete_result(rec.id) is True
    with pytest.raises(ObjectDetectionError):
        svc.get_record(rec.id)


def test_scene_recognition_missing_model_uncertain_and_predictions(tmp_path: Path) -> None:
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    missing_svc = SceneRecognitionService(empty_models)
    missing_res = missing_svc.classify_bytes(_png_bytes((256, 256)))
    assert missing_res.success is False
    assert missing_res.error_code == "model_missing"

    models_dir = tmp_path / "scene_models"
    models_dir.mkdir()
    labels_src = Path(r"d:\python\jarvis 3.0\data\models\vision\categories_places365.txt")
    (models_dir / "categories_places365.txt").write_text(
        labels_src.read_text(encoding="utf-8"), encoding="utf-8"
    )
    # Create dummy .onnx marker so model_available is True with injected runner
    (models_dir / "resnet18_places365.onnx").write_bytes(b"onnx-placeholder")

    # High confidence on classroom index or exact label lookup
    lines = labels_src.read_text(encoding="utf-8").splitlines()
    classroom_idx = next(i for i, ln in enumerate(lines) if "/c/classroom " in ln)

    high_logits = np.full((1, 365), -5.0, dtype=np.float32)
    high_logits[0, classroom_idx] = 6.0
    svc = SceneRecognitionService(
        models_dir, runner=lambda _x, _d: (high_logits, "CPUExecutionProvider")
    )
    res = svc.classify_bytes(_png_bytes((320, 240)))
    assert res.success is True
    assert res.primary_scene == "Classroom"
    assert res.uncertain is False
    assert len(res.secondary_categories) == 4

    # Flat uniform logits -> uncertain flag raised honestly
    flat_logits = np.zeros((1, 365), dtype=np.float32)
    flat_svc = SceneRecognitionService(
        models_dir, runner=lambda _x, _d: (flat_logits, "CPUExecutionProvider")
    )
    flat_res = flat_svc.classify_bytes(_png_bytes((256, 256)))
    assert flat_res.success is True
    assert flat_res.uncertain is True

    with pytest.raises(SceneRecognitionError):
        svc.classify_bytes(b"invalid-img")


@pytest.mark.asyncio
async def test_concurrent_detection_and_tool_registry_intents(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    _copy_coco_labels(models_dir)
    (models_dir / "categories_places365.txt").write_text("/o/office 0\n" * 365, encoding="utf-8")
    (models_dir / "resnet18_places365.onnx").write_bytes(b"onnx")

    raw_tensor = _fake_yolox_tensor([(0, 120.0, 120.0, 80.0, 120.0, 0.85)])
    detector = ObjectDetectionService(
        tmp_path / "cap", models_dir, session_runner=lambda _i, _d: (raw_tensor, "MockCPU")
    )
    scene = SceneRecognitionService(
        models_dir, runner=lambda _i, _d: (np.ones((1, 365), np.float32), "MockCPU")
    )
    vp = VisionProvider(api_key="")
    img_svc = ImageUnderstandingService(tmp_path / "cap", vp)
    shots = ScreenshotService(
        tmp_path / "cap",
        grabber=lambda *_a: Image.new("RGB", (64, 64), (10, 20, 30)),
        monitors_fn=lambda: [MonitorBounds(0, 0, 0, 64, 64, True)],
    )

    # Concurrent calls run safely without corruption
    png = _png_bytes((320, 320))
    runs = await asyncio.gather(
        asyncio.to_thread(detector.detect_bytes, png),
        asyncio.to_thread(detector.detect_bytes, png),
        asyncio.to_thread(detector.detect_bytes, png),
    )
    assert len({r.id for r in runs}) == 3

    # Clear history before testing empty image prompt in ToolRegistry
    detector.clear_history()
    perms = PermissionManager()
    reg = build_default_tool_registry(
        perms,
        screenshot_service=shots,
        vision_provider=vp,
        image_understanding=img_svc,
        object_detector=detector,
        scene_recognizer=scene,
    )

    with pytest.raises(PermissionDeniedError):
        await reg.execute("object_detect", {}, user_confirmed=False)

    empty_res = await reg.execute("object_detect", {}, user_confirmed=True)
    assert empty_res.success is False
    assert "upload an image" in empty_res.message.lower()

    stored = img_svc.store_upload(filename="room.png", content_type="image/png", raw_bytes=png)
    ok_detect = await reg.execute("object_detect", {"image_id": stored.id}, user_confirmed=True)
    assert ok_detect.success is True
    assert "1 person" in ok_detect.message

    ok_count = await reg.execute(
        "object_count", {"target_class": "person", "image_id": stored.id}, user_confirmed=True
    )
    assert ok_count.success is True
    assert "Counted 1 'person'" in ok_count.message

    ok_scene = await reg.execute("scene_recognize", {"image_id": stored.id}, user_confirmed=True)
    assert ok_scene.success is True

    # Intents
    recognizer = IntentRecognizer()
    det_int = await recognizer.recognize("Detect objects in this image.")
    assert det_int.intent == IntentType.OBJECT_DETECT
    cnt = await recognizer.recognize("How many people are visible?")
    assert cnt.intent == IntentType.OBJECT_COUNT
    assert cnt.parameters["target_class"] == "person"
    assert (await recognizer.recognize("Count the chairs.")).parameters["target_class"] == "chair"
    assert (
        await recognizer.recognize("Find all laptops in this picture.")
    ).parameters["target_class"] == "laptop"
    assert (
        await recognizer.recognize("What kind of environment is this?")
    ).intent == IntentType.SCENE_RECOGNIZE


def test_real_local_onnx_models_detect_and_classify_character_image(tmp_path: Path) -> None:
    """Real non-mocked local ONNX inference check against installed pretrained models."""
    settings = Settings()
    detector = ObjectDetectionService(
        tmp_path, settings.vision_models_dir, default_device=settings.detection_device
    )
    scene = SceneRecognitionService(
        settings.vision_models_dir, default_device=settings.detection_device
    )
    ref = Path(r"d:\python\jarvis 3.0\frontend\public\models\jarvis-reference\main.png")
    if not (detector.model_available and scene.model_available and ref.exists()):
        pytest.skip("Pretrained ONNX vision models or main.png missing.")

    det_rec = detector.detect_bytes(
        ref.read_bytes(), source_name="main.png", confidence_threshold=0.5
    )
    assert det_rec.counts_by_class.get("person", 0) >= 1
    assert det_rec.execution_provider in (
        "DmlExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    )

    scene_res = scene.classify_bytes(ref.read_bytes())
    assert scene_res.success is True
    assert scene_res.confidence is not None
