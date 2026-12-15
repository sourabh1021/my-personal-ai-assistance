"""Unit tests for Phase 9 Subtask 9.3: Advanced Image Understanding."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.tool_registry import PermissionDeniedError, build_default_tool_registry
from security.permissions import PermissionManager
from vision.image_understanding import (
    ImageUnderstandingError,
    ImageUnderstandingService,
)
from vision.screenshot import MonitorBounds, ScreenshotService
from vision.vision_provider import VisionProvider


def _img_bytes(fmt: str = "PNG", size: tuple[int, int] = (320, 240), color=(30, 120, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    return buf.getvalue()


class _FakeMultiVisionSdk:
    def __init__(self, *, reply: str = "", fail: Exception | None = None) -> None:
        self._reply = reply
        self._fail = fail
        self.calls: list[list[dict[str, object]]] = []
        self.models = SimpleNamespace(
            list=lambda: SimpleNamespace(data=[SimpleNamespace(id="qwen/qwen3.8-27b")])
        )
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs["messages"])
        if self._fail is not None:
            raise self._fail
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))]
        )


@pytest.mark.parametrize(
    ("filename", "mime", "fmt"),
    [
        ("photo.png", "image/png", "PNG"),
        ("photo.jpg", "image/jpeg", "JPEG"),
        ("photo.webp", "image/webp", "WEBP"),
        ("photo.bmp", "image/bmp", "BMP"),
        ("photo.tiff", "image/tiff", "TIFF"),
    ],
)
def test_image_upload_supports_formats_without_cloud_call(
    tmp_path: Path, filename: str, mime: str, fmt: str
) -> None:
    sdk = _FakeMultiVisionSdk(reply="Should not be called")
    vp = VisionProvider(api_key="gsk_fake", client_factory=lambda **_: sdk)
    svc = ImageUnderstandingService(tmp_path, vp, max_upload_bytes=1_000_000)

    rec = svc.store_upload(filename=filename, content_type=mime, raw_bytes=_img_bytes(fmt=fmt))
    assert rec.filename == filename
    assert (rec.width, rec.height) == (320, 240)
    assert "preview_url" in rec.to_public_dict()
    assert str(tmp_path) not in str(rec.to_public_dict())
    assert sdk.calls == []  # Strictly no automatic cloud upload on image load/store


def test_image_upload_rejects_invalid_corrupt_and_oversized_files(tmp_path: Path) -> None:
    vp = VisionProvider(api_key="")
    svc = ImageUnderstandingService(tmp_path, vp, max_upload_bytes=50_000)

    with pytest.raises(ImageUnderstandingError):
        svc.store_upload(
            filename="run.exe",
            content_type="application/octet-stream",
            raw_bytes=b"MZ",
        )

    with pytest.raises(ImageUnderstandingError):
        svc.store_upload(
            filename="broken.png",
            content_type="image/png",
            raw_bytes=b"\x89PNG\r\n\x1a\ncorrupt-payload",
        )

    with pytest.raises(ImageUnderstandingError):
        svc.store_upload(
            filename="too_big.png",
            content_type="image/png",
            raw_bytes=_img_bytes("PNG") + b"\x00" * 60_000,
        )


@pytest.mark.asyncio
async def test_image_understanding_modes_object_parsing_and_comparison(tmp_path: Path) -> None:
    # Verify object parsing keeps confidence=None when provider omits it
    obj_payload = json.dumps(
        {
            "summary": "A desk with a laptop and coffee mug.",
            "objects": [
                {
                    "name": "Laptop",
                    "location": "center",
                    "description": "Open aluminum laptop",
                    "confidence": None,
                },
                {
                    "name": "Coffee Mug",
                    "location": "bottom-right",
                    "description": "Ceramic white mug",
                },
            ],
        }
    )
    sdk = _FakeMultiVisionSdk(reply=obj_payload)
    vp = VisionProvider(api_key="gsk_fake", client_factory=lambda **_: sdk)
    svc = ImageUnderstandingService(tmp_path, vp)

    rec1 = svc.store_upload(
        filename="desk.png", content_type="image/png", raw_bytes=_img_bytes(size=(2400, 1200))
    )
    rec2 = svc.store_upload(
        filename="desk2.png", content_type="image/png", raw_bytes=_img_bytes(color=(210, 40, 40))
    )

    obj_out = await svc.analyze_bytes(
        svc.get_image_bytes(rec1.id), mode="objects", image_id=rec1.id
    )
    assert obj_out.success is True
    assert len(obj_out.objects) == 2
    assert obj_out.objects[0].name == "Laptop"
    assert obj_out.objects[0].confidence is None
    assert obj_out.objects[1].confidence is None
    assert obj_out.width == 1280  # Compressed proportionally before cloud call

    for mode, label in (
        ("describe", "- Main Subject: Blue canvas."),
        ("scene", "- Environment Category: Indoor studio."),
        ("chart_diagram", "- Type: Bar chart showing upward Q4 growth."),
        ("qa", "There is one laptop in the center."),
    ):
        sdk._reply = label
        out = await svc.analyze_bytes(
            svc.get_image_bytes(rec1.id),
            mode=mode,  # type: ignore[arg-type]
            question="Explain details",
        )
        assert out.success is True
        assert label[:12] in out.raw_answer

    # Multi-image comparison sends two image_url parts
    sdk._reply = "- Observable Differences: Primary is blue, secondary is red."
    cmp_out = await svc.compare_bytes(
        svc.get_image_bytes(rec1.id),
        svc.get_image_bytes(rec2.id),
        question="What changed?",
        primary_image_id=rec1.id,
    )
    assert cmp_out.success is True
    last_user_content = sdk.calls[-1][-1]["content"]
    image_parts = [
        p for p in last_user_content if isinstance(p, dict) and p.get("type") == "image_url"
    ]
    assert len(image_parts) == 2


@pytest.mark.asyncio
async def test_vision_provider_errors_timeouts_and_tool_permissions(tmp_path: Path) -> None:
    timeout_sdk = _FakeMultiVisionSdk(fail=TimeoutError("upstream timed out"))
    vp_timeout = VisionProvider(api_key="gsk_fake", client_factory=lambda **_: timeout_sdk)
    svc_timeout = ImageUnderstandingService(tmp_path, vp_timeout)
    out = await svc_timeout.analyze_bytes(_img_bytes(), mode="describe")
    assert out.success is False
    assert out.error_code == "timeout"

    # Empty image/screenshot state prompts user instead of silent screen capture
    ok_sdk = _FakeMultiVisionSdk(reply="A sunny park scene.")
    vp_ok = VisionProvider(api_key="gsk_fake", client_factory=lambda **_: ok_sdk)
    svc_ok = ImageUnderstandingService(tmp_path / "ok", vp_ok)
    shots = ScreenshotService(
        tmp_path / "shots",
        grabber=lambda *_a: Image.new("RGB", (64, 64), (0, 0, 0)),
        monitors_fn=lambda: [MonitorBounds(0, 0, 0, 64, 64, True)],
    )
    perms = PermissionManager()
    reg = build_default_tool_registry(
        perms, screenshot_service=shots, vision_provider=vp_ok, image_understanding=svc_ok
    )

    with pytest.raises(PermissionDeniedError):
        await reg.execute("image_describe", {"mode": "describe"}, user_confirmed=False)

    empty_res = await reg.execute("image_describe", {"mode": "describe"}, user_confirmed=True)
    assert empty_res.success is False
    assert "upload an image" in empty_res.message.lower()

    rec = svc_ok.store_upload(filename="park.png", content_type="image/png", raw_bytes=_img_bytes())
    ok_res = await reg.execute(
        "image_describe", {"image_id": rec.id, "mode": "scene"}, user_confirmed=True
    )
    assert ok_res.success is True
    assert "sunny park" in ok_res.message.lower()


@pytest.mark.asyncio
async def test_intent_recognizer_subtask93_phrases_preserve_91_rules() -> None:
    recognizer = IntentRecognizer()

    desc = await recognizer.recognize("Describe this image.")
    assert desc.intent == IntentType.IMAGE_DESCRIBE

    graph = await recognizer.recognize("Explain this graph.")
    assert graph.intent == IntentType.IMAGE_DESCRIBE
    assert graph.parameters["mode"] == "chart_diagram"

    qa = await recognizer.recognize("What is in this picture?")
    assert qa.intent == IntentType.IMAGE_QUESTION_ANSWER

    cmp_res = await recognizer.recognize("Compare these two screenshots.")
    assert cmp_res.intent == IntentType.IMAGE_COMPARE

    # Existing Subtask 9.1 phrase remains intact
    screen_err = await recognizer.recognize("Explain this error.")
    assert screen_err.intent == IntentType.IMAGE_ANALYSIS
