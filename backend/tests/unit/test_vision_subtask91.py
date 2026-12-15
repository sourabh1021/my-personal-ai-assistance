"""Unit tests for Phase 9 Subtask 9.1: Screenshot Capture & Screen Understanding."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.tool_registry import PermissionDeniedError, build_default_tool_registry
from security.permissions import PermissionManager
from vision.screenshot import (
    MonitorBounds,
    ScreenRegion,
    ScreenshotService,
    VisionCaptureError,
    compress_image_for_vision,
)
from vision.vision_provider import VisionProvider


def _make_fake_grabber():
    captured_boxes: list[tuple[int, int, int, int]] = []

    def _grab(left: int, top: int, width: int, height: int) -> Image.Image:
        captured_boxes.append((left, top, width, height))
        return Image.new("RGB", (width, height), color=(24, 110, 195))

    return _grab, captured_boxes


def _fake_monitors() -> list[MonitorBounds]:
    return [
        MonitorBounds(index=0, left=0, top=0, width=1920, height=1080, is_virtual=True),
        MonitorBounds(index=1, left=0, top=0, width=1920, height=1080, is_virtual=False),
    ]


def test_screenshot_service_full_window_region_and_history(tmp_path: Path) -> None:
    grab, boxes = _make_fake_grabber()
    svc = ScreenshotService(
        tmp_path,
        max_history=5,
        grabber=grab,
        monitors_fn=_fake_monitors,
        active_window_fn=lambda: ("VS Code", (100, 80, 1200, 800)),
    )

    full_rec = svc.capture(mode="full")
    assert full_rec.mode == "full"
    assert (full_rec.width, full_rec.height) == (1920, 1080)
    assert "image_url" in full_rec.to_public_dict()
    assert str(tmp_path) not in str(full_rec.to_public_dict())

    win_rec = svc.capture(mode="window")
    assert win_rec.mode == "window"
    assert win_rec.window_title == "VS Code"
    assert boxes[-1] == (100, 80, 1200, 800)

    # Region exceeding desktop bounds is safely clamped
    reg_rec = svc.capture(
        mode="region",
        region=ScreenRegion(x=1700, y=900, width=500, height=400),
    )
    assert reg_rec.mode == "region"
    assert boxes[-1] == (1700, 900, 220, 180)

    assert len(svc.list_screenshots()) == 3
    assert svc.delete_screenshot(win_rec.id) is True
    assert len(svc.list_screenshots()) == 2
    assert svc.clear_history() == 2
    assert svc.list_screenshots() == []


def test_screenshot_service_rejects_invalid_region_and_path_traversal(tmp_path: Path) -> None:
    grab, _ = _make_fake_grabber()
    svc = ScreenshotService(tmp_path, grabber=grab, monitors_fn=_fake_monitors)

    with pytest.raises(VisionCaptureError):
        svc.capture(mode="region", region=None)

    with pytest.raises(VisionCaptureError):
        svc.capture(mode="region", region=ScreenRegion(x=0, y=0, width=10, height=10))

    with pytest.raises(VisionCaptureError):
        svc.get_record("../secret")


def test_compress_image_resizes_large_and_upscales_tiny_inputs() -> None:
    large_buf = io.BytesIO()
    Image.new("RGB", (2560, 1440), color=(10, 40, 90)).save(large_buf, format="PNG")
    compressed, meta = compress_image_for_vision(large_buf.getvalue(), max_edge=1280)
    assert meta["width"] == 1280
    assert meta["height"] == 720
    assert len(compressed) > 0

    tiny_buf = io.BytesIO()
    Image.new("RGB", (12, 16), color=(200, 20, 20)).save(tiny_buf, format="PNG")
    _, tiny_meta = compress_image_for_vision(tiny_buf.getvalue())
    assert tiny_meta["width"] >= 32
    assert tiny_meta["height"] >= 32


@pytest.mark.asyncio
async def test_vision_provider_verify_analyze_and_error_translation() -> None:
    class _FakeVisionSdk:
        def __init__(self, *, fail: Exception | None = None) -> None:
            self._fail = fail
            self.seen_models: list[str] = []
            self.models = SimpleNamespace(list=self._list)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _list(self):
            return SimpleNamespace(
                data=[
                    SimpleNamespace(id="openai/gpt-oss-120b"),
                    SimpleNamespace(id="qwen/qwen3.8-27b"),
                ]
            )

        def _create(self, **kwargs):
            self.seen_models.append(kwargs["model"])
            if self._fail is not None:
                raise self._fail
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="VS Code is open showing main.py.")
                    )
                ]
            )

    sdk = _FakeVisionSdk()
    provider = VisionProvider(
        api_key="gsk_fake_key",
        preferred_model="meta-llama/llama-4-scout-17b-16e-instruct",
        client_factory=lambda **_: sdk,
    )
    st = await provider.verify()
    assert st.verified is True
    assert st.active_model == "qwen/qwen3.8-27b"

    img_buf = io.BytesIO()
    Image.new("RGB", (100, 80), color=(30, 80, 160)).save(img_buf, format="PNG")
    res = await provider.analyze_image(img_buf.getvalue(), "What application is open?")
    assert res.success is True
    assert "VS Code" in res.answer
    assert res.model_used == "qwen/qwen3.8-27b"

    timeout_provider = VisionProvider(
        api_key="gsk_fake_key",
        client_factory=lambda **_: _FakeVisionSdk(fail=TimeoutError("timed out")),
    )
    timeout_res = await timeout_provider.analyze_image(img_buf.getvalue(), "Describe screen")
    assert timeout_res.success is False
    assert timeout_res.error_code == "timeout"

    unconfigured = VisionProvider(api_key="")
    unconf_res = await unconfigured.analyze_image(img_buf.getvalue(), "Describe screen")
    assert unconf_res.success is False
    assert unconf_res.error_code == "not_configured"


@pytest.mark.asyncio
async def test_intent_recognizer_screen_understanding_and_capture_rules() -> None:
    recognizer = IntentRecognizer()

    for phrase in (
        "Jarvis, look at my screen.",
        "What application is currently open?",
        "Explain this error.",
        "Summarize what is visible on my screen.",
        "What should I click next?",
    ):
        res = await recognizer.recognize(phrase)
        assert res.intent == IntentType.IMAGE_ANALYSIS, phrase

    shot = await recognizer.recognize("Take a screenshot.")
    assert shot.intent == IntentType.SCREENSHOT
    assert shot.parameters["mode"] == "full"

    win_shot = await recognizer.recognize("Capture active window screenshot.")
    assert win_shot.intent == IntentType.SCREENSHOT
    assert win_shot.parameters["mode"] == "window"


@pytest.mark.asyncio
async def test_tool_registry_enforces_sensitive_permission_on_screen_tools(tmp_path: Path) -> None:
    grab, _ = _make_fake_grabber()
    svc = ScreenshotService(tmp_path, grabber=grab, monitors_fn=_fake_monitors)

    class _FakeSdk:
        def __init__(self) -> None:
            self.models = SimpleNamespace(
                list=lambda: SimpleNamespace(data=[SimpleNamespace(id="qwen/qwen3.8-27b")])
            )
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="Terminal open."))]
                    )
                )
            )

    provider = VisionProvider(api_key="gsk_fake", client_factory=lambda **_: _FakeSdk())
    perms = PermissionManager()
    registry = build_default_tool_registry(
        permissions=perms,
        screenshot_service=svc,
        vision_provider=provider,
    )

    # Default policy is ASK -> must refuse unconfirmed silent screen capture
    with pytest.raises(PermissionDeniedError):
        await registry.execute("screenshot_capture", {"mode": "full"}, user_confirmed=False)
    assert len(svc.list_screenshots()) == 0

    # Confirmed execution succeeds and records screenshot
    res = await registry.execute("screenshot_capture", {"mode": "full"}, user_confirmed=True)
    assert res.success is True
    assert len(svc.list_screenshots()) == 1

    ana_res = await registry.execute(
        "image_analyze",
        {"query": "What is visible?"},
        user_confirmed=True,
    )
    assert ana_res.success is True
    assert "Terminal open." in ana_res.message
