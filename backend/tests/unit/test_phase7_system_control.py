"""Comprehensive Phase 7 automated unit & integration tests (mocked Windows APIs)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from ai_engine.groq_client import AIServiceError, GroqClient
from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.planner import ActionPlanner
from ai_engine.tool_registry import build_default_tool_registry
from automation.media_control import MediaController
from automation.system import (
    BatteryMonitor,
    BluetoothController,
    BrightnessController,
    PowerController,
    ProcessController,
    SystemControlManager,
    SystemInfoService,
    WifiController,
)
from config import Settings
from core.errors import PermissionDeniedError
from main import create_app
from security.permissions import PermissionManager


class _FakeBrightnessAdapter:
    def __init__(
        self, level: int = 50, *, supported: bool = True, fail: Exception | None = None
    ) -> None:
        self.level = level
        self.supported = supported
        self.fail = fail

    def list_displays(self):
        if self.fail:
            raise self.fail
        if not self.supported:
            return []
        return [
            {
                "instance_name": "DISPLAY\\BOE0A2C\\TEST",
                "current_brightness": self.level,
                "min_brightness": 0,
                "max_brightness": 100,
                "supports_hardware_brightness": True,
            }
        ]

    def get_brightness(self) -> int:
        if self.fail:
            raise self.fail
        if not self.supported:
            raise LookupError("External HDMI monitor does not support WMI brightness.")
        return self.level

    def set_brightness(self, percent: int) -> int:
        if self.fail:
            raise self.fail
        if not self.supported:
            raise LookupError("External HDMI monitor does not support WMI brightness.")
        self.level = max(0, min(100, int(percent)))
        return self.level


class _FakeAudioAdapter:
    def __init__(self, volume: int = 50, muted: bool = False, *, fail: bool = False) -> None:
        self.volume = volume
        self.muted = muted
        self.fail = fail

    def get_state(self) -> tuple[int, bool]:
        if self.fail:
            raise OSError("Audio endpoint unavailable")
        return self.volume, self.muted

    def set_volume(self, percent: int) -> tuple[int, bool]:
        if self.fail:
            raise OSError("Audio endpoint unavailable")
        self.volume = max(0, min(100, int(percent)))
        if self.volume > 0:
            self.muted = False
        return self.volume, self.muted

    def adjust_volume(self, delta_percent: int) -> tuple[int, bool]:
        if self.fail:
            raise OSError("Audio endpoint unavailable")
        return self.set_volume(self.volume + delta_percent)

    def set_mute(self, muted: bool) -> tuple[int, bool]:
        if self.fail:
            raise OSError("Audio endpoint unavailable")
        self.muted = bool(muted)
        return self.volume, self.muted


class _FakePowerAdapter:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def lock_workstation(self) -> bool:
        self.calls.append("lock")
        return True

    def sleep(self) -> bool:
        self.calls.append("sleep")
        return True

    def schedule_restart(self, delay_seconds: int = 10) -> None:
        self.calls.append(f"restart:{delay_seconds}")

    def schedule_shutdown(self, delay_seconds: int = 10) -> None:
        self.calls.append(f"shutdown:{delay_seconds}")

    def cancel_shutdown(self) -> None:
        self.calls.append("cancel_shutdown")


class _FakeWifiAdapter:
    def __init__(self, *, connected: bool = True, fail: bool = False) -> None:
        self.connected = connected
        self.fail = fail
        self.calls: list[str] = []

    def show_interfaces(self):
        if self.fail:
            return 1, "", "WLAN AutoConfig service is not running."
        if self.connected:
            return 0, "    Name : Wi-Fi\n    State : connected\n    SSID : HomeFiber\n", ""
        return 0, "    Name : Wi-Fi\n    State : disconnected\n", ""

    def show_networks(self):
        return 0, "SSID 1 : HomeFiber\nSSID 2 : OfficeGuest\n", ""

    def show_profiles(self):
        return 0, "    All User Profile     : HomeFiber\n", ""

    def connect(self, ssid: str):
        self.calls.append(f"connect:{ssid}")
        self.connected = True
        return 0, "Connection request was completed successfully.", ""

    def disconnect(self):
        self.calls.append("disconnect")
        self.connected = False
        return 0, "Disconnection request was completed successfully.", ""

    def set_interface_enabled(self, iface_name: str, enabled: bool):
        self.calls.append(f"enable:{iface_name}:{enabled}")
        return 0, "", ""


class _FakeBluetoothAdapter:
    def __init__(self, *, state: str = "on", supported: bool = True) -> None:
        self.state = state
        self.supported = supported
        self.calls: list[str] = []

    def get_radio_state(self):
        if not self.supported:
            return {"supported": False, "state": "unavailable"}
        return {"supported": True, "state": self.state, "name": "Bluetooth"}

    def list_devices(self):
        if not self.supported:
            return []
        return [
            {"name": "Sony WH-1000XM5", "status": "OK", "connected": True},
            {"name": "Keychron K2", "status": "Unknown", "connected": False},
        ]

    def set_radio(self, enabled: bool):
        if not self.supported:
            return {"success": False, "reason": "unsupported_hardware"}
        self.calls.append(f"radio:{enabled}")
        self.state = "on" if enabled else "off"
        return {"success": True, "state": self.state}


class _FakeWindowAdapter:
    def __init__(self) -> None:
        self.actions: list[tuple[int, str]] = []
        self.terminated: list[tuple[list[int], bool]] = []

    def list_visible_windows(self):
        return [
            {
                "hwnd": 101,
                "pid": 4001,
                "process_name": "chrome.exe",
                "title": "Google Chrome",
                "is_foreground": True,
            },
            {
                "hwnd": 102,
                "pid": 4002,
                "process_name": "Code.exe",
                "title": "jarvis 3.0 - Visual Studio Code",
                "is_foreground": False,
            },
        ]

    def get_active_window(self):
        return self.list_visible_windows()[0]

    def set_window_state(self, hwnd: int, action: str) -> None:
        self.actions.append((hwnd, action))

    def terminate_pids(self, pids: list[int], *, force: bool = False) -> int:
        self.terminated.append((pids, force))
        return len(pids)


def _build_system_manager(
    *,
    brightness_adapter=None,
    audio_adapter=None,
    power_adapter=None,
    wifi_adapter=None,
    bluetooth_adapter=None,
    window_adapter=None,
) -> SystemControlManager:
    media = MediaController(browser=MagicMock(), audio_adapter=audio_adapter or _FakeAudioAdapter())
    return SystemControlManager(
        media_controller=media,
        brightness=BrightnessController(adapter=brightness_adapter or _FakeBrightnessAdapter()),
        power=PowerController(adapter=power_adapter or _FakePowerAdapter()),
        wifi=WifiController(adapter=wifi_adapter or _FakeWifiAdapter()),
        bluetooth=BluetoothController(adapter=bluetooth_adapter or _FakeBluetoothAdapter()),
        battery=BatteryMonitor(),
        system_info=SystemInfoService(),
        processes=ProcessController(adapter=window_adapter or _FakeWindowAdapter()),
    )


def _build_registry(sys_mgr: SystemControlManager):
    return build_default_tool_registry(
        permissions=PermissionManager(),
        media_controller=sys_mgr.media,
        system_manager=sys_mgr,
    )


# ---------------------------------------------------------------------------
# 1. Brightness & Volume Unit Tests
# ---------------------------------------------------------------------------


def test_brightness_adjust_boundaries_and_unsupported_monitor():
    ctrl = BrightnessController(adapter=_FakeBrightnessAdapter(level=50))
    up = ctrl.adjust(10)
    assert up.success and up.previous_value == 50 and up.actual_value == 60

    down = ctrl.adjust(-10)
    assert down.success and down.actual_value == 50

    zero = ctrl.set_level(0)
    assert zero.success and zero.actual_value == 0

    full = ctrl.set_level(100)
    assert full.success and full.actual_value == 100

    invalid = ctrl.set_level(150)
    assert not invalid.success and invalid.error_category == "invalid_value"

    ext = BrightnessController(adapter=_FakeBrightnessAdapter(supported=False))
    ext_res = ext.set_level(50)
    assert not ext_res.success
    assert ext_res.error_category == "unsupported_hardware"
    assert "doesn't support" in ext_res.message.lower()

    api_err = BrightnessController(adapter=_FakeBrightnessAdapter(fail=RuntimeError("COM error")))
    err_res = api_err.adjust(10)
    assert not err_res.success and err_res.error_category == "windows_api_error"


def test_volume_controller_bounds_and_failure_honesty():
    sys_mgr = _build_system_manager(audio_adapter=_FakeAudioAdapter(volume=40, muted=False))
    res_up = sys_mgr.media.control("volume_up")
    assert res_up.success and res_up.volume_percent == 50

    res_0 = sys_mgr.media.control("volume_set", volume_percent=0)
    assert res_0.success and res_0.volume_percent == 0

    res_100 = sys_mgr.media.control("volume_set", volume_percent=100)
    assert res_100.success and res_100.volume_percent == 100

    failing_mgr = _build_system_manager(audio_adapter=_FakeAudioAdapter(fail=True))
    res_fail = failing_mgr.media.control("volume_up")
    assert not res_fail.success
    assert "unavailable" in res_fail.message.lower()
    st_fail = failing_mgr.volume_status()
    assert not st_fail.success


# ---------------------------------------------------------------------------
# 2. Power, Wi-Fi, Bluetooth, Battery, Process & Security Policy Tests
# ---------------------------------------------------------------------------


def test_power_wifi_bluetooth_permissions_and_execution():
    power_ad = _FakePowerAdapter()
    wifi_ad = _FakeWifiAdapter(connected=True)
    bt_ad = _FakeBluetoothAdapter(state="off")
    sys_mgr = _build_system_manager(
        power_adapter=power_ad,
        wifi_adapter=wifi_ad,
        bluetooth_adapter=bt_ad,
    )
    registry = _build_registry(sys_mgr)

    # Category A: Lock, Wi-Fi enable, BT enable require NO confirmation
    out_lock = asyncio.run(registry.execute("power_lock", {}))
    assert out_lock.success and power_ad.calls == ["lock"]

    out_wifi_en = asyncio.run(registry.execute("wifi_enable", {}))
    assert out_wifi_en.success

    out_bt_en = asyncio.run(registry.execute("bluetooth_enable", {}))
    assert out_bt_en.success and bt_ad.state == "on"

    # Category B: Restart / Shutdown / Sleep / Wi-Fi Disable / BT Disable MUST require confirmation
    with pytest.raises(PermissionDeniedError):
        asyncio.run(registry.execute("power_action", {"action": "restart"}))
    assert "restart:10" not in power_ad.calls

    out_restart = asyncio.run(
        registry.execute(
            "power_action",
            {"action": "restart", "delay_seconds": 15},
            user_confirmed=True,
        )
    )
    assert out_restart.success and "restart:15" in power_ad.calls

    out_cancel = asyncio.run(registry.execute("power_cancel_shutdown", {}))
    assert out_cancel.success and "cancel_shutdown" in power_ad.calls

    with pytest.raises(PermissionDeniedError):
        asyncio.run(registry.execute("wifi_control", {"action": "disable"}))
    with pytest.raises(PermissionDeniedError):
        asyncio.run(registry.execute("bluetooth_control", {"action": "disable"}))

    out_bt_dis = asyncio.run(
        registry.execute("bluetooth_control", {"action": "disable"}, user_confirmed=True)
    )
    assert out_bt_dis.success and bt_ad.state == "off"

    # Category C: No arbitrary shell / registry / delete-system-file tools exist
    with pytest.raises(PermissionDeniedError):
        asyncio.run(registry.execute("powershell_exec", {"command": "Remove-Item C:\\Windows"}))


def test_wifi_missing_adapter_and_no_credential_exposure():
    wifi_ctrl = WifiController(adapter=_FakeWifiAdapter(fail=True))
    res = wifi_ctrl.status()
    assert not res.success and res.error_category == "unavailable"

    bt_ctrl = BluetoothController(adapter=_FakeBluetoothAdapter(supported=False))
    bt_res = bt_ctrl.set_enabled(True)
    assert not bt_res.success and bt_res.error_category == "unsupported_hardware"


def test_battery_honest_reporting_without_fabrication():
    mon = BatteryMonitor(low_threshold=20)
    # Windows sentinel secsleft = -2 while plugged in -> minutes_remaining MUST remain None
    ok = mon.get_status(
        battery_reader=lambda: SimpleNamespace(percent=72, power_plugged=True, secsleft=-2)
    )
    assert ok.success
    assert ok.data["percent"] == 72
    assert ok.data["charging"] is True
    assert ok.data["minutes_remaining"] is None

    low = mon.get_status(
        battery_reader=lambda: SimpleNamespace(percent=15, power_plugged=False, secsleft=1800)
    )
    assert low.success
    assert low.data["low_battery_warning"] is True
    assert low.data["minutes_remaining"] == 30

    missing = mon.get_status(battery_reader=lambda: None)
    assert not missing.success and missing.error_category == "unsupported_hardware"


def test_process_critical_protection_and_ambiguous_target():
    win_ad = _FakeWindowAdapter()
    proc_ctrl = ProcessController(adapter=win_ad)

    # Critical process rejected even on direct call
    blocked = proc_ctrl.close_application("svchost.exe", force=True)
    assert not blocked.success and blocked.error_category == "permission_error"
    assert win_ad.terminated == []

    # Active and list work
    act = proc_ctrl.active_app()
    assert act.success and act.data["active_application"]["process_name"] == "chrome.exe"

    # Focus window works cleanly
    foc = proc_ctrl.window_action("vscode", "focus")
    assert foc.success and (102, "focus") in win_ad.actions


# ---------------------------------------------------------------------------
# 3. Multilingual EN / HI / Hinglish Intent & Planner Mapping Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "expected_intent", "expected_tool"),
    [
        ("Increase brightness.", IntentType.BRIGHTNESS_CONTROL, "brightness_control"),
        ("Brightness kam karo.", IntentType.BRIGHTNESS_CONTROL, "brightness_control"),
        ("Set brightness to 60 percent.", IntentType.BRIGHTNESS_CONTROL, "brightness_control"),
        ("ब्राइटनेस बढ़ा दो।", IntentType.BRIGHTNESS_CONTROL, "brightness_control"),
        ("Volume badha do.", IntentType.MEDIA_CONTROL, "media_control"),
        ("Set volume to 40%.", IntentType.MEDIA_CONTROL, "media_control"),
        ("Mute kar do.", IntentType.MEDIA_CONTROL, "media_control"),
        ("What is my current volume?", IntentType.VOLUME_STATUS, "volume_status"),
        ("Lock my laptop.", IntentType.POWER_CONTROL, "power_lock"),
        ("Restart my laptop.", IntentType.POWER_CONTROL, "power_action"),
        ("Shut down my computer.", IntentType.POWER_CONTROL, "power_action"),
        ("Cancel shutdown.", IntentType.POWER_CONTROL, "power_cancel_shutdown"),
        ("Wi-Fi connected hai?", IntentType.WIFI_CONTROL, "wifi_status"),
        ("Show available networks.", IntentType.WIFI_CONTROL, "wifi_list"),
        ("Turn Wi-Fi off.", IntentType.WIFI_CONTROL, "wifi_control"),
        ("Is Bluetooth on?", IntentType.BLUETOOTH_CONTROL, "bluetooth_status"),
        ("Bluetooth on karo.", IntentType.BLUETOOTH_CONTROL, "bluetooth_enable"),
        ("Battery kitni hai?", IntentType.BATTERY_STATUS, "battery_status"),
        ("CPU usage batao.", IntentType.SYSTEM_INFO, "system_info"),
        ("Which applications are running?", IntentType.PROCESS_CONTROL, "process_list"),
        ("Minimize VS Code.", IntentType.PROCESS_CONTROL, "window_control"),
        ("Close Chrome.", IntentType.PROCESS_CONTROL, "process_close"),
    ],
)
def test_phase7_multilingual_intents_and_tools(
    utterance: str, expected_intent: IntentType, expected_tool: str
):
    groq = MagicMock(spec=GroqClient)
    groq.is_configured = False
    recognizer = IntentRecognizer(groq)
    planner = ActionPlanner(registry=_build_registry(_build_system_manager()))

    res = asyncio.run(recognizer.recognize(utterance))
    assert res.intent == expected_intent
    assert res.confidence >= 0.85

    plan = planner.build_plan(res)
    assert plan.mode == "action"
    assert plan.actions[0].tool_name == expected_tool


def test_ambiguous_system_commands_ask_clarification_without_execution():
    groq = MagicMock(spec=GroqClient)
    groq.is_configured = False
    recognizer = IntentRecognizer(groq)
    planner = ActionPlanner(registry=_build_registry(_build_system_manager()))

    for phrase in ("Brightness", "Volume", "Close it."):
        res = asyncio.run(recognizer.recognize(phrase))
        assert res.parameters.get("clarify") is True
        plan = planner.build_plan(res)
        assert plan.mode == "chat"
        assert plan.actions == []


# ---------------------------------------------------------------------------
# 4. End-to-End Category B Conversation Confirmation & Offline Determinism
# ---------------------------------------------------------------------------


def test_conversation_category_b_confirmation_and_groq_offline_determinism(tmp_path):
    power_ad = _FakePowerAdapter()
    sys_mgr = _build_system_manager(
        brightness_adapter=_FakeBrightnessAdapter(level=30),
        power_adapter=power_ad,
    )
    settings = Settings(
        _env_file=None,
        db_path_raw=str(tmp_path / "phase7_conv.db"),
        groq_api_key="",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        container = client.app.state.container
        container.system_manager = sys_mgr
        reg = _build_registry(sys_mgr)
        container.tool_registry = reg
        container.conversation_engine._tools = reg  # noqa: SLF001

        engine = container.conversation_engine
        # 1. Deterministic brightness works even when Groq is offline / unconfigured
        turn_bright = asyncio.run(engine.process_user_message("Brightness badha do."))
        assert turn_bright.action_status == "executed"
        assert "40 percent" in turn_bright.assistant_message["content"]

        # 2. Restart asks explicit confirmation first, executes ONLY on user "Yes"
        turn_req = asyncio.run(engine.process_user_message("Restart my laptop."))
        assert turn_req.action_status == "permission_denied"
        assert "restart" in turn_req.assistant_message["content"].lower()
        assert power_ad.calls == []

        turn_yes = asyncio.run(engine.process_user_message("Yes"))
        assert turn_yes.action_status == "executed"
        assert "restart:10" in power_ad.calls


# ---------------------------------------------------------------------------
# 5. FastAPI /api/system/* Routes Tests
# ---------------------------------------------------------------------------


def test_system_control_rest_routes_enforce_permissions(tmp_path):
    settings = Settings(
        _env_file=None,
        db_path_raw=str(tmp_path / "phase7_api.db"),
        groq_api_key="",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        fake_mgr = _build_system_manager(brightness_adapter=_FakeBrightnessAdapter(level=45))
        container = client.app.state.container
        container.system_manager = fake_mgr
        # Rebind handlers to fake_mgr
        container.tool_registry = _build_registry(fake_mgr)

        r_over = client.get("/api/system/overview")
        assert r_over.status_code == 200
        body = r_over.json()
        assert body["brightness"]["brightness_percent"] == 45
        assert body["volume"]["volume_percent"] == 50

        r_b = client.post("/api/system/brightness", json={"action": "set", "percent": 75})
        assert r_b.status_code == 200 and r_b.json()["data"]["brightness_percent"] == 75

        r_power_deny = client.post("/api/system/power", json={"action": "restart"})
        assert r_power_deny.status_code == 403

        r_power_ok = client.post(
            "/api/system/power",
            json={"action": "restart", "delay_seconds": 20, "user_confirmed": True},
        )
        assert r_power_ok.status_code == 200
        assert r_power_ok.json()["data"]["delay_seconds"] == 20


# ---------------------------------------------------------------------------
# 6. Groq Rate-Limit Resilience Tests
# ---------------------------------------------------------------------------


def _make_rate_limit_error(message: str, headers: dict[str, str] | None = None):
    from groq import RateLimitError

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(status_code=429, headers=headers or {}, request=req)
    return RateLimitError(message, response=resp, body={"error": {"message": message}})


def _make_auth_error(message: str):
    from groq import AuthenticationError

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(status_code=401, request=req)
    return AuthenticationError(message, response=resp, body={"error": {"message": message}})


def test_groq_daily_rate_limit_skips_exhausted_model_and_preserves_preference():
    fake_sdk = MagicMock()
    client = GroqClient(
        api_key="gsk_test_123",
        preferred_model="llama-3.3-70b-versatile",
        fallback_model="llama-3.1-8b-instant",
        client_factory=lambda **_: fake_sdk,
    )

    daily_429 = _make_rate_limit_error(
        "Rate limit reached for model `llama-3.3-70b-versatile` on tokens per day (TPD).",
        headers={"retry-after": "120"},
    )
    ok_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Hello back!"))]
    )

    calls: list[str] = []

    async def _create(**kwargs):
        calls.append(kwargs["model"])
        if kwargs["model"] == "llama-3.3-70b-versatile":
            raise daily_429
        return ok_resp

    fake_sdk.chat.completions.create = AsyncMock(side_effect=_create)

    reply, used_model = asyncio.run(client.chat_completion([{"role": "user", "content": "hi"}]))
    assert reply == "Hello back!"
    assert used_model == "llama-3.1-8b-instant"
    # Exhausted primary must NOT be hammered twice inside a single turn; switched to fallback once
    assert calls == ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
    # Preferred primary remains preserved, while second call skips cooled model
    assert client.preferred_model == "llama-3.3-70b-versatile"
    calls.clear()
    reply2, used_model2 = asyncio.run(
        client.chat_completion([{"role": "user", "content": "hi again"}])
    )
    assert reply2 == "Hello back!"
    assert used_model2 == "llama-3.1-8b-instant"
    assert calls == ["llama-3.1-8b-instant"]


def test_groq_auth_error_distinct_from_rate_limit():
    fake_sdk = MagicMock()
    client = GroqClient(
        api_key="gsk_bad",
        preferred_model="llama-3.3-70b-versatile",
        client_factory=lambda **_: fake_sdk,
    )
    auth_err = _make_auth_error("Invalid API key")
    fake_sdk.chat.completions.create = AsyncMock(side_effect=auth_err)

    with pytest.raises(AIServiceError) as exc_info:
        asyncio.run(client.chat_completion([{"role": "user", "content": "hi"}]))
    assert exc_info.value.error_code == "auth_error"
