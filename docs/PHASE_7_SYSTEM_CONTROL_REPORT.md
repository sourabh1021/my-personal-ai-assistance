# JARVIS AI 3.0 — Phase 7: Windows System Control & Device Management Report

**Workspace:** `D:\python\jarvis 3.0`  
**Platform:** Windows 11 (`Windows 11 (10.0.26300)`) — Acer Predator Neo (`Intel Core i7-13700HX`, `NVIDIA GeForce RTX 4060 Laptop GPU` 8188 MB VRAM, 15.73 GB RAM)  
**Date:** 2026-12-16

---

## 1. Original Architecture Audit

Prior to Phase 7:
- **Master Volume / Media Control (`backend/automation/media_control.py`):** Windows master volume (`WindowsAudioAdapter` via `pycaw`) and mute/unmute were working, while display brightness, power management, Wi-Fi, Bluetooth, battery/system monitoring, and running window/process control were absent.
- **`ToolRegistry` (`backend/ai_engine/tool_registry.py`):** Contained `system_info` and `system_control` stubs registered as unimplemented future contracts returning `planned_upcoming_phase` ("Phase 7").
- **Desktop UI (`frontend/src/App.tsx`, `frontend/src/components/layout/Sidebar.tsx`):** Had an existing `"monitor"` navigation entry (`System Monitor`) backed only by a `PHASE_MAP` placeholder card.
- **Groq Client (`backend/ai_engine/groq_client.py`):** Used `AsyncGroq(max_retries=1)` without distinguishing transient RPM vs. daily TPD/RPD exhaustion or cooling exhausted models while preserving the user's preferred model.

Environment inspection confirmed:
- Installed in `.venv`: `psutil`, `pycaw`, `comtypes`, `pywin32` (`win32com.client`, `win32api`, `win32gui`, `win32process`), `httpx`, `aiohttp`.
- Not installed: `wmi`, `screen_brightness_control`, `winsdk`, `winrt` — unnecessary because `win32com.client` COM `root\WMI`, Win32 `ctypes`/`pywin32`, `psutil`, `netsh`, and PowerShell/WinRT (`Radio::GetRadiosAsync`) work natively on Windows 11.

---

## 2. Implemented & Modified Modules

### New Backend Package: `backend/automation/system/`
- `models.py` — `SystemControlResult` structured dataclass (`operation`, `requested_value`, `previous_value`, `actual_value`, `success`, `error_category`, `confirmation_required`, `duration_ms`, `message`, `data`).
- `brightness_control.py` — `WmiBrightnessAdapter` and `BrightnessController` (`DEFAULT_STEP = 10`, `status`, `adjust`, `set_level`) via COM `root\WMI` (`WmiMonitorBrightness` and `WmiMonitorBrightnessMethods::ExecMethod_("WmiSetBrightness", ...)`), handling external/unsupported monitors cleanly without fake success.
- `power_control.py` — `WindowsPowerAdapter` and `PowerController` (`status`, `lock`, `execute_power_action` for `sleep`, `restart`, `shutdown`, `cancel_shutdown`) using Win32 `LockWorkStation`, `SetSuspendState`, and fixed-argument `shutdown /r|/s|/a` commands.
- `wifi_control.py` — `NetshWifiAdapter` and `WifiController` (`status`, `list_networks`, `connect`, `disconnect`, `set_enabled`) using fixed `netsh wlan` / `netsh interface` commands (never querying `key=clear` or logging credentials).
- `bluetooth_control.py` — `WindowsBluetoothAdapter` and `BluetoothController` (`status`, `set_enabled`, `device_action`) using WinRT `Windows.Devices.Radios.Radio` + `Get-PnpDevice` filtered by `DEVPKEY_Device_IsConnected` (`{83DA6326-97A6-4088-9453-A1923F573B29} 15`) and excluding `USB\*` host adapters.
- `battery_monitor.py` — `BatteryMonitor` (`get_status`) using `psutil.sensors_battery()` and WMI `BatteryStaticData`/`BatteryFullChargedCapacity`, returning `None` when remaining time or battery health is unavailable instead of inventing values.
- `system_info.py` — `SystemInfoService` (`collect`) reading CPU, RAM, disk, `nvidia-smi` GPU metrics, Win32 `EnumDisplayMonitors`, OS version, uptime, system time, and network interface state.
- `process_control.py` — `Win32WindowAdapter` and `ProcessController` (`list_apps`, `active_app`, `window_action`, `close_application`) with `CRITICAL_SYSTEM_PROCESSES` protection and ambiguous target rejection.
- `system_manager.py` — `SystemControlManager` facade unifying `media_controller` and all 7 hardware/system controllers plus `volume_status()` and `overview()`.
- `__init__.py` — Clean package exports.

### Reused & Extended Modules
- `backend/automation/media_control.py` — Preserved and composed into `SystemControlManager` for Windows master volume/mute vs media playback.
- `backend/ai_engine/tool_registry.py` — Added 6 Pydantic `extra="forbid"` schemas (`BrightnessControlInput`, `PowerActionInput`, `WifiControlInput`, `BluetoothControlInput`, `WindowControlInput`, `ProcessCloseInput`) and registered 20 implemented Phase 7 tools (`volume_status`, `brightness_control`, `battery_status`, `system_info`, `power_status`, `power_lock`, `power_cancel_shutdown`, `power_action`, `wifi_status`, `wifi_list`, `wifi_enable`, `wifi_control`, `bluetooth_status`, `bluetooth_list`, `bluetooth_enable`, `bluetooth_control`, `process_list`, `active_application`, `window_control`, `process_close`); `system_control` remains only for legacy fallback compatibility while Phase 10 contracts (`note_manage`, `task_manage`, `reminder_manage`, `email_draft`) remain gated.
- `backend/ai_engine/intent.py`, `backend/ai_engine/planner.py`, `backend/ai_engine/prompts.py` — Added EN/HI/Hinglish deterministic NLU rules, ambiguity clarification (`"Volume"`, `"Brightness"`, `"Close it."`), and `ActionPlanner` mapping; preserved vision/screenshot triggers (e.g. `"What application is currently open?"` and `"Capture active window screenshot."`).
- `backend/ai_engine/conversation.py` — Category B confirmation handling (`_pending_confirmation` + `"system.permission_required"` WebSocket event).
- `backend/ai_engine/groq_client.py` — Rate-limit cooldown/classification (`_parse_rate_limit`, `_rate_limited_until`, `max_retries=0` on `AsyncGroq`, bounded single transient RPM retry on fallback, immediate daily quota skip while preserving user preference).
- `backend/container.py` & `backend/main.py` & `backend/api/system_control_routes.py` — Wired `SystemControlManager` and mounted REST routes under `/api/system/*`.
- `backend/voice/stabilisation_eval.py` — Added Phase 7 tools to `_build_mock_registry()` so `Close Chrome` (`process_close`) evaluates cleanly under confirmation/uncertainty checks.
- `frontend/src/types/jarvis.ts`, `frontend/src/services/api.ts`, `frontend/src/pages/SystemMonitorPage.tsx`, `frontend/src/App.tsx` — Upgraded the `"monitor"` tab (`System Monitor`) into a live telemetry & hardware control dashboard with Category B confirmation dialogs and honest unsupported-display messaging.
- `README.md` — Unchanged foundation summary; Phase 7 completion is documented here.

---

## 3. API Endpoints (`/api/system/*`)

| Endpoint | Method | ToolRegistry Tool | Notes |
|---|---|---|---|
| `/api/system/overview` | `GET` | `SystemControlManager.overview()` | Volume, brightness, battery, Wi-Fi, Bluetooth, CPU/RAM/disk/GPU/OS/uptime, active app |
| `/api/system/volume` | `POST` | `media_control` | Relative up/down, exact `volume_percent`, mute/unmute |
| `/api/system/brightness` | `POST` | `brightness_control` | `status`, `up`, `down`, `min`, `max`, `set` |
| `/api/system/wifi` | `POST` | `wifi_status`, `wifi_list`, `wifi_enable`, `wifi_control` | Returns HTTP `403` when Category B `user_confirmed=False` |
| `/api/system/bluetooth` | `POST` | `bluetooth_status`, `bluetooth_list`, `bluetooth_enable`, `bluetooth_control` | Returns HTTP `403` when Category B `user_confirmed=False` |
| `/api/system/power` | `POST` | `power_status`, `power_lock`, `power_cancel_shutdown`, `power_action` | Returns HTTP `403` when Category B `user_confirmed=False` |
| `/api/system/processes` | `GET` | `process_list` | Visible windows, unique app names, foreground window |
| `/api/system/processes/window` | `POST` | `window_control` | `focus`, `minimize`, `maximize` |
| `/api/system/processes/close` | `POST` | `process_close` | Confirmation-gated close/terminate with critical-process protection |

---

## 4. Permission Matrix

- **Category A (Read-only / Normal reversible — no confirmation required):** `volume_status`, `media_control` (master volume/mute), `brightness_control`, `battery_status`, `system_info`, `power_status`, `power_lock`, `power_cancel_shutdown`, `wifi_status`, `wifi_list`, `wifi_enable`, `bluetooth_status`, `bluetooth_list`, `bluetooth_enable`, `process_list`, `active_application`, `window_control`.
- **Category B (`SENSITIVE` / `CRITICAL` — explicit `user_confirmed=True` required):** `power_action` (`sleep`, `restart`, `shutdown`), `wifi_control` (`connect`, `disconnect`, `disable`), `bluetooth_control` (`connect`, `disconnect`, `disable`), `process_close`, `file_delete`.
- **Category C (Restricted — blocked / not registered):** Arbitrary PowerShell/CMD execution, registry edits, firewall/security changes, system file deletion (`ToolRegistry` raises `PermissionDeniedError`).

---

## 5. Supported Voice & Text Commands (EN / HI / Hinglish)

| Command Example | Intent | Tool |
|---|---|---|
| `Increase brightness.` / `Brightness badha do.` / `ब्राइटनेस बढ़ा दो।` | `brightness_control` | `brightness_control` |
| `Set brightness to 60 percent.` | `brightness_control` | `brightness_control` |
| `Volume badha do.` / `Set volume to 40%.` / `Mute kar do.` | `media_control` | `media_control` |
| `What is my current volume?` | `volume_status` | `volume_status` |
| `Lock my laptop.` | `power_control` | `power_lock` |
| `Restart my laptop.` / `Shut down my computer.` | `power_control` | `power_action` (Category B) |
| `Cancel shutdown.` | `power_control` | `power_cancel_shutdown` |
| `Wi-Fi connected hai?` / `Show available networks.` / `Turn Wi-Fi off.` | `wifi_control` | `wifi_status` / `wifi_list` / `wifi_control` |
| `Is Bluetooth on?` / `Bluetooth on karo.` | `bluetooth_control` | `bluetooth_status` / `bluetooth_enable` |
| `Battery kitni hai?` | `battery_status` | `battery_status` |
| `CPU usage batao.` / `Give me my system status.` | `system_info` | `system_info` |
| `Which applications are running?` / `Minimize VS Code.` / `Close Chrome.` | `process_control` | `process_list` / `window_control` / `process_close` |
| `Volume` / `Brightness` / `Close it.` | `chat` (clarification) | None (asks clarification) |

---

## 6. Verification Results (Strictly Separated)

### A. Automated Tests & Builds (Mocked OS APIs, Passed After Final Code Edits)
| Command | Result | Scope |
|---|---|---|
| `.\.venv\Scripts\ruff.exe check backend` | **Exit 0** (`All checks passed!`) | Full Python backend lint |
| `.\.venv\Scripts\pytest.exe -v` | **Exit 0** (`294 passed` in `58.38s`) | Complete suite incl. `test_phase7_system_control.py` (33 tests), `test_voice_stabilisation.py`, `test_vision_subtask91.py`, `test_volume_control.py` |
| `npm --prefix frontend test` | **Exit 0** (`32 passed`, 2 files) | Vitest incl. `SystemMonitorPage Phase 7 Dashboard` (2 tests) |
| `npm --prefix frontend run build` | **Exit 0** (`dist/index.html` + assets built) | `tsc -b && vite build` |
| `npm --prefix frontend run build:electron` | **Exit 0** | `tsc -p electron/tsconfig.json` |

### B. Live Windows 11 Hardware Acceptance Tests (Acer Predator Neo, Outside Sandbox)
- **Display Brightness (`WmiMonitorBrightness` + `ExecMethod_("WmiSetBrightness", ...)`):** Built-in panel `DISPLAY\BOE0A2C\4&11e1d6d3&0&UID8388688_0` verified end-to-end: `19 -> 50 -> 60 (+10) -> 50 (-10) -> 19` (`ok: true`). Initial COM bug (`Levels` scalar `int` and positional `WmiSetBrightness` parameter error) was fixed and verified on hardware.
- **Windows Master Volume & Mute (`pycaw`):** Verified roundtrip `[100, false] -> 40 -> 50 (+10) -> muted (true) -> unmuted (false) -> [100, false]` (`ok: true`).
- **Battery & WMI Health:** `present=True`, `100%`, `charging=True`, `ac_connected=True`, `minutes_remaining=None` (not fabricated while on AC), `health_percent=60.0` (`54347 / 90614 mWh`).
- **System Info:** `CPU 10.8%` (24 logical threads), `RAM 68.6%` (`10.8 / 15.73 GB`), `Disk 234.6 / 400.0 GB free`, `NVIDIA GeForce RTX 4060 Laptop GPU` (`8188 MB VRAM`, `43.09°C`), `Windows 11 (10.0.26300)`, uptime `10.4 hrs`, `DISPLAY1` (`1707x1067`), `network_up=True`.
- **Wi-Fi (`netsh`):** `Killer(R) Wi-Fi 6 AX1650i 160MHz` connected to `TP-Link_054C` (`90%`/`89%` signal), scan detected `12` nearby networks.
- **Bluetooth (`WinRT Radio` + `DEVPKEY_Device_IsConnected`):** Radio `on`; accurately reported `CMF Buds 2 Plus` (`connected=True`) vs paired-only `Sourabh’s iPhone` and `Stone 190 Pro` (`connected=False`).
- **Processes & Protection:** Listed `10` active windows/apps, detected foreground window, blocked `svchost.exe` termination (`permission_error`), and enforced `PermissionDeniedError` on unconfirmed `power_action` (`restart`).
- **FastAPI Startup, Health, Overview & WebSocket:** Live `TestClient` verified `/api/health` (`200 ok`), `/api/system/overview` (`200`, live `bright: 19`, `vol: 100`, `batt: 100`), `/ws` (`connection.ready`), and Hinglish `ConversationEngine.process_user_message` execution (`"Battery kitni hai?"`, `"CPU usage batao."`, `"Volume 40 percent kar do."` -> `executed` with `41.0 ms`–`702.9 ms` total turn latency offline without Groq).

### C. Operations Not Executed Destructively in Automated Runs (Manual User Acceptance Checklist)
To preserve the active workstation state and session, destructive or disruptive OS operations were verified up to confirmation gating in automated hardware runs; verify manually when ready:
1. Lock Screen (`"Lock my laptop."` or **Lock** button in `System Monitor`) — confirms workstation locks cleanly.
2. Sleep / Restart / Shutdown confirmation (`"Restart my laptop."` -> confirm in chat or `System Monitor` modal, then `"Cancel shutdown."`).
3. Live Electron UI interaction (`.\scripts\dev.ps1` -> **System Monitor** tab -> drag volume/brightness sliders, test Focus/Close app confirmation, test live voice microphone commands in EN/HI/Hinglish).

---

## 7. Known Limitations

- **External Monitors:** HDMI/DisplayPort monitors without DDC/CI over Windows WMI do not support `WmiMonitorBrightnessMethods`; `BrightnessController` detects this and reports an honest limitation message.
- **Bluetooth Classic RF Connect/Disconnect:** Windows 11 does not expose a public non-UWP CLI API to programmatically initiate classic Bluetooth A2DP/HFP RF connections without Bluetooth Settings; `BluetoothController` supports status, radio on/off (subject to Windows privacy permissions), and paired/connected listing, while returning an honest Settings guidance message for direct device RF connect.
- **Wi-Fi Enterprise / Unsaved SSIDs:** Connecting to an unsaved SSID with new credentials requires Windows Quick Settings rather than passing passwords through chat memory (by security design).
- **WMI / Netsh Sandbox Restriction:** Inside the Antigravity command sandbox token, `root\WMI` brightness and `netsh wlan` are blocked by Windows isolation; normal desktop Electron/uvicorn execution has full access.
