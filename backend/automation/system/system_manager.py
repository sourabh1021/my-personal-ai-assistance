"""Unified facade coordinating Phase 7 Windows system & device controllers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from automation.media_control import MediaController
from automation.system.battery_monitor import BatteryMonitor
from automation.system.bluetooth_control import BluetoothController
from automation.system.brightness_control import BrightnessController
from automation.system.models import SystemControlResult
from automation.system.power_control import PowerController
from automation.system.process_control import ProcessController
from automation.system.system_info import SystemInfoService
from automation.system.wifi_control import WifiController


class SystemControlManager:
    """Composes brightness, audio, power, Wi-Fi, Bluetooth, battery, sysinfo, and processes."""

    def __init__(
        self,
        *,
        media_controller: MediaController,
        brightness: BrightnessController | None = None,
        power: PowerController | None = None,
        wifi: WifiController | None = None,
        bluetooth: BluetoothController | None = None,
        battery: BatteryMonitor | None = None,
        system_info: SystemInfoService | None = None,
        processes: ProcessController | None = None,
    ) -> None:
        self.media = media_controller
        self.brightness = brightness or BrightnessController()
        self.power = power or PowerController()
        self.wifi = wifi or WifiController()
        self.bluetooth = bluetooth or BluetoothController()
        self.battery = battery or BatteryMonitor()
        self.system_info = system_info or SystemInfoService()
        self.processes = processes or ProcessController()

    def volume_status(self) -> SystemControlResult:
        """Read current Windows master volume and mute state via MediaController's adapter."""
        try:
            vol, muted = self.media._audio.get_state()  # noqa: SLF001
            mute_txt = "muted" if muted else "unmuted"
            return SystemControlResult(
                operation="volume_status",
                success=True,
                actual_value=vol,
                message=f"Current master volume is {vol} percent ({mute_txt}).",
                data={"volume_percent": vol, "muted": muted},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="volume_status",
                success=False,
                error_category="windows_api_error",
                message=f"Failed to read master volume: {exc}",
            )

    def overview(self) -> dict[str, Any]:
        """Collect a single structured snapshot of live Windows hardware state (no fake values)."""
        with ThreadPoolExecutor(max_workers=5, thread_name_prefix="jarvis-sys-ov") as pool:
            f_wifi = pool.submit(self.wifi.status)
            f_bt = pool.submit(self.bluetooth.status)
            f_info = pool.submit(self.system_info.collect, focus="summary")
            f_batt = pool.submit(self.battery.get_status)
            f_active = pool.submit(self.processes.active_app)
            # Keep pycaw/WMI COM calls serialized on this worker thread cleanly
            vol = self.volume_status()
            bright = self.brightness.status()
            wifi = f_wifi.result()
            bt = f_bt.result()
            info = f_info.result()
            batt = f_batt.result()
            active = f_active.result()
        return {
            "volume": {
                "supported": vol.success,
                "volume_percent": vol.data.get("volume_percent"),
                "muted": vol.data.get("muted"),
                "error": None if vol.success else vol.message,
            },
            "brightness": {
                "supported": bool(bright.data.get("supported", bright.success)),
                "brightness_percent": bright.data.get("brightness_percent"),
                "displays": bright.data.get("displays", []),
                "error": None if bright.success else bright.message,
            },
            "battery": {
                "present": bool(batt.data.get("present", batt.success)),
                "percent": batt.data.get("percent"),
                "charging": batt.data.get("charging"),
                "ac_connected": batt.data.get("ac_connected"),
                "minutes_remaining": batt.data.get("minutes_remaining"),
                "low_battery_warning": batt.data.get("low_battery_warning"),
                "health_percent": batt.data.get("health_percent"),
                "error": None if batt.success else batt.message,
            },
            "wifi": {
                "supported": wifi.success,
                "connected": bool(wifi.data.get("connected")),
                "state": wifi.data.get("state"),
                "ssid": wifi.data.get("ssid"),
                "interface_name": wifi.data.get("interface_name"),
                "error": None if wifi.success else wifi.message,
            },
            "bluetooth": {
                "supported": bool(bt.data.get("supported", bt.success)),
                "enabled": bt.data.get("enabled"),
                "state": bt.data.get("state"),
                "devices": bt.data.get("devices", []),
                "connected_devices": bt.data.get("connected_devices", []),
                "error": None if bt.success else bt.message,
            },
            "system_info": info.data if info.success else {"error": info.message},
            "active_application": active.data.get("active_application"),
        }
