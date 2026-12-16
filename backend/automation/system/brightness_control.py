"""Windows 11 display brightness control via WMI (root\\WMI)."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from automation.system.models import SystemControlResult

logger = logging.getLogger("jarvis.automation.system.brightness")


class WmiBrightnessAdapter:
    """Direct COM WMI adapter for built-in laptop panel brightness."""

    @staticmethod
    def _connect_wmi() -> Any:
        if os.name != "nt":
            raise RuntimeError("Windows display brightness is only available on Windows.")
        try:
            import pythoncom

            pythoncom.CoInitialize()
        except Exception:  # noqa: BLE001
            pass
        import win32com.client

        return win32com.client.GetObject(r"winmgmts:\\.\root\WMI")

    def list_displays(self) -> list[dict[str, Any]]:
        """Enumerate WmiMonitorBrightness instances and current brightness."""
        wmi = self._connect_wmi()
        items = list(
            wmi.ExecQuery(
                "SELECT CurrentBrightness, InstanceName, Level FROM WmiMonitorBrightness"
            )
        )
        displays: list[dict[str, Any]] = []
        for row in items:
            raw_levels = getattr(row, "Level", None)
            if isinstance(raw_levels, (list, tuple, bytes, bytearray)):
                levels = [int(v) for v in raw_levels]
            else:
                levels = []
            displays.append(
                {
                    "instance_name": str(getattr(row, "InstanceName", "Primary Display")),
                    "current_brightness": int(getattr(row, "CurrentBrightness", 0)),
                    "min_brightness": min(levels) if levels else 0,
                    "max_brightness": max(levels) if levels else 100,
                    "supports_hardware_brightness": True,
                }
            )
        return displays

    def get_brightness(self) -> int:
        displays = self.list_displays()
        if not displays:
            raise LookupError("No WMI brightness-capable internal display found.")
        return int(displays[0]["current_brightness"])

    def set_brightness(self, percent: int) -> int:
        clamped = max(0, min(100, int(percent)))
        wmi = self._connect_wmi()
        methods = list(wmi.ExecQuery("SELECT * FROM WmiMonitorBrightnessMethods"))
        if not methods:
            raise LookupError("WmiMonitorBrightnessMethods unavailable on current display.")
        method_obj = methods[0]
        in_params = method_obj.Methods_("WmiSetBrightness").InParameters.SpawnInstance_()
        in_params.Brightness = clamped
        in_params.Timeout = 1
        method_obj.ExecMethod_("WmiSetBrightness", in_params)
        # Allow ACPI/panel driver to complete smooth backlight fade before read-back
        time.sleep(0.15)
        try:
            return self.get_brightness()
        except Exception:  # noqa: BLE001
            return clamped


class BrightnessController:
    """Safe display brightness controller with read-back verification and hardware checks."""

    DEFAULT_STEP = 10

    def __init__(self, adapter: Any | None = None) -> None:
        self._adapter = adapter or WmiBrightnessAdapter()

    def status(self) -> SystemControlResult:
        """Read current display brightness and display capabilities."""
        t0 = time.perf_counter()
        try:
            displays = self._adapter.list_displays()
            if not displays:
                return SystemControlResult(
                    operation="brightness_status",
                    success=False,
                    error_category="unsupported_hardware",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=(
                        "This monitor does not expose hardware brightness control over Windows WMI "
                        "(common on external HDMI/DisplayPort monitors)."
                    ),
                    data={"supported": False, "displays": []},
                )
            cur = int(displays[0]["current_brightness"])
            return SystemControlResult(
                operation="brightness_status",
                success=True,
                actual_value=cur,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Current display brightness is {cur} percent.",
                data={
                    "brightness_percent": cur,
                    "supported": True,
                    "displays": displays,
                },
            )
        except Exception as exc:  # noqa: BLE001
            cat = self._classify_error(exc)
            return SystemControlResult(
                operation="brightness_status",
                success=False,
                error_category=cat,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=self._friendly_error(cat, exc),
                data={"supported": False},
            )

    def adjust(self, delta: int) -> SystemControlResult:
        """Adjust display brightness relatively (default +-10 percentage points)."""
        t0 = time.perf_counter()
        op = "brightness_up" if delta >= 0 else "brightness_down"
        try:
            prev = int(self._adapter.get_brightness())
            target = max(0, min(100, prev + int(delta)))
            actual = int(self._adapter.set_brightness(target))
            return SystemControlResult(
                operation=op,
                success=True,
                requested_value=target,
                previous_value=prev,
                actual_value=actual,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=(
                    f"Brightness increased to {actual} percent."
                    if delta >= 0
                    else f"Brightness decreased to {actual} percent."
                ),
                data={
                    "brightness_percent": actual,
                    "previous_brightness": prev,
                    "supported": True,
                },
            )
        except Exception as exc:  # noqa: BLE001
            cat = self._classify_error(exc)
            return SystemControlResult(
                operation=op,
                success=False,
                requested_value=delta,
                error_category=cat,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=self._friendly_error(cat, exc),
                data={"supported": cat != "unsupported_hardware"},
            )

    def set_level(self, percent: int) -> SystemControlResult:
        """Set display brightness to an exact percentage (0..100)."""
        t0 = time.perf_counter()
        if percent < 0 or percent > 100:
            return SystemControlResult(
                operation="brightness_set",
                success=False,
                requested_value=percent,
                error_category="invalid_value",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message="Brightness percentage must be between 0 and 100.",
            )
        clamped = int(percent)
        try:
            prev = int(self._adapter.get_brightness())
            actual = int(self._adapter.set_brightness(clamped))
            return SystemControlResult(
                operation="brightness_set",
                success=True,
                requested_value=clamped,
                previous_value=prev,
                actual_value=actual,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Brightness set to {actual} percent.",
                data={
                    "brightness_percent": actual,
                    "previous_brightness": prev,
                    "supported": True,
                },
            )
        except Exception as exc:  # noqa: BLE001
            cat = self._classify_error(exc)
            return SystemControlResult(
                operation="brightness_set",
                success=False,
                requested_value=clamped,
                error_category=cat,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=self._friendly_error(cat, exc),
                data={"supported": cat != "unsupported_hardware"},
            )

    @staticmethod
    def _classify_error(exc: Exception) -> str:
        msg = str(exc).lower()
        if isinstance(exc, LookupError) or any(
            k in msg for k in ("not supported", "unavailable", "no wmi brightness", "external")
        ):
            return "unsupported_hardware"
        if "access" in msg or "denied" in msg or "permission" in msg:
            return "permission_error"
        return "windows_api_error"

    @staticmethod
    def _friendly_error(cat: str, exc: Exception) -> str:
        if cat == "unsupported_hardware":
            return (
                "I couldn't change the display brightness because this monitor doesn't support "
                "hardware brightness control."
            )
        if cat == "permission_error":
            return f"Windows denied access to display brightness controls: {exc}"
        return f"Failed to control display brightness: {exc}"
