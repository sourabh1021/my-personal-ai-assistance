"""Real-time Windows battery monitoring via psutil without fabricated health values."""

from __future__ import annotations

import os
import time
from typing import Any

from automation.system.models import SystemControlResult


class BatteryMonitor:
    """Reads honest battery percentage, charging state, remaining time, and health."""

    def __init__(self, *, low_threshold: int = 20) -> None:
        self._low_threshold = low_threshold

    @staticmethod
    def _read_wmi_battery_health() -> dict[str, Any]:
        """Read DesignCapacity/FullChargeCapacity from root\\WMI only if genuinely exposed."""
        if os.name != "nt":
            return {}
        try:
            import pythoncom

            pythoncom.CoInitialize()
        except Exception:  # noqa: BLE001
            pass
        try:
            import win32com.client

            wmi = win32com.client.GetObject(r"winmgmts:\\.\root\WMI")
            static = list(wmi.ExecQuery("SELECT DesignedCapacity FROM BatteryStaticData"))
            full = list(wmi.ExecQuery("SELECT FullChargedCapacity FROM BatteryFullChargedCapacity"))
            if static and full:
                design = int(getattr(static[0], "DesignedCapacity", 0) or 0)
                full_cap = int(getattr(full[0], "FullChargedCapacity", 0) or 0)
                if design > 0 and full_cap > 0:
                    health = round(min(100.0, (full_cap / float(design)) * 100.0), 1)
                    return {
                        "health_percent": health,
                        "designed_capacity_mwh": design,
                        "full_charge_capacity_mwh": full_cap,
                    }
        except Exception:  # noqa: BLE001
            return {}
        return {}

    def get_status(self, *, battery_reader: Any | None = None) -> SystemControlResult:
        """Return live battery telemetry; never invent remaining time or health if unavailable."""
        t0 = time.perf_counter()
        try:
            import psutil

            batt = battery_reader() if battery_reader is not None else psutil.sensors_battery()
            if batt is None:
                return SystemControlResult(
                    operation="battery_status",
                    success=False,
                    error_category="unsupported_hardware",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message="No battery was detected on this system.",
                    data={"present": False},
                )

            pct = max(0, min(100, int(round(float(batt.percent)))))
            plugged = bool(batt.power_plugged)
            secs = getattr(batt, "secsleft", None)
            # psutil uses negative sentinel values (-1 unknown, -2 unlimited on AC)
            minutes_remaining: int | None = (
                int(secs // 60)
                if (isinstance(secs, (int, float)) and secs >= 0 and not plugged)
                else None
            )
            low_warning = (not plugged) and pct <= self._low_threshold
            health_info = self._read_wmi_battery_health() if battery_reader is None else {}

            state_phrase = "charging" if plugged else "running on battery"
            rem_phrase = (
                f" with about {minutes_remaining} minutes remaining"
                if minutes_remaining is not None
                else ""
            )
            warn_phrase = " Low battery warning." if low_warning else ""
            payload: dict[str, Any] = {
                "present": True,
                "percent": pct,
                "charging": plugged,
                "ac_connected": plugged,
                "minutes_remaining": minutes_remaining,
                "low_battery_warning": low_warning,
                "health_percent": health_info.get("health_percent"),
                **health_info,
            }
            return SystemControlResult(
                operation="battery_status",
                success=True,
                actual_value=pct,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=(
                    f"Your battery is at {pct} percent and the laptop is "
                    f"{state_phrase}{rem_phrase}.{warn_phrase}"
                ),
                data=payload,
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="battery_status",
                success=False,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to read battery status: {exc}",
            )
