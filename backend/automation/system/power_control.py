"""Safe Windows power-management operations without arbitrary shell execution."""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
from typing import Any

import psutil

from automation.system.models import SystemControlResult


class WindowsPowerAdapter:
    """Fixed-argument Win32 and shutdown.exe bindings."""

    def lock_workstation(self) -> bool:
        if os.name != "nt":
            raise RuntimeError("Lock workstation is only supported on Windows.")
        ok = bool(ctypes.windll.user32.LockWorkStation())
        if not ok:
            raise OSError("Win32 LockWorkStation returned False.")
        return True

    def sleep(self) -> bool:
        if os.name != "nt":
            raise RuntimeError("Sleep is only supported on Windows.")
        ok = bool(ctypes.windll.powrprof.SetSuspendState(0, 1, 0))
        if not ok:
            raise OSError("Win32 SetSuspendState returned False.")
        return True

    def schedule_restart(self, delay_seconds: int = 10) -> None:
        if os.name != "nt":
            raise RuntimeError("Restart is only supported on Windows.")
        sec = max(5, min(300, int(delay_seconds)))
        res = subprocess.run(
            ["shutdown", "/r", "/t", str(sec), "/c", "JARVIS requested Windows restart"],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or res.stdout.strip() or "shutdown /r failed")

    def schedule_shutdown(self, delay_seconds: int = 10) -> None:
        if os.name != "nt":
            raise RuntimeError("Shutdown is only supported on Windows.")
        sec = max(5, min(300, int(delay_seconds)))
        res = subprocess.run(
            ["shutdown", "/s", "/t", str(sec), "/c", "JARVIS requested Windows shutdown"],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or res.stdout.strip() or "shutdown /s failed")

    def cancel_shutdown(self) -> None:
        if os.name != "nt":
            raise RuntimeError("Cancel shutdown is only supported on Windows.")
        res = subprocess.run(
            ["shutdown", "/a"],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
        )
        if res.returncode != 0:
            msg = (res.stderr or res.stdout or "").strip()
            raise LookupError(msg or "No system shutdown is currently in progress.")


class PowerController:
    """Coordinates reversible lock/status and confirmation-gated power actions."""

    def __init__(self, adapter: Any | None = None) -> None:
        self._adapter = adapter or WindowsPowerAdapter()
        self._pending_power_op: str | None = None

    def status(self) -> SystemControlResult:
        t0 = time.perf_counter()
        batt = psutil.sensors_battery()
        ac = bool(batt.power_plugged) if batt is not None else None
        pct = int(round(float(batt.percent))) if batt is not None else None
        return SystemControlResult(
            operation="power_status",
            success=True,
            actual_value={
                "ac_connected": ac,
                "battery_percent": pct,
                "pending": self._pending_power_op,
            },
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            message=(
                f"Power status: AC {'connected' if ac else 'disconnected'}"
                + (f", battery {pct}%." if pct is not None else ".")
            ),
            data={
                "ac_connected": ac,
                "battery_percent": pct,
                "pending_power_operation": self._pending_power_op,
            },
        )

    def lock(self) -> SystemControlResult:
        t0 = time.perf_counter()
        try:
            self._adapter.lock_workstation()
            return SystemControlResult(
                operation="power_lock",
                success=True,
                actual_value="locked",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message="Computer locked.",
                data={"action": "lock"},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="power_lock",
                success=False,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to lock the computer: {exc}",
            )

    def execute_power_action(self, action: str, *, delay_seconds: int = 10) -> SystemControlResult:
        """Execute confirmation-gated sleep, restart, shutdown, or cancel_shutdown."""
        t0 = time.perf_counter()
        act = action.strip().lower()
        try:
            if act == "sleep":
                self._adapter.sleep()
                return SystemControlResult(
                    operation="power_sleep",
                    success=True,
                    requested_value="sleep",
                    actual_value="sleeping",
                    confirmation_required=True,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message="Putting the computer to sleep now.",
                    data={"action": "sleep"},
                )
            if act == "restart":
                self._adapter.schedule_restart(delay_seconds=delay_seconds)
                self._pending_power_op = "restart"
                return SystemControlResult(
                    operation="power_restart",
                    success=True,
                    requested_value="restart",
                    actual_value=f"scheduled_{delay_seconds}s",
                    confirmation_required=True,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=(
                        f"Restarting Windows in {delay_seconds} seconds. "
                        "Say 'cancel shutdown' to abort."
                    ),
                    data={"action": "restart", "delay_seconds": delay_seconds},
                )
            if act == "shutdown":
                self._adapter.schedule_shutdown(delay_seconds=delay_seconds)
                self._pending_power_op = "shutdown"
                return SystemControlResult(
                    operation="power_shutdown",
                    success=True,
                    requested_value="shutdown",
                    actual_value=f"scheduled_{delay_seconds}s",
                    confirmation_required=True,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=(
                        f"Shutting down Windows in {delay_seconds} seconds. "
                        "Say 'cancel shutdown' to abort."
                    ),
                    data={"action": "shutdown", "delay_seconds": delay_seconds},
                )
            if act == "cancel_shutdown":
                self._adapter.cancel_shutdown()
                prev = self._pending_power_op
                self._pending_power_op = None
                return SystemControlResult(
                    operation="power_cancel_shutdown",
                    success=True,
                    previous_value=prev,
                    actual_value="cancelled",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message="Pending Windows shutdown or restart has been cancelled.",
                    data={"action": "cancel_shutdown"},
                )
            return SystemControlResult(
                operation="power_action",
                success=False,
                requested_value=act,
                error_category="invalid_value",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Unsupported power action '{action}'.",
            )
        except LookupError as exc:
            return SystemControlResult(
                operation=f"power_{act}",
                success=False,
                requested_value=act,
                error_category="not_pending",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"No pending shutdown or restart to cancel ({exc}).",
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation=f"power_{act}",
                success=False,
                requested_value=act,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to execute power action '{act}': {exc}",
            )
