"""Safe Windows application window and process management (with system process protection)."""

from __future__ import annotations

import os
import time
from typing import Any

import psutil

from automation.system.models import SystemControlResult

CRITICAL_SYSTEM_PROCESSES: frozenset[str] = frozenset(
    {
        "system",
        "system idle process",
        "registry",
        "memory compression",
        "smss.exe",
        "csrss.exe",
        "wininit.exe",
        "services.exe",
        "lsass.exe",
        "lsm.exe",
        "svchost.exe",
        "winlogon.exe",
        "dwm.exe",
        "fontdrvhost.exe",
        "sihost.exe",
        "ctfmon.exe",
    }
)


class Win32WindowAdapter:
    """Win32 window enumeration, focus, minimize, maximize, and graceful close."""

    def list_visible_windows(self) -> list[dict[str, Any]]:
        if os.name != "nt":
            return []
        import win32gui
        import win32process

        fg = win32gui.GetForegroundWindow()
        windows: list[dict[str, Any]] = []

        def _enum_cb(hwnd: int, _: Any) -> None:
            if not win32gui.IsWindowVisible(hwnd):
                return
            title = (win32gui.GetWindowText(hwnd) or "").strip()
            if not title:
                return
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = ""
            try:
                proc_name = psutil.Process(pid).name()
            except Exception:  # noqa: BLE001
                proc_name = f"pid:{pid}"
            windows.append(
                {
                    "hwnd": int(hwnd),
                    "pid": int(pid),
                    "process_name": proc_name,
                    "title": title,
                    "is_foreground": int(hwnd) == int(fg),
                }
            )

        win32gui.EnumWindows(_enum_cb, None)
        return windows

    def get_active_window(self) -> dict[str, Any] | None:
        for w in self.list_visible_windows():
            if w.get("is_foreground"):
                return w
        return None

    def set_window_state(self, hwnd: int, action: str) -> None:
        if os.name != "nt":
            raise RuntimeError("Window control requires Windows.")
        import win32con
        import win32gui

        if action == "minimize":
            win32gui.ShowWindow(hwnd, win32con.SW_MINIMIZE)
        elif action == "maximize":
            win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
        elif action == "focus":
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(hwnd)
        elif action == "close":
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)

    def terminate_pids(self, pids: list[int], *, force: bool = False) -> int:
        killed = 0
        for pid in pids:
            proc = psutil.Process(pid)
            if proc.name().lower() in CRITICAL_SYSTEM_PROCESSES:
                raise PermissionError(
                    f"Blocked terminating critical Windows process '{proc.name()}'."
                )
            if force:
                proc.kill()
            else:
                proc.terminate()
            killed += 1
        return killed


class ProcessController:
    """Safe application window focus, listing, minimize/maximize, and guarded close."""

    def __init__(self, adapter: Any | None = None) -> None:
        self._adapter = adapter or Win32WindowAdapter()

    def list_apps(self) -> SystemControlResult:
        t0 = time.perf_counter()
        try:
            wins = self._adapter.list_visible_windows()
            active = next((w for w in wins if w.get("is_foreground")), None)
            unique_names: list[str] = []
            seen: set[str] = set()
            for w in wins:
                p = str(w.get("process_name") or "").replace(".exe", "")
                if p and p.lower() not in seen:
                    seen.add(p.lower())
                    unique_names.append(p)
            top = ", ".join(unique_names[:8])
            msg = (
                f"{len(unique_names)} applications have open windows ({top})."
                if unique_names
                else "No visible user application windows are currently open."
            )
            return SystemControlResult(
                operation="process_list",
                success=True,
                actual_value=len(unique_names),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=msg,
                data={
                    "windows": wins,
                    "applications": unique_names,
                    "active_application": active,
                },
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="process_list",
                success=False,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to list running applications: {exc}",
            )

    def active_app(self) -> SystemControlResult:
        t0 = time.perf_counter()
        try:
            fg = self._adapter.get_active_window()
            if fg is None:
                return SystemControlResult(
                    operation="active_application",
                    success=True,
                    actual_value=None,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message="No desktop application window is currently in the foreground.",
                    data={"active_application": None},
                )
            proc = str(fg.get("process_name") or "").replace(".exe", "")
            title = str(fg.get("title") or "")
            return SystemControlResult(
                operation="active_application",
                success=True,
                actual_value=proc or title,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Active window is {proc}: {title}.",
                data={"active_application": fg},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="active_application",
                success=False,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to identify active application: {exc}",
            )

    def _find_matching_windows(self, target: str) -> list[dict[str, Any]]:
        q = target.strip().lower()
        if not q:
            return []
        aliases = {
            "vs code": "code",
            "vscode": "code",
            "visual studio code": "code",
            "google chrome": "chrome",
            "file explorer": "explorer",
            "edge": "msedge",
            "microsoft edge": "msedge",
        }
        q_norm = aliases.get(q, q)
        matches: list[dict[str, Any]] = []
        for w in self._adapter.list_visible_windows():
            proc = str(w.get("process_name") or "").lower().replace(".exe", "")
            title = str(w.get("title") or "").lower()
            if q_norm == proc or q_norm in title or q in proc or q in title:
                matches.append(w)
        return matches

    def window_action(self, target: str, action: str) -> SystemControlResult:
        """Minimize, maximize, or focus/switch to a running window safely."""
        t0 = time.perf_counter()
        act = action.strip().lower()
        clean = target.strip()
        if not clean:
            return SystemControlResult(
                operation=f"window_{act}",
                success=False,
                error_category="missing_target",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Which application should I {act}?",
            )
        try:
            matches = self._find_matching_windows(clean)
            if not matches:
                return SystemControlResult(
                    operation=f"window_{act}",
                    success=False,
                    requested_value=clean,
                    error_category="not_found",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=f"No running window matched '{clean}'.",
                )
            chosen = matches[0]
            self._adapter.set_window_state(int(chosen["hwnd"]), act)
            return SystemControlResult(
                operation=f"window_{act}",
                success=True,
                requested_value=clean,
                actual_value=chosen.get("title"),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Performed '{act}' on {chosen.get('title')}.",
                data={"window": chosen},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation=f"window_{act}",
                success=False,
                requested_value=clean,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to {act} '{clean}': {exc}",
            )

    def close_application(self, target: str, *, force: bool = False) -> SystemControlResult:
        """Gracefully close a matched application window (or force terminate with confirmation)."""
        t0 = time.perf_counter()
        clean = target.strip()
        if not clean:
            return SystemControlResult(
                operation="process_close",
                success=False,
                error_category="missing_target",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message="Which application do you want me to close?",
            )
        low = clean.lower()
        if low in CRITICAL_SYSTEM_PROCESSES or f"{low}.exe" in CRITICAL_SYSTEM_PROCESSES:
            return SystemControlResult(
                operation="process_close",
                success=False,
                requested_value=clean,
                error_category="permission_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Refused: '{clean}' is a critical Windows system process.",
            )
        try:
            matches = self._find_matching_windows(clean)
            if not matches:
                return SystemControlResult(
                    operation="process_close",
                    success=False,
                    requested_value=clean,
                    error_category="not_found",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=f"No running window found for '{clean}'.",
                )
            for m in matches:
                proc_name = str(m.get("process_name") or "").lower()
                if proc_name in CRITICAL_SYSTEM_PROCESSES:
                    return SystemControlResult(
                        operation="process_close",
                        success=False,
                        requested_value=clean,
                        error_category="permission_error",
                        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        message=f"Refused to close protected Windows process '{proc_name}'.",
                    )

            distinct_procs = {str(m.get("process_name") or "").lower() for m in matches}
            if len(distinct_procs) > 1:
                names = ", ".join(sorted(distinct_procs))
                return SystemControlResult(
                    operation="process_close",
                    success=False,
                    requested_value=clean,
                    error_category="ambiguous_target",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=(
                        f"Multiple applications matched '{clean}': {names}. "
                        "Please be more specific."
                    ),
                )

            if force:
                pids = sorted({int(m["pid"]) for m in matches})
                cnt = self._adapter.terminate_pids(pids, force=True)
                return SystemControlResult(
                    operation="process_force_close",
                    success=True,
                    requested_value=clean,
                    actual_value=f"terminated_{cnt}",
                    confirmation_required=True,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=f"Terminated {clean} ({cnt} process{'es' if cnt != 1 else ''}).",
                    data={"terminated_pids": pids},
                )

            for m in matches:
                self._adapter.set_window_state(int(m["hwnd"]), "close")
            return SystemControlResult(
                operation="process_close",
                success=True,
                requested_value=clean,
                actual_value=f"closed_{len(matches)}_window(s)",
                confirmation_required=True,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Sent graceful close request to {clean}.",
                data={"closed_windows": len(matches), "process_name": next(iter(distinct_procs))},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="process_close",
                success=False,
                requested_value=clean,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to close '{clean}': {exc}",
            )
