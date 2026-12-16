"""Safe Windows 11 Wi-Fi status and network control via netsh (no credential exposure)."""

from __future__ import annotations

import re
import subprocess
import time
from typing import Any

from automation.system.models import SystemControlResult


class NetshWifiAdapter:
    """Executes fixed-argument netsh commands without ever requesting stored keys."""

    def show_interfaces(self) -> tuple[int, str, str]:
        res = subprocess.run(
            ["netsh", "wlan", "show", "interfaces"],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
        )
        return res.returncode, res.stdout, res.stderr

    def show_networks(self) -> tuple[int, str, str]:
        res = subprocess.run(
            ["netsh", "wlan", "show", "networks", "mode=bssid"],
            capture_output=True,
            text=True,
            timeout=6,
            shell=False,
        )
        return res.returncode, res.stdout, res.stderr

    def show_profiles(self) -> tuple[int, str, str]:
        res = subprocess.run(
            ["netsh", "wlan", "show", "profiles"],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
        )
        return res.returncode, res.stdout, res.stderr

    def connect(self, ssid: str) -> tuple[int, str, str]:
        clean = re.sub(r"[\r\n\x00-\x1f]", "", ssid).strip()
        if not clean:
            raise ValueError("SSID name cannot be empty.")
        res = subprocess.run(
            ["netsh", "wlan", "connect", f"name={clean}", f"ssid={clean}"],
            capture_output=True,
            text=True,
            timeout=8,
            shell=False,
        )
        return res.returncode, res.stdout, res.stderr

    def disconnect(self) -> tuple[int, str, str]:
        res = subprocess.run(
            ["netsh", "wlan", "disconnect"],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
        )
        return res.returncode, res.stdout, res.stderr

    def set_interface_enabled(self, iface_name: str, enabled: bool) -> tuple[int, str, str]:
        clean = re.sub(r"[\r\n\x00-\x1f]", "", iface_name).strip() or "Wi-Fi"
        state = "enabled" if enabled else "disabled"
        res = subprocess.run(
            ["netsh", "interface", "set", "interface", f"name={clean}", f"admin={state}"],
            capture_output=True,
            text=True,
            timeout=8,
            shell=False,
        )
        return res.returncode, res.stdout, res.stderr


class WifiController:
    """Coordinates safe Wi-Fi inspection, connection, disconnection, and toggle operations."""

    def __init__(self, adapter: Any | None = None) -> None:
        self._adapter = adapter or NetshWifiAdapter()

    @staticmethod
    def _parse_interface(raw: str) -> dict[str, Any]:
        fields: dict[str, str] = {}
        for line in raw.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                fields[k.strip().lower()] = v.strip()
        state = fields.get("state", "unknown").lower()
        return {
            "interface_name": fields.get("name") or "Wi-Fi",
            "adapter_description": fields.get("description") or "",
            "state": state,
            "connected": state == "connected",
            "ssid": fields.get("ssid") if state == "connected" else None,
            "band": fields.get("band"),
            "signal": fields.get("signal"),
        }

    @staticmethod
    def _parse_networks(raw: str) -> list[dict[str, Any]]:
        networks: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for line in raw.splitlines():
            s = line.strip()
            if m := re.match(r"^SSID\s+\d+\s*:\s*(.*)$", s, re.IGNORECASE):
                if current and current.get("ssid"):
                    networks.append(current)
                current = {"ssid": m.group(1).strip(), "signal": None, "authentication": None}
            elif current is not None and ":" in s:
                k, v = s.split(":", 1)
                kl = k.strip().lower()
                if kl == "signal" and current["signal"] is None:
                    current["signal"] = v.strip()
                elif kl == "authentication":
                    current["authentication"] = v.strip()
        if current and current.get("ssid"):
            networks.append(current)
        return networks

    @staticmethod
    def _parse_profiles(raw: str) -> list[str]:
        profs: list[str] = []
        for line in raw.splitlines():
            if m := re.match(r"^\s*All User Profile\s*:\s*(.+)$", line, re.IGNORECASE):
                profs.append(m.group(1).strip())
        return profs

    def status(self) -> SystemControlResult:
        t0 = time.perf_counter()
        try:
            rc, out, err = self._adapter.show_interfaces()
            if rc != 0:
                return SystemControlResult(
                    operation="wifi_status",
                    success=False,
                    error_category="unavailable",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=err.strip() or out.strip() or "Windows WLAN service is unavailable.",
                )
            parsed = self._parse_interface(out)
            if parsed["connected"]:
                msg = f"Wi-Fi is connected to {parsed['ssid']}."
            elif "disconnected" in parsed["state"]:
                msg = f"Wi-Fi adapter ({parsed['interface_name']}) is on, but not connected."
            else:
                msg = f"Wi-Fi state is {parsed['state']}."
            return SystemControlResult(
                operation="wifi_status",
                success=True,
                actual_value=parsed["state"],
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=msg,
                data=parsed,
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="wifi_status",
                success=False,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to read Wi-Fi status: {exc}",
            )

    def list_networks(self) -> SystemControlResult:
        t0 = time.perf_counter()
        try:
            rc, out, err = self._adapter.show_networks()
            if rc != 0:
                return SystemControlResult(
                    operation="wifi_list",
                    success=False,
                    error_category="unavailable",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=(
                        err.strip()
                        or out.strip()
                        or "Could not scan available Wi-Fi networks."
                    ),
                )
            nets = self._parse_networks(out)
            top = ", ".join(n["ssid"] for n in nets[:5])
            msg = (
                f"Found {len(nets)} available Wi-Fi networks: {top}."
                if nets
                else "No nearby Wi-Fi networks were detected."
            )
            return SystemControlResult(
                operation="wifi_list",
                success=True,
                actual_value=len(nets),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=msg,
                data={"networks": nets, "count": len(nets)},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="wifi_list",
                success=False,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to scan Wi-Fi networks: {exc}",
            )

    def connect(self, ssid: str) -> SystemControlResult:
        t0 = time.perf_counter()
        target = ssid.strip()
        if not target:
            return SystemControlResult(
                operation="wifi_connect",
                success=False,
                error_category="invalid_value",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message="Please specify the Wi-Fi network name to connect to.",
            )
        try:
            # Resolve saved Windows WLAN profiles safely without ever exposing credentials
            rc_p, out_p, _ = self._adapter.show_profiles()
            profiles = self._parse_profiles(out_p) if rc_p == 0 else []
            matched = next((p for p in profiles if p.lower() == target.lower()), None)
            if profiles and matched is None:
                return SystemControlResult(
                    operation="wifi_connect",
                    success=False,
                    requested_value=target,
                    error_category="credential_required",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=(
                        f"'{target}' does not have a saved Windows Wi-Fi profile. "
                        "Please connect via Windows Network Settings to enter credentials securely."
                    ),
                )
            use_ssid = matched or target
            rc, out, err = self._adapter.connect(use_ssid)
            if rc != 0:
                return SystemControlResult(
                    operation="wifi_connect",
                    success=False,
                    requested_value=use_ssid,
                    error_category="connection_error",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=err.strip() or out.strip() or f"Could not connect to {use_ssid}.",
                )
            return SystemControlResult(
                operation="wifi_connect",
                success=True,
                requested_value=use_ssid,
                actual_value=use_ssid,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Requested connection to Wi-Fi network {use_ssid}.",
                data={"ssid": use_ssid},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="wifi_connect",
                success=False,
                requested_value=target,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to connect to Wi-Fi '{target}': {exc}",
            )

    def disconnect(self) -> SystemControlResult:
        t0 = time.perf_counter()
        try:
            rc, out, err = self._adapter.disconnect()
            if rc != 0:
                return SystemControlResult(
                    operation="wifi_disconnect",
                    success=False,
                    confirmation_required=True,
                    error_category="windows_api_error",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=err.strip() or out.strip() or "Failed to disconnect Wi-Fi.",
                )
            return SystemControlResult(
                operation="wifi_disconnect",
                success=True,
                actual_value="disconnected",
                confirmation_required=True,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message="Wi-Fi disconnected.",
                data={"connected": False},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="wifi_disconnect",
                success=False,
                confirmation_required=True,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to disconnect Wi-Fi: {exc}",
            )

    def set_enabled(self, enabled: bool) -> SystemControlResult:
        t0 = time.perf_counter()
        op = "wifi_enable" if enabled else "wifi_disable"
        try:
            rc_i, out_i, _ = self._adapter.show_interfaces()
            iface_name = (
                self._parse_interface(out_i)["interface_name"] if rc_i == 0 else "Wi-Fi"
            )
            rc, out, err = self._adapter.set_interface_enabled(iface_name, enabled)
            if rc != 0:
                msg = (err or out).strip()
                cat = (
                    "permission_error"
                    if any(k in msg.lower() for k in ("elevation", "administrator", "access"))
                    else "windows_api_error"
                )
                return SystemControlResult(
                    operation=op,
                    success=False,
                    requested_value=enabled,
                    confirmation_required=not enabled,
                    error_category=cat,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=(
                        msg
                        or f"Windows denied {'enabling' if enabled else 'disabling'} {iface_name}."
                    ),
                )
            return SystemControlResult(
                operation=op,
                success=True,
                requested_value=enabled,
                actual_value="enabled" if enabled else "disabled",
                confirmation_required=not enabled,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Wi-Fi turned {'on' if enabled else 'off'}.",
                data={"enabled": enabled, "interface_name": iface_name},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation=op,
                success=False,
                requested_value=enabled,
                confirmation_required=not enabled,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to change Wi-Fi state: {exc}",
            )
