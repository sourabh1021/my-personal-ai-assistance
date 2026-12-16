"""Windows 11 Bluetooth status, paired device inspection, and safe toggle control."""

from __future__ import annotations

import json
import re
import subprocess
import time
from typing import Any

from automation.system.models import SystemControlResult

_BT_RADIO_SCRIPT = (
    "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
    "$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | "
    "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 "
    "-and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; "
    "Function Await($WinRtTask, $ResultType) { "
    "$asTask = $asTaskGeneric.MakeGenericMethod($ResultType); "
    "$netTask = $asTask.Invoke($null, @($WinRtTask)); "
    "$netTask.Wait(-1) | Out-Null; $netTask.Result }; "
    "[Windows.Devices.Radios.Radio,Windows.System.Devices,"
    "ContentType=WindowsRuntime] | Out-Null; "
    "$radios = Await ([Windows.Devices.Radios.Radio]::GetRadiosAsync()) "
    "([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]]); "
    "$bt = $radios | Where-Object { $_.Kind -eq 'Bluetooth' } | Select-Object -First 1; "
    "if (-not $bt) { @{supported=$false; state='unavailable'} | ConvertTo-Json -Compress } "
    "else { @{supported=$true; state=$bt.State.ToString().ToLower(); "
    "name=$bt.Name} | ConvertTo-Json -Compress }"
)

_BT_DEVICES_SCRIPT = (
    "$devs = Get-PnpDevice -Class Bluetooth -ErrorAction SilentlyContinue | "
    "Where-Object { $_.FriendlyName -and $_.InstanceId -notlike 'USB*' -and "
    "$_.FriendlyName -notmatch 'Generic|Service|Enumerator|Protocol|RFCOMM|Transport' }; "
    "$props = @($devs | Get-PnpDeviceProperty "
    "-KeyName '{83DA6326-97A6-4088-9453-A1923F573B29} 15' -ErrorAction SilentlyContinue); "
    "$map = @{}; foreach ($p in $props) { $map[$p.InstanceId] = [bool]$p.Data }; "
    "$out = foreach ($d in $devs) { "
    "[PSCustomObject]@{FriendlyName=$d.FriendlyName; Status=$d.Status; "
    "IsConnected=[bool]$map[$d.InstanceId]; InstanceId=$d.InstanceId} }; "
    "@($out) | ConvertTo-Json -Compress"
)


class WindowsBluetoothAdapter:
    """Reads Bluetooth PnP devices and WinRT radio state with fixed commands."""

    def get_radio_state(self) -> dict[str, Any]:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", _BT_RADIO_SCRIPT],
            capture_output=True,
            text=True,
            timeout=6,
            shell=False,
        )
        if res.returncode == 0 and res.stdout.strip().startswith("{"):
            return dict(json.loads(res.stdout.strip()))
        # Fallback to PnP adapter check if WinRT fails in restricted tokens
        pnp = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-PnpDevice -Class Bluetooth | Select-Object -First 10 Status, "
                "FriendlyName | ConvertTo-Json -Compress",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
        )
        if pnp.returncode == 0 and pnp.stdout.strip():
            rows = json.loads(pnp.stdout.strip())
            if isinstance(rows, dict):
                rows = [rows]
            any_ok = any(str(r.get("Status", "")).upper() == "OK" for r in rows)
            return {"supported": bool(rows), "state": "on" if any_ok else "off"}
        raise RuntimeError(res.stderr.strip() or "Bluetooth radio state unavailable.")

    def list_devices(self) -> list[dict[str, Any]]:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", _BT_DEVICES_SCRIPT],
            capture_output=True,
            text=True,
            timeout=12,
            shell=False,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or "Failed to query Bluetooth devices.")
        raw = res.stdout.strip()
        if not raw:
            return []
        parsed = json.loads(raw)
        rows = [parsed] if isinstance(parsed, dict) else list(parsed)
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in rows:
            name = str(row.get("FriendlyName") or "").strip()
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            status_str = str(row.get("Status") or "Unknown")
            is_conn = bool(row.get("IsConnected"))
            out.append(
                {
                    "name": name,
                    "status": status_str,
                    "connected": is_conn,
                    "instance_id": str(row.get("InstanceId") or ""),
                }
            )
        return out

    def set_radio(self, enabled: bool) -> dict[str, Any]:
        desired = "On" if enabled else "Off"
        script = (
            "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
            "$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | "
            "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 "
            "-and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; "
            "Function Await($WinRtTask, $ResultType) { "
            "$asTask = $asTaskGeneric.MakeGenericMethod($ResultType); "
            "$netTask = $asTask.Invoke($null, @($WinRtTask)); "
            "$netTask.Wait(-1) | Out-Null; $netTask.Result }; "
            "[Windows.Devices.Radios.Radio,Windows.System.Devices,"
            "ContentType=WindowsRuntime] | Out-Null; "
            "[Windows.Devices.Radios.RadioState,Windows.System.Devices,"
            "ContentType=WindowsRuntime] | Out-Null; "
            "$radios = Await ([Windows.Devices.Radios.Radio]::GetRadiosAsync()) "
            "([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]]); "
            "$bt = $radios | Where-Object { $_.Kind -eq 'Bluetooth' } | Select-Object -First 1; "
            "if (-not $bt) { @{success=$false; reason='unsupported_hardware'} | "
            "ConvertTo-Json -Compress } "
            f"else {{ $r = Await ($bt.SetStateAsync([Windows.Devices.Radios.RadioState]"
            f"::{desired})) "
            "([Windows.Devices.Radios.RadioAccessStatus]); "
            "@{success=($r.ToString() -eq 'Allowed'); access=$r.ToString(); "
            "state=$bt.State.ToString().ToLower()} | ConvertTo-Json -Compress }"
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=7,
            shell=False,
        )
        if res.returncode == 0 and res.stdout.strip().startswith("{"):
            return dict(json.loads(res.stdout.strip()))
        raise RuntimeError(res.stderr.strip() or "Failed to toggle Bluetooth radio.")


class BluetoothController:
    """Safe Bluetooth controller verifying OS state before reporting connectivity."""

    def __init__(self, adapter: Any | None = None) -> None:
        self._adapter = adapter or WindowsBluetoothAdapter()

    def status(self) -> SystemControlResult:
        t0 = time.perf_counter()
        try:
            radio = self._adapter.get_radio_state()
            if not radio.get("supported", True) or radio.get("state") == "unavailable":
                return SystemControlResult(
                    operation="bluetooth_status",
                    success=False,
                    error_category="unsupported_hardware",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message="No Bluetooth adapter was detected on this system.",
                    data={"supported": False, "enabled": False, "devices": []},
                )
            devices = self._adapter.list_devices()
            state_str = str(radio.get("state") or "unknown").lower()
            is_on = state_str == "on"
            connected = [d for d in devices if d.get("connected")]
            conn_names = ", ".join(d["name"] for d in connected[:4])
            extra = (
                f" Connected: {conn_names}."
                if connected
                else f" {len(devices)} paired devices."
            )
            msg = f"Bluetooth is {'on' if is_on else 'off'}.{extra}"
            return SystemControlResult(
                operation="bluetooth_status",
                success=True,
                actual_value=state_str,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=msg,
                data={
                    "supported": True,
                    "enabled": is_on,
                    "state": state_str,
                    "devices": devices,
                    "connected_devices": connected,
                },
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="bluetooth_status",
                success=False,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to check Bluetooth status: {exc}",
            )

    def set_enabled(self, enabled: bool) -> SystemControlResult:
        t0 = time.perf_counter()
        op = "bluetooth_enable" if enabled else "bluetooth_disable"
        try:
            res = self._adapter.set_radio(enabled)
            if not res.get("success"):
                reason = str(res.get("reason") or res.get("access") or "denied")
                cat = (
                    "unsupported_hardware"
                    if "unsupported" in reason.lower()
                    else "permission_error"
                )
                return SystemControlResult(
                    operation=op,
                    success=False,
                    requested_value=enabled,
                    confirmation_required=not enabled,
                    error_category=cat,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=(
                        f"Windows did not permit turning Bluetooth "
                        f"{'on' if enabled else 'off'} ({reason})."
                    ),
                )
            return SystemControlResult(
                operation=op,
                success=True,
                requested_value=enabled,
                actual_value="on" if enabled else "off",
                confirmation_required=not enabled,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Bluetooth turned {'on' if enabled else 'off'}.",
                data={"enabled": enabled},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation=op,
                success=False,
                requested_value=enabled,
                confirmation_required=not enabled,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to set Bluetooth state: {exc}",
            )

    def device_action(self, action: str, device_name: str = "") -> SystemControlResult:
        """Report paired device connectivity; honest unsupported note if RF connect needs UI."""
        t0 = time.perf_counter()
        act = action.strip().lower()
        clean_dev = re.sub(r"\s+", " ", device_name).strip()
        try:
            devices = self._adapter.list_devices()
            if act == "list":
                connected = [d["name"] for d in devices if d.get("connected")]
                msg = (
                    f"Connected Bluetooth devices: {', '.join(connected)}."
                    if connected
                    else f"Bluetooth is active with {len(devices)} paired devices (none active)."
                )
                return SystemControlResult(
                    operation="bluetooth_list",
                    success=True,
                    actual_value=len(devices),
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=msg,
                    data={"devices": devices},
                )
            matched = next(
                (d for d in devices if clean_dev and clean_dev.lower() in d["name"].lower()),
                None,
            )
            if matched is None:
                return SystemControlResult(
                    operation=f"bluetooth_{act}",
                    success=False,
                    requested_value=clean_dev or None,
                    error_category="device_not_found",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    message=f"Could not find a paired Bluetooth device matching '{clean_dev}'.",
                    data={"devices": devices},
                )
            return SystemControlResult(
                operation=f"bluetooth_{act}",
                success=False,
                requested_value=matched["name"],
                error_category="unsupported_hardware",
                confirmation_required=(act == "disconnect"),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=(
                    f"Found '{matched['name']}', but Windows 11 requires Audio/Bluetooth settings "
                    "or disabling Bluetooth radio to drop individual paired audio profiles cleanly."
                ),
                data={"device": matched},
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation=f"bluetooth_{act}",
                success=False,
                requested_value=clean_dev or None,
                error_category="windows_api_error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Bluetooth operation failed: {exc}",
            )
