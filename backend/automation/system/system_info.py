"""Windows 11 system information (CPU, RAM, disk, GPU, OS, uptime, displays)."""

from __future__ import annotations

import datetime as dt
import os
import platform
import shutil
import socket
import subprocess
import time
from typing import Any

import psutil

from automation.system.models import SystemControlResult


class SystemInfoService:
    """Reads live Windows hardware and OS metrics without background polling overhead."""

    @staticmethod
    def get_gpu_info() -> dict[str, Any]:
        """Query primary GPU via nvidia-smi when available."""
        nvsmi = shutil.which("nvidia-smi")
        if nvsmi:
            try:
                res = subprocess.run(
                    [
                        nvsmi,
                        "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    shell=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 5:
                        return {
                            "available": True,
                            "name": parts[0],
                            "vram_total_mb": int(float(parts[1])),
                            "vram_used_mb": int(float(parts[2])),
                            "utilization_percent": int(float(parts[3])),
                            "temperature_c": float(parts[4]),
                        }
            except Exception:  # noqa: BLE001
                pass
        return {"available": False, "name": None}

    @staticmethod
    def get_display_info() -> list[dict[str, Any]]:
        """Enumerate active display monitors via Win32 EnumDisplayMonitors."""
        if os.name != "nt":
            return []
        try:
            import win32api

            displays: list[dict[str, Any]] = []
            for idx, (hmon, _hdc, rect) in enumerate(win32api.EnumDisplayMonitors(), start=1):
                info = win32api.GetMonitorInfo(hmon)
                w = int(rect[2] - rect[0])
                h = int(rect[3] - rect[1])
                displays.append(
                    {
                        "index": idx,
                        "device": str(info.get("Device") or f"DISPLAY{idx}"),
                        "primary": bool(info.get("Flags", 0) & 1),
                        "width": w,
                        "height": h,
                    }
                )
            return displays
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _has_network_interface() -> bool:
        try:
            for name, addrs in psutil.net_if_addrs().items():
                if "loopback" in name.lower():
                    continue
                stats = psutil.net_if_stats().get(name)
                if stats and stats.isup:
                    for a in addrs:
                        if a.family in (socket.AF_INET, socket.AF_INET6) and a.address:
                            return True
        except Exception:  # noqa: BLE001
            return False
        return False

    def collect(self, *, focus: str = "summary") -> SystemControlResult:
        """Collect structured system telemetry scoped neatly to the user's question."""
        t0 = time.perf_counter()
        try:
            cpu_pct = round(float(psutil.cpu_percent(interval=0.1)), 1)
            mem = psutil.virtual_memory()
            ram_pct = round(float(mem.percent), 1)
            ram_used_gb = round(float(mem.used) / (1024**3), 2)
            ram_avail_gb = round(float(mem.available) / (1024**3), 2)
            ram_total_gb = round(float(mem.total) / (1024**3), 2)

            disk = psutil.disk_usage(os.path.abspath(os.sep))
            disk_pct = round(float(disk.percent), 1)
            disk_free_gb = round(float(disk.free) / (1024**3), 1)
            disk_total_gb = round(float(disk.total) / (1024**3), 1)

            boot_ts = psutil.boot_time()
            uptime_sec = max(0, int(time.time() - boot_ts))
            uptime_hours = round(uptime_sec / 3600.0, 1)
            gpu = self.get_gpu_info()
            displays = self.get_display_info()
            net_up = self._has_network_interface()
            os_ver = f"{platform.system()} {platform.release()} ({platform.version()})"
            now_str = dt.datetime.now().strftime("%I:%M %p, %A %d %B %Y")

            payload: dict[str, Any] = {
                "focus": focus,
                "cpu_percent": cpu_pct,
                "cpu_cores_logical": psutil.cpu_count(logical=True) or 0,
                "ram_percent": ram_pct,
                "ram_used_gb": ram_used_gb,
                "ram_available_gb": ram_avail_gb,
                "ram_total_gb": ram_total_gb,
                "disk_percent": disk_pct,
                "disk_free_gb": disk_free_gb,
                "disk_total_gb": disk_total_gb,
                "gpu": gpu,
                "os_version": os_ver,
                "uptime_hours": uptime_hours,
                "system_time": now_str,
                "displays": displays,
                "network_up": net_up,
            }

            f_low = focus.lower()
            if "gpu" in f_low:
                msg = (
                    f"Primary GPU: {gpu['name']} "
                    f"({gpu['vram_used_mb']} / {gpu['vram_total_mb']} MB VRAM, "
                    f"{gpu['temperature_c']}°C)."
                    if gpu.get("available")
                    else "No dedicated NVIDIA GPU telemetry detected via nvidia-smi."
                )
            elif any(k in f_low for k in ("ram", "memory")):
                msg = (
                    f"RAM usage is {ram_pct}% ({ram_used_gb} GB used of {ram_total_gb} GB; "
                    f"{ram_avail_gb} GB available)."
                )
            elif any(k in f_low for k in ("cpu", "processor")):
                cores = payload["cpu_cores_logical"]
                msg = f"CPU usage is currently {cpu_pct}% across {cores} logical cores."
            elif any(k in f_low for k in ("disk", "storage", "space")):
                msg = (
                    f"System drive has {disk_free_gb} GB free out of {disk_total_gb} GB "
                    f"({disk_pct}% used)."
                )
            elif any(k in f_low for k in ("uptime", "normal", "health")):
                msg = (
                    f"System health looks normal: CPU {cpu_pct}%, RAM {ram_pct}%, "
                    f"disk {disk_free_gb} GB free, uptime {uptime_hours} hours."
                )
            else:
                gpu_part = f", GPU {gpu['name']}" if gpu.get("name") else ""
                net_state = "connected" if net_up else "offline"
                msg = (
                    f"System status: CPU {cpu_pct}%, RAM {ram_pct}% ({ram_avail_gb} GB free), "
                    f"disk {disk_free_gb} GB free{gpu_part}, network {net_state}."
                )

            return SystemControlResult(
                operation="system_info",
                success=True,
                requested_value=focus,
                actual_value={"cpu": cpu_pct, "ram": ram_pct, "disk_free_gb": disk_free_gb},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=msg,
                data=payload,
            )
        except Exception as exc:  # noqa: BLE001
            return SystemControlResult(
                operation="system_info",
                success=False,
                requested_value=focus,
                error_category="monitoring_failure",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message=f"Failed to read system metrics: {exc}",
            )
