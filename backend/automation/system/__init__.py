"""Phase 7 Windows system control and device management package."""

from automation.system.battery_monitor import BatteryMonitor
from automation.system.bluetooth_control import BluetoothController
from automation.system.brightness_control import BrightnessController
from automation.system.models import SystemControlResult
from automation.system.power_control import PowerController
from automation.system.process_control import CRITICAL_SYSTEM_PROCESSES, ProcessController
from automation.system.system_info import SystemInfoService
from automation.system.system_manager import SystemControlManager
from automation.system.wifi_control import WifiController

__all__ = [
    "BatteryMonitor",
    "BluetoothController",
    "BrightnessController",
    "CRITICAL_SYSTEM_PROCESSES",
    "PowerController",
    "ProcessController",
    "SystemControlManager",
    "SystemControlResult",
    "SystemInfoService",
    "WifiController",
]
