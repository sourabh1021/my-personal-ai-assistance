"""Allowlisted and dynamically discovered Windows application launcher."""

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.errors import PermissionDeniedError


@dataclass(frozen=True, slots=True)
class AppSpec:
    """Registered Windows application definition."""

    id: str
    display_name: str
    aliases: tuple[str, ...]
    executables: tuple[str, ...]
    known_paths: tuple[str, ...] = ()
    uri_scheme: str | None = None


@dataclass(frozen=True, slots=True)
class AppLaunchResult:
    """Outcome of launching a validated Windows application."""

    launched: bool
    app_id: str
    display_name: str
    target: str
    pid: int | None
    message: str


APP_SPECS: tuple[AppSpec, ...] = (
    AppSpec(
        id="notepad",
        display_name="Notepad",
        aliases=("notepad", "note pad"),
        executables=("notepad.exe",),
    ),
    AppSpec(
        id="calculator",
        display_name="Calculator",
        aliases=("calculator", "calc"),
        executables=("calc.exe",),
    ),
    AppSpec(
        id="paint",
        display_name="Paint",
        aliases=("paint", "mspaint", "ms paint"),
        executables=("mspaint.exe",),
    ),
    AppSpec(
        id="file_explorer",
        display_name="File Explorer",
        aliases=("file explorer", "explorer", "windows explorer"),
        executables=("explorer.exe",),
    ),
    AppSpec(
        id="command_prompt",
        display_name="Command Prompt",
        aliases=("command prompt", "cmd"),
        executables=("cmd.exe",),
    ),
    AppSpec(
        id="powershell",
        display_name="PowerShell",
        aliases=("powershell", "windows powershell"),
        executables=("powershell.exe", "pwsh.exe"),
    ),
    AppSpec(
        id="vscode",
        display_name="Visual Studio Code",
        aliases=("vs code", "vscode", "visual studio code", "code"),
        executables=("Code.exe", "code.cmd"),
        known_paths=(
            r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe",
            r"%ProgramFiles%\Microsoft VS Code\Code.exe",
        ),
    ),
    AppSpec(
        id="chrome",
        display_name="Google Chrome",
        aliases=("chrome", "google chrome"),
        executables=("chrome.exe",),
        known_paths=(
            r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
            r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
            r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
        ),
    ),
    AppSpec(
        id="edge",
        display_name="Microsoft Edge",
        aliases=("edge", "microsoft edge", "msedge"),
        executables=("msedge.exe",),
        known_paths=(
            r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
            r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
        ),
    ),
    AppSpec(
        id="task_manager",
        display_name="Task Manager",
        aliases=("task manager", "taskmgr"),
        executables=("taskmgr.exe",),
    ),
    AppSpec(
        id="settings",
        display_name="Windows Settings",
        aliases=("settings", "windows settings"),
        executables=(),
        uri_scheme="ms-settings:",
    ),
    AppSpec(
        id="spotify_desktop",
        display_name="Spotify",
        aliases=("spotify desktop", "spotify app"),
        executables=("Spotify.exe",),
        known_paths=(r"%APPDATA%\Spotify\Spotify.exe",),
    ),
    AppSpec(
        id="discord_desktop",
        display_name="Discord",
        aliases=("discord desktop", "discord app"),
        executables=("Discord.exe",),
        known_paths=(r"%LOCALAPPDATA%\Discord\Update.exe",),
    ),
)

ALIAS_TO_SPEC: dict[str, AppSpec] = {alias: spec for spec in APP_SPECS for alias in spec.aliases}

BLOCKED_SHORTCUT_NAMES = ("uninstall", "unins000", "setup", "installer", "update", "repair")


def _lookup_windows_app_path(exe_name: str) -> str | None:
    """Query HKLM/HKCU App Paths registry safely on Windows."""
    if os.name != "nt":
        return None
    import winreg

    subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _ = winreg.QueryValueEx(key, "")
                if value and Path(str(value)).exists():
                    return str(value)
        except OSError:
            continue
    return None


def _safe_exists(path: Path) -> bool:
    """Return True if path exists, safely returning False on PermissionError/OSError."""
    try:
        return path.exists()
    except OSError:
        return False


def _start_menu_roots() -> list[Path]:
    """Return standard Windows Start Menu shortcut directories."""
    roots: list[Path] = []
    for var, rel in (
        ("ProgramData", r"Microsoft\Windows\Start Menu\Programs"),
        ("APPDATA", r"Microsoft\Windows\Start Menu\Programs"),
    ):
        base = os.environ.get(var, "")
        if base:
            candidate = Path(base) / rel
            if _safe_exists(candidate):
                roots.append(candidate)
    return roots


class AppLauncher:
    """Discovers and launches validated Windows desktop apps without shell=True."""

    def __init__(
        self,
        spawner: Any = None,
        uri_opener: Any = None,
        start_menu_roots: list[Path] | None = None,
    ) -> None:
        self._spawner = spawner
        self._uri_opener = uri_opener
        self._start_menu_roots = start_menu_roots

    def resolve_executable(self, spec: AppSpec) -> str | None:
        """Resolve an installed executable path or URI scheme for a core app."""
        if spec.uri_scheme:
            return spec.uri_scheme

        for raw_path in spec.known_paths:
            expanded = Path(os.path.expandvars(raw_path))
            if _safe_exists(expanded):
                return str(expanded)

        for exe in spec.executables:
            found = shutil.which(exe)
            if found:
                return found
            reg_found = _lookup_windows_app_path(exe)
            if reg_found:
                return reg_found

        return None

    def discover_start_menu_apps(self) -> dict[str, tuple[str, Path]]:
        """Discover non-installer .lnk shortcuts inside Windows Start Menu directories."""
        roots = (
            self._start_menu_roots if self._start_menu_roots is not None else _start_menu_roots()
        )
        discovered: dict[str, tuple[str, Path]] = {}
        for root in roots:
            if not _safe_exists(root):
                continue
            try:
                for lnk in root.rglob("*.lnk"):
                    stem = lnk.stem.strip()
                    lower_stem = stem.lower()
                    if any(bad in lower_stem for bad in BLOCKED_SHORTCUT_NAMES):
                        continue
                    if lower_stem not in discovered:
                        discovered[lower_stem] = (stem, lnk)
            except OSError:
                continue
        return discovered

    def list_apps(self) -> list[dict[str, Any]]:
        """List core registered apps plus dynamically discovered Start Menu apps."""
        items: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for spec in APP_SPECS:
            resolved = self.resolve_executable(spec)
            seen_names.add(spec.display_name.lower())
            items.append(
                {
                    "id": spec.id,
                    "display_name": spec.display_name,
                    "aliases": list(spec.aliases),
                    "available": resolved is not None,
                    "resolved_path": resolved,
                    "source": "registry",
                }
            )

        for lower_name, (display, lnk_path) in sorted(self.discover_start_menu_apps().items()):
            if lower_name in seen_names or lower_name in ALIAS_TO_SPEC:
                continue
            items.append(
                {
                    "id": f"shortcut_{lower_name.replace(' ', '_')}",
                    "display_name": display,
                    "aliases": [lower_name],
                    "available": True,
                    "resolved_path": str(lnk_path),
                    "source": "start_menu",
                }
            )
        return items

    def is_known_app_name(self, app_name: str) -> bool:
        """Check whether app_name matches either core apps or Start Menu shortcuts."""
        key = app_name.strip().lower().rstrip(".!?")
        if key in ALIAS_TO_SPEC:
            return True
        shortcuts = self.discover_start_menu_apps()
        return key in shortcuts or any(key in s_name for s_name in shortcuts if len(key) >= 4)

    def launch(self, app_name: str) -> AppLaunchResult:
        """Validate app against allowlist or Start Menu shortcuts and launch it cleanly."""
        key = app_name.strip().lower().rstrip(".!?")
        spec = ALIAS_TO_SPEC.get(key)

        if spec is not None:
            target = self.resolve_executable(spec)
            if target is None:
                # Fallback: check Start Menu shortcut matching display name
                shortcuts = self.discover_start_menu_apps()
                shortcut = shortcuts.get(spec.display_name.lower()) or shortcuts.get(key)
                if shortcut is not None:
                    return self._launch_shortcut(spec.id, shortcut[0], shortcut[1])
                return AppLaunchResult(
                    launched=False,
                    app_id=spec.id,
                    display_name=spec.display_name,
                    target="",
                    pid=None,
                    message=(
                        f"{spec.display_name} does not appear to be installed on this computer."
                    ),
                )

            if spec.uri_scheme:
                return self._launch_uri(spec, target)
            return self._launch_exe(spec.id, spec.display_name, target)

        # Dynamic Start Menu shortcut lookup (e.g. "Open Discord", "Open Spotify", "Open VLC")
        shortcuts = self.discover_start_menu_apps()
        match = shortcuts.get(key)
        if match is None and len(key) >= 4:
            for s_key, s_val in shortcuts.items():
                if s_key.startswith(key) or key in s_key.split():
                    match = s_val
                    break

        if match is not None:
            return self._launch_shortcut(f"shortcut_{key}", match[0], match[1])

        # Registered Windows App Paths lookup (e.g. "winword.exe" -> "winword")
        exe_candidate = key if key.endswith(".exe") else f"{key}.exe"
        reg_exe = _lookup_windows_app_path(exe_candidate)
        if reg_exe:
            return self._launch_exe(f"app_path_{key}", app_name.strip(), reg_exe)

        raise PermissionDeniedError(
            f"Application '{app_name}' was not found in the approved registry or installed apps."
        )

    def _launch_uri(self, spec: AppSpec, target: str) -> AppLaunchResult:
        try:
            if self._uri_opener is not None:
                self._uri_opener(target)
            elif os.name == "nt":
                os.startfile(target)  # noqa: S606
            else:
                raise OSError("Windows URI launch unavailable on this platform")
            return AppLaunchResult(
                launched=True,
                app_id=spec.id,
                display_name=spec.display_name,
                target=target,
                pid=None,
                message=f"Opening {spec.display_name}.",
            )
        except OSError as exc:
            return AppLaunchResult(
                launched=False,
                app_id=spec.id,
                display_name=spec.display_name,
                target=target,
                pid=None,
                message=f"Failed to open {spec.display_name}: {exc}",
            )

    def _launch_shortcut(self, app_id: str, display_name: str, lnk_path: Path) -> AppLaunchResult:
        if not lnk_path.exists():
            return AppLaunchResult(
                launched=False,
                app_id=app_id,
                display_name=display_name,
                target=str(lnk_path),
                pid=None,
                message=f"Shortcut for {display_name} no longer exists.",
            )
        try:
            if self._spawner is not None:
                proc = self._spawner([str(lnk_path)])
                pid = getattr(proc, "pid", None)
            elif os.name == "nt":
                os.startfile(str(lnk_path))  # noqa: S606
                pid = None
            else:
                raise OSError("Windows shortcut launch unavailable on this platform")
            return AppLaunchResult(
                launched=True,
                app_id=app_id,
                display_name=display_name,
                target=str(lnk_path),
                pid=pid,
                message=f"Launching {display_name}.",
            )
        except OSError as exc:
            return AppLaunchResult(
                launched=False,
                app_id=app_id,
                display_name=display_name,
                target=str(lnk_path),
                pid=None,
                message=f"Failed to launch {display_name}: {exc}",
            )

    def _launch_exe(self, app_id: str, display_name: str, target: str) -> AppLaunchResult:
        try:
            if self._spawner is not None:
                proc = self._spawner([target])
            else:
                flags = 0
                if os.name == "nt":
                    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                cmd = ["cmd.exe", "/c", target] if target.lower().endswith(".cmd") else [target]
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=flags,
                    shell=False,
                )
            pid = getattr(proc, "pid", None)
            return AppLaunchResult(
                launched=True,
                app_id=app_id,
                display_name=display_name,
                target=target,
                pid=int(pid) if pid is not None else None,
                message=f"Launching {display_name}.",
            )
        except OSError as exc:
            return AppLaunchResult(
                launched=False,
                app_id=app_id,
                display_name=display_name,
                target=target,
                pid=None,
                message=f"Failed to launch {display_name}: {exc}",
            )
