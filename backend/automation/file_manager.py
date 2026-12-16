"""Scoped Windows file and folder search, numbered selection, and safe opening."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.errors import PermissionDeniedError

EXCLUDED_DIRS: set[str] = {
    "node_modules",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "appdata",
    "$recycle.bin",
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
}

SENSITIVE_PATH_PARTS: set[str] = {
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    "credentials",
}

SENSITIVE_FILENAMES: set[str] = {
    ".env",
    "id_rsa",
    "id_ed25519",
}


@dataclass(frozen=True, slots=True)
class FileMatch:
    """Single numbered search match."""

    index: int
    name: str
    path: str
    parent_dir: str
    is_dir: bool
    size_bytes: int


def get_known_folders(home_dir: Path | None = None) -> dict[str, Path]:
    """Return standard Windows user folders."""
    home = home_dir or Path.home()
    return {
        "desktop": home / "Desktop",
        "documents": home / "Documents",
        "downloads": home / "Downloads",
        "pictures": home / "Pictures",
        "videos": home / "Videos",
        "music": home / "Music",
    }


def is_sensitive_path(path: Path) -> bool:
    """Detect credential or private key paths that require explicit confirmation."""
    parts = {p.lower() for p in path.parts}
    if parts & SENSITIVE_PATH_PARTS:
        return True
    if path.name.lower() in SENSITIVE_FILENAMES:
        return True
    return False


class FileManager:
    """Searches user folders safely and maintains numbered selection state."""

    def __init__(
        self,
        *,
        search_roots: list[Path] | None = None,
        known_folders: dict[str, Path] | None = None,
        opener: Any = None,
    ) -> None:
        self._known_folders = known_folders or get_known_folders()
        if search_roots is not None:
            self._search_roots = list(search_roots)
        else:
            self._search_roots = [p for p in self._known_folders.values() if p.exists()]
        self._opener = opener
        self._last_results: list[FileMatch] = []

    @property
    def last_results(self) -> list[FileMatch]:
        """Most recent numbered search results."""
        return list(self._last_results)

    def list_known_folders(self) -> list[dict[str, Any]]:
        """Return standard Windows folders and whether each exists."""
        return [
            {"key": key, "label": key.title(), "path": str(path), "exists": path.exists()}
            for key, path in self._known_folders.items()
        ]

    def search(
        self,
        query: str,
        *,
        extension: str | None = None,
        root: str | None = None,
        limit: int = 10,
        max_depth: int = 4,
    ) -> list[FileMatch]:
        """Search files and folders by name/extension across approved roots."""
        cleaned_query = query.strip().lower()
        norm_ext = f".{extension.lstrip('.').lower()}" if extension else None

        roots: list[Path] = []
        if root:
            root_key = root.strip().lower()
            if root_key in self._known_folders:
                candidate = self._known_folders[root_key]
            else:
                candidate = Path(root)
            if candidate.exists() and not is_sensitive_path(candidate):
                roots = [candidate]
        else:
            roots = [r for r in self._search_roots if r.exists()]

        scored: list[tuple[int, FileMatch]] = []
        seen_paths: set[str] = set()

        def _walk(current: Path, depth: int) -> None:
            if depth > max_depth or len(scored) >= limit * 5:
                return
            try:
                with os.scandir(current) as entries:
                    for entry in entries:
                        name = entry.name
                        lower_name = name.lower()
                        try:
                            is_dir = entry.is_dir(follow_symlinks=False)
                        except OSError:
                            continue

                        if is_dir and lower_name in EXCLUDED_DIRS:
                            continue

                        entry_path = Path(entry.path)
                        if is_sensitive_path(entry_path):
                            continue

                        ext_ok = (not norm_ext) or (not is_dir and lower_name.endswith(norm_ext))
                        name_ok = (not cleaned_query) or (cleaned_query in lower_name)

                        if ext_ok and name_ok:
                            resolved_str = str(entry_path)
                            if resolved_str not in seen_paths:
                                seen_paths.add(resolved_str)
                                try:
                                    size = 0 if is_dir else entry.stat().st_size
                                except OSError:
                                    size = 0
                                score = 0
                                if lower_name == cleaned_query:
                                    score = 3
                                elif cleaned_query and lower_name.startswith(cleaned_query):
                                    score = 2
                                else:
                                    score = 1
                                scored.append(
                                    (
                                        score,
                                        FileMatch(
                                            index=0,
                                            name=name,
                                            path=resolved_str,
                                            parent_dir=str(entry_path.parent),
                                            is_dir=is_dir,
                                            size_bytes=size,
                                        ),
                                    )
                                )

                        if is_dir:
                            _walk(entry_path, depth + 1)
            except (PermissionError, OSError):
                return

        for base in roots:
            _walk(base, 0)

        scored.sort(key=lambda item: (-item[0], item[1].is_dir is False, item[1].name.lower()))
        numbered = [
            FileMatch(
                index=idx + 1,
                name=m.name,
                path=m.path,
                parent_dir=m.parent_dir,
                is_dir=m.is_dir,
                size_bytes=m.size_bytes,
            )
            for idx, (_, m) in enumerate(scored[:limit])
        ]
        self._last_results = numbered
        return numbered

    def open_target(self, target: str, *, user_confirmed: bool = False) -> tuple[bool, str, str]:
        """Open a known folder alias or validated file/folder path."""
        cleaned = target.strip().rstrip(".!?")
        lowered = cleaned.lower()

        if lowered in self._known_folders:
            path = self._known_folders[lowered]
        else:
            path = Path(cleaned)
            if not path.exists() and self._last_results:
                # Match by name in last search results if user says "open Python Codes"
                for item in self._last_results:
                    if item.name.lower() == lowered:
                        path = Path(item.path)
                        break

        if not path.exists():
            return False, str(path), f"Path does not exist: {path}"

        if is_sensitive_path(path) and not user_confirmed:
            raise PermissionDeniedError(
                f"Opening sensitive path '{path}' requires explicit confirmation."
            )

        self._launch_path(path)
        return True, str(path), f"Opening {path.name or str(path)}."

    def select_result(
        self, index: int, *, open_containing: bool = False
    ) -> tuple[bool, FileMatch | None, str]:
        """Open (or reveal containing folder for) a numbered item from last search results."""
        if not self._last_results:
            return False, None, "There are no recent file search results to select from."
        match = next((m for m in self._last_results if m.index == index), None)
        if match is None:
            return (
                False,
                None,
                f"Result number {index} is out of range (1–{len(self._last_results)}).",
            )

        path = Path(match.path)
        if not path.exists():
            return False, match, f"Selected path no longer exists: {match.path}"

        if open_containing:
            self.open_containing_folder(match.path)
            return True, match, f"Opening folder containing {match.name}."

        self._launch_path(path)
        return True, match, f"Opening {match.name}."

    def open_containing_folder(self, target_path: str) -> tuple[bool, str]:
        """Open File Explorer highlighting the specified file/folder."""
        path = Path(target_path)
        if not path.exists():
            return False, f"Path does not exist: {target_path}"
        if self._opener is not None:
            self._opener(str(path.parent))
            return True, f"Opening folder containing {path.name}."
        if os.name == "nt":
            subprocess.Popen(["explorer.exe", f"/select,{path}"], shell=False)
        else:
            self._launch_path(path.parent)
        return True, f"Opening folder containing {path.name}."

    def delete_path(self, target_path: str, *, user_confirmed: bool = False) -> tuple[bool, str]:
        """Safely refuse file deletion unless explicitly confirmed and path is non-critical."""
        if not user_confirmed:
            raise PermissionDeniedError(
                f"Deleting '{target_path}' requires explicit user confirmation."
            )
        path = Path(target_path)
        if is_sensitive_path(path):
            raise PermissionDeniedError(
                f"Blocked deletion of sensitive credential/environment path '{path.name}'."
            )
        resolved_low = str(path.resolve() if path.exists() else path).lower()
        protected_markers = ("\\windows\\", "\\program files", "jarvis.db", ".sqlite")
        if any(marker in resolved_low for marker in protected_markers):
            raise PermissionDeniedError(
                f"Blocked deletion of protected system or database path '{path.name}'."
            )
        if not path.exists():
            return False, f"Path does not exist: {target_path}"
        if path.is_dir():
            return False, "Refusing recursive directory deletion for safety."
        path.unlink()
        return True, f"Deleted file: {path.name}."

    def _launch_path(self, path: Path) -> None:
        if self._opener is not None:
            self._opener(str(path))
            return
        if os.name == "nt":
            os.startfile(str(path))  # noqa: S606
        else:
            subprocess.Popen(["xdg-open", str(path)], shell=False)
