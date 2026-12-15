"""Unit tests for BrowserAutomation, AppLauncher, and FileManager."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from automation.app_launcher import AppLauncher
from automation.browser import BrowserAutomation
from automation.file_manager import FileManager
from core.errors import PermissionDeniedError


def test_browser_automation_opens_youtube_gmail_github_and_blocks_unsafe() -> None:
    launched: list[str] = []
    browser = BrowserAutomation(opener=lambda url: launched.append(url) or True)

    yt = browser.open_website("youtube")
    assert yt.opened is True
    assert yt.url == "https://www.youtube.com"

    gmail = browser.open_website("gmail")
    assert gmail.opened is True
    assert gmail.url == "https://mail.google.com"

    gh = browser.open_website("github")
    assert gh.opened is True
    assert gh.url == "https://github.com"

    search = browser.google_search("FastAPI tutorials")
    assert search.opened is True
    assert "google.com/search?q=FastAPI+tutorials" in search.url

    with pytest.raises(PermissionDeniedError):
        browser.open_website("javascript:alert(1)")

    with pytest.raises(PermissionDeniedError):
        browser.open_website("https://evil-unapproved-site.example")


def test_app_launcher_validates_allowlist_and_spawns_safely() -> None:
    spawned: list[list[str]] = []

    def fake_spawn(cmd: list[str]):
        spawned.append(cmd)
        return SimpleNamespace(pid=4321)

    launcher = AppLauncher(spawner=fake_spawn)
    res = launcher.launch("notepad")
    assert res.launched is True
    assert res.pid == 4321
    assert "notepad" in res.target.lower()
    assert len(spawned) == 1

    with pytest.raises(PermissionDeniedError):
        launcher.launch("arbitrary_unknown_tool.exe")


def test_file_manager_search_numbered_select_and_confirmation_gate(tmp_path: Path) -> None:
    docs = tmp_path / "Documents"
    docs.mkdir()
    proj = docs / "Python Project"
    proj.mkdir()
    notes = docs / "Python Notes.txt"
    notes.write_text("hello", encoding="utf-8")

    # Excluded directories & sensitive files must not appear in search results
    nm = docs / "node_modules"
    nm.mkdir()
    (nm / "Python Secret.js").write_text("x", encoding="utf-8")
    (docs / ".env").write_text("SECRET=1", encoding="utf-8")

    opened_paths: list[str] = []
    fm = FileManager(
        search_roots=[docs],
        known_folders={"documents": docs},
        opener=lambda p: opened_paths.append(p) or True,
    )

    matches = fm.search("Python")
    assert len(matches) == 2
    assert matches[0].index == 1
    assert matches[1].index == 2
    assert all("node_modules" not in m.path for m in matches)

    ok, match, _ = fm.select_result(2)
    assert ok is True
    assert match is not None
    assert opened_paths == [match.path]

    # Sensitive path & deletion require explicit confirmation
    with pytest.raises(PermissionDeniedError):
        fm.open_target(str(docs / ".env"), user_confirmed=False)

    with pytest.raises(PermissionDeniedError):
        fm.delete_path(str(notes), user_confirmed=False)

    deleted_ok, _ = fm.delete_path(str(notes), user_confirmed=True)
    assert deleted_ok is True
    assert not notes.exists()
