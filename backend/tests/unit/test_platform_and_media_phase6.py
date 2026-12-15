"""Unit tests for Universal PlatformRegistry, dynamic Start Menu apps, and MediaController."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from automation.app_launcher import AppLauncher
from automation.browser import BrowserAutomation
from automation.media_control import MediaController, YouTubeVideo
from automation.platform_registry import PlatformCategory, PlatformRegistry
from core.errors import PermissionDeniedError


def test_platform_registry_covers_all_categories_and_custom_platforms(tmp_path: Path) -> None:
    custom_file = tmp_path / "platforms.json"
    reg = PlatformRegistry(custom_file=custom_file)

    for name, expected_id in [
        ("ChatGPT", "chatgpt"),
        ("Google Gemini", "gemini"),
        ("Claude", "claude"),
        ("Perplexity", "perplexity"),
        ("GitHub", "github"),
        ("my Google Drive", "google_drive"),
        ("Canva", "canva"),
        ("Spotify", "spotify"),
        ("Flipkart", "flipkart"),
    ]:
        entry = reg.resolve(name)
        assert entry is not None, f"Failed to resolve {name}"
        assert entry.id == expected_id

    added = reg.add_custom_platform(
        name="MDN Web Docs",
        base_url="https://developer.mozilla.org",
        category=PlatformCategory.DEVELOPMENT,
        search_url_template="https://developer.mozilla.org/en-US/search?q={query}",
        aliases=["mdn"],
    )
    assert added.id == "mdn_web_docs"

    # Reload from JSON to verify persistence
    reg2 = PlatformRegistry(custom_file=custom_file)
    resolved = reg2.resolve("mdn")
    assert resolved is not None
    assert resolved.build_search_url("flexbox") == (
        "https://developer.mozilla.org/en-US/search?q=flexbox"
    )


def test_browser_search_distinguishes_url_template_vs_open_only() -> None:
    opened_urls: list[str] = []
    copied: list[str] = []
    browser = BrowserAutomation(
        opener=lambda url: opened_urls.append(url) or True,
        clipboard_writer=lambda text: copied.append(text),
    )

    # Direct URL search (GitHub)
    gh = browser.search_platform("GitHub", "MERN stack projects")
    assert gh.opened is True
    assert gh.action_kind == "search_url_opened"
    assert gh.submitted_automatically is True
    assert "github.com/search?q=MERN+stack+projects" in gh.url

    # AI query URL (ChatGPT) -> honest about login/submit
    cgpt = browser.search_platform("ChatGPT", "how to build an AI agent")
    assert cgpt.opened is True
    assert cgpt.action_kind == "open_only_prepared"
    assert cgpt.submitted_automatically is False
    assert "chatgpt.com/?q=how+to+build+an+AI+agent" in cgpt.url

    # Open-only AI platform (Gemini) -> never claims query submitted
    gem = browser.search_platform("Gemini", "explain RAG")
    assert gem.opened is True
    assert gem.action_kind == "open_only_prepared"
    assert gem.submitted_automatically is False
    assert gem.url == "https://gemini.google.com/app"
    assert copied[-1] == "explain RAG"
    assert "not auto-submitted" in gem.message

    # Unknown platform handling
    unk = browser.search_platform("ZorgonUnknownPlatform", "test")
    assert unk.opened is False
    assert unk.action_kind == "not_found"


def test_dynamic_start_menu_discovery_and_missing_app_handling(tmp_path: Path) -> None:
    programs = tmp_path / "Programs"
    programs.mkdir()
    fake_lnk = programs / "Discord.lnk"
    fake_lnk.write_bytes(b"lnk")
    # Installer shortcuts must be excluded
    (programs / "Uninstall Discord.lnk").write_bytes(b"lnk")

    launched: list[list[str]] = []
    launcher = AppLauncher(
        spawner=lambda cmd: launched.append(cmd) or SimpleNamespace(pid=777),
        start_menu_roots=[programs],
    )
    discovered = launcher.discover_start_menu_apps()
    assert "discord" in discovered
    assert "uninstall discord" not in discovered

    res = launcher.launch("Discord")
    assert res.launched is True
    assert res.target == str(fake_lnk)

    with pytest.raises(PermissionDeniedError):
        launcher.launch("TotallyMissingDesktopAppXYZ")


def test_media_controller_youtube_and_non_toggle_controls() -> None:
    opened_urls: list[str] = []
    keys_sent: list[int] = []
    mute_calls: list[bool] = []
    vol_deltas: list[int] = []

    class _FakeAudio:
        def __init__(self) -> None:
            self.vol = 50
            self.muted = False

        def get_state(self):
            return self.vol, self.muted

        def set_mute(self, mute: bool):
            mute_calls.append(mute)
            self.muted = mute
            return self.vol, self.muted

        def adjust_volume(self, delta: int):
            vol_deltas.append(delta)
            self.vol = max(0, min(100, self.vol + delta))
            return self.vol, self.muted

    def fake_yt(query: str, limit: int):
        return [
            YouTubeVideo(
                index=1,
                title=f"{query} Official Video",
                url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                channel="Official",
                duration_seconds=210,
            )
        ][:limit]

    browser = BrowserAutomation(opener=lambda u: opened_urls.append(u) or True)
    mc = MediaController(
        browser=browser,
        audio_adapter=_FakeAudio(),  # type: ignore[arg-type]
        yt_extractor=fake_yt,
        key_sender=lambda vk: keys_sent.append(vk),
    )

    search_res = mc.search_youtube("relaxing music", limit=3)
    assert search_res.success is True
    assert len(search_res.results) == 1

    play_res = mc.play_youtube("Saiyaara")
    assert play_res.success is True
    assert play_res.playback_state == "playing"
    assert opened_urls == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]

    # Pause -> Pause again should NOT blindly re-toggle key
    p1 = mc.control("pause")
    assert p1.playback_state == "paused"
    assert len(keys_sent) == 1
    p2 = mc.control("pause")
    assert p2.playback_state == "paused"
    assert len(keys_sent) == 1

    # Mute and Unmute are explicit non-toggle calls
    mc.control("mute")
    mc.control("unmute")
    assert mute_calls == [True, False]

    up = mc.control("volume_up")
    assert up.volume_percent == 60
    assert vol_deltas == [10]

    # play_another picks an unplayed track and replay reopens the last track cleanly
    def multi_yt(query: str, limit: int):
        return [
            YouTubeVideo(1, f"{query} 1", "https://www.youtube.com/watch?v=vid1", "Artist A", 200),
            YouTubeVideo(2, f"{query} 2", "https://www.youtube.com/watch?v=vid2", "Artist B", 210),
        ][:limit]

    mc2 = MediaController(
        browser=BrowserAutomation(opener=lambda u: opened_urls.append(u) or True),
        audio_adapter=_FakeAudio(),  # type: ignore[arg-type]
        yt_extractor=multi_yt,
        key_sender=lambda vk: keys_sent.append(vk),
    )
    first = mc2.play_youtube("popular music song")
    assert first.video is not None and first.video.url.endswith("vid1")
    another = mc2.play_another()
    assert another.success is True
    assert another.video is not None and another.video.url.endswith("vid2")
    again = mc2.replay()
    assert again.success is True
    assert again.video is not None and again.video.url.endswith("vid2")
