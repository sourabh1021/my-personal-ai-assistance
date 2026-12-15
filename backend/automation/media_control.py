"""Real YouTube search/playback via yt-dlp and Windows media/audio controls."""

import ctypes
import logging
import os
from dataclasses import dataclass
from typing import Any

from automation.browser import BrowserAutomation

logger = logging.getLogger("jarvis.automation.media")

VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_STOP = 0xB2
VK_MEDIA_PLAY_PAUSE = 0xB3
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002


@dataclass(frozen=True, slots=True)
class YouTubeVideo:
    """Metadata for a YouTube video resolved via yt-dlp."""

    index: int
    title: str
    url: str
    channel: str
    duration_seconds: int | None


@dataclass(frozen=True, slots=True)
class MediaActionResult:
    """Result of a YouTube search, playback, or media control operation."""

    success: bool
    action: str
    playback_state: str
    message: str
    video: YouTubeVideo | None = None
    results: tuple[YouTubeVideo, ...] = ()
    volume_percent: int | None = None
    muted: bool | None = None


class WindowsAudioAdapter:
    """Non-toggle Windows Core Audio volume and mute control via pycaw."""

    def _get_endpoint(self) -> Any:
        if os.name != "nt":
            raise RuntimeError("Windows Core Audio is only available on Windows.")
        try:
            import pythoncom

            pythoncom.CoInitialize()
        except Exception:  # noqa: BLE001
            pass

        from pycaw.pycaw import AudioUtilities

        speakers = AudioUtilities.GetSpeakers()
        return speakers.EndpointVolume

    def get_state(self) -> tuple[int, bool]:
        """Return `(volume_percent, is_muted)`."""
        ep = self._get_endpoint()
        level = round(float(ep.GetMasterVolumeLevelScalar()) * 100)
        muted = bool(ep.GetMute())
        return level, muted

    def set_mute(self, mute: bool) -> tuple[int, bool]:
        """Explicitly set mute state (never blind toggle)."""
        ep = self._get_endpoint()
        ep.SetMute(1 if mute else 0, None)
        level = round(float(ep.GetMasterVolumeLevelScalar()) * 100)
        return level, bool(ep.GetMute())

    def adjust_volume(self, delta_percent: int) -> tuple[int, bool]:
        """Step master volume up or down safely within 0..100%."""
        ep = self._get_endpoint()
        current = float(ep.GetMasterVolumeLevelScalar())
        target = max(0.0, min(1.0, current + (delta_percent / 100.0)))
        ep.SetMasterVolumeLevelScalar(target, None)
        level = round(float(ep.GetMasterVolumeLevelScalar()) * 100)
        return level, bool(ep.GetMute())


def _send_media_vk(vk_code: int) -> None:
    if os.name != "nt":
        raise RuntimeError("Windows media keys are only supported on Windows.")
    user32 = ctypes.windll.user32
    user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY, 0)
    user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)


class MediaController:
    """Coordinates yt-dlp YouTube resolution, browser playback, and media keys."""

    def __init__(
        self,
        *,
        browser: BrowserAutomation,
        audio_adapter: WindowsAudioAdapter | None = None,
        yt_extractor: Any = None,
        key_sender: Any = None,
    ) -> None:
        self._browser = browser
        self._audio = audio_adapter or WindowsAudioAdapter()
        self._yt_extractor = yt_extractor
        self._key_sender = key_sender or _send_media_vk

        self._playback_state: str = "stopped"  # 'stopped' | 'playing' | 'paused'
        self._last_video: YouTubeVideo | None = None
        self._last_query: str = ""
        self._played_urls: list[str] = []
        self._last_search_results: list[YouTubeVideo] = []

    def status(self) -> dict[str, Any]:
        """Return current tracked playback and audio state."""
        volume_pct: int | None = None
        muted: bool | None = None
        try:
            volume_pct, muted = self._audio.get_state()
        except Exception:  # noqa: BLE001
            pass

        return {
            "playback_state": self._playback_state,
            "last_video": (
                {
                    "title": self._last_video.title,
                    "url": self._last_video.url,
                    "channel": self._last_video.channel,
                    "duration_seconds": self._last_video.duration_seconds,
                }
                if self._last_video
                else None
            ),
            "volume_percent": volume_pct,
            "muted": muted,
            "limitation_note": (
                "YouTube playback opens in your default browser; pause/resume/next/previous "
                "use Windows media transport keys and depend on active Windows media session focus."
            ),
        }

    def search_youtube(self, query: str, *, limit: int = 5) -> MediaActionResult:
        """Search YouTube via yt-dlp without opening browser automatically."""
        cleaned = query.strip()
        if not cleaned:
            return MediaActionResult(
                success=False,
                action="youtube_search",
                playback_state=self._playback_state,
                message="Please tell me what to search on YouTube.",
            )

        try:
            videos = self._extract_yt_results(cleaned, limit=limit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("yt-dlp search failed for '%s': %s", cleaned, exc)
            return MediaActionResult(
                success=False,
                action="youtube_search",
                playback_state=self._playback_state,
                message=f"YouTube search failed: {exc}",
            )

        if not videos:
            return MediaActionResult(
                success=False,
                action="youtube_search",
                playback_state=self._playback_state,
                message=f"No YouTube videos were found for '{cleaned}'.",
            )

        self._last_search_results = videos
        lines = [f"{v.index}. {v.title}" for v in videos]
        return MediaActionResult(
            success=True,
            action="youtube_search",
            playback_state=self._playback_state,
            message=f"Top YouTube results for '{cleaned}':\n" + "\n".join(lines),
            results=tuple(videos),
        )

    def play_youtube(self, query: str, *, exclude_played: bool = False) -> MediaActionResult:
        """Resolve YouTube result via yt-dlp and launch its actual video URL."""
        cleaned = query.strip()
        if not cleaned:
            return MediaActionResult(
                success=False,
                action="youtube_play",
                playback_state=self._playback_state,
                message="Please specify a song or video name to play.",
            )

        fetch_limit = 6 if exclude_played else 1
        try:
            videos = self._extract_yt_results(cleaned, limit=fetch_limit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("yt-dlp play lookup failed for '%s': %s", cleaned, exc)
            return MediaActionResult(
                success=False,
                action="youtube_play",
                playback_state=self._playback_state,
                message=f"Could not find '{cleaned}' on YouTube: {exc}",
            )

        if not videos:
            return MediaActionResult(
                success=False,
                action="youtube_play",
                playback_state=self._playback_state,
                message=f"No playable YouTube video found for '{cleaned}'.",
            )

        video = videos[0]
        if exclude_played:
            fresh = [v for v in videos if v.url not in self._played_urls]
            if fresh:
                video = fresh[0]
            elif len(videos) > 1:
                video = videos[1]

        opened = self._browser._launch_url(video.url)
        if not opened:
            return MediaActionResult(
                success=False,
                action="youtube_play",
                playback_state=self._playback_state,
                video=video,
                message=f"Found '{video.title}', but failed to open the browser.",
            )

        self._last_video = video
        self._last_query = cleaned
        if video.url not in self._played_urls:
            self._played_urls.append(video.url)
            self._played_urls = self._played_urls[-20:]
        self._playback_state = "playing"
        return MediaActionResult(
            success=True,
            action="youtube_play",
            playback_state=self._playback_state,
            video=video,
            message=f"Opened '{video.title}' on YouTube in your browser to start playback.",
        )

    def play_another(self) -> MediaActionResult:
        """Search and start a different song based on the recent query or trending music."""
        base_query = self._last_query or "popular music song"
        return self.play_youtube(base_query, exclude_played=True)

    def replay(self) -> MediaActionResult:
        """Re-open the last played YouTube song in the browser."""
        if self._last_video is None:
            return MediaActionResult(
                success=False,
                action="replay",
                playback_state=self._playback_state,
                message="No previous song is active yet. Tell me which song you want to play.",
            )
        opened = self._browser._launch_url(self._last_video.url)
        if not opened:
            return MediaActionResult(
                success=False,
                action="replay",
                playback_state=self._playback_state,
                video=self._last_video,
                message=f"Found '{self._last_video.title}', but failed to reopen the browser.",
            )
        self._playback_state = "playing"
        return MediaActionResult(
            success=True,
            action="replay",
            playback_state="playing",
            video=self._last_video,
            message=f"Reopening '{self._last_video.title}' on YouTube in your browser.",
        )

    def control(self, action: str) -> MediaActionResult:
        """Execute pause, resume, next, previous, stop, volume, mute, or unmute."""
        act = action.strip().lower()

        if act == "mute":
            try:
                vol, muted = self._audio.set_mute(True)
                return MediaActionResult(
                    success=True,
                    action="mute",
                    playback_state=self._playback_state,
                    volume_percent=vol,
                    muted=muted,
                    message="Audio muted.",
                )
            except Exception as exc:  # noqa: BLE001
                return MediaActionResult(
                    success=False,
                    action="mute",
                    playback_state=self._playback_state,
                    message=f"Failed to mute audio: {exc}",
                )

        if act == "unmute":
            try:
                vol, muted = self._audio.set_mute(False)
                return MediaActionResult(
                    success=True,
                    action="unmute",
                    playback_state=self._playback_state,
                    volume_percent=vol,
                    muted=muted,
                    message=f"Audio unmuted (volume {vol}%).",
                )
            except Exception as exc:  # noqa: BLE001
                return MediaActionResult(
                    success=False,
                    action="unmute",
                    playback_state=self._playback_state,
                    message=f"Failed to unmute audio: {exc}",
                )

        if act in {"volume_up", "volume_down"}:
            delta = 10 if act == "volume_up" else -10
            try:
                vol, muted = self._audio.adjust_volume(delta)
                return MediaActionResult(
                    success=True,
                    action=act,
                    playback_state=self._playback_state,
                    volume_percent=vol,
                    muted=muted,
                    message=f"Volume set to {vol}%.",
                )
            except Exception as exc:  # noqa: BLE001
                return MediaActionResult(
                    success=False,
                    action=act,
                    playback_state=self._playback_state,
                    message=f"Failed to adjust volume: {exc}",
                )

        if act == "pause":
            if self._playback_state == "paused":
                return MediaActionResult(
                    success=True,
                    action="pause",
                    playback_state="paused",
                    message="Playback is already paused.",
                )
            try:
                self._key_sender(VK_MEDIA_PLAY_PAUSE)
                self._playback_state = "paused"
                return MediaActionResult(
                    success=True,
                    action="pause",
                    playback_state="paused",
                    message="Pausing playback.",
                )
            except Exception as exc:  # noqa: BLE001
                return MediaActionResult(
                    success=False,
                    action="pause",
                    playback_state=self._playback_state,
                    message=f"Failed to send pause media key: {exc}",
                )

        if act == "resume":
            if self._playback_state == "playing":
                return MediaActionResult(
                    success=True,
                    action="resume",
                    playback_state="playing",
                    message="Playback is already active.",
                )
            try:
                self._key_sender(VK_MEDIA_PLAY_PAUSE)
                self._playback_state = "playing"
                return MediaActionResult(
                    success=True,
                    action="resume",
                    playback_state="playing",
                    message="Resuming playback.",
                )
            except Exception as exc:  # noqa: BLE001
                return MediaActionResult(
                    success=False,
                    action="resume",
                    playback_state=self._playback_state,
                    message=f"Failed to send resume media key: {exc}",
                )

        if act == "play_another":
            return self.play_another()

        if act == "replay":
            return self.replay()

        if act in {"next", "previous", "stop"}:
            vk_map = {
                "next": VK_MEDIA_NEXT_TRACK,
                "previous": VK_MEDIA_PREV_TRACK,
                "stop": VK_MEDIA_STOP,
            }
            try:
                self._key_sender(vk_map[act])
                if act == "stop":
                    self._playback_state = "stopped"
                return MediaActionResult(
                    success=True,
                    action=act,
                    playback_state=self._playback_state,
                    message=f"Sent {act} media control command.",
                )
            except Exception as exc:  # noqa: BLE001
                return MediaActionResult(
                    success=False,
                    action=act,
                    playback_state=self._playback_state,
                    message=f"Failed to send {act} media key: {exc}",
                )

        return MediaActionResult(
            success=False,
            action=act,
            playback_state=self._playback_state,
            message=f"Unsupported media control action '{action}'.",
        )

    def _extract_yt_results(self, query: str, *, limit: int) -> list[YouTubeVideo]:
        if self._yt_extractor is not None:
            return list(self._yt_extractor(query, limit))

        import yt_dlp

        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": True,
            "default_search": "ytsearch",
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)

        entries = info.get("entries", []) if isinstance(info, dict) else []
        videos: list[YouTubeVideo] = []
        for idx, entry in enumerate(entries[:limit], start=1):
            if not isinstance(entry, dict):
                continue
            vid_id = entry.get("id")
            url = entry.get("url") or (
                f"https://www.youtube.com/watch?v={vid_id}" if vid_id else ""
            )
            if url and not url.startswith("http"):
                url = f"https://www.youtube.com/watch?v={url}"
            if not url:
                continue
            duration_raw = entry.get("duration")
            videos.append(
                YouTubeVideo(
                    index=idx,
                    title=str(entry.get("title") or f"Video {idx}"),
                    url=url,
                    channel=str(entry.get("uploader") or entry.get("channel") or "YouTube"),
                    duration_seconds=int(duration_raw) if duration_raw else None,
                )
            )
        return videos
