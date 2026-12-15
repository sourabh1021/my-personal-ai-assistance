"""Comprehensive 60+ utterance and playback-state tests for YouTube & media voice overhaul."""

from __future__ import annotations

from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.planner import ActionPlanner
from ai_engine.tool_registry import build_default_tool_registry
from automation.browser import BrowserAutomation
from automation.media_control import MediaController, YouTubeVideo
from security.permissions import PermissionManager
from voice.transcript_gate import TranscriptQualityGate
from voice.vocabulary import VoiceVocabulary

MEDIA_COMMAND_CORPUS: list[tuple[str, IntentType, dict[str, object]]] = [
    # 1. Play music (20)
    ("Play music.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("Play a song.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("Play something.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("Start playing.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("Start the music.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("Put on some music.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("I want to listen to music.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("Play some relaxing music.", IntentType.YOUTUBE_PLAY, {"query": "relaxing music"}),
    ("Play my favourite songs.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("Play music on YouTube.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("Play the next song.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Start the song again.", IntentType.MEDIA_CONTROL, {"action": "replay"}),
    ("Play this track.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Let's listen to music.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("Can you play something?", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("I want some background music.", IntentType.YOUTUBE_PLAY, {"any_song": True}),
    ("Play some Hindi songs.", IntentType.YOUTUBE_PLAY, {"query": "Hindi songs"}),
    ("Play English songs.", IntentType.YOUTUBE_PLAY, {"query": "English songs"}),
    ("Play Arijit Singh songs.", IntentType.YOUTUBE_PLAY, {"query": "Arijit Singh songs"}),
    ("Play instrumental music.", IntentType.YOUTUBE_PLAY, {"query": "instrumental music"}),
    # 2. Pause music (11)
    ("Pause.", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    ("Pause music.", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    ("Pause the song.", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    ("Pause this.", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    ("Stop temporarily.", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    ("Hold on.", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    ("Wait a minute.", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    ("Pause playback.", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    ("Can you pause it?", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    ("Put the music on hold.", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    ("Stop the music for a moment.", IntentType.MEDIA_CONTROL, {"action": "pause"}),
    # 3. Resume / continue (14)
    ("Resume.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Resume music.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Continue.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Continue playing.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Start again.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Carry on.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Play again.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Continue the song.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Resume playback.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Unpause.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Start where you stopped.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Continue from where we left off.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Play the paused song.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Let's continue listening.", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    # 4. Stop music (15)
    ("Stop.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("Stop music.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("Stop playing.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("Stop the song.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("Stop playback.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("Turn off the music.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("End playback.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("Stop this track.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("Enough, stop.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("That's enough.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("I don't want to listen anymore.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("Shut off the music.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("Please stop the audio.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("Stop YouTube music.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    ("End the current song.", IntentType.MEDIA_CONTROL, {"action": "stop"}),
    # 5. Next / skip (14)
    ("Next.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Next song.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Next track.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Play next.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Skip.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Skip this song.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Skip this track.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Move to the next song.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Change the song.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Play something else.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("I'm not liking this song.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Forward to the next track.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Go to the next video.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    ("Next music.", IntentType.MEDIA_CONTROL, {"action": "next"}),
    # 6. Previous (9)
    ("Previous.", IntentType.MEDIA_CONTROL, {"action": "previous"}),
    ("Previous song.", IntentType.MEDIA_CONTROL, {"action": "previous"}),
    ("Previous track.", IntentType.MEDIA_CONTROL, {"action": "previous"}),
    ("Go back.", IntentType.MEDIA_CONTROL, {"action": "previous"}),
    ("Play the last song.", IntentType.MEDIA_CONTROL, {"action": "previous"}),
    ("Return to the previous track.", IntentType.MEDIA_CONTROL, {"action": "previous"}),
    ("I want the previous song.", IntentType.MEDIA_CONTROL, {"action": "previous"}),
    ("Go to the earlier song.", IntentType.MEDIA_CONTROL, {"action": "previous"}),
    ("Play the song before this.", IntentType.MEDIA_CONTROL, {"action": "previous"}),
    # 7. Volume & mute (12)
    ("Increase volume.", IntentType.MEDIA_CONTROL, {"action": "volume_up"}),
    ("Decrease volume.", IntentType.MEDIA_CONTROL, {"action": "volume_down"}),
    ("Turn it up.", IntentType.MEDIA_CONTROL, {"action": "volume_up"}),
    ("Turn it down.", IntentType.MEDIA_CONTROL, {"action": "volume_down"}),
    ("Make it louder.", IntentType.MEDIA_CONTROL, {"action": "volume_up"}),
    ("Make it quieter.", IntentType.MEDIA_CONTROL, {"action": "volume_down"}),
    ("Lower the volume.", IntentType.MEDIA_CONTROL, {"action": "volume_down"}),
    ("Increase the volume a little.", IntentType.MEDIA_CONTROL, {"action": "volume_up"}),
    ("Reduce the volume a little.", IntentType.MEDIA_CONTROL, {"action": "volume_down"}),
    ("Mute.", IntentType.MEDIA_CONTROL, {"action": "mute"}),
    ("Unmute.", IntentType.MEDIA_CONTROL, {"action": "unmute"}),
    (
        "Set volume to 50 percent.",
        IntentType.MEDIA_CONTROL,
        {"action": "volume_set", "volume_percent": 50},
    ),
    (
        "Set volume to maximum.",
        IntentType.MEDIA_CONTROL,
        {"action": "volume_set", "volume_percent": 100},
    ),
    ("Keep volume low.", IntentType.MEDIA_CONTROL, {"action": "volume_set", "volume_percent": 20}),
    # 8. Seek & repeat (8)
    ("Skip forward 10 seconds.", IntentType.MEDIA_CONTROL, {"action": "seek_forward"}),
    ("Go back 10 seconds.", IntentType.MEDIA_CONTROL, {"action": "seek_backward"}),
    ("Rewind a little.", IntentType.MEDIA_CONTROL, {"action": "seek_backward"}),
    ("Fast forward.", IntentType.MEDIA_CONTROL, {"action": "seek_forward"}),
    ("Replay this song.", IntentType.MEDIA_CONTROL, {"action": "replay"}),
    ("Start from the beginning.", IntentType.MEDIA_CONTROL, {"action": "replay"}),
    ("Repeat this song.", IntentType.MEDIA_CONTROL, {"action": "repeat_on"}),
    ("Turn repeat off.", IntentType.MEDIA_CONTROL, {"action": "repeat_off"}),
    # 9. Bare Play / Specific Play / Clarify
    ("Play", IntentType.MEDIA_CONTROL, {"action": "resume"}),
    ("Play Arijit Singh.", IntentType.YOUTUBE_PLAY, {"query": "Arijit Singh"}),
    ("Please, I have a song.", IntentType.CHAT, {"clarify": True}),
]


async def test_media_corpus_classification_and_planner_validation() -> None:
    assert len(MEDIA_COMMAND_CORPUS) >= 60
    recognizer = IntentRecognizer()
    planner = ActionPlanner(build_default_tool_registry(PermissionManager()))

    correct = 0
    for phrase, expected_intent, expected_params in MEDIA_COMMAND_CORPUS:
        res = await recognizer.recognize(phrase)
        plan = planner.build_plan(res)
        ok = res.intent == expected_intent
        for k, v in expected_params.items():
            if res.parameters.get(k) != v:
                ok = False
        if expected_intent in {IntentType.MEDIA_CONTROL, IntentType.YOUTUBE_PLAY}:
            assert plan.mode == "action"
        assert res.intent != IntentType.OPEN_PLATFORM
        if ok:
            correct += 1

    assert correct == len(MEDIA_COMMAND_CORPUS)


async def test_no_false_media_activation_on_regular_queries() -> None:
    recognizer = IntentRecognizer()
    for text in (
        "Open YouTube.",
        "Open Notepad.",
        "What is artificial intelligence?",
        "Compare Python and JavaScript.",
    ):
        res = await recognizer.recognize(text)
        assert res.intent not in {IntentType.MEDIA_CONTROL, IntentType.YOUTUBE_PLAY}


def test_media_controller_truthful_playback_state_queue_and_no_active_player() -> None:
    opened_urls: list[str] = []
    keys_sent: list[int] = []

    class _FakeAudio:
        def __init__(self) -> None:
            self.vol = 50
            self.muted = False

        def get_state(self):
            return self.vol, self.muted

        def set_mute(self, mute: bool):
            self.muted = mute
            return self.vol, self.muted

        def set_volume(self, pct: int):
            self.vol = max(0, min(100, pct))
            return self.vol, self.muted

        def adjust_volume(self, delta: int):
            self.vol = max(0, min(100, self.vol + delta))
            return self.vol, self.muted

    mc = MediaController(
        browser=BrowserAutomation(opener=lambda u: opened_urls.append(u) or True),
        audio_adapter=_FakeAudio(),  # type: ignore[arg-type]
        yt_extractor=lambda q, limit: [
            YouTubeVideo(i, f"{q} Song {i}", f"https://www.youtube.com/watch?v=m{i}", "Art", 180)
            for i in range(1, limit + 1)
        ],
        key_sender=lambda vk: keys_sent.append(vk),
        active_session_probe=lambda: False,
    )

    # No active playback: pause/stop/resume/next/previous must NOT report success
    for act in ("pause", "stop", "resume", "next", "previous"):
        res = mc.control(act)
        assert res.success is False
    assert keys_sent == []

    # Start song -> state becomes playing, queue populated
    p1 = mc.play_youtube("Arijit Singh")
    assert p1.success is True
    assert mc.status()["active_player"] == "youtube_browser"
    assert mc.status()["playback_state"] == "playing"

    # Pause -> Music paused
    ps = mc.control("pause")
    assert ps.success is True and ps.message == "Music paused."
    assert ps.playback_state == "paused"

    # Resume -> Resuming your music
    rs = mc.control("resume")
    assert rs.success is True and rs.message == "Resuming your music."
    assert rs.playback_state == "playing"

    # Next -> advances queue to m2, pushes m1 to history
    nx = mc.control("next")
    assert nx.success is True
    assert nx.video is not None and nx.video.url.endswith("m2")

    # Previous -> returns to m1 from history
    pv = mc.control("previous")
    assert pv.success is True
    assert pv.video is not None and pv.video.url.endswith("m1")

    # Explicit volume & unsupported seek honesty
    vs = mc.control("volume_set", volume_percent=50)
    assert vs.success is True and vs.volume_percent == 50
    sk = mc.control("seek_forward")
    assert sk.success is False

    # Stop -> stopped
    st = mc.control("stop")
    assert st.success is True and st.message == "Playback stopped."
    assert mc.status()["playback_state"] == "stopped"

    # Network/yt-dlp error & empty results handling
    mc_err = MediaController(
        browser=BrowserAutomation(opener=lambda u: True),
        audio_adapter=_FakeAudio(),  # type: ignore[arg-type]
        yt_extractor=lambda _q, _limit: (_ for _ in ()).throw(RuntimeError("network unreachable")),
        active_session_probe=lambda: False,
    )
    bad = mc_err.play_youtube("Saiyaara")
    assert bad.success is False and "Could not find" in bad.message


def test_vocabulary_and_short_command_protection() -> None:
    vocab = VoiceVocabulary()
    prompt = vocab.build_whisper_prompt()
    for term in ("YouTube", "playback", "playlist", "pause", "resume", "skip", "Arijit Singh"):
        assert term.lower() in prompt.lower()

    gate = TranscriptQualityGate()
    for word in ("Stop.", "Play.", "Pause.", "Resume.", "Next.", "Previous.", "Skip.", "Mute."):
        dec = gate.evaluate(word, audio_duration_ms=260.0, audio_rms=420.0, avg_logprob=-0.25)
        assert dec.accepted is True, f"Short command rejected: {word}"
