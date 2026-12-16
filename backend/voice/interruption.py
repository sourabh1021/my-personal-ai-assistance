"""Speech interruption, stop/cancel/wait classification, and deduplication."""

import re
import time
from typing import Literal

StopAction = Literal["stop", "wait", "cancel", "command"]

STOP_WORDS = {
    "stop",
    "enough",
    "quiet",
    "be quiet",
    "shut up",
    "stop speaking",
    "stop talking",
    "bas",
    "bas karo",
    "chup",
    "बस",
    "बस करो",
}
CANCEL_WORDS = {"cancel", "never mind", "nevermind", "abort", "रद्द करो"}
WAIT_WORDS = {"wait", "hold on", "pause", "one second", "hang on", "ruko", "रुको"}


class InterruptionCoordinator:
    """Prevents duplicate commands, detects barge-in, and classifies stop phrases."""

    def __init__(
        self,
        *,
        dedup_window_seconds: float = 1.8,
        barge_in_frames_required: int = 5,
        tts_echo_guard_seconds: float = 0.85,
    ) -> None:
        self._dedup_window = dedup_window_seconds
        self._barge_in_frames_required = barge_in_frames_required
        self._tts_echo_guard = tts_echo_guard_seconds
        self._last_text: str = ""
        self._last_ts: float = 0.0
        self._consecutive_barge_frames = 0
        self._tts_started_at: float = 0.0
        self._tts_audio_started_at: float | None = None
        self._echo_gain: float = 0.0
        self._echo_peak_rms: float = 0.0
        self._recent_tts_rms: float = 0.0
        self._last_tts_audio_at: float = 0.0

    @staticmethod
    def classify_phrase(text: str) -> StopAction:
        """Classify whether an utterance is an interruption control word or command."""
        normalized = re.sub(r"[^\w\s]", "", text.strip().lower())
        normalized = re.sub(r"\s+", " ", normalized)
        if normalized in STOP_WORDS:
            return "stop"
        if normalized in CANCEL_WORDS:
            return "cancel"
        if normalized in WAIT_WORDS:
            return "wait"
        return "command"

    def is_duplicate(self, text: str, *, now: float | None = None) -> bool:
        """Return True if the exact normalized command arrived within the dedup window."""
        ts = time.monotonic() if now is None else now
        normalized = re.sub(r"\s+", " ", text.strip().lower())
        if not normalized:
            return True
        if normalized == self._last_text and (ts - self._last_ts) < self._dedup_window:
            return True
        self._last_text = normalized
        self._last_ts = ts
        return False

    def mark_tts_started(self, *, now: float | None = None) -> None:
        """Reset barge-in counters and echo estimation at the start of speech playback."""
        self._tts_started_at = time.monotonic() if now is None else now
        self._tts_audio_started_at = None
        self._consecutive_barge_frames = 0
        self._echo_gain = 0.0
        self._echo_peak_rms = 0.0
        self._recent_tts_rms = 0.0
        self._last_tts_audio_at = 0.0

    def check_barge_in(
        self,
        rms: float,
        speech_threshold: float,
        *,
        now: float | None = None,
        tts_output_rms: float | None = None,
    ) -> bool:
        """Return True once sustained user speech exceeds static and speaker-echo floors."""
        ts = time.monotonic() if now is None else now
        base_elapsed = ts - self._tts_started_at

        effective_tts_rms = 0.0
        if tts_output_rms is not None:
            if tts_output_rms > 150.0:
                self._recent_tts_rms = max(self._recent_tts_rms * 0.88, tts_output_rms)
                self._last_tts_audio_at = ts
                if base_elapsed < self._tts_echo_guard and tts_output_rms > 300.0:
                    ratio = rms / tts_output_rms
                    self._echo_gain = max(self._echo_gain, min(2.4, ratio))
                    self._echo_peak_rms = max(self._echo_peak_rms, rms)

            tail_elapsed = ts - self._last_tts_audio_at
            if self._last_tts_audio_at > 0.0 and tail_elapsed <= 0.55:
                decay = max(0.35, 1.0 - tail_elapsed)
                effective_tts_rms = max(tts_output_rms, self._recent_tts_rms * decay)
            else:
                self._recent_tts_rms = 0.0
                effective_tts_rms = tts_output_rms

        if base_elapsed < self._tts_echo_guard:
            if tts_output_rms is not None and tts_output_rms > 150.0:
                self._echo_peak_rms = max(self._echo_peak_rms, rms)
            self._consecutive_barge_frames = 0
            return False

        expected_echo = 0.0
        if tts_output_rms is not None and effective_tts_rms > 150.0 and self._echo_gain > 0.05:
            expected_echo = max(
                effective_tts_rms * self._echo_gain * 1.35,
                self._echo_peak_rms * 1.18,
            )

        barge_threshold = max(speech_threshold * 2.8, 1350.0, expected_echo)
        if rms >= barge_threshold:
            self._consecutive_barge_frames += 1
        else:
            self._consecutive_barge_frames = max(0, self._consecutive_barge_frames - 1)

        if self._consecutive_barge_frames >= self._barge_in_frames_required:
            self._consecutive_barge_frames = 0
            return True
        return False
