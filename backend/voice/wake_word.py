"""Local offline wake-word detection using Vosk grammar keyword spotting."""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("jarvis.voice.wake")


class VoskWakeWordDetector:
    """Detects the configured wake word locally without external network calls."""

    def __init__(
        self,
        model_dir: Path,
        *,
        wake_word: str = "jarvis",
        sample_rate: int = 16000,
        model_instance: Any = None,
        defer_load: bool = False,
    ) -> None:
        self._model_dir = model_dir
        self._wake_word = wake_word.strip().lower() or "jarvis"
        self._sample_rate = sample_rate
        self._model: Any = model_instance
        self._recognizer: Any = None
        self._init_error: str | None = None
        self._load_attempted = False

        if self._model is not None:
            self._load_attempted = True
            self._init_recognizer()
        elif not defer_load:
            self.ensure_loaded()

    def ensure_loaded(self) -> None:
        """Load the Vosk grammar model once if deferred during startup."""
        if self._load_attempted:
            return
        self._load_attempted = True
        self._load_model()

    def _load_model(self) -> None:
        if not self._model_dir.exists() or not any(self._model_dir.iterdir()):
            self._init_error = (
                f"Local Vosk model missing at '{self._model_dir}'. "
                "Run 'python scripts/setup_voice_models.py' to enable offline wake word."
            )
            logger.warning(self._init_error)
            return
        try:
            from vosk import Model, SetLogLevel

            SetLogLevel(-1)
            self._model = Model(str(self._model_dir))
            self._init_recognizer()
        except Exception as exc:  # noqa: BLE001
            self._init_error = f"Failed to initialize Vosk wake-word model: {exc}"
            logger.warning(self._init_error)

    def _init_recognizer(self) -> None:
        try:
            from vosk import KaldiRecognizer

            grammar = json.dumps([self._wake_word, f"hey {self._wake_word}", "[unk]"])
            self._recognizer = KaldiRecognizer(self._model, self._sample_rate, grammar)
        except Exception as exc:  # noqa: BLE001
            self._init_error = f"Failed to create Vosk recognizer: {exc}"
            self._recognizer = None

    @property
    def is_ready(self) -> bool:
        """Whether local wake-word detection is active."""
        return self._recognizer is not None

    @property
    def model(self) -> Any:
        """Loaded Vosk model instance (reusable for offline STT fallback)."""
        return self._model

    @property
    def init_error(self) -> str | None:
        """Startup error if model is missing or failed to load."""
        return self._init_error

    @property
    def wake_word(self) -> str:
        """Active wake-word phrase."""
        return self._wake_word

    def reset(self) -> None:
        """Clear partial recognizer buffer after activation."""
        if self._recognizer is not None:
            try:
                self._recognizer.Reset()
            except Exception:  # noqa: BLE001
                pass

    def process_pcm(self, pcm_bytes: bytes) -> bool:
        """Feed a 16-bit mono PCM chunk and return True if wake word was spoken."""
        if self._recognizer is None or not pcm_bytes:
            return False

        detected_text = ""
        if self._recognizer.AcceptWaveform(pcm_bytes):
            payload = json.loads(self._recognizer.Result())
            detected_text = str(payload.get("text", "")).lower()
        else:
            partial = json.loads(self._recognizer.PartialResult())
            detected_text = str(partial.get("partial", "")).lower()

        if self._wake_word in detected_text.split():
            self.reset()
            return True
        return False
