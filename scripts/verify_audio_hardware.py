"""Real hardware diagnostic for microphone devices, Vosk wake-word model, and pyttsx3 TTS."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from config import get_settings
from voice.speech_to_text import list_input_devices
from voice.text_to_speech import TextToSpeechEngine
from voice.wake_word import VoskWakeWordDetector


def main() -> int:
    settings = get_settings()

    print("1) Checking microphone input devices...")
    mics = list_input_devices()
    print(f"   Microphones detected: {len(mics)}")
    for mic in mics[:8]:
        mark = " [DEFAULT]" if mic.is_default else ""
        rate = int(mic.default_samplerate)
        print(f"   - [{mic.index}] {mic.name} ({mic.channels}ch @ {rate}Hz){mark}")

    print("\n2) Checking local Vosk wake-word model...")
    wake = VoskWakeWordDetector(settings.vosk_model_dir, wake_word=settings.wake_word)
    print(f"   Wake word:  {wake.wake_word}")
    print(f"   Model dir:  {settings.vosk_model_dir}")
    print(f"   Wake ready: {wake.is_ready}")
    if wake.init_error:
        print(f"   Wake error: {wake.init_error}")

    print("\n3) Checking pyttsx3 SAPI5 text-to-speech...")
    tts = TextToSpeechEngine(rate=settings.tts_rate, volume=settings.tts_volume)
    print(f"   TTS ready:  {tts.is_available}")
    if tts.init_error:
        print(f"   TTS error:  {tts.init_error}")
    else:
        voices = tts.list_voices()
        print(f"   SAPI5 voices: {len(voices)}")
        for v in voices[:5]:
            print(f"   - {v['name']}")
    tts.shutdown()

    return 0 if (wake.is_ready and tts.is_available) else 1


if __name__ == "__main__":
    raise SystemExit(main())
