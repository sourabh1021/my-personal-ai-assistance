"""Modular TTS provider adapters and fallback coordinator."""

from voice.tts_providers.base import (
    BaseTtsProvider,
    ProviderState,
    ProviderStatusSnapshot,
    SynthesisResult,
)
from voice.tts_providers.edge_hindi_provider import EdgeHindiTtsProvider
from voice.tts_providers.f5_tts_provider import F5TtsProvider
from voice.tts_providers.provider_manager import TtsProviderManager
from voice.tts_providers.sapi_provider import SapiPcmProvider

__all__ = [
    "BaseTtsProvider",
    "EdgeHindiTtsProvider",
    "F5TtsProvider",
    "ProviderState",
    "ProviderStatusSnapshot",
    "SapiPcmProvider",
    "SynthesisResult",
    "TtsProviderManager",
]
