"""Comprehensive unit and integration tests for multilingual EN/HI/Hinglish support."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ai_engine.contextual_results import parse_ordinal_selection
from ai_engine.conversation import ConversationEngine
from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.language_manager import (
    LanguageManager,
    analyze_utterance_language,
    detect_explicit_language_request,
)
from ai_engine.planner import ActionPlanner
from ai_engine.response_generator import ResponseGenerator
from ai_engine.tool_registry import (
    ToolDefinition,
    ToolOutput,
    ToolRegistry,
    build_default_tool_registry,
)
from core.events import EventBus
from core.state_machine import AssistantStateMachine
from memory.conversation_memory import ConversationMemory
from memory.database import Database, run_migrations
from memory.long_term_memory import LongTermMemory, extract_keywords
from memory.retrieval import MemoryRetriever
from security.audit_log import AuditLogger
from security.permissions import PermissionManager, PolicyAction
from voice.multilingual_eval import (
    ALL_MULTILINGUAL_SAMPLES,
    CODE_SWITCHED_SAMPLES,
    DESKTOP_COMMAND_SAMPLES,
    ENGLISH_SAMPLES,
    HINDI_SAMPLES,
    HINGLISH_SAMPLES,
    dataset_summary,
)
from voice.multilingual_phonetics import devanagari_to_roman_hinglish, has_devanagari
from voice.speech_to_text import SpeechToTextEngine
from voice.text_to_speech import clean_text_for_speech, split_into_speech_chunks
from voice.transcript_gate import TranscriptQualityGate
from voice.tts_providers.base import BaseTtsProvider, SynthesisResult
from voice.tts_providers.edge_hindi_provider import EdgeHindiTtsProvider
from voice.tts_providers.provider_manager import TtsProviderManager
from voice.visemes import (
    CANONICAL_VISEMES,
    align_visemes_to_pcm,
    text_to_visemes,
    word_to_phoneme_visemes,
)
from voice.vocabulary import VoiceVocabulary


# ---------------------------------------------------------------------------
# 1. Evaluation Dataset Requirements
# ---------------------------------------------------------------------------
def test_multilingual_dataset_meets_minimum_counts() -> None:
    summary = dataset_summary()
    assert summary["english"] >= 30
    assert summary["hindi"] >= 30
    assert summary["hinglish"] >= 40
    assert summary["code_switched"] >= 20
    assert summary["desktop_command"] >= 20
    assert len(ENGLISH_SAMPLES) >= 30
    assert len(HINDI_SAMPLES) >= 30
    assert len(HINGLISH_SAMPLES) >= 40
    assert len(CODE_SWITCHED_SAMPLES) >= 20
    assert len(DESKTOP_COMMAND_SAMPLES) >= 20
    assert summary["total"] == len(ALL_MULTILINGUAL_SAMPLES)


# ---------------------------------------------------------------------------
# 2. Language Detection, Explicit Overrides, and Continuity
# ---------------------------------------------------------------------------
def test_language_detection_across_dataset() -> None:
    failures: list[str] = []
    for sample in ALL_MULTILINGUAL_SAMPLES:
        analysis = analyze_utterance_language(sample.text)
        if analysis.detected_language != sample.expected_language:
            failures.append(
                f"{sample.sample_id} ({sample.text!r}): got {analysis.detected_language}, "
                f"expected {sample.expected_language}"
            )
        if sample.expected_code_switched and not analysis.is_code_switched:
            failures.append(
                f"{sample.sample_id} ({sample.text!r}): expected is_code_switched=True"
            )
    assert not failures, "\n".join(failures)


def test_language_manager_explicit_switch_and_session_continuity() -> None:
    mgr = LanguageManager(preference="auto")
    conv_id = "conv-session-1"

    # Turn 1: Hinglish
    a1 = mgr.process_turn("Mujhe Python ka code explain karo.", conversation_id=conv_id)
    assert a1.detected_language == "hinglish"
    assert a1.response_language == "hinglish"
    assert mgr.get_session_language(conv_id) == "hinglish"

    # Turn 2: Neutral short confirmation keeps Hinglish session continuity
    a2 = mgr.process_turn("ok", conversation_id=conv_id)
    assert a2.response_language == "hinglish"

    # Turn 3: Explicit request overrides automatic detection to Hindi
    a3 = mgr.process_turn("मुझे recursion हिंदी में समझाओ।", conversation_id=conv_id)
    assert a3.response_language == "hi"
    assert detect_explicit_language_request("Hindi mein bolo") == "hi"
    assert detect_explicit_language_request("Reply in Hinglish") == "hinglish"
    assert detect_explicit_language_request("Explain recursion in English.") == "en"

    # Manual preference overrides automatic detection regardless of input language
    mgr.set_preference("hi")
    a4 = mgr.process_turn("What is recursion?", conversation_id=conv_id)
    assert a4.detected_language == "en"
    assert a4.response_language == "hi"


# ---------------------------------------------------------------------------
# 3. Multilingual Speech-to-Text (Groq Whisper) & Quality Gate
# ---------------------------------------------------------------------------
def _make_speech_pcm() -> bytes:
    sr = 16000
    t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False)
    samples = (np.sin(2 * np.pi * 220 * t) * 5000).astype(np.int16)
    return samples.tobytes()


def test_stt_multilingual_omits_forced_language_and_never_invents_confidence() -> None:
    captured_calls: list[dict] = []

    class _FakeTranscriptions:
        def create(self, **kwargs):
            captured_calls.append(dict(kwargs))
            # Omit confidence/avg_logprob to verify None is returned instead of an invented score
            return SimpleNamespace(
                text="आज मुझे artificial intelligence समझाओ।",
                language="hi",
                segments=[{"no_speech_prob": 0.05}],
            )

    fake_groq = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=_FakeTranscriptions())
    )
    stt = SpeechToTextEngine(
        groq_api_key="test-key",
        language="auto",
        primary_model="whisper-large-v3",
        secondary_model="whisper-large-v3-turbo",
    )
    stt._groq_client = fake_groq

    res = stt.transcribe_pcm(_make_speech_pcm(), sample_rate=16000)
    assert res.status == "ok"
    assert res.text == "आज मुझे artificial intelligence समझाओ।"
    assert res.detected_language == "hi"
    assert res.language_confidence is None
    assert res.is_code_switched is True
    assert res.transcription_provider.startswith("groq_")

    # Primary call in 'auto' mode MUST NOT force language="en" or language="hi"
    assert "language" not in captured_calls[0]
    assert captured_calls[0]["model"] == "whisper-large-v3"


def test_stt_manual_hindi_passes_language_hint_and_extracts_real_prob() -> None:
    captured_calls: list[dict] = []

    class _FakeTranscriptions:
        def create(self, **kwargs):
            captured_calls.append(dict(kwargs))
            return SimpleNamespace(
                text="Chrome kholo.",
                language="en",
                language_probability=0.94,
                segments=[{"avg_logprob": -0.22, "no_speech_prob": 0.02}],
            )

    fake_groq = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=_FakeTranscriptions())
    )
    stt = SpeechToTextEngine(groq_api_key="test-key", language="hi")
    stt._groq_client = fake_groq
    res = stt.transcribe_pcm(_make_speech_pcm(), sample_rate=16000)
    assert res.status == "ok"
    assert captured_calls[0].get("language") == "hi"
    # Genuine avg_logprob converts to confidence; language_probability is preserved cleanly
    assert res.confidence is not None
    assert 0.70 <= res.confidence <= 0.99
    assert res.language_confidence == 0.94


def test_vocabulary_prompt_and_quality_gate_multilingual() -> None:
    vocab = VoiceVocabulary()
    prompt = vocab.build_whisper_prompt(language_mode="auto")
    assert len(prompt) <= 580
    for term in ("Python", "JavaScript", "GitHub", "VS Code", "ChatGPT", "Groq", "YouTube"):
        assert term in prompt

    gate = TranscriptQualityGate()
    # Short Hinglish/Hindi commands must pass even at modest SNR/duration
    for cmd in (
        "Chrome kholo",
        "Video rok do",
        "Awaaz kam karo",
        "Screenshot le lo",
        "क्रोम खोलो।",
        "आज मुझे artificial intelligence समझाओ।",
    ):
        decision = gate.evaluate(cmd, language="auto", audio_duration_ms=420, audio_rms=650.0)
        assert decision.accepted, f"{cmd!r} rejected by TranscriptQualityGate: {decision.reason}"

    # Garbage non-Latin/non-Devanagari script still blocked
    bad_dec = gate.evaluate(
        "이것은 테스트입니다", language="auto", audio_duration_ms=900, audio_rms=650.0
    )
    assert not bad_dec.accepted


# ---------------------------------------------------------------------------
# 4. Multilingual Intent Recognition & Safe Mocked Tool Execution
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sample", DESKTOP_COMMAND_SAMPLES, ids=lambda s: s.sample_id)
async def test_all_hindi_hinglish_desktop_commands_recognized(sample) -> None:
    recognizer = IntentRecognizer()
    intent = await recognizer.recognize(sample.text)
    assert intent.intent == IntentType(sample.expected_intent), (
        f"{sample.sample_id} ({sample.text!r}): "
        f"got {intent.intent}, expected {sample.expected_intent}"
    )
    if sample.expected_entities:
        for k, v in sample.expected_entities.items():
            assert intent.parameters.get(k) == v


async def test_google_search_without_query_prompts_clarification() -> None:
    recognizer = IntentRecognizer()
    clarify_intent = await recognizer.recognize("Google par search karo")
    assert clarify_intent.intent == IntentType.CHAT
    assert clarify_intent.parameters.get("clarify") is True
    assert clarify_intent.parameters.get("proposed_intent") == "google_search"


async def test_multilingual_commands_execute_existing_tools_safely_with_mocks(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "cmd_audit.db")
    await run_migrations(db)
    audit = AuditLogger(db)
    perms = PermissionManager()
    registry = ToolRegistry(perms, audit)

    executed: list[tuple[str, dict]] = []

    async def _fake_handler(name: str):
        async def _run(args) -> ToolOutput:
            payload = args.model_dump()
            executed.append((name, payload))
            return ToolOutput(
                success=True,
                implemented=True,
                message=f"mocked {name}",
                data=payload,
            )

        return _run

    # Register safe mocked mirrors for action tools verified by ActionPlanner
    default_reg = build_default_tool_registry(perms, audit, webcam_service=MagicMock())
    for spec_name in (
        "open_app",
        "open_platform",
        "google_search",
        "media_control",
        "screenshot_capture",
        "file_search",
        "camera_capture",
        "webcam_stop",
        "reminder_manage",
    ):
        base_def = default_reg.get(spec_name)
        assert base_def is not None, f"Missing default tool {spec_name}"
        registry.register(
            ToolDefinition(
                name=base_def.name,
                description=base_def.description,
                risk_level=base_def.risk_level,
                input_schema=base_def.input_schema,
                handler=await _fake_handler(spec_name),
            )
        )

    recognizer = IntentRecognizer()
    planner = ActionPlanner(registry)

    commands = [
        ("Chrome kholo", "open_app"),
        ("Calculator chalao", "open_app"),
        ("YouTube kholo", "open_platform"),
        ("Google pe Python search kar.", "google_search"),
        ("Agla gaana chalao", "media_control"),
        ("Awaaz kam karo", "media_control"),
        ("Volume badha do", "media_control"),
        ("Screenshot le lo", "screenshot_capture"),
        ("Resume dhoondo", "file_search"),
        ("Camera on karo", "camera_capture"),
        ("Camera band karo", "webcam_stop"),
        ("Kal ke liye reminder set kar do.", "reminder_manage"),
    ]
    for utterance, expected_tool in commands:
        intent = await recognizer.recognize(utterance)
        plan = planner.build_plan(intent)
        assert plan.mode == "action"
        assert plan.actions[0].tool_name == expected_tool
        out: ToolOutput = await registry.execute(
            plan.actions[0].tool_name,
            plan.actions[0].arguments,
            user_confirmed=True,
        )
        assert out.success is True

    assert len(executed) == len(commands)

    # Permission checks MUST still enforce policy — never bypassed
    perms.set_policy("open_app", PolicyAction.DENY)
    from core.errors import PermissionDeniedError

    with pytest.raises(PermissionDeniedError):
        await registry.execute("open_app", {"app_name": "chrome"})

    await db.dispose()


def test_contextual_result_selection_hindi_and_hinglish() -> None:
    r2 = parse_ordinal_selection("Dusri file kholo")
    assert r2 is not None and r2.position == 2 and r2.preferred_type == "file"

    r1 = parse_ordinal_selection("Pehli file open karo")
    assert r1 is not None and r1.position == 1 and r1.preferred_type == "file"

    r3 = parse_ordinal_selection("Teesri wali PDF kholo")
    assert r3 is not None and r3.position == 3

    r_last = parse_ordinal_selection("Aakhri result dikhao")
    assert r_last is not None and r_last.is_last is True

    r_dev = parse_ordinal_selection("दूसरी फ़ाइल खोलो")
    assert r_dev is not None and r_dev.position == 2


# ---------------------------------------------------------------------------
# 5. Conversation Engine Prompting & Cross-Lingual Memory Continuity
# ---------------------------------------------------------------------------
async def test_conversation_engine_preserves_language_and_cross_lingual_memory(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "conv_multi.db")
    await run_migrations(db)
    cm = ConversationMemory(db)
    ltm = LongTermMemory(db)
    retriever = MemoryRetriever(ltm)
    await ltm.save_memory(
        "User works on a Python robotics project in VS Code",
        consent_given=True,
        category="preference",
    )

    seen_systems: list[str] = []

    class _MockGroq:
        is_configured = True

        async def chat_completion(self, messages, **_kwargs):
            seen_systems.append(messages[0]["content"])
            return (
                "Haan bilkul, Python robotics project ke liye help ready hai!",
                "llama-3.3-70b-versatile",
            )

    perms = PermissionManager()
    reg = build_default_tool_registry(perms, AuditLogger(db))
    lang_mgr = LanguageManager(preference="auto")

    engine = ConversationEngine(
        groq_client=_MockGroq(),  # type: ignore[arg-type]
        intent_recognizer=IntentRecognizer(),
        planner=ActionPlanner(reg),
        tool_registry=reg,
        response_generator=ResponseGenerator(),
        conversations=cm,
        state_machine=AssistantStateMachine(EventBus()),
        event_bus=EventBus(),
        memory_retriever=retriever,
        language_manager=lang_mgr,
    )

    conv = await cm.create_conversation("Multilingual")
    t1 = await engine.process_user_message(
        "Mera Python robotics project kaisa chal raha hai?",
        conversation_id=conv["id"],
    )
    assert t1.detected_language == "hinglish"
    assert t1.response_language == "hinglish"
    assert "Active Response Language: Hinglish" in seen_systems[-1]

    # Cross-lingual keyword retrieval: Hindi/Hinglish words map onto English stored memories
    kw = extract_keywords("मेरा पसंदीदा कोडिंग प्रोजेक्ट दिखाओ")
    assert len(kw) > 0
    hits = await ltm.search_memories("मेरा Python प्रोजेक्ट दिखाओ")
    assert any("robotics" in h["content"].lower() for h in hits)

    # Neutral follow-up keeps Hinglish session continuity without auto-writing language to LTM
    before_count = len(await ltm.list_memories())
    t2 = await engine.process_user_message("ok", conversation_id=conv["id"])
    assert t2.response_language == "hinglish"
    after_count = len(await ltm.list_memories())
    assert after_count == before_count

    await db.dispose()


# ---------------------------------------------------------------------------
# 6. Hindi & Hinglish TTS Routing, Cleaning, and Lip-Sync Visemes
# ---------------------------------------------------------------------------
def test_tts_text_cleaning_and_hindi_danda_chunking() -> None:
    raw = "**नमस्ते!** आज हम `Python` और **recursion** सीखेंगे। यह बहुत आसान है!"
    cleaned = clean_text_for_speech(raw)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "नमस्ते!" in cleaned
    assert "Python" in cleaned
    chunks = split_into_speech_chunks(cleaned)
    assert len(chunks) >= 2
    assert any("सीखेंगे।" in c or "नमस्ते" in c for c in chunks)


def test_tts_provider_manager_routes_devanagari_to_hindi_provider() -> None:
    calls: list[tuple[str, str]] = []

    class _BaseStub(BaseTtsProvider):
        def initialize(self) -> None:
            pass

        def is_ready(self) -> bool:
            return True

        def is_loading(self) -> bool:
            return False

        def wait_until_ready(self, timeout_seconds: float, cancel_event=None) -> bool:
            return True

        def list_voices(self) -> list[dict[str, str]]:
            return []

        def configure(self, **kwargs) -> None:
            pass

        def shutdown(self) -> None:
            pass

    class _FakePrimary(_BaseStub):
        provider_id = "f5_tts"
        display_name = "F5"

        def synthesize_pcm(self, text, *, rate, volume, cancel_event=None) -> SynthesisResult:
            calls.append(("f5_tts", text))
            return SynthesisResult(b"\x01\x00" * 100, 16000, "f5_tts", "JARVIS_SHAAN")

    class _FakeFallback(_BaseStub):
        provider_id = "sapi5"
        display_name = "SAPI"

        def synthesize_pcm(self, text, *, rate, volume, cancel_event=None) -> SynthesisResult:
            calls.append(("sapi5", text))
            return SynthesisResult(b"\x01\x00" * 100, 16000, "sapi5", "David")

    class _FakeHindi(_BaseStub):
        provider_id = "edge_hindi"
        display_name = "Edge Hindi"

        def synthesize_pcm(self, text, *, rate, volume, cancel_event=None) -> SynthesisResult:
            calls.append(("edge_hindi", text))
            return SynthesisResult(b"\x02\x00" * 100, 16000, "edge_hindi", "hi-IN-MadhurNeural")

    mgr = TtsProviderManager(
        primary=_FakePrimary(),
        fallback=_FakeFallback(),
        hindi_provider=_FakeHindi(),
    )

    # 1. Devanagari goes to EdgeHindiTtsProvider — NEVER raw to F5-TTS
    res_hi = mgr.synthesize_pcm("आज मुझे artificial intelligence समझाओ।", rate=165, volume=0.9)
    assert res_hi.provider_id == "edge_hindi"
    assert calls[-1][0] == "edge_hindi"

    # 2. Romanized Hinglish & English stay on primary F5-TTS (JARVIS_SHAAN)
    res_hg = mgr.synthesize_pcm("Namaste, main Jarvis hoon.", rate=165, volume=0.9)
    assert res_hg.provider_id == "f5_tts"
    assert calls[-1][0] == "f5_tts"

    # 3. Offline Hindi fallback: Devanagari transliterated safely before F5-TTS
    mgr_no_hi = TtsProviderManager(
        primary=_FakePrimary(), fallback=_FakeFallback(), hindi_provider=None
    )
    mgr_no_hi.synthesize_pcm("नमस्ते जार्विस", rate=165, volume=0.9)
    routed_provider, routed_text = calls[-1]
    assert routed_provider == "f5_tts"
    assert not has_devanagari(routed_text)
    assert len(routed_text.strip()) > 0
    assert "namaste" in devanagari_to_roman_hinglish("नमस्ते").lower()


def test_edge_hindi_provider_rate_mapping_and_decode_contract(monkeypatch) -> None:
    assert EdgeHindiTtsProvider._rate_str(145) == "+0%"
    assert EdgeHindiTtsProvider._rate_str(250) == "+40%"
    assert EdgeHindiTtsProvider._rate_str(50) == "-30%"

    fake_mp3 = b"ID3fake"
    fake_samples = np.array([1000, -1000, 2000, -2000], dtype=np.int16)

    import sys

    fake_miniaudio = SimpleNamespace(
        SampleFormat=SimpleNamespace(SIGNED16="S16"),
        decode=MagicMock(return_value=SimpleNamespace(samples=fake_samples.tobytes())),
    )
    monkeypatch.setitem(sys.modules, "miniaudio", fake_miniaudio)
    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace())

    provider = EdgeHindiTtsProvider()
    provider.initialize()
    assert provider.is_ready()

    async def _fake_fetch(_text, _rate_str, _cancel):
        return fake_mp3

    monkeypatch.setattr(provider, "_fetch_mp3", _fake_fetch)
    out = provider.synthesize_pcm("नमस्ते", rate=145, volume=1.0)
    assert out.provider_id == "edge_hindi"
    assert out.sample_rate == 16000
    assert len(out.pcm_bytes) == 8


def test_multilingual_visemes_for_devanagari_hinglish_and_english() -> None:
    for text in (
        "नमस्ते जार्विस",
        "Namaste Jarvis, Python explain karo",
        "Hello, all systems are online.",
    ):
        frames = text_to_visemes(text, rate=180)
        assert frames, f"Expected non-empty visemes for {text!r}"
        assert all(f["viseme"] in CANONICAL_VISEMES for f in frames)
        assert all(f["duration_ms"] > 0 for f in frames)

    assert word_to_phoneme_visemes("नमस्ते")
    pcm = (np.sin(np.linspace(0, 40, 8000)) * 8000).astype(np.int16).tobytes()
    aligned = align_visemes_to_pcm("आज मुझे artificial intelligence समझाओ।", pcm, sample_rate=16000)
    assert aligned and sum(f["duration_ms"] for f in aligned) > 400


# ---------------------------------------------------------------------------
# 7. Settings API Persistence & Telemetry
# ---------------------------------------------------------------------------
def test_settings_api_language_preference_persistence_and_telemetry(test_app) -> None:
    with TestClient(test_app) as client:
        r0 = client.get("/api/settings")
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["language_preference"] in {"auto", "en", "hi", "hinglish"}
        assert "detected_input_language" in d0
        assert "current_response_language" in d0
        assert "active_stt_provider" in d0
        assert "active_tts_provider" in d0

        for mode in ("hi", "hinglish", "en", "auto"):
            r_patch = client.patch("/api/settings", json={"language_preference": mode})
            assert r_patch.status_code == 200
            d_patch = r_patch.json()
            assert d_patch["language_preference"] == mode
            assert "groq_api_key" not in d_patch
            if mode != "auto":
                assert d_patch["current_response_language"] == mode

            r_get = client.get("/api/settings")
            assert r_get.json()["language_preference"] == mode
