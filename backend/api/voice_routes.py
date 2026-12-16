"""Voice assistant REST endpoints for mic control, devices, TTS, and interruption."""

import asyncio
from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel, Field

from api.deps import ContainerDep
from voice.speech_to_text import list_input_devices
from voice.startup_lifecycle import build_startup_greeting_text

router = APIRouter(prefix="/api/voice", tags=["voice"])


class VoiceStartRequest(BaseModel):
    continuous: bool = False


class VoiceConfigRequest(BaseModel):
    device_index: int | None = None
    sensitivity: float | None = Field(default=None, ge=0.1, le=1.0)
    conversation_timeout: float | None = Field(default=None, ge=2.0, le=60.0)
    tts_rate: int | None = Field(default=None, ge=90, le=320)
    tts_volume: float | None = Field(default=None, ge=0.0, le=1.0)
    tts_voice: str | None = None
    tts_provider: Literal["f5_tts", "sapi5"] | None = None
    tts_fallback_voice: str | None = None
    tts_output_device_index: int | None = None


class MicTestRequest(BaseModel):
    duration_seconds: float = Field(default=4.5, ge=1.5, le=10.0)
    expected_text: str = Field(default="", max_length=1000)
    save_recording: bool | None = None


class DiagnosticConsentRequest(BaseModel):
    enabled: bool


class MicCalibrationRequest(BaseModel):
    ambient_seconds: float = Field(default=1.5, ge=0.5, le=4.0)
    speech_seconds: float = Field(default=3.0, ge=1.0, le=6.0)


class SpeakTestRequest(BaseModel):
    text: str = Field(min_length=1, max_length=12000)
    kind: Literal["response", "startup_greeting", "system"] = "response"
    speech_id: str | None = None


class StartupGreetingRequest(BaseModel):
    text: str = Field(default="", max_length=2000)
    frontend_ready: bool = True
    avatar_ready: bool = True
    session_id: str | None = Field(default=None, max_length=128)
    auto_listen_after: bool | None = None


@router.get("/status")
async def get_voice_status(container: ContainerDep) -> dict[str, object]:
    """Return real-time microphone, wake-word, TTS, and mode status."""
    return container.voice_manager.status()


@router.get("/devices")
async def get_audio_devices(container: ContainerDep) -> dict[str, object]:
    """List detected Windows microphones and installed TTS voices."""
    return {
        "microphones": container.voice_manager.list_microphones(),
        "outputs": container.voice_manager.list_outputs(),
        "voices": container.voice_manager.list_tts_voices(),
    }


@router.get("/startup-status")
async def get_startup_status(container: ContainerDep) -> dict[str, object]:
    """Return instrumented 11-milestone startup readiness & greeting diagnostics."""
    return container.voice_manager.startup_status()


@router.get("/diagnostics")
async def get_voice_diagnostics(container: ContainerDep) -> dict[str, object]:
    """Return real-time microphone signal, VAD, STT provider, and audio output diagnostics."""
    return container.voice_manager.diagnostics()


@router.post("/mic-test")
async def run_microphone_test(
    container: ContainerDep,
    body: MicTestRequest | None = None,
) -> dict[str, object]:
    """Capture a standalone spoken sample and verify STT without sending it to AI chat."""
    duration = body.duration_seconds if body is not None else 4.5
    expected = body.expected_text.strip() if body is not None and body.expected_text else ""
    save_rec = body.save_recording if body is not None else None
    if expected or save_rec is not None:
        return await asyncio.to_thread(
            container.voice_manager.run_mic_test,
            duration,
            expected_text=expected,
            save_recording=save_rec,
        )
    return await asyncio.to_thread(container.voice_manager.run_mic_test, duration)


@router.post("/diagnostic-consent")
async def set_diagnostic_consent(
    body: DiagnosticConsentRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Opt in or out of retaining temporary in-memory diagnostic WAV audio."""
    return container.voice_manager.set_diagnostic_recording_consent(body.enabled)


@router.post("/calibrate")
async def calibrate_microphone(
    container: ContainerDep,
    body: MicCalibrationRequest | None = None,
) -> dict[str, object]:
    """Run two-stage ambient noise + normal speech calibration and tune VAD safely."""
    amb = body.ambient_seconds if body is not None else 1.5
    sp = body.speech_seconds if body is not None else 3.0
    return await asyncio.to_thread(
        container.voice_manager.calibrate_microphone,
        ambient_seconds=amb,
        speech_seconds=sp,
    )


@router.get("/diagnostic-audio")
async def get_diagnostic_audio(container: ContainerDep) -> Response:
    """Serve temporary local 16 kHz WAV clip for microphone playback inspection."""
    wav = container.voice_manager.get_diagnostic_audio()
    if not wav:
        return Response(status_code=404, content="No diagnostic recording captured")
    return Response(
        content=wav,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@router.delete("/diagnostic-audio")
async def clear_diagnostic_audio(container: ContainerDep) -> dict[str, object]:
    """Immediately delete temporary in-memory diagnostic microphone recording."""
    return container.voice_manager.clear_diagnostic_audio()


@router.post("/start")
async def start_voice_listener(
    body: VoiceStartRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Start microphone listener in wake-word or continuous mode."""
    loop = asyncio.get_running_loop()
    return container.voice_manager.start(loop, continuous=body.continuous)


@router.post("/listen")
async def trigger_listen(container: ContainerDep) -> dict[str, object]:
    """Activate continuous listening immediately (or interrupt speech and listen)."""
    loop = asyncio.get_running_loop()
    return container.voice_manager.trigger_listen(loop)


@router.post("/stop")
async def stop_voice_listener(container: ContainerDep) -> dict[str, object]:
    """Stop microphone listener and background voice thread cleanly."""
    return container.voice_manager.stop_listening_sync()


@router.post("/interrupt")
async def interrupt_speech(container: ContainerDep) -> dict[str, object]:
    """Immediately stop active TTS speech playback."""
    container.voice_manager.interrupt_speech(reason="ui.stop_speaking")
    return container.voice_manager.status()


@router.post("/speak")
async def speak_text(body: SpeakTestRequest, container: ContainerDep) -> dict[str, object]:
    """Speak a sample phrase using the configured TTS engine."""
    container.voice_manager.bind_loop(asyncio.get_running_loop())
    sid = body.speech_id
    started = container.voice_manager.speak_response(
        body.text,
        wait=False,
        kind=body.kind,
        speech_id=sid,
    )
    return {"started": started, "kind": body.kind, "status": container.voice_manager.status()}


@router.post("/startup-greeting")
async def trigger_startup_greeting(
    body: StartupGreetingRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Idempotently trigger the one-time startup introduction per app launch."""
    container.voice_manager.bind_loop(asyncio.get_running_loop())
    sid = body.session_id.strip() if body.session_id else None
    if sid:
        last_greeted = await container.database.get_user_setting("last_greeted_launch_id", "")
        if last_greeted == sid:
            container.voice_manager.mark_session_greeted(sid)
            return {
                "started": False,
                "already_triggered": True,
                "waiting_for_provider": False,
                "speech_id": None,
                "status": container.voice_manager.status(),
                "startup_status": container.voice_manager.startup_status(),
            }

    greeting_text = body.text.strip()
    if not greeting_text:
        st = container.voice_manager.status()
        ver = container.groq_client.last_verification
        ai_ok = bool(
            container.groq_client.is_configured
            and (ver.connected if ver is not None else True)
        )
        greeting_text = build_startup_greeting_text(
            groq_configured=container.groq_client.is_configured,
            ai_connected=ai_ok,
            audio_output_ready=bool(st.get("audio_output_ready", st.get("tts_ready"))),
            tts_provider=str(st.get("tts_provider", "f5_tts")),
            mic_available=len(list_input_devices()) > 0,
        )

    res = container.voice_manager.trigger_startup_greeting_once(
        greeting_text,
        frontend_ready=body.frontend_ready,
        avatar_ready=body.avatar_ready,
        session_id=sid,
        auto_listen_after=body.auto_listen_after,
    )
    if sid and res.get("started"):
        await container.database.set_user_setting("last_greeted_launch_id", sid)
    return res


@router.patch("/config")
async def update_voice_config(
    body: VoiceConfigRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Update microphone, sensitivity, timeout, and TTS settings."""
    fields = getattr(body, "model_fields_set", set())
    return container.voice_manager.configure(
        device_index=body.device_index,
        update_device_index="device_index" in fields,
        sensitivity=body.sensitivity,
        conversation_timeout=body.conversation_timeout,
        tts_rate=body.tts_rate,
        tts_volume=body.tts_volume,
        tts_voice=body.tts_voice,
        tts_provider=body.tts_provider,
        tts_fallback_voice=body.tts_fallback_voice,
        tts_output_device_index=body.tts_output_device_index,
        update_output_device="tts_output_device_index" in fields,
    )


@router.post("/retry-provider")
async def retry_tts_provider(container: ContainerDep) -> dict[str, object]:
    """Retry initializing the local JARVIS_SHAAN F5-TTS worker."""
    return container.voice_manager.retry_tts_provider()
