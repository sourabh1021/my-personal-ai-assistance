import { useEffect, useState } from "react";
import { Activity, Mic, RefreshCw, Trash2, Volume2 } from "lucide-react";
import {
  clearDiagnosticAudio,
  fetchAudioDevices,
  fetchVoiceDiagnostics,
  getDiagnosticAudioUrl,
  retryVoiceProvider,
  runMicTest,
  speakSample,
  updateVoiceConfig,
  verifyAiConnection,
} from "../services/api";
import type {
  AudioDevice,
  MicTestResult,
  PublicSettings,
  TtsVoiceInfo,
  VerifyAiResponse,
  VoiceDiagnostics,
  VoiceStatus,
} from "../types/jarvis";

interface SettingsPageProps {
  settings: PublicSettings | null;
  voiceStatus: VoiceStatus | null;
  backendConnected: boolean;
  onRefresh: () => Promise<void>;
  onVoiceUpdated: (status: VoiceStatus) => void;
}

export function SettingsPage({
  settings,
  voiceStatus,
  backendConnected,
  onRefresh,
  onVoiceUpdated,
}: SettingsPageProps) {
  const [verifyingAi, setVerifyingAi] = useState(false);
  const [aiVerifyResult, setAiVerifyResult] = useState<VerifyAiResponse | null>(null);

  const [microphones, setMicrophones] = useState<AudioDevice[]>([]);
  const [outputs, setOutputs] = useState<AudioDevice[]>([]);
  const [voices, setVoices] = useState<TtsVoiceInfo[]>([]);

  const [deviceIndex, setDeviceIndex] = useState<string>("");
  const [outputDeviceIndex, setOutputDeviceIndex] = useState<string>("");
  const [sensitivity, setSensitivity] = useState<number>(0.5);
  const [timeoutSec, setTimeoutSec] = useState<number>(8);
  const [ttsRate, setTtsRate] = useState<number>(145);
  const [ttsVolume, setTtsVolume] = useState<number>(1.0);
  const [ttsVoice, setTtsVoice] = useState<string>("");
  const [ttsProviderPref, setTtsProviderPref] = useState<"f5_tts" | "sapi5">("f5_tts");
  const [retryingProvider, setRetryingProvider] = useState(false);
  const [diagnostics, setDiagnostics] = useState<VoiceDiagnostics | null>(null);
  const [micTesting, setMicTesting] = useState(false);
  const [micTestResult, setMicTestResult] = useState<MicTestResult | null>(null);
  const [diagAudioVersion, setDiagAudioVersion] = useState<number>(0);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!backendConnected) return;
    void fetchAudioDevices()
      .then((res) => {
        setMicrophones(res.microphones);
        setOutputs(res.outputs ?? []);
        setVoices(res.voices);
      })
      .catch(() => {});
  }, [backendConnected]);

  useEffect(() => {
    if (!backendConnected) return;
    let cancelled = false;
    const refreshDiag = () => {
      void fetchVoiceDiagnostics()
        .then((diag) => {
          if (!cancelled) setDiagnostics(diag);
        })
        .catch(() => {});
    };
    refreshDiag();
    const timer = window.setInterval(refreshDiag, 600);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [backendConnected]);

  useEffect(() => {
    if (!voiceStatus) return;
    setDeviceIndex(voiceStatus.device_index !== null ? String(voiceStatus.device_index) : "");
    setOutputDeviceIndex(
      voiceStatus.tts_output_device_index != null
        ? String(voiceStatus.tts_output_device_index)
        : ""
    );
    setSensitivity(voiceStatus.sensitivity);
    setTimeoutSec(voiceStatus.conversation_timeout);
    setTtsRate(voiceStatus.tts_rate);
    setTtsVolume(voiceStatus.tts_volume);
    setTtsVoice(voiceStatus.tts_fallback_voice ?? voiceStatus.tts_voice);
    if (voiceStatus.tts_provider_preferred) {
      setTtsProviderPref(voiceStatus.tts_provider_preferred);
    }
  }, [voiceStatus]);

  async function handleVerifyAi() {
    setVerifyingAi(true);
    setError(null);
    try {
      const res = await verifyAiConnection();
      setAiVerifyResult(res);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "AI verification failed");
    } finally {
      setVerifyingAi(false);
    }
  }

  async function handleSaveVoice() {
    setError(null);
    setSaveMessage(null);
    try {
      const updated = await updateVoiceConfig({
        device_index: deviceIndex === "" ? null : Number(deviceIndex),
        sensitivity,
        conversation_timeout: timeoutSec,
        tts_rate: ttsRate,
        tts_volume: ttsVolume,
        tts_voice: ttsVoice,
        tts_provider: ttsProviderPref,
        tts_fallback_voice: ttsVoice,
        tts_output_device_index: outputDeviceIndex === "" ? null : Number(outputDeviceIndex),
      });
      onVoiceUpdated(updated);
      const nextDiag = await fetchVoiceDiagnostics().catch(() => null);
      if (nextDiag) setDiagnostics(nextDiag);
      setSaveMessage("Voice configuration applied.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save voice settings");
    }
  }

  async function handleTestVoice() {
    setError(null);
    try {
      const res = await speakSample("Hello! My name is Jarvis, and my voice engine is operational.");
      onVoiceUpdated(res.status);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Voice test failed");
    }
  }

  async function handleRetryProvider() {
    setRetryingProvider(true);
    setError(null);
    try {
      const updated = await retryVoiceProvider();
      onVoiceUpdated(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Retry failed");
    } finally {
      setRetryingProvider(false);
    }
  }

  async function handleRunMicTest() {
    setMicTesting(true);
    setError(null);
    setMicTestResult(null);
    try {
      const res = await runMicTest(4.5);
      setMicTestResult(res);
      if (res.diagnostic_audio_ready) {
        setDiagAudioVersion(Date.now());
      }
      const nextDiag = await fetchVoiceDiagnostics().catch(() => null);
      if (nextDiag) setDiagnostics(nextDiag);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Microphone test failed");
    } finally {
      setMicTesting(false);
    }
  }

  async function handleClearDiagnosticAudio() {
    try {
      await clearDiagnosticAudio();
      setDiagAudioVersion(0);
      const nextDiag = await fetchVoiceDiagnostics().catch(() => null);
      if (nextDiag) setDiagnostics(nextDiag);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear temporary audio");
    }
  }

  const providerState = voiceStatus?.tts_provider_status ?? (voiceStatus?.tts_ready ? "connected" : "error");
  const providerStatusLabel =
    providerState === "connected"
      ? "Connected"
      : providerState === "loading"
        ? "Loading"
        : providerState === "fallback_active"
          ? "Fallback Active"
          : "Error";
  const providerBadgeClass =
    providerState === "connected"
      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
      : providerState === "loading"
        ? "border-cyan-500/40 bg-cyan-500/15 text-cyan-200"
        : providerState === "fallback_active"
          ? "border-amber-500/40 bg-amber-500/15 text-amber-200"
          : "border-rose-500/40 bg-rose-500/15 text-rose-200";

  return (
    <div className="flex-1 space-y-5 overflow-y-auto pr-1">
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* AI Configuration */}
      <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
        <h2 className="text-sm font-semibold text-slate-100">AI Engine Configuration</h2>
        {settings ? (
          <div className="mt-4 space-y-4">
            <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">AI Provider</div>
                <div className="mt-1 font-medium text-slate-100">{settings.ai_provider}</div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Preferred / Active Model</div>
                <div className="mt-1 font-mono text-cyan-300">
                  {settings.active_model ?? settings.groq_model}
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Groq API Key (.env)</div>
                <div className="mt-1 font-mono text-slate-100">
                  {settings.groq_configured
                    ? settings.groq_key_masked || "Configured"
                    : "Missing in .env"}
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Fallback Model</div>
                <div className="mt-1 font-mono text-slate-100">{settings.groq_fallback_model}</div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={verifyingAi || !backendConnected}
                onClick={() => void handleVerifyAi()}
                className="rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-40"
              >
                {verifyingAi ? "Verifying Groq..." : "Verify Groq Connection"}
              </button>
              {aiVerifyResult && (
                <span
                  className={`text-xs ${
                    aiVerifyResult.connected ? "text-emerald-300" : "text-amber-300"
                  }`}
                >
                  {aiVerifyResult.message}
                </span>
              )}
            </div>
          </div>
        ) : (
          <p className="mt-2 text-xs text-slate-400">Connect backend to inspect AI settings.</p>
        )}
      </section>

      {/* Voice & Audio Configuration */}
      <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">Voice &amp; Wake-Word Settings</h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Local wake word: <span className="font-mono text-cyan-300">{voiceStatus?.wake_word ?? "jarvis"}</span>{" "}
              &bull; Wake engine: {voiceStatus?.wake_word_ready ? "Local Vosk Ready" : "Not Ready"}
            </p>
          </div>
          <div className="flex items-center gap-2">
            {(providerState === "fallback_active" || providerState === "error") && (
              <button
                type="button"
                disabled={!backendConnected || retryingProvider}
                onClick={() => void handleRetryProvider()}
                className="flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-200 hover:bg-amber-500/20 disabled:opacity-40"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${retryingProvider ? "animate-spin" : ""}`} />
                Retry JARVIS_SHAAN
              </button>
            )}
            <button
              type="button"
              disabled={!backendConnected || !voiceStatus?.tts_ready}
              onClick={() => void handleTestVoice()}
              className="flex items-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-1.5 text-xs text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-40"
            >
              <Volume2 className="h-3.5 w-3.5" />
              Test Voice Output
            </button>
          </div>
        </div>

        {/* Live Voice Provider Status Strip */}
        <div className="mt-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-slate-400">Active Voice Profile</div>
            <div className="mt-1 font-mono font-semibold text-cyan-300">
              {voiceStatus?.tts_voice_profile ?? "JARVIS_SHAAN"}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-slate-400">Provider Status</div>
            <div className="mt-1 flex items-center gap-2">
              <span className={`rounded border px-2 py-0.5 text-[11px] font-medium ${providerBadgeClass}`}>
                {providerStatusLabel}
              </span>
              {voiceStatus?.tts_vram_mb != null && voiceStatus.tts_vram_mb > 0 && (
                <span className="font-mono text-[11px] text-slate-400">
                  {Math.round(voiceStatus.tts_vram_mb)} MB VRAM
                </span>
              )}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-slate-400">Runtime Engine</div>
            <div className="mt-1 truncate text-slate-200" title={voiceStatus?.tts_provider_detail}>
              {voiceStatus?.tts_provider_detail || "Local TTS subsystem"}
            </div>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 text-xs sm:grid-cols-2">
          <div>
            <label className="mb-1 block text-slate-400">Primary Voice Provider</label>
            <select
              value={ttsProviderPref}
              onChange={(e) => setTtsProviderPref(e.target.value as "f5_tts" | "sapi5")}
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              <option value="f5_tts">JARVIS_SHAAN (Local F5-TTS CUDA)</option>
              <option value="sapi5">Windows SAPI5</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-slate-400">Fallback Voice (SAPI5)</label>
            <select
              value={ttsVoice}
              onChange={(e) => setTtsVoice(e.target.value)}
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              <option value="">System Default SAPI5 Voice</option>
              {voices.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-slate-400">Microphone Input Device</label>
            <select
              value={deviceIndex}
              onChange={(e) => setDeviceIndex(e.target.value)}
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              <option value="">System Default Microphone</option>
              {microphones.map((m) => (
                <option key={m.index} value={String(m.index)}>
                  {m.name} {m.is_default ? "(Default)" : ""}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-slate-400">Audio Output Device (Speakers)</label>
            <select
              value={outputDeviceIndex}
              onChange={(e) => setOutputDeviceIndex(e.target.value)}
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              <option value="">Auto / Windows Default Output</option>
              {outputs.map((o) => (
                <option key={o.index} value={String(o.index)}>
                  {o.name} {o.is_default ? "(Windows Default)" : ""}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-slate-400">
              Microphone Sensitivity ({sensitivity.toFixed(2)})
            </label>
            <input
              type="range"
              min="0.1"
              max="1.0"
              step="0.05"
              value={sensitivity}
              onChange={(e) => setSensitivity(Number(e.target.value))}
              className="w-full accent-cyan-400"
            />
          </div>

          <div>
            <label className="mb-1 block text-slate-400">
              Continuous Follow-Up Timeout ({timeoutSec.toFixed(0)}s)
            </label>
            <input
              type="range"
              min="3"
              max="30"
              step="1"
              value={timeoutSec}
              onChange={(e) => setTimeoutSec(Number(e.target.value))}
              className="w-full accent-cyan-400"
            />
          </div>

          <div>
            <label className="mb-1 block text-slate-400">
              Speech Rate ({ttsRate} WPM{ttsRate >= 135 && ttsRate <= 155 ? " · Medium" : ""})
            </label>
            <input
              type="range"
              min="110"
              max="220"
              step="5"
              value={ttsRate}
              onChange={(e) => setTtsRate(Number(e.target.value))}
              className="w-full accent-cyan-400"
            />
          </div>

          <div>
            <label className="mb-1 block text-slate-400">
              Speech Volume ({Math.round(ttsVolume * 100)}%)
            </label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={ttsVolume}
              onChange={(e) => setTtsVolume(Number(e.target.value))}
              className="w-full accent-cyan-400"
            />
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={!backendConnected}
            onClick={() => void handleSaveVoice()}
            className="rounded-lg bg-cyan-400 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-40"
          >
            Apply Voice Settings
          </button>
          {saveMessage && <span className="text-xs text-emerald-300">{saveMessage}</span>}
        </div>
      </section>

      {/* Microphone & Audio Diagnostics Panel */}
      <section className="rounded-2xl border border-cyan-500/20 bg-[#0a101e]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Activity className="h-4 w-4 text-cyan-400" />
              Microphone &amp; Audio Diagnostics
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Live hardware telemetry and isolated speech recognition test without triggering JARVIS chat.
            </p>
          </div>
          <button
            type="button"
            disabled={!backendConnected || micTesting}
            onClick={() => void handleRunMicTest()}
            className="flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-40"
          >
            <Mic className={`h-3.5 w-3.5 ${micTesting ? "animate-pulse text-emerald-300" : ""}`} />
            {micTesting ? "Listening (Speak Naturally)..." : "Test Microphone (Speak Naturally)"}
          </button>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-slate-400">Selected Microphone</div>
            <div className="mt-1 truncate font-medium text-slate-100" title={diagnostics?.selected_mic_name}>
              {diagnostics?.selected_mic_name ?? "Default Microphone"}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-slate-400">
              Index: {diagnostics?.resolved_device_index ?? diagnostics?.device_index ?? "auto"} &bull;{" "}
              <span
                className={
                  diagnostics?.connection_status === "connected"
                    ? "text-emerald-300"
                    : diagnostics?.connection_status === "error"
                      ? "text-rose-300"
                      : "text-amber-300"
                }
              >
                {diagnostics?.connection_status ?? "standby"}
              </span>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-slate-400">Capture Format &amp; Output</div>
            <div className="mt-1 font-mono text-slate-200">
              {diagnostics?.input_sample_rate ?? 16000} Hz &rarr; {diagnostics?.target_sample_rate ?? 16000} Hz ({diagnostics?.input_channels ?? 1} ch)
            </div>
            <div className="mt-0.5 truncate text-[11px] text-slate-400" title={diagnostics?.output_device_name}>
              Out: {diagnostics?.output_device_name ?? "Default Output"}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="flex items-center justify-between text-slate-400">
              <span>Live Input Level</span>
              <span className="font-mono text-cyan-300">
                {diagnostics?.live_input_rms?.toFixed(1) ?? "0.0"} RMS
              </span>
            </div>
            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all duration-150"
                style={{
                  width: `${Math.min(100, Math.round(((diagnostics?.live_input_rms ?? 0) / 1200) * 100))}%`,
                }}
              />
            </div>
            <div className="mt-1 font-mono text-[11px] text-slate-400">
              Noise Floor: {diagnostics?.noise_floor_rms?.toFixed(1) ?? "0.0"} &bull; VAD Gate:{" "}
              {diagnostics?.speech_threshold?.toFixed(0) ?? "380"}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-slate-400">VAD &amp; Recognition State</div>
            <div className="mt-1 flex flex-wrap items-center gap-1.5">
              <span
                className={`rounded border px-1.5 py-0.5 text-[11px] ${
                  diagnostics?.vad_listening
                    ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                    : "border-slate-700 bg-slate-800 text-slate-400"
                }`}
              >
                VAD: {diagnostics?.vad_listening ? "Listening" : "Idle"}
              </span>
              <span
                className={`rounded border px-1.5 py-0.5 text-[11px] ${
                  diagnostics?.recording
                    ? "border-cyan-500/40 bg-cyan-500/20 text-cyan-200"
                    : "border-slate-700 bg-slate-800 text-slate-400"
                }`}
              >
                {diagnostics?.recording ? "Recording" : "Not Recording"}
              </span>
            </div>
            <div className="mt-1 font-mono text-[11px] text-slate-400">
              STT: {diagnostics?.stt_provider ?? "groq_whisper_turbo"}
              {diagnostics?.stt_model ? ` (${diagnostics.stt_model})` : ""}
              {diagnostics?.transcription_duration_ms != null
                ? ` · ${diagnostics.transcription_duration_ms.toFixed(0)} ms`
                : ""}
            </div>
          </div>
        </div>

        {/* DSP Pipeline Telemetry Row */}
        <div className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <div className="text-slate-400">Raw vs. Processed Signal</div>
            <div className="mt-1 font-mono text-[11px] text-slate-200">
              Raw: {diagnostics?.raw_rms?.toFixed(1) ?? "0.0"} RMS / Peak {diagnostics?.raw_peak ?? 0}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-cyan-300">
              Out: {diagnostics?.processed_rms?.toFixed(1) ?? "0.0"} RMS / Peak {diagnostics?.processed_peak ?? 0}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <div className="text-slate-400">Per-Channel RMS &amp; Clipping</div>
            <div className="mt-1 font-mono text-[11px] text-slate-200">
              Channels:{" "}
              {diagnostics?.per_channel_rms && diagnostics.per_channel_rms.length > 0
                ? diagnostics.per_channel_rms.map((v, i) => `ch${i}=${v.toFixed(1)}`).join(" ")
                : "n/a"}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-slate-400">
              Clipping: {(diagnostics?.clipping_percent ?? 0).toFixed(2)}% &bull; SNR:{" "}
              {diagnostics?.estimated_snr_db != null ? `${diagnostics.estimated_snr_db} dB` : "n/a"}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <div className="text-slate-400">Resampler &amp; Timing</div>
            <div className="mt-1 truncate font-mono text-[11px] text-emerald-300" title={diagnostics?.resampling_quality}>
              {diagnostics?.resampling_quality ?? "kaiser_windowed_sinc_58db"}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-slate-400">
              Dur: {(diagnostics?.audio_duration_ms ?? 0).toFixed(0)} ms &bull; VAD:{" "}
              {diagnostics?.vad_start_ms != null && diagnostics?.vad_end_ms != null
                ? `${diagnostics.vad_start_ms.toFixed(0)}–${diagnostics.vad_end_ms.toFixed(0)} ms`
                : "n/a"}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <div className="flex items-center justify-between text-slate-400">
              <span>Temporary Audio Check</span>
              {diagnostics?.diagnostic_audio_ready && (
                <button
                  type="button"
                  onClick={() => void handleClearDiagnosticAudio()}
                  className="flex items-center gap-1 text-[11px] text-rose-300 hover:text-rose-200"
                >
                  <Trash2 className="h-3 w-3" />
                  Clear
                </button>
              )}
            </div>
            {diagnostics?.diagnostic_audio_ready ? (
              <audio
                key={diagAudioVersion}
                controls
                src={getDiagnosticAudioUrl(diagAudioVersion || 1)}
                className="mt-1.5 h-7 w-full"
              />
            ) : (
              <div className="mt-1 text-[11px] text-slate-500">
                Run Test Microphone to inspect local temporary 16 kHz audio.
              </div>
            )}
          </div>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
            <div className="text-slate-400">Last Recognized Transcript</div>
            <div className="mt-1 text-slate-100">
              {diagnostics?.last_transcript ? (
                <span>&ldquo;{diagnostics.last_transcript}&rdquo;</span>
              ) : (
                <span className="text-slate-500">No transcript captured yet in this session.</span>
              )}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
            <div className="text-slate-400">Recognition Errors</div>
            <div className="mt-1 text-slate-200">
              {diagnostics?.recognition_error || diagnostics?.microphone_error ? (
                <span className="text-rose-300">
                  {diagnostics.recognition_error ?? diagnostics.microphone_error}
                </span>
              ) : (
                <span className="text-emerald-300">None</span>
              )}
            </div>
          </div>
        </div>

        {micTestResult && (
          <div className="mt-3 rounded-xl border border-cyan-500/30 bg-cyan-950/25 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-cyan-200">
                Microphone Test Result ({micTestResult.status})
              </span>
              <span className="font-mono text-[11px] text-slate-300">
                Provider: {micTestResult.provider || "none"} &bull; {micTestResult.duration_ms.toFixed(0)} ms &bull; Peak {micTestResult.peak_rms.toFixed(0)} / Avg {micTestResult.avg_rms.toFixed(1)} RMS
              </span>
            </div>
            <div className="mt-1.5 text-slate-100">
              {micTestResult.transcript ? (
                <span>Recognized: &ldquo;{micTestResult.transcript}&rdquo;</span>
              ) : (
                <span className="text-amber-200">
                  {micTestResult.error ?? "No clear speech was detected during the test window."}
                </span>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
