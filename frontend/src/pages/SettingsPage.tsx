import { useEffect, useState } from "react";
import { Activity, Globe, Mic, RefreshCw, Trash2, Volume2 } from "lucide-react";
import {
  calibrateMicrophone,
  clearDiagnosticAudio,
  fetchAudioDevices,
  fetchVoiceDiagnostics,
  getDiagnosticAudioUrl,
  retryVoiceProvider,
  runMicTest,
  setDiagnosticConsent,
  speakSample,
  updatePublicSettings,
  updateVoiceConfig,
  verifyAiConnection,
} from "../services/api";
import type {
  AudioDevice,
  LanguagePreference,
  MicCalibrationResult,
  MicTestResult,
  PublicSettings,
  TtsVoiceInfo,
  VerifyAiResponse,
  VoiceDiagnostics,
  VoiceStatus,
} from "../types/jarvis";

const TEST_SENTENCES = [
  "Jarvis, open Google Chrome.",
  "Search Google for machine learning tutorials.",
  "Open my project folder.",
  "Increase the volume a little.",
  "Play some relaxing music on YouTube.",
  "What is the weather in Bengaluru?",
  "Open Visual Studio Code.",
  "Can you explain this in simple English?",
  "ChatGPT who is the Prime Minister of India?",
];

const LANGUAGE_MODE_OPTIONS: Array<{
  value: LanguagePreference;
  label: string;
  description: string;
}> = [
  {
    value: "auto",
    label: "Automatic (Default)",
    description: "Follows the user's latest English, Hindi, or Hinglish input.",
  },
  { value: "en", label: "English", description: "Always respond in English." },
  { value: "hi", label: "Hindi", description: "Always respond in Hindi (Devanagari)." },
  { value: "hinglish", label: "Hinglish", description: "Always respond in natural Hinglish." },
];

function formatLanguageName(code: string | undefined): string {
  switch ((code || "").toLowerCase()) {
    case "hi":
      return "Hindi (Devanagari)";
    case "hinglish":
      return "Hinglish (Mixed)";
    case "auto":
      return "Automatic";
    case "en":
    default:
      return "English";
  }
}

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
  const [savingModels, setSavingModels] = useState(false);
  const [groqApiKeyInput, setGroqApiKeyInput] = useState<string>("");
  const [savingApiKey, setSavingApiKey] = useState(false);
  const [aiVerifyResult, setAiVerifyResult] = useState<VerifyAiResponse | null>(null);
  const [selectedPrimaryModel, setSelectedPrimaryModel] = useState<string>("openai/gpt-oss-120b");
  const [selectedFallbackModel, setSelectedFallbackModel] = useState<string>("openai/gpt-oss-20b");
  const [languagePreference, setLanguagePreference] = useState<LanguagePreference>("auto");
  const [savingLanguage, setSavingLanguage] = useState(false);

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
  const [autoStartupGreeting, setAutoStartupGreeting] = useState<boolean>(true);
  const [customVocabInput, setCustomVocabInput] = useState<string>("");
  const [retryingProvider, setRetryingProvider] = useState(false);
  const [diagnostics, setDiagnostics] = useState<VoiceDiagnostics | null>(null);
  const [calibrating, setCalibrating] = useState(false);
  const [calibrationResult, setCalibrationResult] = useState<MicCalibrationResult | null>(null);
  const [expectedTestPhrase, setExpectedTestPhrase] = useState<string>(TEST_SENTENCES[0]);
  const [micTesting, setMicTesting] = useState(false);
  const [micTestResult, setMicTestResult] = useState<MicTestResult | null>(null);
  const [diagAudioVersion, setDiagAudioVersion] = useState<number>(0);
  const [diagRecordingConsent, setDiagRecordingConsent] = useState<boolean>(false);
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
    if (voiceStatus.auto_startup_greeting !== undefined) {
      setAutoStartupGreeting(voiceStatus.auto_startup_greeting);
    }
  }, [voiceStatus]);

  useEffect(() => {
    if (!settings) return;
    if (settings.groq_model) {
      setSelectedPrimaryModel(settings.groq_model);
    }
    if (settings.groq_fallback_model) {
      setSelectedFallbackModel(settings.groq_fallback_model);
    }
    if (settings.auto_startup_greeting !== undefined) {
      setAutoStartupGreeting(settings.auto_startup_greeting);
    }
    if (settings.custom_vocabulary) {
      setCustomVocabInput(settings.custom_vocabulary.join(", "));
    }
    if (settings.language_preference) {
      setLanguagePreference(settings.language_preference);
    }
  }, [settings]);

  async function handleChangeLanguagePreference(nextPref: LanguagePreference) {
    setLanguagePreference(nextPref);
    setSavingLanguage(true);
    setError(null);
    setSaveMessage(null);
    try {
      await updatePublicSettings({ language_preference: nextPref });
      await onRefresh();
      setSaveMessage(`Language mode updated to ${formatLanguageName(nextPref)}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update language preference");
    } finally {
      setSavingLanguage(false);
    }
  }

  async function handleSaveAiModels() {
    setSavingModels(true);
    setError(null);
    setSaveMessage(null);
    try {
      await updatePublicSettings({
        groq_model: selectedPrimaryModel,
        groq_fallback_model: selectedFallbackModel,
      });
      await onRefresh();
      setSaveMessage("Chat model configuration verified and saved.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update chat model configuration");
    } finally {
      setSavingModels(false);
    }
  }

  async function handleSaveApiKey() {
    const trimmed = groqApiKeyInput.trim();
    if (!trimmed) {
      setError("Enter a valid Groq API key before saving.");
      return;
    }
    setSavingApiKey(true);
    setError(null);
    setSaveMessage(null);
    try {
      await updatePublicSettings({ groq_api_key: trimmed });
      setGroqApiKeyInput("");
      await onRefresh();
      setSaveMessage("Groq API key saved securely to user configuration.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save Groq API key");
    } finally {
      setSavingApiKey(false);
    }
  }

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
      const vocabTerms = customVocabInput
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);
      await updatePublicSettings({
        auto_startup_greeting: autoStartupGreeting,
        custom_vocabulary: vocabTerms,
      });
      onVoiceUpdated(updated);
      await onRefresh();
      const nextDiag = await fetchVoiceDiagnostics().catch(() => null);
      if (nextDiag) setDiagnostics(nextDiag);
      setSaveMessage("Voice configuration and preferences applied.");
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
      const res = await runMicTest(4.5, expectedTestPhrase, diagRecordingConsent);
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

  async function handleToggleDiagnosticConsent(enabled: boolean) {
    setDiagRecordingConsent(enabled);
    setError(null);
    try {
      await setDiagnosticConsent(enabled);
      if (!enabled) {
        setDiagAudioVersion(0);
      }
      const nextDiag = await fetchVoiceDiagnostics().catch(() => null);
      if (nextDiag) setDiagnostics(nextDiag);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update diagnostic recording consent");
    }
  }

  async function handleCalibrateMic() {
    setCalibrating(true);
    setError(null);
    try {
      const res = await calibrateMicrophone(1.5, 3.0);
      setCalibrationResult(res);
      const nextDiag = await fetchVoiceDiagnostics().catch(() => null);
      if (nextDiag) setDiagnostics(nextDiag);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Microphone calibration failed");
    } finally {
      setCalibrating(false);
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
            <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-3">
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Configured Primary Model</div>
                <select
                  aria-label="Configured Primary Model"
                  value={selectedPrimaryModel}
                  onChange={(e) => setSelectedPrimaryModel(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700/80 bg-[#060a14] px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                >
                  {(settings.approved_chat_models ?? ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]).map(
                    (modelId) => (
                      <option key={modelId} value={modelId}>
                        {modelId}
                      </option>
                    )
                  )}
                </select>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Configured Fallback Model</div>
                <select
                  aria-label="Configured Fallback Model"
                  value={selectedFallbackModel}
                  onChange={(e) => setSelectedFallbackModel(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700/80 bg-[#060a14] px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                >
                  {(settings.approved_chat_models ?? ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]).map(
                    (modelId) => (
                      <option key={modelId} value={modelId}>
                        {modelId}
                      </option>
                    )
                  )}
                </select>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Actual Active Model</div>
                <div
                  data-testid="actual-active-model"
                  className="mt-1.5 font-mono font-medium text-cyan-300"
                >
                  {settings.active_model ?? "Unverified"}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-400">
                  Provider: {settings.ai_provider} &bull; Key:{" "}
                  {settings.groq_configured
                    ? settings.groq_key_masked || "Configured"
                    : "Not Configured"}
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
              <label
                htmlFor="groq-api-key-input"
                className="block text-xs font-medium text-slate-300"
              >
                Groq API Key {settings.groq_configured ? "(Update / Rotate)" : "(Required for Cloud AI & Whisper)"}
              </label>
              <div className="mt-2 flex flex-wrap items-center gap-2">
                <input
                  id="groq-api-key-input"
                  type="password"
                  value={groqApiKeyInput}
                  onChange={(e) => setGroqApiKeyInput(e.target.value)}
                  placeholder="gsk_..."
                  autoComplete="off"
                  className="min-w-[220px] flex-1 rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-1.5 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-cyan-400 focus:outline-none"
                />
                <button
                  type="button"
                  disabled={savingApiKey || !backendConnected || !groqApiKeyInput.trim()}
                  onClick={() => void handleSaveApiKey()}
                  className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
                >
                  {savingApiKey ? "Saving Key..." : "Save API Key"}
                </button>
              </div>
              <p className="mt-1.5 text-[11px] text-slate-500">
                Stored locally in your user configuration folder outside the installation directory. Never exposed or bundled.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Model Availability</div>
                <div className="mt-1 font-medium text-slate-100">
                  {settings.preferred_model_available
                    ? "Primary Available"
                    : settings.active_model_available && settings.active_model
                      ? `Using Fallback (${settings.active_model})`
                      : aiVerifyResult?.connected
                        ? `Using ${aiVerifyResult.active_model ?? "Fallback"}`
                        : settings.last_model_error || aiVerifyResult?.error_code
                          ? "Unavailable"
                          : "Pending Verification"}
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Last Model-Selection Error</div>
                <div
                  data-testid="last-model-error"
                  className="mt-1 break-words font-mono text-[11px] text-amber-200"
                >
                  {settings.last_model_error || aiVerifyResult?.last_model_error || "None"}
                </div>
              </div>
            </div>

            {settings.model_migration_notices && settings.model_migration_notices.length > 0 && (
              <div className="rounded-xl border border-amber-500/30 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
                {settings.model_migration_notices.join(" ")}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={savingModels || !backendConnected}
                onClick={() => void handleSaveAiModels()}
                className="rounded-lg bg-cyan-400 px-3 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-40"
              >
                {savingModels ? "Saving Models..." : "Save Model Selection"}
              </button>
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

      {/* Language Configuration */}
      <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Globe className="h-4 w-4 text-cyan-400" />
              Language
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Multilingual English, Hindi, and Hinglish understanding and response preference.
            </p>
          </div>
          {savingLanguage && <span className="text-xs text-cyan-300">Saving...</span>}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-2 lg:grid-cols-4">
          {LANGUAGE_MODE_OPTIONS.map((opt) => {
            const active = languagePreference === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                disabled={!backendConnected || savingLanguage}
                onClick={() => void handleChangeLanguagePreference(opt.value)}
                aria-pressed={active}
                className={`rounded-xl border p-3 text-left transition disabled:opacity-50 ${
                  active
                    ? "border-cyan-400/60 bg-cyan-500/15 text-cyan-100"
                    : "border-slate-800 bg-slate-900/60 text-slate-300 hover:border-slate-700"
                }`}
              >
                <div className="font-semibold">{opt.label}</div>
                <div className="mt-1 text-[11px] text-slate-400">{opt.description}</div>
              </button>
            );
          })}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-slate-400">Detected Input Language</div>
            <div
              data-testid="detected-input-language"
              className="mt-1 font-medium text-cyan-300"
            >
              {formatLanguageName(
                settings?.detected_input_language ?? voiceStatus?.detected_input_language
              )}
              {(settings?.is_code_switched ?? voiceStatus?.is_code_switched)
                ? " · Code-Switched"
                : ""}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-slate-400">Current Response Language</div>
            <div
              data-testid="current-response-language"
              className="mt-1 font-medium text-emerald-300"
            >
              {formatLanguageName(
                settings?.current_response_language ?? voiceStatus?.current_response_language
              )}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-slate-400">Active Speech Recognition Provider</div>
            <div
              data-testid="active-stt-provider"
              className="mt-1 truncate font-mono text-slate-200"
            >
              {settings?.active_stt_provider ?? voiceStatus?.stt_provider ?? "groq_whisper_v3"}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-slate-400">Active TTS Provider</div>
            <div
              data-testid="active-tts-provider"
              className="mt-1 truncate font-mono text-slate-200"
            >
              {voiceStatus?.tts_provider ?? settings?.active_tts_provider ?? "f5_tts"}
            </div>
          </div>
        </div>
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

          <div className="sm:col-span-2">
            <label className="flex cursor-pointer items-center gap-2.5 rounded-xl border border-slate-800 bg-slate-900/50 px-3 py-2.5 text-slate-200">
              <input
                type="checkbox"
                checked={autoStartupGreeting}
                onChange={(e) => setAutoStartupGreeting(e.target.checked)}
                className="h-4 w-4 accent-cyan-400"
              />
              <span>
                <span className="font-medium">Automatic Startup Greeting</span>
                <span className="ml-2 text-slate-400">
                  Speak time-aware intro once on launch and start continuous listening.
                </span>
              </span>
            </label>
          </div>

          <div className="sm:col-span-2">
            <label className="mb-1 block text-slate-400">
              Custom Indian English &amp; Project Vocabulary Hints (comma-separated)
            </label>
            <input
              type="text"
              value={customVocabInput}
              onChange={(e) => setCustomVocabInput(e.target.value)}
              placeholder="e.g. RNSIT, Sourabh, Saiyaara, FastAPI, MongoDB"
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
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
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={!backendConnected || calibrating || micTesting}
              onClick={() => void handleCalibrateMic()}
              className="flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
            >
              <Activity className={`h-3.5 w-3.5 ${calibrating ? "animate-spin" : ""}`} />
              {calibrating ? "Calibrating (Quiet -> Speak)..." : "Calibrate Microphone"}
            </button>
            <button
              type="button"
              disabled={!backendConnected || micTesting || calibrating}
              onClick={() => void handleRunMicTest()}
              className="flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-40"
            >
              <Mic className={`h-3.5 w-3.5 ${micTesting ? "animate-pulse text-emerald-300" : ""}`} />
              {micTesting ? "Listening (Speak Prompt)..." : "Test Microphone"}
            </button>
          </div>
        </div>

        <div className="mt-3 space-y-2 rounded-xl border border-slate-800 bg-slate-900/50 p-3 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-slate-400">Voice Testing Phrase:</span>
            <select
              aria-label="Preset Voice Test Phrase"
              value={TEST_SENTENCES.includes(expectedTestPhrase) ? expectedTestPhrase : ""}
              onChange={(e) => {
                if (e.target.value) setExpectedTestPhrase(e.target.value);
              }}
              className="min-w-[200px] rounded-lg border border-slate-700/80 bg-[#060a14] px-2.5 py-1.5 text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              <option value="">Custom phrase...</option>
              {TEST_SENTENCES.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
            <input
              type="text"
              aria-label="Intended Test Phrase"
              value={expectedTestPhrase}
              onChange={(e) => setExpectedTestPhrase(e.target.value)}
              placeholder="Type what you intend to speak..."
              className="min-w-[220px] flex-1 rounded-lg border border-slate-700/80 bg-[#060a14] px-2.5 py-1.5 text-slate-100 placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <label className="flex cursor-pointer items-center gap-2 text-[11px] text-slate-300">
            <input
              type="checkbox"
              checked={diagnostics?.diagnostic_recording_consent ?? diagRecordingConsent}
              onChange={(e) => void handleToggleDiagnosticConsent(e.target.checked)}
              className="rounded border-slate-600 bg-slate-900 text-cyan-400 focus:ring-cyan-400"
            />
            <span>
              Consent to hold temporary diagnostic WAV sample in memory (off by default)
            </span>
          </label>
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
              {" "}&bull; {diagnostics?.host_api ?? "auto"}
            </div>
            <div className="mt-0.5 text-[11px] text-slate-400">
              Health:{" "}
              <span
                className={
                  diagnostics?.mic_health === "healthy"
                    ? "text-emerald-300"
                    : diagnostics?.mic_health === "disconnected" || diagnostics?.mic_health === "clipping"
                      ? "text-rose-300"
                      : "text-amber-300"
                }
              >
                {diagnostics?.mic_health ?? "standby"}
              </span>{" "}
              &bull; {microphones.length} input devices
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
              Engine: {diagnostics?.vad_engine ?? "silero_onnx"} (prob{" "}
              {diagnostics?.vad_speech_prob?.toFixed(2) ?? "0.00"}) &bull; STT:{" "}
              {diagnostics?.stt_model ?? "whisper-large-v3"}
              {diagnostics?.stt_escalated ? " [escalated]" : ""}
              {diagnostics?.transcription_duration_ms != null
                ? ` · ${diagnostics.transcription_duration_ms.toFixed(0)} ms`
                : ""}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-slate-400">
              Clip:{" "}
              <span
                className={
                  diagnostics?.clipping_detected ? "font-semibold text-rose-300" : "text-emerald-300"
                }
              >
                {diagnostics?.clipping_detected ? "CLIPPING" : "Safe"}
              </span>{" "}
              &bull; Rejected: {diagnostics?.rejected_transcripts ?? 0}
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
            {diagnostics?.raw_transcript &&
              diagnostics.normalized_transcript &&
              diagnostics.raw_transcript !== diagnostics.normalized_transcript && (
                <div className="mt-1 text-[11px] text-slate-400">
                  Raw: &ldquo;{diagnostics.raw_transcript}&rdquo; &rarr; Norm: &ldquo;
                  {diagnostics.normalized_transcript}&rdquo;
                </div>
              )}
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
            <div className="text-slate-400">Rejection Reason &amp; Errors</div>
            <div className="mt-1 text-slate-200">
              {diagnostics?.recognition_error || diagnostics?.microphone_error ? (
                <span className="text-rose-300">
                  {diagnostics.recognition_error ?? diagnostics.microphone_error}
                </span>
              ) : diagnostics?.last_rejection_reason ? (
                <span className="text-amber-300">
                  Gate filtered: {diagnostics.last_rejection_reason}
                </span>
              ) : (
                <span className="text-emerald-300">None</span>
              )}
            </div>
            {diagnostics?.error_category && (
              <div className="mt-1 font-mono text-[11px] text-amber-300">
                Category: {diagnostics.error_category}
              </div>
            )}
          </div>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 text-xs lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <div className="flex items-center justify-between text-slate-400">
              <span>Command Intelligence &amp; Voice State</span>
              <span className="font-mono text-[11px] text-cyan-300">
                {diagnostics?.pipeline_stage ?? "IDLE"}
              </span>
            </div>
            <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
              <div>
                <span className="text-slate-400">Lang (In &rarr; Out):</span>{" "}
                <span className="font-mono text-slate-200">
                  {diagnostics?.detected_input_language ?? voiceStatus?.detected_input_language ?? "en"} &rarr;{" "}
                  {diagnostics?.current_response_language ?? voiceStatus?.current_response_language ?? "en"}
                </span>
              </div>
              <div>
                <span className="text-slate-400">Reliability:</span>{" "}
                <span className="font-mono text-slate-200">
                  {diagnostics?.stt_reliability ?? "high"}
                </span>
              </div>
              <div>
                <span className="text-slate-400">Intent:</span>{" "}
                <span className="font-mono text-cyan-200">
                  {diagnostics?.detected_intent ?? "—"}
                </span>
              </div>
              <div>
                <span className="text-slate-400">Target:</span>{" "}
                <span className="font-mono text-slate-200">
                  {diagnostics?.identified_target ?? "—"}
                </span>
              </div>
              <div>
                <span className="text-slate-400">Planned Action:</span>{" "}
                <span className="font-mono text-slate-200">
                  {diagnostics?.planned_action ?? "chat"}
                </span>
              </div>
              <div>
                <span className="text-slate-400">Execution Result:</span>{" "}
                <span className="font-mono text-emerald-300">
                  {diagnostics?.execution_result ?? "—"}
                </span>
              </div>
              <div>
                <span className="text-slate-400">STT Provider:</span>{" "}
                <span className="font-mono text-slate-200">
                  {diagnostics?.stt_provider ?? voiceStatus?.stt_provider ?? "—"}
                </span>
              </div>
              <div>
                <span className="text-slate-400">TTS Provider:</span>{" "}
                <span className="font-mono text-slate-200">
                  {voiceStatus?.tts_provider ?? "f5_tts"}
                </span>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <div className="flex items-center justify-between text-slate-400">
              <span>Stage-by-Stage Latency &amp; Percentiles</span>
              <span className="font-mono text-[11px] text-slate-400">
                Turns: {diagnostics?.latency_summary?.total_turns ?? 0} &bull; Fail:{" "}
                {((diagnostics?.latency_summary?.failure_rate ?? 0) * 100).toFixed(0)}%
              </span>
            </div>
            <div className="mt-2 flex flex-wrap gap-2 font-mono text-[11px] text-slate-300">
              {Object.entries(diagnostics?.stage_latencies ?? {}).length > 0 ? (
                Object.entries(diagnostics?.stage_latencies ?? {}).map(([k, v]) => (
                  <span
                    key={k}
                    className="rounded border border-slate-800 bg-slate-950/70 px-2 py-0.5"
                  >
                    {k}={Number(v).toFixed(1)}ms
                  </span>
                ))
              ) : (
                <span className="text-slate-500">Speak a command to populate per-stage timings.</span>
              )}
            </div>
            {diagnostics?.latency_summary?.percentiles?.turn_total_ms && (
              <div className="mt-2 font-mono text-[11px] text-cyan-200">
                Turn P50: {diagnostics.latency_summary.percentiles.turn_total_ms.p50 ?? "—"} ms &bull;
                P90: {diagnostics.latency_summary.percentiles.turn_total_ms.p90 ?? "—"} ms &bull;
                P95: {diagnostics.latency_summary.percentiles.turn_total_ms.p95 ?? "—"} ms
              </div>
            )}
          </div>
        </div>

        {calibrationResult && (
          <div className="mt-3 rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-emerald-200">
                Calibration Complete ({calibrationResult.signal_quality ?? calibrationResult.status})
              </span>
              <span className="font-mono text-[11px] text-slate-300">
                Ambient: {calibrationResult.ambient_rms?.toFixed(1) ?? "0"} &bull; Speech:{" "}
                {calibrationResult.speech_rms?.toFixed(1) ?? "0"} RMS &bull; SNR:{" "}
                {calibrationResult.estimated_snr_db?.toFixed(1) ?? "0"} dB &bull; VAD Gate:{" "}
                {calibrationResult.recommended_threshold?.toFixed(0) ?? "0"}
              </span>
            </div>
          </div>
        )}

        {micTestResult && (
          <div className="mt-3 rounded-xl border border-cyan-500/30 bg-cyan-950/25 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-cyan-200">
                Microphone Test Result ({micTestResult.status})
              </span>
              <span className="font-mono text-[11px] text-slate-300">
                Model: {micTestResult.stt_model || micTestResult.provider || "none"}
                {micTestResult.escalated ? " [escalated]" : ""} &bull; STT{" "}
                {micTestResult.duration_ms.toFixed(0)} ms
                {micTestResult.processing_ms != null
                  ? ` / Total ${micTestResult.processing_ms.toFixed(0)} ms`
                  : ""}
              </span>
            </div>
            {micTestResult.expected_text && (
              <div className="mt-1.5 text-slate-300">
                Intended: &ldquo;{micTestResult.expected_text}&rdquo;
                {micTestResult.wer != null && (
                  <span className="ml-2 font-mono text-[11px] text-emerald-300">
                    (Accuracy: {Math.max(0, Math.round((1 - micTestResult.wer) * 100))}%, WER{" "}
                    {(micTestResult.wer * 100).toFixed(1)}%
                    {micTestResult.cer != null
                      ? `, CER ${(micTestResult.cer * 100).toFixed(1)}%`
                      : ""}
                    )
                  </span>
                )}
              </div>
            )}
            <div className="mt-1 text-slate-100">
              {micTestResult.transcript ? (
                <span>Recognized: &ldquo;{micTestResult.transcript}&rdquo;</span>
              ) : (
                <span className="text-amber-200">
                  {micTestResult.gate_reason
                    ? `Rejected by transcript gate (${micTestResult.gate_reason}). Raw: "${micTestResult.raw_transcript ?? ""}"`
                    : (micTestResult.error ?? "No clear speech was detected during the test window.")}
                </span>
              )}
            </div>
            <div className="mt-2 grid grid-cols-1 gap-x-4 gap-y-1 border-t border-cyan-900/40 pt-2 font-mono text-[11px] text-slate-300 sm:grid-cols-2 lg:grid-cols-3">
              <div>
                <span className="text-slate-400">Language:</span>{" "}
                {micTestResult.detected_language ?? "—"} &bull;{" "}
                <span className="text-slate-400">Reliability:</span>{" "}
                {micTestResult.reliability ?? "—"}
              </div>
              <div>
                <span className="text-slate-400">Intent:</span>{" "}
                {micTestResult.detected_intent ?? "—"} &bull;{" "}
                <span className="text-slate-400">Action:</span>{" "}
                {micTestResult.planned_action ?? "chat"}
              </div>
              <div>
                <span className="text-slate-400">Execution Safety:</span>{" "}
                <span
                  className={
                    micTestResult.safe_to_execute
                      ? "text-emerald-300"
                      : "text-amber-300"
                  }
                >
                  {micTestResult.safe_to_execute
                    ? "Safe (preview only)"
                    : micTestResult.confirmation_required
                      ? "Requires confirmation"
                      : (micTestResult.uncertainty_reason ?? "Blocked / clarify")}
                </span>
              </div>
              <div className="sm:col-span-2 lg:col-span-2">
                <span className="text-slate-400">Target &amp; Params:</span>{" "}
                {micTestResult.identified_target ?? "—"} (
                {JSON.stringify(micTestResult.parameters ?? {})})
              </div>
              <div>
                <span className="text-slate-400">Audio / VAD:</span>{" "}
                Peak {micTestResult.peak_rms.toFixed(0)} / SNR{" "}
                {micTestResult.estimated_snr_db != null
                  ? `${micTestResult.estimated_snr_db} dB`
                  : "n/a"}{" "}
                &bull; Clip {(micTestResult.clipping_percent ?? 0).toFixed(2)}% &bull; VAD{" "}
                {micTestResult.vad_start_ms != null && micTestResult.vad_end_ms != null
                  ? `${micTestResult.vad_start_ms.toFixed(0)}–${micTestResult.vad_end_ms.toFixed(0)} ms`
                  : "n/a"}
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
