import { FormEvent, useEffect, useRef, useState } from "react";
import {
  BrainCircuit,
  Database,
  Loader2,
  Mic,
  MicOff,
  Radio,
  Send,
  ShieldAlert,
  Square,
  Trash2,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
} from "lucide-react";
import { TitleBar } from "./components/layout/TitleBar";
import { Sidebar } from "./components/layout/Sidebar";
import { JarvisAvatar } from "./components/avatar/JarvisAvatar";
import { Avatar3D } from "./components/avatar3d/Avatar3D";
import type { VisemeFrame } from "./components/avatar3d/avatarConfig";
import { ConversationsPage } from "./pages/ConversationsPage";
import { AutomationPage } from "./pages/AutomationPage";
import { FileManagerPage } from "./pages/FileManagerPage";
import { MemoryPage } from "./pages/MemoryPage";
import { ProductivityPage } from "./pages/ProductivityPage";
import { SettingsPage } from "./pages/SettingsPage";
import { SystemMonitorPage } from "./pages/SystemMonitorPage";
import { VisionPage } from "./pages/VisionPage";
import {
  clearActiveConversation,
  createConversation,
  fetchActiveConversation,
  fetchHealth,
  fetchPublicSettings,
  fetchVoiceStatus,
  interruptSpeech,
  sendAssistantMessage,
  speakSample,
  startVoice,
  stopAssistantTurn,
  stopVoice,
  triggerStartupGreeting,
  triggerVoiceListen,
} from "./services/api";
import { JarvisWebSocket, type WsStatus } from "./services/websocket";
import type {
  AssistantState,
  ChatMessage,
  ConversationSummary,
  HealthResponse,
  NavPageId,
  PublicSettings,
  VoiceStatus,
  WsEvent,
} from "./types/jarvis";

const PHASE_MAP: Record<
  Exclude<
    NavPageId,
    | "home"
    | "conversations"
    | "memory"
    | "automation"
    | "files"
    | "vision"
    | "productivity"
    | "monitor"
    | "settings"
  >,
  { phase: string; summary: string }
> = {
  about: {
    phase: "Phase 1 & 12",
    summary: "JARVIS AI 3.0 system architecture, version info, and diagnostics.",
  },
};

// Module-level session guard + persisted app launch ID so reload/reconnect/restart never double-greets
let startupIntroTriggeredThisSession = false;

function getSessionLaunchId(): string {
  const desktopId = window.jarvisDesktop?.appLaunchId?.trim();
  if (desktopId) return desktopId;
  try {
    const key = "jarvis_app_launch_id";
    let existing = window.sessionStorage.getItem(key);
    if (!existing) {
      existing = `web-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
      window.sessionStorage.setItem(key, existing);
    }
    return existing;
  } catch {
    return "";
  }
}

export function App() {
  const [activePage, setActivePage] = useState<NavPageId>("home");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [settings, setSettings] = useState<PublicSettings | null>(null);
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus | null>(null);
  const [wsStatus, setWsStatus] = useState<WsStatus>("connecting");
  const [assistantState, setAssistantState] = useState<AssistantState>("offline");
  const [conversationId, setConversationId] = useState<string>("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [avatarMode, setAvatarMode] = useState<"3d" | "2d">("3d");
  const [avatarFullscreen, setAvatarFullscreen] = useState(false);
  const [productivityRevision, setProductivityRevision] = useState(0);
  const [autoSpeak, setAutoSpeak] = useState(true);
  const [thinkingHint, setThinkingHint] = useState(false);
  const [avatarReady, setAvatarReady] = useState(false);
  const [avatarReadyFallback, setAvatarReadyFallback] = useState(false);
  const [startupGreetingId, setStartupGreetingId] = useState(0);
  const [startupSpeechAwaitingAudio, setStartupSpeechAwaitingAudio] = useState(false);
  const [startupSpeechActive, setStartupSpeechActive] = useState(false);
  const [activeSpeechId, setActiveSpeechId] = useState<string | null>(null);
  const [conversationContext, setConversationContext] = useState<{
    userText: string;
    assistantText: string;
  }>({ userText: "", assistantText: "" });
  const [visemeBurst, setVisemeBurst] = useState<{
    id: number;
    frames: VisemeFrame[];
  } | null>(null);
  const [visemeChunk, setVisemeChunk] = useState<{
    id: number;
    speechId: string;
    durationMs: number;
    audioLatencyMs: number;
    frames: VisemeFrame[];
  } | null>(null);
  const [visionOpStatus, setVisionOpStatus] = useState<{
    active: boolean;
    tool: string;
    label: string;
    sourceTitle: string;
  } | null>(null);
  const [visionPermissionPrompt, setVisionPermissionPrompt] = useState<{
    toolName: string;
    command: string;
    reason: string;
  } | null>(null);
  const [voiceVisionBanner, setVoiceVisionBanner] = useState<{
    recognizedText: string;
    spokenText: string;
    sourceTitle: string;
    toolName: string | null;
  } | null>(null);
  const visemeSeqRef = useRef(0);

  const wsRef = useRef<JarvisWebSocket | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const seenNotifIdsRef = useRef<Set<string>>(new Set());
  const wasWsDisconnectedRef = useRef(false);
  const loadingStateRef = useRef(false);

  async function loadBackendState() {
    if (loadingStateRef.current) return;
    loadingStateRef.current = true;
    try {
      const [healthData, convData, settingsData, voiceData] = await Promise.all([
        fetchHealth(),
        fetchActiveConversation(),
        fetchPublicSettings(),
        fetchVoiceStatus(),
      ]);
      setHealth(healthData);
      setSettings(settingsData);
      setVoiceStatus(voiceData);
      setAssistantState(healthData.state);
      setConversationId(convData.conversation.id);
      setMessages(convData.messages);
      setError(null);
    } catch (err) {
      setHealth(null);
      setVoiceStatus(null);
      setAssistantState("offline");
      setError(err instanceof Error ? err.message : "Backend offline");
    } finally {
      loadingStateRef.current = false;
    }
  }

  useEffect(() => {
    void loadBackendState();

    const client = new JarvisWebSocket(
      (event: WsEvent) => {
        if (event.type === "connection.ready" || event.type === "state.changed") {
          const nextState = event.payload.state as AssistantState | undefined;
          if (nextState) {
            setAssistantState(nextState);
            if (nextState === "idle" || nextState === "speaking" || nextState === "interrupted") {
              setThinkingHint(false);
            }
          }
        } else if (event.type === "chat.message") {
          const msg = event.payload.message as ChatMessage | undefined;
          if (!msg) return;
          setMessages((prev) => (prev.some((m) => m.id === msg.id) ? prev : [...prev, msg]));
          if (msg.role === "user") {
            setConversationContext({ userText: msg.content, assistantText: "" });
          } else if (msg.role === "assistant") {
            setConversationContext((prev) => ({ ...prev, assistantText: msg.content }));
          }
        } else if (event.type === "conversation.cleared") {
          setMessages([]);
        } else if (event.type === "voice.status") {
          setVoiceStatus(event.payload as unknown as VoiceStatus);
        } else if (event.type === "language.updated") {
          const detected = event.payload.detected_language as string | undefined;
          const responseLang = event.payload.response_language as string | undefined;
          const pref = event.payload.language_preference as PublicSettings["language_preference"];
          const codeSwitched = event.payload.is_code_switched as boolean | undefined;
          setSettings((prev) =>
            prev
              ? {
                  ...prev,
                  ...(pref ? { language_preference: pref } : {}),
                  ...(detected ? { detected_input_language: detected } : {}),
                  ...(responseLang ? { current_response_language: responseLang } : {}),
                  ...(codeSwitched !== undefined ? { is_code_switched: codeSwitched } : {}),
                }
              : prev
          );
        } else if (event.type === "voice.error") {
          const msg = event.payload.message as string | undefined;
          if (msg) setError(msg);
        } else if (event.type === "voice.tts_started") {
          const sid = event.payload.speech_id as string | undefined;
          const kind = event.payload.kind as string | undefined;
          if (sid) setActiveSpeechId(sid);
          if (kind === "startup_greeting") {
            setStartupSpeechAwaitingAudio(false);
            setStartupSpeechActive(true);
          }
        } else if (event.type === "voice.tts_chunk") {
          const frames = event.payload.frames as VisemeFrame[] | undefined;
          const sid = (event.payload.speech_id as string | undefined) ?? "";
          const durationMs = Number(event.payload.duration_ms ?? 500);
          const audioLatencyMs = Number(event.payload.audio_latency_ms ?? 65);
          if (frames && frames.length > 0) {
            visemeSeqRef.current += 1;
            setVisemeChunk({
              id: visemeSeqRef.current,
              speechId: sid,
              durationMs,
              audioLatencyMs,
              frames,
            });
          }
        } else if (event.type === "voice.tts_word") {
          const frames = event.payload.visemes as VisemeFrame[] | undefined;
          if (frames && frames.length > 0) {
            visemeSeqRef.current += 1;
            setVisemeBurst({ id: visemeSeqRef.current, frames });
          }
        } else if (
          event.type === "voice.tts_finished" ||
          event.type === "voice.interrupted"
        ) {
          setVisemeChunk(null);
          setVisemeBurst(null);
          setActiveSpeechId(null);
          setStartupSpeechAwaitingAudio(false);
          setStartupSpeechActive(false);
          if (event.type === "voice.interrupted") {
            setVisionOpStatus(null);
          }
        } else if (event.type === "vision.operation_status") {
          const active = Boolean(event.payload.active);
          const tool = String(event.payload.tool ?? "");
          const label = String(event.payload.label ?? "");
          const sourceTitle = String(event.payload.source_title ?? "");
          if (active) {
            setVisionOpStatus({ active, tool, label, sourceTitle });
          } else {
            setVisionOpStatus(null);
          }
        } else if (event.type === "vision.permission_required") {
          setVisionPermissionPrompt({
            toolName: String(event.payload.tool_name ?? "vision"),
            command: String(event.payload.command ?? ""),
            reason: String(event.payload.reason ?? "Permission required."),
          });
        } else if (event.type === "voice.vision_transcript") {
          setVoiceVisionBanner({
            recognizedText: String(event.payload.recognized_text ?? ""),
            spokenText: String(event.payload.spoken_text ?? ""),
            sourceTitle: String(event.payload.source_title ?? ""),
            toolName: (event.payload.tool_name as string | null) ?? null,
          });
        } else if (event.type.startsWith("productivity.")) {
          setProductivityRevision((v) => v + 1);
          if (event.type === "productivity.notification") {
            const notif = event.payload.notification as
              | { id?: string; title?: string; body?: string; desktop_toast?: boolean }
              | undefined;
            if (
              notif?.id &&
              notif.desktop_toast !== false &&
              !seenNotifIdsRef.current.has(notif.id)
            ) {
              if (seenNotifIdsRef.current.size > 250) {
                seenNotifIdsRef.current.clear();
              }
              seenNotifIdsRef.current.add(notif.id);
              const showPromise = window.jarvisDesktop?.showNotification?.(
                String(notif.title || "JARVIS"),
                String(notif.body || "")
              );
              if (showPromise) {
                void showPromise.catch(() => {
                  // Ignore desktop toast permission/runtime errors gracefully
                });
              }
            }
          }
        }
      },
      (status) => {
        setWsStatus(status);
        if (status === "connected") {
          if (wasWsDisconnectedRef.current) {
            wasWsDisconnectedRef.current = false;
            void loadBackendState();
          }
        } else if (status === "disconnected") {
          wasWsDisconnectedRef.current = true;
          setAssistantState("offline");
        }
      }
    );

    wsRef.current = client;
    client.connect();

    const unsubDesktop = window.jarvisDesktop?.onBackendStatus((status) => {
      if (status.status === "connected") {
        void loadBackendState();
      } else if (status.status === "error" || status.status === "stopped") {
        setAssistantState("offline");
        setError(status.message);
      }
    });

    return () => {
      client.disconnect();
      unsubDesktop?.();
    };
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function handleSend(e: FormEvent) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || sending) return;
    setSending(true);
    setError(null);
    setInput("");
    setThinkingHint(/\b(why|how|explain|analyze|compare|design|summarize)\b/i.test(trimmed));
    const shouldStreamSpeak = Boolean(autoSpeak && voiceStatus?.tts_ready && !voiceStatus?.active);
    try {
      const res = await sendAssistantMessage(
        trimmed,
        conversationId || undefined,
        shouldStreamSpeak
      );
      if (
        shouldStreamSpeak &&
        !res.speech_id &&
        (res.spoken_text || res.assistant_message?.content)
      ) {
        const spokenText = (res.spoken_text || res.assistant_message.content).trim();
        if (spokenText) {
          void speakSample(spokenText, "response").catch(() => {
            // Keep UI smooth if TTS endpoint declines or is busy
          });
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to send command");
      setInput(trimmed);
    } finally {
      setThinkingHint(false);
      setSending(false);
    }
  }

  async function handleConfirmAndRun(content: string) {
    if (!content.trim() || sending) return;
    setSending(true);
    setError(null);
    const shouldStreamSpeak = Boolean(autoSpeak && voiceStatus?.tts_ready && !voiceStatus?.active);
    try {
      const res = await sendAssistantMessage(
        content,
        conversationId || undefined,
        shouldStreamSpeak,
        true
      );
      if (shouldStreamSpeak && !res.speech_id && (res.spoken_text || res.assistant_message?.content)) {
        const spokenText = (res.spoken_text || res.assistant_message.content).trim();
        if (spokenText) {
          void speakSample(spokenText, "response").catch(() => {});
        }
      }
      setVisionPermissionPrompt(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run confirmed command");
    } finally {
      setSending(false);
    }
  }

  async function handleClear() {
    try {
      await clearActiveConversation();
      setMessages([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear conversation");
    }
  }

  async function handleStop() {
    try {
      await interruptSpeech();
      await stopAssistantTurn();
    } catch {
      // Ignore if backend unavailable
    }
  }

  async function handleToggleVoice() {
    setError(null);
    try {
      const next = voiceStatus?.active ? await stopVoice() : await startVoice(false);
      setVoiceStatus(next);
      if (next.microphone_error) {
        setError(next.microphone_error);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to toggle voice listener");
    }
  }

  async function handleListenNow() {
    setError(null);
    try {
      const next = await triggerVoiceListen();
      setVoiceStatus(next);
      if (next.microphone_error) {
        setError(next.microphone_error);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start listening");
    }
  }

  function handleContinueConversation(conv: ConversationSummary, convMessages: ChatMessage[]) {
    setConversationId(conv.id);
    setMessages(convMessages);
    setActivePage("home");
  }

  async function handleNewChatOnHome() {
    try {
      const res = await createConversation("New Conversation");
      setConversationId(res.conversation.id);
      setMessages([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start new conversation");
    }
  }

  const backendHttpReady = Boolean(health?.services.backend);
  const backendConnected = backendHttpReady && wsStatus === "connected";
  const effectiveAvatarReady = avatarMode === "2d" || avatarReady || avatarReadyFallback;
  const providerStillLoading =
    backendHttpReady && (!voiceStatus || voiceStatus.tts_provider_status === "loading");

  // Poll briefly while backend is starting up so startup greeting runs within <5s
  useEffect(() => {
    if (backendHttpReady) return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      if (!cancelled) {
        void loadBackendState();
      }
    }, 250);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [backendHttpReady]);

  // Give 3D WebGL avatar 2.2s to mount for synchronized hand gesture & lip-sync before fallback
  useEffect(() => {
    if (!backendHttpReady || avatarReady || avatarMode === "2d") return;
    const fallbackTimer = window.setTimeout(() => {
      setAvatarReadyFallback(true);
    }, 2200);
    return () => window.clearTimeout(fallbackTimer);
  }, [avatarMode, avatarReady, backendHttpReady]);

  // Poll voice status while primary F5-TTS worker finishes CUDA warmup so missed WS pushes never stall intro
  useEffect(() => {
    if (!providerStillLoading) return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      void fetchVoiceStatus()
        .then((next) => {
          if (!cancelled) setVoiceStatus(next);
        })
        .catch(() => {
          // Next poll or WS event will retry
        });
    }, 450);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [providerStillLoading]);

  useEffect(() => {
    if (
      startupIntroTriggeredThisSession ||
      !backendHttpReady ||
      !effectiveAvatarReady ||
      (assistantState !== "idle" && assistantState !== "offline") ||
      settings?.auto_startup_greeting === false ||
      !voiceStatus ||
      !voiceStatus.tts_ready ||
      (voiceStatus.tts_provider_status === "loading" && !voiceStatus.audio_output_ready) ||
      voiceStatus.active ||
      sending
    ) {
      return;
    }

    startupIntroTriggeredThisSession = true;
    const wantAudio = Boolean(autoSpeak && voiceStatus.tts_ready);
    setStartupSpeechAwaitingAudio(wantAudio);
    if (wantAudio) {
      const sessionId = getSessionLaunchId();
      void triggerStartupGreeting(undefined, {
        frontend_ready: true,
        avatar_ready: avatarReady || avatarMode === "2d",
        session_id: sessionId || undefined,
        auto_listen_after: true,
      })
        .then((res) => {
          setVoiceStatus(res.status);
          if (res.waiting_for_provider) {
            startupIntroTriggeredThisSession = false;
            setStartupSpeechAwaitingAudio(false);
            return;
          }
          if (res.started) {
            setStartupGreetingId((id) => id + 1);
            return;
          }
          if (!res.already_triggered) {
            startupIntroTriggeredThisSession = false;
          }
          setStartupSpeechAwaitingAudio(false);
        })
        .catch(() => {
          // Allow clean retry on transient failure instead of silently stalling startup greeting
          startupIntroTriggeredThisSession = false;
          setStartupSpeechAwaitingAudio(false);
        });
    }
  }, [
    assistantState,
    autoSpeak,
    avatarMode,
    avatarReady,
    backendHttpReady,
    effectiveAvatarReady,
    sending,
    settings?.auto_startup_greeting,
    voiceStatus,
  ]);
  const voiceModeLabel =
    voiceStatus?.voice_mode === "continuous"
      ? "Continuous"
      : voiceStatus?.voice_mode === "wake_word"
        ? `Wake-Word ("${voiceStatus.wake_word}")`
        : "Off";

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#040812] text-slate-100">
      <TitleBar
        backendConnected={backendConnected}
        onRestartBackend={() => void window.jarvisDesktop?.restartBackend()}
      />

      <div className="flex flex-1 overflow-hidden">
        <Sidebar activePage={activePage} onSelectPage={setActivePage} />

        <main className="flex flex-1 flex-col overflow-hidden p-5">
          {/* Honest Live Service Status Bar */}
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-cyan-500/15 bg-[#0b1222]/90 px-4 py-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-4">
              <span className="flex items-center gap-1.5">
                {backendConnected ? (
                  <Wifi className="h-3.5 w-3.5 text-emerald-400" />
                ) : (
                  <WifiOff className="h-3.5 w-3.5 text-rose-400" />
                )}
                Backend: {backendConnected ? "Connected" : "Disconnected"}
              </span>
              <span className="flex items-center gap-1.5">
                <Database className="h-3.5 w-3.5 text-cyan-400" />
                SQLite: {health?.services.database ? "Ready" : "Offline"}
              </span>
              <span className="flex items-center gap-1.5">
                <BrainCircuit
                  className={`h-3.5 w-3.5 ${
                    health?.services.ai_connected ? "text-emerald-400" : "text-amber-400"
                  }`}
                />
                AI:{" "}
                {health?.services.ai_connected
                  ? `Connected (${health.services.active_model ?? "verified"})`
                  : health?.services.ai_configured
                    ? "Key Found (Unverified)"
                    : "Not Configured"}
              </span>
              <span className="flex items-center gap-1.5">
                {voiceStatus?.microphone_ready ? (
                  <Mic className="h-3.5 w-3.5 text-emerald-400" />
                ) : (
                  <MicOff className="h-3.5 w-3.5 text-slate-400" />
                )}
                Mic:{" "}
                {voiceStatus?.microphone_ready
                  ? voiceStatus.microphone_name
                    ? `Connected (${voiceStatus.microphone_name})`
                    : "Connected"
                  : voiceStatus?.microphone_error
                    ? "Disconnected"
                    : "Standby"}
              </span>
              <span className="flex items-center gap-1.5 text-slate-300">
                <Radio className="h-3.5 w-3.5 text-cyan-400" />
                Voice Mode: {voiceModeLabel}
              </span>
              {(voiceStatus?.is_speaking || assistantState === "speaking") && (
                <span className="rounded border border-cyan-400/40 bg-cyan-500/15 px-2 py-0.5 text-[11px] text-cyan-200">
                  Audio: Playing
                </span>
              )}
              {assistantState === "interrupted" && (
                <span className="rounded border border-amber-400/40 bg-amber-500/15 px-2 py-0.5 text-[11px] text-amber-200">
                  Speech Interrupted
                </span>
              )}
              {voiceStatus?.tts_output_device_name && (
                <span
                  className="max-w-[180px] truncate text-slate-400"
                  title={`Audio Out: ${voiceStatus.tts_output_device_name}`}
                >
                  Speaker: {voiceStatus.tts_output_device_name}
                </span>
              )}
            </div>

            <div className="font-mono text-[11px] text-slate-400">
              State: {assistantState.toUpperCase()}
            </div>
          </div>

          {error && (
            <div className="mb-4 rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
              {error}
            </div>
          )}

          {activePage === "home" ? (
            <div className="grid flex-1 grid-cols-1 gap-5 overflow-hidden lg:grid-cols-12">
              {/* Central Avatar Column */}
              <section
                className={
                  avatarFullscreen
                    ? "fixed inset-0 top-10 z-40 flex flex-col justify-between bg-[#040812] p-5"
                    : "flex flex-col items-center justify-between rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-4 lg:col-span-5"
                }
              >
                <div className="mb-2 flex w-full items-center justify-between">
                  <h2 className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-400">
                    Core Interface ({avatarMode.toUpperCase()})
                  </h2>
                  <div className="flex items-center gap-2 text-[11px] text-slate-400">
                    {avatarMode === "2d" && (
                      <button
                        type="button"
                        onClick={() => setAvatarMode("3d")}
                        className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-cyan-200 hover:bg-cyan-500/20"
                      >
                        Switch to 3D
                      </button>
                    )}
                    <span>
                      Voice:{" "}
                      {voiceStatus?.tts_provider_status === "loading"
                        ? "Initializing JARVIS_SHAAN (CUDA)..."
                        : voiceStatus?.tts_provider_status === "fallback_active"
                          ? "Fallback (SAPI5)"
                          : voiceStatus?.tts_ready
                            ? voiceStatus.tts_voice_profile || "Ready"
                            : "Unavailable"}
                    </span>
                  </div>
                </div>

                <div className="flex w-full flex-1 items-center justify-center overflow-hidden">
                  {avatarMode === "3d" ? (
                    <Avatar3D
                      state={assistantState}
                      visemeBurst={visemeBurst}
                      visemeChunk={visemeChunk}
                      activeSpeechId={activeSpeechId}
                      thinkingHint={thinkingHint}
                      startupGreetingId={startupGreetingId}
                      startupSpeechAwaitingAudio={startupSpeechAwaitingAudio}
                      startupSpeechActive={startupSpeechActive}
                      conversationContext={conversationContext}
                      isFullscreen={avatarFullscreen}
                      onToggleFullscreen={() => setAvatarFullscreen((v) => !v)}
                      onAvatarReady={() => setAvatarReady(true)}
                      onSwitchTo2D={() => {
                        setAvatarFullscreen(false);
                        setAvatarMode("2d");
                      }}
                    />
                  ) : (
                    <JarvisAvatar state={assistantState} isGreeting={startupSpeechActive} />
                  )}
                </div>

                <div className="flex w-full flex-wrap items-center justify-center gap-2.5 pt-3">
                  <button
                    type="button"
                    disabled={!backendConnected}
                    onClick={() => void handleToggleVoice()}
                    className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition disabled:opacity-40 ${
                      voiceStatus?.active
                        ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                        : "border-cyan-500/35 bg-cyan-500/10 text-cyan-200 hover:bg-cyan-500/20"
                    }`}
                  >
                    {voiceStatus?.active ? (
                      <>
                        <Mic className="h-3.5 w-3.5" />
                        Voice On
                      </>
                    ) : (
                      <>
                        <MicOff className="h-3.5 w-3.5" />
                        Start Voice
                      </>
                    )}
                  </button>

                  <button
                    type="button"
                    disabled={!backendConnected}
                    onClick={() => void handleListenNow()}
                    className="flex items-center gap-1.5 rounded-lg border border-sky-500/35 bg-sky-500/10 px-3 py-2 text-xs font-medium text-sky-200 hover:bg-sky-500/20 disabled:opacity-40"
                  >
                    <Radio className="h-3.5 w-3.5" />
                    Listen Now
                  </button>

                  <button
                    type="button"
                    disabled={!backendConnected}
                    onClick={() => void handleStop()}
                    className="flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-2 text-xs font-medium text-rose-200 hover:bg-rose-500/20 disabled:opacity-40"
                  >
                    <Square className="h-3.5 w-3.5" />
                    Stop Speaking
                  </button>

                  <button
                    type="button"
                    onClick={() => setAutoSpeak((v) => !v)}
                    className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition ${
                      autoSpeak
                        ? "border-cyan-500/35 bg-cyan-500/10 text-cyan-200 hover:bg-cyan-500/20"
                        : "border-slate-700 bg-slate-900/70 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {autoSpeak ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
                    {autoSpeak ? "Speak On" : "Speak Muted"}
                  </button>
                </div>
              </section>

              {/* Conversation Panel */}
              <section className="flex flex-col overflow-hidden rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-7">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-400">
                    Live Conversation
                  </h2>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void handleNewChatOnHome()}
                      className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 text-xs text-cyan-200 hover:bg-cyan-500/20"
                    >
                      New Session
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleClear()}
                      className="flex items-center gap-1 rounded-md px-2 py-1 text-xs text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      Clear
                    </button>
                  </div>
                </div>

                <div className="mb-4 flex-1 space-y-3 overflow-y-auto pr-1">
                  {(visionOpStatus || visionPermissionPrompt || voiceVisionBanner) && (
                    <div
                      data-testid="voice-vision-status-panel"
                      className="space-y-2 rounded-xl border border-cyan-500/25 bg-slate-950/75 p-3 text-xs"
                    >
                      {visionOpStatus && (
                        <div className="flex flex-wrap items-center justify-between gap-2 text-cyan-200">
                          <span className="flex items-center gap-1.5 font-medium">
                            <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-300" />
                            {visionOpStatus.label}
                          </span>
                          {visionOpStatus.sourceTitle && (
                            <span className="text-[11px] text-slate-400">
                              Source: {visionOpStatus.sourceTitle}
                            </span>
                          )}
                        </div>
                      )}
                      {voiceVisionBanner && (
                        <div className="space-y-1 text-[11px] text-slate-300">
                          {voiceVisionBanner.recognizedText && (
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[10px] font-medium text-cyan-300">
                                Recognized
                              </span>
                              <span>&ldquo;{voiceVisionBanner.recognizedText}&rdquo;</span>
                              {voiceVisionBanner.sourceTitle && (
                                <span className="text-slate-400">
                                  • Source: {voiceVisionBanner.sourceTitle}
                                </span>
                              )}
                            </div>
                          )}
                          {voiceVisionBanner.spokenText && (
                            <p className="text-slate-400">
                              <span className="font-medium text-indigo-300">Spoken Summary:</span>{" "}
                              {voiceVisionBanner.spokenText}
                            </p>
                          )}
                        </div>
                      )}
                      {visionPermissionPrompt && (
                        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/35 bg-amber-950/30 px-3 py-2 text-amber-100">
                          <div className="flex items-start gap-2">
                            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
                            <div>
                              <p className="font-medium">
                                Confirmation needed for{" "}
                                {visionPermissionPrompt.toolName.replaceAll("_", " ")}
                              </p>
                              <p className="text-[11px] text-amber-200/80">
                                {visionPermissionPrompt.reason}
                              </p>
                            </div>
                          </div>
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              disabled={sending}
                              onClick={() => void handleConfirmAndRun(visionPermissionPrompt.command)}
                              className="rounded-md bg-amber-400 px-2.5 py-1 text-[11px] font-semibold text-slate-950 hover:bg-amber-300 disabled:opacity-45"
                            >
                              Allow Once &amp; Run
                            </button>
                            <button
                              type="button"
                              onClick={() => setVisionPermissionPrompt(null)}
                              className="rounded-md border border-slate-600 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
                            >
                              Dismiss
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                  {messages.length === 0 ? (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 text-xs leading-relaxed text-slate-400">
                      Click <strong className="text-cyan-300">Start Voice</strong> and say{" "}
                      <strong className="text-cyan-300">&ldquo;Jarvis&rdquo;</strong>, or type a
                      message below.
                    </div>
                  ) : (
                    messages.map((msg, idx) => {
                      const prevUserMsg =
                        msg.role === "assistant" && msg.action_status === "permission_denied"
                          ? [...messages.slice(0, idx)].reverse().find((m) => m.role === "user")
                          : undefined;
                      return (
                        <div
                          key={msg.id}
                          className={`rounded-xl px-4 py-3 text-sm ${
                            msg.role === "user"
                              ? "ml-10 border border-cyan-500/30 bg-cyan-950/35 text-cyan-50"
                              : "mr-10 border border-slate-800 bg-slate-900/80 text-slate-200"
                          }`}
                        >
                          <div className="mb-1 flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-400">
                            <span>
                              {msg.role} ({msg.input_mode})
                              {msg.action_status ? ` • ${msg.action_status}` : ""}
                            </span>
                            <span>{msg.created_at}</span>
                          </div>
                          <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>
                          {prevUserMsg && (
                            <div className="mt-2">
                              <button
                                type="button"
                                disabled={sending}
                                onClick={() => void handleConfirmAndRun(prevUserMsg.content)}
                                className="rounded-lg border border-amber-400/40 bg-amber-500/15 px-3 py-1 text-xs font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-45"
                              >
                                Allow Once &amp; Run
                              </button>
                            </div>
                          )}
                        </div>
                      );
                    })
                  )}
                  <div ref={chatEndRef} />
                </div>

                <form onSubmit={(e) => void handleSend(e)} className="flex gap-2">
                  <input
                    type="text"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    placeholder="Enter a command or message..."
                    className="flex-1 rounded-xl border border-slate-700/80 bg-[#060a14] px-4 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={sending || !input.trim() || !backendConnected}
                    className="flex items-center gap-2 rounded-xl bg-cyan-400 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-40"
                  >
                    <Send className="h-4 w-4" />
                    Send
                  </button>
                </form>
              </section>
            </div>
          ) : activePage === "conversations" ? (
            <ConversationsPage
              activeConversationId={conversationId}
              onContinueConversation={handleContinueConversation}
            />
          ) : activePage === "memory" ? (
            <MemoryPage />
          ) : activePage === "automation" ? (
            <AutomationPage />
          ) : activePage === "files" ? (
            <FileManagerPage />
          ) : activePage === "vision" ? (
            <VisionPage backendConnected={backendConnected} />
          ) : activePage === "productivity" ? (
            <ProductivityPage
              backendConnected={backendConnected}
              refreshSignal={productivityRevision}
            />
          ) : activePage === "monitor" ? (
            <SystemMonitorPage backendConnected={backendConnected} />
          ) : activePage === "settings" ? (
            <SettingsPage
              settings={settings}
              voiceStatus={voiceStatus}
              backendConnected={backendConnected}
              onRefresh={loadBackendState}
              onVoiceUpdated={setVoiceStatus}
            />
          ) : (
            <section className="flex flex-1 flex-col justify-between rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-6">
              <div>
                <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-medium text-cyan-300">
                  {PHASE_MAP[activePage].phase}
                </span>
                <h2 className="mt-3 text-xl font-semibold capitalize text-slate-100">
                  {activePage}
                </h2>
                <p className="mt-2 max-w-2xl text-sm text-slate-400">
                  {PHASE_MAP[activePage].summary}
                </p>

                {activePage === "about" && (
                  <div className="mt-6 max-w-2xl space-y-2 rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-xs text-slate-300">
                    <div>
                      <span className="text-slate-400">Application:</span>{" "}
                      {health?.app ?? "JARVIS AI 3.0"} (v{health?.version ?? "0.1.0"})
                    </div>
                    <div>
                      <span className="text-slate-400">Database Path:</span>{" "}
                      <span className="font-mono">{health?.database_path ?? "Unavailable"}</span>
                    </div>
                    <div>
                      <span className="text-slate-400">Architecture:</span> Electron + React + Vite
                      + FastAPI + SQLite
                    </div>
                  </div>
                )}
              </div>

              <p className="text-xs text-slate-500">
                Real backend capabilities for this page will be connected in{" "}
                {PHASE_MAP[activePage].phase}. No simulated data is displayed.
              </p>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
