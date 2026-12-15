import { Component, Suspense, useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { Canvas } from "@react-three/fiber";
import type { AssistantState } from "../../types/jarvis";
import { JarvisAvatar } from "../avatar/JarvisAvatar";
import { AvatarCamera } from "./AvatarCamera";
import { AvatarControls } from "./AvatarControls";
import { AvatarModel } from "./AvatarModel";
import {
  CAMERA_PRESETS,
  DEFAULT_AVATAR_MODEL_URL,
  isWebGLAvailable,
  type AvatarAnimationSettings,
  type AvatarDebugMetrics,
  type AvatarGesture,
  type AvatarModelInfo,
  type CameraPreset,
  type VisemeFrame,
} from "./avatarConfig";

interface ErrorBoundaryState {
  hasError: boolean;
}

class AvatarErrorBoundary extends Component<
  { fallback: ReactNode; children: ReactNode },
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback;
    }
    return this.props.children;
  }
}

interface Avatar3DProps {
  state: AssistantState;
  visemeBurst: { id: number; frames: VisemeFrame[] } | null;
  visemeChunk?: {
    id: number;
    speechId: string;
    durationMs: number;
    audioLatencyMs: number;
    frames: VisemeFrame[];
  } | null;
  activeSpeechId?: string | null;
  thinkingHint?: boolean;
  startupGreetingId?: number;
  startupSpeechAwaitingAudio?: boolean;
  startupSpeechActive?: boolean;
  conversationContext?: { userText: string; assistantText: string };
  externalPreviewRequest?: { id: number; gesture: AvatarGesture; durationSeconds?: number } | null;
  modelUrl?: string;
  isFullscreen?: boolean;
  onToggleFullscreen?: () => void;
  onAvatarReady?: () => void;
  onSwitchTo2D: () => void;
}

export function Avatar3D({
  state,
  visemeBurst,
  visemeChunk = null,
  activeSpeechId = null,
  thinkingHint = false,
  startupGreetingId,
  startupSpeechAwaitingAudio = false,
  startupSpeechActive = false,
  conversationContext,
  externalPreviewRequest,
  modelUrl = DEFAULT_AVATAR_MODEL_URL,
  isFullscreen = false,
  onToggleFullscreen,
  onAvatarReady,
  onSwitchTo2D,
}: Avatar3DProps) {
  const webglSupported = useMemo(() => isWebGLAvailable(), []);
  const [preset, setPreset] = useState<CameraPreset>("front");
  const [resetCounter, setResetCounter] = useState(0);
  const [azimuthDelta, setAzimuthDelta] = useState(0);
  const [scale, setScale] = useState(0.86);
  const [animationSettings, setAnimationSettings] = useState<AvatarAnimationSettings>({
    idleEnabled: true,
    gesturesEnabled: true,
    expressionsEnabled: true,
    intensity: 1.0,
    debugHudVisible: false,
  });
  const [previewRequest, setPreviewRequest] = useState<{
    id: number;
    gesture: AvatarGesture;
    durationSeconds?: number;
  } | null>(null);
  const [debugMetrics, setDebugMetrics] = useState<AvatarDebugMetrics | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [activeViseme, setActiveViseme] = useState("sil");
  const [activeGesture, setActiveGesture] = useState<AvatarGesture>("none");
  const [modelInfo, setModelInfo] = useState<AvatarModelInfo | null>(null);

  const effectivePreview = externalPreviewRequest ?? previewRequest;
  const triggerPreview = useCallback((gesture: AvatarGesture) => {
    setPreviewRequest((prev) => ({ id: (prev?.id ?? 0) + 1, gesture, durationSeconds: 2.6 }));
  }, []);

  const handleAzimuthApplied = useCallback(() => setAzimuthDelta(0), []);

  const handleReset = useCallback(() => {
    setPreset("front");
    setResetCounter((c) => c + 1);
  }, []);

  useEffect(() => {
    if (!webglSupported) {
      onAvatarReady?.();
    }
  }, [webglSupported, onAvatarReady]);

  if (!webglSupported) {
    return (
      <div className="flex h-full w-full flex-col items-center justify-center gap-2">
        <JarvisAvatar state={state} />
        <p className="text-[11px] text-amber-300">
          WebGL unavailable on this GPU; displaying 2D core fallback.
        </p>
      </div>
    );
  }

  const fallbackView = (
    <div className="flex h-full w-full flex-col items-center justify-center gap-2">
      <JarvisAvatar state={state} />
      <p className="text-[11px] text-amber-300">3D avatar fallback active.</p>
    </div>
  );

  return (
    <div
      className="relative h-full w-full min-h-[320px] select-none overflow-hidden rounded-xl border border-cyan-500/20 bg-gradient-to-b from-[#071124] via-[#050b18] to-[#040711]"
      onWheel={(e) => e.stopPropagation()}
    >
      <AvatarErrorBoundary fallback={fallbackView}>
        <Canvas
          shadows
          dpr={[1, 2]}
          camera={{
            position: CAMERA_PRESETS.front.position,
            fov: 38,
            near: 0.1,
            far: 40,
          }}
          gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
        >
          <hemisphereLight args={["#dbeafe", "#0f172a", 0.55]} />
          <ambientLight intensity={0.45} color="#e2e8f0" />
          <directionalLight
            position={[2.4, 3.6, 3.2]}
            intensity={1.75}
            color="#fff7ed"
            castShadow
            shadow-mapSize={[1024, 1024]}
            shadow-bias={-0.0005}
            shadow-normalBias={0.03}
          />
          <pointLight position={[-2.2, 2.0, 2.2]} intensity={1.15} color="#cbd5e1" />
          <pointLight position={[0.4, 2.4, -2.5]} intensity={1.35} color="#38bdf8" />

          <Suspense fallback={null}>
            <AvatarModel
              modelUrl={modelUrl}
              state={state}
              scale={scale}
              animationIntensity={animationSettings.intensity}
              animationSettings={animationSettings}
              thinkingHint={thinkingHint}
              startupGreetingId={startupGreetingId}
              startupSpeechAwaitingAudio={startupSpeechAwaitingAudio}
              startupSpeechActive={startupSpeechActive}
              activeSpeechId={activeSpeechId}
              conversationContext={conversationContext}
              previewRequest={effectivePreview}
              resetCounter={resetCounter}
              visemeBurst={visemeBurst}
              visemeChunk={visemeChunk}
              onModelLoaded={(info) => {
                setModelInfo(info);
                onAvatarReady?.();
              }}
              onVisemeSample={setActiveViseme}
              onGestureChange={setActiveGesture}
              onDebugMetrics={setDebugMetrics}
            />
          </Suspense>

          <AvatarCamera
            preset={preset}
            resetCounter={resetCounter}
            azimuthDelta={azimuthDelta}
            onAzimuthApplied={handleAzimuthApplied}
          />
        </Canvas>
      </AvatarErrorBoundary>

      <AvatarControls
        state={state}
        activeViseme={activeViseme}
        activeGesture={activeGesture}
        preset={preset}
        scale={scale}
        animationIntensity={animationSettings.intensity}
        animationSettings={animationSettings}
        debugMetrics={debugMetrics}
        isFullscreen={isFullscreen}
        showSettings={showSettings}
        onSelectPreset={(p) => {
          setPreset(p);
          setResetCounter((c) => c + 1);
        }}
        onResetCamera={handleReset}
        onRotate={(delta) => setAzimuthDelta(delta)}
        onScaleChange={setScale}
        onIntensityChange={(v) =>
          setAnimationSettings((prev) => ({ ...prev, intensity: v }))
        }
        onAnimationSettingsChange={(patch) =>
          setAnimationSettings((prev) => ({ ...prev, ...patch }))
        }
        onTestGreeting={() => triggerPreview("greeting_wave")}
        onPreviewAnimation={triggerPreview}
        onToggleFullscreen={onToggleFullscreen ?? (() => {})}
        onToggleSettings={() => setShowSettings((s) => !s)}
        onSwitchTo2D={onSwitchTo2D}
      />

      {modelInfo && (
        <div className="pointer-events-none absolute bottom-12 left-3 z-10 text-[10px] text-slate-400">
          {modelInfo.label} &bull; {modelInfo.morphTargets.length} morphs
        </div>
      )}
    </div>
  );
}
