import { Component, Suspense, useCallback, useMemo, useState, type ReactNode } from "react";
import { Canvas } from "@react-three/fiber";
import type { AssistantState } from "../../types/jarvis";
import { JarvisAvatar } from "../avatar/JarvisAvatar";
import { AvatarCamera } from "./AvatarCamera";
import { AvatarControls } from "./AvatarControls";
import { AvatarModel } from "./AvatarModel";
import {
  DEFAULT_AVATAR_MODEL_URL,
  isWebGLAvailable,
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
  modelUrl?: string;
  isFullscreen?: boolean;
  onToggleFullscreen?: () => void;
  onSwitchTo2D: () => void;
}

export function Avatar3D({
  state,
  visemeBurst,
  modelUrl = DEFAULT_AVATAR_MODEL_URL,
  isFullscreen = false,
  onToggleFullscreen,
  onSwitchTo2D,
}: Avatar3DProps) {
  const webglSupported = useMemo(() => isWebGLAvailable(), []);
  const [preset, setPreset] = useState<CameraPreset>("front");
  const [resetCounter, setResetCounter] = useState(0);
  const [azimuthDelta, setAzimuthDelta] = useState(0);
  const [scale, setScale] = useState(0.78);
  const [showSettings, setShowSettings] = useState(false);
  const [activeViseme, setActiveViseme] = useState("sil");
  const [modelInfo, setModelInfo] = useState<AvatarModelInfo | null>(null);

  const handleAzimuthApplied = useCallback(() => setAzimuthDelta(0), []);

  const handleReset = useCallback(() => {
    setPreset("front");
    setResetCounter((c) => c + 1);
  }, []);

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
          camera={{ position: [0, 2.0, 5.2], fov: 42, near: 0.1, far: 50 }}
          gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
        >
          <ambientLight intensity={0.65} color="#cbd5e1" />
          <directionalLight position={[3.5, 6, 4]} intensity={1.8} color="#e0f2fe" castShadow />
          <pointLight position={[-3, 3, -2]} intensity={1.4} color="#22d3ee" />
          <pointLight position={[0, 1.2, 3.2]} intensity={0.9} color="#38bdf8" />

          <Suspense fallback={null}>
            <AvatarModel
              modelUrl={modelUrl}
              state={state}
              scale={scale}
              visemeBurst={visemeBurst}
              onModelLoaded={setModelInfo}
              onVisemeSample={setActiveViseme}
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
        preset={preset}
        scale={scale}
        isFullscreen={isFullscreen}
        showSettings={showSettings}
        onSelectPreset={(p) => {
          setPreset(p);
          setResetCounter((c) => c + 1);
        }}
        onResetCamera={handleReset}
        onRotate={(delta) => setAzimuthDelta(delta)}
        onScaleChange={setScale}
        onToggleFullscreen={onToggleFullscreen ?? (() => {})}
        onToggleSettings={() => setShowSettings((s) => !s)}
        onSwitchTo2D={onSwitchTo2D}
      />

      {modelInfo && (
        <div className="pointer-events-none absolute bottom-12 left-3 text-[10px] text-slate-500">
          {modelInfo.label} &bull; {modelInfo.animations.length} clips
        </div>
      )}
    </div>
  );
}
