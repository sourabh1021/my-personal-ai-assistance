import { useState } from "react";
import { Maximize2, Minimize2, RotateCcw, RotateCw, SlidersHorizontal } from "lucide-react";
import type { AssistantState } from "../../types/jarvis";
import {
  PREVIEWABLE_ANIMATIONS,
  STATE_LABELS,
  type AvatarAnimationSettings,
  type AvatarDebugMetrics,
  type AvatarGesture,
  type CameraPreset,
} from "./avatarConfig";

interface AvatarControlsProps {
  state: AssistantState;
  activeViseme: string;
  activeGesture?: AvatarGesture;
  preset: CameraPreset;
  scale: number;
  animationIntensity?: number;
  animationSettings?: AvatarAnimationSettings;
  debugMetrics?: AvatarDebugMetrics | null;
  isFullscreen: boolean;
  showSettings: boolean;
  onSelectPreset: (preset: CameraPreset) => void;
  onResetCamera: () => void;
  onRotate: (deltaRad: number) => void;
  onScaleChange: (scale: number) => void;
  onIntensityChange?: (intensity: number) => void;
  onAnimationSettingsChange?: (patch: Partial<AvatarAnimationSettings>) => void;
  onTestGreeting?: () => void;
  onPreviewAnimation?: (gesture: AvatarGesture) => void;
  onToggleFullscreen: () => void;
  onToggleSettings: () => void;
  onSwitchTo2D: () => void;
}

const PRESETS: { id: CameraPreset; label: string }[] = [
  { id: "front", label: "Front" },
  { id: "left", label: "Left" },
  { id: "right", label: "Right" },
  { id: "rear", label: "Rear" },
  { id: "closeup", label: "Face" },
];

export function AvatarControls({
  state,
  activeViseme,
  activeGesture = "none",
  preset,
  scale,
  animationIntensity = 1.0,
  animationSettings,
  debugMetrics,
  isFullscreen,
  showSettings,
  onSelectPreset,
  onResetCamera,
  onRotate,
  onScaleChange,
  onIntensityChange,
  onAnimationSettingsChange,
  onTestGreeting,
  onPreviewAnimation,
  onToggleFullscreen,
  onToggleSettings,
  onSwitchTo2D,
}: AvatarControlsProps) {
  const [selectedPreview, setSelectedPreview] = useState<AvatarGesture>("explain_open_palms");

  return (
    <div className="pointer-events-none absolute inset-0 z-10 flex flex-col justify-between p-3">
      {/* Top HUD strip */}
      <div className="pointer-events-auto flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 rounded-lg border border-cyan-500/25 bg-[#060b16]/85 px-2.5 py-1 text-[11px] backdrop-blur">
          <span className="font-mono font-semibold uppercase tracking-wider text-cyan-300">
            {STATE_LABELS[state]}
          </span>
          {state === "speaking" && (
            <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-[10px] text-cyan-200">
              viseme: {activeViseme}
            </span>
          )}
          {activeGesture !== "none" && (
            <span className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
              {activeGesture.replace(/_/g, " ")}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onSwitchTo2D}
            className="rounded-lg border border-slate-700/80 bg-[#060b16]/85 px-2 py-1 text-[11px] text-slate-300 hover:border-cyan-400/40 hover:text-cyan-200"
          >
            2D Core
          </button>
          <button
            type="button"
            aria-label="Avatar settings"
            onClick={onToggleSettings}
            className="rounded-lg border border-slate-700/80 bg-[#060b16]/85 p-1.5 text-slate-300 hover:border-cyan-400/40 hover:text-cyan-200"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            aria-label={isFullscreen ? "Exit fullscreen avatar" : "Fullscreen avatar"}
            onClick={onToggleFullscreen}
            className="rounded-lg border border-slate-700/80 bg-[#060b16]/85 p-1.5 text-slate-300 hover:border-cyan-400/40 hover:text-cyan-200"
          >
            {isFullscreen ? (
              <Minimize2 className="h-3.5 w-3.5" />
            ) : (
              <Maximize2 className="h-3.5 w-3.5" />
            )}
          </button>
        </div>
      </div>

      {/* Collapsible Avatar Settings Drawer */}
      {showSettings && (
        <div className="pointer-events-auto self-end rounded-xl border border-cyan-500/25 bg-[#060b16]/95 p-3 text-xs backdrop-blur">
          <div className="mb-1 flex items-center justify-between gap-4 text-slate-300">
            <span>Avatar Size</span>
            <span className="font-mono text-cyan-300">{scale.toFixed(2)}x</span>
          </div>
          <input
            type="range"
            min="0.65"
            max="1.15"
            step="0.05"
            value={scale}
            onChange={(e) => onScaleChange(Number(e.target.value))}
            className="w-40 accent-cyan-400"
          />

          {onIntensityChange && (
            <>
              <div className="mb-1 mt-2.5 flex items-center justify-between gap-4 text-slate-300">
                <span>Motion Intensity</span>
                <span className="font-mono text-cyan-300">{animationIntensity.toFixed(1)}x</span>
              </div>
              <input
                type="range"
                min="0.4"
                max="1.4"
                step="0.1"
                value={animationIntensity}
                onChange={(e) => onIntensityChange(Number(e.target.value))}
                className="w-40 accent-cyan-400"
              />
            </>
          )}

          <p className="mt-2 text-[10px] text-slate-400">
            Drag horizontally to rotate 360&deg; &bull; Scroll to zoom
          </p>

          {animationSettings && onAnimationSettingsChange && (
            <div className="mt-3 space-y-2 border-t border-slate-800 pt-2.5 text-[11px] text-slate-300">
              <label className="flex cursor-pointer items-center justify-between gap-3">
                <span>Idle Movement</span>
                <input
                  type="checkbox"
                  checked={animationSettings.idleEnabled}
                  onChange={(e) => onAnimationSettingsChange({ idleEnabled: e.target.checked })}
                  className="accent-cyan-400"
                />
              </label>
              <label className="flex cursor-pointer items-center justify-between gap-3">
                <span>Gestures</span>
                <input
                  type="checkbox"
                  checked={animationSettings.gesturesEnabled}
                  onChange={(e) => onAnimationSettingsChange({ gesturesEnabled: e.target.checked })}
                  className="accent-cyan-400"
                />
              </label>
              <label className="flex cursor-pointer items-center justify-between gap-3">
                <span>Expressions</span>
                <input
                  type="checkbox"
                  checked={animationSettings.expressionsEnabled}
                  onChange={(e) =>
                    onAnimationSettingsChange({ expressionsEnabled: e.target.checked })
                  }
                  className="accent-cyan-400"
                />
              </label>
              <label className="flex cursor-pointer items-center justify-between gap-3">
                <span>Debug HUD</span>
                <input
                  type="checkbox"
                  checked={animationSettings.debugHudVisible}
                  onChange={(e) =>
                    onAnimationSettingsChange({ debugHudVisible: e.target.checked })
                  }
                  className="accent-cyan-400"
                />
              </label>

              {onTestGreeting && (
                <button
                  type="button"
                  onClick={onTestGreeting}
                  className="mt-1 w-full rounded-md border border-cyan-500/35 bg-cyan-500/10 px-2 py-1 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/20"
                >
                  Test Greeting
                </button>
              )}

              {onPreviewAnimation && (
                <div className="flex items-center gap-1.5 pt-1">
                  <select
                    aria-label="Preview animation"
                    value={selectedPreview}
                    onChange={(e) => setSelectedPreview(e.target.value as AvatarGesture)}
                    className="w-32 rounded border border-slate-700 bg-[#040812] px-1.5 py-1 text-[10px] text-slate-200"
                  >
                    {PREVIEWABLE_ANIMATIONS.map((name) => (
                      <option key={name} value={name}>
                        {name}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={() => onPreviewAnimation(selectedPreview)}
                    className="rounded border border-slate-600 bg-slate-800 px-2 py-1 text-[10px] text-slate-200 hover:border-cyan-400/50 hover:text-cyan-200"
                  >
                    Play
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Hidden Developer Animation Debug HUD */}
      {animationSettings?.debugHudVisible && debugMetrics && (
        <div
          data-testid="avatar-debug-hud"
          className="pointer-events-none self-start rounded-lg border border-amber-400/30 bg-[#050914]/90 px-2.5 py-1.5 font-mono text-[10px] text-amber-200 backdrop-blur"
        >
          <div>State: {debugMetrics.state} | FPS: {debugMetrics.fps}</div>
          <div>Gesture: {debugMetrics.activeGesture}</div>
          <div>Expr: {debugMetrics.expression} | Viseme: {debugMetrics.viseme}</div>
          <div>Trans: {debugMetrics.transitionStatus}</div>
        </div>
      )}

      {/* Bottom Camera Controls */}
      <div className="pointer-events-auto flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1 rounded-lg border border-slate-700/80 bg-[#060b16]/85 p-1 backdrop-blur">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => onSelectPreset(p.id)}
              className={`rounded px-2 py-1 text-[11px] font-medium transition ${
                preset === p.id
                  ? "bg-cyan-500/20 text-cyan-200"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1 rounded-lg border border-slate-700/80 bg-[#060b16]/85 p-1 backdrop-blur">
          <button
            type="button"
            aria-label="Rotate left"
            onClick={() => onRotate(-Math.PI / 4)}
            className="rounded p-1 text-slate-300 hover:bg-slate-800 hover:text-cyan-200"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            aria-label="Rotate right"
            onClick={() => onRotate(Math.PI / 4)}
            className="rounded p-1 text-slate-300 hover:bg-slate-800 hover:text-cyan-200"
          >
            <RotateCw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onResetCamera}
            className="rounded px-2 py-1 text-[11px] text-cyan-300 hover:bg-slate-800"
          >
            Reset
          </button>
        </div>
      </div>
    </div>
  );
}
