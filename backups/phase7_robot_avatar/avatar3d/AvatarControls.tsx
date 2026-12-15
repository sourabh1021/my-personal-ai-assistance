import { Maximize2, Minimize2, RotateCcw, RotateCw, SlidersHorizontal } from "lucide-react";
import type { AssistantState } from "../../types/jarvis";
import { STATE_LABELS, type CameraPreset } from "./avatarConfig";

interface AvatarControlsProps {
  state: AssistantState;
  activeViseme: string;
  preset: CameraPreset;
  scale: number;
  isFullscreen: boolean;
  showSettings: boolean;
  onSelectPreset: (preset: CameraPreset) => void;
  onResetCamera: () => void;
  onRotate: (deltaRad: number) => void;
  onScaleChange: (scale: number) => void;
  onToggleFullscreen: () => void;
  onToggleSettings: () => void;
  onSwitchTo2D: () => void;
}

const PRESETS: { id: CameraPreset; label: string }[] = [
  { id: "front", label: "Front" },
  { id: "side", label: "Side" },
  { id: "rear", label: "Rear" },
];

export function AvatarControls({
  state,
  activeViseme,
  preset,
  scale,
  isFullscreen,
  showSettings,
  onSelectPreset,
  onResetCamera,
  onRotate,
  onScaleChange,
  onToggleFullscreen,
  onToggleSettings,
  onSwitchTo2D,
}: AvatarControlsProps) {
  return (
    <div className="pointer-events-none absolute inset-0 flex flex-col justify-between p-3">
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
          <div className="mb-1.5 flex items-center justify-between gap-4 text-slate-300">
            <span>Avatar Size</span>
            <span className="font-mono text-cyan-300">{scale.toFixed(2)}x</span>
          </div>
          <input
            type="range"
            min="0.6"
            max="1.2"
            step="0.05"
            value={scale}
            onChange={(e) => onScaleChange(Number(e.target.value))}
            className="w-40 accent-cyan-400"
          />
          <p className="mt-1.5 text-[10px] text-slate-400">
            Drag horizontally to rotate 360&deg; &bull; Scroll to zoom
          </p>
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
