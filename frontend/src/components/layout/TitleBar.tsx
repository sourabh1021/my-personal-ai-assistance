import { useEffect, useState } from "react";
import { Minus, RotateCw, Square, X, Copy } from "lucide-react";

interface TitleBarProps {
  backendConnected: boolean;
  onRestartBackend?: () => void;
}

export function TitleBar({ backendConnected, onRestartBackend }: TitleBarProps) {
  const [maximized, setMaximized] = useState(false);
  const desktop = window.jarvisDesktop;

  useEffect(() => {
    if (!desktop) return;
    void desktop.isWindowMaximized().then(setMaximized);
    return desktop.onMaximizeChange(setMaximized);
  }, [desktop]);

  return (
    <header
      className="flex h-10 select-none items-center justify-between border-b border-cyan-500/15 bg-[#060b16] px-4"
      style={{ WebkitAppRegion: "drag" } as React.CSSProperties}
    >
      <div className="flex items-center gap-2.5">
        <span
          className={`h-2 w-2 rounded-full ${
            backendConnected
              ? "bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.8)]"
              : "bg-rose-500"
          }`}
        />
        <span className="text-xs font-semibold tracking-[0.2em] text-slate-200">
          JARVIS AI 3.0
        </span>
        <span className="rounded border border-slate-700/80 bg-slate-900 px-1.5 py-0.5 text-[10px] text-slate-400">
          DESKTOP
        </span>
      </div>

      <div
        className="flex items-center gap-1"
        style={{ WebkitAppRegion: "no-drag" } as React.CSSProperties}
      >
        {!backendConnected && desktop && onRestartBackend && (
          <button
            type="button"
            onClick={onRestartBackend}
            title="Retry Backend Connection"
            className="mr-2 flex items-center gap-1 rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-1 text-[11px] text-cyan-300 hover:bg-cyan-500/20"
          >
            <RotateCw className="h-3 w-3" />
            Reconnect
          </button>
        )}

        {desktop ? (
          <>
            <button
              type="button"
              aria-label="Minimize window"
              onClick={() => void desktop.minimizeWindow()}
              className="flex h-7 w-8 items-center justify-center rounded text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              aria-label="Maximize window"
              onClick={() => void desktop.toggleMaximizeWindow().then(setMaximized)}
              className="flex h-7 w-8 items-center justify-center rounded text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
            >
              {maximized ? <Copy className="h-3 w-3" /> : <Square className="h-3 w-3" />}
            </button>
            <button
              type="button"
              aria-label="Close window"
              onClick={() => void desktop.closeWindow()}
              className="flex h-7 w-8 items-center justify-center rounded text-slate-400 transition hover:bg-rose-600 hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </>
        ) : (
          <span className="text-[11px] text-slate-500">Browser Dev View</span>
        )}
      </div>
    </header>
  );
}
