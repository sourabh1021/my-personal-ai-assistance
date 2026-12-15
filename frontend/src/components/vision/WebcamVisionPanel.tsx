import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  Camera,
  Cpu,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Square,
  Users,
  Video,
  VideoOff,
} from "lucide-react";
import {
  fetchWebcamDevices,
  fetchWebcamSnapshot,
  fetchWebcamStatus,
  getWebcamWsUrl,
  startWebcam,
  stopWebcam,
} from "../../services/api";
import type { CameraDeviceInfo, DetectionDevice, WebcamStatus } from "../../types/jarvis";

interface WebcamVisionPanelProps {
  backendConnected: boolean;
}

export function WebcamVisionPanel({ backendConnected }: WebcamVisionPanelProps) {
  const [devices, setDevices] = useState<CameraDeviceInfo[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number>(0);
  const [targetFps, setTargetFps] = useState<number>(12);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.6);
  const [execDevice, setExecDevice] = useState<DetectionDevice>("auto");
  const [status, setStatus] = useState<WebcamStatus | null>(null);
  const [frameB64, setFrameB64] = useState<string | null>(null);
  const [loadingDevices, setLoadingDevices] = useState(false);
  const [starting, setStarting] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const isActiveRef = useRef(false);
  isActiveRef.current = Boolean(status?.active);
  const wsRef = useRef<WebSocket | null>(null);

  const loadDevicesAndStatus = useCallback(async (refresh = false) => {
    setLoadingDevices(true);
    setError(null);
    try {
      const [devRes, stRes] = await Promise.all([
        fetchWebcamDevices(refresh),
        fetchWebcamStatus(),
      ]);
      setDevices(devRes.devices);
      setStatus(stRes);
      if (devRes.devices.length > 0 && !devRes.devices.some((d) => d.index === selectedIndex)) {
        setSelectedIndex(devRes.devices[0].index);
      }
      if (stRes.error) {
        setError(stRes.error);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to inspect webcam status.");
    } finally {
      setLoadingDevices(false);
    }
  }, [selectedIndex]);

  useEffect(() => {
    if (backendConnected) {
      void loadDevicesAndStatus(false);
    }
  }, [backendConnected, loadDevicesAndStatus]);

  // Connect live webcam WebSocket stream strictly while camera is active
  useEffect(() => {
    if (!backendConnected || !status?.active) {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      return;
    }

    let cancelled = false;
    let pollTimer: number | undefined;

    const startPollingFallback = () => {
      if (pollTimer !== undefined || cancelled) return;
      pollTimer = window.setInterval(() => {
        void fetchWebcamSnapshot()
          .then((snap) => {
            if (cancelled) return;
            setStatus(snap);
            if (snap.frame_jpeg_b64) {
              setFrameB64(snap.frame_jpeg_b64);
            }
          })
          .catch(() => {
            // Stop polling if camera closed cleanly
          });
      }, 150);
    };

    if (typeof WebSocket !== "undefined") {
      try {
        const ws = new WebSocket(getWebcamWsUrl());
        wsRef.current = ws;
        ws.onmessage = (event) => {
          if (cancelled) return;
          try {
            const parsed = JSON.parse(event.data) as {
              type?: string;
              payload?: WebcamStatus;
            };
            if (parsed.payload) {
              setStatus(parsed.payload);
              if (parsed.payload.frame_jpeg_b64) {
                setFrameB64(parsed.payload.frame_jpeg_b64);
              } else if (!parsed.payload.active) {
                setFrameB64(null);
              }
              if (parsed.payload.error) {
                setError(parsed.payload.error);
              }
            }
          } catch {
            // Ignore malformed telemetry frame
          }
        };
        ws.onerror = () => {
          startPollingFallback();
        };
      } catch {
        startPollingFallback();
      }
    } else {
      startPollingFallback();
    }

    return () => {
      cancelled = true;
      if (pollTimer !== undefined) {
        window.clearInterval(pollTimer);
      }
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [backendConnected, status?.active]);

  // Release physical camera cleanly whenever user leaves the Webcam Vision tab or page
  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      if (isActiveRef.current) {
        void stopWebcam().catch(() => {});
      }
    };
  }, []);

  async function handleStartCamera() {
    setStarting(true);
    setError(null);
    try {
      const next = await startWebcam({
        device_index: selectedIndex,
        width: 640,
        height: 480,
        target_fps: targetFps,
        confidence_threshold: confidenceThreshold,
        device: execDevice,
        user_confirmed: true,
      });
      setStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start webcam.");
    } finally {
      setStarting(false);
    }
  }

  async function handleStopCamera() {
    setStopping(true);
    setError(null);
    try {
      const next = await stopWebcam();
      setStatus(next);
      setFrameB64(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to stop webcam.");
    } finally {
      setStopping(false);
    }
  }

  const isActive = Boolean(status?.active);
  const faces = status?.faces ?? [];

  return (
    <div className="flex flex-1 flex-col gap-4">
      {/* Privacy Banner, Indicator & Controls */}
      <section className="rounded-2xl border border-cyan-500/20 bg-[#0a101e]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-xs text-emerald-200">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <span>
              Camera remains <strong className="font-semibold text-slate-100">OFF</strong> until
              explicitly started. Local YuNet face detection only—no recording, no cloud frames, and
              no identity/biometric storage.
            </span>
          </div>

          <div
            data-testid="webcam-active-badge"
            className={`flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-semibold ${
              isActive
                ? "border-emerald-400/50 bg-emerald-500/20 text-emerald-200"
                : "border-slate-700 bg-slate-900 text-slate-300"
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                isActive ? "animate-pulse bg-emerald-400" : "bg-slate-500"
              }`}
            />
            {isActive ? "CAMERA ACTIVE" : "Camera Standby (Off)"}
          </div>
        </div>

        {/* Device & Settings Row */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
          <div className="flex flex-col gap-1 text-[11px] text-slate-300">
            <span>Camera Device</span>
            <div className="flex gap-1.5">
              <select
                aria-label="Camera device selector"
                value={selectedIndex}
                disabled={isActive}
                onChange={(e) => setSelectedIndex(Number.parseInt(e.target.value, 10) || 0)}
                className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none disabled:opacity-50"
              >
                {devices.length === 0 ? (
                  <option value={0}>No webcam detected (index 0)</option>
                ) : (
                  devices.map((dev) => (
                    <option key={dev.index} value={dev.index}>
                      #{dev.index} {dev.name} ({dev.width}×{dev.height})
                    </option>
                  ))
                )}
              </select>
              <button
                type="button"
                disabled={!backendConnected || loadingDevices || isActive}
                onClick={() => void loadDevicesAndStatus(true)}
                aria-label="Refresh cameras"
                className="rounded-lg border border-slate-700 bg-slate-900 px-2 text-slate-300 hover:border-cyan-500/40 disabled:opacity-45"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loadingDevices ? "animate-spin" : ""}`} />
              </button>
            </div>
          </div>

          <label className="flex flex-col gap-1 text-[11px] text-slate-300">
            <span>Detection Confidence: {Math.round(confidenceThreshold * 100)}%</span>
            <input
              aria-label="Face confidence threshold"
              type="range"
              min={0.3}
              max={0.9}
              step={0.05}
              value={confidenceThreshold}
              disabled={isActive}
              onChange={(e) => setConfidenceThreshold(Number.parseFloat(e.target.value))}
              className="accent-cyan-400 disabled:opacity-50"
            />
          </label>

          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-1 text-[11px] text-slate-300">
              <span>Target FPS</span>
              <select
                aria-label="Target FPS"
                value={targetFps}
                disabled={isActive}
                onChange={(e) => setTargetFps(Number.parseInt(e.target.value, 10))}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none disabled:opacity-50"
              >
                <option value={10}>10 FPS</option>
                <option value={12}>12 FPS</option>
                <option value={15}>15 FPS</option>
                <option value={20}>20 FPS</option>
              </select>
            </label>
            <label className="flex flex-col gap-1 text-[11px] text-slate-300">
              <span>Device</span>
              <select
                aria-label="Face detection execution device"
                value={execDevice}
                disabled={isActive}
                onChange={(e) => setExecDevice(e.target.value as DetectionDevice)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none disabled:opacity-50"
              >
                <option value="auto">Auto (GPU/CPU)</option>
                <option value="gpu">GPU Only</option>
                <option value="cpu">CPU Only</option>
              </select>
            </label>
          </div>

          <div className="flex items-end justify-end gap-2">
            {!isActive ? (
              <button
                type="button"
                disabled={!backendConnected || starting}
                onClick={() => void handleStartCamera()}
                className="flex items-center gap-1.5 rounded-lg bg-cyan-500/90 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-45"
              >
                {starting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Video className="h-4 w-4" />
                )}
                {starting ? "Starting..." : "Start Camera"}
              </button>
            ) : (
              <button
                type="button"
                disabled={stopping}
                onClick={() => void handleStopCamera()}
                className="flex items-center gap-1.5 rounded-lg border border-rose-500/50 bg-rose-500/20 px-4 py-2 text-xs font-semibold text-rose-100 hover:bg-rose-500/30 disabled:opacity-45"
              >
                {stopping ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Square className="h-4 w-4" />
                )}
                Stop Camera
              </button>
            )}
          </div>
        </div>

        {error && (
          <div className="mt-3 rounded-lg border border-rose-500/35 bg-rose-950/35 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}
      </section>

      {/* Main Split: Live Annotated Preview (2 cols) | Face Tracking Telemetry (1 col) */}
      <div className="grid flex-1 grid-cols-1 gap-4 lg:grid-cols-3">
        <section className="flex flex-col gap-3 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-100">
              <Camera className="h-4 w-4 text-cyan-300" />
              Live Camera Feed &amp; Face Tracking
            </h3>
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-400">
              <span>
                {status?.resolution.width ?? 0}×{status?.resolution.height ?? 0}
              </span>
              <span>• {status?.actual_fps?.toFixed(1) ?? "0.0"} FPS</span>
              <span>• {status?.latency_ms?.toFixed(1) ?? "0.0"} ms</span>
              {status?.execution_provider && (
                <span className="flex items-center gap-1 text-cyan-300">
                  <Cpu className="h-3 w-3" />
                  {status.execution_provider}
                </span>
              )}
            </div>
          </div>

          {isActive && frameB64 ? (
            <div className="flex justify-center overflow-hidden rounded-xl border border-cyan-500/30 bg-slate-950">
              <img
                src={`data:image/jpeg;base64,${frameB64}`}
                alt="Live webcam face tracking preview"
                className="max-h-[380px] w-auto object-contain"
              />
            </div>
          ) : (
            <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/50 text-center text-xs text-slate-400">
              {isActive ? (
                <>
                  <Loader2 className="mb-2 h-6 w-6 animate-spin text-cyan-300" />
                  Waiting for first webcam frame...
                </>
              ) : (
                <>
                  <VideoOff className="mb-2 h-6 w-6 text-slate-500" />
                  Webcam is off. Click <strong className="mx-1 text-cyan-200">Start Camera</strong>{" "}
                  above to authorize live local face detection.
                </>
              )}
            </div>
          )}
        </section>

        {/* Face Count, Presence, Temporary Session IDs & Position */}
        <section className="flex flex-col gap-3 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
          <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-100">
            <Users className="h-4 w-4 text-cyan-300" />
            Live Face Telemetry
          </h3>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
              <span className="text-[11px] text-slate-400">Faces Detected</span>
              <p className="mt-1 font-mono text-xl font-semibold text-cyan-300">
                {status?.face_count ?? 0}
              </p>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
              <span className="text-[11px] text-slate-400">Presence State</span>
              <p
                className={`mt-1 text-sm font-semibold ${
                  status?.face_present ? "text-emerald-300" : "text-slate-400"
                }`}
              >
                {status?.face_present ? "Face Present" : "Absent"}
              </p>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-[11px] text-slate-300">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1 text-slate-400">
                <Activity className="h-3.5 w-3.5 text-cyan-400" />
                Stream Rate / Dropped
              </span>
              <span className="font-mono text-slate-200">
                {status?.actual_fps?.toFixed(1) ?? "0.0"} FPS • {status?.dropped_frames ?? 0} dropped
              </span>
            </div>
          </div>

          <div className="flex max-h-[260px] flex-col gap-2 overflow-y-auto pr-1">
            {faces.length === 0 ? (
              <p className="text-xs text-slate-400">
                {isActive
                  ? "No faces visible in frame."
                  : "Start camera to track faces temporarily for this session."}
              </p>
            ) : (
              faces.map((face, idx) => (
                <div
                  key={face.track_id ?? idx}
                  className="rounded-xl border border-cyan-500/25 bg-slate-950/75 p-2.5 text-xs"
                >
                  <div className="flex items-center justify-between font-medium text-slate-100">
                    <span>Temporary Track ID #{face.track_id ?? idx + 1}</span>
                    <span className="font-mono text-cyan-300">
                      {(face.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-300">
                    Position: <strong className="text-cyan-200">{face.frame_region}</strong> •
                    Center: [{face.center[0]}, {face.center[1]}]
                  </p>
                  <p className="mt-0.5 font-mono text-[10px] text-slate-400">
                    box: [{face.bbox_xyxy.join(", ")}]
                  </p>
                </div>
              ))
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
