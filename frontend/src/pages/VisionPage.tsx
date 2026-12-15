import { FormEvent, MouseEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Crop,
  Eye,
  FileText,
  History,
  Image as ImageIcon,
  Loader2,
  Monitor,
  RefreshCw,
  Scan,
  ScanText,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  Video,
} from "lucide-react";
import { DocumentOcrPanel } from "../components/vision/DocumentOcrPanel";
import { ImageUnderstandingPanel } from "../components/vision/ImageUnderstandingPanel";
import { ObjectDetectionPanel } from "../components/vision/ObjectDetectionPanel";
import { VisualMemoryPanel } from "../components/vision/VisualMemoryPanel";
import { WebcamVisionPanel } from "../components/vision/WebcamVisionPanel";
import {
  askAboutScreenshot,
  captureScreenshot,
  clearScreenshots,
  deleteScreenshot,
  extractScreenshotOcr,
  fetchMonitors,
  fetchScreenshots,
  fetchVisionStatus,
  getScreenshotImageUrl,
  updateVisionPermissions,
  verifyVisionProvider,
} from "../services/api";
import type {
  DocumentBundle,
  MonitorBounds,
  ScreenRegion,
  ScreenshotRecord,
  VisionAnalysis,
  VisionStatus,
} from "../types/jarvis";

const QUICK_SCREEN_PROMPTS = [
  "What application is currently open?",
  "Explain this error.",
  "Summarize what is visible on my screen.",
  "What should I click next?",
];

interface VisionPageProps {
  backendConnected: boolean;
}

export function VisionPage({ backendConnected }: VisionPageProps) {
  const [status, setStatus] = useState<VisionStatus | null>(null);
  const [monitors, setMonitors] = useState<MonitorBounds[]>([]);
  const [screenshots, setScreenshots] = useState<ScreenshotRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [mode, setMode] = useState<"full" | "window" | "region">("full");
  const [autoAnalyze, setAutoAnalyze] = useState(true);
  const [region, setRegion] = useState<ScreenRegion>({
    x: 0,
    y: 0,
    width: 1280,
    height: 720,
  });
  const [question, setQuestion] = useState("Summarize what is visible on my screen.");
  const [lastAnalysis, setLastAnalysis] = useState<VisionAnalysis | null>(null);
  const [loading, setLoading] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [asking, setAsking] = useState(false);
  const [verifying, setVerifying] = useState(false);
  const [extractingShotOcr, setExtractingShotOcr] = useState(false);
  const [activeTab, setActiveTab] = useState<
    "screen" | "documents" | "images" | "detection" | "webcam" | "memory"
  >("screen");
  const [handoffDocBundle, setHandoffDocBundle] = useState<DocumentBundle | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Interactive drag-selection state over preview image (for quick region selection)
  const previewContainerRef = useRef<HTMLDivElement | null>(null);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [dragCurrent, setDragCurrent] = useState<{ x: number; y: number } | null>(null);

  const selectedScreenshot =
    screenshots.find((item) => item.id === selectedId) ?? screenshots[0] ?? null;

  const loadVisionState = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [visionSt, monRes, listRes] = await Promise.all([
        fetchVisionStatus(),
        fetchMonitors().catch(() => ({ monitors: [] })),
        fetchScreenshots(),
      ]);
      setStatus(visionSt);
      setMonitors(monRes.monitors);
      setScreenshots(listRes.screenshots);
      if (listRes.screenshots.length > 0 && !selectedId) {
        setSelectedId(listRes.screenshots[0].id);
      }
      const primary = monRes.monitors.find((m) => m.index === 1) ?? monRes.monitors[0];
      if (primary) {
        setRegion((prev) =>
          prev.width === 1280 && prev.height === 720 && prev.x === 0 && prev.y === 0
            ? {
                x: primary.left + Math.round(primary.width * 0.15),
                y: primary.top + Math.round(primary.height * 0.15),
                width: Math.max(64, Math.round(primary.width * 0.7)),
                height: Math.max(64, Math.round(primary.height * 0.7)),
              }
            : prev
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Vision status.");
    } finally {
      setLoading(false);
    }
  }, [selectedId]);

  useEffect(() => {
    if (backendConnected) {
      void loadVisionState();
    }
  }, [backendConnected, loadVisionState]);

  async function handleVerifyProvider() {
    setVerifying(true);
    setError(null);
    try {
      const provider = await verifyVisionProvider();
      setStatus((prev) => (prev ? { ...prev, provider } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Vision provider verification failed.");
    } finally {
      setVerifying(false);
    }
  }

  async function handleToggleCapturePermission() {
    if (!status) return;
    setError(null);
    const nextCap = status.permissions.screenshot_capture === "allow" ? "ask" : "allow";
    try {
      const updated = await updateVisionPermissions({
        screenshot_capture: nextCap,
        image_analyze: nextCap,
        ocr_extract: nextCap,
      });
      setStatus(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update vision permissions.");
    }
  }

  async function handleRunScreenshotOcr() {
    if (!selectedScreenshot || extractingShotOcr) return;
    setExtractingShotOcr(true);
    setError(null);
    try {
      const res = await extractScreenshotOcr(selectedScreenshot.id, {
        language: status?.ocr_languages?.[0] ?? "eng",
        preprocess: true,
        region: mode === "region" ? region : undefined,
      });
      setHandoffDocBundle(res.document_bundle);
      setActiveTab("documents");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to extract OCR text from screenshot.");
    } finally {
      setExtractingShotOcr(false);
    }
  }

  async function handleCapture(captureMode = mode) {
    setCapturing(true);
    setError(null);
    try {
      const payload: Parameters<typeof captureScreenshot>[0] = {
        mode: captureMode,
        analyze: autoAnalyze,
        question: question.trim() || "Describe what is visible on this screen.",
        user_confirmed: true,
      };
      if (captureMode === "region") {
        payload.region = region;
      }
      const res = await captureScreenshot(payload);
      setScreenshots((prev) => [
        res.screenshot,
        ...prev.filter((item) => item.id !== res.screenshot.id),
      ]);
      setSelectedId(res.screenshot.id);
      setLastAnalysis(res.analysis);
      setStatus((prev) =>
        prev ? { ...prev, screenshot_count: prev.screenshot_count + 1 } : prev
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to capture screenshot.");
    } finally {
      setCapturing(false);
    }
  }

  async function handleAsk(promptText?: string) {
    if (!selectedScreenshot) return;
    const q = (promptText ?? question).trim();
    if (!q || asking) return;
    setAsking(true);
    setError(null);
    setQuestion(q);
    try {
      const res = await askAboutScreenshot(selectedScreenshot.id, q);
      setScreenshots((prev) =>
        prev.map((item) => (item.id === res.screenshot.id ? res.screenshot : item))
      );
      setLastAnalysis(res.analysis);
      if (!res.analysis.success && res.analysis.error_message) {
        setError(res.analysis.error_message);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Screen analysis request failed.");
    } finally {
      setAsking(false);
    }
  }

  function handleAskSubmit(e: FormEvent) {
    e.preventDefault();
    void handleAsk();
  }

  async function handleDelete(id: string) {
    setError(null);
    try {
      await deleteScreenshot(id);
      setScreenshots((prev) => {
        const next = prev.filter((item) => item.id !== id);
        if (selectedId === id) {
          setSelectedId(next[0]?.id ?? null);
        }
        return next;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete screenshot.");
    }
  }

  async function handleClearAll() {
    setError(null);
    try {
      await clearScreenshots();
      setScreenshots([]);
      setSelectedId(null);
      setLastAnalysis(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear screenshots.");
    }
  }

  function applyMonitorBounds(mon: MonitorBounds) {
    setRegion({
      x: mon.left,
      y: mon.top,
      width: Math.max(64, mon.width),
      height: Math.max(64, mon.height),
    });
  }

  function handlePreviewMouseDown(e: MouseEvent<HTMLDivElement>) {
    if (mode !== "region" || !selectedScreenshot || !previewContainerRef.current) return;
    const rect = previewContainerRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
    setDragStart({ x, y });
    setDragCurrent({ x, y });
  }

  function handlePreviewMouseMove(e: MouseEvent<HTMLDivElement>) {
    if (!dragStart || !previewContainerRef.current) return;
    const rect = previewContainerRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
    setDragCurrent({ x, y });
  }

  function handlePreviewMouseUp() {
    if (!dragStart || !dragCurrent || !selectedScreenshot || !previewContainerRef.current) {
      setDragStart(null);
      setDragCurrent(null);
      return;
    }
    const rect = previewContainerRef.current.getBoundingClientRect();
    const leftPx = Math.min(dragStart.x, dragCurrent.x);
    const topPx = Math.min(dragStart.y, dragCurrent.y);
    const widthPx = Math.abs(dragCurrent.x - dragStart.x);
    const heightPx = Math.abs(dragCurrent.y - dragStart.y);
    setDragStart(null);
    setDragCurrent(null);

    if (widthPx < 12 || heightPx < 12 || rect.width <= 0 || rect.height <= 0) return;

    const baseX = selectedScreenshot.region?.x ?? monitors.find((m) => m.index === 1)?.left ?? 0;
    const baseY = selectedScreenshot.region?.y ?? monitors.find((m) => m.index === 1)?.top ?? 0;
    const scaleX = selectedScreenshot.width / rect.width;
    const scaleY = selectedScreenshot.height / rect.height;

    setRegion({
      x: Math.round(baseX + leftPx * scaleX),
      y: Math.round(baseY + topPx * scaleY),
      width: Math.max(32, Math.round(widthPx * scaleX)),
      height: Math.max(32, Math.round(heightPx * scaleY)),
    });
  }

  const selectionBoxStyle =
    dragStart && dragCurrent
      ? {
          left: Math.min(dragStart.x, dragCurrent.x),
          top: Math.min(dragStart.y, dragCurrent.y),
          width: Math.abs(dragCurrent.x - dragStart.x),
          height: Math.abs(dragCurrent.y - dragStart.y),
        }
      : null;

  const voiceAllowed = status?.permissions.screenshot_capture === "allow";

  return (
    <div className="flex flex-1 flex-col gap-4 overflow-y-auto pr-1">
      {/* Top Status & Controls Header */}
      <section className="rounded-2xl border border-cyan-500/20 bg-[#0a101e]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-[11px] uppercase tracking-[0.22em] text-cyan-400">
              Phase 9.1 – 9.6 • Vision, OCR, Detection, Webcam &amp; Memory
            </p>
            <h2 className="mt-1 flex items-center gap-2 text-lg font-semibold text-slate-100">
              <Eye className="h-5 w-5 text-cyan-300" />
              Vision, OCR &amp; Camera Intelligence
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-lg border border-slate-700 bg-slate-950/70 p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setActiveTab("screen")}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1 font-medium transition-colors ${
                  activeTab === "screen"
                    ? "bg-cyan-500/20 text-cyan-100"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Monitor className="h-3.5 w-3.5" />
                Screen Capture
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("documents")}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1 font-medium transition-colors ${
                  activeTab === "documents"
                    ? "bg-cyan-500/20 text-cyan-100"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <FileText className="h-3.5 w-3.5" />
                OCR &amp; Documents
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("images")}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1 font-medium transition-colors ${
                  activeTab === "images"
                    ? "bg-cyan-500/20 text-cyan-100"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <ImageIcon className="h-3.5 w-3.5" />
                Image Understanding
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("detection")}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1 font-medium transition-colors ${
                  activeTab === "detection"
                    ? "bg-cyan-500/20 text-cyan-100"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Scan className="h-3.5 w-3.5" />
                Object Detection
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("webcam")}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1 font-medium transition-colors ${
                  activeTab === "webcam"
                    ? "bg-cyan-500/20 text-cyan-100"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Video className="h-3.5 w-3.5" />
                Webcam Vision
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("memory")}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1 font-medium transition-colors ${
                  activeTab === "memory"
                    ? "bg-cyan-500/20 text-cyan-100"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <History className="h-3.5 w-3.5" />
                Visual Memory
              </button>
            </div>
            <button
              type="button"
              onClick={handleVerifyProvider}
              disabled={!backendConnected || verifying}
              className="flex items-center gap-1.5 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-45"
            >
              {verifying ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <RefreshCw className="h-3.5 w-3.5" />
              )}
              Verify Model
            </button>

            <button
              type="button"
              onClick={handleToggleCapturePermission}
              disabled={!backendConnected || !status}
              className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                voiceAllowed
                  ? "border-emerald-500/35 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                  : "border-amber-500/35 bg-amber-500/10 text-amber-200 hover:bg-amber-500/20"
              }`}
              title="Controls whether voice and chat screen queries can capture without re-prompting"
            >
              {voiceAllowed ? (
                <ShieldCheck className="h-3.5 w-3.5" />
              ) : (
                <ShieldAlert className="h-3.5 w-3.5" />
              )}
              Voice/Chat Screen Capture: {voiceAllowed ? "Allowed" : "Ask First"}
            </button>
          </div>
        </div>

        {/* Provider Summary Strip */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 px-3.5 py-2.5 text-xs">
            <span className="text-slate-400">Active Vision Model</span>
            <p className="mt-0.5 flex items-center gap-1.5 font-mono text-slate-100">
              {status?.provider.active_model ?? status?.provider.preferred_model ?? "Checking..."}
              {status?.provider.verified ? (
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
              ) : null}
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 px-3.5 py-2.5 text-xs">
            <span className="text-slate-400">Provider Status</span>
            <p className="mt-0.5 truncate text-slate-200">
              {status?.provider.note || (loading ? "Loading..." : "Not verified")}
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 px-3.5 py-2.5 text-xs">
            <span className="text-slate-400">Local Tesseract &amp; Stored Items</span>
            <p className="mt-0.5 text-slate-200">
              {screenshots.length} capture{screenshots.length === 1 ? "" : "s"} •{" "}
              {status?.document_count ?? 0} doc{status?.document_count === 1 ? "" : "s"} •{" "}
              Tesseract {status?.tesseract_available ? "Ready" : "Pending"}
            </p>
          </div>
        </div>

        {error && (
          <div className="mt-3 rounded-lg border border-rose-500/35 bg-rose-950/35 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}

        {activeTab === "screen" && (
          <>
            {/* Capture Modes Bar */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-4">
          <div className="flex flex-wrap items-center gap-2">
            {(
              [
                { id: "full", label: "Full Screen", icon: Monitor },
                { id: "window", label: "Active Window", icon: Camera },
                { id: "region", label: "Selected Region", icon: Crop },
              ] as const
            ).map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setMode(id)}
                className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                  mode === id
                    ? "border-cyan-400/50 bg-cyan-500/20 text-cyan-100"
                    : "border-slate-700 bg-slate-900/70 text-slate-300 hover:border-cyan-500/30"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            ))}

            <label className="ml-2 flex cursor-pointer items-center gap-1.5 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={autoAnalyze}
                onChange={(e) => setAutoAnalyze(e.target.checked)}
                className="accent-cyan-400"
              />
              Auto-analyze after capture
            </label>
          </div>

          <button
            type="button"
            onClick={() => void handleCapture(mode)}
            disabled={!backendConnected || capturing}
            className="flex items-center gap-2 rounded-lg bg-cyan-500/90 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-45"
          >
            {capturing ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Camera className="h-4 w-4" />
            )}
            {capturing
              ? "Capturing..."
              : `Capture ${mode === "full" ? "Desktop" : mode === "window" ? "Active Window" : "Region"}`}
          </button>
        </div>

        {/* Region Coordinates Picker */}
        {mode === "region" && (
          <div className="mt-3 rounded-xl border border-cyan-500/20 bg-slate-950/70 p-3 text-xs">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <span className="text-slate-300">
                Region Bounds (px) — edit coordinates or drag directly over a screenshot preview
              </span>
              {monitors.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {monitors.map((mon) => (
                    <button
                      key={mon.index}
                      type="button"
                      onClick={() => applyMonitorBounds(mon)}
                      className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300 hover:border-cyan-500/40"
                    >
                      {mon.is_virtual ? "All" : `Display ${mon.index}`} ({mon.width}×{mon.height})
                    </button>
                  ))}
                </div>
              )}
            </div>
            <div className="grid grid-cols-4 gap-2">
              {(["x", "y", "width", "height"] as const).map((field) => (
                <label key={field} className="flex flex-col gap-1 text-[11px] text-slate-400">
                  <span className="uppercase">{field}</span>
                  <input
                    type="number"
                    min={field === "width" || field === "height" ? 32 : -10000}
                    value={region[field]}
                    onChange={(e) =>
                      setRegion((prev) => ({
                        ...prev,
                        [field]: Number.parseInt(e.target.value || "0", 10) || 0,
                      }))
                    }
                    className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100 focus:border-cyan-400 focus:outline-none"
                  />
                </label>
              ))}
            </div>
          </div>
        )}
          </>
        )}
      </section>

      {activeTab === "documents" ? (
        <DocumentOcrPanel
          backendConnected={backendConnected}
          availableLanguages={status?.ocr_languages ?? ["eng"]}
          initialBundle={handoffDocBundle}
          onDocumentsChanged={(count) =>
            setStatus((prev) => (prev ? { ...prev, document_count: count } : prev))
          }
        />
      ) : activeTab === "images" ? (
        <ImageUnderstandingPanel
          backendConnected={backendConnected}
          screenshots={screenshots}
          onImagesChanged={(count) =>
            setStatus((prev) => (prev ? { ...prev, image_count: count } : prev))
          }
        />
      ) : activeTab === "detection" ? (
        <ObjectDetectionPanel backendConnected={backendConnected} screenshots={screenshots} />
      ) : activeTab === "webcam" ? (
        <WebcamVisionPanel backendConnected={backendConnected} />
      ) : activeTab === "memory" ? (
        <VisualMemoryPanel
          backendConnected={backendConnected}
          onMemoryCountChanged={(count) =>
            setStatus((prev) => (prev ? { ...prev, visual_memory_count: count } : prev))
          }
        />
      ) : (
        /* Main Split: Preview + VQA on left, History on right */
        <div className="grid flex-1 grid-cols-1 gap-4 lg:grid-cols-3">
          <section className="flex flex-col gap-3 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-100">
                Screenshot Preview &amp; Q&amp;A
              </h3>
              <div className="flex flex-wrap items-center gap-2">
                {selectedScreenshot && (
                  <>
                    <button
                      type="button"
                      disabled={extractingShotOcr}
                      onClick={() => void handleRunScreenshotOcr()}
                      className="flex items-center gap-1 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/20 disabled:opacity-45"
                    >
                      {extractingShotOcr ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <ScanText className="h-3 w-3" />
                      )}
                      Extract OCR Text
                    </button>
                    <span className="font-mono text-[11px] text-slate-400">
                      {selectedScreenshot.mode.toUpperCase()} • {selectedScreenshot.width}×
                      {selectedScreenshot.height} •{" "}
                      {Math.round(selectedScreenshot.size_bytes / 1024)} KB
                      {selectedScreenshot.window_title
                        ? ` • ${selectedScreenshot.window_title}`
                        : ""}
                    </span>
                  </>
                )}
              </div>
            </div>

          {selectedScreenshot ? (
            <div
              ref={previewContainerRef}
              onMouseDown={handlePreviewMouseDown}
              onMouseMove={handlePreviewMouseMove}
              onMouseUp={handlePreviewMouseUp}
              onMouseLeave={handlePreviewMouseUp}
              className={`relative overflow-hidden rounded-xl border border-slate-800 bg-slate-950 ${
                mode === "region" ? "cursor-crosshair select-none" : ""
              }`}
            >
              <img
                src={getScreenshotImageUrl(selectedScreenshot.id)}
                alt={`Captured ${selectedScreenshot.mode} screenshot`}
                draggable={false}
                className="max-h-[340px] w-full object-contain"
              />
              {selectionBoxStyle && (
                <div
                  style={selectionBoxStyle}
                  className="pointer-events-none absolute border-2 border-cyan-400 bg-cyan-400/15"
                />
              )}
            </div>
          ) : (
            <div className="flex h-56 flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/50 text-center text-xs text-slate-400">
              <Camera className="mb-2 h-6 w-6 text-slate-500" />
              Capture your screen, active window, or a region to preview and ask JARVIS about it.
            </div>
          )}

          {/* Quick Question Chips */}
          <div className="flex flex-wrap gap-1.5">
            {QUICK_SCREEN_PROMPTS.map((chip) => (
              <button
                key={chip}
                type="button"
                disabled={!selectedScreenshot || asking}
                onClick={() => void handleAsk(chip)}
                className="rounded-full border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-[11px] text-slate-300 hover:border-cyan-500/40 hover:text-cyan-200 disabled:opacity-40"
              >
                {chip}
              </button>
            ))}
          </div>

          <form onSubmit={handleAskSubmit} className="flex gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask about what is on this screen..."
              className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={!selectedScreenshot || asking || !question.trim()}
              className="flex items-center gap-1.5 rounded-xl bg-cyan-500/90 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-45"
            >
              {asking ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Send className="h-3.5 w-3.5" />
              )}
              Ask Vision AI
            </button>
          </form>

          {(selectedScreenshot?.last_answer || lastAnalysis) && (
            <div className="rounded-xl border border-cyan-500/20 bg-slate-950/85 p-3.5 text-xs">
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-cyan-300">
                <span className="flex items-center gap-1 font-medium">
                  <Sparkles className="h-3.5 w-3.5" />
                  Visual Answer ({lastAnalysis?.model_used ?? selectedScreenshot?.model_used ?? "vision"})
                </span>
                {lastAnalysis && (
                  <span className="font-mono text-slate-400">
                    {lastAnalysis.width}×{lastAnalysis.height} •{" "}
                    {Math.round(lastAnalysis.compressed_bytes / 1024)} KB sent •{" "}
                    {Math.round(lastAnalysis.latency_ms)} ms
                  </span>
                )}
              </div>
              <p className="whitespace-pre-wrap leading-relaxed text-slate-200">
                {lastAnalysis?.answer || selectedScreenshot?.last_answer}
              </p>
            </div>
          )}
        </section>

        {/* Screenshot History */}
        <section className="flex flex-col gap-3 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-100">Screenshot History</h3>
            {screenshots.length > 0 && (
              <button
                type="button"
                onClick={handleClearAll}
                className="flex items-center gap-1 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[11px] text-rose-200 hover:bg-rose-500/20"
              >
                <Trash2 className="h-3 w-3" />
                Clear All
              </button>
            )}
          </div>

          <div className="flex max-h-[460px] flex-col gap-2 overflow-y-auto pr-1">
            {screenshots.length === 0 ? (
              <p className="text-xs text-slate-400">No screenshots captured yet.</p>
            ) : (
              screenshots.map((shot) => {
                const isSelected = selectedScreenshot?.id === shot.id;
                return (
                  <div
                    key={shot.id}
                    className={`rounded-xl border p-2.5 transition-colors ${
                      isSelected
                        ? "border-cyan-400/50 bg-cyan-950/30"
                        : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => setSelectedId(shot.id)}
                        className="flex-1 text-left"
                      >
                        <div className="flex items-center gap-1.5 text-xs font-medium text-slate-100">
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] uppercase text-cyan-300">
                            {shot.mode}
                          </span>
                          <span>
                            {shot.width}×{shot.height}
                          </span>
                        </div>
                        <p className="mt-1 truncate text-[11px] text-slate-400">
                          {shot.window_title || shot.created_at}
                        </p>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDelete(shot.id)}
                        aria-label={`Delete screenshot ${shot.id}`}
                        className="rounded p-1.5 text-slate-400 hover:bg-rose-500/15 hover:text-rose-300"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
