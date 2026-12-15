import { useCallback, useEffect, useRef, useState } from "react";
import {
  Box,
  Cloud,
  Cpu,
  Eraser,
  Loader2,
  MapPin,
  Scan,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import {
  analyzeObjectDetection,
  clearDetectionHistory,
  deleteDetectionResult,
  fetchDetectionHistory,
  fetchDetectionStatus,
  fetchUnderstandingImages,
  getDetectionPreviewUrl,
  getScreenshotImageUrl,
  getUnderstandingImagePreviewUrl,
  uploadUnderstandingImage,
} from "../../services/api";
import type {
  DetectionAnalyzeResponse,
  DetectionDevice,
  DetectionRecord,
  DetectionStatusResponse,
  ScreenshotRecord,
  StoredImageRecord,
} from "../../types/jarvis";

type InputSource =
  | { kind: "image"; record: StoredImageRecord }
  | { kind: "screenshot"; record: ScreenshotRecord };

interface ObjectDetectionPanelProps {
  backendConnected: boolean;
  screenshots: ScreenshotRecord[];
}

export function ObjectDetectionPanel({
  backendConnected,
  screenshots,
}: ObjectDetectionPanelProps) {
  const [detStatus, setDetStatus] = useState<DetectionStatusResponse | null>(null);
  const [images, setImages] = useState<StoredImageRecord[]>([]);
  const [history, setHistory] = useState<DetectionRecord[]>([]);
  const [selectedSource, setSelectedSource] = useState<InputSource | null>(null);
  const [confidence, setConfidence] = useState(0.4);
  const [classFilterText, setClassFilterText] = useState("");
  const [device, setDevice] = useState<DetectionDevice>("auto");
  const [includeVlm, setIncludeVlm] = useState(false);
  const [result, setResult] = useState<DetectionAnalyzeResponse | null>(null);
  const [selectedObjectIdx, setSelectedObjectIdx] = useState<number | null>(null);
  const [uploading, setUploading] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const selectedSourceRef = useRef(selectedSource);
  selectedSourceRef.current = selectedSource;

  const loadDetectionState = useCallback(async () => {
    try {
      const [stRes, imgsRes, histRes] = await Promise.all([
        fetchDetectionStatus(),
        fetchUnderstandingImages(),
        fetchDetectionHistory(),
      ]);
      setDetStatus(stRes);
      setImages(imgsRes.images);
      setHistory(histRes.results);
      if (!selectedSourceRef.current && imgsRes.images.length > 0) {
        setSelectedSource({ kind: "image", record: imgsRes.images[0] });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load object detection status.");
    }
  }, []);

  useEffect(() => {
    if (backendConnected) {
      void loadDetectionState();
    }
  }, [backendConnected, loadDetectionState]);

  async function handleUpload(file: File) {
    setUploading(true);
    setError(null);
    try {
      const res = await uploadUnderstandingImage(file);
      setImages((prev) => [res.image, ...prev.filter((i) => i.id !== res.image.id)]);
      setSelectedSource({ kind: "image", record: res.image });
      setResult(null);
      setSelectedObjectIdx(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upload image.");
    } finally {
      setUploading(false);
    }
  }

  async function handleRunDetection() {
    if (!selectedSource || running) return;
    setRunning(true);
    setError(null);
    setSelectedObjectIdx(null);
    const classFilter = classFilterText
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const res = await analyzeObjectDetection({
        image_id: selectedSource.kind === "image" ? selectedSource.record.id : undefined,
        screenshot_id:
          selectedSource.kind === "screenshot" ? selectedSource.record.id : undefined,
        confidence_threshold: confidence,
        class_filter: classFilter,
        device,
        include_scene: true,
        include_vlm_summary: includeVlm,
        user_confirmed: includeVlm,
      });
      setResult(res);
      setHistory((prev) => [res.detection, ...prev.filter((r) => r.id !== res.detection.id)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Object detection failed.");
    } finally {
      setRunning(false);
    }
  }

  async function handleDeleteRun(id: string) {
    setError(null);
    try {
      await deleteDetectionResult(id);
      setHistory((prev) => prev.filter((item) => item.id !== id));
      if (result?.detection.id === id) {
        setResult(null);
        setSelectedObjectIdx(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete detection run.");
    }
  }

  async function handleClearHistory() {
    setError(null);
    try {
      await clearDetectionHistory();
      setHistory([]);
      setResult(null);
      setSelectedObjectIdx(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear detection history.");
    }
  }

  function handleClearSelection() {
    setSelectedSource(null);
    setResult(null);
    setSelectedObjectIdx(null);
    setError(null);
  }

  const rawPreviewUrl = selectedSource
    ? selectedSource.kind === "image"
      ? getUnderstandingImagePreviewUrl(selectedSource.record.id)
      : getScreenshotImageUrl(selectedSource.record.id)
    : "";

  const activeBox =
    result?.detection.detections.find((d) => d.object_index === selectedObjectIdx) ?? null;

  return (
    <div className="flex flex-1 flex-col gap-4">
      {/* Model Status, Privacy & Detection Controls */}
      <section className="rounded-2xl border border-cyan-500/20 bg-[#0a101e]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-xs text-emerald-200">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <span>
              Local ONNX inference ({detStatus?.detection.model_name ?? "yolox_s"} +{" "}
              {detStatus?.scene.model_name ?? "resnet18_places365"}). No cloud upload unless{" "}
              <strong className="font-semibold text-cyan-200">AI Interpretation</strong> is checked.
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-cyan-300">
              <Cpu className="h-3.5 w-3.5" />
              {result?.detection.execution_provider ??
                detStatus?.detection.preferred_execution_provider ??
                "Checking..."}
            </span>
            <button
              type="button"
              onClick={handleClearSelection}
              className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-300 hover:border-cyan-500/40"
            >
              <Eraser className="h-3.5 w-3.5" />
              Clear
            </button>
          </div>
        </div>

        {/* Input Source & Parameters Bar */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={fileInputRef}
              aria-label="Upload detection image"
              type="file"
              accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleUpload(file);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              disabled={!backendConnected || uploading}
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-100 hover:bg-slate-700 disabled:opacity-45"
            >
              {uploading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Upload className="h-3.5 w-3.5 text-cyan-300" />
              )}
              Upload Image
            </button>

            {screenshots.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setSelectedSource({ kind: "screenshot", record: screenshots[0] });
                  setResult(null);
                  setSelectedObjectIdx(null);
                }}
                className="rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20"
              >
                Use Latest Screenshot
              </button>
            )}
          </div>

          <label className="flex flex-col gap-1 text-[11px] text-slate-300">
            <span>Confidence Threshold: {Math.round(confidence * 100)}%</span>
            <input
              aria-label="Confidence threshold"
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={confidence}
              onChange={(e) => setConfidence(Number.parseFloat(e.target.value))}
              className="accent-cyan-400"
            />
          </label>

          <label className="flex flex-col gap-1 text-[11px] text-slate-300">
            <span>Class Filter (optional, comma-separated)</span>
            <input
              type="text"
              value={classFilterText}
              onChange={(e) => setClassFilterText(e.target.value)}
              placeholder="e.g. person, chair, laptop"
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </label>

          <div className="flex items-end justify-between gap-2">
            <label className="flex flex-col gap-1 text-[11px] text-slate-300">
              <span>Device</span>
              <select
                aria-label="Execution device"
                value={device}
                onChange={(e) => setDevice(e.target.value as DetectionDevice)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
              >
                <option value="auto">Auto (GPU/CPU)</option>
                <option value="gpu">GPU Only</option>
                <option value="cpu">CPU Only</option>
              </select>
            </label>

            <button
              type="button"
              disabled={!backendConnected || !selectedSource || running}
              onClick={() => void handleRunDetection()}
              className="flex items-center gap-1.5 rounded-lg bg-cyan-500/90 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-45"
            >
              {running ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Scan className="h-4 w-4" />
              )}
              {running ? "Detecting..." : "Detect Objects"}
            </button>
          </div>
        </div>

        {/* Select existing uploaded image + optional Cloud AI Interpretation opt-in */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-3 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-slate-400">Saved Images:</span>
            {images.length === 0 ? (
              <span className="text-slate-500">None yet</span>
            ) : (
              <select
                aria-label="Select existing image"
                value={selectedSource?.kind === "image" ? selectedSource.record.id : ""}
                onChange={(e) => {
                  const found = images.find((img) => img.id === e.target.value);
                  if (found) {
                    setSelectedSource({ kind: "image", record: found });
                    setResult(null);
                    setSelectedObjectIdx(null);
                  }
                }}
                className="max-w-[240px] rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-100 focus:border-cyan-400 focus:outline-none"
              >
                <option value="">-- Select uploaded image --</option>
                {images.map((img) => (
                  <option key={img.id} value={img.id}>
                    {img.filename} ({img.width}×{img.height})
                  </option>
                ))}
              </select>
            )}
          </div>

          <label className="flex cursor-pointer items-center gap-1.5 text-slate-300">
            <input
              type="checkbox"
              checked={includeVlm}
              onChange={(e) => setIncludeVlm(e.target.checked)}
              className="accent-cyan-400"
            />
            Also request Groq Cloud AI Interpretation (optional)
          </label>
        </div>

        {error && (
          <div className="mt-3 rounded-lg border border-rose-500/35 bg-rose-950/35 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}
      </section>

      {/* Main Split: Annotated Preview + Combined Analysis (2 cols) | Objects, Counts & History (1 col) */}
      <div className="grid flex-1 grid-cols-1 gap-4 lg:grid-cols-3">
        <section className="flex flex-col gap-3 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-100">
              {result ? "Annotated Detection Preview" : "Input Image Preview"}
            </h3>
            {result && (
              <span className="font-mono text-[11px] text-cyan-300">
                {result.detection.total_count} object(s) • {result.detection.inference_ms} ms •{" "}
                {result.detection.execution_provider}
              </span>
            )}
          </div>

          {result ? (
            <div className="flex justify-center overflow-hidden rounded-xl border border-slate-800 bg-slate-950 p-1">
              <div className="relative inline-block">
                <img
                  src={getDetectionPreviewUrl(result.detection.id)}
                  alt="Annotated object detection preview"
                  className="max-h-[360px] w-auto object-contain"
                />
                {activeBox && (
                  <div
                    data-testid="highlighted-bbox"
                    style={{
                      left: `${activeBox.normalized_xyxy[0] * 100}%`,
                      top: `${activeBox.normalized_xyxy[1] * 100}%`,
                      width: `${Math.max(0.01, activeBox.normalized_xyxy[2] - activeBox.normalized_xyxy[0]) * 100}%`,
                      height: `${Math.max(0.01, activeBox.normalized_xyxy[3] - activeBox.normalized_xyxy[1]) * 100}%`,
                    }}
                    className="pointer-events-none absolute border-4 border-amber-300 bg-amber-300/15 shadow-[0_0_16px_rgba(252,211,77,0.75)]"
                  />
                )}
              </div>
            </div>
          ) : rawPreviewUrl ? (
            <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
              <img
                src={rawPreviewUrl}
                alt="Selected image for detection"
                className="max-h-[340px] w-full object-contain"
              />
            </div>
          ) : (
            <div className="flex h-56 flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/50 text-xs text-slate-400">
              <Box className="mb-2 h-6 w-6 text-slate-500" />
              Upload an image, select one, or use your latest screenshot to run local detection.
            </div>
          )}

          {/* Clearly Separated Local Scene Recognition vs Cloud AI Interpretation */}
          {result?.scene && (
            <div className="rounded-xl border border-emerald-500/25 bg-slate-950/85 p-3.5 text-xs">
              <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-[11px] text-emerald-300">
                <span className="flex items-center gap-1.5 font-semibold">
                  <MapPin className="h-3.5 w-3.5" />
                  Local Scene Classification ({result.scene.model_name})
                </span>
                <span className="font-mono text-slate-400">
                  {result.scene.execution_provider || "local"} • {result.scene.inference_ms} ms
                </span>
              </div>
              <p className="font-semibold text-slate-100">
                {result.scene.primary_scene}
                {result.scene.confidence !== null
                  ? ` (${(result.scene.confidence * 100).toFixed(1)}%)`
                  : ""}
                {result.scene.uncertain ? " — Uncertain" : ""}
              </p>
              <p className="mt-1 text-slate-300">{result.scene.explanation}</p>
              {result.scene.secondary_categories.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {result.scene.secondary_categories.slice(0, 4).map((cand) => (
                    <span
                      key={cand.raw_label}
                      className="rounded border border-slate-800 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300"
                    >
                      {cand.category} ({(cand.confidence * 100).toFixed(1)}%)
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {result?.ai_interpretation && (
            <div className="rounded-xl border border-cyan-500/25 bg-slate-950/90 p-3.5 text-xs">
              <div className="mb-1 flex items-center justify-between text-[11px] text-cyan-300">
                <span className="flex items-center gap-1.5 font-semibold">
                  <Cloud className="h-3.5 w-3.5" />
                  Cloud AI Interpretation ({result.ai_interpretation.model_used ?? "Groq Vision"})
                </span>
                <span className="font-mono text-slate-400">
                  {Math.round(result.ai_interpretation.latency_ms)} ms
                </span>
              </div>
              <p className="whitespace-pre-wrap leading-relaxed text-slate-200">
                {result.ai_interpretation.raw_answer || result.ai_interpretation.error_message}
              </p>
            </div>
          )}
        </section>

        {/* Object Counts, Clickable Bounding Box List & Detection History */}
        <section className="flex flex-col gap-3 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-100">
              <Sparkles className="h-4 w-4 text-cyan-300" />
              Detected Objects &amp; Counts
            </h3>
            {history.length > 0 && (
              <button
                type="button"
                onClick={() => void handleClearHistory()}
                className="flex items-center gap-1 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[11px] text-rose-200 hover:bg-rose-500/20"
              >
                <Trash2 className="h-3 w-3" />
                Clear History
              </button>
            )}
          </div>

          {result && (
            <>
              {/* Category Count Summary */}
              <div className="flex flex-wrap gap-1.5">
                {Object.keys(result.detection.counts_by_class).length === 0 ? (
                  <span className="text-xs text-slate-400">
                    No objects met the {Math.round(result.detection.confidence_threshold * 100)}%
                    threshold.
                  </span>
                ) : (
                  Object.entries(result.detection.counts_by_class).map(([cls, count]) => (
                    <span
                      key={cls}
                      className="rounded-full border border-cyan-500/35 bg-cyan-500/15 px-2.5 py-0.5 text-[11px] font-medium text-cyan-100"
                    >
                      {cls}: {count}
                    </span>
                  ))
                )}
              </div>

              {/* Clickable Object Detections */}
              <div className="flex max-h-[260px] flex-col gap-1.5 overflow-y-auto pr-1">
                {result.detection.detections.map((box) => {
                  const isActive = selectedObjectIdx === box.object_index;
                  return (
                    <button
                      key={box.object_index}
                      type="button"
                      onClick={() =>
                        setSelectedObjectIdx((prev) =>
                          prev === box.object_index ? null : box.object_index
                        )
                      }
                      className={`rounded-xl border p-2 text-left text-xs transition-colors ${
                        isActive
                          ? "border-amber-400/70 bg-amber-950/30"
                          : "border-slate-800 bg-slate-950/60 hover:border-cyan-500/40"
                      }`}
                    >
                      <div className="flex items-center justify-between font-medium text-slate-100">
                        <span>
                          #{box.object_index} {box.class_name}
                        </span>
                        <span className="font-mono text-cyan-300">
                          {(box.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      <p className="mt-0.5 font-mono text-[10px] text-slate-400">
                        box: [{box.bbox_xyxy.join(", ")}] ({box.width}×{box.height})
                      </p>
                    </button>
                  );
                })}
              </div>
            </>
          )}

          {/* Detection History */}
          <div className="mt-1 border-t border-slate-800/80 pt-3">
            <h4 className="mb-2 text-xs font-medium text-slate-400">Detection History</h4>
            <div className="flex max-h-[190px] flex-col gap-1.5 overflow-y-auto pr-1">
              {history.length === 0 ? (
                <p className="text-xs text-slate-500">No detections saved yet.</p>
              ) : (
                history.map((item) => (
                  <div
                    key={item.id}
                    className="flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/50 px-2.5 py-1.5 text-[11px]"
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setResult({ detection: item, scene: null, ai_interpretation: null });
                        setSelectedObjectIdx(null);
                      }}
                      className="min-w-0 flex-1 text-left"
                    >
                      <p className="truncate font-medium text-slate-200">{item.source_name}</p>
                      <p className="font-mono text-[10px] text-slate-400">
                        {item.total_count} obj • {item.inference_ms} ms
                      </p>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleDeleteRun(item.id)}
                      aria-label={`Delete detection ${item.id}`}
                      className="rounded p-1 text-slate-400 hover:bg-rose-500/15 hover:text-rose-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
