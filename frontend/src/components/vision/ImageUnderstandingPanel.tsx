import { DragEvent, FormEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Box,
  Check,
  Cloud,
  Columns2,
  Copy,
  Eraser,
  Eye,
  Image as ImageIcon,
  Loader2,
  MapPin,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import {
  analyzeUnderstandingImage,
  askUnderstandingImage,
  clearUnderstandingImages,
  compareUnderstandingImages,
  deleteUnderstandingImage,
  fetchUnderstandingImages,
  getScreenshotImageUrl,
  getUnderstandingImagePreviewUrl,
  uploadUnderstandingImage,
} from "../../services/api";
import type {
  ImageAnalysisMode,
  ImageUnderstandingOutput,
  ScreenshotRecord,
  StoredImageRecord,
} from "../../types/jarvis";

type ImageSourceSlot =
  | { kind: "image"; record: StoredImageRecord }
  | { kind: "screenshot"; record: ScreenshotRecord };

interface ImageUnderstandingPanelProps {
  backendConnected: boolean;
  screenshots: ScreenshotRecord[];
  onImagesChanged?: (count: number) => void;
}

export function ImageUnderstandingPanel({
  backendConnected,
  screenshots,
  onImagesChanged,
}: ImageUnderstandingPanelProps) {
  const [images, setImages] = useState<StoredImageRecord[]>([]);
  const [primarySlot, setPrimarySlot] = useState<ImageSourceSlot | null>(null);
  const [secondarySlot, setSecondarySlot] = useState<ImageSourceSlot | null>(null);
  const [draggingPrimary, setDraggingPrimary] = useState(false);
  const [draggingSecondary, setDraggingSecondary] = useState(false);
  const [uploadingSlot, setUploadingSlot] = useState<"primary" | "secondary" | null>(null);
  const [runningMode, setRunningMode] = useState<ImageAnalysisMode | null>(null);
  const [question, setQuestion] = useState("");
  const [compareQuestion, setCompareQuestion] = useState(
    "What changed or differs between Image 1 and Image 2?"
  );
  const [analysis, setAnalysis] = useState<ImageUnderstandingOutput | null>(null);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const primaryInputRef = useRef<HTMLInputElement | null>(null);
  const secondaryInputRef = useRef<HTMLInputElement | null>(null);
  const onImagesChangedRef = useRef(onImagesChanged);
  onImagesChangedRef.current = onImagesChanged;
  const primarySlotRef = useRef(primarySlot);
  primarySlotRef.current = primarySlot;

  useEffect(() => {
    onImagesChangedRef.current?.(images.length);
  }, [images.length]);

  const loadImages = useCallback(async () => {
    try {
      const res = await fetchUnderstandingImages();
      setImages(res.images);
      if (!primarySlotRef.current && res.images.length > 0) {
        setPrimarySlot({ kind: "image", record: res.images[0] });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load uploaded images.");
    }
  }, []);

  useEffect(() => {
    if (backendConnected) {
      void loadImages();
    }
  }, [backendConnected, loadImages]);

  async function handleUpload(file: File, target: "primary" | "secondary") {
    setUploadingSlot(target);
    setError(null);
    try {
      const res = await uploadUnderstandingImage(file);
      setImages((prev) => [res.image, ...prev.filter((i) => i.id !== res.image.id)]);
      if (target === "primary") {
        setPrimarySlot({ kind: "image", record: res.image });
        setAnalysis(null);
      } else {
        setSecondarySlot({ kind: "image", record: res.image });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Image validation or upload failed.");
    } finally {
      setUploadingSlot(null);
    }
  }

  function handleDrop(e: DragEvent<HTMLDivElement>, target: "primary" | "secondary") {
    e.preventDefault();
    if (target === "primary") setDraggingPrimary(false);
    else setDraggingSecondary(false);
    const file = e.dataTransfer.files?.[0];
    if (file && backendConnected && !uploadingSlot) {
      void handleUpload(file, target);
    }
  }

  function resolvePreviewUrl(slot: ImageSourceSlot | null): string {
    if (!slot) return "";
    return slot.kind === "image"
      ? getUnderstandingImagePreviewUrl(slot.record.id)
      : getScreenshotImageUrl(slot.record.id);
  }

  async function handleRunMode(mode: Exclude<ImageAnalysisMode, "compare" | "qa">) {
    if (!primarySlot || runningMode) return;
    setRunningMode(mode);
    setError(null);
    try {
      const res = await analyzeUnderstandingImage({
        image_id: primarySlot.kind === "image" ? primarySlot.record.id : undefined,
        screenshot_id: primarySlot.kind === "screenshot" ? primarySlot.record.id : undefined,
        mode,
        question: question.trim() || undefined,
        user_confirmed: true,
      });
      setAnalysis(res.analysis);
      if (res.image) {
        const updated = res.image;
        setImages((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
      }
      if (!res.analysis.success && res.analysis.error_message) {
        setError(res.analysis.error_message);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Image analysis failed.");
    } finally {
      setRunningMode(null);
    }
  }

  async function handleAskSubmit(e: FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!primarySlot || !q || runningMode) return;
    setRunningMode("qa");
    setError(null);
    try {
      const res = await askUnderstandingImage({
        image_id: primarySlot.kind === "image" ? primarySlot.record.id : undefined,
        screenshot_id: primarySlot.kind === "screenshot" ? primarySlot.record.id : undefined,
        question: q,
        user_confirmed: true,
      });
      setAnalysis(res.analysis);
      if (!res.analysis.success && res.analysis.error_message) {
        setError(res.analysis.error_message);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Visual question answering failed.");
    } finally {
      setRunningMode(null);
    }
  }

  async function handleCompare() {
    if (!primarySlot || !secondarySlot || runningMode) return;
    setRunningMode("compare");
    setError(null);
    try {
      const res = await compareUnderstandingImages({
        primary_image_id: primarySlot.kind === "image" ? primarySlot.record.id : undefined,
        primary_screenshot_id:
          primarySlot.kind === "screenshot" ? primarySlot.record.id : undefined,
        secondary_image_id: secondarySlot.kind === "image" ? secondarySlot.record.id : undefined,
        secondary_screenshot_id:
          secondarySlot.kind === "screenshot" ? secondarySlot.record.id : undefined,
        question: compareQuestion.trim() || "Compare these two images.",
        user_confirmed: true,
      });
      setAnalysis(res.analysis);
      if (!res.analysis.success && res.analysis.error_message) {
        setError(res.analysis.error_message);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Image comparison failed.");
    } finally {
      setRunningMode(null);
    }
  }

  async function handleCopyResults() {
    if (!analysis?.raw_answer) return;
    try {
      await navigator.clipboard.writeText(analysis.raw_answer);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setError("Clipboard copy failed.");
    }
  }

  function handleClearSelection() {
    setPrimarySlot(null);
    setSecondarySlot(null);
    setAnalysis(null);
    setQuestion("");
    setError(null);
  }

  async function handleDeleteImage(id: string) {
    setError(null);
    try {
      await deleteUnderstandingImage(id);
      const remaining = images.filter((img) => img.id !== id);
      setImages(remaining);
      if (primarySlot?.kind === "image" && primarySlot.record.id === id) {
        setPrimarySlot(remaining[0] ? { kind: "image", record: remaining[0] } : null);
        setAnalysis(null);
      }
      if (secondarySlot?.kind === "image" && secondarySlot.record.id === id) {
        setSecondarySlot(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete image.");
    }
  }

  async function handleClearAllImages() {
    setError(null);
    try {
      await clearUnderstandingImages();
      setImages([]);
      if (primarySlot?.kind === "image") setPrimarySlot(null);
      if (secondarySlot?.kind === "image") setSecondarySlot(null);
      setAnalysis(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear uploaded images.");
    }
  }

  const slotInfoText = (slot: ImageSourceSlot) =>
    slot.kind === "image"
      ? `${slot.record.filename} • ${slot.record.width}×${slot.record.height} • ${slot.record.format_name} • ${Math.round(slot.record.size_bytes / 1024)} KB`
      : `Screenshot (${slot.record.mode}) • ${slot.record.width}×${slot.record.height} • ${Math.round(slot.record.size_bytes / 1024)} KB`;

  return (
    <div className="flex flex-1 flex-col gap-4">
      {/* Privacy & Upload Header */}
      <section className="rounded-2xl border border-cyan-500/20 bg-[#0a101e]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-xs text-emerald-200">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <span>
              Local validation first (PNG, JPG, WEBP, BMP, TIFF up to 15 MB). Images are only sent
              to <strong className="font-semibold text-cyan-200">Groq Vision</strong> when you
              click an analysis button.
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {screenshots.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setPrimarySlot({ kind: "screenshot", record: screenshots[0] });
                  setAnalysis(null);
                }}
                className="rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20"
              >
                Use Latest Screenshot
              </button>
            )}
            <button
              type="button"
              onClick={handleClearSelection}
              className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1 text-xs text-slate-300 hover:border-cyan-500/40"
            >
              <Eraser className="h-3.5 w-3.5" />
              Clear Selection
            </button>
          </div>
        </div>

        {/* Upload Dropzones: Primary + Optional Second Image for Comparison */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDraggingPrimary(true);
            }}
            onDragLeave={() => setDraggingPrimary(false)}
            onDrop={(e) => handleDrop(e, "primary")}
            className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-4 text-center transition-colors ${
              draggingPrimary
                ? "border-cyan-400 bg-cyan-500/10"
                : "border-slate-700 bg-slate-950/60 hover:border-cyan-500/40"
            }`}
          >
            <input
              ref={primaryInputRef}
              aria-label="Upload primary image"
              type="file"
              accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleUpload(file, "primary");
                e.target.value = "";
              }}
            />
            {uploadingSlot === "primary" ? (
              <span className="flex items-center gap-2 text-xs text-cyan-200">
                <Loader2 className="h-4 w-4 animate-spin" />
                Validating image...
              </span>
            ) : (
              <>
                <Upload className="mb-1.5 h-5 w-5 text-cyan-300" />
                <p className="text-xs font-medium text-slate-200">
                  Primary Image (drop PNG, JPG, WEBP, BMP, TIFF)
                </p>
                <button
                  type="button"
                  disabled={!backendConnected}
                  onClick={() => primaryInputRef.current?.click()}
                  className="mt-2 rounded-lg bg-cyan-500/90 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-45"
                >
                  Upload Image
                </button>
              </>
            )}
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDraggingSecondary(true);
            }}
            onDragLeave={() => setDraggingSecondary(false)}
            onDrop={(e) => handleDrop(e, "secondary")}
            className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-4 text-center transition-colors ${
              draggingSecondary
                ? "border-cyan-400 bg-cyan-500/10"
                : "border-slate-700 bg-slate-950/60 hover:border-cyan-500/40"
            }`}
          >
            <input
              ref={secondaryInputRef}
              aria-label="Upload comparison image"
              type="file"
              accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleUpload(file, "secondary");
                e.target.value = "";
              }}
            />
            {uploadingSlot === "secondary" ? (
              <span className="flex items-center gap-2 text-xs text-cyan-200">
                <Loader2 className="h-4 w-4 animate-spin" />
                Validating comparison image...
              </span>
            ) : (
              <>
                <Columns2 className="mb-1.5 h-5 w-5 text-cyan-300" />
                <p className="text-xs font-medium text-slate-200">
                  Second Image (optional — for side-by-side comparison)
                </p>
                <button
                  type="button"
                  disabled={!backendConnected}
                  onClick={() => secondaryInputRef.current?.click()}
                  className="mt-2 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3.5 py-1.5 text-xs font-medium text-cyan-100 hover:bg-cyan-500/25 disabled:opacity-45"
                >
                  Upload Second Image
                </button>
              </>
            )}
          </div>
        </div>

        {error && (
          <div className="mt-3 rounded-lg border border-rose-500/35 bg-rose-950/35 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}
      </section>

      {/* Main Split: Preview + Analysis Actions + Results (2 cols) | Saved Images Gallery (1 col) */}
      <div className="grid flex-1 grid-cols-1 gap-4 lg:grid-cols-3">
        <section className="flex flex-col gap-3 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-2">
          {/* Preview Row */}
          <div
            className={`grid gap-3 ${secondarySlot ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1"}`}
          >
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span className="font-medium text-slate-300">Primary Image</span>
                {primarySlot && <span className="truncate font-mono">{slotInfoText(primarySlot)}</span>}
              </div>
              {primarySlot ? (
                <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                  <img
                    src={resolvePreviewUrl(primarySlot)}
                    alt="Primary image preview"
                    className="max-h-[280px] w-full object-contain"
                  />
                </div>
              ) : (
                <div className="flex h-48 flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/50 text-xs text-slate-400">
                  <ImageIcon className="mb-2 h-6 w-6 text-slate-500" />
                  Upload an image or pick a screenshot to analyze.
                </div>
              )}
            </div>

            {secondarySlot && (
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-[11px] text-slate-400">
                  <span className="font-medium text-slate-300">Comparison Image (Image 2)</span>
                  <span className="truncate font-mono">{slotInfoText(secondarySlot)}</span>
                </div>
                <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                  <img
                    src={resolvePreviewUrl(secondarySlot)}
                    alt="Comparison image preview"
                    className="max-h-[280px] w-full object-contain"
                  />
                </div>
              </div>
            )}
          </div>

          {/* Primary Analysis Actions */}
          <div className="flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-3">
            <button
              type="button"
              disabled={!primarySlot || Boolean(runningMode)}
              onClick={() => void handleRunMode("describe")}
              className="flex items-center gap-1.5 rounded-lg bg-cyan-500/90 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-45"
            >
              {runningMode === "describe" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              Analyze Image
            </button>

            <button
              type="button"
              disabled={!primarySlot || Boolean(runningMode)}
              onClick={() => void handleRunMode("describe")}
              className="flex items-center gap-1 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-1.5 text-xs text-cyan-100 hover:bg-cyan-500/20 disabled:opacity-45"
            >
              <Eye className="h-3.5 w-3.5" />
              Describe Image
            </button>

            <button
              type="button"
              disabled={!primarySlot || Boolean(runningMode)}
              onClick={() => void handleRunMode("objects")}
              className="flex items-center gap-1 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-1.5 text-xs text-cyan-100 hover:bg-cyan-500/20 disabled:opacity-45"
            >
              {runningMode === "objects" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Box className="h-3.5 w-3.5" />
              )}
              Identify Objects
            </button>

            <button
              type="button"
              disabled={!primarySlot || Boolean(runningMode)}
              onClick={() => void handleRunMode("scene")}
              className="flex items-center gap-1 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-1.5 text-xs text-cyan-100 hover:bg-cyan-500/20 disabled:opacity-45"
            >
              {runningMode === "scene" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <MapPin className="h-3.5 w-3.5" />
              )}
              Understand Scene
            </button>

            <button
              type="button"
              disabled={!primarySlot || Boolean(runningMode)}
              onClick={() => void handleRunMode("chart_diagram")}
              className="flex items-center gap-1 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-1.5 text-xs text-cyan-100 hover:bg-cyan-500/20 disabled:opacity-45"
            >
              {runningMode === "chart_diagram" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <BarChart3 className="h-3.5 w-3.5" />
              )}
              Explain Chart / Diagram
            </button>
          </div>

          {/* Ask Custom Question */}
          <form onSubmit={handleAskSubmit} className="flex gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a question about this image (e.g. 'What objects are on the table?')"
              className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={!primarySlot || Boolean(runningMode) || !question.trim()}
              className="flex items-center gap-1.5 rounded-xl bg-cyan-500/90 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-45"
            >
              {runningMode === "qa" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Send className="h-3.5 w-3.5" />
              )}
              Ask Question
            </button>
          </form>

          {/* Image Comparison Controls */}
          <div className="rounded-xl border border-slate-800 bg-slate-950/65 p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="flex items-center gap-1.5 font-medium text-cyan-200">
                <Columns2 className="h-3.5 w-3.5" />
                Compare Two Images
              </span>
              <span className="text-[11px] text-slate-400">
                {primarySlot && secondarySlot
                  ? "Both slots ready"
                  : "Upload or select a 2nd image from gallery to compare"}
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              <input
                type="text"
                aria-label="Comparison prompt"
                value={compareQuestion}
                onChange={(e) => setCompareQuestion(e.target.value)}
                className="min-w-[220px] flex-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
              <button
                type="button"
                disabled={!primarySlot || !secondarySlot || Boolean(runningMode)}
                onClick={() => void handleCompare()}
                className="flex items-center gap-1.5 rounded-lg border border-cyan-400/50 bg-cyan-500/20 px-3.5 py-1.5 text-xs font-semibold text-cyan-100 hover:bg-cyan-500/30 disabled:opacity-40"
              >
                {runningMode === "compare" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Columns2 className="h-3.5 w-3.5" />
                )}
                Compare Images
              </button>
            </div>
          </div>

          {/* Structured Results Panel */}
          {analysis && (
            <div className="rounded-xl border border-cyan-500/25 bg-slate-950/90 p-4 text-xs">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 font-semibold text-cyan-300">
                  <Cloud className="h-3.5 w-3.5" />
                  {analysis.mode.replace("_", " ").toUpperCase()} ({analysis.model_used ?? "vision"})
                </span>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[11px] text-slate-400">
                    {Math.round(analysis.compressed_bytes / 1024)} KB • {Math.round(analysis.latency_ms)} ms
                  </span>
                  <button
                    type="button"
                    disabled={!analysis.raw_answer}
                    onClick={() => void handleCopyResults()}
                    className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-200 hover:border-cyan-500/40"
                  >
                    {copied ? (
                      <Check className="h-3 w-3 text-emerald-400" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    {copied ? "Copied" : "Copy Results"}
                  </button>
                </div>
              </div>

              {analysis.objects.length > 0 && (
                <div className="mb-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {analysis.objects.map((obj, idx) => (
                    <div
                      key={`${obj.name}-${idx}`}
                      className="rounded-lg border border-slate-800 bg-slate-900/75 p-2.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-cyan-200">{obj.name}</span>
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                          {obj.location}
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] text-slate-300">{obj.description}</p>
                      {obj.confidence !== null && (
                        <p className="mt-1 font-mono text-[10px] text-emerald-300">
                          Confidence: {Math.round(obj.confidence * 100)}%
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              )}

              <p className="whitespace-pre-wrap leading-relaxed text-slate-200">
                {analysis.raw_answer || analysis.summary}
              </p>
            </div>
          )}
        </section>

        {/* Uploaded Images & Screenshots Picker Gallery */}
        <section className="flex flex-col gap-3 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-100">Image Library</h3>
            {images.length > 0 && (
              <button
                type="button"
                onClick={() => void handleClearAllImages()}
                className="flex items-center gap-1 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[11px] text-rose-200 hover:bg-rose-500/20"
              >
                <Trash2 className="h-3 w-3" />
                Clear Images
              </button>
            )}
          </div>

          <div className="flex max-h-[540px] flex-col gap-2 overflow-y-auto pr-1">
            {images.length === 0 && screenshots.length === 0 ? (
              <p className="text-xs text-slate-400">No uploaded images or screenshots yet.</p>
            ) : (
              <>
                {images.map((img) => {
                  const isPrimary =
                    primarySlot?.kind === "image" && primarySlot.record.id === img.id;
                  const isSecondary =
                    secondarySlot?.kind === "image" && secondarySlot.record.id === img.id;
                  return (
                    <div
                      key={img.id}
                      className={`rounded-xl border p-2.5 transition-colors ${
                        isPrimary
                          ? "border-cyan-400/60 bg-cyan-950/30"
                          : isSecondary
                            ? "border-emerald-400/50 bg-emerald-950/20"
                            : "border-slate-800 bg-slate-950/60"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0 flex-1">
                          <p className="truncate text-xs font-medium text-slate-100">
                            {img.filename}
                          </p>
                          <p className="mt-0.5 text-[10px] text-slate-400">
                            {img.width}×{img.height} • {img.format_name}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => void handleDeleteImage(img.id)}
                          aria-label={`Delete image ${img.filename}`}
                          className="rounded p-1 text-slate-400 hover:bg-rose-500/15 hover:text-rose-300"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                      <div className="mt-2 flex gap-1.5">
                        <button
                          type="button"
                          onClick={() => {
                            setPrimarySlot({ kind: "image", record: img });
                            setAnalysis(null);
                          }}
                          className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-cyan-200 hover:border-cyan-500/50"
                        >
                          Set Primary
                        </button>
                        <button
                          type="button"
                          onClick={() => setSecondarySlot({ kind: "image", record: img })}
                          className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-emerald-200 hover:border-emerald-500/50"
                        >
                          Set Image 2
                        </button>
                      </div>
                    </div>
                  );
                })}

                {screenshots.slice(0, 6).map((shot) => (
                  <div
                    key={shot.id}
                    className="rounded-xl border border-slate-800 bg-slate-950/50 p-2.5"
                  >
                    <p className="truncate text-xs font-medium text-slate-200">
                      Screenshot ({shot.mode})
                    </p>
                    <p className="mt-0.5 truncate text-[10px] text-slate-400">
                      {shot.width}×{shot.height} • {shot.window_title || shot.created_at}
                    </p>
                    <div className="mt-2 flex gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          setPrimarySlot({ kind: "screenshot", record: shot });
                          setAnalysis(null);
                        }}
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-cyan-200 hover:border-cyan-500/50"
                      >
                        Set Primary
                      </button>
                      <button
                        type="button"
                        onClick={() => setSecondarySlot({ kind: "screenshot", record: shot })}
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-emerald-200 hover:border-emerald-500/50"
                      >
                        Set Image 2
                      </button>
                    </div>
                  </div>
                ))}
              </>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
