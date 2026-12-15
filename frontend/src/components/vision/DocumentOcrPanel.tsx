import { DragEvent, FormEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronLeft,
  ChevronRight,
  Cloud,
  Copy,
  Download,
  FileText,
  Loader2,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import {
  analyzeDocument,
  clearDocuments,
  deleteDocument,
  fetchDocumentBundle,
  fetchDocuments,
  getDocumentPreviewUrl,
  uploadOcrDocument,
} from "../../services/api";
import type {
  DocumentAnalysisOutput,
  DocumentBundle,
  DocumentRecord,
  DocumentTaskType,
} from "../../types/jarvis";

const AI_TASK_ACTIONS: { task: DocumentTaskType; label: string }[] = [
  { task: "summarize", label: "Summarize" },
  { task: "key_points", label: "Key Points" },
  { task: "entities_dates", label: "Dates & Names" },
  { task: "topics", label: "Topics" },
  { task: "tables_numbers", label: "Tables & Numbers" },
  { task: "structured", label: "Structured Extract" },
];

interface DocumentOcrPanelProps {
  backendConnected: boolean;
  availableLanguages: string[];
  initialBundle?: DocumentBundle | null;
  onDocumentsChanged?: (count: number) => void;
}

export function DocumentOcrPanel({
  backendConnected,
  availableLanguages,
  initialBundle = null,
  onDocumentsChanged,
}: DocumentOcrPanelProps) {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [activeBundle, setActiveBundle] = useState<DocumentBundle | null>(initialBundle);
  const [pageNumber, setPageNumber] = useState(1);
  const [viewFullText, setViewFullText] = useState(false);
  const [language, setLanguage] = useState(availableLanguages[0] || "eng");
  const [preprocess, setPreprocess] = useState(true);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStage, setUploadStage] = useState("");
  const [analyzingTask, setAnalyzingTask] = useState<DocumentTaskType | null>(null);
  const [question, setQuestion] = useState("");
  const [lastAi, setLastAi] = useState<DocumentAnalysisOutput | null>(null);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const onDocumentsChangedRef = useRef(onDocumentsChanged);
  onDocumentsChangedRef.current = onDocumentsChanged;
  const activeBundleRef = useRef(activeBundle);
  activeBundleRef.current = activeBundle;

  useEffect(() => {
    onDocumentsChangedRef.current?.(documents.length);
  }, [documents.length]);

  const loadList = useCallback(async () => {
    try {
      const res = await fetchDocuments();
      setDocuments(res.documents);
      if (!activeBundleRef.current && res.documents.length > 0) {
        const bundle = await fetchDocumentBundle(res.documents[0].id);
        setActiveBundle(bundle);
        setPageNumber(1);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load documents.");
    }
  }, []);

  useEffect(() => {
    if (backendConnected) {
      void loadList();
    }
  }, [backendConnected, loadList]);

  useEffect(() => {
    if (initialBundle) {
      setActiveBundle(initialBundle);
      setPageNumber(1);
      setLastAi(null);
      setDocuments((prev) => [
        initialBundle.document,
        ...prev.filter((d) => d.id !== initialBundle.document.id),
      ]);
    }
  }, [initialBundle]);

  async function processFile(file: File) {
    setUploading(true);
    setError(null);
    setLastAi(null);
    setUploadStage(`Running local extraction & OCR on "${file.name}"...`);
    try {
      const bundle = await uploadOcrDocument(file, language, preprocess);
      setActiveBundle(bundle);
      setPageNumber(1);
      setDocuments((prev) => [
        bundle.document,
        ...prev.filter((d) => d.id !== bundle.document.id),
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Document upload or OCR failed.");
    } finally {
      setUploading(false);
      setUploadStage("");
    }
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file && backendConnected && !uploading) {
      void processFile(file);
    }
  }

  async function handleSelectDoc(docId: string) {
    setError(null);
    setLastAi(null);
    try {
      const bundle = await fetchDocumentBundle(docId);
      setActiveBundle(bundle);
      setPageNumber(1);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load extracted document.");
    }
  }

  async function handleAnalyze(task: DocumentTaskType, customQuestion = "") {
    if (!activeBundle || analyzingTask) return;
    setAnalyzingTask(task);
    setError(null);
    try {
      const res = await analyzeDocument(activeBundle.document.id, task, customQuestion);
      setLastAi(res.analysis);
      setActiveBundle((prev) => (prev ? { ...prev, document: res.document } : prev));
      setDocuments((prev) => prev.map((d) => (d.id === res.document.id ? res.document : d)));
      if (!res.analysis.success && res.analysis.error_message) {
        setError(res.analysis.error_message);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Groq document analysis failed.");
    } finally {
      setAnalyzingTask(null);
    }
  }

  function handleAskSubmit(e: FormEvent) {
    e.preventDefault();
    if (!question.trim()) return;
    void handleAnalyze("qa", question.trim());
  }

  async function handleDelete(docId: string) {
    setError(null);
    try {
      await deleteDocument(docId);
      const next = documents.filter((d) => d.id !== docId);
      setDocuments(next);
      onDocumentsChanged?.(next.length);
      if (activeBundle?.document.id === docId) {
        setLastAi(null);
        if (next[0]) {
          const nextBundle = await fetchDocumentBundle(next[0].id);
          setActiveBundle(nextBundle);
          setPageNumber(1);
        } else {
          setActiveBundle(null);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document.");
    }
  }

  async function handleClearAll() {
    setError(null);
    try {
      await clearDocuments();
      setDocuments([]);
      setActiveBundle(null);
      setLastAi(null);
      onDocumentsChanged?.(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear documents.");
    }
  }

  const currentPage =
    activeBundle?.pages.find((p) => p.page_number === pageNumber) ?? activeBundle?.pages[0] ?? null;
  const displayedText = viewFullText
    ? activeBundle?.full_text ?? ""
    : currentPage?.text ?? "";

  async function handleCopyText() {
    if (!displayedText) return;
    try {
      await navigator.clipboard.writeText(displayedText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setError("Clipboard access was unavailable.");
    }
  }

  function handleDownloadText() {
    if (!activeBundle || !activeBundle.full_text) return;
    const blob = new Blob([activeBundle.full_text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${activeBundle.document.filename.replace(/\.[^.]+$/, "")}_extracted.txt`;
    link.click();
    URL.revokeObjectURL(url);
  }

  function confidenceBadgeClass(conf: number): string {
    if (conf >= 80) return "border-emerald-500/35 bg-emerald-500/15 text-emerald-200";
    if (conf >= 60) return "border-amber-500/35 bg-amber-500/15 text-amber-200";
    return "border-rose-500/35 bg-rose-500/15 text-rose-200";
  }

  return (
    <div className="flex flex-1 flex-col gap-4">
      {/* Local Upload & OCR Controls */}
      <section className="rounded-2xl border border-cyan-500/20 bg-[#0a101e]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-xs text-emerald-200">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <span>
              Local-first OCR (Tesseract + PyMuPDF). Uploaded files stay on-device unless you click a{" "}
              <strong className="font-semibold text-cyan-200">Cloud AI</strong> button.
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs">
            <label className="flex items-center gap-1.5 text-slate-300">
              <span>Language</span>
              <select
                aria-label="OCR language"
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-slate-100 focus:border-cyan-400 focus:outline-none"
              >
                {(availableLanguages.length > 0 ? availableLanguages : ["eng"]).map((lang) => (
                  <option key={lang} value={lang}>
                    {lang}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex cursor-pointer items-center gap-1.5 text-slate-300">
              <input
                type="checkbox"
                checked={preprocess}
                onChange={(e) => setPreprocess(e.target.checked)}
                className="accent-cyan-400"
              />
              Auto-preprocess (rotate, denoise, contrast, deskew)
            </label>
          </div>
        </div>

        {/* Drag-and-Drop Zone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`mt-4 flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-5 text-center transition-colors ${
            dragging
              ? "border-cyan-400 bg-cyan-500/10"
              : "border-slate-700 bg-slate-950/55 hover:border-cyan-500/40"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.png,.jpg,.jpeg,.bmp,.tif,.tiff"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void processFile(file);
              e.target.value = "";
            }}
          />
          {uploading ? (
            <div className="flex items-center gap-2 text-xs text-cyan-200">
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>{uploadStage}</span>
            </div>
          ) : (
            <>
              <Upload className="mb-2 h-6 w-6 text-cyan-300" />
              <p className="text-xs font-medium text-slate-200">
                Drag and drop a PDF, scanned page, or image (PNG, JPG, BMP, TIFF)
              </p>
              <p className="mt-1 text-[11px] text-slate-400">
                Max 20 MB • Max 25 PDF pages • MIME &amp; signature validated
              </p>
              <button
                type="button"
                disabled={!backendConnected}
                onClick={() => fileInputRef.current?.click()}
                className="mt-3 rounded-lg bg-cyan-500/90 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-45"
              >
                Upload Document or Image
              </button>
            </>
          )}
        </div>

        {error && (
          <div className="mt-3 rounded-lg border border-rose-500/35 bg-rose-950/35 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}
      </section>

      {/* Main Split: Preview + Extracted Text + Cloud Q&A (left 2 cols) | Document History (right 1 col) */}
      <div className="grid flex-1 grid-cols-1 gap-4 lg:grid-cols-3">
        <section className="flex flex-col gap-3 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-2">
          {activeBundle ? (
            <>
              {/* Metadata & Confidence Header */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                    <FileText className="h-4 w-4 text-cyan-300" />
                    {activeBundle.document.filename}
                  </h3>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    {activeBundle.document.extraction_summary} •{" "}
                    {activeBundle.document.total_words} words
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-[11px]">
                  {currentPage && (
                    <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono uppercase text-cyan-300">
                      {currentPage.extraction_method}
                    </span>
                  )}
                  <span
                    className={`rounded border px-2 py-0.5 font-mono ${confidenceBadgeClass(
                      currentPage?.mean_confidence ?? activeBundle.document.mean_confidence
                    )}`}
                  >
                    Confidence:{" "}
                    {(currentPage?.mean_confidence ?? activeBundle.document.mean_confidence).toFixed(
                      1
                    )}
                    %
                  </span>
                </div>
              </div>

              {/* Warnings for low-confidence or blank pages */}
              {activeBundle.document.warnings.length > 0 && (
                <div className="flex items-start gap-2 rounded-xl border border-amber-500/30 bg-amber-950/25 px-3 py-2 text-[11px] text-amber-200">
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                  <div>{activeBundle.document.warnings.slice(0, 3).join(" | ")}</div>
                </div>
              )}

              {/* Preview + Extracted Text Split */}
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {/* Page Preview + Pagination */}
                <div className="flex flex-col gap-2">
                  <div className="flex items-center justify-between text-[11px] text-slate-400">
                    <span>Preview</span>
                    {activeBundle.document.page_count > 1 && (
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={pageNumber <= 1}
                          onClick={() => setPageNumber((p) => Math.max(1, p - 1))}
                          aria-label="Previous page"
                          className="rounded border border-slate-700 bg-slate-900 p-1 text-slate-200 disabled:opacity-35"
                        >
                          <ChevronLeft className="h-3.5 w-3.5" />
                        </button>
                        <span className="font-mono">
                          Page {pageNumber} / {activeBundle.document.page_count}
                        </span>
                        <button
                          type="button"
                          disabled={pageNumber >= activeBundle.document.page_count}
                          onClick={() =>
                            setPageNumber((p) =>
                              Math.min(activeBundle.document.page_count, p + 1)
                            )
                          }
                          aria-label="Next page"
                          className="rounded border border-slate-700 bg-slate-900 p-1 text-slate-200 disabled:opacity-35"
                        >
                          <ChevronRight className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    )}
                  </div>
                  <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                    <img
                      src={getDocumentPreviewUrl(activeBundle.document.id, pageNumber)}
                      alt={`Preview of ${activeBundle.document.filename} page ${pageNumber}`}
                      className="max-h-[280px] w-full object-contain"
                    />
                  </div>
                </div>

                {/* Extracted Raw Text Viewer */}
                <div className="flex flex-col gap-2">
                  <div className="flex flex-wrap items-center justify-between gap-1.5 text-[11px]">
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => setViewFullText(false)}
                        className={`rounded px-2 py-0.5 ${
                          !viewFullText
                            ? "bg-cyan-500/20 text-cyan-200"
                            : "text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        Page {pageNumber}
                      </button>
                      {activeBundle.document.page_count > 1 && (
                        <button
                          type="button"
                          onClick={() => setViewFullText(true)}
                          className={`rounded px-2 py-0.5 ${
                            viewFullText
                              ? "bg-cyan-500/20 text-cyan-200"
                              : "text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          All Pages
                        </button>
                      )}
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={!displayedText}
                        onClick={() => void handleCopyText()}
                        className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-slate-200 hover:border-cyan-500/40 disabled:opacity-40"
                      >
                        {copied ? (
                          <Check className="h-3 w-3 text-emerald-400" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                        {copied ? "Copied" : "Copy Text"}
                      </button>
                      <button
                        type="button"
                        disabled={!activeBundle.full_text}
                        onClick={handleDownloadText}
                        className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-slate-200 hover:border-cyan-500/40 disabled:opacity-40"
                      >
                        <Download className="h-3 w-3" />
                        Download .txt
                      </button>
                    </div>
                  </div>
                  <textarea
                    readOnly
                    aria-label="Extracted text"
                    value={displayedText || "[No readable text extracted on this page.]"}
                    className="h-[280px] w-full resize-none rounded-xl border border-slate-800 bg-slate-950 p-3 font-mono text-xs leading-relaxed text-slate-200 focus:outline-none"
                  />
                </div>
              </div>

              {/* Explicit Cloud AI Document Understanding */}
              <div className="border-t border-slate-800/80 pt-3">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <span className="flex items-center gap-1.5 text-xs font-medium text-cyan-200">
                    <Cloud className="h-3.5 w-3.5 text-cyan-400" />
                    Document Intelligence (sends extracted text to Groq only when clicked)
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {AI_TASK_ACTIONS.map(({ task, label }) => (
                    <button
                      key={task}
                      type="button"
                      disabled={Boolean(analyzingTask) || !activeBundle.full_text}
                      onClick={() => void handleAnalyze(task)}
                      className="flex items-center gap-1 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-[11px] font-medium text-cyan-100 hover:bg-cyan-500/20 disabled:opacity-40"
                    >
                      {analyzingTask === task ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <Sparkles className="h-3 w-3" />
                      )}
                      {label}
                    </button>
                  ))}
                </div>

                <form onSubmit={handleAskSubmit} className="mt-2.5 flex gap-2">
                  <input
                    type="text"
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    placeholder="Ask a question about this document..."
                    className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={
                      Boolean(analyzingTask) || !question.trim() || !activeBundle.full_text
                    }
                    className="flex items-center gap-1.5 rounded-xl bg-cyan-500/90 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-45"
                  >
                    {analyzingTask === "qa" ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Send className="h-3.5 w-3.5" />
                    )}
                    Ask Document
                  </button>
                </form>

                {(lastAi?.answer || activeBundle.document.last_ai_answer) && (
                  <div className="mt-3 rounded-xl border border-cyan-500/20 bg-slate-950/90 p-3.5 text-xs">
                    <div className="mb-1.5 flex items-center justify-between text-[11px] text-cyan-300">
                      <span className="flex items-center gap-1 font-medium">
                        <Sparkles className="h-3.5 w-3.5" />
                        AI Interpretation ({lastAi?.model_used ?? activeBundle.document.last_ai_model})
                      </span>
                      {lastAi && (
                        <span className="font-mono text-slate-400">
                          {lastAi.sent_chars} chars analyzed{lastAi.truncated ? " (truncated)" : ""}
                        </span>
                      )}
                    </div>
                    <p className="whitespace-pre-wrap leading-relaxed text-slate-200">
                      {lastAi?.answer || activeBundle.document.last_ai_answer}
                    </p>
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/50 text-center text-xs text-slate-400">
              <FileText className="mb-2 h-6 w-6 text-slate-500" />
              Upload a PDF or image above, or click &quot;Extract OCR Text&quot; on any screenshot.
            </div>
          )}
        </section>

        {/* Document History */}
        <section className="flex flex-col gap-3 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-100">Document History</h3>
            {documents.length > 0 && (
              <button
                type="button"
                onClick={() => void handleClearAll()}
                className="flex items-center gap-1 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[11px] text-rose-200 hover:bg-rose-500/20"
              >
                <Trash2 className="h-3 w-3" />
                Clear All
              </button>
            )}
          </div>

          <div className="flex max-h-[520px] flex-col gap-2 overflow-y-auto pr-1">
            {documents.length === 0 ? (
              <p className="text-xs text-slate-400">No documents processed yet.</p>
            ) : (
              documents.map((doc) => {
                const isSelected = activeBundle?.document.id === doc.id;
                return (
                  <div
                    key={doc.id}
                    className={`rounded-xl border p-2.5 transition-colors ${
                      isSelected
                        ? "border-cyan-400/50 bg-cyan-950/30"
                        : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => void handleSelectDoc(doc.id)}
                        className="min-w-0 flex-1 text-left"
                      >
                        <p className="truncate text-xs font-medium text-slate-100">
                          {doc.filename}
                        </p>
                        <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[10px] text-slate-400">
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono uppercase text-cyan-300">
                            {doc.source_type}
                          </span>
                          <span>{doc.page_count}p</span>
                          <span>{doc.total_words}w</span>
                          <span>{doc.mean_confidence.toFixed(0)}%</span>
                        </div>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDelete(doc.id)}
                        aria-label={`Delete document ${doc.filename}`}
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
    </div>
  );
}
