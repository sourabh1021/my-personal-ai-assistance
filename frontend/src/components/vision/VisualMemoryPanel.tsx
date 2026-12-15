import { FormEvent, useCallback, useEffect, useState } from "react";
import {
  BookmarkCheck,
  Clock,
  GitCompare,
  History,
  Loader2,
  Search,
  Send,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import {
  clearVisualMemorySession,
  compareVisualMemoryItems,
  deleteVisualMemoryItem,
  fetchVisualMemory,
  followUpVisualMemory,
  getApiBaseUrl,
  saveVisualMemoryToLongTerm,
} from "../../services/api";
import type { VisualContextItem } from "../../types/jarvis";

interface VisualMemoryPanelProps {
  backendConnected: boolean;
  onMemoryCountChanged?: (count: number) => void;
}

const SOURCE_LABELS: Record<VisualContextItem["source_type"], string> = {
  screenshot: "Screenshot",
  uploaded_image: "Uploaded Image",
  document_ocr: "Document OCR",
  object_detection: "Object Detection",
  scene_recognition: "Scene Recognition",
  webcam_snapshot: "Webcam Snapshot",
};

export function VisualMemoryPanel({
  backendConnected,
  onMemoryCountChanged,
}: VisualMemoryPanelProps) {
  const [items, setItems] = useState<VisualContextItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [compareId, setCompareId] = useState<string>("");
  const [searchQuery, setSearchQuery] = useState("");
  const [loading, setLoading] = useState(false);

  const [followUpQuestion, setFollowUpQuestion] = useState("");
  const [useVisionReinspect, setUseVisionReinspect] = useState(false);
  const [asking, setAsking] = useState(false);
  const [followUpAnswer, setFollowUpAnswer] = useState<{
    answer: string;
    modelUsed: string;
    usedVision: boolean;
  } | null>(null);

  const [compareQuestion, setCompareQuestion] = useState(
    "What changed or differs between these two visuals?"
  );
  const [comparing, setComparing] = useState(false);
  const [compareAnswer, setCompareAnswer] = useState<string | null>(null);

  const [saveNote, setSaveNote] = useState("");
  const [saveCategory, setSaveCategory] = useState<
    "fact" | "project" | "workflow" | "preference" | "personal" | "general"
  >("fact");
  const [savingMemory, setSavingMemory] = useState(false);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const selectedItem = items.find((i) => i.id === selectedId) ?? items[0] ?? null;

  const loadItems = useCallback(
    async (queryOverride?: string) => {
      if (!backendConnected) return;
      setLoading(true);
      setError(null);
      try {
        const res = await fetchVisualMemory({
          q: queryOverride ?? searchQuery,
        });
        setItems(res.items);
        onMemoryCountChanged?.(res.items.length);
        if (res.items.length > 0 && (!selectedId || !res.items.some((x) => x.id === selectedId))) {
          setSelectedId(res.items[0].id);
        } else if (res.items.length === 0) {
          setSelectedId(null);
        }
        const other = res.items.find((x) => x.id !== (selectedId ?? res.items[0]?.id));
        if (other && !compareId) {
          setCompareId(other.id);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load visual memory.");
      } finally {
        setLoading(false);
      }
    },
    [backendConnected, compareId, onMemoryCountChanged, searchQuery, selectedId]
  );

  useEffect(() => {
    void loadItems("");
  }, [backendConnected]); // eslint-disable-line react-hooks/exhaustive-deps

  async function handleSearch(e: FormEvent) {
    e.preventDefault();
    await loadItems(searchQuery);
  }

  async function handleFollowUp(e: FormEvent) {
    e.preventDefault();
    if (!selectedItem || !followUpQuestion.trim() || asking) return;
    setAsking(true);
    setError(null);
    setStatusNotice(null);
    try {
      const res = await followUpVisualMemory(selectedItem.id, {
        question: followUpQuestion.trim(),
        use_vision: useVisionReinspect,
        user_confirmed: useVisionReinspect,
      });
      setFollowUpAnswer({
        answer: res.answer,
        modelUsed: res.model_used,
        usedVision: res.used_vision_model,
      });
      setItems((prev) => prev.map((it) => (it.id === res.item.id ? res.item : it)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Follow-up analysis failed.");
    } finally {
      setAsking(false);
    }
  }

  async function handleCompare() {
    if (!selectedItem || !compareId || selectedItem.id === compareId || comparing) return;
    setComparing(true);
    setError(null);
    setStatusNotice(null);
    try {
      const res = await compareVisualMemoryItems({
        primary_item_id: selectedItem.id,
        secondary_item_id: compareId,
        question: compareQuestion.trim() || "Compare these two visuals.",
        user_confirmed: true,
      });
      setCompareAnswer(res.answer);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Visual comparison failed.");
    } finally {
      setComparing(false);
    }
  }

  async function handleSaveToLongTerm() {
    if (!selectedItem || savingMemory) return;
    setSavingMemory(true);
    setError(null);
    setStatusNotice(null);
    try {
      const res = await saveVisualMemoryToLongTerm(selectedItem.id, {
        custom_note: saveNote.trim(),
        category: saveCategory,
        user_confirmed: true,
      });
      setItems((prev) => prev.map((it) => (it.id === res.item.id ? res.item : it)));
      setSaveNote("");
      setStatusNotice(
        `Saved text summary to permanent Long-Term Memory (#${res.memory.id}). No image file was copied.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save summary to memory.");
    } finally {
      setSavingMemory(false);
    }
  }

  async function handleDeleteItem(itemId: string) {
    setError(null);
    setStatusNotice(null);
    try {
      await deleteVisualMemoryItem(itemId);
      const next = items.filter((it) => it.id !== itemId);
      setItems(next);
      onMemoryCountChanged?.(next.length);
      if (selectedId === itemId) {
        setSelectedId(next[0]?.id ?? null);
        setFollowUpAnswer(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete visual memory item.");
    }
  }

  async function handleClearSession() {
    setError(null);
    setStatusNotice(null);
    try {
      const res = await clearVisualMemorySession();
      setItems([]);
      setSelectedId(null);
      setFollowUpAnswer(null);
      setCompareAnswer(null);
      onMemoryCountChanged?.(0);
      setStatusNotice(
        `Cleared ${res.cleared} temporary visual session item(s). Permanent conversations and saved memories were kept.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear visual session.");
    }
  }

  const baseUrl = getApiBaseUrl();
  const compareCandidates = items.filter((it) => it.id !== selectedItem?.id);

  return (
    <div className="flex flex-col gap-4">
      {/* Top Toolbar */}
      <section className="rounded-2xl border border-cyan-500/20 bg-[#0a101e]/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <History className="h-4 w-4 text-cyan-300" />
              Session Visual Memory &amp; Multimodal Context
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Temporary session visual context auto-expires cleanly. Raw webcam frames are never
              stored silently; only explicitly confirmed summaries enter Long-Term Memory.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <form onSubmit={(e) => void handleSearch(e)} className="flex items-center gap-1.5">
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search visual memory..."
                className="rounded-lg border border-slate-700 bg-slate-950/80 px-3 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
              <button
                type="submit"
                disabled={!backendConnected || loading}
                className="flex items-center gap-1 rounded-lg border border-cyan-500/35 bg-cyan-500/15 px-3 py-1.5 text-xs text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-45"
              >
                <Search className="h-3.5 w-3.5" />
                Search
              </button>
            </form>
            {items.length > 0 && (
              <button
                type="button"
                onClick={() => void handleClearSession()}
                className="flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-1.5 text-xs text-rose-200 hover:bg-rose-500/20"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear Visual Session
              </button>
            )}
          </div>
        </div>

        {error && (
          <div className="mt-3 rounded-lg border border-rose-500/35 bg-rose-950/35 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}
        {statusNotice && (
          <div className="mt-3 rounded-lg border border-emerald-500/35 bg-emerald-950/35 px-3 py-2 text-xs text-emerald-200">
            {statusNotice}
          </div>
        )}
      </section>

      {/* Main Split: Session List (Left) & Provenance / Follow-Up / Consent Save (Right) */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-4">
          <div className="mb-3 flex items-center justify-between">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Recent Visual Context ({items.length})
            </h4>
            {loading && <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-300" />}
          </div>
          {items.length === 0 ? (
            <p className="text-xs text-slate-400">
              No temporary visual context items in this session yet. Capture a screenshot, upload a
              document/image, or run object detection to build context.
            </p>
          ) : (
            <div className="flex max-h-[540px] flex-col gap-2 overflow-y-auto pr-1">
              {items.map((item) => {
                const isSelected = selectedItem?.id === item.id;
                return (
                  <div
                    key={item.id}
                    className={`rounded-xl border p-2.5 transition-colors ${
                      isSelected
                        ? "border-cyan-400/50 bg-cyan-950/30"
                        : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-start gap-2.5">
                      {item.thumbnail_url ? (
                        <img
                          src={`${baseUrl}${item.thumbnail_url}`}
                          alt={item.title || SOURCE_LABELS[item.source_type]}
                          className="h-12 w-12 shrink-0 rounded-lg border border-slate-700 object-cover bg-slate-900"
                        />
                      ) : (
                        <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg border border-slate-800 bg-slate-900 text-[10px] text-slate-400">
                          META
                        </div>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedId(item.id);
                          setFollowUpAnswer(null);
                          setCompareAnswer(null);
                        }}
                        className="min-w-0 flex-1 text-left"
                      >
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-cyan-300">
                            {SOURCE_LABELS[item.source_type]}
                          </span>
                          {item.saved_to_long_term ? (
                            <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
                              <BookmarkCheck className="h-2.5 w-2.5" />
                              Saved
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-200">
                              <Clock className="h-2.5 w-2.5" />
                              Temporary
                            </span>
                          )}
                        </div>
                        <p className="mt-1 truncate text-xs font-medium text-slate-100">
                          {item.title || SOURCE_LABELS[item.source_type]}
                        </p>
                        <p className="mt-0.5 truncate text-[10px] text-slate-400">
                          {item.created_at}
                        </p>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDeleteItem(item.id)}
                        aria-label={`Delete visual context ${item.id}`}
                        className="rounded p-1 text-slate-400 hover:bg-rose-500/15 hover:text-rose-300"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        <section className="flex flex-col gap-4 rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-2">
          {!selectedItem ? (
            <p className="text-xs text-slate-400">
              Select a visual session item on the left to inspect its provenance, ask follow-up
              questions, compare it with another visual, or save a text summary to memory.
            </p>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                <div>
                  <h4 className="text-sm font-semibold text-slate-100">
                    {selectedItem.title || SOURCE_LABELS[selectedItem.source_type]}
                  </h4>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    {selectedItem.width > 0
                      ? `${selectedItem.width}×${selectedItem.height} • `
                      : ""}
                    Expires: {selectedItem.expires_at}
                  </p>
                </div>
                <span
                  className={`rounded-full px-2.5 py-1 text-[11px] font-medium ${
                    selectedItem.saved_to_long_term
                      ? "border border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                      : "border border-amber-500/40 bg-amber-500/10 text-amber-200"
                  }`}
                >
                  {selectedItem.saved_to_long_term
                    ? `Summary Saved to Memory (#${selectedItem.saved_memory_id})`
                    : "Temporary Session Only"}
                </span>
              </div>

              {/* Provenance Breakdown */}
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2 text-xs">
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <p className="font-semibold text-cyan-300">Observed Telemetry &amp; Local OCR</p>
                  <div className="mt-2 space-y-1.5 text-slate-300">
                    {selectedItem.object_summary && (
                      <p>
                        <span className="text-slate-400">Detected Objects:</span>{" "}
                        {selectedItem.object_summary}
                      </p>
                    )}
                    {selectedItem.scene_category && (
                      <p>
                        <span className="text-slate-400">Local Scene:</span>{" "}
                        {selectedItem.scene_category}
                        {selectedItem.scene_confidence !== null
                          ? ` (${(selectedItem.scene_confidence * 100).toFixed(0)}%)`
                          : ""}
                      </p>
                    )}
                    {selectedItem.ocr_summary ? (
                      <div>
                        <span className="text-slate-400">
                          Direct OCR Text
                          {selectedItem.ocr_confidence !== null
                            ? ` (${selectedItem.ocr_confidence.toFixed(0)}%)`
                            : ""}
                          :
                        </span>
                        <p className="mt-1 max-h-24 overflow-y-auto whitespace-pre-wrap rounded bg-slate-900/90 p-2 font-mono text-[11px] text-slate-200">
                          {selectedItem.ocr_summary}
                        </p>
                      </div>
                    ) : (
                      !selectedItem.object_summary &&
                      !selectedItem.scene_category && (
                        <p className="text-slate-500">No local OCR/object telemetry recorded yet.</p>
                      )
                    )}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <p className="font-semibold text-indigo-300">AI Interpretation Summary</p>
                  {selectedItem.user_question && (
                    <p className="mt-1 text-[11px] text-slate-400">
                      Last Question: {selectedItem.user_question}
                    </p>
                  )}
                  <p className="mt-2 max-h-32 overflow-y-auto whitespace-pre-wrap text-slate-200">
                    {selectedItem.analysis_summary ||
                      "No AI summary generated yet. Ask a follow-up question below."}
                  </p>
                </div>
              </div>

              {/* Follow-up Question */}
              <form
                onSubmit={(e) => void handleFollowUp(e)}
                className="rounded-xl border border-cyan-500/20 bg-slate-950/60 p-3"
              >
                <p className="mb-2 text-xs font-semibold text-slate-200">
                  Follow-up Question About This Visual
                </p>
                <div className="flex flex-wrap gap-2">
                  <input
                    type="text"
                    value={followUpQuestion}
                    onChange={(e) => setFollowUpQuestion(e.target.value)}
                    placeholder="Ask a follow-up question (e.g. What is next to the laptop?)"
                    className="min-w-[220px] flex-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={!backendConnected || asking || !followUpQuestion.trim()}
                    className="flex items-center gap-1.5 rounded-lg bg-cyan-500/90 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-45"
                  >
                    {asking ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
                    Ask Follow-Up
                  </button>
                </div>
                <label className="mt-2 flex cursor-pointer items-center gap-2 text-[11px] text-slate-400">
                  <input
                    type="checkbox"
                    checked={useVisionReinspect}
                    onChange={(e) => setUseVisionReinspect(e.target.checked)}
                    className="accent-cyan-400"
                  />
                  Re-inspect raw image pixels via cloud VLM (requires confirmation; otherwise uses
                  stored session metadata)
                </label>
                {followUpAnswer && (
                  <div className="mt-3 rounded-lg border border-cyan-500/25 bg-slate-900/80 p-3 text-xs text-slate-100">
                    <p className="mb-1 text-[10px] uppercase tracking-wider text-cyan-300">
                      Answer ({followUpAnswer.modelUsed}
                      {followUpAnswer.usedVision ? " • cloud pixels" : " • grounded metadata"})
                    </p>
                    <p className="whitespace-pre-wrap">{followUpAnswer.answer}</p>
                  </div>
                )}
              </form>

              {/* Compare with another session item */}
              {compareCandidates.length > 0 && (
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs">
                  <p className="mb-2 flex items-center gap-1.5 font-semibold text-slate-200">
                    <GitCompare className="h-3.5 w-3.5 text-cyan-300" />
                    Compare With Earlier Visual
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <select
                      value={compareId}
                      onChange={(e) => setCompareId(e.target.value)}
                      className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                    >
                      {compareCandidates.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.title || SOURCE_LABELS[c.source_type]} ({c.created_at})
                        </option>
                      ))}
                    </select>
                    <input
                      type="text"
                      value={compareQuestion}
                      onChange={(e) => setCompareQuestion(e.target.value)}
                      className="min-w-[180px] flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => void handleCompare()}
                      disabled={comparing || !compareId}
                      className="rounded-lg border border-cyan-500/35 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-45"
                    >
                      {comparing ? "Comparing..." : "Compare"}
                    </button>
                  </div>
                  {compareAnswer && (
                    <div className="mt-2 whitespace-pre-wrap rounded-lg border border-slate-800 bg-slate-900/90 p-2.5 text-slate-200">
                      {compareAnswer}
                    </div>
                  )}
                </div>
              )}

              {/* Explicit Consent Promotion to Long-Term Memory */}
              <div className="rounded-xl border border-emerald-500/20 bg-emerald-950/10 p-3 text-xs">
                <p className="flex items-center gap-1.5 font-semibold text-emerald-200">
                  <ShieldCheck className="h-4 w-4 text-emerald-300" />
                  Save Visual Summary to Long-Term Memory (Explicit Consent)
                </p>
                <p className="mt-1 text-[11px] text-slate-400">
                  Saves only the text summary and optional note into your Memory Manager. Raw images
                  and webcam frames are never persisted permanently.
                </p>
                <div className="mt-2 flex flex-wrap gap-2">
                  <select
                    value={saveCategory}
                    onChange={(e) =>
                      setSaveCategory(
                        e.target.value as
                          | "fact"
                          | "project"
                          | "workflow"
                          | "preference"
                          | "personal"
                          | "general"
                      )
                    }
                    className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100"
                  >
                    <option value="fact">Fact</option>
                    <option value="project">Project</option>
                    <option value="workflow">Workflow</option>
                    <option value="preference">Preference</option>
                    <option value="personal">Personal</option>
                    <option value="general">General</option>
                  </select>
                  <input
                    type="text"
                    value={saveNote}
                    onChange={(e) => setSaveNote(e.target.value)}
                    placeholder="Optional note to include with saved visual summary..."
                    className="min-w-[200px] flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 focus:border-emerald-400 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => void handleSaveToLongTerm()}
                    disabled={savingMemory || selectedItem.saved_to_long_term}
                    className="rounded-lg bg-emerald-500/85 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-45"
                  >
                    {selectedItem.saved_to_long_term
                      ? "Already Saved"
                      : savingMemory
                        ? "Saving..."
                        : "Save Summary to Memory"}
                  </button>
                </div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
