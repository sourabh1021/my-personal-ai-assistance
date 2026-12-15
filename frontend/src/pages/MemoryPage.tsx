import { FormEvent, useEffect, useState } from "react";
import { Check, Edit3, Plus, Search, Trash2, X } from "lucide-react";
import { deleteMemory, fetchMemories, saveMemory, updateMemory } from "../services/api";
import type { MemoryCategory, MemoryItem } from "../types/jarvis";

const CATEGORIES: MemoryCategory[] = [
  "fact",
  "project",
  "preference",
  "personal",
  "workflow",
  "general",
];

export function MemoryPage() {
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [query, setQuery] = useState("");
  const [filterCategory, setFilterCategory] = useState<MemoryCategory | "">("");

  const [newContent, setNewContent] = useState("");
  const [newCategory, setNewCategory] = useState<MemoryCategory>("fact");
  const [consentChecked, setConsentChecked] = useState(true);

  const [editingId, setEditingId] = useState<number | null>(null);
  const [editContent, setEditContent] = useState("");
  const [editCategory, setEditCategory] = useState<MemoryCategory>("fact");

  const [error, setError] = useState<string | null>(null);

  async function loadMemories(q = query, cat = filterCategory) {
    setError(null);
    try {
      const res = await fetchMemories(q, cat);
      setMemories(res.memories);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load memories");
    }
  }

  useEffect(() => {
    void loadMemories("", "");
  }, []);

  async function handleSave(e: FormEvent) {
    e.preventDefault();
    const trimmed = newContent.trim();
    if (!trimmed) return;
    if (!consentChecked) {
      setError("Explicit user consent is required to save long-term memory.");
      return;
    }
    setError(null);
    try {
      await saveMemory({
        content: trimmed,
        category: newCategory,
        consent_given: true,
      });
      setNewContent("");
      await loadMemories();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save memory");
    }
  }

  async function handleUpdateSave(id: number) {
    const trimmed = editContent.trim();
    if (!trimmed) return;
    setError(null);
    try {
      await updateMemory(id, { content: trimmed, category: editCategory });
      setEditingId(null);
      await loadMemories();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update memory");
    }
  }

  async function handleDelete(id: number) {
    setError(null);
    try {
      await deleteMemory(id);
      await loadMemories();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete memory");
    }
  }

  return (
    <div className="grid flex-1 grid-cols-1 gap-5 overflow-hidden lg:grid-cols-12">
      {/* Save Memory Form */}
      <section className="flex flex-col rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-4">
        <h2 className="text-sm font-semibold tracking-wide text-slate-100">Save Long-Term Memory</h2>
        <p className="mt-1 text-xs text-slate-400">
          Only explicitly consented memories are persisted in SQLite for AI context retrieval.
        </p>

        <form onSubmit={(e) => void handleSave(e)} className="mt-4 space-y-3">
          <div>
            <label className="mb-1 block text-xs text-slate-400">Category</label>
            <select
              value={newCategory}
              onChange={(e) => setNewCategory(e.target.value as MemoryCategory)}
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              {CATEGORIES.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">Memory Content</label>
            <textarea
              rows={4}
              value={newContent}
              onChange={(e) => setNewContent(e.target.value)}
              placeholder="e.g., My main project is JARVIS AI 3.0."
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] p-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>

          <label className="flex items-start gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={consentChecked}
              onChange={(e) => setConsentChecked(e.target.checked)}
              className="mt-0.5 accent-cyan-400"
            />
            <span>I explicitly consent to saving this information locally.</span>
          </label>

          <button
            type="submit"
            disabled={!newContent.trim() || !consentChecked}
            className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-cyan-400 px-3 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-40"
          >
            <Plus className="h-3.5 w-3.5" />
            Save Memory
          </button>
        </form>
      </section>

      {/* Memory List & Search */}
      <section className="flex flex-col overflow-hidden rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-8">
        <div className="mb-4 flex flex-wrap items-center gap-2">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                void loadMemories(e.target.value, filterCategory);
              }}
              placeholder="Search stored memories..."
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] py-2 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>

          <select
            value={filterCategory}
            onChange={(e) => {
              const nextCat = e.target.value as MemoryCategory | "";
              setFilterCategory(nextCat);
              void loadMemories(query, nextCat);
            }}
            className="rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
          >
            <option value="">All Categories</option>
            {CATEGORIES.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>

        {error && (
          <div className="mb-3 rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}

        <div className="flex-1 space-y-2.5 overflow-y-auto pr-1">
          {memories.length === 0 ? (
            <p className="text-xs text-slate-400">
              No saved memories match your filter. Use the form or tell JARVIS &ldquo;Remember that
              ...&rdquo;.
            </p>
          ) : (
            memories.map((mem) => (
              <div
                key={mem.id}
                className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5 text-xs"
              >
                {editingId === mem.id ? (
                  <div className="space-y-2">
                    <div className="flex items-center gap-2">
                      <select
                        value={editCategory}
                        onChange={(e) => setEditCategory(e.target.value as MemoryCategory)}
                        className="rounded border border-slate-700 bg-[#060a14] px-2 py-1 text-xs text-slate-100"
                      >
                        {CATEGORIES.map((c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        aria-label="Confirm memory edit"
                        onClick={() => void handleUpdateSave(mem.id)}
                        className="rounded p-1 text-emerald-400 hover:bg-slate-800"
                      >
                        <Check className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        aria-label="Cancel memory edit"
                        onClick={() => setEditingId(null)}
                        className="rounded p-1 text-slate-400 hover:bg-slate-800"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <textarea
                      rows={2}
                      value={editContent}
                      onChange={(e) => setEditContent(e.target.value)}
                      className="w-full rounded border border-cyan-500/40 bg-[#060a14] p-2 text-xs text-slate-100"
                    />
                  </div>
                ) : (
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0 flex-1">
                      <div className="mb-1.5 flex items-center gap-2">
                        <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-medium uppercase text-cyan-300">
                          {mem.category}
                        </span>
                        <span className="text-[10px] text-slate-500">
                          #{mem.id} &bull; Updated {mem.updated_at}
                        </span>
                      </div>
                      <p className="leading-relaxed text-slate-100">{mem.content}</p>
                    </div>

                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        title="Edit memory"
                        onClick={() => {
                          setEditingId(mem.id);
                          setEditContent(mem.content);
                          setEditCategory(mem.category);
                        }}
                        className="rounded p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                      >
                        <Edit3 className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        title="Delete memory"
                        onClick={() => void handleDelete(mem.id)}
                        className="rounded p-1.5 text-slate-400 hover:bg-slate-800 hover:text-rose-400"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                )}
              </div>
            ))
          )}
        </div>
      </section>
    </div>
  );
}
