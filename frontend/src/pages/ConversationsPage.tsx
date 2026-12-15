import { useEffect, useState } from "react";
import { Check, Edit3, MessageSquarePlus, Play, Search, Trash2, X } from "lucide-react";
import {
  activateConversation,
  createConversation,
  deleteConversation,
  fetchConversationMessages,
  fetchConversations,
  renameConversation,
} from "../services/api";
import type { ChatMessage, ConversationSummary } from "../types/jarvis";

interface ConversationsPageProps {
  activeConversationId: string;
  onContinueConversation: (conv: ConversationSummary, messages: ChatMessage[]) => void;
}

export function ConversationsPage({
  activeConversationId,
  onContinueConversation,
}: ConversationsPageProps) {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [search, setSearch] = useState("");
  const [selectedId, setSelectedId] = useState<string>(activeConversationId);
  const [previewMessages, setPreviewMessages] = useState<ChatMessage[]>([]);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadList(q = search) {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchConversations(q);
      setConversations(data.conversations);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load conversations");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadList("");
  }, []);

  useEffect(() => {
    if (!selectedId) {
      setPreviewMessages([]);
      return;
    }
    void fetchConversationMessages(selectedId)
      .then((res) => setPreviewMessages(res.messages))
      .catch(() => setPreviewMessages([]));
  }, [selectedId]);

  async function handleNewConversation() {
    try {
      const res = await createConversation("New Conversation");
      onContinueConversation(res.conversation, []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create conversation");
    }
  }

  async function handleContinue(convId: string) {
    try {
      const res = await activateConversation(convId);
      onContinueConversation(res.conversation, res.messages);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to activate conversation");
    }
  }

  async function handleRenameSave(convId: string) {
    const trimmed = editingTitle.trim();
    if (!trimmed) return;
    try {
      await renameConversation(convId, trimmed);
      setEditingId(null);
      await loadList();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to rename conversation");
    }
  }

  async function handleDelete(convId: string) {
    try {
      await deleteConversation(convId);
      if (selectedId === convId) {
        setSelectedId("");
        setPreviewMessages([]);
      }
      await loadList();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete conversation");
    }
  }

  return (
    <div className="grid flex-1 grid-cols-1 gap-5 overflow-hidden lg:grid-cols-12">
      <section className="flex flex-col overflow-hidden rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-5">
        <div className="mb-4 flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold tracking-wide text-slate-100">Conversations</h2>
          <button
            type="button"
            onClick={() => void handleNewConversation()}
            className="flex items-center gap-1.5 rounded-lg bg-cyan-400 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-300"
          >
            <MessageSquarePlus className="h-3.5 w-3.5" />
            New Chat
          </button>
        </div>

        <div className="mb-3 flex gap-2">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                void loadList(e.target.value);
              }}
              placeholder="Search conversations..."
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] py-2 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>
        </div>

        {error && (
          <div className="mb-3 rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}

        <div className="flex-1 space-y-2 overflow-y-auto pr-1">
          {loading && conversations.length === 0 ? (
            <p className="text-xs text-slate-400">Loading conversations...</p>
          ) : conversations.length === 0 ? (
            <p className="text-xs text-slate-400">No saved conversations found.</p>
          ) : (
            conversations.map((conv) => {
              const isSelected = selectedId === conv.id;
              const isActive = conv.id === activeConversationId || conv.is_active === 1;
              return (
                <div
                  key={conv.id}
                  onClick={() => setSelectedId(conv.id)}
                  className={`cursor-pointer rounded-xl border p-3 transition ${
                    isSelected
                      ? "border-cyan-400/40 bg-cyan-500/10"
                      : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
                  }`}
                >
                  {editingId === conv.id ? (
                    <div className="flex items-center gap-1.5" onClick={(e) => e.stopPropagation()}>
                      <input
                        type="text"
                        value={editingTitle}
                        onChange={(e) => setEditingTitle(e.target.value)}
                        className="flex-1 rounded border border-cyan-500/40 bg-[#060a14] px-2 py-1 text-xs text-slate-100"
                      />
                      <button
                        type="button"
                        aria-label="Save title"
                        onClick={() => void handleRenameSave(conv.id)}
                        className="rounded p-1 text-emerald-400 hover:bg-slate-800"
                      >
                        <Check className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        aria-label="Cancel rename"
                        onClick={() => setEditingId(null)}
                        className="rounded p-1 text-slate-400 hover:bg-slate-800"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-xs font-medium text-slate-100">
                          {conv.title}
                        </div>
                        <div className="mt-1 flex items-center gap-2 text-[10px] text-slate-400">
                          <span>{conv.message_count ?? 0} msgs</span>
                          <span>&bull;</span>
                          <span>{conv.last_active_at}</span>
                          {isActive && (
                            <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 text-cyan-300">
                              Active
                            </span>
                          )}
                        </div>
                      </div>

                      <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                        <button
                          type="button"
                          title="Continue conversation"
                          onClick={() => void handleContinue(conv.id)}
                          className="rounded p-1.5 text-cyan-300 hover:bg-slate-800"
                        >
                          <Play className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          title="Rename conversation"
                          onClick={() => {
                            setEditingId(conv.id);
                            setEditingTitle(conv.title);
                          }}
                          className="rounded p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                        >
                          <Edit3 className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          title="Delete conversation"
                          onClick={() => void handleDelete(conv.id)}
                          className="rounded p-1.5 text-slate-400 hover:bg-slate-800 hover:text-rose-400"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </section>

      <section className="flex flex-col overflow-hidden rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5 lg:col-span-7">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-400">
            Session Transcript Preview
          </h3>
          {selectedId && (
            <button
              type="button"
              onClick={() => void handleContinue(selectedId)}
              className="rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20"
            >
              Open in Assistant
            </button>
          )}
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto pr-1">
          {previewMessages.length === 0 ? (
            <p className="text-xs text-slate-400">
              Select a conversation to inspect its persisted messages.
            </p>
          ) : (
            previewMessages.map((msg) => (
              <div
                key={msg.id}
                className={`rounded-xl px-4 py-2.5 text-xs ${
                  msg.role === "user"
                    ? "ml-8 border border-cyan-500/30 bg-cyan-950/35 text-cyan-50"
                    : "mr-8 border border-slate-800 bg-slate-900/80 text-slate-200"
                }`}
              >
                <div className="mb-1 flex justify-between text-[10px] uppercase text-slate-400">
                  <span>{msg.role}</span>
                  <span>{msg.created_at}</span>
                </div>
                <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>
              </div>
            ))
          )}
        </div>
      </section>
    </div>
  );
}
