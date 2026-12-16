import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import {
  Archive,
  Bell,
  Calendar,
  Check,
  CheckCircle2,
  Clock,
  FileText,
  ListChecks,
  Mail,
  Pause,
  Pencil,
  Pin,
  Play,
  Plus,
  RefreshCw,
  Search,
  ShieldAlert,
  Sparkles,
  Square,
  Timer,
  Trash2,
} from "lucide-react";
import {
  createCalendarEvent,
  createEmailDraft,
  createProductivityNote,
  createProductivityReminder,
  createProductivityTask,
  deferLowPriorityTasks,
  deleteCalendarEvent,
  deleteEmailDraft,
  deleteProductivityNote,
  deleteProductivityReminder,
  deleteProductivityTask,
  fetchDailyBriefing,
  fetchDailyPlan,
  fetchProductivityNotes,
  fetchProductivityOverview,
  finishFocusSession,
  pauseFocusSession,
  rescheduleProductivityReminder,
  resumeFocusSession,
  sendEmailDraft,
  setProductivityPreference,
  setProductivityReminderStatus,
  snoozeProductivityReminder,
  startFocusSession,
  updateNotificationPreferences,
  updateNotificationStatus,
  updateProductivityNote,
  updateProductivityTask,
} from "../services/api";
import type { ProductivityNote, ProductivityOverviewResponse } from "../types/jarvis";

interface ProductivityPageProps {
  backendConnected: boolean;
  refreshSignal?: number;
}

type ProductivityTab =
  | "overview"
  | "tasks"
  | "reminders"
  | "notes"
  | "calendar"
  | "focus"
  | "email_prefs";

interface PendingConfirm {
  title: string;
  description: string;
  run: () => Promise<unknown>;
}

export function ProductivityPage({
  backendConnected,
  refreshSignal = 0,
}: ProductivityPageProps) {
  const [tab, setTab] = useState<ProductivityTab>("overview");
  const [data, setData] = useState<ProductivityOverviewResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [confirmAction, setConfirmAction] = useState<PendingConfirm | null>(null);

  // Briefings & Planner
  const [briefingText, setBriefingText] = useState<string | null>(null);
  const [planData, setPlanData] = useState<{
    date: string;
    working_hours: string;
    blocks: Array<Record<string, unknown>>;
  } | null>(null);

  // Tasks state
  const [taskFilter, setTaskFilter] = useState<string>("all");
  const [taskPriorityFilter, setTaskPriorityFilter] = useState<string>("all");
  const [taskSearch, setTaskSearch] = useState("");
  const [newTaskTitle, setNewTaskTitle] = useState("");
  const [newTaskPriority, setNewTaskPriority] = useState("medium");
  const [newTaskDue, setNewTaskDue] = useState("");
  const [editingTaskId, setEditingTaskId] = useState<string | null>(null);
  const [editTaskTitle, setEditTaskTitle] = useState("");
  const [editTaskPriority, setEditTaskPriority] = useState("medium");
  const [editTaskDueDate, setEditTaskDueDate] = useState("");

  // Reminders state
  const [newRemTitle, setNewRemTitle] = useState("");
  const [newRemWhen, setNewRemWhen] = useState("");
  const [newRemRec, setNewRemRec] = useState("none");
  const [editingRemId, setEditingRemId] = useState<string | null>(null);
  const [editRemWhen, setEditRemWhen] = useState("");

  // Notes state
  const [noteSearch, setNoteSearch] = useState("");
  const [notePinnedOnly, setNotePinnedOnly] = useState(false);
  const [showArchivedNotes, setShowArchivedNotes] = useState(false);
  const [archivedNotesList, setArchivedNotesList] = useState<ProductivityNote[] | null>(null);
  const [newNoteTitle, setNewNoteTitle] = useState("");
  const [newNoteContent, setNewNoteContent] = useState("");
  const [newNoteCategory, setNewNoteCategory] = useState("general");
  const [newNoteTags, setNewNoteTags] = useState("");
  const [linkToMemory, setLinkToMemory] = useState(false);
  const [editingNoteId, setEditingNoteId] = useState<string | null>(null);
  const [editNoteTitle, setEditNoteTitle] = useState("");
  const [editNoteContent, setEditNoteContent] = useState("");
  const [editNoteCategory, setEditNoteCategory] = useState("general");
  const [editNoteTags, setEditNoteTags] = useState("");

  // Calendar state
  const [calView, setCalView] = useState<"day" | "week">("week");
  const [newEvTitle, setNewEvTitle] = useState("");
  const [newEvWhen, setNewEvWhen] = useState("");

  // Focus timer state
  const [focusSubject, setFocusSubject] = useState("Deep Study");
  const [focusMinutes, setFocusMinutes] = useState(25);
  const [focusMode, setFocusMode] = useState("pomodoro");

  // Email draft state
  const [draftTo, setDraftTo] = useState("");
  const [draftSubject, setDraftSubject] = useState("");
  const [draftBody, setDraftBody] = useState("");

  // Study time preference
  const [studyPrefTime, setStudyPrefTime] = useState("19:00");

  const loadOverview = useCallback(async () => {
    if (!backendConnected) return;
    setLoading(true);
    try {
      const ov = await fetchProductivityOverview();
      setData(ov);
      setStudyPrefTime(String(ov.productivity_preferences?.preferred_study_time || "19:00"));
      if (showArchivedNotes) {
        const res = await fetchProductivityNotes({ include_archived: true });
        setArchivedNotesList(res.notes);
      } else {
        setArchivedNotesList(null);
      }
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load productivity overview.");
    } finally {
      setLoading(false);
    }
  }, [backendConnected, showArchivedNotes]);

  useEffect(() => {
    if (backendConnected) {
      void loadOverview();
    }
  }, [backendConnected, refreshSignal, loadOverview]);

  async function runAndReload(fn: () => Promise<unknown>, fallbackOk?: string) {
    setError(null);
    setBanner(null);
    try {
      const res = (await fn()) as { message?: string } | undefined;
      if (res && typeof res.message === "string" && res.message) {
        setBanner(res.message);
      } else if (fallbackOk) {
        setBanner(fallbackOk);
      }
      await loadOverview();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Operation failed.");
    }
  }

  async function handleConfirmExecute() {
    if (!confirmAction) return;
    const item = confirmAction;
    setConfirmAction(null);
    await runAndReload(item.run);
  }

  const filteredTasks = useMemo(() => {
    const base = data?.tasks ?? [];
    const todayIso = new Date().toISOString().slice(0, 10);
    const overdueIds = new Set((data?.overdue_tasks ?? []).map((t) => t.id));
    return base.filter((t) => {
      if (taskFilter === "pending" && t.status !== "pending" && t.status !== "in_progress") {
        return false;
      }
      if (taskFilter === "completed" && t.status !== "completed") return false;
      if (taskFilter === "today" && t.due_date !== todayIso) return false;
      if (taskFilter === "overdue" && !overdueIds.has(t.id)) return false;
      if (taskPriorityFilter !== "all" && t.priority !== taskPriorityFilter) return false;
      if (
        taskSearch.trim() &&
        !`${t.title} ${t.description} ${t.category}`
          .toLowerCase()
          .includes(taskSearch.trim().toLowerCase())
      ) {
        return false;
      }
      return true;
    });
  }, [data?.tasks, data?.overdue_tasks, taskFilter, taskPriorityFilter, taskSearch]);

  const filteredNotes = useMemo(() => {
    const base =
      showArchivedNotes && archivedNotesList !== null ? archivedNotesList : (data?.notes ?? []);
    return base.filter((n) => {
      if (!showArchivedNotes && n.archived) return false;
      if (notePinnedOnly && !n.pinned) return false;
      if (
        noteSearch.trim() &&
        !`${n.title} ${n.content} ${n.category} ${n.tags.join(" ")}`
          .toLowerCase()
          .includes(noteSearch.trim().toLowerCase())
      ) {
        return false;
      }
      return true;
    });
  }, [data?.notes, archivedNotesList, showArchivedNotes, notePinnedOnly, noteSearch]);

  async function onCreateTask(e: FormEvent) {
    e.preventDefault();
    if (!newTaskTitle.trim()) return;
    await runAndReload(() =>
      createProductivityTask({
        title: newTaskTitle.trim(),
        priority: newTaskPriority,
        due_text: newTaskDue.trim(),
      })
    );
    setNewTaskTitle("");
    setNewTaskDue("");
  }

  async function onCreateReminder(e: FormEvent) {
    e.preventDefault();
    if (!newRemTitle.trim()) return;
    await runAndReload(() =>
      createProductivityReminder({
        title: newRemTitle.trim(),
        when_text: newRemWhen.trim() || newRemTitle.trim(),
        recurrence: newRemRec,
      })
    );
    setNewRemTitle("");
    setNewRemWhen("");
  }

  async function onCreateNote(e: FormEvent) {
    e.preventDefault();
    if (!newNoteContent.trim()) return;
    await runAndReload(() =>
      createProductivityNote({
        title: newNoteTitle.trim(),
        content: newNoteContent.trim(),
        category: newNoteCategory,
        tags: newNoteTags
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean),
        save_to_memory: linkToMemory,
        memory_consent_given: linkToMemory,
      })
    );
    setNewNoteTitle("");
    setNewNoteContent("");
    setNewNoteTags("");
    setLinkToMemory(false);
  }

  async function onCreateEvent(e: FormEvent) {
    e.preventDefault();
    if (!newEvTitle.trim()) return;
    await runAndReload(() =>
      createCalendarEvent({
        title: newEvTitle.trim(),
        when_text: newEvWhen.trim() || "tomorrow at 3 PM",
      })
    );
    setNewEvTitle("");
    setNewEvWhen("");
  }

  async function onCreateDraft(e: FormEvent) {
    e.preventDefault();
    if (!draftSubject.trim() || !draftBody.trim()) return;
    await runAndReload(() =>
      createEmailDraft({
        recipient: draftTo.trim(),
        subject: draftSubject.trim(),
        body: draftBody.trim(),
      })
    );
    setDraftTo("");
    setDraftSubject("");
    setDraftBody("");
  }

  const summary = data?.summary;
  const activeFocus = data?.focus.active_session;
  const focusStats = data?.focus.stats;
  const eventsShown = calView === "day" ? (data?.calendar_today ?? []) : (data?.calendar_week ?? []);

  return (
    <section className="flex flex-1 flex-col gap-4 overflow-y-auto pr-1">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-cyan-500/20 bg-[#0a101e]/90 px-5 py-4">
        <div>
          <div className="flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-cyan-400" />
            <h2 className="text-lg font-semibold text-slate-100">
              Productivity &amp; Personal Assistant
            </h2>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Tasks, persistent reminders, notes, internal calendar, focus sessions, and daily planning.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!backendConnected || loading}
            onClick={async () => {
              try {
                const res = await fetchDailyBriefing();
                setBriefingText(res.summary);
                setError(null);
              } catch (err) {
                setError(err instanceof Error ? err.message : "Failed to load briefing.");
              }
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-45"
          >
            <Bell className="h-3.5 w-3.5" />
            Daily Briefing
          </button>
          <button
            type="button"
            disabled={!backendConnected || loading}
            onClick={() => void loadOverview()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-45"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* Sub-tabs */}
      <div className="flex flex-wrap gap-1.5 rounded-xl border border-slate-800 bg-[#070b15] p-1.5 text-xs">
        {(
          [
            ["overview", "Overview"],
            ["tasks", "Tasks"],
            ["reminders", "Reminders"],
            ["notes", "Notes"],
            ["calendar", "Calendar"],
            ["focus", "Focus Timer"],
            ["email_prefs", "Email & Prefs"],
          ] as Array<[ProductivityTab, string]>
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setTab(id)}
            className={`rounded-lg px-3 py-1.5 font-medium transition ${
              tab === id
                ? "border border-cyan-400/40 bg-cyan-500/15 text-cyan-200"
                : "text-slate-400 hover:bg-slate-800/70 hover:text-slate-200"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {!backendConnected && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-950/25 px-4 py-3 text-xs text-amber-200">
          Backend disconnected. Connect the FastAPI server to manage persisted productivity data.
        </div>
      )}

      {banner && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/30 px-4 py-2.5 text-xs text-emerald-200">
          {banner}
        </div>
      )}
      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Explicit Confirmation Modal / Banner */}
      {confirmAction && (
        <div
          role="dialog"
          aria-label="Confirm Productivity Action"
          className="rounded-2xl border border-amber-400/45 bg-amber-950/30 p-4"
        >
          <div className="flex items-start gap-3">
            <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-300" />
            <div className="flex-1">
              <h3 className="text-sm font-semibold text-amber-100">{confirmAction.title}</h3>
              <p className="mt-1 text-xs text-amber-200/85">{confirmAction.description}</p>
              <div className="mt-3 flex gap-2">
                <button
                  type="button"
                  onClick={() => void handleConfirmExecute()}
                  className="rounded-lg border border-amber-400/50 bg-amber-500/20 px-3 py-1.5 text-xs font-medium text-amber-100 hover:bg-amber-500/30"
                >
                  Confirm &amp; Execute
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmAction(null)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
                >
                  Cancel
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {briefingText && (
        <div className="rounded-2xl border border-cyan-500/30 bg-cyan-950/20 p-4 text-xs leading-relaxed text-cyan-100">
          <div className="mb-1 font-semibold text-cyan-300">Today&apos;s Briefing</div>
          {briefingText}
        </div>
      )}

      {/* OVERVIEW TAB */}
      {tab === "overview" && (
        <div className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-[#0a101e]/90 p-3.5">
              <div className="text-[11px] uppercase text-slate-400">Pending Tasks</div>
              <div className="mt-1 text-2xl font-semibold text-cyan-300">
                {summary?.pending_tasks_count ?? 0}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                Today: {summary?.today_tasks_count ?? 0} • Overdue:{" "}
                <span className={(summary?.overdue_tasks_count ?? 0) > 0 ? "text-rose-300" : ""}>
                  {summary?.overdue_tasks_count ?? 0}
                </span>
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-[#0a101e]/90 p-3.5">
              <div className="text-[11px] uppercase text-slate-400">Active Reminders</div>
              <div className="mt-1 text-2xl font-semibold text-amber-300">
                {summary?.upcoming_reminders_count ?? 0}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                Unread Alerts: {summary?.unread_notifications_count ?? 0}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-[#0a101e]/90 p-3.5">
              <div className="text-[11px] uppercase text-slate-400">Today&apos;s Events</div>
              <div className="mt-1 text-2xl font-semibold text-emerald-300">
                {summary?.today_events_count ?? 0}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                Notes Saved: {summary?.notes_count ?? 0}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-[#0a101e]/90 p-3.5">
              <div className="text-[11px] uppercase text-slate-400">Weekly Focus</div>
              <div className="mt-1 text-2xl font-semibold text-sky-300">
                {focusStats?.period_focus_hours ?? 0}h
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                Completed tasks: {summary?.completed_tasks_count ?? 0} • Sessions:{" "}
                {focusStats?.completed_sessions ?? 0}
              </div>
            </div>
          </div>

          {/* Daily Planner & Notifications */}
          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
              <div className="flex items-center justify-between">
                <h3 className="flex items-center gap-2 text-sm font-medium text-slate-100">
                  <Clock className="h-4 w-4 text-cyan-400" />
                  Daily Planner
                </h3>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={!backendConnected}
                    onClick={async () => {
                      try {
                        setPlanData(await fetchDailyPlan());
                      } catch (err) {
                        setError(err instanceof Error ? err.message : "Planner failed.");
                      }
                    }}
                    className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 text-[11px] text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-45"
                  >
                    Plan My Day
                  </button>
                  <button
                    type="button"
                    disabled={!backendConnected}
                    onClick={() =>
                      setConfirmAction({
                        title: "Confirm Bulk Task Deferral",
                        description:
                          "Move all low-priority pending tasks to Saturday? Existing high-priority items stay unchanged.",
                        run: () => deferLowPriorityTasks(true),
                      })
                    }
                    className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:opacity-45"
                  >
                    Defer Low Priority
                  </button>
                </div>
              </div>
              {planData ? (
                <div className="mt-3 space-y-1.5 text-xs">
                  <div className="text-[11px] text-slate-400">
                    Schedule for {planData.date} ({planData.working_hours})
                  </div>
                  {planData.blocks.length === 0 ? (
                    <p className="text-slate-500">No time blocks generated yet.</p>
                  ) : (
                    planData.blocks.map((blk, i) => (
                      <div
                        key={i}
                        className="flex justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-2.5 py-1.5"
                      >
                        <span className="text-slate-200">{String(blk.title)}</span>
                        <span className="text-cyan-300">
                          {String(blk.start_local)}–{String(blk.end_local)}
                        </span>
                      </div>
                    ))
                  )}
                </div>
              ) : (
                <p className="mt-3 text-xs text-slate-500">
                  Click Plan My Day to generate time blocks around your tasks and calendar without
                  modifying commitments.
                </p>
              )}
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
              <h3 className="flex items-center gap-2 text-sm font-medium text-slate-100">
                <Bell className="h-4 w-4 text-amber-400" />
                Notifications ({data?.notifications.length ?? 0})
              </h3>
              {(data?.notifications.length ?? 0) === 0 ? (
                <p className="mt-3 text-xs text-slate-500">No unread productivity alerts.</p>
              ) : (
                <ul className="mt-3 space-y-2 text-xs">
                  {data?.notifications.map((n) => (
                    <li
                      key={n.id}
                      className="flex items-start justify-between gap-2 rounded-lg border border-slate-800 bg-slate-900/60 p-2.5"
                    >
                      <div>
                        <div className="font-medium text-slate-100">{n.title}</div>
                        <div className="text-slate-400">{n.body}</div>
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          void runAndReload(() => updateNotificationStatus(n.id, "dismissed"))
                        }
                        className="rounded border border-slate-700 px-2 py-0.5 text-[11px] text-slate-300 hover:bg-slate-800"
                      >
                        Dismiss
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </div>
      )}

      {/* TASKS TAB */}
      {tab === "tasks" && (
        <div className="space-y-4">
          <form
            onSubmit={onCreateTask}
            className="flex flex-wrap gap-2 rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4 text-xs"
          >
            <input
              type="text"
              placeholder="New task title (e.g. Complete ML assignment)"
              value={newTaskTitle}
              onChange={(e) => setNewTaskTitle(e.target.value)}
              className="min-w-[200px] flex-1 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
            />
            <select
              aria-label="Task Priority"
              value={newTaskPriority}
              onChange={(e) => setNewTaskPriority(e.target.value)}
              className="rounded-lg border border-slate-700 bg-[#060a14] px-2.5 py-2 text-slate-200"
            >
              <option value="low">Low</option>
              <option value="medium">Medium</option>
              <option value="high">High</option>
              <option value="urgent">Urgent</option>
            </select>
            <input
              type="text"
              placeholder="Due (e.g. tomorrow at 5 PM)"
              value={newTaskDue}
              onChange={(e) => setNewTaskDue(e.target.value)}
              className="w-44 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
            />
            <button
              type="submit"
              disabled={!backendConnected || !newTaskTitle.trim()}
              className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-45"
            >
              <Plus className="h-3.5 w-3.5" /> Add Task
            </button>
          </form>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-1.5">
              {["all", "pending", "today", "overdue", "completed"].map((v) => (
                <button
                  key={v}
                  type="button"
                  onClick={() => setTaskFilter(v)}
                  className={`rounded-lg px-2.5 py-1 capitalize ${
                    taskFilter === v
                      ? "bg-cyan-500/20 text-cyan-200"
                      : "bg-slate-900 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {v}
                </button>
              ))}
              <select
                aria-label="Filter Task Priority"
                value={taskPriorityFilter}
                onChange={(e) => setTaskPriorityFilter(e.target.value)}
                className="rounded-lg border border-slate-800 bg-[#060a14] px-2 py-1 text-slate-200"
              >
                <option value="all">All Priorities</option>
                <option value="urgent">Urgent</option>
                <option value="high">High</option>
                <option value="medium">Medium</option>
                <option value="low">Low</option>
              </select>
            </div>
            <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-[#060a14] px-2.5 py-1">
              <Search className="h-3.5 w-3.5 text-slate-500" />
              <input
                type="text"
                placeholder="Search tasks..."
                value={taskSearch}
                onChange={(e) => setTaskSearch(e.target.value)}
                className="bg-transparent text-slate-200 focus:outline-none"
              />
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
            {filteredTasks.length === 0 ? (
              <p className="text-xs text-slate-500">No tasks match the current filter.</p>
            ) : (
              <ul className="space-y-2 text-xs">
                {filteredTasks.map((t) => (
                  <li
                    key={t.id}
                    className="flex flex-col gap-2 rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2.5"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2.5">
                        <button
                          type="button"
                          aria-label={`Toggle complete ${t.title}`}
                          onClick={() =>
                            void runAndReload(() =>
                              updateProductivityTask(t.id, {
                                status: t.status === "completed" ? "pending" : "completed",
                              })
                            )
                          }
                          className={`rounded-full p-0.5 ${
                            t.status === "completed" ? "text-emerald-400" : "text-slate-500 hover:text-cyan-300"
                          }`}
                        >
                          <CheckCircle2 className="h-4 w-4" />
                        </button>
                        <div>
                          <div
                            className={`font-medium ${
                              t.status === "completed" ? "text-slate-500 line-through" : "text-slate-100"
                            }`}
                          >
                            {t.title}
                          </div>
                          <div className="text-[11px] text-slate-400">
                            Priority: {t.priority} {t.due_date ? `• Due: ${t.due_date}` : ""}
                          </div>
                        </div>
                      </div>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          aria-label={`Edit task ${t.title}`}
                          onClick={() => {
                            setEditingTaskId(t.id);
                            setEditTaskTitle(t.title);
                            setEditTaskPriority(t.priority);
                            setEditTaskDueDate(t.due_date ?? "");
                          }}
                          className="rounded border border-slate-700 p-1 text-slate-300 hover:bg-slate-800"
                        >
                          <Pencil className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          aria-label={`Delete task ${t.title}`}
                          onClick={() =>
                            setConfirmAction({
                              title: `Confirm Delete Task "${t.title}"`,
                              description: "Permanently remove this task from SQLite storage?",
                              run: () => deleteProductivityTask(t.id, true),
                            })
                          }
                          className="rounded border border-rose-500/30 p-1 text-rose-300 hover:bg-rose-500/15"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                    {editingTaskId === t.id && (
                      <div className="flex flex-wrap items-center gap-2 border-t border-slate-800 pt-2">
                        <input
                          type="text"
                          aria-label={`Edit title ${t.title}`}
                          value={editTaskTitle}
                          onChange={(e) => setEditTaskTitle(e.target.value)}
                          className="min-w-[160px] flex-1 rounded border border-slate-700 bg-[#060a14] px-2 py-1 text-slate-100"
                        />
                        <select
                          aria-label={`Edit priority ${t.title}`}
                          value={editTaskPriority}
                          onChange={(e) => setEditTaskPriority(e.target.value)}
                          className="rounded border border-slate-700 bg-[#060a14] px-2 py-1 text-slate-200"
                        >
                          <option value="low">low</option>
                          <option value="medium">medium</option>
                          <option value="high">high</option>
                          <option value="urgent">urgent</option>
                        </select>
                        <input
                          type="date"
                          aria-label={`Edit due date ${t.title}`}
                          value={editTaskDueDate}
                          onChange={(e) => setEditTaskDueDate(e.target.value)}
                          className="rounded border border-slate-700 bg-[#060a14] px-2 py-1 text-slate-200"
                        />
                        <button
                          type="button"
                          onClick={() => {
                            if (!editTaskTitle.trim()) return;
                            void runAndReload(() =>
                              updateProductivityTask(t.id, {
                                title: editTaskTitle.trim(),
                                priority: editTaskPriority,
                                due_date: editTaskDueDate.trim() || null,
                              })
                            );
                            setEditingTaskId(null);
                          }}
                          className="rounded border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-cyan-200"
                        >
                          Save Task
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingTaskId(null)}
                          className="rounded border border-slate-700 px-2.5 py-1 text-slate-300"
                        >
                          Cancel
                        </button>
                      </div>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* REMINDERS TAB */}
      {tab === "reminders" && (
        <div className="space-y-4">
          <form
            onSubmit={onCreateReminder}
            className="flex flex-wrap gap-2 rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4 text-xs"
          >
            <input
              type="text"
              placeholder="Reminder (e.g. Drink water)"
              value={newRemTitle}
              onChange={(e) => setNewRemTitle(e.target.value)}
              className="min-w-[180px] flex-1 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
            />
            <input
              type="text"
              placeholder="When (e.g. in 10 minutes / tomorrow at 9 AM)"
              value={newRemWhen}
              onChange={(e) => setNewRemWhen(e.target.value)}
              className="w-56 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
            />
            <select
              aria-label="Reminder Recurrence"
              value={newRemRec}
              onChange={(e) => setNewRemRec(e.target.value)}
              className="rounded-lg border border-slate-700 bg-[#060a14] px-2.5 py-2 text-slate-200"
            >
              <option value="none">One-time</option>
              <option value="daily">Daily</option>
              <option value="weekly">Weekly</option>
              <option value="monthly">Monthly</option>
            </select>
            <button
              type="submit"
              disabled={!backendConnected || !newRemTitle.trim()}
              className="inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-2 font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-45"
            >
              <Plus className="h-3.5 w-3.5" /> Set Reminder
            </button>
          </form>

          <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
            {(data?.reminders.length ?? 0) === 0 ? (
              <p className="text-xs text-slate-500">No active reminders scheduled.</p>
            ) : (
              <ul className="space-y-2 text-xs">
                {data?.reminders.map((r) => (
                  <li
                    key={r.id}
                    className="flex flex-col gap-2 rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2.5"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <div className="font-medium text-slate-100">{r.title}</div>
                        <div className="text-[11px] text-slate-400">
                          Due: {new Date(r.remind_at_utc).toLocaleString()} • {r.recurrence} •{" "}
                          {r.status}
                        </div>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <button
                          type="button"
                          onClick={() => {
                            setEditingRemId(r.id);
                            setEditRemWhen("");
                          }}
                          className="rounded border border-slate-700 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800"
                        >
                          Reschedule
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            void runAndReload(() => snoozeProductivityReminder(r.id, 15))
                          }
                          className="rounded border border-slate-700 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800"
                        >
                          Snooze 15m
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            void runAndReload(() => setProductivityReminderStatus(r.id, "completed"))
                          }
                          className="rounded border border-emerald-500/40 px-2 py-1 text-[11px] text-emerald-200 hover:bg-emerald-500/15"
                        >
                          Complete
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            void runAndReload(() => setProductivityReminderStatus(r.id, "dismissed"))
                          }
                          className="rounded border border-slate-700 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800"
                        >
                          Dismiss
                        </button>
                        <button
                          type="button"
                          aria-label={`Delete reminder ${r.title}`}
                          onClick={() =>
                            setConfirmAction({
                              title: `Confirm Delete Reminder "${r.title}"`,
                              description: "Permanently delete this reminder?",
                              run: () => deleteProductivityReminder(r.id, true),
                            })
                          }
                          className="rounded border border-rose-500/30 p-1 text-rose-300 hover:bg-rose-500/15"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                    {editingRemId === r.id && (
                      <div className="flex flex-wrap items-center gap-2 border-t border-slate-800 pt-2">
                        <input
                          type="text"
                          placeholder="New schedule (e.g. tomorrow at 10 AM)"
                          value={editRemWhen}
                          onChange={(e) => setEditRemWhen(e.target.value)}
                          className="min-w-[200px] flex-1 rounded border border-slate-700 bg-[#060a14] px-2.5 py-1 text-slate-100"
                        />
                        <button
                          type="button"
                          onClick={() => {
                            if (!editRemWhen.trim()) return;
                            void runAndReload(() =>
                              rescheduleProductivityReminder(r.id, { when_text: editRemWhen.trim() })
                            );
                            setEditingRemId(null);
                          }}
                          className="rounded border border-amber-500/40 bg-amber-500/15 px-2.5 py-1 text-amber-200"
                        >
                          Save Time
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingRemId(null)}
                          className="rounded border border-slate-700 px-2.5 py-1 text-slate-300"
                        >
                          Cancel
                        </button>
                      </div>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* NOTES TAB */}
      {tab === "notes" && (
        <div className="space-y-4">
          <form
            onSubmit={onCreateNote}
            className="space-y-2.5 rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4 text-xs"
          >
            <div className="flex flex-wrap gap-2">
              <input
                type="text"
                placeholder="Note title"
                value={newNoteTitle}
                onChange={(e) => setNewNoteTitle(e.target.value)}
                className="min-w-[160px] flex-1 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
              />
              <input
                type="text"
                placeholder="Category (e.g. project)"
                value={newNoteCategory}
                onChange={(e) => setNewNoteCategory(e.target.value)}
                className="w-36 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
              />
              <input
                type="text"
                placeholder="Tags comma-separated"
                value={newNoteTags}
                onChange={(e) => setNewNoteTags(e.target.value)}
                className="w-44 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
              />
            </div>
            <textarea
              rows={2}
              placeholder="Write your note content..."
              value={newNoteContent}
              onChange={(e) => setNewNoteContent(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label className="inline-flex items-center gap-2 text-slate-300">
                <input
                  type="checkbox"
                  checked={linkToMemory}
                  onChange={(e) => setLinkToMemory(e.target.checked)}
                />
                Consent to also save note into permanent Long-Term Memory
              </label>
              <button
                type="submit"
                disabled={!backendConnected || !newNoteContent.trim()}
                className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-45"
              >
                <FileText className="h-3.5 w-3.5" /> Save Note
              </button>
            </div>
          </form>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-4">
              <label className="inline-flex items-center gap-1.5 text-slate-300">
                <input
                  type="checkbox"
                  checked={notePinnedOnly}
                  onChange={(e) => setNotePinnedOnly(e.target.checked)}
                />
                Pinned notes only
              </label>
              <label className="inline-flex items-center gap-1.5 text-slate-300">
                <input
                  type="checkbox"
                  checked={showArchivedNotes}
                  onChange={(e) => setShowArchivedNotes(e.target.checked)}
                />
                Show archived
              </label>
            </div>
            <input
              type="text"
              placeholder="Search notes..."
              value={noteSearch}
              onChange={(e) => setNoteSearch(e.target.value)}
              className="rounded-lg border border-slate-800 bg-[#060a14] px-3 py-1 text-slate-200"
            />
          </div>

          <div className="grid gap-3 md:grid-cols-2">
            {filteredNotes.length === 0 ? (
              <p className="text-xs text-slate-500">No notes saved yet.</p>
            ) : (
              filteredNotes.map((n) => (
                <div
                  key={n.id}
                  className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-3.5 text-xs"
                >
                  {editingNoteId === n.id ? (
                    <div className="space-y-2">
                      <input
                        type="text"
                        aria-label={`Edit note title ${n.title}`}
                        value={editNoteTitle}
                        onChange={(e) => setEditNoteTitle(e.target.value)}
                        className="w-full rounded border border-slate-700 bg-[#060a14] px-2.5 py-1 text-slate-100"
                      />
                      <textarea
                        rows={2}
                        aria-label={`Edit note content ${n.title}`}
                        value={editNoteContent}
                        onChange={(e) => setEditNoteContent(e.target.value)}
                        className="w-full rounded border border-slate-700 bg-[#060a14] px-2.5 py-1 text-slate-100"
                      />
                      <div className="flex flex-wrap gap-2">
                        <input
                          type="text"
                          placeholder="Category"
                          value={editNoteCategory}
                          onChange={(e) => setEditNoteCategory(e.target.value)}
                          className="w-28 rounded border border-slate-700 bg-[#060a14] px-2 py-1 text-slate-100"
                        />
                        <input
                          type="text"
                          placeholder="Tags comma-separated"
                          value={editNoteTags}
                          onChange={(e) => setEditNoteTags(e.target.value)}
                          className="flex-1 rounded border border-slate-700 bg-[#060a14] px-2 py-1 text-slate-100"
                        />
                      </div>
                      <div className="flex gap-2">
                        <button
                          type="button"
                          onClick={() => {
                            if (!editNoteContent.trim()) return;
                            void runAndReload(() =>
                              updateProductivityNote(n.id, {
                                title: editNoteTitle.trim() || n.title,
                                content: editNoteContent.trim(),
                                category: editNoteCategory.trim() || "general",
                                tags: editNoteTags
                                  .split(",")
                                  .map((t) => t.trim())
                                  .filter(Boolean),
                              })
                            );
                            setEditingNoteId(null);
                          }}
                          className="inline-flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-cyan-200"
                        >
                          <Check className="h-3 w-3" /> Save Note Edits
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingNoteId(null)}
                          className="rounded border border-slate-700 px-2.5 py-1 text-slate-300"
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <div>
                        <div className="flex items-start justify-between gap-2">
                          <h4 className="font-semibold text-slate-100">
                            {n.title}
                            {n.archived && (
                              <span className="ml-2 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                                archived
                              </span>
                            )}
                          </h4>
                          <div className="flex gap-1">
                            <button
                              type="button"
                              aria-label={`Edit note ${n.title}`}
                              onClick={() => {
                                setEditingNoteId(n.id);
                                setEditNoteTitle(n.title);
                                setEditNoteContent(n.content);
                                setEditNoteCategory(n.category);
                                setEditNoteTags(n.tags.join(", "));
                              }}
                              className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                            >
                              <Pencil className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              aria-label={`Pin note ${n.title}`}
                              onClick={() =>
                                void runAndReload(() =>
                                  updateProductivityNote(n.id, { pinned: !n.pinned })
                                )
                              }
                              className={`rounded p-1 ${n.pinned ? "text-amber-300" : "text-slate-500"}`}
                            >
                              <Pin className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              aria-label={`${n.archived ? "Unarchive" : "Archive"} note ${n.title}`}
                              onClick={() =>
                                void runAndReload(() =>
                                  updateProductivityNote(n.id, { archived: !n.archived })
                                )
                              }
                              className={`rounded p-1 ${n.archived ? "text-cyan-300" : "text-slate-400 hover:text-slate-200"}`}
                            >
                              <Archive className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              aria-label={`Delete note ${n.title}`}
                              onClick={() =>
                                setConfirmAction({
                                  title: `Confirm Delete Note "${n.title}"`,
                                  description: "Permanently delete this note?",
                                  run: () => deleteProductivityNote(n.id, true),
                                })
                              }
                              className="rounded p-1 text-rose-300 hover:bg-rose-500/15"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </div>
                        <p className="mt-1.5 whitespace-pre-wrap text-slate-300">{n.content}</p>
                      </div>
                      <div className="mt-2.5 text-[11px] text-slate-500">
                        {n.category} {n.tags.length > 0 ? `• #${n.tags.join(" #")}` : ""}
                      </div>
                    </>
                  )}
                </div>
              ))
            )}
          </div>
        </div>
      )}

      {/* CALENDAR TAB */}
      {tab === "calendar" && (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-2 text-[11px] text-slate-400">
            {data?.calendar_sync.message ||
              "Internal JARVIS calendar active (no external calendar connected)."}
          </div>
          <form
            onSubmit={onCreateEvent}
            className="flex flex-wrap gap-2 rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4 text-xs"
          >
            <input
              type="text"
              placeholder="Event title (e.g. Project Meeting)"
              value={newEvTitle}
              onChange={(e) => setNewEvTitle(e.target.value)}
              className="min-w-[180px] flex-1 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
            />
            <input
              type="text"
              placeholder="When (e.g. tomorrow at 3 PM)"
              value={newEvWhen}
              onChange={(e) => setNewEvWhen(e.target.value)}
              className="w-52 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
            />
            <button
              type="submit"
              disabled={!backendConnected || !newEvTitle.trim()}
              className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-45"
            >
              <Calendar className="h-3.5 w-3.5" /> Add Event
            </button>
          </form>

          <div className="flex gap-2 text-xs">
            <button
              type="button"
              onClick={() => setCalView("day")}
              className={`rounded-lg px-3 py-1 ${calView === "day" ? "bg-cyan-500/20 text-cyan-200" : "bg-slate-900 text-slate-400"}`}
            >
              Day View
            </button>
            <button
              type="button"
              onClick={() => setCalView("week")}
              className={`rounded-lg px-3 py-1 ${calView === "week" ? "bg-cyan-500/20 text-cyan-200" : "bg-slate-900 text-slate-400"}`}
            >
              Week View
            </button>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
            {eventsShown.length === 0 ? (
              <p className="text-xs text-slate-500">No events scheduled in this {calView} view.</p>
            ) : (
              <ul className="space-y-2 text-xs">
                {eventsShown.map((ev) => (
                  <li
                    key={`${ev.id}-${ev.start_at_utc}`}
                    className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2.5"
                  >
                    <div>
                      <div className="font-medium text-slate-100">{ev.title}</div>
                      <div className="text-[11px] text-slate-400">
                        {new Date(ev.start_at_utc).toLocaleString()} ({ev.recurrence})
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() =>
                        setConfirmAction({
                          title: `Confirm Cancel Event "${ev.title}"`,
                          description: "Delete this internal calendar event?",
                          run: () => deleteCalendarEvent(ev.id, true),
                        })
                      }
                      className="rounded border border-rose-500/30 p-1 text-rose-300 hover:bg-rose-500/15"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* FOCUS TIMER TAB */}
      {tab === "focus" && (
        <div className="space-y-4">
          <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4 text-xs">
            <h3 className="mb-3 flex items-center gap-2 text-sm font-medium text-slate-100">
              <Timer className="h-4 w-4 text-cyan-400" />
              Study &amp; Pomodoro Session
            </h3>
            {activeFocus ? (
              <div className="space-y-3 rounded-xl border border-cyan-500/30 bg-cyan-950/20 p-4">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-base font-semibold text-cyan-100">
                      {activeFocus.subject}
                    </div>
                    <div className="text-[11px] text-cyan-300">
                      {activeFocus.mode} • {activeFocus.status} • {activeFocus.progress_percent}%
                      complete
                    </div>
                  </div>
                  <div className="text-xl font-bold text-cyan-200">
                    {Math.floor(activeFocus.remaining_seconds / 60)}m{" "}
                    {activeFocus.remaining_seconds % 60}s left
                  </div>
                </div>
                <div className="flex gap-2">
                  {activeFocus.status === "running" ? (
                    <button
                      type="button"
                      onClick={() => void runAndReload(() => pauseFocusSession(activeFocus.id))}
                      className="inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-amber-200"
                    >
                      <Pause className="h-3.5 w-3.5" /> Pause
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => void runAndReload(() => resumeFocusSession(activeFocus.id))}
                      className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-emerald-200"
                    >
                      <Play className="h-3.5 w-3.5" /> Resume
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() =>
                      void runAndReload(() => finishFocusSession(activeFocus.id, "completed"))
                    }
                    className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-cyan-200"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" /> Complete
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      void runAndReload(() => finishFocusSession(activeFocus.id, "cancelled"))
                    }
                    className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 text-rose-200"
                  >
                    <Square className="h-3.5 w-3.5" /> Cancel
                  </button>
                </div>
              </div>
            ) : (
              <div className="flex flex-wrap gap-2">
                <input
                  type="text"
                  placeholder="Subject"
                  value={focusSubject}
                  onChange={(e) => setFocusSubject(e.target.value)}
                  className="min-w-[160px] flex-1 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
                />
                <input
                  aria-label="Focus Duration Minutes"
                  type="number"
                  min={1}
                  max={480}
                  value={focusMinutes}
                  onChange={(e) => setFocusMinutes(Number(e.target.value))}
                  className="w-24 rounded-lg border border-slate-700 bg-[#060a14] px-3 py-2 text-slate-100"
                />
                <select
                  aria-label="Focus Mode"
                  value={focusMode}
                  onChange={(e) => setFocusMode(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-[#060a14] px-2.5 py-2 text-slate-200"
                >
                  <option value="pomodoro">Pomodoro</option>
                  <option value="study">Study</option>
                  <option value="break">Break</option>
                  <option value="custom">Custom</option>
                </select>
                <button
                  type="button"
                  disabled={!backendConnected}
                  onClick={() =>
                    void runAndReload(() =>
                      startFocusSession({
                        subject: focusSubject.trim() || "Focus Session",
                        duration_minutes: focusMinutes,
                        mode: focusMode,
                      })
                    )
                  }
                  className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-45"
                >
                  <Play className="h-3.5 w-3.5" /> Start Timer
                </button>
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4 text-xs">
            <h4 className="mb-2 flex items-center gap-2 font-medium text-slate-100">
              <ListChecks className="h-4 w-4 text-cyan-400" />
              Recent Sessions (Today: {focusStats?.today_focus_minutes ?? 0} min)
            </h4>
            {(data?.focus.history.length ?? 0) === 0 ? (
              <p className="text-slate-500">No recorded focus sessions yet.</p>
            ) : (
              <ul className="space-y-1.5">
                {data?.focus.history.map((s) => (
                  <li
                    key={s.id}
                    className="flex justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2"
                  >
                    <span className="text-slate-200">
                      {s.subject} ({s.mode})
                    </span>
                    <span className="text-slate-400">
                      {Math.round(s.elapsed_seconds / 60)} / {s.planned_minutes}m • {s.status}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* EMAIL & PREFS TAB */}
      {tab === "email_prefs" && (
        <div className="grid gap-4 md:grid-cols-2">
          <div className="space-y-3 rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4 text-xs">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-100">
              <Mail className="h-4 w-4 text-cyan-400" />
              Email Preparation &amp; Drafts
            </div>
            <p className="rounded-lg border border-slate-800 bg-slate-900/60 p-2.5 text-[11px] text-slate-400">
              {data?.email.integration.message ||
                "No external email account configured; preparing local drafts safely."}
            </p>
            <form onSubmit={onCreateDraft} className="space-y-2">
              <input
                type="email"
                placeholder="Recipient email"
                value={draftTo}
                onChange={(e) => setDraftTo(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-[#060a14] px-3 py-1.5 text-slate-100"
              />
              <input
                type="text"
                placeholder="Subject"
                value={draftSubject}
                onChange={(e) => setDraftSubject(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-[#060a14] px-3 py-1.5 text-slate-100"
              />
              <textarea
                rows={2}
                placeholder="Email body..."
                value={draftBody}
                onChange={(e) => setDraftBody(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-[#060a14] px-3 py-1.5 text-slate-100"
              />
              <button
                type="submit"
                disabled={!backendConnected || !draftSubject.trim() || !draftBody.trim()}
                className="rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 font-medium text-cyan-200 disabled:opacity-45"
              >
                Save Draft
              </button>
            </form>
            {(data?.email.drafts ?? []).map((d) => (
              <div
                key={d.id}
                className="flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-900/60 p-2.5"
              >
                <div className="min-w-0 flex-1">
                  <div className="truncate font-medium text-slate-100">{d.subject}</div>
                  <div className="truncate text-[11px] text-slate-400">
                    To: {d.recipient || "(no recipient)"} • {d.status}
                  </div>
                </div>
                <div className="flex gap-1">
                  <button
                    type="button"
                    onClick={() =>
                      setConfirmAction({
                        title: `Confirm Email Approval "${d.subject}"`,
                        description: `Confirm preparing email to ${d.recipient || "(missing recipient)"}?`,
                        run: () => sendEmailDraft(d.id, true),
                      })
                    }
                    className="rounded border border-amber-500/40 px-2 py-0.5 text-[11px] text-amber-200"
                  >
                    Approve Send
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setConfirmAction({
                        title: `Delete Draft "${d.subject}"`,
                        description: "Delete this local email draft?",
                        run: () => deleteEmailDraft(d.id, true),
                      })
                    }
                    className="rounded border border-rose-500/30 p-1 text-rose-300"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              </div>
            ))}
          </div>

          <div className="space-y-3 rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4 text-xs">
            <h3 className="text-sm font-medium text-slate-100">
              Notification &amp; Productivity Preferences
            </h3>
            <label className="flex items-center justify-between gap-2">
              <span className="text-slate-300">Native Windows Desktop Toasts</span>
              <input
                type="checkbox"
                checked={data?.notification_preferences.desktop_toasts_enabled ?? true}
                onChange={(e) =>
                  void runAndReload(() =>
                    updateNotificationPreferences({ desktop_toasts_enabled: e.target.checked })
                  )
                }
              />
            </label>
            <label className="flex items-center justify-between gap-2">
              <span className="text-slate-300">Automatic Morning Briefing (disabled by default)</span>
              <input
                type="checkbox"
                checked={Boolean(data?.notification_preferences.auto_morning_briefing)}
                onChange={(e) =>
                  void runAndReload(() =>
                    updateNotificationPreferences({ auto_morning_briefing: e.target.checked })
                  )
                }
              />
            </label>
            <label className="flex items-center justify-between gap-2">
              <span className="text-slate-300">Spoken Notification Alerts (TTS)</span>
              <input
                type="checkbox"
                checked={Boolean(data?.notification_preferences.voice_announcements_enabled)}
                onChange={(e) =>
                  void runAndReload(() =>
                    updateNotificationPreferences({ voice_announcements_enabled: e.target.checked })
                  )
                }
              />
            </label>
            <div className="flex items-center gap-2 border-t border-slate-800 pt-3">
              <span className="text-slate-300">Preferred Study Time:</span>
              <input
                type="text"
                value={studyPrefTime}
                onChange={(e) => setStudyPrefTime(e.target.value)}
                className="w-24 rounded-lg border border-slate-700 bg-[#060a14] px-2 py-1 text-slate-100"
              />
              <button
                type="button"
                disabled={!backendConnected}
                onClick={() =>
                  void runAndReload(() =>
                    setProductivityPreference({
                      key: "preferred_study_time",
                      value: studyPrefTime,
                      consent_given: true,
                    })
                  )
                }
                className="rounded-lg border border-cyan-500/35 bg-cyan-500/15 px-2.5 py-1 text-cyan-200"
              >
                Save
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
