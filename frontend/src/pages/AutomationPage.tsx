import { FormEvent, useEffect, useState } from "react";
import {
  AppWindow,
  ExternalLink,
  Globe,
  Music,
  Pause,
  Play,
  Plus,
  Search,
  SkipBack,
  SkipForward,
  Square,
  Volume2,
  VolumeX,
} from "lucide-react";
import {
  addCustomPlatform,
  controlMedia,
  fetchApprovedWebsites,
  fetchAuditLogs,
  fetchAutomationApps,
  fetchMediaStatus,
  launchAutomationApp,
  openApprovedWebsite,
  playYouTube,
  runGoogleSearch,
  searchInsidePlatform,
  searchYouTube,
} from "../services/api";
import type {
  ApprovedWebsite,
  AuditRecord,
  AutomationApp,
  MediaStatus,
  ToolActionResponse,
  YouTubeVideoItem,
} from "../types/jarvis";

const PLATFORM_CATEGORIES = [
  { id: "", label: "All Platforms" },
  { id: "ai", label: "AI Platforms" },
  { id: "development", label: "Development" },
  { id: "social", label: "Social & Comms" },
  { id: "productivity", label: "Productivity" },
  { id: "entertainment_shopping", label: "Media & Shopping" },
  { id: "custom", label: "Custom" },
];

export function AutomationPage() {
  const [apps, setApps] = useState<AutomationApp[]>([]);
  const [appFilter, setAppFilter] = useState("");
  const [websites, setWebsites] = useState<ApprovedWebsite[]>([]);
  const [category, setCategory] = useState("");
  const [audit, setAudit] = useState<AuditRecord[]>([]);
  const [mediaStatus, setMediaStatus] = useState<MediaStatus | null>(null);

  // Universal Search State
  const [selectedPlatform, setSelectedPlatform] = useState("google");
  const [searchQuery, setSearchQuery] = useState("");
  const [lastAction, setLastAction] = useState<ToolActionResponse | null>(null);

  // YouTube Player State
  const [ytQuery, setYtQuery] = useState("");
  const [ytResults, setYtResults] = useState<YouTubeVideoItem[]>([]);

  // Custom Platform Form
  const [showAddPlatform, setShowAddPlatform] = useState(false);
  const [customName, setCustomName] = useState("");
  const [customUrl, setCustomUrl] = useState("");
  const [customSearchTpl, setCustomSearchTpl] = useState("");

  const [error, setError] = useState<string | null>(null);

  async function refreshAuditAndMedia() {
    const [auditRes, mediaRes] = await Promise.all([fetchAuditLogs(12), fetchMediaStatus()]);
    setAudit(auditRes.records);
    setMediaStatus(mediaRes);
  }

  async function loadAll(cat = category) {
    try {
      const [appsRes, webRes, auditRes, mediaRes] = await Promise.all([
        fetchAutomationApps(),
        fetchApprovedWebsites(cat),
        fetchAuditLogs(12),
        fetchMediaStatus(),
      ]);
      setApps(appsRes.apps);
      setWebsites(webRes.websites);
      setAudit(auditRes.records);
      setMediaStatus(mediaRes);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load automation data");
    }
  }

  useEffect(() => {
    void loadAll("");
  }, []);

  async function handleUniversalSearch(e: FormEvent) {
    e.preventDefault();
    const q = searchQuery.trim();
    if (!q) return;
    setError(null);
    try {
      let res: ToolActionResponse;
      if (selectedPlatform === "google") {
        res = await runGoogleSearch(q);
      } else if (selectedPlatform === "youtube") {
        res = await searchYouTube(q);
        setYtResults((res.data.results as YouTubeVideoItem[] | undefined) ?? []);
      } else {
        res = await searchInsidePlatform(selectedPlatform, q);
      }
      setLastAction(res);
      await refreshAuditAndMedia();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Platform search failed");
    }
  }

  async function handleYouTubePlay(e: FormEvent) {
    e.preventDefault();
    const q = ytQuery.trim();
    if (!q) return;
    setError(null);
    try {
      const res = await playYouTube(q);
      setLastAction(res);
      await refreshAuditAndMedia();
    } catch (err) {
      setError(err instanceof Error ? err.message : "YouTube playback failed");
    }
  }

  async function handleYouTubeSearchOnly() {
    const q = ytQuery.trim();
    if (!q) return;
    setError(null);
    try {
      const res = await searchYouTube(q);
      setYtResults((res.data.results as YouTubeVideoItem[] | undefined) ?? []);
      setLastAction(res);
      await refreshAuditAndMedia();
    } catch (err) {
      setError(err instanceof Error ? err.message : "YouTube search failed");
    }
  }

  async function handleMediaControl(action: string) {
    setError(null);
    try {
      const res = await controlMedia(action);
      setLastAction(res);
      await refreshAuditAndMedia();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Media control failed");
    }
  }

  async function handleLaunchApp(appName: string) {
    setError(null);
    try {
      const res = await launchAutomationApp(appName);
      setLastAction(res);
      await refreshAuditAndMedia();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to launch app");
    }
  }

  async function handleOpenWebsite(target: string) {
    setError(null);
    try {
      const res = await openApprovedWebsite(target);
      setLastAction(res);
      await refreshAuditAndMedia();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to open website");
    }
  }

  async function handleAddCustomPlatform(e: FormEvent) {
    e.preventDefault();
    setError(null);
    try {
      await addCustomPlatform({
        name: customName,
        base_url: customUrl,
        category: "custom",
        search_url_template: customSearchTpl.trim() || null,
      });
      setCustomName("");
      setCustomUrl("");
      setCustomSearchTpl("");
      setShowAddPlatform(false);
      await loadAll(category);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add custom platform");
    }
  }

  const filteredApps = apps.filter((a) =>
    !appFilter.trim()
      ? true
      : a.display_name.toLowerCase().includes(appFilter.trim().toLowerCase())
  );

  return (
    <div className="flex-1 space-y-5 overflow-y-auto pr-1">
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Universal Platform Search Center */}
      <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Universal Platform &amp; Search Center
            </h2>
            <p className="text-xs text-slate-400">
              Search directly inside supported platforms or open AI platforms safely.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowAddPlatform((v) => !v)}
            className="flex items-center gap-1 rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1.5 text-xs text-cyan-200 hover:bg-cyan-500/20"
          >
            <Plus className="h-3.5 w-3.5" />
            Add Platform
          </button>
        </div>

        <form onSubmit={(e) => void handleUniversalSearch(e)} className="grid grid-cols-1 gap-2 sm:grid-cols-12">
          <select
            value={selectedPlatform}
            onChange={(e) => setSelectedPlatform(e.target.value)}
            aria-label="Select search platform"
            className="rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none sm:col-span-3"
          >
            {websites.map((site) => (
              <option key={site.id} value={site.id}>
                {site.name} ({site.search_support === "open_only" ? "Open + Prep" : "Search"})
              </option>
            ))}
          </select>
          <div className="relative sm:col-span-7">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Enter search query or AI prompt..."
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] py-2 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={!searchQuery.trim()}
            className="rounded-lg bg-cyan-400 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-40 sm:col-span-2"
          >
            Run Search
          </button>
        </form>

        {lastAction && (
          <div className="mt-3 rounded-xl border border-slate-800 bg-slate-900/70 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
              <span>
                Status:{" "}
                <strong className={lastAction.success ? "text-emerald-300" : "text-amber-300"}>
                  {String(lastAction.data.action_kind ?? (lastAction.success ? "executed" : "failed"))}
                </strong>
                {lastAction.data.label ? ` • Destination: ${String(lastAction.data.label)}` : ""}
              </span>
              {Boolean(lastAction.data.url) && (
                <span className="truncate font-mono text-cyan-300">
                  {String(lastAction.data.url)}
                </span>
              )}
            </div>
            <p className="mt-1.5 whitespace-pre-wrap text-slate-200">{lastAction.message}</p>
          </div>
        )}

        {showAddPlatform && (
          <form
            onSubmit={(e) => void handleAddCustomPlatform(e)}
            className="mt-3 grid grid-cols-1 gap-2 rounded-xl border border-cyan-500/20 bg-slate-900/60 p-3 sm:grid-cols-12"
          >
            <input
              type="text"
              required
              value={customName}
              onChange={(e) => setCustomName(e.target.value)}
              placeholder="Platform Name"
              className="rounded border border-slate-700 bg-[#060a14] px-2.5 py-1.5 text-xs sm:col-span-3"
            />
            <input
              type="url"
              required
              value={customUrl}
              onChange={(e) => setCustomUrl(e.target.value)}
              placeholder="https://example.com"
              className="rounded border border-slate-700 bg-[#060a14] px-2.5 py-1.5 text-xs sm:col-span-4"
            />
            <input
              type="text"
              value={customSearchTpl}
              onChange={(e) => setCustomSearchTpl(e.target.value)}
              placeholder="Optional search URL: https://.../search?q={query}"
              className="rounded border border-slate-700 bg-[#060a14] px-2.5 py-1.5 text-xs sm:col-span-4"
            />
            <button
              type="submit"
              className="rounded bg-cyan-400 px-3 py-1.5 text-xs font-semibold text-slate-950 sm:col-span-1"
            >
              Save
            </button>
          </form>
        )}
      </section>

      {/* YouTube Music & Media Controls */}
      <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Music className="h-4 w-4 text-cyan-300" />
            <h2 className="text-sm font-semibold text-slate-100">YouTube Playback &amp; Media Controls</h2>
          </div>
          {mediaStatus && (
            <div className="text-xs text-slate-400">
              Playback: <span className="font-mono text-cyan-300">{mediaStatus.playback_state}</span>
              {mediaStatus.volume_percent !== null && (
                <span>
                  {" "}
                  &bull; Vol: {mediaStatus.volume_percent}%{mediaStatus.muted ? " (Muted)" : ""}
                </span>
              )}
            </div>
          )}
        </div>

        <form onSubmit={(e) => void handleYouTubePlay(e)} className="flex flex-wrap gap-2">
          <input
            type="text"
            value={ytQuery}
            onChange={(e) => setYtQuery(e.target.value)}
            placeholder="Song or video (e.g., Saiyaara)..."
            className="min-w-[220px] flex-1 rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
          />
          <button
            type="submit"
            disabled={!ytQuery.trim()}
            className="flex items-center gap-1.5 rounded-lg bg-cyan-400 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" />
            Play Song
          </button>
          <button
            type="button"
            disabled={!ytQuery.trim()}
            onClick={() => void handleYouTubeSearchOnly()}
            className="rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-2 text-xs text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-40"
          >
            Search YouTube
          </button>
        </form>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void handleMediaControl("previous")}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs hover:border-cyan-400/40"
          >
            <SkipBack className="h-3.5 w-3.5" /> Prev
          </button>
          <button
            type="button"
            onClick={() => void handleMediaControl("pause")}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs hover:border-cyan-400/40"
          >
            <Pause className="h-3.5 w-3.5" /> Pause
          </button>
          <button
            type="button"
            onClick={() => void handleMediaControl("resume")}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs hover:border-cyan-400/40"
          >
            <Play className="h-3.5 w-3.5" /> Resume
          </button>
          <button
            type="button"
            onClick={() => void handleMediaControl("next")}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs hover:border-cyan-400/40"
          >
            <SkipForward className="h-3.5 w-3.5" /> Next
          </button>
          <button
            type="button"
            onClick={() => void handleMediaControl("stop")}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs hover:border-cyan-400/40"
          >
            <Square className="h-3 w-3" /> Stop
          </button>
          <button
            type="button"
            onClick={() => void handleMediaControl("volume_down")}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs hover:border-cyan-400/40"
          >
            Vol -
          </button>
          <button
            type="button"
            onClick={() => void handleMediaControl("volume_up")}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs hover:border-cyan-400/40"
          >
            <Volume2 className="h-3.5 w-3.5" /> Vol +
          </button>
          <button
            type="button"
            onClick={() => void handleMediaControl("mute")}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs hover:border-cyan-400/40"
          >
            <VolumeX className="h-3.5 w-3.5" /> Mute
          </button>
          <button
            type="button"
            onClick={() => void handleMediaControl("unmute")}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs hover:border-cyan-400/40"
          >
            Unmute
          </button>
        </div>

        {ytResults.length > 0 && (
          <div className="mt-3 space-y-1.5 text-xs">
            {ytResults.map((v) => (
              <div
                key={v.url}
                className="flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2"
              >
                <div className="min-w-0">
                  <div className="truncate font-medium text-slate-100">
                    {v.index}. {v.title}
                  </div>
                  <div className="truncate text-[10px] text-slate-400">{v.url}</div>
                </div>
                <button
                  type="button"
                  onClick={() => void playYouTube(v.title)}
                  className="rounded border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1 text-[11px] text-cyan-200 hover:bg-cyan-500/20"
                >
                  Play
                </button>
              </div>
            ))}
          </div>
        )}
      </section>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Platforms Directory */}
        <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Globe className="h-4 w-4 text-cyan-300" />
              <h2 className="text-sm font-semibold text-slate-100">
                Platform Registry ({websites.length})
              </h2>
            </div>
            <select
              value={category}
              onChange={(e) => {
                setCategory(e.target.value);
                void loadAll(e.target.value);
              }}
              className="rounded-lg border border-slate-700 bg-[#060a14] px-2.5 py-1 text-xs text-slate-200"
            >
              {PLATFORM_CATEGORIES.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>
          <div className="grid max-h-72 grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2">
            {websites.map((site) => (
              <div
                key={site.id}
                className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs"
              >
                <div className="min-w-0 pr-2">
                  <div className="truncate font-medium text-slate-100">{site.name}</div>
                  <div className="truncate text-[10px] text-slate-400">{site.base_url}</div>
                </div>
                <button
                  type="button"
                  onClick={() => void handleOpenWebsite(site.id)}
                  className="flex items-center gap-1 rounded-md border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/20"
                >
                  <ExternalLink className="h-3 w-3" />
                  Open
                </button>
              </div>
            ))}
          </div>
        </section>

        {/* Windows Desktop Applications */}
        <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <AppWindow className="h-4 w-4 text-cyan-300" />
              <h2 className="text-sm font-semibold text-slate-100">
                Desktop Applications ({filteredApps.length})
              </h2>
            </div>
            <input
              type="text"
              value={appFilter}
              onChange={(e) => setAppFilter(e.target.value)}
              placeholder="Filter apps..."
              className="rounded-lg border border-slate-700 bg-[#060a14] px-2.5 py-1 text-xs text-slate-200"
            />
          </div>
          <div className="grid max-h-72 grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2">
            {filteredApps.map((app) => (
              <div
                key={app.id}
                className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs"
              >
                <div className="min-w-0 pr-2">
                  <div className="truncate font-medium text-slate-100">{app.display_name}</div>
                  <div className="text-[10px] text-slate-400">
                    {app.available ? app.source ?? "Installed" : "Not Found"}
                  </div>
                </div>
                <button
                  type="button"
                  disabled={!app.available}
                  onClick={() => void handleLaunchApp(app.aliases[0] ?? app.display_name)}
                  className="rounded-md border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-35"
                >
                  Launch
                </button>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Audit Trail */}
      <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
        <h2 className="mb-3 text-sm font-semibold text-slate-100">Recent Action Audit Log</h2>
        {audit.length === 0 ? (
          <p className="text-xs text-slate-400">No executed automation actions recorded yet.</p>
        ) : (
          <div className="space-y-2 text-xs">
            {audit.map((rec) => (
              <div
                key={rec.id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-900/50 px-3 py-2"
              >
                <div>
                  <span className="font-mono text-cyan-300">{rec.action_name}</span>
                  <span className="ml-2 text-slate-300">{rec.detail}</span>
                </div>
                <div className="flex items-center gap-2 text-[10px] uppercase text-slate-400">
                  <span>{rec.permission_result}</span>
                  <span>&bull;</span>
                  <span>{rec.execution_result}</span>
                  <span>&bull;</span>
                  <span>{rec.created_at}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
