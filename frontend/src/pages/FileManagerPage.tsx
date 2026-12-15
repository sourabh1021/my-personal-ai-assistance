import { FormEvent, useEffect, useState } from "react";
import { FileText, Folder, FolderOpen, Search } from "lucide-react";
import {
  fetchKnownFolders,
  openFileTarget,
  searchFiles,
  selectFileResult,
} from "../services/api";
import type { FileMatch, KnownFolder } from "../types/jarvis";

export function FileManagerPage() {
  const [folders, setFolders] = useState<KnownFolder[]>([]);
  const [query, setQuery] = useState("");
  const [extension, setExtension] = useState("");
  const [selectedRoot, setSelectedRoot] = useState("");
  const [results, setResults] = useState<FileMatch[]>([]);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void fetchKnownFolders()
      .then((res) => setFolders(res.folders))
      .catch((err) =>
        setError(err instanceof Error ? err.message : "Failed to load user folders")
      );
  }, []);

  async function handleSearch(e: FormEvent) {
    e.preventDefault();
    setError(null);
    try {
      const res = await searchFiles(query, extension, selectedRoot);
      const list = (res.data.results as FileMatch[] | undefined) ?? [];
      setResults(list);
      setStatusMessage(
        list.length > 0 ? `Found ${list.length} matching item(s).` : res.message
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "File search failed");
    }
  }

  async function handleOpenFolder(key: string) {
    setError(null);
    try {
      const res = await openFileTarget(key);
      setStatusMessage(res.message);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to open folder");
    }
  }

  async function handleSelect(index: number, openContaining = false) {
    setError(null);
    try {
      const res = await selectFileResult(index, openContaining);
      setStatusMessage(res.message);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to open item");
    }
  }

  return (
    <div className="flex-1 space-y-5 overflow-y-auto pr-1">
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}
      {statusMessage && (
        <div className="rounded-xl border border-cyan-500/30 bg-cyan-950/30 px-4 py-2.5 text-xs text-cyan-200">
          {statusMessage}
        </div>
      )}

      {/* Quick Windows Folders */}
      <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
        <h2 className="mb-3 text-sm font-semibold text-slate-100">Quick Windows Folders</h2>
        <div className="flex flex-wrap gap-2">
          {folders.map((folder) => (
            <button
              key={folder.key}
              type="button"
              disabled={!folder.exists}
              onClick={() => void handleOpenFolder(folder.key)}
              className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-2 text-xs text-slate-200 hover:border-cyan-400/40 hover:text-cyan-200 disabled:opacity-40"
            >
              <Folder className="h-3.5 w-3.5 text-cyan-300" />
              {folder.label}
            </button>
          ))}
        </div>
      </section>

      {/* Scoped File & Folder Search */}
      <section className="rounded-2xl border border-cyan-500/15 bg-[#0a101e]/90 p-5">
        <h2 className="mb-3 text-sm font-semibold text-slate-100">Search Files &amp; Folders</h2>
        <form onSubmit={(e) => void handleSearch(e)} className="grid grid-cols-1 gap-2 sm:grid-cols-12">
          <div className="relative sm:col-span-6">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search name (e.g., Python project)..."
              className="w-full rounded-lg border border-slate-700/80 bg-[#060a14] py-2 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <input
            type="text"
            value={extension}
            onChange={(e) => setExtension(e.target.value)}
            placeholder="Ext (e.g. py, pdf)"
            className="rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none sm:col-span-2"
          />
          <select
            value={selectedRoot}
            onChange={(e) => setSelectedRoot(e.target.value)}
            className="rounded-lg border border-slate-700/80 bg-[#060a14] px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none sm:col-span-2"
          >
            <option value="">All User Folders</option>
            {folders
              .filter((f) => f.exists)
              .map((f) => (
                <option key={f.key} value={f.key}>
                  {f.label}
                </option>
              ))}
          </select>
          <button
            type="submit"
            className="rounded-lg bg-cyan-400 px-3 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-300 sm:col-span-2"
          >
            Search
          </button>
        </form>

        <div className="mt-4 space-y-2">
          {results.length === 0 ? (
            <p className="text-xs text-slate-400">
              Search results appear here with numbers so you can also say &ldquo;Open number 1&rdquo;
              by voice or text.
            </p>
          ) : (
            results.map((item) => (
              <div
                key={item.path}
                className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2.5 text-xs"
              >
                <div className="flex min-w-0 flex-1 items-center gap-2.5">
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-cyan-500/15 font-mono text-[11px] font-semibold text-cyan-300">
                    {item.index}
                  </span>
                  {item.is_dir ? (
                    <Folder className="h-4 w-4 shrink-0 text-amber-300" />
                  ) : (
                    <FileText className="h-4 w-4 shrink-0 text-sky-300" />
                  )}
                  <div className="min-w-0">
                    <div className="truncate font-medium text-slate-100">{item.name}</div>
                    <div className="truncate text-[10px] text-slate-400">{item.path}</div>
                  </div>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => void handleSelect(item.index, false)}
                    className="rounded-md border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/20"
                  >
                    Open
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleSelect(item.index, true)}
                    className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700"
                  >
                    <FolderOpen className="h-3 w-3" />
                    Folder
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </section>
    </div>
  );
}
