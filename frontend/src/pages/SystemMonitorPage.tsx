import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AppWindow,
  Battery,
  BatteryCharging,
  Bluetooth,
  Cpu,
  HardDrive,
  Lock,
  Monitor,
  Power,
  RefreshCw,
  ShieldAlert,
  Sun,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
  XCircle,
} from "lucide-react";
import {
  closeSystemProcess,
  controlSystemBluetooth,
  controlSystemBrightness,
  controlSystemPower,
  controlSystemVolume,
  controlSystemWifi,
  controlSystemWindow,
  fetchSystemOverview,
  fetchSystemProcesses,
} from "../services/api";
import type {
  SystemOverviewResponse,
  SystemProcessWindow,
  ToolExecutionResponse,
} from "../types/jarvis";

interface SystemMonitorPageProps {
  backendConnected: boolean;
}

interface PendingAction {
  title: string;
  description: string;
  run: () => Promise<ToolExecutionResponse>;
}

export function SystemMonitorPage({ backendConnected }: SystemMonitorPageProps) {
  const [overview, setOverview] = useState<SystemOverviewResponse | null>(null);
  const [windows, setWindows] = useState<SystemProcessWindow[]>([]);
  const [loading, setLoading] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [volumeDraft, setVolumeDraft] = useState<number>(50);
  const [brightnessDraft, setBrightnessDraft] = useState<number>(50);
  const [pendingAction, setPendingAction] = useState<PendingAction | null>(null);

  const loadSnapshot = useCallback(async () => {
    if (!backendConnected) {
      return;
    }
    setLoading(true);
    setErrorMessage(null);
    try {
      const [ov, procRes] = await Promise.all([
        fetchSystemOverview(),
        fetchSystemProcesses().catch(() => null),
      ]);
      setOverview(ov);
      if (typeof ov.volume?.volume_percent === "number") {
        setVolumeDraft(ov.volume.volume_percent);
      }
      if (typeof ov.brightness?.brightness_percent === "number") {
        setBrightnessDraft(ov.brightness.brightness_percent);
      }
      const procWindows = (procRes?.data?.windows as SystemProcessWindow[] | undefined) ?? [];
      setWindows(procWindows);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to load system status.");
    } finally {
      setLoading(false);
    }
  }, [backendConnected]);

  useEffect(() => {
    if (backendConnected) {
      void loadSnapshot();
    }
  }, [backendConnected, loadSnapshot]);

  async function executeAndRefresh(label: string, fn: () => Promise<ToolExecutionResponse>) {
    setBusyAction(label);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const res = await fn();
      if (res.success) {
        setStatusMessage(res.message);
      } else {
        setErrorMessage(res.message);
      }
      await loadSnapshot();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : `${label} failed.`);
    } finally {
      setBusyAction(null);
    }
  }

  async function confirmPendingAction() {
    if (!pendingAction) return;
    const action = pendingAction;
    setPendingAction(null);
    await executeAndRefresh(action.title, action.run);
  }

  const sys = overview?.system_info;
  const vol = overview?.volume;
  const bright = overview?.brightness;
  const battery = overview?.battery;
  const wifi = overview?.wifi;
  const bt = overview?.bluetooth;

  return (
    <section className="flex flex-1 flex-col gap-4 overflow-y-auto pr-1">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-cyan-500/20 bg-[#0a101e]/90 px-5 py-4">
        <div>
          <div className="flex items-center gap-2">
            <Activity className="h-5 w-5 text-cyan-400" />
            <h2 className="text-lg font-semibold text-slate-100">System Monitor & Device Control</h2>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Live Windows 11 hardware telemetry and verified controls routed through ToolRegistry.
          </p>
        </div>

        <button
          type="button"
          disabled={loading || !backendConnected}
          onClick={() => void loadSnapshot()}
          className="inline-flex items-center gap-2 rounded-lg border border-cyan-400/35 bg-cyan-500/15 px-3.5 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-45"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh Status
        </button>
      </div>

      {!backendConnected && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-950/25 px-4 py-3 text-xs text-amber-200">
          Backend disconnected. Start the FastAPI backend to read live Windows telemetry and execute system controls.
        </div>
      )}

      {statusMessage && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/30 px-4 py-2.5 text-xs text-emerald-200">
          {statusMessage}
        </div>
      )}

      {errorMessage && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 px-4 py-2.5 text-xs text-rose-200">
          {errorMessage}
        </div>
      )}

      {/* Confirmation prompt for Category B actions */}
      {pendingAction && (
        <div
          role="dialog"
          aria-label="Confirm System Action"
          className="rounded-2xl border border-amber-400/45 bg-amber-950/30 p-4"
        >
          <div className="flex items-start gap-3">
            <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-300" />
            <div className="flex-1">
              <h3 className="text-sm font-semibold text-amber-100">{pendingAction.title}</h3>
              <p className="mt-1 text-xs text-amber-200/85">{pendingAction.description}</p>
              <div className="mt-3 flex gap-2">
                <button
                  type="button"
                  onClick={() => void confirmPendingAction()}
                  className="rounded-lg border border-amber-400/50 bg-amber-500/20 px-3 py-1.5 text-xs font-medium text-amber-100 hover:bg-amber-500/30"
                >
                  Confirm & Execute
                </button>
                <button
                  type="button"
                  onClick={() => setPendingAction(null)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800"
                >
                  Cancel
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Audio & Display Controls */}
      <div className="grid gap-4 md:grid-cols-2">
        {/* Master Volume */}
        <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-100">
              {vol?.muted ? (
                <VolumeX className="h-4 w-4 text-rose-400" />
              ) : (
                <Volume2 className="h-4 w-4 text-cyan-400" />
              )}
              <span>Master Volume</span>
            </div>
            <span className="text-xs font-semibold text-cyan-300">
              {vol?.supported
                ? `${vol.volume_percent ?? volumeDraft}% ${vol.muted ? "(Muted)" : ""}`
                : "Unavailable"}
            </span>
          </div>

          {vol?.error ? (
            <p className="mt-2 text-xs text-rose-300">{vol.error}</p>
          ) : (
            <div className="mt-3 space-y-3">
              <input
                aria-label="Master Volume Slider"
                type="range"
                min={0}
                max={100}
                value={volumeDraft}
                disabled={!backendConnected || busyAction !== null}
                onChange={(e) => setVolumeDraft(Number(e.target.value))}
                onMouseUp={() =>
                  void executeAndRefresh("Set volume", () =>
                    controlSystemVolume({ action: "volume_set", volume_percent: volumeDraft })
                  )
                }
                onKeyUp={() =>
                  void executeAndRefresh("Set volume", () =>
                    controlSystemVolume({ action: "volume_set", volume_percent: volumeDraft })
                  )
                }
                className="w-full accent-cyan-400"
              />
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={!backendConnected || busyAction !== null}
                  onClick={() =>
                    void executeAndRefresh("Apply volume", () =>
                      controlSystemVolume({ action: "volume_set", volume_percent: volumeDraft })
                    )
                  }
                  className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 text-xs text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-45"
                >
                  Apply ({volumeDraft}%)
                </button>
                <button
                  type="button"
                  disabled={!backendConnected || busyAction !== null}
                  onClick={() =>
                    void executeAndRefresh(vol?.muted ? "Unmute" : "Mute", () =>
                      controlSystemVolume({ action: vol?.muted ? "unmute" : "mute" })
                    )
                  }
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-45"
                >
                  {vol?.muted ? "Unmute" : "Mute"}
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Display Brightness */}
        <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-100">
              <Sun className="h-4 w-4 text-amber-400" />
              <span>Display Brightness</span>
            </div>
            <span className="text-xs font-semibold text-amber-300">
              {bright?.supported
                ? `${bright.brightness_percent ?? brightnessDraft}%`
                : "Unsupported"}
            </span>
          </div>

          {!bright?.supported || bright?.error ? (
            <p className="mt-2 text-xs text-amber-200/85">
              {bright?.error || "Hardware brightness control is unavailable on this display."}
            </p>
          ) : (
            <div className="mt-3 space-y-3">
              <input
                aria-label="Display Brightness Slider"
                type="range"
                min={0}
                max={100}
                value={brightnessDraft}
                disabled={!backendConnected || busyAction !== null}
                onChange={(e) => setBrightnessDraft(Number(e.target.value))}
                onMouseUp={() =>
                  void executeAndRefresh("Set brightness", () =>
                    controlSystemBrightness({ action: "set", percent: brightnessDraft })
                  )
                }
                className="w-full accent-amber-400"
              />
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={!backendConnected || busyAction !== null}
                  onClick={() =>
                    void executeAndRefresh("Apply brightness", () =>
                      controlSystemBrightness({ action: "set", percent: brightnessDraft })
                    )
                  }
                  className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-xs text-amber-200 hover:bg-amber-500/20 disabled:opacity-45"
                >
                  Apply ({brightnessDraft}%)
                </button>
                <button
                  type="button"
                  disabled={!backendConnected || busyAction !== null}
                  onClick={() =>
                    void executeAndRefresh("Decrease brightness", () =>
                      controlSystemBrightness({ action: "down" })
                    )
                  }
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-45"
                >
                  -10%
                </button>
                <button
                  type="button"
                  disabled={!backendConnected || busyAction !== null}
                  onClick={() =>
                    void executeAndRefresh("Increase brightness", () =>
                      controlSystemBrightness({ action: "up" })
                    )
                  }
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-45"
                >
                  +10%
                </button>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Telemetry Grid */}
      <div className="grid gap-4 md:grid-cols-3">
        {/* CPU / RAM / Disk / GPU */}
        <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
          <div className="mb-3 flex items-center gap-2 text-sm font-medium text-slate-100">
            <Cpu className="h-4 w-4 text-cyan-400" />
            <span>Compute & Storage</span>
          </div>
          {sys?.error ? (
            <p className="text-xs text-rose-300">{sys.error}</p>
          ) : sys ? (
            <dl className="space-y-2 text-xs">
              <div className="flex justify-between">
                <dt className="text-slate-400">CPU Usage</dt>
                <dd className="font-medium text-slate-100">
                  {sys.cpu_percent ?? "—"}% ({sys.cpu_cores_logical ?? "?"} threads)
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-400">RAM</dt>
                <dd className="font-medium text-slate-100">
                  {sys.ram_percent ?? "—"}% ({sys.ram_used_gb ?? "—"} / {sys.ram_total_gb ?? "—"} GB)
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-400">Disk Free</dt>
                <dd className="font-medium text-slate-100">
                  {sys.disk_free_gb ?? "—"} / {sys.disk_total_gb ?? "—"} GB ({sys.disk_percent ?? "—"}%)
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-400">GPU</dt>
                <dd className="text-right font-medium text-slate-100">
                  {sys.gpu?.available
                    ? `${sys.gpu.name} (${sys.gpu.temperature_c ?? "?"}°C)`
                    : "Not detected"}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-400">Uptime</dt>
                <dd className="font-medium text-slate-100">{sys.uptime_hours ?? "—"} hrs</dd>
              </div>
            </dl>
          ) : (
            <p className="text-xs text-slate-500">No telemetry loaded yet.</p>
          )}
        </div>

        {/* Battery & Power */}
        <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-100">
              {battery?.charging ? (
                <BatteryCharging className="h-4 w-4 text-emerald-400" />
              ) : (
                <Battery className="h-4 w-4 text-cyan-400" />
              )}
              <span>Battery & Power</span>
            </div>
            {battery?.low_battery_warning && (
              <span className="rounded bg-rose-500/20 px-2 py-0.5 text-[10px] font-semibold text-rose-300">
                LOW
              </span>
            )}
          </div>

          {battery?.error ? (
            <p className="text-xs text-rose-300">{battery.error}</p>
          ) : battery?.present ? (
            <dl className="space-y-2 text-xs">
              <div className="flex justify-between">
                <dt className="text-slate-400">Charge</dt>
                <dd className="font-medium text-slate-100">{battery.percent ?? "—"}%</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-400">AC Power</dt>
                <dd className="font-medium text-slate-100">
                  {battery.charging ? "Charging" : battery.ac_connected ? "Plugged in" : "On battery"}
                </dd>
              </div>
              {battery.minutes_remaining !== null && (
                <div className="flex justify-between">
                  <dt className="text-slate-400">Remaining</dt>
                  <dd className="font-medium text-slate-100">{battery.minutes_remaining} min</dd>
                </div>
              )}
              {battery.health_percent !== null && (
                <div className="flex justify-between">
                  <dt className="text-slate-400">Health</dt>
                  <dd className="font-medium text-slate-100">{battery.health_percent}%</dd>
                </div>
              )}
            </dl>
          ) : (
            <p className="text-xs text-slate-400">
              {overview ? "No battery reported by Windows." : "Loading battery telemetry..."}
            </p>
          )}

          <div className="mt-4 flex flex-wrap gap-1.5 border-t border-slate-800 pt-3">
            <button
              type="button"
              disabled={!backendConnected || busyAction !== null}
              onClick={() =>
                void executeAndRefresh("Lock PC", () => controlSystemPower({ action: "lock" }))
              }
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:opacity-45"
            >
              <Lock className="h-3 w-3" /> Lock
            </button>
            <button
              type="button"
              disabled={!backendConnected || busyAction !== null}
              onClick={() =>
                setPendingAction({
                  title: "Confirm Sleep",
                  description: "Put this Windows laptop into sleep mode now?",
                  run: () => controlSystemPower({ action: "sleep", user_confirmed: true }),
                })
              }
              className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:opacity-45"
            >
              Sleep
            </button>
            <button
              type="button"
              disabled={!backendConnected || busyAction !== null}
              onClick={() =>
                setPendingAction({
                  title: "Confirm Restart",
                  description:
                    "Restart this Windows computer in 10 seconds? Save open work before confirming.",
                  run: () =>
                    controlSystemPower({ action: "restart", delay_seconds: 10, user_confirmed: true }),
                })
              }
              className="inline-flex items-center gap-1 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2 py-1 text-[11px] text-amber-200 hover:bg-amber-500/20 disabled:opacity-45"
            >
              <Power className="h-3 w-3" /> Restart
            </button>
            <button
              type="button"
              disabled={!backendConnected || busyAction !== null}
              onClick={() =>
                setPendingAction({
                  title: "Confirm Shutdown",
                  description:
                    "Shut down this Windows computer in 10 seconds? Save open work before confirming.",
                  run: () =>
                    controlSystemPower({ action: "shutdown", delay_seconds: 10, user_confirmed: true }),
                })
              }
              className="rounded-lg border border-rose-500/35 bg-rose-500/10 px-2 py-1 text-[11px] text-rose-200 hover:bg-rose-500/20 disabled:opacity-45"
            >
              Shut Down
            </button>
          </div>
        </div>

        {/* Wi-Fi & Bluetooth */}
        <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
          <div className="mb-3 flex items-center gap-2 text-sm font-medium text-slate-100">
            {wifi?.connected ? (
              <Wifi className="h-4 w-4 text-cyan-400" />
            ) : (
              <WifiOff className="h-4 w-4 text-slate-400" />
            )}
            <span>Connectivity</span>
          </div>

          <div className="space-y-3 text-xs">
            <div>
              <div className="flex justify-between">
                <span className="text-slate-400">Wi-Fi</span>
                <span className="font-medium text-slate-100">
                  {wifi?.error
                    ? "Unavailable"
                    : wifi?.connected
                      ? wifi.ssid || "Connected"
                      : wifi?.state || "Disconnected"}
                </span>
              </div>
              <div className="mt-2 flex flex-wrap gap-1.5">
                <button
                  type="button"
                  disabled={!backendConnected || busyAction !== null}
                  onClick={() =>
                    void executeAndRefresh("Enable Wi-Fi", () =>
                      controlSystemWifi({ action: "enable" })
                    )
                  }
                  className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-2 py-1 text-[11px] text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-45"
                >
                  Enable Wi-Fi
                </button>
                <button
                  type="button"
                  disabled={!backendConnected || busyAction !== null}
                  onClick={() =>
                    setPendingAction({
                      title: "Confirm Disable Wi-Fi",
                      description: "Disable the Wi-Fi adapter? Network connectivity will drop.",
                      run: () => controlSystemWifi({ action: "disable", user_confirmed: true }),
                    })
                  }
                  className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-2 py-1 text-[11px] text-amber-200 hover:bg-amber-500/20 disabled:opacity-45"
                >
                  Disable Wi-Fi
                </button>
              </div>
            </div>

            <div className="border-t border-slate-800 pt-2.5">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1 text-slate-400">
                  <Bluetooth className="h-3.5 w-3.5 text-sky-400" /> Bluetooth
                </span>
                <span className="font-medium text-slate-100">
                  {bt?.error
                    ? "Unavailable"
                    : bt?.enabled
                      ? `Enabled (${bt.connected_devices?.length ?? 0} connected)`
                      : bt?.state || "Unknown"}
                </span>
              </div>
              <div className="mt-2 flex flex-wrap gap-1.5">
                <button
                  type="button"
                  disabled={!backendConnected || busyAction !== null}
                  onClick={() =>
                    void executeAndRefresh("Enable Bluetooth", () =>
                      controlSystemBluetooth({ action: "enable" })
                    )
                  }
                  className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-2 py-1 text-[11px] text-sky-200 hover:bg-sky-500/20 disabled:opacity-45"
                >
                  Enable BT
                </button>
                <button
                  type="button"
                  disabled={!backendConnected || busyAction !== null}
                  onClick={() =>
                    setPendingAction({
                      title: "Confirm Disable Bluetooth",
                      description: "Disable the Bluetooth radio and disconnect Bluetooth devices?",
                      run: () =>
                        controlSystemBluetooth({ action: "disable", user_confirmed: true }),
                    })
                  }
                  className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-2 py-1 text-[11px] text-amber-200 hover:bg-amber-500/20 disabled:opacity-45"
                >
                  Disable BT
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Environment & Active Application */}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4 text-xs">
          <div className="mb-2 flex items-center gap-2 text-sm font-medium text-slate-100">
            <HardDrive className="h-4 w-4 text-cyan-400" />
            <span>Environment & Active Window</span>
          </div>
          <p className="text-slate-400">OS: {sys?.os_version ?? "—"}</p>
          <p className="mt-1 text-slate-400">
            Displays: {sys?.displays?.length ? `${sys.displays.length} active` : "—"}
          </p>
          <p className="mt-1 text-slate-300">
            Active App:{" "}
            <span className="font-medium text-cyan-300">
              {overview?.active_application
                ? `${overview.active_application.process_name} — ${overview.active_application.title}`
                : "Unavailable"}
            </span>
          </p>
        </div>

        {/* Open Application Windows */}
        <div className="rounded-2xl border border-slate-800 bg-[#0a101e]/90 p-4">
          <div className="mb-2 flex items-center gap-2 text-sm font-medium text-slate-100">
            <AppWindow className="h-4 w-4 text-cyan-400" />
            <span>Running Applications ({windows.length})</span>
          </div>
          {windows.length === 0 ? (
            <p className="text-xs text-slate-500">No visible application windows reported.</p>
          ) : (
            <ul className="max-h-40 space-y-1.5 overflow-y-auto pr-1 text-xs">
              {windows.slice(0, 10).map((win) => (
                <li
                  key={`${win.hwnd}-${win.pid}`}
                  className="flex items-center justify-between gap-2 rounded-lg border border-slate-800/80 bg-slate-900/60 px-2.5 py-1.5"
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-medium text-slate-200">{win.process_name}</div>
                    <div className="truncate text-[11px] text-slate-400">{win.title}</div>
                  </div>
                  <div className="flex shrink-0 gap-1">
                    <button
                      type="button"
                      disabled={busyAction !== null}
                      onClick={() =>
                        void executeAndRefresh(`Focus ${win.process_name}`, () =>
                          controlSystemWindow({ action: "focus", target: win.process_name })
                        )
                      }
                      className="rounded border border-slate-700 px-1.5 py-0.5 text-[10px] text-slate-200 hover:bg-slate-800"
                    >
                      <Monitor className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      disabled={busyAction !== null}
                      onClick={() =>
                        setPendingAction({
                          title: `Confirm Close ${win.process_name}`,
                          description: `Close "${win.title}" (${win.process_name})? Unsaved work inside the app could be affected.`,
                          run: () =>
                            closeSystemProcess({ target: win.process_name, user_confirmed: true }),
                        })
                      }
                      className="rounded border border-rose-500/35 px-1.5 py-0.5 text-[10px] text-rose-300 hover:bg-rose-500/20"
                    >
                      <XCircle className="h-3 w-3" />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </section>
  );
}
