import { app, BrowserWindow, ipcMain, Notification } from "electron";
import { ChildProcess, spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";

interface BackendLifecycleStatus {
  status: "starting" | "connected" | "error" | "stopped";
  message: string;
  url: string;
}

const BACKEND_HOST = "127.0.0.1";
const BACKEND_PORT = 8000;
const BACKEND_URL = `http://${BACKEND_HOST}:${BACKEND_PORT}`;
const DEV_SERVER_URL = process.env.VITE_DEV_SERVER_URL || "";
const APP_LAUNCH_ID = randomUUID();

const CUSTOM_USER_DATA_DIR = (process.env.JARVIS_USER_DATA_DIR || "").trim();
if (CUSTOM_USER_DATA_DIR) {
  app.setPath("userData", CUSTOM_USER_DATA_DIR);
} else if (app.isPackaged) {
  app.setPath("userData", path.join(app.getPath("appData"), "JARVIS AI 3.0"));
}

function writeElectronLog(level: string, message: string): void {
  try {
    const logDir = path.join(app.getPath("userData"), "data", "logs");
    fs.mkdirSync(logDir, { recursive: true });
    const line = `[${new Date().toISOString()}] [${level}] ${message}\n`;
    fs.appendFileSync(path.join(logDir, "electron-main.log"), line, "utf-8");
  } catch {
    // Non-fatal logging fallback
  }
}

let mainWindow: BrowserWindow | null = null;
let backendProcess: ChildProcess | null = null;
let managedBackendPid: number | null = null;
let isQuitting = false;

let currentBackendStatus: BackendLifecycleStatus = {
  status: "starting",
  message: "Initializing JARVIS backend...",
  url: BACKEND_URL,
};

function publishBackendStatus(status: BackendLifecycleStatus): void {
  currentBackendStatus = status;
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send("backend:status-changed", status);
  }
}

function resolveProjectRoot(): string {
  // In dev: dist-electron/main.js -> ../../ ; in packaged app: process.resourcesPath
  if (app.isPackaged) {
    return process.resourcesPath;
  }
  return path.resolve(__dirname, "..", "..");
}

function resolvePythonExecutable(projectRoot: string): string {
  const venvPython = path.join(projectRoot, ".venv", "Scripts", "python.exe");
  if (fs.existsSync(venvPython)) {
    return venvPython;
  }
  return "python";
}

function readEnvFileVar(envRoot: string, key: string): string | null {
  try {
    const envPath = path.join(envRoot, ".env");
    if (!fs.existsSync(envPath)) return null;
    const raw = fs.readFileSync(envPath, "utf-8");
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const eq = trimmed.indexOf("=");
      if (eq <= 0) continue;
      const name = trimmed.slice(0, eq).trim();
      if (name === key) {
        return trimmed.slice(eq + 1).trim().replace(/^['"]|['"]$/g, "");
      }
    }
  } catch {
    // Fall back to standard backend env loading.
  }
  return null;
}

function checkHealthOnce(): Promise<boolean> {
  return new Promise((resolve) => {
    const req = http.get(`${BACKEND_URL}/api/health`, { timeout: 1500 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function waitForBackendReady(timeoutMs = 20000): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await checkHealthOnce()) {
      return true;
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  return false;
}

async function startBackend(): Promise<BackendLifecycleStatus> {
  publishBackendStatus({
    status: "starting",
    message: "Checking JARVIS Python backend...",
    url: BACKEND_URL,
  });

  if (await checkHealthOnce()) {
    const ready: BackendLifecycleStatus = {
      status: "connected",
      message: "Connected to active JARVIS backend",
      url: BACKEND_URL,
    };
    publishBackendStatus(ready);
    return ready;
  }

  const projectRoot = resolveProjectRoot();
  const backendDir = path.join(projectRoot, "backend");
  const packagedBackendExe = path.join(backendDir, "jarvis-backend.exe");
  const usePackagedBackend = app.isPackaged && fs.existsSync(packagedBackendExe);
  const pythonExe = resolvePythonExecutable(projectRoot);

  if (!usePackagedBackend && !fs.existsSync(path.join(backendDir, "main.py"))) {
    const missing: BackendLifecycleStatus = {
      status: "error",
      message: `Backend entrypoint not found in ${backendDir}`,
      url: BACKEND_URL,
    };
    publishBackendStatus(missing);
    return missing;
  }

  const userDataDir = CUSTOM_USER_DATA_DIR || app.getPath("userData");
  const envRoot = app.isPackaged ? userDataDir : projectRoot;
  writeElectronLog(
    "INFO",
    `Launching backend (packaged=${usePackagedBackend}, userData=${userDataDir})`
  );
  const backendEnv: NodeJS.ProcessEnv = {
    ...process.env,
    JARVIS_APP_LAUNCH_ID: APP_LAUNCH_ID,
  };
  if (app.isPackaged) {
    fs.mkdirSync(userDataDir, { recursive: true });
    backendEnv.JARVIS_ENV = "production";
    backendEnv.JARVIS_APP_ROOT = projectRoot;
    backendEnv.JARVIS_USER_DATA_DIR = userDataDir;
  }
  for (const key of [
    "GROQ_API_KEY",
    "JARVIS_GROQ_MODEL",
    "GROQ_PRIMARY_MODEL",
    "GROQ_MODEL",
    "JARVIS_GROQ_FALLBACK_MODEL",
    "GROQ_FALLBACK_MODEL",
  ]) {
    const fileVal = readEnvFileVar(envRoot, key);
    if (fileVal) {
      backendEnv[key] = fileVal;
    } else if (fs.existsSync(path.join(envRoot, ".env"))) {
      delete backendEnv[key];
    }
  }

  backendProcess = usePackagedBackend
    ? spawn(packagedBackendExe, ["--host", BACKEND_HOST, "--port", String(BACKEND_PORT)], {
        cwd: backendDir,
        windowsHide: true,
        stdio: ["ignore", "pipe", "pipe"],
        env: backendEnv,
      })
    : spawn(
        pythonExe,
        ["-m", "uvicorn", "main:app", "--host", BACKEND_HOST, "--port", String(BACKEND_PORT)],
        {
          cwd: backendDir,
          windowsHide: true,
          stdio: ["ignore", "pipe", "pipe"],
          env: backendEnv,
        }
      );
  managedBackendPid = backendProcess.pid ?? null;

  backendProcess.stderr?.on("data", (chunk: Buffer) => {
    const text = chunk.toString("utf-8").trim();
    if (text) {
      console.error(`[backend] ${text}`);
    }
  });

  backendProcess.on("exit", (code) => {
    backendProcess = null;
    managedBackendPid = null;
    if (!isQuitting) {
      publishBackendStatus({
        status: "error",
        message: `Backend process exited unexpectedly (code ${code ?? "unknown"})`,
        url: BACKEND_URL,
      });
    }
  });

  const ok = await waitForBackendReady(usePackagedBackend ? 45000 : 20000);
  if (ok) {
    writeElectronLog("INFO", "Backend health check succeeded.");
    const connected: BackendLifecycleStatus = {
      status: "connected",
      message: "JARVIS backend online",
      url: BACKEND_URL,
    };
    publishBackendStatus(connected);
    return connected;
  }

  writeElectronLog("ERROR", "Timed out waiting for JARVIS backend health check.");
  const failed: BackendLifecycleStatus = {
    status: "error",
    message: "Timed out waiting for JARVIS backend health check.",
    url: BACKEND_URL,
  };
  publishBackendStatus(failed);
  return failed;
}

function stopBackendProcess(): void {
  if (!managedBackendPid && !backendProcess) {
    return;
  }
  const pid = managedBackendPid;
  backendProcess = null;
  managedBackendPid = null;

  if (pid && process.platform === "win32") {
    try {
      spawn("taskkill", ["/PID", String(pid), "/T", "/F"], { windowsHide: true });
    } catch {
      // Best-effort cleanup on shutdown
    }
  }
  publishBackendStatus({
    status: "stopped",
    message: "Backend stopped",
    url: BACKEND_URL,
  });
}

function resolveIconPath(): string | undefined {
  const candidates = [
    path.resolve(__dirname, "..", "electron", "assets", "icon.ico"),
    path.resolve(__dirname, "..", "electron", "assets", "icon.png"),
    path.resolve(__dirname, "..", "dist", "icon.png"),
    path.resolve(__dirname, "..", "public", "icon.png"),
  ];
  return candidates.find((p) => fs.existsSync(p));
}

function createMainWindow(): void {
  mainWindow = new BrowserWindow({
    width: 1320,
    height: 840,
    minWidth: 1024,
    minHeight: 680,
    frame: false,
    backgroundColor: "#040812",
    title: "JARVIS AI 3.0",
    icon: resolveIconPath(),
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  mainWindow.on("maximize", () => {
    mainWindow?.webContents.send("window:maximized-changed", true);
  });
  mainWindow.on("unmaximize", () => {
    mainWindow?.webContents.send("window:maximized-changed", false);
  });

  if (DEV_SERVER_URL) {
    void mainWindow.loadURL(DEV_SERVER_URL);
  } else {
    void mainWindow.loadFile(path.resolve(__dirname, "..", "dist", "index.html"));
  }
}

ipcMain.handle("window:minimize", () => {
  mainWindow?.minimize();
});

ipcMain.handle("window:toggleMaximize", () => {
  if (!mainWindow) return false;
  if (mainWindow.isMaximized()) {
    mainWindow.unmaximize();
    return false;
  }
  mainWindow.maximize();
  return true;
});

ipcMain.handle("window:close", () => {
  mainWindow?.close();
});

ipcMain.handle("window:isMaximized", () => {
  return mainWindow?.isMaximized() ?? false;
});

ipcMain.on("app:launch-id", (event) => {
  event.returnValue = APP_LAUNCH_ID;
});

ipcMain.handle("backend:status", () => {
  return currentBackendStatus;
});

ipcMain.handle("backend:restart", async () => {
  stopBackendProcess();
  await new Promise((r) => setTimeout(r, 300));
  return startBackend();
});

ipcMain.handle("notification:show", (_event, payload: { title?: string; body?: string }) => {
  if (!Notification.isSupported()) {
    console.warn("[notification] Native Windows notifications not supported in this runtime.");
    return false;
  }
  const safeTitle = String(payload?.title || "JARVIS AI 3.0").trim().slice(0, 140) || "JARVIS AI 3.0";
  const safeBody = String(payload?.body || "").trim().slice(0, 400);
  try {
    const toast = new Notification({
      title: safeTitle,
      body: safeBody,
      icon: resolveIconPath(),
    });
    toast.on("show", () => {
      console.info(`[notification] Delivered toast (title_len=${safeTitle.length})`);
    });
    toast.on("failed", (_ev, errorText) => {
      console.error(`[notification] Delivery failed: ${errorText}`);
    });
    toast.on("click", () => {
      if (mainWindow && !mainWindow.isDestroyed()) {
        if (mainWindow.isMinimized()) mainWindow.restore();
        mainWindow.focus();
      }
    });
    toast.show();
    return true;
  } catch (err) {
    console.error(
      `[notification] Failed to show native toast: ${err instanceof Error ? err.message : String(err)}`
    );
    return false;
  }
});

app.whenReady().then(async () => {
  app.setAppUserModelId("com.jarvis.ai.v3");
  createMainWindow();
  await startBackend();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createMainWindow();
    }
  });
});

app.on("before-quit", () => {
  isQuitting = true;
  stopBackendProcess();
});

app.on("window-all-closed", () => {
  isQuitting = true;
  stopBackendProcess();
  if (process.platform !== "darwin") {
    app.quit();
  }
});
