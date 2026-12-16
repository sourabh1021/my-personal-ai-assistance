import { contextBridge, ipcRenderer } from "electron";

export interface BackendLifecycleStatus {
  status: "starting" | "connected" | "error" | "stopped";
  message: string;
  url: string;
}

const jarvisDesktopApi = {
  platform: process.platform,
  appLaunchId: String(ipcRenderer.sendSync("app:launch-id") || ""),
  minimizeWindow: (): Promise<void> => ipcRenderer.invoke("window:minimize"),
  toggleMaximizeWindow: (): Promise<boolean> => ipcRenderer.invoke("window:toggleMaximize"),
  closeWindow: (): Promise<void> => ipcRenderer.invoke("window:close"),
  isWindowMaximized: (): Promise<boolean> => ipcRenderer.invoke("window:isMaximized"),
  getBackendStatus: (): Promise<BackendLifecycleStatus> =>
    ipcRenderer.invoke("backend:status"),
  restartBackend: (): Promise<BackendLifecycleStatus> =>
    ipcRenderer.invoke("backend:restart"),
  showNotification: (title: string, body: string): Promise<boolean> =>
    ipcRenderer.invoke("notification:show", { title, body }),
  onBackendStatus: (callback: (status: BackendLifecycleStatus) => void): (() => void) => {
    const listener = (_event: Electron.IpcRendererEvent, status: BackendLifecycleStatus) => {
      callback(status);
    };
    ipcRenderer.on("backend:status-changed", listener);
    return () => ipcRenderer.removeListener("backend:status-changed", listener);
  },
  onMaximizeChange: (callback: (isMaximized: boolean) => void): (() => void) => {
    const listener = (_event: Electron.IpcRendererEvent, maximized: boolean) => {
      callback(maximized);
    };
    ipcRenderer.on("window:maximized-changed", listener);
    return () => ipcRenderer.removeListener("window:maximized-changed", listener);
  },
};

contextBridge.exposeInMainWorld("jarvisDesktop", jarvisDesktopApi);
