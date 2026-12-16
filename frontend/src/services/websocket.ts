import type { WsEvent } from "../types/jarvis";

export type WsStatus = "connecting" | "connected" | "disconnected";

function getWsUrl(): string {
  if (typeof window !== "undefined" && window.location.protocol === "file:") {
    return "ws://127.0.0.1:8000/ws";
  }
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}/ws`;
}

export class JarvisWebSocket {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private closedByCaller = false;
  private reconnectAttempt = 0;

  constructor(
    private readonly onEvent: (event: WsEvent) => void,
    private readonly onStatusChange: (status: WsStatus) => void
  ) {}

  connect(): void {
    this.closedByCaller = false;
    this.onStatusChange("connecting");

    const socket = new WebSocket(getWsUrl());
    this.ws = socket;

    socket.onopen = () => {
      this.reconnectAttempt = 0;
      this.onStatusChange("connected");
    };

    socket.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(msg.data) as WsEvent;
        this.onEvent(parsed);
      } catch {
        // Ignore malformed frames
      }
    };

    socket.onclose = () => {
      this.onStatusChange("disconnected");
      if (!this.closedByCaller) {
        const delayMs = Math.min(5000, 600 * Math.pow(2, this.reconnectAttempt));
        this.reconnectAttempt += 1;
        this.reconnectTimer = window.setTimeout(() => this.connect(), delayMs);
      }
    };

    socket.onerror = () => {
      socket.close();
    };
  }

  sendPing(): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "ping", payload: { ts: Date.now() } }));
    }
  }

  disconnect(): void {
    this.closedByCaller = true;
    this.reconnectAttempt = 0;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.ws?.close();
    this.ws = null;
  }
}
