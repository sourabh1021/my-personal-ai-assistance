import type { AssistantState } from "../../types/jarvis";

export type CameraPreset = "front" | "side" | "rear" | "closeup";

export interface VisemeFrame {
  viseme: string;
  jaw_open: number;
  lip_round: number;
  lip_wide: number;
  duration_ms: number;
}

export interface AvatarModelInfo {
  modelPath: string;
  label: string;
  isRiggedGltf: boolean;
  hasFullVisemeMorphs: boolean;
  animations: string[];
  morphTargets: string[];
}

export const DEFAULT_AVATAR_MODEL_URL = "./models/jarvis_avatar.glb";

export const CAMERA_PRESETS: Record<
  CameraPreset,
  { position: [number, number, number]; target: [number, number, number] }
> = {
  front: { position: [0, 2.0, 5.2], target: [0, 1.55, 0] },
  side: { position: [5.0, 2.0, 0.2], target: [0, 1.55, 0] },
  rear: { position: [0, 2.1, -5.2], target: [0, 1.55, 0] },
  closeup: { position: [0, 2.55, 2.5], target: [0, 2.4, 0] },
};

export const STATE_COLORS: Record<AssistantState, string> = {
  idle: "#22d3ee",
  listening: "#34d399",
  processing: "#38bdf8",
  speaking: "#67e8f9",
  interrupted: "#fbbf24",
  executing_action: "#818cf8",
  error: "#f43f5e",
  offline: "#64748b",
};

export const STATE_LABELS: Record<AssistantState, string> = {
  idle: "Standby",
  listening: "Listening",
  processing: "Processing",
  speaking: "Speaking",
  interrupted: "Interrupted",
  executing_action: "Executing Action",
  error: "Error",
  offline: "Offline",
};

export function isWebGLAvailable(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(
      window.WebGLRenderingContext &&
        (canvas.getContext("webgl2") || canvas.getContext("webgl"))
    );
  } catch {
    return false;
  }
}
