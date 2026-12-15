import type { AssistantState } from "../../types/jarvis";

export type CameraPreset = "front" | "left" | "right" | "side" | "rear" | "closeup";

export type AvatarExpression =
  | "neutral"
  | "friendly"
  | "happy"
  | "thinking"
  | "attentive"
  | "slightly_surprised"
  | "serious"
  | "explaining";

export type AvatarGesture =
  | "none"
  // A. Greeting animations
  | "greeting_wave"
  | "greeting_nod"
  | "greeting_acknowledgement"
  // B. Listening animations
  | "listening_idle"
  | "listening_nod"
  | "listening_head_tilt"
  | "listening_acknowledgement"
  // C. Thinking animations
  | "thinking_idle"
  | "thinking_chin_touch"
  | "thinking_head_tilt"
  | "thinking_transition"
  // D. Speaking animations
  | "speaking_idle"
  | "speaking_explaining"
  | "speaking_emphasizing"
  | "speaking_small_nod"
  | "speaking_concluding"
  // E. Explanation gestures
  | "explain_one_hand"
  | "explain_open_palms"
  | "explain_point"
  | "explain_counting"
  | "explain_emphasis"
  | "explain_conclusion"
  // F. Acknowledgement animations
  | "acknowledge_nod"
  | "acknowledge_small_wave"
  | "acknowledge_hand_open"
  | "acknowledge_thumbs_up"
  // G. Goodbye animations
  | "goodbye_wave"
  | "goodbye_nod"
  | "goodbye_final_idle";

export const PREVIEWABLE_ANIMATIONS: AvatarGesture[] = [
  "greeting_wave",
  "greeting_nod",
  "greeting_acknowledgement",
  "listening_idle",
  "listening_nod",
  "listening_head_tilt",
  "listening_acknowledgement",
  "thinking_idle",
  "thinking_chin_touch",
  "thinking_head_tilt",
  "thinking_transition",
  "speaking_idle",
  "speaking_explaining",
  "speaking_emphasizing",
  "speaking_small_nod",
  "speaking_concluding",
  "explain_one_hand",
  "explain_open_palms",
  "explain_point",
  "explain_counting",
  "explain_emphasis",
  "explain_conclusion",
  "acknowledge_nod",
  "acknowledge_small_wave",
  "acknowledge_hand_open",
  "acknowledge_thumbs_up",
  "goodbye_wave",
  "goodbye_nod",
  "goodbye_final_idle",
];

export interface AvatarAnimationSettings {
  idleEnabled: boolean;
  gesturesEnabled: boolean;
  expressionsEnabled: boolean;
  intensity: number;
  debugHudVisible: boolean;
}

export interface AvatarDebugMetrics {
  state: AssistantState;
  activeGesture: AvatarGesture;
  expression: AvatarExpression;
  viseme: string;
  transitionStatus: string;
  fps: number;
}

export interface VisemeFrame {
  viseme: string;
  jaw_open: number;
  lip_round: number;
  lip_wide: number;
  duration_ms: number;
  start_ms?: number;
  end_ms?: number;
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

// Calibrated for 1.81m human character scaled ~0.86 in R3F scene (full body framed head-to-shoe)
export const CAMERA_PRESETS: Record<
  CameraPreset,
  { position: [number, number, number]; target: [number, number, number] }
> = {
  front: { position: [0, 0.92, 2.75], target: [0, 0.80, 0] },
  left: { position: [-2.75, 0.92, 0.12], target: [0, 0.80, 0] },
  right: { position: [2.75, 0.92, 0.12], target: [0, 0.80, 0] },
  side: { position: [2.75, 0.92, 0.12], target: [0, 0.80, 0] },
  rear: { position: [0, 0.92, -2.75], target: [0, 0.80, 0] },
  closeup: { position: [0, 1.38, 0.86], target: [0, 1.34, 0] },
};

export const STATE_COLORS: Record<AssistantState, string> = {
  idle: "#22d3ee",
  listening: "#34d399",
  processing: "#38bdf8",
  thinking: "#60a5fa",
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
  thinking: "Thinking",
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
