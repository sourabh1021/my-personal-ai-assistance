import type { AssistantState } from "../../types/jarvis";
import type { AvatarExpression, AvatarGesture } from "./avatarConfig";

export type ConversationIntentCue =
  | "greeting"
  | "goodbye"
  | "acknowledgement"
  | "counting_list"
  | "explanation"
  | "thinking_deep"
  | "surprise"
  | "chat";

const GREETING_RE = /\b(hello|hi there|hey|good morning|good afternoon|good evening|great to meet you)\b/i;
const GOODBYE_RE = /\b(bye|goodbye|see you|good night|farewell|sign off|shutting down)\b/i;
const SURPRISE_RE = /\b(wow|whoa|amazing|incredible|unbelievable|unexpected|surprising)\b/i;
const ACK_RE =
  /^(okay|ok|sure|got it|understood|done|certainly|absolutely|happy to|opening |launching |saved |remembered |i'll remember )/i;
const EXPLAIN_RE = /\b(why|how|explain|analyze|compare|design|summarize|because|means|works)\b/i;
const LIST_RE = /(?:^|\n)\s*(?:\d+\.|[-*]\s)|\b(first|second|third|step 1|step 2)\b/i;

export function classifyConversationCue(
  userText: string,
  assistantText = ""
): ConversationIntentCue {
  const combined = `${userText} ${assistantText}`.trim();
  if (!combined) return "chat";
  if (GOODBYE_RE.test(userText) || GOODBYE_RE.test(assistantText)) {
    return "goodbye";
  }
  if (SURPRISE_RE.test(userText) || SURPRISE_RE.test(assistantText)) {
    return "surprise";
  }
  if (GREETING_RE.test(userText) && userText.trim().split(/\s+/).length <= 8) {
    return "greeting";
  }
  if (LIST_RE.test(assistantText)) {
    return "counting_list";
  }
  if (ACK_RE.test(assistantText.trim())) {
    return "acknowledgement";
  }
  if (EXPLAIN_RE.test(userText) || assistantText.length >= 160) {
    return "explanation";
  }
  if (GREETING_RE.test(assistantText)) {
    return "greeting";
  }
  return "chat";
}

export function pickExpressionForStateAndCue(
  state: AssistantState,
  cue: ConversationIntentCue,
  isStartupGreeting = false
): AvatarExpression {
  if (isStartupGreeting) return "happy";
  switch (state) {
    case "error":
      return "serious";
    case "listening":
      return "attentive";
    case "processing":
    case "thinking":
      return "thinking";
    case "executing_action":
      return "friendly";
    case "speaking":
      if (cue === "greeting" || cue === "goodbye") return "happy";
      if (cue === "surprise") return "slightly_surprised";
      if (cue === "explanation" || cue === "counting_list") return "explaining";
      if (cue === "acknowledgement") return "friendly";
      return "friendly";
    case "offline":
    case "interrupted":
    case "idle":
    default:
      return "neutral";
  }
}

const CUE_GESTURE_POOLS: Record<ConversationIntentCue, AvatarGesture[]> = {
  greeting: ["greeting_wave", "greeting_nod", "greeting_acknowledgement"],
  goodbye: ["goodbye_wave", "goodbye_nod", "goodbye_final_idle"],
  acknowledgement: [
    "acknowledge_hand_open",
    "acknowledge_thumbs_up",
    "acknowledge_nod",
    "acknowledge_small_wave",
  ],
  counting_list: ["explain_counting", "explain_open_palms", "speaking_explaining"],
  explanation: [
    "explain_one_hand",
    "explain_open_palms",
    "speaking_explaining",
    "explain_point",
    "explain_emphasis",
    "speaking_small_nod",
  ],
  thinking_deep: ["thinking_head_tilt", "thinking_idle"],
  surprise: ["acknowledge_hand_open", "speaking_small_nod", "explain_open_palms"],
  chat: ["speaking_small_nod", "speaking_idle", "explain_one_hand", "speaking_emphasizing"],
};

/**
 * Selects non-repetitive, cooldown-governed conversational gestures from context cues
 * so JARVIS moves smoothly without arm fidgeting on every sentence.
 */
export class ConversationalGesturePlanner {
  private lastPickedGesture: AvatarGesture = "none";
  private lastCue: ConversationIntentCue | null = null;
  private poolCursor = 0;
  private lastArmGestureAt = -10;
  private readonly armCooldownSeconds = 3.2;

  pickSpeakingGesture(cue: ConversationIntentCue, elapsedSeconds: number): {
    gesture: AvatarGesture;
    durationSeconds: number;
  } {
    const pool = CUE_GESTURE_POOLS[cue] ?? CUE_GESTURE_POOLS.chat;
    if (cue !== this.lastCue) {
      this.poolCursor = 0;
      this.lastCue = cue;
    }
    const armCoolingDown = elapsedSeconds - this.lastArmGestureAt < this.armCooldownSeconds;

    let candidate: AvatarGesture = "speaking_small_nod";
    for (let offset = 0; offset < pool.length; offset += 1) {
      const idx = (this.poolCursor + offset) % pool.length;
      const pick = pool[idx];
      if (pick === this.lastPickedGesture && pool.length > 1) continue;
      if (armCoolingDown && this.usesArmMotion(pick) && cue !== "greeting" && cue !== "goodbye") {
        continue;
      }
      candidate = pick;
      this.poolCursor = (idx + 1) % pool.length;
      break;
    }

    this.lastPickedGesture = candidate;
    if (this.usesArmMotion(candidate)) {
      this.lastArmGestureAt = elapsedSeconds;
    }

    return {
      gesture: candidate,
      durationSeconds: this.defaultDuration(candidate),
    };
  }

  pickListeningVariant(step: number): AvatarGesture {
    const cycle: AvatarGesture[] = [
      "listening_idle",
      "listening_nod",
      "listening_head_tilt",
      "listening_acknowledgement",
    ];
    return cycle[step % cycle.length];
  }

  pickThinkingVariant(deepThinking: boolean, step: number): AvatarGesture {
    // Never raise hands/arms during processing; subtle head tilt & idle only
    if (deepThinking && step === 0) return "thinking_head_tilt";
    const cycle: AvatarGesture[] = ["thinking_head_tilt", "thinking_idle"];
    return cycle[step % cycle.length];
  }

  private usesArmMotion(g: AvatarGesture): boolean {
    return (
      g !== "speaking_idle" &&
      g !== "speaking_small_nod" &&
      g !== "greeting_nod" &&
      g !== "goodbye_nod" &&
      g !== "goodbye_final_idle" &&
      g !== "acknowledge_nod"
    );
  }

  private defaultDuration(g: AvatarGesture): number {
    if (g === "greeting_wave" || g === "goodbye_wave") return 2.8;
    if (g === "explain_counting") return 3.2;
    if (g.endsWith("_nod")) return 0.9;
    return 2.2;
  }
}
