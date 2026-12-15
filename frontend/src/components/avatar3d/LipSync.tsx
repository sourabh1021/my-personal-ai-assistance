import * as THREE from "three";
import type { VisemeFrame } from "./avatarConfig";

export interface LipSyncSample {
  viseme: string;
  jawOpen: number;
  lipRound: number;
  lipWide: number;
}

const ALL_LIP_MORPH_KEYS = [
  "viseme_aa",
  "viseme_E",
  "viseme_I",
  "viseme_ih",
  "viseme_O",
  "viseme_oh",
  "viseme_U",
  "viseme_ou",
  "viseme_PP",
  "viseme_FF",
  "viseme_TH",
  "viseme_DD",
  "viseme_kk",
  "viseme_CH",
  "viseme_SS",
  "viseme_nn",
  "viseme_RR",
  "viseme_sil",
  "jawOpen",
  "mouthOpen",
  "mouthClose",
  "mouthFunnel",
  "mouthPucker",
  "mouthRollLower",
  "mouthRollUpper",
  "mouthShrugLower",
  "mouthLowerDownLeft",
  "mouthLowerDownRight",
  "mouthPressLeft",
  "mouthPressRight",
  "mouthStretchLeft",
  "mouthStretchRight",
  "mouthUpperUpLeft",
  "mouthUpperUpRight",
  "mouthSmileLeft",
  "mouthSmileRight",
  "mouthSmile",
  "tongueOut",
] as const;

type MorphWeights = Partial<Record<(typeof ALL_LIP_MORPH_KEYS)[number], number>>;

// Calibrated 15-viseme articulation map (distinct bilabials PP, labiodentals FF, rounded oh/ou)
const COMPOUND_VISEME_WEIGHTS: Record<string, MorphWeights> = {
  aa: { viseme_aa: 0.84, jawOpen: 0.56, mouthOpen: 0.42 },
  E: {
    viseme_E: 0.84,
    jawOpen: 0.26,
    mouthStretchLeft: 0.28,
    mouthStretchRight: 0.28,
    mouthSmileLeft: 0.24,
    mouthSmileRight: 0.24,
  },
  ih: {
    viseme_I: 0.86,
    viseme_ih: 0.86,
    jawOpen: 0.14,
    mouthStretchLeft: 0.36,
    mouthStretchRight: 0.36,
    mouthSmileLeft: 0.20,
    mouthSmileRight: 0.20,
  },
  oh: { viseme_O: 0.72, viseme_oh: 0.72, jawOpen: 0.34, mouthFunnel: 0.44, mouthPucker: 0.16 },
  ou: {
    viseme_U: 0.66,
    viseme_ou: 0.66,
    mouthPucker: 0.56,
    mouthFunnel: 0.40,
    jawOpen: 0.14,
  },
  PP: {
    viseme_PP: 0.72,
    mouthClose: 0.62,
    mouthPressLeft: 0.42,
    mouthPressRight: 0.42,
    mouthRollUpper: 0.08,
    mouthRollLower: 0.08,
  },
  FF: {
    viseme_FF: 0.86,
    mouthRollLower: 0.68,
    mouthShrugLower: 0.40,
    mouthUpperUpLeft: 0.32,
    mouthUpperUpRight: 0.32,
    mouthLowerDownLeft: 0.10,
    mouthLowerDownRight: 0.10,
    jawOpen: 0.05,
  },
  TH: { viseme_TH: 0.78, jawOpen: 0.18, tongueOut: 0.12 },
  DD: { viseme_DD: 0.78, jawOpen: 0.20 },
  kk: { viseme_kk: 0.78, jawOpen: 0.24 },
  CH: { viseme_CH: 0.80, mouthFunnel: 0.38, jawOpen: 0.20 },
  SS: { viseme_SS: 0.82, mouthStretchLeft: 0.26, mouthStretchRight: 0.26, jawOpen: 0.10 },
  nn: { viseme_nn: 0.76, jawOpen: 0.16 },
  RR: { viseme_RR: 0.78, mouthPucker: 0.32, mouthFunnel: 0.22, jawOpen: 0.20 },
  sil: {},
};

export function getVisemeRecipe(viseme: string): MorphWeights {
  return COMPOUND_VISEME_WEIGHTS[viseme] ?? {};
}

interface ScheduledViseme {
  frame: VisemeFrame;
  remainingMs: number;
}

interface TimedCue {
  startMs: number;
  endMs: number;
  sample: LipSyncSample;
}

const SIL_SAMPLE: LipSyncSample = { viseme: "sil", jawOpen: 0, lipRound: 0, lipWide: 0 };

/**
 * Audio-playback-clock synchronized viseme controller.
 * Supports clock-locked voice.tts_chunk timelines as well as legacy voice.tts_word queues.
 */
export class VisemeTimelineController {
  private queue: ScheduledViseme[] = [];
  private timedCues: TimedCue[] = [];
  private chunkStartPerfMs = 0;
  private chunkDurationMs = 0;
  private activeSpeechId: string | null = null;
  private usingClockSync = false;
  private current: LipSyncSample = { ...SIL_SAMPLE };

  /** Schedule a full chunk viseme track locked to real audio hardware playback clock. */
  scheduleChunk(
    speechId: string,
    frames: VisemeFrame[],
    durationMs: number,
    audioLatencyMs = 65
  ): void {
    if (!frames || frames.length === 0) return;
    // Clear legacy word-slice buffer so only one timeline owns articulation
    this.queue = [];
    this.usingClockSync = true;
    this.activeSpeechId = speechId;
    // Compensate measured +70ms render/lerp/compositor lag from live AV cross-correlation
    const effectiveLeadMs = Math.max(0, audioLatencyMs - 70);
    this.chunkStartPerfMs = performance.now() + effectiveLeadMs;
    this.chunkDurationMs = Math.max(100, durationMs);

    const cues: TimedCue[] = [];
    let cursor = 0;
    for (const f of frames) {
      const start = typeof f.start_ms === "number" ? f.start_ms : cursor;
      const dur = Math.max(20, f.duration_ms || 32);
      const end = typeof f.end_ms === "number" ? f.end_ms : start + dur;
      cursor = end;
      cues.push({
        startMs: start,
        endMs: end,
        sample: {
          viseme: f.viseme,
          jawOpen: f.jaw_open,
          lipRound: f.lip_round,
          lipWide: f.lip_wide,
        },
      });
    }
    this.timedCues = cues;
  }

  enqueue(frames: VisemeFrame[]): void {
    // If clock-synced chunk playback is active for the session, avoid duplicating cues
    if (this.usingClockSync) return;
    for (const frame of frames) {
      this.queue.push({ frame, remainingMs: Math.max(24, frame.duration_ms) });
    }
  }

  reset(): void {
    this.queue = [];
    this.timedCues = [];
    this.chunkStartPerfMs = 0;
    this.chunkDurationMs = 0;
    this.activeSpeechId = null;
    this.usingClockSync = false;
    this.current = { ...SIL_SAMPLE };
  }

  private sampleAtClock(nowPerfMs: number): LipSyncSample {
    const elapsed = nowPerfMs - this.chunkStartPerfMs;
    if (elapsed < 0 || elapsed >= this.chunkDurationMs || this.timedCues.length === 0) {
      return SIL_SAMPLE;
    }

    for (let i = 0; i < this.timedCues.length; i += 1) {
      const cue = this.timedCues[i];
      if (elapsed >= cue.startMs && elapsed < cue.endMs) {
        // Gentle co-articulation blend during last 18ms into next phoneme
        const nxt = this.timedCues[i + 1];
        if (nxt && cue.endMs - elapsed <= 18 && cue.sample.viseme !== "sil") {
          const blend = 1 - (cue.endMs - elapsed) / 18;
          return {
            viseme: blend > 0.55 ? nxt.sample.viseme : cue.sample.viseme,
            jawOpen: THREE.MathUtils.lerp(cue.sample.jawOpen, nxt.sample.jawOpen, blend * 0.45),
            lipRound: THREE.MathUtils.lerp(cue.sample.lipRound, nxt.sample.lipRound, blend * 0.45),
            lipWide: THREE.MathUtils.lerp(cue.sample.lipWide, nxt.sample.lipWide, blend * 0.45),
          };
        }
        return cue.sample;
      }
    }
    return SIL_SAMPLE;
  }

  step(deltaSeconds: number, isSpeaking: boolean, activeSpeechId?: string | null): LipSyncSample {
    if (!isSpeaking) {
      this.reset();
      return this.current;
    }
    if (
      activeSpeechId &&
      this.activeSpeechId &&
      activeSpeechId !== this.activeSpeechId
    ) {
      this.reset();
    }

    let target: LipSyncSample = SIL_SAMPLE;

    if (this.usingClockSync) {
      target = this.sampleAtClock(performance.now());
    } else {
      const dtMs = Math.min(100, Math.max(1, deltaSeconds * 1000));
      while (this.queue.length > 0) {
        const head = this.queue[0];
        target = {
          viseme: head.frame.viseme,
          jawOpen: head.frame.jaw_open,
          lipRound: head.frame.lip_round,
          lipWide: head.frame.lip_wide,
        };
        head.remainingMs -= dtMs;
        if (head.remainingMs <= 0) {
          this.queue.shift();
        } else {
          break;
        }
      }
    }

    const lerpRate = target.viseme === "sil"
      ? Math.min(1, deltaSeconds * 32)
      : Math.min(1, deltaSeconds * 30);
    const nextJaw = THREE.MathUtils.lerp(this.current.jawOpen, target.jawOpen, lerpRate);
    const displayViseme =
      target.viseme !== "sil"
        ? target.viseme
        : nextJaw > 0.08 && this.current.viseme !== "sil"
          ? this.current.viseme
          : "sil";
    this.current = {
      viseme: displayViseme,
      jawOpen: nextJaw,
      lipRound: THREE.MathUtils.lerp(this.current.lipRound, target.lipRound, lerpRate),
      lipWide: THREE.MathUtils.lerp(this.current.lipWide, target.lipWide, lerpRate),
    };
    return this.current;
  }

  get activeSample(): LipSyncSample {
    return this.current;
  }

  get hasQueuedFrames(): boolean {
    return this.queue.length > 0 || (this.usingClockSync && this.timedCues.length > 0);
  }
}

export function applyLipSyncToModel(
  root: THREE.Object3D,
  sample: LipSyncSample,
  isSpeaking: boolean,
  hasFullVisemeMorphs: boolean,
  deltaSeconds = 0.016
): void {
  const active = isSpeaking && sample.viseme !== "sil";
  const recipe = active ? COMPOUND_VISEME_WEIGHTS[sample.viseme] ?? {} : {};
  const energyGain = active ? Math.max(0.48, Math.min(1.15, 0.58 + sample.jawOpen * 0.72)) : 0;
  const smooth = active
    ? Math.min(1, Math.max(0.14, deltaSeconds * 24))
    : Math.min(1, Math.max(0.18, deltaSeconds * 28));

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.morphTargetDictionary || !mesh.morphTargetInfluences) {
      return;
    }
    const dict = mesh.morphTargetDictionary;
    const influences = mesh.morphTargetInfluences;

    if (hasFullVisemeMorphs) {
      for (const key of ALL_LIP_MORPH_KEYS) {
        if (!(key in dict)) continue;
        if (!isSpeaking && (key === "mouthSmileLeft" || key === "mouthSmileRight" || key === "mouthSmile")) {
          continue;
        }
        let targetVal = (recipe[key] ?? 0) * energyGain;
        let keySmooth = smooth;
        if (key === "jawOpen" && active) {
          if (sample.viseme === "PP") {
            targetVal = 0;
            keySmooth = Math.min(1, Math.max(0.45, deltaSeconds * 40));
          } else if (sample.viseme === "FF") {
            targetVal = Math.min(0.06, targetVal);
          } else {
            targetVal = Math.min(0.68, Math.max(targetVal, sample.jawOpen * 0.72));
          }
        } else if (key === "mouthPucker" && active && sample.lipRound > 0.35) {
          targetVal = Math.max(targetVal, sample.lipRound * 0.82);
        } else if ((key === "mouthStretchLeft" || key === "mouthStretchRight") && active && sample.lipWide > 0.4) {
          targetVal = Math.max(targetVal, sample.lipWide * 0.36);
        }
        const idx = dict[key];
        influences[idx] = THREE.MathUtils.lerp(influences[idx], Math.min(1, targetVal), keySmooth);
      }
    } else if ("Surprised" in dict) {
      const targetJaw = active ? sample.jawOpen * 0.65 : 0;
      influences[dict.Surprised] = THREE.MathUtils.lerp(influences[dict.Surprised], targetJaw, 0.35);
      if ("Sad" in dict) {
        const roundTarget = active ? sample.lipRound * 0.25 : 0;
        influences[dict.Sad] = THREE.MathUtils.lerp(influences[dict.Sad], roundTarget, 0.25);
      }
    }
  });

  const headBone = root.getObjectByName("head") ?? root.getObjectByName("Head");
  if (headBone && headBone.name === "Head") {
    const targetPitch = active ? sample.jawOpen * 0.06 : 0;
    headBone.rotation.x = THREE.MathUtils.lerp(headBone.rotation.x, targetPitch, 0.22);
  }
}
