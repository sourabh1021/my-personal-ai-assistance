import * as THREE from "three";
import type { VisemeFrame } from "./avatarConfig";

export interface LipSyncSample {
  viseme: string;
  jawOpen: number;
  lipRound: number;
  lipWide: number;
}

const VISEME_MORPH_ALIASES: Record<string, string[]> = {
  aa: ["viseme_aa", "jawOpen", "mouthOpen", "Surprised"],
  E: ["viseme_E", "mouthSmile", "Surprised"],
  ih: ["viseme_ih", "viseme_I", "mouthOpen"],
  oh: ["viseme_oh", "viseme_O", "mouthFunnel", "Surprised"],
  ou: ["viseme_ou", "viseme_U", "mouthPucker", "Sad"],
  PP: ["viseme_PP", "mouthClose"],
  FF: ["viseme_FF"],
  TH: ["viseme_TH"],
  DD: ["viseme_DD", "jawOpen"],
  kk: ["viseme_kk", "jawOpen"],
  CH: ["viseme_CH", "mouthFunnel"],
  SS: ["viseme_SS"],
  nn: ["viseme_nn"],
  RR: ["viseme_RR", "mouthPucker"],
  sil: [],
};

interface ScheduledViseme {
  frame: VisemeFrame;
  remainingMs: number;
}

/**
 * Deterministic viseme timeline driven by real backend TTS word events.
 * Stops and resets immediately to silence on interruption or speech completion.
 */
export class VisemeTimelineController {
  private queue: ScheduledViseme[] = [];
  private current: LipSyncSample = { viseme: "sil", jawOpen: 0, lipRound: 0, lipWide: 0 };

  enqueue(frames: VisemeFrame[]): void {
    for (const frame of frames) {
      this.queue.push({ frame, remainingMs: Math.max(30, frame.duration_ms) });
    }
  }

  reset(): void {
    this.queue = [];
    this.current = { viseme: "sil", jawOpen: 0, lipRound: 0, lipWide: 0 };
  }

  step(deltaSeconds: number, isSpeaking: boolean): LipSyncSample {
    if (!isSpeaking) {
      this.reset();
      return this.current;
    }

    const dtMs = Math.min(100, Math.max(1, deltaSeconds * 1000));
    let target: LipSyncSample = { viseme: "sil", jawOpen: 0, lipRound: 0, lipWide: 0 };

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

    const lerpRate = Math.min(1, deltaSeconds * 22);
    this.current = {
      viseme: target.viseme,
      jawOpen: THREE.MathUtils.lerp(this.current.jawOpen, target.jawOpen, lerpRate),
      lipRound: THREE.MathUtils.lerp(this.current.lipRound, target.lipRound, lerpRate),
      lipWide: THREE.MathUtils.lerp(this.current.lipWide, target.lipWide, lerpRate),
    };
    return this.current;
  }

  get activeSample(): LipSyncSample {
    return this.current;
  }
}

export function applyLipSyncToModel(
  root: THREE.Object3D,
  sample: LipSyncSample,
  isSpeaking: boolean,
  hasFullVisemeMorphs: boolean
): void {
  const headBone = root.getObjectByName("Head");

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.morphTargetDictionary || !mesh.morphTargetInfluences) {
      return;
    }
    const dict = mesh.morphTargetDictionary;
    const influences = mesh.morphTargetInfluences;

    if (hasFullVisemeMorphs) {
      // Zero all known viseme morphs first, then apply active phoneme shape
      for (const aliases of Object.values(VISEME_MORPH_ALIASES)) {
        for (const name of aliases) {
          if (name in dict) {
            influences[dict[name]] = THREE.MathUtils.lerp(influences[dict[name]], 0, 0.35);
          }
        }
      }
      const activeNames = VISEME_MORPH_ALIASES[sample.viseme] ?? [];
      for (const name of activeNames) {
        if (name in dict) {
          influences[dict[name]] = isSpeaking ? Math.min(1, sample.jawOpen + 0.15) : 0;
        }
      }
      if ("jawOpen" in dict) {
        influences[dict.jawOpen] = isSpeaking ? sample.jawOpen : 0;
      }
      if ("mouthPucker" in dict) {
        influences[dict.mouthPucker] = isSpeaking ? sample.lipRound * 0.75 : 0;
      }
      if ("mouthSmile" in dict) {
        influences[dict.mouthSmile] = isSpeaking ? sample.lipWide * 0.45 : 0;
      }
    } else if ("Surprised" in dict) {
      // Fallback for rigged GLBs with expressive morphs (e.g. RobotExpressive)
      const targetJaw = isSpeaking ? sample.jawOpen * 0.65 : 0;
      influences[dict.Surprised] = THREE.MathUtils.lerp(influences[dict.Surprised], targetJaw, 0.35);
      if ("Sad" in dict) {
        const roundTarget = isSpeaking ? sample.lipRound * 0.25 : 0;
        influences[dict.Sad] = THREE.MathUtils.lerp(influences[dict.Sad], roundTarget, 0.25);
      }
    }
  });

  // Subtle head/jaw speech cadence when speaking, instantly settling to rest on stop
  if (headBone) {
    const targetPitch = isSpeaking ? sample.jawOpen * 0.08 : 0;
    headBone.rotation.x = THREE.MathUtils.lerp(headBone.rotation.x, targetPitch, 0.25);
  }
}
