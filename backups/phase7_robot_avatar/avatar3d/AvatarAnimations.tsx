import * as THREE from "three";
import type { AssistantState } from "../../types/jarvis";

const STATE_CLIP_MAP: Record<AssistantState, string[]> = {
  idle: ["Idle", "Standing"],
  listening: ["Standing", "Idle"],
  processing: ["Idle", "Standing"],
  speaking: ["Idle", "Yes", "Standing"],
  interrupted: ["Standing", "Idle"],
  executing_action: ["Standing", "Walking", "Idle"],
  error: ["No", "Idle"],
  offline: ["Sitting", "Idle"],
};

export function pickClipForState(
  state: AssistantState,
  availableClips: string[]
): string | null {
  const candidates = STATE_CLIP_MAP[state] ?? ["Idle"];
  for (const name of candidates) {
    if (availableClips.includes(name)) return name;
  }
  return availableClips[0] ?? null;
}

export class AvatarAnimationController {
  private activeClip: string | null = null;

  syncState(
    actions: Record<string, THREE.AnimationAction | null>,
    state: AssistantState
  ): string | null {
    const available = Object.keys(actions).filter((k) => Boolean(actions[k]));
    const nextClip = pickClipForState(state, available);
    if (!nextClip || nextClip === this.activeClip) {
      return this.activeClip;
    }

    const prevAction = this.activeClip ? actions[this.activeClip] : null;
    const nextAction = actions[nextClip];
    if (!nextAction) return this.activeClip;

    prevAction?.fadeOut(0.35);
    nextAction.reset().fadeIn(0.35).play();
    if (state === "error") {
      nextAction.setLoop(THREE.LoopOnce, 1);
      nextAction.clampWhenFinished = true;
    } else {
      nextAction.setLoop(THREE.LoopRepeat, Infinity);
    }
    this.activeClip = nextClip;
    return nextClip;
  }

  applyPostureOffsets(
    root: THREE.Object3D,
    state: AssistantState,
    elapsedTime: number
  ): void {
    const neck = root.getObjectByName("Neck");
    const torso = root.getObjectByName("Torso");
    const armL = root.getObjectByName("UpperArm.L");
    const armR = root.getObjectByName("UpperArm.R");

    const breath = Math.sin(elapsedTime * 1.7) * 0.015;
    if (torso) {
      const targetLean =
        state === "listening"
          ? 0.06
          : state === "processing"
            ? -0.04
            : state === "offline"
              ? 0.14
              : 0;
      torso.rotation.x = THREE.MathUtils.lerp(torso.rotation.x, targetLean + breath, 0.08);
    }

    if (neck) {
      const targetYaw =
        state === "processing"
          ? Math.sin(elapsedTime * 1.2) * 0.12
          : state === "listening"
            ? 0.04
            : 0;
      const targetPitch =
        state === "offline" ? 0.25 : state === "listening" ? -0.05 : 0;
      neck.rotation.y = THREE.MathUtils.lerp(neck.rotation.y, targetYaw, 0.08);
      neck.rotation.x = THREE.MathUtils.lerp(neck.rotation.x, targetPitch, 0.08);
    }

    // Subtle arm gestures during speaking / executing_action; settle immediately on interrupt
    const gestureAmp =
      state === "speaking" ? 0.11 : state === "executing_action" ? 0.08 : 0;
    if (armL) {
      const targetL = gestureAmp ? Math.sin(elapsedTime * 2.4) * gestureAmp : 0;
      armL.rotation.z = THREE.MathUtils.lerp(armL.rotation.z, targetL, 0.1);
    }
    if (armR) {
      const targetR = gestureAmp ? -Math.sin(elapsedTime * 2.4 + 0.8) * gestureAmp : 0;
      armR.rotation.z = THREE.MathUtils.lerp(armR.rotation.z, targetR, 0.1);
    }
  }
}
