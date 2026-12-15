import * as THREE from "three";
import type { AssistantState } from "../../types/jarvis";
import type { AvatarExpression } from "./avatarConfig";

export interface FacialExpressionOptions {
  isStartupGreeting?: boolean;
  expression?: AvatarExpression;
  expressionsEnabled?: boolean;
  idleEnabled?: boolean;
  isMouthArticulating?: boolean;
}

const EXPRESSION_MORPH_TARGETS: Record<
  AvatarExpression,
  { smile: number; frown: number; browInner: number; browOuter: number; browDown: number; eyeWide: number; squint: number }
> = {
  neutral: { smile: 0.03, frown: 0, browInner: 0, browOuter: 0, browDown: 0, eyeWide: 0, squint: 0 },
  friendly: { smile: 0.16, frown: 0, browInner: 0.06, browOuter: 0.05, browDown: 0, eyeWide: 0, squint: 0.06 },
  happy: { smile: 0.28, frown: 0, browInner: 0.08, browOuter: 0.1, browDown: 0, eyeWide: 0.05, squint: 0.12 },
  thinking: { smile: 0.02, frown: 0, browInner: 0.22, browOuter: 0, browDown: 0.1, eyeWide: 0, squint: 0.14 },
  attentive: { smile: 0.1, frown: 0, browInner: 0.14, browOuter: 0.08, browDown: 0, eyeWide: 0.1, squint: 0 },
  slightly_surprised: { smile: 0.06, frown: 0, browInner: 0.24, browOuter: 0.24, browDown: 0, eyeWide: 0.24, squint: 0 },
  serious: { smile: 0, frown: 0.18, browInner: 0, browOuter: 0, browDown: 0.36, eyeWide: 0, squint: 0.12 },
  explaining: { smile: 0.12, frown: 0, browInner: 0.1, browOuter: 0.08, browDown: 0, eyeWide: 0.04, squint: 0.04 },
};

/**
 * Drives natural blinking, subtle living eye saccades, and all 8 Stage C facial expressions
 * across character meshes (body, eyebrows, eyelashes). Lip-sync strictly retains mouth priority
 * whenever JARVIS is speaking.
 */
export class FacialExpressionController {
  private nextBlinkAt = 2.1;
  private blinkProgress = -1;
  private nextGazeShiftAt = 1.6;
  private gazeX = 0;
  private gazeY = 0;

  update(
    root: THREE.Object3D,
    visorMaterial: THREE.MeshStandardMaterial | null,
    state: AssistantState,
    elapsedTime: number,
    deltaSeconds: number,
    options?: FacialExpressionOptions
  ): void {
    const dt = Math.min(0.05, Math.max(0.001, deltaSeconds));
    const smooth = 1 - Math.exp(-8.0 * dt);
    const idleOn = options?.idleEnabled ?? true;
    const exprOn = options?.expressionsEnabled ?? true;

    // 1. Natural irregular blinking every 2.4 - 5.6 seconds
    if (state !== "offline" && idleOn) {
      if (this.blinkProgress < 0 && elapsedTime >= this.nextBlinkAt) {
        this.blinkProgress = 0;
      }
      if (this.blinkProgress >= 0) {
        this.blinkProgress += dt * 7.2;
        if (this.blinkProgress >= 1) {
          this.blinkProgress = -1;
          this.nextBlinkAt =
            elapsedTime + 2.4 + (Math.sin(elapsedTime * 17.3 + 1.1) * 0.5 + 0.5) * 3.2;
        }
      }
    } else {
      this.blinkProgress = -1;
    }

    const blinkWeight =
      this.blinkProgress >= 0 ? Math.sin(this.blinkProgress * Math.PI) : 0;

    // 2. Subtle natural eye saccades (disabled only when idle motion disabled or offline)
    if (state !== "offline" && idleOn && elapsedTime >= this.nextGazeShiftAt) {
      this.gazeX =
        state === "processing" || state === "thinking"
          ? Math.sin(elapsedTime * 2.3) * 0.2
          : Math.sin(elapsedTime * 4.7) * 0.08;
      this.gazeY =
        state === "processing" || state === "thinking"
          ? 0.1
          : Math.cos(elapsedTime * 3.1) * 0.05;
      this.nextGazeShiftAt =
        elapsedTime + 1.8 + (Math.cos(elapsedTime * 9.3) * 0.5 + 0.5) * 2.5;
    } else if (state === "offline") {
      this.gazeX = 0;
      this.gazeY = -0.15;
    } else if (!idleOn) {
      this.gazeX = 0;
      this.gazeY = 0;
    }

    // 3. Expression weights (respects expressionsEnabled & lip-sync priority)
    const activeExpr: AvatarExpression = !exprOn
      ? "neutral"
      : options?.expression ??
        (options?.isStartupGreeting
          ? "happy"
          : state === "error"
            ? "serious"
            : state === "processing" || state === "thinking"
              ? "thinking"
              : state === "listening"
                ? "attentive"
                : state === "speaking"
                  ? "friendly"
                  : "neutral");
    const exprCfg = EXPRESSION_MORPH_TARGETS[activeExpr];
    const mouthLockedForSpeech = state === "speaking" || Boolean(options?.isMouthArticulating);

    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.morphTargetDictionary || !mesh.morphTargetInfluences) {
        return;
      }
      const dict = mesh.morphTargetDictionary;
      const inf = mesh.morphTargetInfluences;

      if ("eyeBlinkLeft" in dict) inf[dict.eyeBlinkLeft] = blinkWeight;
      if ("eyeBlinkRight" in dict) inf[dict.eyeBlinkRight] = blinkWeight;

      const lookInL = Math.max(0, -this.gazeX);
      const lookOutL = Math.max(0, this.gazeX);
      const lookUp = Math.max(0, this.gazeY);
      const lookDown = Math.max(0, -this.gazeY);

      if ("eyeLookInLeft" in dict) inf[dict.eyeLookInLeft] = THREE.MathUtils.lerp(inf[dict.eyeLookInLeft], lookInL, smooth);
      if ("eyeLookOutRight" in dict) inf[dict.eyeLookOutRight] = THREE.MathUtils.lerp(inf[dict.eyeLookOutRight], lookInL, smooth);
      if ("eyeLookOutLeft" in dict) inf[dict.eyeLookOutLeft] = THREE.MathUtils.lerp(inf[dict.eyeLookOutLeft], lookOutL, smooth);
      if ("eyeLookInRight" in dict) inf[dict.eyeLookInRight] = THREE.MathUtils.lerp(inf[dict.eyeLookInRight], lookOutL, smooth);
      if ("eyeLookUpLeft" in dict) inf[dict.eyeLookUpLeft] = THREE.MathUtils.lerp(inf[dict.eyeLookUpLeft], lookUp, smooth);
      if ("eyeLookUpRight" in dict) inf[dict.eyeLookUpRight] = THREE.MathUtils.lerp(inf[dict.eyeLookUpRight], lookUp, smooth);
      if ("eyeLookDownLeft" in dict) inf[dict.eyeLookDownLeft] = THREE.MathUtils.lerp(inf[dict.eyeLookDownLeft], lookDown, smooth);
      if ("eyeLookDownRight" in dict) inf[dict.eyeLookDownRight] = THREE.MathUtils.lerp(inf[dict.eyeLookDownRight], lookDown, smooth);

      if ("browInnerUp" in dict) inf[dict.browInnerUp] = THREE.MathUtils.lerp(inf[dict.browInnerUp], exprCfg.browInner, smooth);
      if ("browOuterUpLeft" in dict) inf[dict.browOuterUpLeft] = THREE.MathUtils.lerp(inf[dict.browOuterUpLeft], exprCfg.browOuter, smooth);
      if ("browOuterUpRight" in dict) inf[dict.browOuterUpRight] = THREE.MathUtils.lerp(inf[dict.browOuterUpRight], exprCfg.browOuter, smooth);
      if ("browDownLeft" in dict) inf[dict.browDownLeft] = THREE.MathUtils.lerp(inf[dict.browDownLeft], exprCfg.browDown, smooth);
      if ("browDownRight" in dict) inf[dict.browDownRight] = THREE.MathUtils.lerp(inf[dict.browDownRight], exprCfg.browDown, smooth);
      if ("eyeWideLeft" in dict) inf[dict.eyeWideLeft] = THREE.MathUtils.lerp(inf[dict.eyeWideLeft], exprCfg.eyeWide, smooth);
      if ("eyeWideRight" in dict) inf[dict.eyeWideRight] = THREE.MathUtils.lerp(inf[dict.eyeWideRight], exprCfg.eyeWide, smooth);
      if ("eyeSquintLeft" in dict) inf[dict.eyeSquintLeft] = THREE.MathUtils.lerp(inf[dict.eyeSquintLeft], exprCfg.squint, smooth);
      if ("eyeSquintRight" in dict) inf[dict.eyeSquintRight] = THREE.MathUtils.lerp(inf[dict.eyeSquintRight], exprCfg.squint, smooth);

      // Lip-sync priority: never touch mouth smile/frown while speech phonemes control the mouth
      if (!mouthLockedForSpeech) {
        if ("mouthSmileLeft" in dict) inf[dict.mouthSmileLeft] = THREE.MathUtils.lerp(inf[dict.mouthSmileLeft], exprCfg.smile, smooth);
        if ("mouthSmileRight" in dict) inf[dict.mouthSmileRight] = THREE.MathUtils.lerp(inf[dict.mouthSmileRight], exprCfg.smile, smooth);
        if ("mouthFrownLeft" in dict) inf[dict.mouthFrownLeft] = THREE.MathUtils.lerp(inf[dict.mouthFrownLeft], exprCfg.frown, smooth);
        if ("mouthFrownRight" in dict) inf[dict.mouthFrownRight] = THREE.MathUtils.lerp(inf[dict.mouthFrownRight], exprCfg.frown, smooth);
      }

      if (!mouthLockedForSpeech) {
        if ("Angry" in dict) inf[dict.Angry] = THREE.MathUtils.lerp(inf[dict.Angry], state === "error" ? 0.55 : 0, 0.12);
        if ("Sad" in dict) inf[dict.Sad] = THREE.MathUtils.lerp(inf[dict.Sad], state === "offline" ? 0.35 : 0, 0.12);
        if ("Surprised" in dict) inf[dict.Surprised] = THREE.MathUtils.lerp(inf[dict.Surprised], state === "listening" ? 0.18 : 0, 0.12);
      }
    });

    if (visorMaterial) {
      const baseEmissive =
        state === "offline"
          ? 0.08
          : state === "speaking"
            ? 1.5
            : state === "listening"
              ? 1.25
              : 0.9;
      visorMaterial.emissiveIntensity = baseEmissive * (1 - blinkWeight * 0.85);
    }
  }
}
