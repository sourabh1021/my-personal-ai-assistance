import * as THREE from "three";
import type { AssistantState } from "../../types/jarvis";

export class FacialExpressionController {
  private nextBlinkAt = 2.4;
  private blinkProgress = -1;

  update(
    root: THREE.Object3D,
    visorMaterial: THREE.MeshStandardMaterial | null,
    state: AssistantState,
    elapsedTime: number,
    deltaSeconds: number
  ): void {
    // Natural random-interval blink every 2.8 - 5.5s
    if (state !== "offline") {
      if (this.blinkProgress < 0 && elapsedTime >= this.nextBlinkAt) {
        this.blinkProgress = 0;
      }
      if (this.blinkProgress >= 0) {
        this.blinkProgress += deltaSeconds * 7.5;
        if (this.blinkProgress >= 1) {
          this.blinkProgress = -1;
          this.nextBlinkAt = elapsedTime + 2.8 + (Math.sin(elapsedTime * 13.7) * 0.5 + 0.5) * 2.7;
        }
      }
    } else {
      this.blinkProgress = -1;
    }

    const blinkWeight =
      this.blinkProgress >= 0 ? Math.sin(this.blinkProgress * Math.PI) : 0;

    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.morphTargetDictionary || !mesh.morphTargetInfluences) {
        return;
      }
      const dict = mesh.morphTargetDictionary;
      const inf = mesh.morphTargetInfluences;

      if ("eyeBlinkLeft" in dict) inf[dict.eyeBlinkLeft] = blinkWeight;
      if ("eyeBlinkRight" in dict) inf[dict.eyeBlinkRight] = blinkWeight;

      if (state !== "speaking") {
        const targetAngry = state === "error" ? 0.55 : 0;
        const targetSad = state === "offline" ? 0.35 : state === "interrupted" ? 0.25 : 0;
        const targetSurprised = state === "listening" ? 0.18 : 0;
        if ("Angry" in dict) inf[dict.Angry] = THREE.MathUtils.lerp(inf[dict.Angry], targetAngry, 0.12);
        if ("Sad" in dict) inf[dict.Sad] = THREE.MathUtils.lerp(inf[dict.Sad], targetSad, 0.12);
        if ("Surprised" in dict) {
          inf[dict.Surprised] = THREE.MathUtils.lerp(inf[dict.Surprised], targetSurprised, 0.12);
        }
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
