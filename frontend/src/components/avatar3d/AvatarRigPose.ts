import * as THREE from "three";

interface BoneCacheEntry {
  bone: THREE.Bone;
  restLocalQuat: THREE.Quaternion;
  restWorldQuatInv: THREE.Quaternion;
  restWorldQuat: THREE.Quaternion;
}

interface CanonicalBoneTransform {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  scale: THREE.Vector3;
}

/**
 * Immutable canonical GLB rest transforms keyed by the cached GLTF scene root.
 * Ensures 2D <-> 3D unmount/remount never re-captures already-posed bones as rest.
 */
const canonicalRootRestMap = new WeakMap<THREE.Object3D, Map<string, CanonicalBoneTransform>>();

/**
 * Allocation-free world-space skeletal pose blender.
 * Converts world anatomical rotations (X=nod/flex, Y=yaw, Z=adduct/tilt) into
 * each bone's exact MakeHuman rest local coordinate system.
 */
export class AvatarRigPoseController {
  private bones = new Map<string, BoneCacheEntry>();
  private initialized = false;

  // Scratch objects reused every frame to avoid GC allocations at 60 FPS
  private readonly tmpEuler = new THREE.Euler();
  private readonly tmpWorldDelta = new THREE.Quaternion();
  private readonly tmpLocalDelta = new THREE.Quaternion();
  private readonly tmpTargetQuat = new THREE.Quaternion();

  /** Restore a cached GLTF scene's bones back to their original pristine GLB transforms. */
  restoreCanonicalRestPose(root: THREE.Object3D): boolean {
    const snapshot = canonicalRootRestMap.get(root);
    if (!snapshot) return false;

    root.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const bone = obj as THREE.Bone;
        const saved = snapshot.get(bone.name);
        if (saved) {
          bone.position.copy(saved.position);
          bone.quaternion.copy(saved.quaternion);
          bone.scale.copy(saved.scale);
        }
      }
    });
    root.updateWorldMatrix(true, true);
    return true;
  }

  captureRestPose(root: THREE.Object3D): number {
    this.bones.clear();
    let canonical = canonicalRootRestMap.get(root);
    if (!canonical) {
      canonical = new Map<string, CanonicalBoneTransform>();
      root.traverse((obj) => {
        if ((obj as THREE.Bone).isBone) {
          const bone = obj as THREE.Bone;
          canonical!.set(bone.name, {
            position: bone.position.clone(),
            quaternion: bone.quaternion.clone(),
            scale: bone.scale.clone(),
          });
        }
      });
      canonicalRootRestMap.set(root, canonical);
    } else {
      // Restore pristine GLB transforms before computing world/local rest bases on remount
      this.restoreCanonicalRestPose(root);
    }

    root.updateWorldMatrix(true, true);

    root.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const bone = obj as THREE.Bone;
        const restWorldQuat = new THREE.Quaternion();
        bone.getWorldQuaternion(restWorldQuat);
        this.bones.set(bone.name, {
          bone,
          restLocalQuat: bone.quaternion.clone(),
          restWorldQuat,
          restWorldQuatInv: restWorldQuat.clone().invert(),
        });
      }
    });

    this.initialized = this.bones.size > 0;
    return this.bones.size;
  }

  get isReady(): boolean {
    return this.initialized;
  }

  getBoneNames(): string[] {
    return Array.from(this.bones.keys());
  }

  private resolveEntry(name: string): BoneCacheEntry | undefined {
    return this.bones.get(name) ?? this.bones.get(name.replace(/\./g, ""));
  }

  hasBone(name: string): boolean {
    return this.resolveEntry(name) !== undefined;
  }

  /**
   * Smoothly slerp bone toward restLocalQuat * (W_rest^-1 * R_world(rx, ry, rz) * W_rest).
   * World conventions for character facing +Z:
   *  - rx > 0 pitches top forward/down (head nod); rx < 0 bends elbows forward (+Z)
   *  - ry > 0 yaws toward character left (+X)
   *  - rz < 0 lowers +X left arm toward thigh; rz > 0 lowers -X right arm toward thigh
   */
  blendBoneWorldDelta(
    name: string,
    rx: number,
    ry: number,
    rz: number,
    blendAlpha: number
  ): void {
    const entry = this.resolveEntry(name);
    if (!entry) return;

    this.tmpEuler.set(rx, ry, rz, "YXZ");
    this.tmpWorldDelta.setFromEuler(this.tmpEuler);

    // localDelta = restWorldQuatInv * worldDelta * restWorldQuat
    this.tmpLocalDelta
      .copy(entry.restWorldQuatInv)
      .multiply(this.tmpWorldDelta)
      .multiply(entry.restWorldQuat);

    this.tmpTargetQuat.copy(entry.restLocalQuat).multiply(this.tmpLocalDelta);
    entry.bone.quaternion.slerp(this.tmpTargetQuat, Math.min(1, Math.max(0.01, blendAlpha)));
  }

  /** Apply natural curled hand relaxation to all 5 fingers on a hand without per-frame allocations. */
  blendHandCurl(
    side: "L" | "R",
    curlScale: number,
    alpha: number,
    perFinger?: readonly [number, number, number, number, number]
  ): void {
    const sign = side === "L" ? -1 : 1;
    const thumbScale = perFinger ? perFinger[0] : curlScale;
    // Thumb curls gently forward unless overridden (e.g., thumbs-up uses 0)
    this.blendBoneWorldDelta(`finger1-1.${side}`, -0.05 * thumbScale, 0, sign * 0.10 * thumbScale, alpha);
    this.blendBoneWorldDelta(`finger1-2.${side}`, -0.04 * thumbScale, 0, sign * 0.12 * thumbScale, alpha);
    this.blendBoneWorldDelta(`finger1-3.${side}`, -0.03 * thumbScale, 0, sign * 0.10 * thumbScale, alpha);

    const fingerWeights = [0.85, 1.0, 1.1, 1.18];
    for (let f = 2; f <= 5; f += 1) {
      const fScale = perFinger ? perFinger[f - 1] : curlScale;
      const w = fingerWeights[f - 2] * fScale;
      this.blendBoneWorldDelta(`finger${f}-1.${side}`, 0, 0, sign * 0.14 * w, alpha);
      this.blendBoneWorldDelta(`finger${f}-2.${side}`, 0, 0, sign * 0.24 * w, alpha);
      this.blendBoneWorldDelta(`finger${f}-3.${side}`, 0, 0, sign * 0.18 * w, alpha);
    }
  }
}
