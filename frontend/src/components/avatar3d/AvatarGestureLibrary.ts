import * as THREE from "three";
import type { AvatarGesture } from "./avatarConfig";

export interface JointEuler {
  rx: number;
  ry: number;
  rz: number;
}

export type FingerCurlProfile = readonly [number, number, number, number, number];

export interface PostureTargets {
  clavLRz: number;
  clavRRz: number;
  upperLArm: JointEuler;
  lowerLArm: JointEuler;
  wristL: JointEuler;
  curlL: number;
  fingersL?: FingerCurlProfile;
  upperRArm: JointEuler;
  lowerRArm: JointEuler;
  wristR: JointEuler;
  curlR: number;
  fingersR?: FingerCurlProfile;
  neckPitch: number;
  headPitch: number;
  headYaw: number;
  headRoll: number;
}

const FINGERS_POINT_R: FingerCurlProfile = [0.65, 0.04, 1.35, 1.4, 1.45];
const FINGERS_THUMBS_UP_R: FingerCurlProfile = [0.0, 1.45, 1.5, 1.55, 1.55];
const FINGERS_COUNT_1: FingerCurlProfile = [0.75, 0.05, 1.35, 1.4, 1.45];
const FINGERS_COUNT_2: FingerCurlProfile = [0.75, 0.05, 0.05, 1.4, 1.45];
const FINGERS_COUNT_3: FingerCurlProfile = [0.1, 0.05, 0.05, 0.05, 1.45];

function lerpJoint(target: JointEuler, rx: number, ry: number, rz: number, w: number): void {
  target.rx = THREE.MathUtils.lerp(target.rx, rx, w);
  target.ry = THREE.MathUtils.lerp(target.ry, ry, w);
  target.rz = THREE.MathUtils.lerp(target.rz, rz, w);
}

/** Smooth bell curve peaking cleanly at 1.0 in mid-gesture and tapering to 0 at start & end. */
function bellEnvelope(elapsed: number, duration: number, edgeFraction = 0.25): number {
  const safeDur = Math.max(0.25, duration);
  const u = THREE.MathUtils.clamp(elapsed / safeDur, 0, 1);
  const rise = THREE.MathUtils.smoothstep(u, 0, edgeFraction);
  const fall = 1 - THREE.MathUtils.smoothstep(u, 1 - edgeFraction, 1);
  return rise * fall;
}

/**
 * Evaluates biomechanical pose offsets for all 29 Stage C animation behaviours,
 * always blending cleanly out of and back into the approved Image-2 neutral pose.
 */
export function applyGestureFromLibrary(
  pose: PostureTargets,
  gesture: AvatarGesture,
  elapsed: number,
  duration: number,
  globalTime: number,
  intensity: number,
  isSpeaking: boolean
): void {
  if (gesture === "none" || gesture === "goodbye_final_idle") {
    return;
  }

  const amp = THREE.MathUtils.clamp(intensity, 0.25, 1.5);
  const env = bellEnvelope(elapsed, duration, 0.24);
  const talkBeat = isSpeaking ? Math.sin(globalTime * 3.2) * 0.065 * amp : 0;

  switch (gesture) {
    // A. Greeting animations
    case "greeting_wave": {
      const safeDur = Math.max(0.5, duration);
      const u = THREE.MathUtils.clamp(elapsed / safeDur, 0, 1);

      if (safeDur >= 6.5) {
        // Coordinated 6-stage startup introduction sequence:
        // Stage 1-2 (0.00-0.36): Raise right arm -> friendly wave -> smooth lower ("Hello! My name is JARVIS.")
        const waveWin =
          THREE.MathUtils.smoothstep(u, 0.02, 0.12) * (1 - THREE.MathUtils.smoothstep(u, 0.28, 0.40));
        const waveOsc = Math.sin(elapsed * 6.8);
        if (waveWin > 0.005) {
          pose.clavRRz -= 0.09 * waveWin;
          lerpJoint(pose.upperRArm, -0.56, -0.1, -0.06, waveWin);
          lerpJoint(
            pose.lowerRArm,
            -1.32 + waveOsc * 0.09,
            -0.08,
            -0.22 + waveOsc * 0.2,
            waveWin
          );
          lerpJoint(pose.wristR, 0.05, -0.08, waveOsc * 0.2, waveWin);
          pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.18, waveWin);
          pose.headPitch = THREE.MathUtils.lerp(pose.headPitch, 0.03, waveWin);
        }

        // Stage 3 (0.36-0.58): Subtle single-hand open-palm explanation ("I'm your personal AI assistant.")
        const expWin =
          THREE.MathUtils.smoothstep(u, 0.36, 0.44) * (1 - THREE.MathUtils.smoothstep(u, 0.52, 0.60));
        if (expWin > 0.005) {
          lerpJoint(pose.upperRArm, -0.22, -0.05, 0.3, expWin);
          lerpJoint(pose.lowerRArm, -0.55, 0.14, 0.04, expWin);
          lerpJoint(pose.wristR, 0.1, -0.16, 0.2, expWin);
          pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.32, expWin);
          pose.headRoll += 0.035 * expWin;
        }

        // Stage 4 (0.56-0.75): Friendly expression nod & slight tilt ("It's great to meet you.")
        const nodWin =
          THREE.MathUtils.smoothstep(u, 0.56, 0.63) * (1 - THREE.MathUtils.smoothstep(u, 0.69, 0.77));
        if (nodWin > 0.005) {
          const nod = Math.sin(elapsed * 4.4) * 0.075 * nodWin;
          pose.headPitch += nod;
          pose.neckPitch += nod * 0.4;
          pose.headYaw += 0.04 * nodWin;
        }

        // Stage 5-6 (0.74-0.96): Inviting open-palm gesture ("How can I help you today?") -> neutral
        const invWin =
          THREE.MathUtils.smoothstep(u, 0.74, 0.81) * (1 - THREE.MathUtils.smoothstep(u, 0.88, 0.96));
        if (invWin > 0.005) {
          lerpJoint(pose.upperLArm, -0.18, 0.06, -0.34, invWin);
          lerpJoint(pose.lowerLArm, -0.44, -0.16, -0.05, invWin);
          lerpJoint(pose.wristL, 0.08, 0.18, -0.22, invWin);
          pose.curlL = THREE.MathUtils.lerp(pose.curlL, 0.3, invWin);

          lerpJoint(pose.upperRArm, -0.18, -0.06, 0.34, invWin);
          lerpJoint(pose.lowerRArm, -0.44, 0.16, 0.05, invWin);
          lerpJoint(pose.wristR, 0.08, -0.18, 0.22, invWin);
          pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.3, invWin);
          pose.headPitch += 0.025 * invWin;
        }
        break;
      }

      const waveOsc = Math.sin(elapsed * 7.2);
      pose.clavRRz -= 0.1 * env;
      lerpJoint(pose.upperRArm, -0.58, -0.1, -0.06, env);
      lerpJoint(pose.lowerRArm, -1.35 + waveOsc * 0.1, -0.08, -0.24 + waveOsc * 0.22, env);
      lerpJoint(pose.wristR, 0.05, -0.08, waveOsc * 0.22, env);
      pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.16, env);
      pose.headPitch = THREE.MathUtils.lerp(pose.headPitch, 0.03, env);
      pose.headYaw *= 1 - 0.8 * env;
      break;
    }
    case "greeting_nod": {
      const nod = Math.sin(elapsed * 5.2) * env * 0.1 * amp;
      pose.headPitch += nod;
      pose.neckPitch += nod * 0.45;
      break;
    }
    case "greeting_acknowledgement": {
      const w = env * amp;
      pose.headPitch += Math.sin(elapsed * 4.2) * 0.07 * w;
      lerpJoint(pose.upperRArm, -0.16, 0, 0.36, w);
      lerpJoint(pose.lowerRArm, -0.46, 0.12, 0.02, w);
      lerpJoint(pose.wristR, 0.12, -0.1, 0.18, w);
      pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.32, w);
      break;
    }

    // B. Listening animations (arms remain calmly at sides)
    case "listening_idle": {
      pose.neckPitch += 0.035;
      break;
    }
    case "listening_nod": {
      const nod = Math.max(0, Math.sin(elapsed * 4.5)) * env * 0.085 * amp;
      pose.headPitch += nod;
      pose.neckPitch += nod * 0.4;
      break;
    }
    case "listening_head_tilt": {
      pose.headRoll += 0.07 * env * amp;
      pose.neckPitch += 0.025 * env;
      break;
    }
    case "listening_acknowledgement": {
      const nod = Math.sin(elapsed * 4.8) * env * 0.075 * amp;
      pose.headPitch += nod;
      pose.headRoll += 0.04 * env * amp;
      break;
    }

    // C. Thinking animations
    case "thinking_idle": {
      pose.headYaw += Math.sin(globalTime * 0.85) * 0.05 * amp;
      pose.headRoll -= 0.04;
      pose.neckPitch -= 0.015;
      break;
    }
    case "thinking_chin_touch": {
      const hold = THREE.MathUtils.clamp(elapsed / 0.65, 0, 1) * (1 - THREE.MathUtils.smoothstep(elapsed / Math.max(0.5, duration), 0.78, 1.0));
      const w = hold * Math.min(1.15, amp);
      lerpJoint(pose.upperRArm, -0.52, 0.2, 0.28, w);
      lerpJoint(pose.lowerRArm, -1.35, 0.32, 0.02, w);
      lerpJoint(pose.wristR, 0.12, -0.25, 0.2, w);
      pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.62, w);
      pose.headRoll -= 0.065 * w;
      pose.headYaw += 0.05 * w;
      break;
    }
    case "thinking_head_tilt": {
      pose.headRoll -= 0.08 * env * amp;
      pose.headYaw += 0.06 * env * amp;
      break;
    }
    case "thinking_transition": {
      pose.headPitch += 0.04 * env * amp;
      break;
    }

    // D. Speaking animations
    case "speaking_idle": {
      pose.headPitch += talkBeat * 0.45;
      break;
    }
    case "speaking_small_nod": {
      const nod = Math.sin(elapsed * 4.4) * env * 0.08 * amp;
      pose.headPitch += nod;
      pose.neckPitch += nod * 0.45;
      break;
    }
    case "speaking_explaining":
    case "explain_one_hand": {
      const w = env * 0.85 * amp;
      lerpJoint(pose.upperRArm, -0.18, 0, 0.36, w);
      lerpJoint(pose.lowerRArm, -0.55 + talkBeat, 0.12, 0.02, w);
      lerpJoint(pose.wristR, 0.12, -0.1, 0.2, w);
      pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.4, w);
      pose.headPitch += Math.sin(globalTime * 2.2) * 0.03 * w;
      break;
    }
    case "speaking_emphasizing":
    case "explain_emphasis": {
      const pulse = Math.sin(elapsed * 5.2) * 0.08 * amp;
      const w = env * 0.85 * amp;
      lerpJoint(pose.upperLArm, -0.14, 0, -0.38, w);
      lerpJoint(pose.lowerLArm, -0.45 + pulse, -0.1, -0.02, w);
      lerpJoint(pose.wristL, 0.1, -0.15, -0.15, w);
      pose.curlL = THREE.MathUtils.lerp(pose.curlL, 0.42, w);
      pose.headPitch += pulse * 0.4;
      break;
    }
    case "speaking_concluding":
    case "explain_conclusion": {
      const fadeOut = 1 - THREE.MathUtils.smoothstep(elapsed / Math.max(0.4, duration), 0.35, 1.0);
      const w = env * fadeOut * 0.8 * amp;
      lerpJoint(pose.upperLArm, -0.12, 0, -0.38, w);
      lerpJoint(pose.lowerLArm, -0.32, -0.12, -0.02, w);
      lerpJoint(pose.upperRArm, -0.12, 0, 0.38, w);
      lerpJoint(pose.lowerRArm, -0.32, 0.12, 0.02, w);
      pose.headPitch += 0.05 * env * amp;
      break;
    }

    // E. Explanation gestures
    case "explain_open_palms": {
      const w = env * 0.85 * amp;
      lerpJoint(pose.upperLArm, -0.16, 0, -0.34, w);
      lerpJoint(pose.lowerLArm, -0.52 + talkBeat * 0.7, -0.14, -0.02, w);
      lerpJoint(pose.wristL, 0.1, -0.22, -0.2, w);
      pose.curlL = THREE.MathUtils.lerp(pose.curlL, 0.32, w);

      lerpJoint(pose.upperRArm, -0.18, 0, 0.34, w);
      lerpJoint(pose.lowerRArm, -0.56 - talkBeat * 0.7, 0.14, 0.02, w);
      lerpJoint(pose.wristR, 0.1, 0.22, 0.2, w);
      pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.32, w);
      break;
    }
    case "explain_point": {
      const w = env * 0.9 * amp;
      lerpJoint(pose.upperRArm, -0.22, -0.04, 0.34, w);
      lerpJoint(pose.lowerRArm, -0.62 + talkBeat * 0.5, 0.1, 0.02, w);
      lerpJoint(pose.wristR, 0.1, -0.15, 0.25, w);
      if (w > 0.25) pose.fingersR = FINGERS_POINT_R;
      pose.headYaw -= 0.04 * w;
      break;
    }
    case "explain_counting": {
      const w = env * 0.85 * amp;
      const stepPhase = Math.floor((elapsed / Math.max(0.5, duration)) * 3) % 3;
      const fingerBob = Math.sin(elapsed * 5.8) * 0.06 * amp;
      lerpJoint(pose.upperRArm, -0.18, 0.04, 0.36, w);
      lerpJoint(pose.lowerRArm, -0.58 + fingerBob, 0.18, 0.02, w);
      lerpJoint(pose.wristR, 0.12, -0.18, 0.22, w);
      if (w > 0.25) {
        pose.fingersR =
          stepPhase === 0 ? FINGERS_COUNT_1 : stepPhase === 1 ? FINGERS_COUNT_2 : FINGERS_COUNT_3;
      }
      break;
    }

    // F. Acknowledgement animations
    case "acknowledge_nod": {
      const nod = Math.sin(elapsed * 4.8) * env * 0.095 * amp;
      pose.headPitch += nod;
      pose.neckPitch += nod * 0.45;
      break;
    }
    case "acknowledge_small_wave": {
      const waveOsc = Math.sin(elapsed * 8.2);
      const w = env * 0.9 * amp;
      lerpJoint(pose.upperRArm, -0.28, -0.05, 0.18, w);
      lerpJoint(pose.lowerRArm, -1.05 + waveOsc * 0.08, 0.04, -0.1 + waveOsc * 0.16, w);
      lerpJoint(pose.wristR, 0.06, -0.08, waveOsc * 0.18, w);
      pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.2, w);
      pose.headPitch += 0.03 * w;
      break;
    }
    case "acknowledge_hand_open": {
      const w = env * 0.9 * amp;
      lerpJoint(pose.upperRArm, -0.34, 0.18, 0.3, w);
      lerpJoint(pose.lowerRArm, -0.95, 0.32, 0.02, w);
      lerpJoint(pose.wristR, 0.1, -0.25, 0.22, w);
      pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.3, w);
      pose.headPitch += 0.05 * w;
      break;
    }
    case "acknowledge_thumbs_up": {
      const w = env * 0.92 * amp;
      lerpJoint(pose.upperRArm, -0.24, 0.05, 0.34, w);
      lerpJoint(pose.lowerRArm, -0.78, 0.18, 0.04, w);
      lerpJoint(pose.wristR, -0.12, -0.32, 0.32, w);
      if (w > 0.25) pose.fingersR = FINGERS_THUMBS_UP_R;
      pose.headPitch += 0.04 * w;
      break;
    }

    // G. Goodbye animations
    case "goodbye_wave": {
      const waveOsc = Math.sin(elapsed * 7.2);
      pose.clavRRz -= 0.1 * env;
      lerpJoint(pose.upperRArm, -0.56, -0.1, -0.06, env);
      lerpJoint(pose.lowerRArm, -1.32 + waveOsc * 0.09, -0.08, -0.22 + waveOsc * 0.2, env);
      lerpJoint(pose.wristR, 0.05, -0.08, waveOsc * 0.2, env);
      pose.curlR = THREE.MathUtils.lerp(pose.curlR, 0.18, env);
      pose.headPitch = THREE.MathUtils.lerp(pose.headPitch, 0.04, env);
      break;
    }
    case "goodbye_nod": {
      const nod = Math.sin(elapsed * 3.8) * env * 0.1 * amp;
      pose.headPitch += nod;
      pose.neckPitch += nod * 0.5;
      break;
    }
  }
}
