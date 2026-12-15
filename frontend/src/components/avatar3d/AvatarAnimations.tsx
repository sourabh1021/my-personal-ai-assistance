import * as THREE from "three";
import type { AssistantState } from "../../types/jarvis";
import type { AvatarExpression, AvatarGesture } from "./avatarConfig";
import {
  classifyConversationCue,
  ConversationalGesturePlanner,
  pickExpressionForStateAndCue,
  type ConversationIntentCue,
} from "./AvatarContextClassifier";
import { applyGestureFromLibrary, type PostureTargets } from "./AvatarGestureLibrary";
import { AvatarRigPoseController } from "./AvatarRigPose";

const STATE_CLIP_MAP: Record<AssistantState, string[]> = {
  idle: ["Idle", "Standing"],
  listening: ["Standing", "Idle"],
  processing: ["Idle", "Standing"],
  thinking: ["Idle", "Standing"],
  speaking: ["Idle", "Yes", "Standing"],
  interrupted: ["Standing", "Idle"],
  executing_action: ["Standing", "Walking", "Idle"],
  error: ["No", "Idle"],
  offline: ["Sitting", "Idle"],
};

// Plays once per application session so tab switches never replay the startup greeting
let startupGreetingPlayedThisSession = false;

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

export function resetStartupGreetingFlagForTests(): void {
  startupGreetingPlayedThisSession = false;
}

export interface AnimationControllerOptions {
  idleEnabled: boolean;
  gesturesEnabled: boolean;
  intensity: number;
}

/**
 * Centralized single-owner skeletal & gesture controller.
 * All movements start from and return cleanly to the approved Image-2 neutral standing pose.
 */
export class AvatarAnimationController {
  private activeClip: string | null = null;
  private isHumanSkeleton = false;
  private startupActive = false;
  private startupAwaitingAudio = false;
  private startupElapsed = 0;
  private startupDuration = 5.0;
  private activeGesture: AvatarGesture = "none";
  private gestureElapsed = 0;
  private gestureDuration = 2.4;
  private previewOverride = false;
  private lastState: AssistantState = "idle";
  private thinkingRequested = false;
  private autoTriggerGreeting = true;
  private currentCue: ConversationIntentCue = "chat";
  private listenStep = 0;
  private thinkStep = 0;
  private transitionStatus = "settled_idle";
  private options: AnimationControllerOptions = {
    idleEnabled: true,
    gesturesEnabled: true,
    intensity: 1.0,
  };

  private readonly gesturePlanner = new ConversationalGesturePlanner();

  // Reused per-frame pose scratch buffer (zero GC churn at 60 FPS)
  private readonly poseScratch: PostureTargets = {
    clavLRz: -0.04,
    clavRRz: 0.04,
    upperLArm: { rx: 0.03, ry: 0, rz: -0.46 },
    lowerLArm: { rx: 0.66, ry: -0.18, rz: -0.02 },
    wristL: { rx: 0.12, ry: 0.42, rz: -0.52 },
    curlL: 0.75,
    fingersL: undefined,
    upperRArm: { rx: 0.03, ry: 0, rz: 0.46 },
    lowerRArm: { rx: 0.66, ry: 0.18, rz: 0.02 },
    wristR: { rx: 0.12, ry: -0.42, rz: 0.52 },
    curlR: 0.75,
    fingersR: undefined,
    neckPitch: 0,
    headPitch: 0,
    headYaw: 0,
    headRoll: 0,
  };

  readonly rigPose = new AvatarRigPoseController();

  private startGreetingIfEligible(state: AssistantState): void {
    if (
      this.autoTriggerGreeting &&
      this.isHumanSkeleton &&
      !startupGreetingPlayedThisSession &&
      state !== "offline"
    ) {
      startupGreetingPlayedThisSession = true;
      this.startupActive = true;
      this.startupElapsed = 0;
      this.activeGesture = "greeting_wave";
      this.transitionStatus = "startup_greeting";
    }
  }

  triggerStartupGreeting(awaitingAudio = false, durationSeconds = 5.0): void {
    if (!this.isHumanSkeleton || startupGreetingPlayedThisSession) {
      return;
    }
    startupGreetingPlayedThisSession = true;
    this.startupActive = true;
    this.startupAwaitingAudio = awaitingAudio;
    this.startupElapsed = 0;
    this.startupDuration = awaitingAudio ? Math.max(8.5, durationSeconds) : durationSeconds;
    this.previewOverride = false;
    this.activeGesture = awaitingAudio ? "greeting_nod" : "greeting_wave";
    this.transitionStatus = awaitingAudio ? "startup_preparing" : "startup_greeting";
  }

  /** Lock startup greeting gesture timeline to real audio start (voice.tts_started). */
  notifyStartupAudioStarted(durationSeconds = 9.0): void {
    if (!this.isHumanSkeleton) return;
    if (!this.startupActive && !startupGreetingPlayedThisSession) {
      startupGreetingPlayedThisSession = true;
    }
    this.startupActive = true;
    this.startupAwaitingAudio = false;
    this.startupElapsed = 0;
    this.startupDuration = Math.max(7.0, durationSeconds);
    this.activeGesture = "greeting_wave";
    this.transitionStatus = "startup_greeting";
  }

  /** Smoothly conclude startup greeting into canonical neutral pose when speech ends. */
  notifyStartupAudioFinished(): void {
    if (this.startupActive) {
      this.startupActive = false;
      this.startupAwaitingAudio = false;
      this.triggerGesture("none", 0.5);
      this.transitionStatus = "settled_idle";
    }
  }

  /** Trigger a manual greeting test from settings without re-enabling startup intro guards. */
  triggerTestGreeting(): void {
    this.previewAnimation("greeting_wave", 3.2);
  }

  /** Preview any Stage C animation on demand from developer/animation controls. */
  previewAnimation(gesture: AvatarGesture, durationSeconds = 2.6): void {
    this.startupActive = false;
    this.previewOverride = true;
    this.triggerGesture(gesture, durationSeconds);
    this.transitionStatus = `preview:${gesture}`;
  }

  setOptions(next: Partial<AnimationControllerOptions>): void {
    this.options = { ...this.options, ...next };
  }

  setConversationContext(userText: string, assistantText = ""): void {
    this.currentCue = classifyConversationCue(userText, assistantText);
  }

  initializeSkeleton(
    root: THREE.Object3D,
    initialState: AssistantState = "idle",
    autoTriggerGreeting = true
  ): void {
    this.autoTriggerGreeting = autoTriggerGreeting;
    this.rigPose.captureRestPose(root);
    this.isHumanSkeleton =
      this.rigPose.hasBone("upperarm01.L") && this.rigPose.hasBone("lowerarm01.L");

    if (this.isHumanSkeleton && this.rigPose.isReady) {
      this.snapToNeutralPose(initialState);
    }
    this.startGreetingIfEligible(initialState);
  }

  /** Reset any preview/active gesture and smoothly settle back into neutral standing pose. */
  resetToNeutral(state: AssistantState = "idle"): void {
    this.startupActive = false;
    this.previewOverride = false;
    this.triggerGesture("none", 0.4);
    this.lastState = state;
    this.transitionStatus = state === "idle" ? "settled_idle" : `returning_${state}`;
  }

  /** Immediately orient all human bones into the canonical relaxed standing pose (alpha = 1). */
  snapToNeutralPose(state: AssistantState = "idle"): void {
    if (!this.isHumanSkeleton || !this.rigPose.isReady) return;
    this.populateNeutralScratch(state, 0, 0, 1);
    this.blendScratchToRig(1, 1, 0, 0, 0, 0);
  }

  get isStartupGreetingActive(): boolean {
    return this.startupActive;
  }

  get currentGesture(): AvatarGesture {
    return this.activeGesture;
  }

  get activeExpression(): AvatarExpression {
    return pickExpressionForStateAndCue(this.lastState, this.currentCue, this.startupActive);
  }

  get currentTransitionStatus(): string {
    return this.transitionStatus;
  }

  setThinkingHint(active: boolean): void {
    this.thinkingRequested = active;
  }

  triggerGesture(gesture: AvatarGesture, durationSeconds = 2.4): void {
    this.activeGesture = gesture;
    this.gestureElapsed = 0;
    this.gestureDuration = Math.max(0.3, durationSeconds);
  }

  syncState(
    actions: Record<string, THREE.AnimationAction | null>,
    state: AssistantState,
    elapsedSeconds = 0
  ): string | null {
    // Keep GLB default A-pose clip stopped on the human rig so AvatarRigPose owns all transforms
    if (this.isHumanSkeleton) {
      for (const action of Object.values(actions)) {
        action?.stop();
      }
      this.startGreetingIfEligible(state);
      if (state !== this.lastState) {
        if (state === "interrupted") {
          // Priority 1: Emergency interruption immediately clears speaking/gesture playback
          this.startupActive = false;
          this.previewOverride = false;
          this.triggerGesture("none", 0.4);
          this.transitionStatus = "interrupted_reset";
        } else if (state === "speaking" && !this.startupActive) {
          this.previewOverride = false;
          if (!this.options.gesturesEnabled) {
            this.triggerGesture("speaking_idle", 2.0);
          } else {
            const picked = this.gesturePlanner.pickSpeakingGesture(this.currentCue, elapsedSeconds);
            this.triggerGesture(picked.gesture, picked.durationSeconds);
          }
          this.transitionStatus = `blending:${this.activeGesture}`;
        } else if (state === "executing_action") {
          this.previewOverride = false;
          this.triggerGesture(
            this.options.gesturesEnabled ? "acknowledge_hand_open" : "acknowledge_nod",
            1.8
          );
          this.transitionStatus = `blending:${this.activeGesture}`;
        } else if (state === "processing" || state === "thinking") {
          this.previewOverride = false;
          // Thinking must NEVER lift hands/arms — head tilt and neutral idle posture only
          const nextThink = this.gesturePlanner.pickThinkingVariant(
            state === "thinking" || this.thinkingRequested || this.currentCue === "explanation",
            this.thinkStep
          );
          this.thinkStep += 1;
          this.triggerGesture(nextThink, 2.4);
          this.transitionStatus = `blending:${nextThink}`;
        } else if (state === "listening") {
          this.previewOverride = false;
          const nextListen = this.gesturePlanner.pickListeningVariant(this.listenStep);
          this.listenStep += 1;
          this.triggerGesture(nextListen, 2.6);
          this.transitionStatus = `blending:${nextListen}`;
        } else if (state === "idle" && !this.startupActive) {
          this.previewOverride = false;
          if (this.lastState === "processing" || this.lastState === "thinking") {
            this.triggerGesture("thinking_transition", 0.5);
            this.transitionStatus = "returning_neutral";
          } else {
            this.triggerGesture("none", 0.5);
            this.transitionStatus = "settled_idle";
          }
        } else if (state === "error" || state === "offline") {
          this.startupActive = false;
          this.previewOverride = false;
          this.triggerGesture("none", 0.5);
          this.transitionStatus = state === "error" ? "error_serious" : "offline_rest";
        }
        this.lastState = state;
      }
      return "HumanProcedural";
    }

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

  private populateNeutralScratch(
    state: AssistantState,
    breathPhase: number,
    idleScale: number,
    amp: number,
    elapsedTime = 0
  ): void {
    const shoulderLift = idleScale * Math.max(0, Math.sin(breathPhase)) * 0.008 * amp;
    const p = this.poseScratch;
    p.clavLRz = -0.04 + shoulderLift;
    p.clavRRz = 0.04 - shoulderLift;

    p.upperLArm.rx = 0.03;
    p.upperLArm.ry = 0;
    p.upperLArm.rz = -0.46 - idleScale * Math.sin(breathPhase) * 0.005 * amp;
    p.lowerLArm.rx = 0.66;
    p.lowerLArm.ry = -0.18;
    p.lowerLArm.rz = -0.02;
    p.wristL.rx = 0.12;
    p.wristL.ry = 0.42;
    p.wristL.rz = -0.52;
    p.curlL = 0.75;
    p.fingersL = undefined;

    p.upperRArm.rx = 0.03;
    p.upperRArm.ry = 0;
    p.upperRArm.rz = 0.46 + idleScale * Math.sin(breathPhase) * 0.005 * amp;
    p.lowerRArm.rx = 0.66;
    p.lowerRArm.ry = 0.18;
    p.lowerRArm.rz = 0.02;
    p.wristR.rx = 0.12;
    p.wristR.ry = -0.42;
    p.wristR.rz = 0.52;
    p.curlR = 0.75;
    p.fingersR = undefined;

    p.neckPitch = state === "offline" ? 0.1 : 0.008;
    p.headPitch = state === "offline" ? 0.08 : 0;
    p.headYaw = idleScale * Math.sin(elapsedTime * 0.35) * 0.02 * amp;
    p.headRoll = state === "error" ? 0.05 : 0;
  }

  private blendScratchToRig(
    smooth: number,
    armSmooth: number,
    spinePitch: number,
    spineYaw: number,
    chestPitch: number,
    sway: number
  ): void {
    const p = this.poseScratch;

    // Spine & weight shift
    this.rigPose.blendBoneWorldDelta("spine05", spinePitch * 0.4, sway * 0.5, sway * 0.35, smooth);
    this.rigPose.blendBoneWorldDelta("spine03", chestPitch + spinePitch * 0.5, spineYaw * 0.4, 0, smooth);
    this.rigPose.blendBoneWorldDelta("spine01", chestPitch * 0.5, spineYaw * 0.4, 0, smooth);

    // Relaxed shoulder-width legs
    this.rigPose.blendBoneWorldDelta("upperleg01.L", -0.015, 0.01, 0.01 + sway * 0.15, smooth);
    this.rigPose.blendBoneWorldDelta("upperleg01.R", -0.015, -0.01, -0.01 + sway * 0.15, smooth);
    this.rigPose.blendBoneWorldDelta("lowerleg01.L", 0.03, 0, 0, smooth);
    this.rigPose.blendBoneWorldDelta("lowerleg01.R", 0.03, 0, 0, smooth);

    // Neck & head
    this.rigPose.blendBoneWorldDelta("neck01", p.neckPitch * 0.6, p.headYaw * 0.35, p.headRoll * 0.3, smooth);
    this.rigPose.blendBoneWorldDelta("neck02", p.neckPitch * 0.4, p.headYaw * 0.25, p.headRoll * 0.2, smooth);
    this.rigPose.blendBoneWorldDelta("head", p.headPitch, p.headYaw * 0.55, p.headRoll * 0.6, smooth);

    // Left arm & hand
    this.rigPose.blendBoneWorldDelta("clavicle.L", 0, 0, p.clavLRz, armSmooth);
    this.rigPose.blendBoneWorldDelta("upperarm01.L", p.upperLArm.rx, p.upperLArm.ry, p.upperLArm.rz, armSmooth);
    this.rigPose.blendBoneWorldDelta("lowerarm01.L", p.lowerLArm.rx, p.lowerLArm.ry, p.lowerLArm.rz, armSmooth);
    this.rigPose.blendBoneWorldDelta("wrist.L", p.wristL.rx, p.wristL.ry, p.wristL.rz, armSmooth);
    this.rigPose.blendHandCurl("L", p.curlL, armSmooth, p.fingersL);

    // Right arm & hand
    this.rigPose.blendBoneWorldDelta("clavicle.R", 0, 0, p.clavRRz, armSmooth);
    this.rigPose.blendBoneWorldDelta("upperarm01.R", p.upperRArm.rx, p.upperRArm.ry, p.upperRArm.rz, armSmooth);
    this.rigPose.blendBoneWorldDelta("lowerarm01.R", p.lowerRArm.rx, p.lowerRArm.ry, p.lowerRArm.rz, armSmooth);
    this.rigPose.blendBoneWorldDelta("wrist.R", p.wristR.rx, p.wristR.ry, p.wristR.rz, armSmooth);
    this.rigPose.blendHandCurl("R", p.curlR, armSmooth, p.fingersR);
  }

  applyPostureOffsets(
    root: THREE.Object3D,
    state: AssistantState,
    elapsedTime: number,
    deltaSeconds = 0.016,
    intensity = 1.0
  ): void {
    if (!this.isHumanSkeleton || !this.rigPose.isReady) {
      const neck = root.getObjectByName("Neck");
      const torso = root.getObjectByName("Torso");
      if (torso) {
        torso.rotation.x = THREE.MathUtils.lerp(
          torso.rotation.x,
          Math.sin(elapsedTime * 1.7) * 0.015,
          0.08
        );
      }
      if (neck) {
        neck.rotation.x = THREE.MathUtils.lerp(neck.rotation.x, 0, 0.08);
      }
      return;
    }

    const dt = Math.min(0.05, Math.max(0.001, deltaSeconds));
    const amp = THREE.MathUtils.clamp(intensity * this.options.intensity, 0.25, 1.5);
    const smooth = 1 - Math.exp(-7.5 * dt);
    const fastSmooth = 1 - Math.exp(-14.0 * dt);

    this.startGreetingIfEligible(state);

    // 1. Advance startup wave cleanly unless waiting on initial Chunk 0 CUDA synthesis or interrupted
    if (this.startupActive) {
      if (state === "interrupted" || state === "offline") {
        this.startupActive = false;
        this.startupAwaitingAudio = false;
        this.activeGesture = "none";
        this.transitionStatus = "interrupted_reset";
      } else if (this.startupAwaitingAudio) {
        this.startupElapsed += dt;
        // Safety fallback: if audio never started within 5s, play visual greeting gracefully
        if (this.startupElapsed >= 5.0) {
          this.startupAwaitingAudio = false;
          this.startupElapsed = 0;
          this.startupDuration = 5.0;
          this.activeGesture = "greeting_wave";
          this.transitionStatus = "startup_greeting";
        }
      } else {
        this.startupElapsed += dt;
        if (this.startupElapsed >= this.startupDuration) {
          this.startupActive = false;
          this.triggerGesture(state === "speaking" ? "speaking_small_nod" : "none", 3.0);
          this.transitionStatus =
            state === "speaking" ? "blending:speaking_small_nod" : "settled_idle";
        }
      }
    }

    // 2. Advance active gesture / cooldown cycle
    this.gestureElapsed += dt;
    if (this.previewOverride && this.gestureElapsed >= this.gestureDuration) {
      this.previewOverride = false;
      this.triggerGesture("none", 0.5);
      this.transitionStatus = "settled_idle";
    } else if (!this.startupActive && !this.previewOverride && this.gestureElapsed >= this.gestureDuration) {
      if (state === "speaking") {
        if (!this.options.gesturesEnabled) {
          this.triggerGesture("speaking_idle", 2.0);
        } else {
          const picked = this.gesturePlanner.pickSpeakingGesture(this.currentCue, elapsedTime);
          this.triggerGesture(picked.gesture, picked.durationSeconds);
        }
        this.transitionStatus = `blending:${this.activeGesture}`;
      } else if (state === "listening") {
        const nextListen = this.gesturePlanner.pickListeningVariant(this.listenStep);
        this.listenStep += 1;
        this.triggerGesture(nextListen, 2.8);
      } else if (state === "processing" || state === "thinking") {
        const nextThink = this.gesturePlanner.pickThinkingVariant(
          state === "thinking",
          this.thinkStep
        );
        this.thinkStep += 1;
        this.triggerGesture(nextThink, 2.6);
      } else if (this.activeGesture !== "none") {
        this.triggerGesture("none", 0.5);
        this.transitionStatus = "settled_idle";
      }
    }

    // 3. Subtle living idle foundation (always anchored to Image-2 neutral standing pose)
    const idleScale = !this.options.idleEnabled || state === "offline" ? 0 : 1;
    const breathPhase = elapsedTime * 1.5;
    const breath = idleScale * Math.sin(breathPhase) * 0.012 * amp;
    const sway = idleScale * Math.sin(elapsedTime * 0.48) * 0.006 * amp;

    const spinePitch = breath * 0.6;
    const spineYaw = sway * 0.4;
    const chestPitch = -breath * 1.1;

    const p = this.poseScratch;
    this.populateNeutralScratch(state, breathPhase, idleScale, amp, elapsedTime);

    // 4. Evaluate active gesture cleanly onto neutral scratch targets
    if (this.startupActive) {
      applyGestureFromLibrary(
        p,
        this.startupAwaitingAudio ? "greeting_nod" : "greeting_wave",
        this.startupElapsed,
        this.startupAwaitingAudio ? 2.0 : this.startupDuration,
        elapsedTime,
        amp,
        state === "speaking"
      );
    } else if (state !== "interrupted" && state !== "offline") {
      const canUseArmGestures =
        this.previewOverride || state === "speaking" || state === "executing_action";
      const nonArmSafe: Set<AvatarGesture> = new Set([
        "none",
        "speaking_idle",
        "speaking_small_nod",
        "greeting_nod",
        "goodbye_nod",
        "goodbye_final_idle",
        "acknowledge_nod",
        "listening_idle",
        "listening_nod",
        "listening_head_tilt",
        "listening_acknowledgement",
        "thinking_idle",
        "thinking_head_tilt",
        "thinking_transition",
      ]);
      const baseGesture =
        this.options.gesturesEnabled ||
        this.previewOverride ||
        this.activeGesture === "speaking_idle" ||
        this.activeGesture === "listening_idle" ||
        this.activeGesture === "thinking_idle"
          ? this.activeGesture
          : "none";
      const gestureToApply: AvatarGesture =
        canUseArmGestures || nonArmSafe.has(baseGesture) ? baseGesture : "thinking_idle";
      applyGestureFromLibrary(
        p,
        gestureToApply,
        this.gestureElapsed,
        this.gestureDuration,
        elapsedTime,
        amp,
        state === "speaking"
      );
    }

    const armSmooth = state === "interrupted" ? fastSmooth : smooth;
    this.blendScratchToRig(smooth, armSmooth, spinePitch, spineYaw, chestPitch, sway);
  }
}
