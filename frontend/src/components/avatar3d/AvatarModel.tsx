import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { useAnimations, useGLTF } from "@react-three/drei";
import * as THREE from "three";
import type { AssistantState } from "../../types/jarvis";
import { AvatarAnimationController } from "./AvatarAnimations";
import {
  DEFAULT_AVATAR_MODEL_URL,
  STATE_COLORS,
  type AvatarAnimationSettings,
  type AvatarDebugMetrics,
  type AvatarGesture,
  type AvatarModelInfo,
  type VisemeFrame,
} from "./avatarConfig";
import { FacialExpressionController } from "./FacialExpressions";
import { VisemeTimelineController, applyLipSyncToModel } from "./LipSync";

interface AvatarModelProps {
  modelUrl?: string;
  state: AssistantState;
  scale: number;
  animationIntensity?: number;
  animationSettings?: AvatarAnimationSettings;
  thinkingHint?: boolean;
  startupGreetingId?: number;
  startupSpeechAwaitingAudio?: boolean;
  startupSpeechActive?: boolean;
  activeSpeechId?: string | null;
  conversationContext?: { userText: string; assistantText: string };
  previewRequest?: { id: number; gesture: AvatarGesture; durationSeconds?: number } | null;
  resetCounter?: number;
  visemeBurst: { id: number; frames: VisemeFrame[] } | null;
  visemeChunk?: {
    id: number;
    speechId: string;
    durationMs: number;
    audioLatencyMs: number;
    frames: VisemeFrame[];
  } | null;
  onModelLoaded?: (info: AvatarModelInfo) => void;
  onVisemeSample?: (viseme: string) => void;
  onGestureChange?: (gesture: AvatarGesture) => void;
  onDebugMetrics?: (metrics: AvatarDebugMetrics) => void;
}

const FULL_VISEME_MORPHS = new Set(["viseme_aa", "viseme_O", "viseme_oh", "jawOpen", "mouthOpen"]);

const DEFAULT_ANIM_SETTINGS: AvatarAnimationSettings = {
  idleEnabled: true,
  gesturesEnabled: true,
  expressionsEnabled: true,
  intensity: 1.0,
  debugHudVisible: false,
};

export function AvatarModel({
  modelUrl = DEFAULT_AVATAR_MODEL_URL,
  state,
  scale,
  animationIntensity = 1.0,
  animationSettings = DEFAULT_ANIM_SETTINGS,
  thinkingHint = false,
  startupGreetingId,
  startupSpeechAwaitingAudio = false,
  startupSpeechActive = false,
  activeSpeechId = null,
  conversationContext,
  previewRequest,
  resetCounter = 0,
  visemeBurst,
  visemeChunk = null,
  onModelLoaded,
  onVisemeSample,
  onGestureChange,
  onDebugMetrics,
}: AvatarModelProps) {
  const groupRef = useRef<THREE.Group | null>(null);
  const gltf = useGLTF(modelUrl);
  const { actions } = useAnimations(gltf.animations, groupRef);

  const animControllerRef = useRef(new AvatarAnimationController());
  const exprControllerRef = useRef(new FacialExpressionController());
  const lipControllerRef = useRef(new VisemeTimelineController());
  const accentMatRef = useRef<THREE.MeshStandardMaterial | null>(null);
  const ringMatRef = useRef<THREE.MeshBasicMaterial | null>(null);
  const mouthBarRef = useRef<THREE.Mesh | null>(null);
  const lastReportedVisemeRef = useRef<string>("sil");
  const lastReportedGestureRef = useRef<AvatarGesture>("none");
  const latestStateRef = useRef<AssistantState>(state);
  latestStateRef.current = state;
  const latestElapsedRef = useRef<number>(0);
  const fpsAvgRef = useRef<number>(60);
  const lastDebugEmitRef = useRef<number>(0);

  const { hasFullVisemes, morphNames, isHumanRig } = useMemo(() => {
    const names = new Set<string>();
    let hasUpperArm = false;
    gltf.scene.traverse((obj) => {
      if ((obj as THREE.Bone).isBone && (obj.name === "upperarm01.L" || obj.name === "upperarm01L")) {
        hasUpperArm = true;
      }
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh && mesh.morphTargetDictionary) {
        for (const key of Object.keys(mesh.morphTargetDictionary)) {
          names.add(key);
        }
      }
    });
    const full = Array.from(names).some((n) => FULL_VISEME_MORPHS.has(n));
    return { hasFullVisemes: full, morphNames: Array.from(names), isHumanRig: hasUpperArm };
  }, [gltf.scene]);

  // Capture human bone rest matrices ONCE on mount and preserve realistic human PBR materials
  useEffect(() => {
    animControllerRef.current.initializeSkeleton(
      gltf.scene,
      latestStateRef.current,
      startupGreetingId === undefined
    );

    gltf.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      // Avoid accidental frustum culling when bones shift vertex bounds (e.g. raised arm wave)
      mesh.frustumCulled = false;

      const mat = mesh.material as THREE.MeshStandardMaterial;
      if (!mat || !mat.isMeshStandardMaterial) return;

      if (mat.name === "JarvisCyanAccent") {
        accentMatRef.current = mat;
      } else if (!isHumanRig) {
        if (mat.name === "Main") {
          mat.color.set("#162338");
          mat.metalness = 0.68;
          mat.roughness = 0.28;
        } else if (mat.name === "Grey") {
          mat.color.set("#32445e");
          mat.metalness = 0.78;
          mat.roughness = 0.25;
        } else if (mat.name === "Black") {
          mat.color.set("#0b1322");
          mat.emissiveIntensity = 0.45;
          accentMatRef.current = mat;
        }
      }
    });

    const animCtrl = animControllerRef.current;
    const lipCtrl = lipControllerRef.current;
    return () => {
      lipCtrl.reset();
      for (const action of Object.values(actions)) {
        action?.stop();
      }
      animCtrl.triggerGesture("none", 0.1);
      animCtrl.rigPose.restoreCanonicalRestPose(gltf.scene);
    };
  }, [gltf.scene, isHumanRig, actions]);

  // Subtle state tint on chest emblem glow without altering realistic clothing/skin colors
  useEffect(() => {
    if (accentMatRef.current) {
      accentMatRef.current.emissive.set(STATE_COLORS[state]);
    }
  }, [state]);

  useEffect(() => {
    onModelLoaded?.({
      modelPath: modelUrl,
      label: isHumanRig ? "JARVIS Human Digital Assistant (glTF 2.0)" : "JARVIS Rigged Model",
      isRiggedGltf: true,
      hasFullVisemeMorphs: hasFullVisemes,
      animations: gltf.animations.map((a) => a.name),
      morphTargets: morphNames,
    });
  }, [gltf.animations, hasFullVisemes, isHumanRig, modelUrl, morphNames, onModelLoaded]);

  useEffect(() => {
    animControllerRef.current.setThinkingHint(thinkingHint);
  }, [thinkingHint]);

  useEffect(() => {
    animControllerRef.current.setOptions({
      idleEnabled: animationSettings.idleEnabled,
      gesturesEnabled: animationSettings.gesturesEnabled,
      intensity: animationSettings.intensity,
    });
  }, [animationSettings]);

  useEffect(() => {
    if (conversationContext) {
      animControllerRef.current.setConversationContext(
        conversationContext.userText,
        conversationContext.assistantText
      );
    }
  }, [conversationContext]);

  useEffect(() => {
    if (previewRequest && previewRequest.id > 0) {
      if (previewRequest.gesture === "greeting_wave") {
        animControllerRef.current.triggerTestGreeting();
      } else {
        animControllerRef.current.previewAnimation(
          previewRequest.gesture,
          previewRequest.durationSeconds ?? 2.6
        );
      }
    }
  }, [previewRequest]);

  const wasStartupAudioActiveRef = useRef(false);
  useEffect(() => {
    if (startupGreetingId && startupGreetingId > 0) {
      animControllerRef.current.triggerStartupGreeting(startupSpeechAwaitingAudio, 9.2);
    }
  }, [startupGreetingId, startupSpeechAwaitingAudio]);

  useEffect(() => {
    if (startupSpeechActive && !wasStartupAudioActiveRef.current) {
      wasStartupAudioActiveRef.current = true;
      animControllerRef.current.notifyStartupAudioStarted(9.2);
    } else if (!startupSpeechActive && wasStartupAudioActiveRef.current) {
      wasStartupAudioActiveRef.current = false;
      animControllerRef.current.notifyStartupAudioFinished();
    }
  }, [startupSpeechActive]);

  useEffect(() => {
    if (resetCounter > 0) {
      animControllerRef.current.resetToNeutral(latestStateRef.current);
      if (latestStateRef.current !== "speaking") {
        lipControllerRef.current.reset();
      }
      onGestureChange?.("none");
    }
  }, [resetCounter, onGestureChange]);

  useEffect(() => {
    animControllerRef.current.syncState(actions, state, latestElapsedRef.current);
    if (state !== "speaking") {
      lipControllerRef.current.reset();
    }
  }, [actions, state]);

  useEffect(() => {
    if (visemeChunk && visemeChunk.frames.length > 0) {
      lipControllerRef.current.scheduleChunk(
        visemeChunk.speechId,
        visemeChunk.frames,
        visemeChunk.durationMs,
        visemeChunk.audioLatencyMs
      );
    } else if (visemeChunk === null && state !== "speaking") {
      lipControllerRef.current.reset();
    }
  }, [visemeChunk, state]);

  useEffect(() => {
    if (visemeBurst && visemeBurst.frames.length > 0) {
      lipControllerRef.current.enqueue(visemeBurst.frames);
    } else if (visemeBurst === null && !visemeChunk) {
      lipControllerRef.current.reset();
    }
  }, [visemeBurst, visemeChunk]);

  useFrame((frameState, delta) => {
    const root = groupRef.current;
    if (!root) return;

    const elapsed = frameState.clock.getElapsedTime();
    latestElapsedRef.current = elapsed;
    const instFps = delta > 0.001 ? Math.min(144, 1 / delta) : 60;
    fpsAvgRef.current = fpsAvgRef.current * 0.9 + instFps * 0.1;

    const isSpeaking = state === "speaking";

    const sample = lipControllerRef.current.step(delta, isSpeaking, activeSpeechId);
    applyLipSyncToModel(root, sample, isSpeaking, hasFullVisemes, delta);

    if (sample.viseme !== lastReportedVisemeRef.current) {
      lastReportedVisemeRef.current = sample.viseme;
      onVisemeSample?.(sample.viseme);
    }

    const activeExpr = animControllerRef.current.activeExpression;
    exprControllerRef.current.update(
      root,
      accentMatRef.current,
      state,
      elapsed,
      delta,
      {
        isStartupGreeting: animControllerRef.current.isStartupGreetingActive,
        expression: activeExpr,
        expressionsEnabled: animationSettings.expressionsEnabled,
        idleEnabled: animationSettings.idleEnabled,
        isMouthArticulating: sample.viseme !== "sil" || sample.jawOpen > 0.06,
      }
    );
    animControllerRef.current.applyPostureOffsets(
      root,
      state,
      elapsed,
      delta,
      animationIntensity
    );

    const activeG = animControllerRef.current.currentGesture;
    if (activeG !== lastReportedGestureRef.current) {
      lastReportedGestureRef.current = activeG;
      onGestureChange?.(activeG);
    }

    if (
      animationSettings.debugHudVisible &&
      onDebugMetrics &&
      elapsed - lastDebugEmitRef.current >= 0.25
    ) {
      lastDebugEmitRef.current = elapsed;
      onDebugMetrics({
        state,
        activeGesture: activeG,
        expression: activeExpr,
        viseme: sample.viseme,
        transitionStatus: animControllerRef.current.currentTransitionStatus,
        fps: Math.round(fpsAvgRef.current),
      });
    }

    if (ringMatRef.current) {
      ringMatRef.current.color.set(STATE_COLORS[state]);
      ringMatRef.current.opacity =
        state === "offline" ? 0.18 : 0.42 + Math.sin(elapsed * 2.4) * 0.12;
    }

    if (mouthBarRef.current) {
      const targetScale = isSpeaking ? 1 + sample.jawOpen * 0.2 : 1;
      mouthBarRef.current.scale.setScalar(targetScale);
    }
  });

  return (
    <group position={[0, 0, 0]}>
      <group ref={groupRef} scale={scale}>
        <primitive object={gltf.scene} />
      </group>

      {/* Subtle holographic floor indicator ring */}
      <mesh
        ref={mouthBarRef}
        rotation={[-Math.PI / 2, 0, 0]}
        position={[0, 0.015, 0]}
      >
        <ringGeometry args={[0.52, 0.60, 64]} />
        <meshBasicMaterial
          ref={ringMatRef}
          color={STATE_COLORS[state]}
          transparent
          opacity={0.45}
          side={THREE.DoubleSide}
        />
      </mesh>
    </group>
  );
}
