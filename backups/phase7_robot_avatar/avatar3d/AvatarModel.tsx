import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { useAnimations, useGLTF } from "@react-three/drei";
import * as THREE from "three";
import type { AssistantState } from "../../types/jarvis";
import { AvatarAnimationController } from "./AvatarAnimations";
import {
  DEFAULT_AVATAR_MODEL_URL,
  STATE_COLORS,
  type AvatarModelInfo,
  type VisemeFrame,
} from "./avatarConfig";
import { FacialExpressionController } from "./FacialExpressions";
import { VisemeTimelineController, applyLipSyncToModel } from "./LipSync";

interface AvatarModelProps {
  modelUrl?: string;
  state: AssistantState;
  scale: number;
  visemeBurst: { id: number; frames: VisemeFrame[] } | null;
  onModelLoaded?: (info: AvatarModelInfo) => void;
  onVisemeSample?: (viseme: string) => void;
}

const FULL_VISEME_MORPHS = new Set(["viseme_aa", "viseme_oh", "jawOpen", "mouthOpen"]);

export function AvatarModel({
  modelUrl = DEFAULT_AVATAR_MODEL_URL,
  state,
  scale,
  visemeBurst,
  onModelLoaded,
  onVisemeSample,
}: AvatarModelProps) {
  const groupRef = useRef<THREE.Group | null>(null);
  const gltf = useGLTF(modelUrl);
  const { actions } = useAnimations(gltf.animations, groupRef);

  const animControllerRef = useRef(new AvatarAnimationController());
  const exprControllerRef = useRef(new FacialExpressionController());
  const lipControllerRef = useRef(new VisemeTimelineController());
  const visorMatRef = useRef<THREE.MeshStandardMaterial | null>(null);
  const ringMatRef = useRef<THREE.MeshBasicMaterial | null>(null);
  const mouthBarRef = useRef<THREE.Mesh | null>(null);
  const lastReportedVisemeRef = useRef<string>("sil");

  const { hasFullVisemes, morphNames } = useMemo(() => {
    const names = new Set<string>();
    gltf.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh && mesh.morphTargetDictionary) {
        for (const key of Object.keys(mesh.morphTargetDictionary)) {
          names.add(key);
        }
      }
    });
    const full = Array.from(names).some((n) => FULL_VISEME_MORPHS.has(n));
    return { hasFullVisemes: full, morphNames: Array.from(names) };
  }, [gltf.scene]);

  // Apply futuristic metallic & cyan-accent PBR finish to the rigged humanoid robot
  useEffect(() => {
    const accentHex = STATE_COLORS[state];
    gltf.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      const mat = mesh.material as THREE.MeshStandardMaterial;
      if (!mat || !mat.isMeshStandardMaterial) return;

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
        mat.emissive.set(accentHex);
        mat.emissiveIntensity = 0.45;
        visorMatRef.current = mat;
      }
    });
  }, [gltf.scene, state]);

  useEffect(() => {
    onModelLoaded?.({
      modelPath: modelUrl,
      label: "JARVIS Rigged Humanoid (glTF 2.0)",
      isRiggedGltf: true,
      hasFullVisemeMorphs: hasFullVisemes,
      animations: gltf.animations.map((a) => a.name),
      morphTargets: morphNames,
    });
  }, [gltf.animations, hasFullVisemes, modelUrl, morphNames, onModelLoaded]);

  useEffect(() => {
    animControllerRef.current.syncState(actions, state);
    if (state !== "speaking") {
      lipControllerRef.current.reset();
    }
  }, [actions, state]);

  useEffect(() => {
    if (visemeBurst && visemeBurst.frames.length > 0) {
      lipControllerRef.current.enqueue(visemeBurst.frames);
    }
  }, [visemeBurst]);

  useFrame((frameState, delta) => {
    const root = groupRef.current;
    if (!root) return;

    const elapsed = frameState.clock.getElapsedTime();
    const isSpeaking = state === "speaking";

    const sample = lipControllerRef.current.step(delta, isSpeaking);
    applyLipSyncToModel(root, sample, isSpeaking, hasFullVisemes);

    if (sample.viseme !== lastReportedVisemeRef.current) {
      lastReportedVisemeRef.current = sample.viseme;
      onVisemeSample?.(sample.viseme);
    }

    exprControllerRef.current.update(
      root,
      visorMatRef.current,
      state,
      elapsed,
      delta
    );
    animControllerRef.current.applyPostureOffsets(root, state, elapsed);

    if (ringMatRef.current) {
      ringMatRef.current.color.set(STATE_COLORS[state]);
      ringMatRef.current.opacity =
        state === "offline" ? 0.2 : 0.45 + Math.sin(elapsed * 3) * 0.15;
    }

    // Subtle holographic speech-modulation ring attached near floor/chest when speaking
    if (mouthBarRef.current) {
      const targetScale = isSpeaking ? 1 + sample.jawOpen * 0.25 : 1;
      mouthBarRef.current.scale.setScalar(targetScale);
    }
  });

  return (
    <group position={[0, 0, 0]}>
      <group ref={groupRef} scale={scale}>
        <primitive object={gltf.scene} />
      </group>

      {/* Holographic telemetry ring beneath avatar feet */}
      <mesh
        ref={mouthBarRef}
        rotation={[-Math.PI / 2, 0, 0]}
        position={[0, 0.02, 0]}
      >
        <ringGeometry args={[1.05, 1.18, 64]} />
        <meshBasicMaterial
          ref={ringMatRef}
          color={STATE_COLORS[state]}
          transparent
          opacity={0.5}
          side={THREE.DoubleSide}
        />
      </mesh>
    </group>
  );
}
