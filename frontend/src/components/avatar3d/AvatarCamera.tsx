import { useEffect, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { CAMERA_PRESETS, type CameraPreset } from "./avatarConfig";

interface AvatarCameraProps {
  preset: CameraPreset;
  resetCounter: number;
  azimuthDelta: number;
  onAzimuthApplied: () => void;
}

export function AvatarCamera({
  preset,
  resetCounter,
  azimuthDelta,
  onAzimuthApplied,
}: AvatarCameraProps) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const goalPosRef = useRef(new THREE.Vector3(...CAMERA_PRESETS.front.position));
  const goalTargetRef = useRef(new THREE.Vector3(...CAMERA_PRESETS.front.target));
  const animatingRef = useRef(false);

  useEffect(() => {
    const cfg = CAMERA_PRESETS[preset];
    goalPosRef.current.set(...cfg.position);
    goalTargetRef.current.set(...cfg.target);
    animatingRef.current = true;
  }, [preset, resetCounter]);

  useEffect(() => {
    if (azimuthDelta === 0 || !controlsRef.current) return;
    const controls = controlsRef.current;
    const offset = controls.object.position.clone().sub(controls.target);
    offset.applyAxisAngle(new THREE.Vector3(0, 1, 0), azimuthDelta);
    controls.object.position.copy(controls.target).add(offset);
    controls.update();
    onAzimuthApplied();
  }, [azimuthDelta, onAzimuthApplied]);

  useFrame((_, delta) => {
    const controls = controlsRef.current;
    if (!controls || !animatingRef.current) return;

    const factor = Math.min(1, delta * 7);
    controls.object.position.lerp(goalPosRef.current, factor);
    controls.target.lerp(goalTargetRef.current, factor);
    controls.update();

    if (controls.object.position.distanceTo(goalPosRef.current) < 0.015) {
      animatingRef.current = false;
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enablePan={false}
      enableZoom
      enableRotate
      enableDamping
      dampingFactor={0.08}
      minDistance={0.62}
      maxDistance={5.8}
      minPolarAngle={Math.PI * 0.14}
      maxPolarAngle={Math.PI * 0.52}
      target={CAMERA_PRESETS.front.target}
    />
  );
}
