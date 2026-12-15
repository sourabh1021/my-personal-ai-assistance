import { fireEvent, render, screen } from "@testing-library/react";
import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { Avatar3D } from "../components/avatar3d/Avatar3D";
import {
  AvatarAnimationController,
  pickClipForState,
  resetStartupGreetingFlagForTests,
} from "../components/avatar3d/AvatarAnimations";
import { PREVIEWABLE_ANIMATIONS } from "../components/avatar3d/avatarConfig";
import {
  classifyConversationCue,
  ConversationalGesturePlanner,
  pickExpressionForStateAndCue,
} from "../components/avatar3d/AvatarContextClassifier";
import { AvatarControls } from "../components/avatar3d/AvatarControls";
import { FacialExpressionController } from "../components/avatar3d/FacialExpressions";
import {
  VisemeTimelineController,
  applyLipSyncToModel,
  getVisemeRecipe,
} from "../components/avatar3d/LipSync";
import type { AssistantState } from "../types/jarvis";

function buildMockHumanScene(sanitizedNames = false): { root: THREE.Group; body: THREE.Mesh; teeth: THREE.Mesh } {
  const root = new THREE.Group();
  const boneNames = [
    "spine05",
    "spine03",
    "spine01",
    "neck01",
    "neck02",
    "head",
    "clavicle.L",
    "upperarm01.L",
    "lowerarm01.L",
    "wrist.L",
    "clavicle.R",
    "upperarm01.R",
    "lowerarm01.R",
    "wrist.R",
    "upperleg01.L",
    "upperleg01.R",
    "lowerleg01.L",
    "lowerleg01.R",
    "finger2-1.L",
    "finger2-2.L",
    "finger2-3.L",
    "finger2-1.R",
    "finger2-2.R",
    "finger2-3.R",
  ];
  for (const rawName of boneNames) {
    const b = new THREE.Bone();
    b.name = sanitizedNames ? rawName.replace(/\./g, "") : rawName;
    root.add(b);
  }

  const morphDict = {
    viseme_aa: 0,
    viseme_E: 1,
    viseme_I: 2,
    viseme_O: 3,
    viseme_U: 4,
    viseme_PP: 5,
    viseme_FF: 6,
    jawOpen: 7,
    mouthPucker: 8,
    mouthFunnel: 9,
    mouthRollLower: 10,
    mouthShrugLower: 11,
    mouthRollUpper: 12,
    mouthClose: 13,
    mouthSmileLeft: 14,
    mouthSmileRight: 15,
    tongueOut: 16,
    viseme_TH: 17,
    viseme_DD: 18,
    viseme_kk: 19,
    viseme_CH: 20,
    viseme_SS: 21,
    viseme_nn: 22,
    viseme_RR: 23,
  };

  const makeMorphMesh = (name: string) => {
    const m = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial());
    m.name = name;
    m.morphTargetDictionary = { ...morphDict };
    m.morphTargetInfluences = new Array(Object.keys(morphDict).length).fill(0);
    return m;
  };

  const body = makeMorphMesh("JarvisBody");
  const teeth = makeMorphMesh("JarvisTeeth");
  const tongue = makeMorphMesh("JarvisTongue");
  root.add(body);
  root.add(teeth);
  root.add(tongue);
  return { root, body, teeth };
}

describe("VisemeTimelineController & Multi-Mesh Phonemes", () => {
  it("drives compound A/E/I/O/U/M/F/V/W morphs across body + teeth and resets on interrupt", () => {
    const controller = new VisemeTimelineController();
    const { root, body, teeth } = buildMockHumanScene();

    controller.enqueue([
      { viseme: "PP", jaw_open: 0.0, lip_round: 0.05, lip_wide: 0.2, duration_ms: 80 },
      { viseme: "aa", jaw_open: 0.85, lip_round: 0.15, lip_wide: 0.35, duration_ms: 120 },
      { viseme: "ou", jaw_open: 0.3, lip_round: 0.92, lip_wide: 0.0, duration_ms: 120 },
      { viseme: "FF", jaw_open: 0.15, lip_round: 0.05, lip_wide: 0.32, duration_ms: 120 },
    ]);

    // Step through M (PP) -> A (aa)
    controller.step(0.05, true);
    const sA = controller.step(0.06, true);
    expect(sA.viseme).toBe("aa");
    applyLipSyncToModel(root, sA, true, true, 0.05);
    expect(body.morphTargetInfluences![7]).toBeGreaterThan(0.2); // jawOpen
    expect(teeth.morphTargetInfluences![7]).toBeGreaterThan(0.2); // synced teeth jawOpen

    // Step through U/W (ou) and verify pucker engages
    const sU = controller.step(0.14, true);
    expect(sU.viseme).toBe("ou");
    applyLipSyncToModel(root, sU, true, true, 0.05);
    expect(body.morphTargetInfluences![8]).toBeGreaterThan(0.2); // mouthPucker

    // Step through F/V (FF) and verify lower lip tuck engages without jaw hyper-opening
    const sF = controller.step(0.14, true);
    expect(sF.viseme).toBe("FF");
    applyLipSyncToModel(root, sF, true, true, 0.05);
    expect(body.morphTargetInfluences![10]).toBeGreaterThan(0.1); // mouthRollLower
    expect(body.morphTargetInfluences![11]).toBeGreaterThan(0.05); // mouthShrugLower
    expect(body.morphTargetInfluences![7]).toBeLessThanOrEqual(0.68); // jawOpen bounded

    // Interrupted speech -> immediately clears timeline & returns morphs toward 0
    const stopped = controller.step(0.016, false);
    expect(stopped.viseme).toBe("sil");
    expect(stopped.jawOpen).toBe(0);
    applyLipSyncToModel(root, stopped, false, true, 0.25);
    expect(body.morphTargetInfluences![7]).toBeLessThan(0.05);
  });

  it("validates all 15 canonical visemes with bounded jaw/clipping safeguards", () => {
    const all15 = [
      "sil",
      "PP",
      "FF",
      "TH",
      "DD",
      "kk",
      "CH",
      "SS",
      "nn",
      "RR",
      "aa",
      "E",
      "ih",
      "oh",
      "ou",
    ];
    const { root, body, teeth } = buildMockHumanScene();
    for (const v of all15) {
      const recipe = getVisemeRecipe(v);
      if (v === "sil") {
        expect(Object.keys(recipe)).toHaveLength(0);
      } else {
        expect(Object.keys(recipe).length).toBeGreaterThan(0);
      }
      applyLipSyncToModel(
        root,
        { viseme: v, jawOpen: v === "sil" ? 0 : 0.85, lipRound: 0.9, lipWide: 0.7 },
        v !== "sil",
        true,
        0.15
      );
      expect(body.morphTargetInfluences![7]).toBeLessThanOrEqual(0.68);
      expect(teeth.morphTargetInfluences![7]).toBeLessThanOrEqual(0.68);
    }
    // Reset cleanly back to sil
    applyLipSyncToModel(root, { viseme: "sil", jawOpen: 0, lipRound: 0, lipWide: 0 }, false, true, 0.5);
    expect(body.morphTargetInfluences![7]).toBeLessThan(0.02);
  });
});

describe("AvatarAnimations", () => {
  it("selects valid GLB clips for all 9 backend states", () => {
    const glbClips = ["Idle", "Standing", "Yes", "No", "Sitting", "Walking"];
    const states: AssistantState[] = [
      "idle",
      "listening",
      "processing",
      "thinking",
      "speaking",
      "interrupted",
      "executing_action",
      "error",
      "offline",
    ];
    for (const s of states) {
      const clip = pickClipForState(s, glbClips);
      expect(clip).not.toBeNull();
      expect(glbClips).toContain(clip);
    }
  });

  it("drops human arms out of A-pose, plays one-time startup wave, and handles states cleanly", () => {
    resetStartupGreetingFlagForTests();
    const { root } = buildMockHumanScene();
    const anim = new AvatarAnimationController();
    anim.initializeSkeleton(root);

    expect(anim.isStartupGreetingActive).toBe(true);
    expect(anim.currentGesture).toBe("greeting_wave");

    // Step through startup greeting (clamped max dt=0.05s -> 110 frames = 5.5s > 5.0s)
    for (let i = 0; i < 110; i += 1) {
      anim.applyPostureOffsets(root, "idle", i * 0.05, 0.05, 1.0);
    }
    expect(anim.isStartupGreetingActive).toBe(false);

    // Arms must be lowered naturally from A-pose (non-identity quaternion on upperarm01.L)
    const armL = root.getObjectByName("upperarm01.L") as THREE.Bone;
    expect(armL.quaternion.angleTo(new THREE.Quaternion())).toBeGreaterThan(0.35);

    // Re-mounting does NOT replay startup greeting in same session
    const anim2 = new AvatarAnimationController();
    anim2.initializeSkeleton(root);
    expect(anim2.isStartupGreetingActive).toBe(false);

    // Thinking must NEVER lift hands/arms — head tilt only; speaking + interrupted update cleanly
    const neutralArmR = (root.getObjectByName("upperarm01.R") as THREE.Bone).quaternion.clone();
    anim.setThinkingHint(true);
    anim.setConversationContext("Explain machine learning", "");
    anim.syncState({}, "processing", 6.0);
    expect(anim.currentGesture).toBe("thinking_head_tilt");
    for (let i = 0; i < 20; i += 1) {
      anim.applyPostureOffsets(root, "processing", 6.0 + i * 0.05, 0.05, 1.0);
    }
    const thinkingArmR = (root.getObjectByName("upperarm01.R") as THREE.Bone).quaternion;
    expect(thinkingArmR.angleTo(neutralArmR)).toBeLessThan(0.05);

    anim.syncState({}, "speaking", 7.2);
    expect(anim.currentGesture).toBe("explain_one_hand");

    anim.syncState({}, "interrupted", 7.7);
    expect(anim.currentGesture).toBe("none");
  });

  it("handles GLTFLoader-sanitized bone names without dots (e.g. upperarm01L)", () => {
    resetStartupGreetingFlagForTests();
    const { root } = buildMockHumanScene(true);
    const anim = new AvatarAnimationController();
    anim.initializeSkeleton(root);

    expect(anim.isStartupGreetingActive).toBe(true);
    for (let i = 0; i < 110; i += 1) {
      anim.applyPostureOffsets(root, "idle", i * 0.05, 0.05, 1.0);
    }
    const armL = root.getObjectByName("upperarm01L") as THREE.Bone;
    expect(armL.quaternion.angleTo(new THREE.Quaternion())).toBeGreaterThan(0.35);
  });

  it("defers startup wave while initial state is offline and plays once backend reaches idle", () => {
    resetStartupGreetingFlagForTests();
    const { root } = buildMockHumanScene(true);
    const anim = new AvatarAnimationController();
    anim.initializeSkeleton(root, "offline");
    expect(anim.isStartupGreetingActive).toBe(false);

    anim.applyPostureOffsets(root, "offline", 0.5, 0.05, 1.0);
    expect(anim.isStartupGreetingActive).toBe(false);

    anim.syncState({}, "idle");
    expect(anim.isStartupGreetingActive).toBe(true);
    expect(anim.currentGesture).toBe("greeting_wave");
  });

  it("supports synchronized explicit startup greeting trigger when backend/TTS ready", () => {
    resetStartupGreetingFlagForTests();
    const { root } = buildMockHumanScene(true);
    const anim = new AvatarAnimationController();
    anim.initializeSkeleton(root, "idle", false);
    expect(anim.isStartupGreetingActive).toBe(false);

    anim.triggerStartupGreeting();
    expect(anim.isStartupGreetingActive).toBe(true);
    expect(anim.currentGesture).toBe("greeting_wave");

    // Calling again does not replay in the same session
    for (let i = 0; i < 110; i += 1) {
      anim.applyPostureOffsets(root, "idle", i * 0.05, 0.05, 1.0);
    }
    expect(anim.isStartupGreetingActive).toBe(false);
    anim.triggerStartupGreeting();
    expect(anim.isStartupGreetingActive).toBe(false);
  });

  it("classifies context cues, enforces gesture cooldowns, and exercises all 29 Stage C animations cleanly", () => {
    resetStartupGreetingFlagForTests();
    expect(classifyConversationCue("Hello Jarvis")).toBe("greeting");
    expect(classifyConversationCue("Goodbye Jarvis")).toBe("goodbye");
    expect(classifyConversationCue("List tips", "1. Keep clean\n2. Test all")).toBe("counting_list");
    expect(classifyConversationCue("Open Notepad", "Opening Notepad.")).toBe("acknowledgement");
    expect(classifyConversationCue("Why does gradient clipping work?")).toBe("explanation");
    expect(classifyConversationCue("Wow, that is amazing!")).toBe("surprise");

    const planner = new ConversationalGesturePlanner();
    const first = planner.pickSpeakingGesture("explanation", 10.0);
    const secondImmediate = planner.pickSpeakingGesture("explanation", 10.5);
    expect(first.gesture).toBe("explain_one_hand");
    expect(secondImmediate.gesture).toBe("speaking_small_nod");

    expect(pickExpressionForStateAndCue("error", "chat")).toBe("serious");
    expect(pickExpressionForStateAndCue("speaking", "goodbye")).toBe("happy");
    expect(pickExpressionForStateAndCue("speaking", "surprise")).toBe("slightly_surprised");
    expect(pickExpressionForStateAndCue("listening", "chat")).toBe("attentive");

    const { root } = buildMockHumanScene(true);
    const anim = new AvatarAnimationController();
    anim.initializeSkeleton(root, "idle", false);
    for (const g of PREVIEWABLE_ANIMATIONS) {
      anim.previewAnimation(g, 1.5);
      anim.applyPostureOffsets(root, "idle", 1.0, 0.016, 1.0);
    }
    const armR = root.getObjectByName("upperarm01R") as THREE.Bone;
    expect(Number.isFinite(armR.quaternion.x)).toBe(true);
  });

  it("preserves lip-sync mouth ownership over facial expressions while speaking", () => {
    const { root, body } = buildMockHumanScene(true);
    body.morphTargetDictionary!.mouthSmileLeft = body.morphTargetInfluences!.length;
    body.morphTargetInfluences!.push(0.0);
    const expr = new FacialExpressionController();
    expr.update(root, null, "speaking", 1.0, 0.05, {
      expression: "happy",
      expressionsEnabled: true,
      isMouthArticulating: true,
    });
    expect(body.morphTargetInfluences![body.morphTargetDictionary!.mouthSmileLeft]).toBe(0);
  });

  it("restores canonical GLB rest pose across repeated 2D/3D remounts without compounding arm rotations", () => {
    resetStartupGreetingFlagForTests();
    const { root } = buildMockHumanScene(true);

    // Cycle 1: first mount captures clean rest transforms and snaps directly to neutral pose
    const ctrl1 = new AvatarAnimationController();
    ctrl1.initializeSkeleton(root, "idle", false);
    const armL = root.getObjectByName("upperarm01L") as THREE.Bone;
    const armR = root.getObjectByName("upperarm01R") as THREE.Bone;
    const foreL = root.getObjectByName("lowerarm01L") as THREE.Bone;
    const foreR = root.getObjectByName("lowerarm01R") as THREE.Bone;

    const firstUpperL = armL.quaternion.clone();
    const firstUpperR = armR.quaternion.clone();
    const firstLowerL = foreL.quaternion.clone();
    const firstLowerR = foreR.quaternion.clone();

    // Mutate arms heavily via preview gesture + speaking frames before unmounting to 2D
    ctrl1.previewAnimation("greeting_wave", 2.0);
    for (let i = 0; i < 20; i += 1) {
      ctrl1.applyPostureOffsets(root, "idle", i * 0.05, 0.05, 1.0);
    }

    // Simulate 5 repeated 2D <-> 3D transitions sharing the SAME gltf.scene root
    for (let toggle = 0; toggle < 5; toggle += 1) {
      const remountedCtrl = new AvatarAnimationController();
      remountedCtrl.initializeSkeleton(root, "idle", false);

      expect(armL.quaternion.angleTo(firstUpperL)).toBeLessThan(1e-5);
      expect(armR.quaternion.angleTo(firstUpperR)).toBeLessThan(1e-5);
      expect(foreL.quaternion.angleTo(firstLowerL)).toBeLessThan(1e-5);
      expect(foreR.quaternion.angleTo(firstLowerR)).toBeLessThan(1e-5);

      remountedCtrl.previewAnimation("explain_open_palms", 1.5);
      remountedCtrl.applyPostureOffsets(root, "idle", 0.5, 0.05, 1.0);
      remountedCtrl.resetToNeutral("idle");
      expect(remountedCtrl.currentGesture).toBe("none");
    }
  });
});

describe("Avatar3D & AvatarControls", () => {
  it("falls back cleanly to 2D avatar when WebGL is unavailable in headless jsdom", () => {
    render(
      <Avatar3D
        state="speaking"
        visemeBurst={null}
        onSwitchTo2D={() => {}}
      />
    );
    expect(screen.getByTestId("jarvis-avatar")).toBeInTheDocument();
    expect(screen.getByText(/WebGL unavailable/i)).toBeInTheDocument();
  });

  it("renders all camera presets, rotation, reset, fullscreen, and scale controls", () => {
    const onSelectPreset = vi.fn();
    const onResetCamera = vi.fn();
    const onRotate = vi.fn();
    const onScaleChange = vi.fn();
    const onIntensityChange = vi.fn();
    const onToggleFullscreen = vi.fn();

    render(
      <AvatarControls
        state="speaking"
        activeViseme="aa"
        activeGesture="explain_one_hand"
        preset="front"
        scale={0.86}
        animationIntensity={1.0}
        animationSettings={{
          idleEnabled: true,
          gesturesEnabled: true,
          expressionsEnabled: true,
          intensity: 1.0,
          debugHudVisible: true,
        }}
        debugMetrics={{
          state: "speaking",
          activeGesture: "explain_one_hand",
          expression: "explaining",
          viseme: "aa",
          transitionStatus: "blending:explain_one_hand",
          fps: 60,
        }}
        isFullscreen={false}
        showSettings={true}
        onSelectPreset={onSelectPreset}
        onResetCamera={onResetCamera}
        onRotate={onRotate}
        onScaleChange={onScaleChange}
        onIntensityChange={onIntensityChange}
        onAnimationSettingsChange={() => {}}
        onTestGreeting={() => {}}
        onPreviewAnimation={() => {}}
        onToggleFullscreen={onToggleFullscreen}
        onToggleSettings={() => {}}
        onSwitchTo2D={() => {}}
      />
    );

    expect(screen.getAllByText(/viseme: aa/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/explain one hand/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByTestId("avatar-debug-hud")).toHaveTextContent(/FPS: 60/i);
    expect(screen.getByRole("button", { name: "Test Greeting" })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Preview animation" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Left" }));
    expect(onSelectPreset).toHaveBeenCalledWith("left");

    fireEvent.click(screen.getByRole("button", { name: "Right" }));
    expect(onSelectPreset).toHaveBeenCalledWith("right");

    fireEvent.click(screen.getByRole("button", { name: "Rear" }));
    expect(onSelectPreset).toHaveBeenCalledWith("rear");

    fireEvent.click(screen.getByRole("button", { name: "Face" }));
    expect(onSelectPreset).toHaveBeenCalledWith("closeup");

    fireEvent.click(screen.getByRole("button", { name: "Reset" }));
    expect(onResetCamera).toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Rotate right" }));
    expect(onRotate).toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Fullscreen avatar" }));
    expect(onToggleFullscreen).toHaveBeenCalled();
  });

  it("supports clock-synchronized chunk lip-sync and audio-locked 6-stage greeting sequence", () => {
    resetStartupGreetingFlagForTests();
    const { root } = buildMockHumanScene();
    const anim = new AvatarAnimationController();
    anim.initializeSkeleton(root, "idle", false);

    // Waiting on Chunk 0 CUDA synthesis stays in startup_preparing without wasting greeting wave
    anim.triggerStartupGreeting(true, 9.2);
    expect(anim.isStartupGreetingActive).toBe(true);
    expect(anim.currentTransitionStatus).toBe("startup_preparing");

    // Once real audio playback starts (voice.tts_started), enters coordinated 6-stage wave
    anim.notifyStartupAudioStarted(9.2);
    expect(anim.currentTransitionStatus).toBe("startup_greeting");
    expect(anim.currentGesture).toBe("greeting_wave");

    for (let i = 0; i < 60; i += 1) {
      anim.applyPostureOffsets(root, "speaking", i * 0.05, 0.05, 1.0);
    }
    expect(anim.isStartupGreetingActive).toBe(true);

    // When speech finishes (voice.tts_finished), returns cleanly to settled_idle
    anim.notifyStartupAudioFinished();
    expect(anim.isStartupGreetingActive).toBe(false);
    expect(anim.currentTransitionStatus).toBe("settled_idle");

    // Clock-synced chunk viseme controller handles immediate schedule & clean reset
    const lip = new VisemeTimelineController();
    lip.scheduleChunk(
      "speech-1",
      [
        { viseme: "PP", jaw_open: 0, lip_round: 0.04, lip_wide: 0.16, duration_ms: 80, start_ms: 0, end_ms: 80 },
        { viseme: "aa", jaw_open: 0.68, lip_round: 0.12, lip_wide: 0.34, duration_ms: 140, start_ms: 80, end_ms: 220 },
      ],
      220,
      0
    );
    expect(lip.hasQueuedFrames).toBe(true);
    const active = lip.step(0.02, true, "speech-1");
    expect(["PP", "aa", "sil"]).toContain(active.viseme);
    const cleared = lip.step(0.016, false, null);
    expect(cleared.viseme).toBe("sil");
    expect(cleared.jawOpen).toBe(0);
  });
});
