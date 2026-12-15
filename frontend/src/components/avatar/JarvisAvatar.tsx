import { motion } from "framer-motion";
import type { AssistantState } from "../../types/jarvis";

interface JarvisAvatarProps {
  state: AssistantState;
  isGreeting?: boolean;
}

const STATE_CONFIG: Record<
  AssistantState,
  {
    label: string;
    ringColor: string;
    coreColor: string;
    glow: string;
    scale: number[];
    duration: number;
    rotate: number;
  }
> = {
  idle: {
    label: "Standby",
    ringColor: "border-cyan-400/35",
    coreColor: "bg-cyan-400/15 border-cyan-300/50",
    glow: "shadow-[0_0_45px_rgba(34,211,238,0.18)]",
    scale: [1, 1.03, 1],
    duration: 4,
    rotate: 360,
  },
  listening: {
    label: "Listening",
    ringColor: "border-emerald-400/65",
    coreColor: "bg-emerald-400/20 border-emerald-300/80",
    glow: "shadow-[0_0_60px_rgba(52,211,153,0.35)]",
    scale: [1, 1.1, 1],
    duration: 1.4,
    rotate: 360,
  },
  processing: {
    label: "Processing",
    ringColor: "border-sky-400/75",
    coreColor: "bg-sky-400/25 border-sky-300/90",
    glow: "shadow-[0_0_65px_rgba(56,189,248,0.4)]",
    scale: [0.97, 1.06, 0.97],
    duration: 1.0,
    rotate: 720,
  },
  thinking: {
    label: "Thinking",
    ringColor: "border-blue-400/75",
    coreColor: "bg-blue-400/25 border-blue-300/90",
    glow: "shadow-[0_0_65px_rgba(96,165,250,0.4)]",
    scale: [0.98, 1.05, 0.98],
    duration: 1.3,
    rotate: 360,
  },
  speaking: {
    label: "Speaking",
    ringColor: "border-cyan-300/85",
    coreColor: "bg-cyan-400/30 border-cyan-200",
    glow: "shadow-[0_0_75px_rgba(34,211,238,0.48)]",
    scale: [1, 1.14, 0.98, 1.1, 1],
    duration: 1.2,
    rotate: 360,
  },
  interrupted: {
    label: "Interrupted",
    ringColor: "border-amber-400/85",
    coreColor: "bg-amber-400/25 border-amber-300",
    glow: "shadow-[0_0_60px_rgba(251,191,36,0.4)]",
    scale: [1.08, 0.94, 1],
    duration: 0.45,
    rotate: 0,
  },
  executing_action: {
    label: "Executing Action",
    ringColor: "border-indigo-400/80",
    coreColor: "bg-indigo-500/25 border-indigo-300",
    glow: "shadow-[0_0_65px_rgba(129,140,248,0.4)]",
    scale: [1, 1.08, 1],
    duration: 0.9,
    rotate: -360,
  },
  error: {
    label: "Error",
    ringColor: "border-rose-500/80",
    coreColor: "bg-rose-500/20 border-rose-400",
    glow: "shadow-[0_0_55px_rgba(244,63,94,0.35)]",
    scale: [1, 1.04, 1],
    duration: 1.5,
    rotate: 0,
  },
  offline: {
    label: "Offline",
    ringColor: "border-slate-700",
    coreColor: "bg-slate-800/40 border-slate-600",
    glow: "shadow-none",
    scale: [1],
    duration: 1,
    rotate: 0,
  },
};

export function JarvisAvatar({ state, isGreeting = false }: JarvisAvatarProps) {
  const cfg = STATE_CONFIG[state];

  return (
    <div className="flex flex-col items-center justify-center py-4" data-testid="jarvis-avatar">
      <div className="relative flex h-44 w-44 items-center justify-center">
        <motion.div
          animate={cfg.rotate !== 0 ? { rotate: cfg.rotate } : { rotate: 0 }}
          transition={
            cfg.rotate !== 0
              ? { duration: cfg.duration * 3, repeat: Infinity, ease: "linear" }
              : { duration: 0.3 }
          }
          className={`absolute inset-0 rounded-full border border-dashed ${cfg.ringColor}`}
        />

        <motion.div
          animate={{ scale: cfg.scale }}
          transition={
            cfg.scale.length > 1
              ? { duration: cfg.duration, repeat: Infinity, ease: "easeInOut" }
              : { duration: 0.2 }
          }
          className={`flex h-32 w-32 items-center justify-center rounded-full border ${cfg.ringColor} ${cfg.glow}`}
        >
          <div
            className={`flex h-20 w-20 items-center justify-center rounded-full border ${cfg.coreColor}`}
          >
            <div className="h-7 w-7 rounded-full bg-white/70 blur-[1px]" />
          </div>
        </motion.div>
      </div>

      <div className="mt-4 text-center">
        <div
          className="font-mono text-xs font-semibold uppercase tracking-[0.25em] text-cyan-300"
          data-testid="avatar-state-label"
        >
          {cfg.label}
        </div>
        <div className="mt-1 text-[11px] text-slate-400">
          {isGreeting ? "Greeting · Active Intro" : `State: ${state}`}
        </div>
      </div>
    </div>
  );
}
