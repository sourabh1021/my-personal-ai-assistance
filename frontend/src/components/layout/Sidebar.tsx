import {
  Activity,
  Bot,
  Brain,
  CheckSquare,
  Cpu,
  Eye,
  FolderSearch,
  Home,
  Info,
  MessageSquare,
  Settings,
} from "lucide-react";
import type { NavPageId } from "../../types/jarvis";

interface NavItem {
  id: NavPageId;
  label: string;
  icon: typeof Home;
}

const NAV_ITEMS: NavItem[] = [
  { id: "home", label: "Home", icon: Home },
  { id: "conversations", label: "Conversations", icon: MessageSquare },
  { id: "memory", label: "Memory", icon: Brain },
  { id: "automation", label: "Automation", icon: Bot },
  { id: "files", label: "File Manager", icon: FolderSearch },
  { id: "vision", label: "Vision", icon: Eye },
  { id: "productivity", label: "Productivity", icon: CheckSquare },
  { id: "monitor", label: "System Monitor", icon: Activity },
  { id: "settings", label: "Settings", icon: Settings },
  { id: "about", label: "About", icon: Info },
];

interface SidebarProps {
  activePage: NavPageId;
  onSelectPage: (page: NavPageId) => void;
}

export function Sidebar({ activePage, onSelectPage }: SidebarProps) {
  return (
    <aside className="flex w-52 shrink-0 flex-col border-r border-cyan-500/15 bg-[#070d1a] p-3">
      <div className="mb-4 flex items-center gap-2.5 px-2.5 py-2">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-400/35 bg-cyan-500/10 text-cyan-300">
          <Cpu className="h-4 w-4" />
        </div>
        <div>
          <div className="text-xs font-semibold tracking-wider text-slate-100">JARVIS</div>
          <div className="text-[10px] text-cyan-400/80">Core v3.0</div>
        </div>
      </div>

      <nav className="flex flex-1 flex-col gap-1" aria-label="Primary Navigation">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectPage(item.id)}
              className={`flex items-center gap-3 rounded-lg px-3 py-2 text-left text-xs font-medium transition ${
                active
                  ? "border border-cyan-400/30 bg-cyan-500/10 text-cyan-200 shadow-[0_0_15px_rgba(34,211,238,0.12)]"
                  : "border border-transparent text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <Icon className={`h-4 w-4 ${active ? "text-cyan-300" : "text-slate-500"}`} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>
    </aside>
  );
}
