"""Centralized, extensible registry of web platforms, AI tools, and search URL templates."""

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from urllib.parse import quote_plus, urlparse


class PlatformCategory(StrEnum):
    """Supported platform categories."""

    AI = "ai"
    DEVELOPMENT = "development"
    SOCIAL = "social"
    PRODUCTIVITY = "productivity"
    ENTERTAINMENT = "entertainment_shopping"
    CUSTOM = "custom"


class SearchSupport(StrEnum):
    """How a platform handles automated search/query navigation."""

    URL_TEMPLATE = "url_template"
    AI_QUERY_URL = "ai_query_url"
    OPEN_ONLY = "open_only"


@dataclass(frozen=True, slots=True)
class PlatformEntry:
    """Single platform specification in the Universal Platform Registry."""

    id: str
    name: str
    category: PlatformCategory
    base_url: str
    search_url_template: str | None
    search_support: SearchSupport
    requires_login: bool
    aliases: tuple[str, ...]
    allowed_domains: tuple[str, ...]
    custom: bool = False

    def build_search_url(self, query: str) -> str | None:
        """Render a platform-specific search URL when supported."""
        if not self.search_url_template:
            return None
        return self.search_url_template.format(query=quote_plus(query.strip()))

    def to_dict(self) -> dict[str, object]:
        """Serialize for API & frontend display."""
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category.value,
            "base_url": self.base_url,
            "search_url_template": self.search_url_template,
            "search_support": self.search_support.value,
            "requires_login": self.requires_login,
            "aliases": list(self.aliases),
            "custom": self.custom,
        }


def _host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def _p(
    pid: str,
    name: str,
    category: PlatformCategory,
    base_url: str,
    aliases: tuple[str, ...],
    *,
    search_url: str | None = None,
    support: SearchSupport = SearchSupport.OPEN_ONLY,
    requires_login: bool = False,
    extra_domains: tuple[str, ...] = (),
) -> PlatformEntry:
    base_host = _host(base_url)
    domains = tuple(dict.fromkeys([base_host, base_host.removeprefix("www."), *extra_domains]))
    return PlatformEntry(
        id=pid,
        name=name,
        category=category,
        base_url=base_url,
        search_url_template=search_url,
        search_support=support,
        requires_login=requires_login,
        aliases=tuple(dict.fromkeys([pid.lower(), name.lower(), *(a.lower() for a in aliases)])),
        allowed_domains=domains,
        custom=False,
    )


DEFAULT_PLATFORMS: tuple[PlatformEntry, ...] = (
    # --- AI Platforms ---
    _p(
        "chatgpt",
        "ChatGPT",
        PlatformCategory.AI,
        "https://chatgpt.com",
        ("chatgpt", "chat gpt", "open ai", "openai"),
        search_url="https://chatgpt.com/?q={query}",
        support=SearchSupport.AI_QUERY_URL,
        requires_login=True,
        extra_domains=("chat.openai.com",),
    ),
    _p(
        "gemini",
        "Google Gemini",
        PlatformCategory.AI,
        "https://gemini.google.com/app",
        ("gemini", "google gemini", "bard"),
        support=SearchSupport.OPEN_ONLY,
        requires_login=True,
        extra_domains=("gemini.google.com",),
    ),
    _p(
        "claude",
        "Claude",
        PlatformCategory.AI,
        "https://claude.ai",
        ("claude", "claude ai", "anthropic claude"),
        search_url="https://claude.ai/new?q={query}",
        support=SearchSupport.AI_QUERY_URL,
        requires_login=True,
    ),
    _p(
        "perplexity",
        "Perplexity",
        PlatformCategory.AI,
        "https://www.perplexity.ai",
        ("perplexity", "perplexity ai"),
        search_url="https://www.perplexity.ai/search?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "copilot",
        "Microsoft Copilot",
        PlatformCategory.AI,
        "https://copilot.microsoft.com",
        ("copilot", "microsoft copilot", "bing chat"),
        search_url="https://copilot.microsoft.com/?q={query}",
        support=SearchSupport.AI_QUERY_URL,
    ),
    _p(
        "deepseek",
        "DeepSeek",
        PlatformCategory.AI,
        "https://chat.deepseek.com",
        ("deepseek", "deep seek"),
        requires_login=True,
    ),
    _p("grok", "Grok", PlatformCategory.AI, "https://grok.com", ("grok", "xai grok")),
    _p(
        "mistral",
        "Mistral AI",
        PlatformCategory.AI,
        "https://chat.mistral.ai",
        ("mistral", "mistral ai", "le chat"),
        requires_login=True,
    ),
    _p(
        "huggingface",
        "Hugging Face",
        PlatformCategory.AI,
        "https://huggingface.co",
        ("hugging face", "huggingface", "hf"),
        search_url="https://huggingface.co/models?search={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "characterai",
        "Character.AI",
        PlatformCategory.AI,
        "https://character.ai",
        ("character ai", "character.ai"),
    ),
    _p("poe", "Poe", PlatformCategory.AI, "https://poe.com", ("poe", "poe ai")),
    _p(
        "notebooklm",
        "NotebookLM",
        PlatformCategory.AI,
        "https://notebooklm.google.com",
        ("notebooklm", "notebook lm"),
        requires_login=True,
    ),
    _p(
        "lovable", "Lovable", PlatformCategory.AI, "https://lovable.dev", ("lovable", "lovable.dev")
    ),
    _p("replit", "Replit", PlatformCategory.AI, "https://replit.com", ("replit",)),
    _p("cursor", "Cursor", PlatformCategory.AI, "https://www.cursor.com", ("cursor", "cursor ai")),
    _p("bolt", "Bolt.new", PlatformCategory.AI, "https://bolt.new", ("bolt", "bolt.new")),
    _p("v0", "v0", PlatformCategory.AI, "https://v0.dev", ("v0", "v0.dev", "vercel v0")),
    # --- Development Platforms ---
    _p(
        "github",
        "GitHub",
        PlatformCategory.DEVELOPMENT,
        "https://github.com",
        ("github", "git hub"),
        search_url="https://github.com/search?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "gitlab",
        "GitLab",
        PlatformCategory.DEVELOPMENT,
        "https://gitlab.com",
        ("gitlab", "git lab"),
        search_url="https://gitlab.com/search?search={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "stackoverflow",
        "Stack Overflow",
        PlatformCategory.DEVELOPMENT,
        "https://stackoverflow.com",
        ("stack overflow", "stackoverflow"),
        search_url="https://stackoverflow.com/search?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "codepen",
        "CodePen",
        PlatformCategory.DEVELOPMENT,
        "https://codepen.io",
        ("codepen", "code pen"),
        search_url="https://codepen.io/search/pens?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p("vercel", "Vercel", PlatformCategory.DEVELOPMENT, "https://vercel.com", ("vercel",)),
    _p(
        "netlify",
        "Netlify",
        PlatformCategory.DEVELOPMENT,
        "https://app.netlify.com",
        ("netlify",),
        extra_domains=("netlify.com",),
    ),
    _p(
        "render",
        "Render",
        PlatformCategory.DEVELOPMENT,
        "https://dashboard.render.com",
        ("render",),
        extra_domains=("render.com",),
    ),
    _p(
        "firebase",
        "Firebase",
        PlatformCategory.DEVELOPMENT,
        "https://console.firebase.google.com",
        ("firebase", "firebase console"),
        extra_domains=("firebase.google.com",),
    ),
    _p("supabase", "Supabase", PlatformCategory.DEVELOPMENT, "https://supabase.com", ("supabase",)),
    _p(
        "npm",
        "npm",
        PlatformCategory.DEVELOPMENT,
        "https://www.npmjs.com",
        ("npm", "npmjs"),
        search_url="https://www.npmjs.com/search?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "dockerhub",
        "Docker Hub",
        PlatformCategory.DEVELOPMENT,
        "https://hub.docker.com",
        ("docker hub", "dockerhub"),
        search_url="https://hub.docker.com/search?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    # --- Social & Communication ---
    _p(
        "youtube",
        "YouTube",
        PlatformCategory.SOCIAL,
        "https://www.youtube.com",
        ("youtube", "you tube", "yt"),
        search_url="https://www.youtube.com/results?search_query={query}",
        support=SearchSupport.URL_TEMPLATE,
        extra_domains=("youtu.be", "m.youtube.com"),
    ),
    _p(
        "instagram",
        "Instagram",
        PlatformCategory.SOCIAL,
        "https://www.instagram.com",
        ("instagram", "insta"),
        requires_login=True,
    ),
    _p(
        "facebook",
        "Facebook",
        PlatformCategory.SOCIAL,
        "https://www.facebook.com",
        ("facebook", "fb"),
        search_url="https://www.facebook.com/search/top?q={query}",
        support=SearchSupport.URL_TEMPLATE,
        requires_login=True,
    ),
    _p(
        "whatsapp",
        "WhatsApp Web",
        PlatformCategory.SOCIAL,
        "https://web.whatsapp.com",
        ("whatsapp", "whatsapp web", "whats app"),
        requires_login=True,
    ),
    _p(
        "telegram",
        "Telegram Web",
        PlatformCategory.SOCIAL,
        "https://web.telegram.org",
        ("telegram", "telegram web"),
        requires_login=True,
    ),
    _p(
        "discord",
        "Discord",
        PlatformCategory.SOCIAL,
        "https://discord.com/app",
        ("discord", "discord web"),
        requires_login=True,
    ),
    _p(
        "reddit",
        "Reddit",
        PlatformCategory.SOCIAL,
        "https://www.reddit.com",
        ("reddit",),
        search_url="https://www.reddit.com/search/?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "x",
        "X",
        PlatformCategory.SOCIAL,
        "https://x.com",
        ("x", "twitter", "x.com"),
        search_url="https://x.com/search?q={query}",
        support=SearchSupport.URL_TEMPLATE,
        extra_domains=("twitter.com",),
    ),
    _p(
        "linkedin",
        "LinkedIn",
        PlatformCategory.SOCIAL,
        "https://www.linkedin.com",
        ("linkedin", "linked in"),
        search_url="https://www.linkedin.com/search/results/all/?keywords={query}",
        support=SearchSupport.URL_TEMPLATE,
        requires_login=True,
    ),
    _p(
        "pinterest",
        "Pinterest",
        PlatformCategory.SOCIAL,
        "https://www.pinterest.com",
        ("pinterest",),
        search_url="https://www.pinterest.com/search/pins/?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "snapchat",
        "Snapchat",
        PlatformCategory.SOCIAL,
        "https://web.snapchat.com",
        ("snapchat", "snapchat web"),
        requires_login=True,
    ),
    # --- Productivity & Education ---
    _p(
        "google",
        "Google",
        PlatformCategory.PRODUCTIVITY,
        "https://www.google.com",
        ("google", "google search"),
        search_url="https://www.google.com/search?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "google_drive",
        "Google Drive",
        PlatformCategory.PRODUCTIVITY,
        "https://drive.google.com",
        ("google drive", "drive"),
        search_url="https://drive.google.com/drive/search?q={query}",
        support=SearchSupport.URL_TEMPLATE,
        requires_login=True,
    ),
    _p(
        "google_docs",
        "Google Docs",
        PlatformCategory.PRODUCTIVITY,
        "https://docs.google.com",
        ("google docs", "docs"),
        requires_login=True,
    ),
    _p(
        "google_sheets",
        "Google Sheets",
        PlatformCategory.PRODUCTIVITY,
        "https://docs.google.com/spreadsheets",
        ("google sheets", "sheets"),
        requires_login=True,
        extra_domains=("sheets.google.com",),
    ),
    _p(
        "google_slides",
        "Google Slides",
        PlatformCategory.PRODUCTIVITY,
        "https://docs.google.com/presentation",
        ("google slides", "slides"),
        requires_login=True,
        extra_domains=("slides.google.com",),
    ),
    _p(
        "gmail",
        "Gmail",
        PlatformCategory.PRODUCTIVITY,
        "https://mail.google.com",
        ("gmail", "google mail"),
        search_url="https://mail.google.com/mail/u/0/#search/{query}",
        support=SearchSupport.URL_TEMPLATE,
        requires_login=True,
    ),
    _p(
        "notion",
        "Notion",
        PlatformCategory.PRODUCTIVITY,
        "https://www.notion.so",
        ("notion",),
        requires_login=True,
    ),
    _p(
        "trello",
        "Trello",
        PlatformCategory.PRODUCTIVITY,
        "https://trello.com",
        ("trello",),
        requires_login=True,
    ),
    _p(
        "canva",
        "Canva",
        PlatformCategory.PRODUCTIVITY,
        "https://www.canva.com",
        ("canva",),
        search_url="https://www.canva.com/templates/?query={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "figma",
        "Figma",
        PlatformCategory.PRODUCTIVITY,
        "https://www.figma.com",
        ("figma",),
        requires_login=True,
    ),
    _p(
        "microsoft_365",
        "Microsoft 365",
        PlatformCategory.PRODUCTIVITY,
        "https://www.microsoft365.com",
        ("microsoft 365", "office 365", "office"),
        requires_login=True,
    ),
    _p(
        "coursera",
        "Coursera",
        PlatformCategory.PRODUCTIVITY,
        "https://www.coursera.org",
        ("coursera",),
        search_url="https://www.coursera.org/search?query={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "udemy",
        "Udemy",
        PlatformCategory.PRODUCTIVITY,
        "https://www.udemy.com",
        ("udemy",),
        search_url="https://www.udemy.com/courses/search/?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "google_classroom",
        "Google Classroom",
        PlatformCategory.PRODUCTIVITY,
        "https://classroom.google.com",
        ("google classroom", "classroom"),
        requires_login=True,
    ),
    _p(
        "wikipedia",
        "Wikipedia",
        PlatformCategory.PRODUCTIVITY,
        "https://www.wikipedia.org",
        ("wikipedia", "wiki"),
        search_url="https://en.wikipedia.org/wiki/Special:Search?search={query}",
        support=SearchSupport.URL_TEMPLATE,
        extra_domains=("en.wikipedia.org",),
    ),
    # --- Entertainment & Shopping ---
    _p(
        "spotify",
        "Spotify",
        PlatformCategory.ENTERTAINMENT,
        "https://open.spotify.com",
        ("spotify", "spotify web"),
        search_url="https://open.spotify.com/search/{query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "netflix",
        "Netflix",
        PlatformCategory.ENTERTAINMENT,
        "https://www.netflix.com",
        ("netflix",),
        search_url="https://www.netflix.com/search?q={query}",
        support=SearchSupport.URL_TEMPLATE,
        requires_login=True,
    ),
    _p(
        "amazon",
        "Amazon",
        PlatformCategory.ENTERTAINMENT,
        "https://www.amazon.com",
        ("amazon", "amazon.in", "amazon india"),
        search_url="https://www.amazon.com/s?k={query}",
        support=SearchSupport.URL_TEMPLATE,
        extra_domains=("amazon.in", "www.amazon.in"),
    ),
    _p(
        "flipkart",
        "Flipkart",
        PlatformCategory.ENTERTAINMENT,
        "https://www.flipkart.com",
        ("flipkart",),
        search_url="https://www.flipkart.com/search?q={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "steam",
        "Steam",
        PlatformCategory.ENTERTAINMENT,
        "https://store.steampowered.com",
        ("steam", "steam store"),
        search_url="https://store.steampowered.com/search/?term={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
    _p(
        "twitch",
        "Twitch",
        PlatformCategory.ENTERTAINMENT,
        "https://www.twitch.tv",
        ("twitch",),
        search_url="https://www.twitch.tv/search?term={query}",
        support=SearchSupport.URL_TEMPLATE,
    ),
)


class PlatformRegistry:
    """Extensible registry resolving natural-language platform references and search URLs."""

    def __init__(self, custom_file: Path | None = None) -> None:
        self._custom_file = custom_file
        self._entries: dict[str, PlatformEntry] = {}
        self._alias_index: dict[str, str] = {}
        self._allowed_domains: set[str] = {"docs.python.org", "python.org"}

        for entry in DEFAULT_PLATFORMS:
            self._register_entry(entry)
        if self._custom_file and self._custom_file.exists():
            self._load_custom_entries()

    def _register_entry(self, entry: PlatformEntry) -> None:
        self._entries[entry.id] = entry
        for alias in entry.aliases:
            self._alias_index[alias] = entry.id
        for dom in entry.allowed_domains:
            self._allowed_domains.add(dom.lower())

    def _load_custom_entries(self) -> None:
        if not self._custom_file:
            return
        try:
            raw = json.loads(self._custom_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return
        for item in raw if isinstance(raw, list) else []:
            try:
                base_url = str(item["base_url"])
                host = _host(base_url)
                aliases = tuple(
                    dict.fromkeys(
                        [item["name"].lower(), *(a.lower() for a in item.get("aliases", []))]
                    )
                )
                entry = PlatformEntry(
                    id=str(item["id"]),
                    name=str(item["name"]),
                    category=PlatformCategory(item.get("category", "custom")),
                    base_url=base_url,
                    search_url_template=item.get("search_url_template") or None,
                    search_support=(
                        SearchSupport.URL_TEMPLATE
                        if item.get("search_url_template")
                        else SearchSupport.OPEN_ONLY
                    ),
                    requires_login=bool(item.get("requires_login", False)),
                    aliases=aliases,
                    allowed_domains=(host, host.removeprefix("www.")),
                    custom=True,
                )
                self._register_entry(entry)
            except Exception:  # noqa: BLE001
                continue

    def add_custom_platform(
        self,
        *,
        name: str,
        base_url: str,
        category: PlatformCategory = PlatformCategory.CUSTOM,
        search_url_template: str | None = None,
        aliases: list[str] | None = None,
    ) -> PlatformEntry:
        """Validate and persist a custom platform into the configurable registry."""
        parsed = urlparse(base_url.strip())
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("Custom platform URL must be a valid https:// URL.")
        pid = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
        if not pid:
            raise ValueError("Invalid platform name.")
        host = (parsed.hostname or "").lower()
        alias_tuple = tuple(
            dict.fromkeys(
                [
                    pid,
                    name.strip().lower(),
                    *(a.strip().lower() for a in (aliases or []) if a.strip()),
                ]
            )
        )
        entry = PlatformEntry(
            id=pid,
            name=name.strip(),
            category=category,
            base_url=base_url.strip(),
            search_url_template=search_url_template.strip() if search_url_template else None,
            search_support=(
                SearchSupport.URL_TEMPLATE if search_url_template else SearchSupport.OPEN_ONLY
            ),
            requires_login=False,
            aliases=alias_tuple,
            allowed_domains=(host, host.removeprefix("www.")),
            custom=True,
        )
        self._register_entry(entry)
        self._save_custom_entries()
        return entry

    def _save_custom_entries(self) -> None:
        if not self._custom_file:
            return
        self._custom_file.parent.mkdir(parents=True, exist_ok=True)
        custom_list = [e.to_dict() for e in self._entries.values() if e.custom]
        self._custom_file.write_text(json.dumps(custom_list, indent=2), encoding="utf-8")

    def list_platforms(self, category: str = "") -> list[dict[str, object]]:
        """Return registered platforms, optionally filtered by category."""
        items = list(self._entries.values())
        if category:
            items = [e for e in items if e.category.value == category]
        return [e.to_dict() for e in items]

    def get(self, platform_id: str) -> PlatformEntry | None:
        """Fetch platform by exact ID."""
        return self._entries.get(platform_id)

    def resolve(self, raw_name: str) -> PlatformEntry | None:
        """Resolve conversational platform names like 'my Google Drive' or 'Claude'."""
        cleaned = re.sub(r"\s+", " ", raw_name.strip().lower().rstrip(".!?"))
        for prefix in ("my ", "the ", "website ", "platform ", "site "):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip()

        if cleaned in self._alias_index:
            return self._entries[self._alias_index[cleaned]]

        # Hostname match (e.g. "chatgpt.com" or "https://github.com")
        host_guess = cleaned.removeprefix("https://").removeprefix("http://").split("/")[0]
        host_guess = host_guess.removeprefix("www.")
        for entry in self._entries.values():
            if any(d.removeprefix("www.") == host_guess for d in entry.allowed_domains):
                return entry

        # Partial/suffix alias match when unambiguous
        for alias, pid in self._alias_index.items():
            if len(alias) >= 4 and cleaned == alias.replace(".", " "):
                return self._entries[pid]

        return None

    def is_domain_allowed(self, hostname: str) -> bool:
        """Check if a hostname belongs to any registered trusted platform."""
        host = hostname.lower()
        return host in self._allowed_domains or any(
            host.endswith(f".{d}") for d in self._allowed_domains
        )
