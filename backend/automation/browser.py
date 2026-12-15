"""Platform-aware browser automation using the user's default Windows browser."""

import os
import time
import webbrowser
from dataclasses import dataclass
from urllib.parse import quote_plus, urlparse

from automation.platform_registry import PlatformEntry, PlatformRegistry, SearchSupport
from core.errors import PermissionDeniedError


@dataclass(frozen=True, slots=True)
class BrowserActionResult:
    """Honest outcome of opening or searching inside a platform."""

    opened: bool
    action_kind: str  # 'website_opened' | 'search_url_opened' | 'open_only_prepared' | 'not_found'
    platform_id: str | None
    label: str
    url: str
    query: str = ""
    submitted_automatically: bool = False
    requires_login: bool = False
    message: str = ""


class BrowserAutomation:
    """Opens official platforms, performs URL-template platform searches, and validates URLs."""

    def __init__(
        self,
        *,
        platform_registry: PlatformRegistry | None = None,
        opener=None,
        clipboard_writer=None,
    ) -> None:
        self._registry = platform_registry or PlatformRegistry()
        self._opener = opener
        self._clipboard_writer = clipboard_writer
        self._last_url: str = ""
        self._last_opened_at: float = 0.0

    @property
    def registry(self) -> PlatformRegistry:
        """Return underlying PlatformRegistry."""
        return self._registry

    def list_websites(self, category: str = "") -> list[dict[str, object]]:
        """List registered platforms for UI display."""
        return self._registry.list_platforms(category=category)

    def resolve_target(self, target: str) -> tuple[PlatformEntry | None, str, str]:
        """Resolve a platform name or explicit URL and enforce official domain checks."""
        cleaned = target.strip()
        lowered = cleaned.lower().rstrip(".!?")

        entry = self._registry.resolve(lowered)
        if entry is not None:
            return entry, entry.name, entry.base_url

        candidate = cleaned
        if not candidate.startswith(("http://", "https://")):
            if " " in candidate or "." not in candidate:
                raise PermissionDeniedError(
                    f"Platform '{target}' is not in the approved platform registry."
                )
            candidate = f"https://{candidate}"

        parsed = urlparse(candidate)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise PermissionDeniedError(f"Blocked unsafe or invalid URL: '{target}'.")

        hostname = (parsed.hostname or "").lower()
        if not self._registry.is_domain_allowed(hostname):
            raise PermissionDeniedError(
                f"Domain '{hostname}' is not in the approved platform allowlist."
            )
        return None, hostname, candidate

    def open_website(self, target: str) -> BrowserActionResult:
        """Open a registered platform or allowlisted URL in the default browser."""
        entry, label, url = self.resolve_target(target)
        opened = self._launch_url(url)
        requires_login = entry.requires_login if entry else False
        if not opened:
            return BrowserActionResult(
                opened=False,
                action_kind="website_opened",
                platform_id=entry.id if entry else None,
                label=label,
                url=url,
                requires_login=requires_login,
                message=(
                    f"Attempted to open {label} ({url}), but the browser did not confirm launch."
                ),
            )
        return BrowserActionResult(
            opened=True,
            action_kind="website_opened",
            platform_id=entry.id if entry else None,
            label=label,
            url=url,
            requires_login=requires_login,
            message=f"Opening {label} in your default browser.",
        )

    def search_platform(self, platform_name: str, query: str) -> BrowserActionResult:
        """Search inside the requested platform honestly using its supported mechanism."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise PermissionDeniedError("Search query cannot be empty.")

        entry = self._registry.resolve(platform_name)
        if entry is None:
            return BrowserActionResult(
                opened=False,
                action_kind="not_found",
                platform_id=None,
                label=platform_name,
                url="",
                query=cleaned_query,
                message=(
                    f"I could not recognize the platform '{platform_name}'. "
                    "Please clarify the platform name or ask me to search Google instead."
                ),
            )

        if entry.search_support == SearchSupport.URL_TEMPLATE:
            search_url = entry.build_search_url(cleaned_query) or entry.base_url
            opened = self._launch_url(search_url)
            if not opened:
                return BrowserActionResult(
                    opened=False,
                    action_kind="search_url_opened",
                    platform_id=entry.id,
                    label=entry.name,
                    url=search_url,
                    query=cleaned_query,
                    requires_login=entry.requires_login,
                    message=f"Failed to launch browser for {entry.name} search.",
                )
            login_note = (
                " Please sign in if your browser session is not already logged in."
                if entry.requires_login
                else ""
            )
            return BrowserActionResult(
                opened=True,
                action_kind="search_url_opened",
                platform_id=entry.id,
                label=entry.name,
                url=search_url,
                query=cleaned_query,
                submitted_automatically=True,
                requires_login=entry.requires_login,
                message=f"Searching {entry.name} for '{cleaned_query}'.{login_note}",
            )

        if entry.search_support == SearchSupport.AI_QUERY_URL:
            query_url = entry.build_search_url(cleaned_query) or entry.base_url
            copied = self._copy_to_clipboard(cleaned_query)
            opened = self._launch_url(query_url)
            if not opened:
                return BrowserActionResult(
                    opened=False,
                    action_kind="open_only_prepared",
                    platform_id=entry.id,
                    label=entry.name,
                    url=query_url,
                    query=cleaned_query,
                    requires_login=entry.requires_login,
                    message=f"Failed to open {entry.name}.",
                )
            clip_note = " Your query is also copied to the clipboard." if copied else ""
            return BrowserActionResult(
                opened=True,
                action_kind="open_only_prepared",
                platform_id=entry.id,
                label=entry.name,
                url=query_url,
                query=cleaned_query,
                submitted_automatically=False,
                requires_login=entry.requires_login,
                message=(
                    f"Opened {entry.name} with your query in the URL ({query_url}). "
                    f"{entry.name} may require you to be signed in and press Send to submit."
                    f"{clip_note}"
                ),
            )

        # SearchSupport.OPEN_ONLY (e.g., Gemini, DeepSeek, Grok, Notion)
        copied = self._copy_to_clipboard(cleaned_query)
        opened = self._launch_url(entry.base_url)
        if not opened:
            return BrowserActionResult(
                opened=False,
                action_kind="open_only_prepared",
                platform_id=entry.id,
                label=entry.name,
                url=entry.base_url,
                query=cleaned_query,
                requires_login=entry.requires_login,
                message=f"Failed to open {entry.name}.",
            )
        clip_note = (
            " I copied your prompt to the clipboard so you can paste and submit it."
            if copied
            else ""
        )
        return BrowserActionResult(
            opened=True,
            action_kind="open_only_prepared",
            platform_id=entry.id,
            label=entry.name,
            url=entry.base_url,
            query=cleaned_query,
            submitted_automatically=False,
            requires_login=entry.requires_login,
            message=(
                f"Opened {entry.name} ({entry.base_url}). {entry.name} does not support direct "
                f"URL query submission without authenticated browser interaction, so the query "
                f"was not auto-submitted.{clip_note}"
            ),
        )

    def google_search(self, query: str) -> BrowserActionResult:
        """Open a Google search for the query in the system default browser."""
        cleaned = query.strip()
        if not cleaned:
            raise PermissionDeniedError("Search query cannot be empty.")
        url = f"https://www.google.com/search?q={quote_plus(cleaned)}"
        opened = self._launch_url(url)
        if not opened:
            return BrowserActionResult(
                opened=False,
                action_kind="search_url_opened",
                platform_id="google",
                label="Google Search",
                url=url,
                query=cleaned,
                message=f"Failed to launch browser for Google search '{cleaned}'.",
            )
        return BrowserActionResult(
            opened=True,
            action_kind="search_url_opened",
            platform_id="google",
            label="Google Search",
            url=url,
            query=cleaned,
            submitted_automatically=True,
            message=f"Searching Google for '{cleaned}'.",
        )

    def _copy_to_clipboard(self, text: str) -> bool:
        if self._clipboard_writer is not None:
            try:
                self._clipboard_writer(text)
                return True
            except Exception:  # noqa: BLE001
                return False
        try:
            import pyperclip

            pyperclip.copy(text)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _launch_url(self, url: str) -> bool:
        now = time.monotonic()
        if url == self._last_url and (now - self._last_opened_at) < 1.5:
            return True
        self._last_url = url
        self._last_opened_at = now

        if self._opener is not None:
            return bool(self._opener(url))

        if webbrowser.open(url, new=0):
            return True
        if os.name == "nt":
            os.startfile(url)  # noqa: S606
            return True
        return False
