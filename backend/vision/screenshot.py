"""Safe Windows desktop, active-window, and region screenshot capture & retention."""

from __future__ import annotations

import io
import json
import logging
import re
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from core.errors import JarvisError

logger = logging.getLogger("jarvis.vision.screenshot")

SCREENSHOT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


class VisionCaptureError(JarvisError):
    """Raised when screen capture or image retention fails."""


@dataclass(frozen=True, slots=True)
class ScreenRegion:
    """Validated pixel region for partial screen capture."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class MonitorBounds:
    """Desktop monitor geometry without exposing OS user paths."""

    index: int
    left: int
    top: int
    width: int
    height: int
    is_virtual: bool = False


@dataclass(slots=True)
class ScreenshotRecord:
    """Stored screenshot metadata (never exposes host filesystem paths to UI)."""

    id: str
    filename: str
    mode: str  # 'full' | 'window' | 'region'
    window_title: str
    region: dict[str, int] | None
    width: int
    height: int
    size_bytes: int
    created_at: str
    analyzed: bool = False
    last_question: str = ""
    last_answer: str = ""
    model_used: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize public metadata without exposing host directory paths."""
        return {
            "id": self.id,
            "mode": self.mode,
            "window_title": self.window_title,
            "region": self.region,
            "width": self.width,
            "height": self.height,
            "size_bytes": self.size_bytes,
            "created_at": self.created_at,
            "analyzed": self.analyzed,
            "last_question": self.last_question,
            "last_answer": self.last_answer,
            "model_used": self.model_used,
            "image_url": f"/api/vision/screenshots/{self.id}/image",
        }


def _default_grab_rect(left: int, top: int, width: int, height: int) -> Image.Image:
    import mss

    with mss.mss() as sct:
        mon = {"left": left, "top": top, "width": width, "height": height}
        shot = sct.grab(mon)
        return Image.frombytes("RGB", shot.size, shot.rgb)


def _default_monitors() -> list[MonitorBounds]:
    import mss

    with mss.mss() as sct:
        results: list[MonitorBounds] = []
        for idx, m in enumerate(sct.monitors):
            results.append(
                MonitorBounds(
                    index=idx,
                    left=int(m["left"]),
                    top=int(m["top"]),
                    width=int(m["width"]),
                    height=int(m["height"]),
                    is_virtual=(idx == 0),
                )
            )
        return results


def _default_active_window() -> tuple[str, tuple[int, int, int, int]] | None:
    try:
        import pygetwindow as gw

        win = gw.getActiveWindow()
        if win is None:
            return None
        title = str(getattr(win, "title", "") or "Active Window").strip() or "Active Window"
        left = int(getattr(win, "left", 0))
        top = int(getattr(win, "top", 0))
        width = int(getattr(win, "width", 0))
        height = int(getattr(win, "height", 0))
        if width < 32 or height < 32:
            return None
        return title, (left, top, width, height)
    except Exception:  # noqa: BLE001
        return None


class ScreenshotService:
    """Manages full, active-window, and region captures plus compression and retention."""

    def __init__(
        self,
        captures_dir: Path,
        *,
        max_history: int = 40,
        grabber: Callable[[int, int, int, int], Image.Image] | None = None,
        monitors_fn: Callable[[], list[MonitorBounds]] | None = None,
        active_window_fn: Callable[[], tuple[str, tuple[int, int, int, int]] | None] | None = None,
    ) -> None:
        self._root = captures_dir.resolve() / "screenshots"
        self._root.mkdir(parents=True, exist_ok=True)
        self._index_path = self._root / "index.json"
        self._max_history = max(5, max_history)
        self._grabber = grabber or _default_grab_rect
        self._monitors_fn = monitors_fn or _default_monitors
        self._active_window_fn = active_window_fn or _default_active_window
        self._lock = threading.Lock()
        self._records: list[ScreenshotRecord] = self._load_index()

    def _safe_file_path(self, filename: str) -> Path:
        candidate = (self._root / filename).resolve()
        if candidate.parent != self._root:
            raise VisionCaptureError("Invalid screenshot path traversal attempt.")
        return candidate

    def _load_index(self) -> list[ScreenshotRecord]:
        if not self._index_path.exists():
            return []
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
            records: list[ScreenshotRecord] = []
            for item in raw:
                if not isinstance(item, dict):
                    continue
                sid = str(item.get("id", ""))
                fname = str(item.get("filename", ""))
                if not SCREENSHOT_ID_RE.match(sid) or not fname:
                    continue
                if not self._safe_file_path(fname).exists():
                    continue
                records.append(ScreenshotRecord(**item))
            return records
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to read screenshot index; starting fresh: %s", exc)
            return []

    def _save_index(self) -> None:
        payload = [asdict(rec) for rec in self._records]
        self._index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_monitors(self) -> list[dict[str, Any]]:
        """Return safe desktop & individual monitor geometry."""
        try:
            mons = self._monitors_fn()
        except Exception as exc:  # noqa: BLE001
            raise VisionCaptureError(f"Failed to query displays: {exc}") from exc
        return [asdict(m) for m in mons]

    @staticmethod
    def _clamp_box(
        box: tuple[int, int, int, int],
        bounds: MonitorBounds,
    ) -> tuple[int, int, int, int]:
        x, y, w, h = box
        x0 = max(bounds.left, x)
        y0 = max(bounds.top, y)
        x1 = min(bounds.left + bounds.width, x + w)
        y1 = min(bounds.top + bounds.height, y + h)
        cw = max(1, x1 - x0)
        ch = max(1, y1 - y0)
        return x0, y0, cw, ch

    def capture(
        self,
        *,
        mode: str = "full",
        region: ScreenRegion | None = None,
    ) -> ScreenshotRecord:
        """Capture full screen, active window, or validated region and persist PNG cleanly."""
        norm_mode = mode.strip().lower()
        if norm_mode not in {"full", "window", "region"}:
            raise VisionCaptureError(f"Unsupported screenshot mode '{mode}'.")

        try:
            mons = self._monitors_fn()
        except Exception as exc:  # noqa: BLE001
            raise VisionCaptureError(f"Unable to read display bounds: {exc}") from exc
        if not mons:
            raise VisionCaptureError("No active display monitor detected.")

        virtual = mons[0]
        primary = mons[1] if len(mons) > 1 else mons[0]
        window_title = "Desktop"
        used_region: dict[str, int] | None = None

        if norm_mode == "full":
            left, top, width, height = primary.left, primary.top, primary.width, primary.height
        elif norm_mode == "window":
            win_info = self._active_window_fn()
            if win_info is None:
                raise VisionCaptureError(
                    "No active visible window found to capture; try full desktop capture."
                )
            window_title, raw_box = win_info
            left, top, width, height = self._clamp_box(raw_box, virtual)
            if width < 32 or height < 32:
                raise VisionCaptureError("Active window area is too small or minimized.")
            used_region = {"x": left, "y": top, "width": width, "height": height}
        else:
            if region is None:
                raise VisionCaptureError("Region coordinates (x, y, width, height) are required.")
            if region.width < 32 or region.height < 32:
                raise VisionCaptureError("Selected region must be at least 32x32 pixels.")
            window_title = "Selected Region"
            left, top, width, height = self._clamp_box(
                (region.x, region.y, region.width, region.height),
                virtual,
            )
            used_region = {"x": left, "y": top, "width": width, "height": height}

        try:
            img = self._grabber(left, top, width, height)
        except Exception as exc:  # noqa: BLE001
            raise VisionCaptureError(f"Screen capture failed: {exc}") from exc

        if img.mode != "RGB":
            img = img.convert("RGB")

        sid = f"shot-{uuid.uuid4().hex[:12]}"
        filename = f"{sid}.png"
        out_path = self._safe_file_path(filename)
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        png_bytes = buf.getvalue()
        out_path.write_bytes(png_bytes)

        rec = ScreenshotRecord(
            id=sid,
            filename=filename,
            mode=norm_mode,
            window_title=window_title,
            region=used_region,
            width=img.width,
            height=img.height,
            size_bytes=len(png_bytes),
            created_at=datetime.now(UTC).isoformat(),
        )

        with self._lock:
            self._records.insert(0, rec)
            while len(self._records) > self._max_history:
                evicted = self._records.pop()
                with_path = self._safe_file_path(evicted.filename)
                if with_path.exists():
                    with_path.unlink(missing_ok=True)
            self._save_index()

        return rec

    def list_screenshots(self) -> list[dict[str, Any]]:
        """Return retained screenshots newest-first (public metadata only)."""
        with self._lock:
            return [r.to_public_dict() for r in self._records]

    def get_record(self, screenshot_id: str) -> ScreenshotRecord:
        """Retrieve a validated screenshot record or raise VisionCaptureError."""
        if not SCREENSHOT_ID_RE.match(screenshot_id):
            raise VisionCaptureError("Invalid screenshot identifier.")
        with self._lock:
            for r in self._records:
                if r.id == screenshot_id:
                    return r
        raise VisionCaptureError(f"Screenshot '{screenshot_id}' not found.")

    def get_image_bytes(self, screenshot_id: str) -> bytes:
        """Return raw PNG bytes for a retained screenshot."""
        rec = self.get_record(screenshot_id)
        path = self._safe_file_path(rec.filename)
        if not path.exists():
            raise VisionCaptureError(f"Screenshot file for '{screenshot_id}' is missing.")
        return path.read_bytes()

    def prepare_for_vision(
        self,
        screenshot_id: str,
        *,
        max_edge: int = 1280,
        jpeg_quality: int = 85,
    ) -> tuple[bytes, dict[str, int]]:
        """Resize & compress screenshot before cloud vision inference."""
        raw = self.get_image_bytes(screenshot_id)
        return compress_image_for_vision(raw, max_edge=max_edge, jpeg_quality=jpeg_quality)

    def update_analysis(
        self,
        screenshot_id: str,
        *,
        question: str,
        answer: str,
        model_used: str,
    ) -> dict[str, Any]:
        """Store Q&A metadata on an analyzed screenshot record."""
        with self._lock:
            for rec in self._records:
                if rec.id == screenshot_id:
                    rec.analyzed = True
                    rec.last_question = question
                    rec.last_answer = answer
                    rec.model_used = model_used
                    self._save_index()
                    return rec.to_public_dict()
        raise VisionCaptureError(f"Screenshot '{screenshot_id}' not found.")

    def delete_screenshot(self, screenshot_id: str) -> bool:
        """Delete one retained screenshot and its index entry."""
        if not SCREENSHOT_ID_RE.match(screenshot_id):
            raise VisionCaptureError("Invalid screenshot identifier.")
        with self._lock:
            for idx, rec in enumerate(self._records):
                if rec.id == screenshot_id:
                    self._records.pop(idx)
                    self._safe_file_path(rec.filename).unlink(missing_ok=True)
                    self._save_index()
                    return True
        return False

    def clear_history(self) -> int:
        """Delete all retained screenshots."""
        with self._lock:
            count = len(self._records)
            for rec in self._records:
                self._safe_file_path(rec.filename).unlink(missing_ok=True)
            self._records.clear()
            self._save_index()
            return count


def compress_image_for_vision(
    raw_bytes: bytes,
    *,
    max_edge: int = 1280,
    jpeg_quality: int = 85,
) -> tuple[bytes, dict[str, int]]:
    """Resize large images proportionally and encode as compact JPEG for fast VLM transport."""
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        img = opened.convert("RGB")
        orig_w, orig_h = img.width, img.height
        # Enforce minimum 32px per edge required by Groq multimodal endpoints
        if orig_w < 32 or orig_h < 32:
            scale_up = max(32.0 / max(1, orig_w), 32.0 / max(1, orig_h))
            img = img.resize(
                (max(32, int(round(orig_w * scale_up))), max(32, int(round(orig_h * scale_up)))),
                Image.Resampling.LANCZOS,
            )
        elif max(orig_w, orig_h) > max_edge:
            ratio = max_edge / float(max(orig_w, orig_h))
            new_w = max(32, int(round(orig_w * ratio)))
            new_h = max(32, int(round(orig_h * ratio)))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        out = io.BytesIO()
        img.save(out, format="JPEG", quality=jpeg_quality, optimize=True)
        compressed = out.getvalue()
        return compressed, {
            "original_width": orig_w,
            "original_height": orig_h,
            "width": img.width,
            "height": img.height,
            "compressed_bytes": len(compressed),
        }
