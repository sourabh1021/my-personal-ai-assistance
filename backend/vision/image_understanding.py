"""Modular multimodal image understanding, object parsing, charts, and comparisons."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageOps, UnidentifiedImageError

from vision.documents import DocumentValidationError, detect_file_kind
from vision.vision_provider import VisionAnalysisResult, VisionProvider

logger = logging.getLogger("jarvis.vision.image_understanding")

IMAGE_ID_RE = re.compile(r"^[a-f0-9-]{8,40}$")
MAX_IMAGE_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_IMAGE_HISTORY = 30
MAX_IMAGE_DIMENSION = 12_000

ImageAnalysisMode = Literal[
    "describe",
    "objects",
    "scene",
    "chart_diagram",
    "screenshot",
    "qa",
    "compare",
]

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


class ImageUnderstandingError(ValueError):
    """Raised when image validation, loading, or selection fails."""


@dataclass(slots=True)
class StoredImageRecord:
    """Uploaded image metadata stored safely without exposing OS directory paths."""

    id: str
    filename: str
    stored_name: str
    mime_type: str
    format_name: str
    width: int
    height: int
    size_bytes: int
    sha256_prefix: str
    created_at: str
    last_mode: str = ""
    last_summary: str = ""
    last_model: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "mime_type": self.mime_type,
            "format_name": self.format_name,
            "width": self.width,
            "height": self.height,
            "size_bytes": self.size_bytes,
            "sha256_prefix": self.sha256_prefix,
            "created_at": self.created_at,
            "last_mode": self.last_mode,
            "last_summary": self.last_summary,
            "last_model": self.last_model,
            "preview_url": f"/api/vision/images/{self.id}/preview",
        }


@dataclass(slots=True)
class DetectedObjectItem:
    """Identified visual object; confidence is only populated when genuinely supplied."""

    name: str
    location: str
    description: str
    confidence: float | None = None


@dataclass(slots=True)
class ImageUnderstandingOutput:
    """Structured result returned by ImageUnderstandingService."""

    success: bool
    mode: ImageAnalysisMode
    summary: str
    raw_answer: str
    structured: dict[str, Any] = field(default_factory=dict)
    objects: list[DetectedObjectItem] = field(default_factory=list)
    model_used: str | None = None
    error_code: str | None = None
    error_message: str = ""
    latency_ms: float = 0.0
    width: int = 0
    height: int = 0
    compressed_bytes: int = 0
    cloud_sent: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "mode": self.mode,
            "summary": self.summary,
            "raw_answer": self.raw_answer,
            "structured": self.structured,
            "objects": [asdict(obj) for obj in self.objects],
            "model_used": self.model_used,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "latency_ms": self.latency_ms,
            "width": self.width,
            "height": self.height,
            "compressed_bytes": self.compressed_bytes,
            "cloud_sent": self.cloud_sent,
        }


MODE_SYSTEM_PROMPTS: dict[ImageAnalysisMode, str] = {
    "describe": (
        "You are JARVIS AI 3.0 visual assistant. Describe ONLY what is visibly present in the "
        "image. Never invent details or confidence scores."
    ),
    "objects": (
        "You are JARVIS AI 3.0 object analyzer. Identify observable objects in the image with "
        "approximate positions (e.g., top-left, center, foreground). Return strict JSON with keys "
        "'summary' (string) and 'objects' (list of objects with 'name', 'location', "
        "'description', and 'confidence' set to null unless an explicit probability is printed)."
    ),
    "scene": (
        "You are JARVIS AI 3.0 scene analyst. Classify the visible environment, setting, "
        "lighting, activities, and interactions using strictly observable cues."
    ),
    "chart_diagram": (
        "You are JARVIS AI 3.0 chart and diagram analyst. Identify the diagram/chart type, "
        "labels/axes/nodes, relationships, and main trends. Explicitly note any unclear or "
        "unreadable values rather than guessing numbers."
    ),
    "screenshot": (
        "You are JARVIS AI 3.0 desktop interface analyst. Describe visible applications, UI "
        "sections, buttons/controls, error text, and apparent task. Never claim you clicked or "
        "interacted with any control."
    ),
    "qa": (
        "You are JARVIS AI 3.0 visual Q&A assistant. Answer directly using only visible evidence "
        "from the image. If something is unclear, say so honestly."
    ),
    "compare": (
        "You are JARVIS AI 3.0 image comparison analyst. Compare Image 1 and Image 2 objectively. "
        "Separate clearly observable differences and shared elements from uncertain visual "
        "interpretations."
    ),
}


def build_mode_prompt(mode: ImageAnalysisMode, question: str = "") -> str:
    """Create grounded prompt tailored to the requested visual analysis capability."""
    user_q = question.strip()
    if mode == "describe":
        base = (
            "Provide a clear structured image description covering:\n"
            "- Main Subject:\n"
            "- Background & Environment:\n"
            "- Important Visible Objects:\n"
            "- Colors & Visual Characteristics:\n"
            "- Activities / Interactions:\n"
            "- Overall Scene Summary:"
        )
        return f"{base}\n\nFocus requested: {user_q}" if user_q else base
    if mode == "objects":
        base = (
            "List every prominent visible object with its approximate location and short "
            "description. Keep 'confidence' as null (do not invent scores). Output JSON."
        )
        return f"{base}\nExtra filter/focus: {user_q}" if user_q else base
    if mode == "scene":
        base = (
            "Analyze the scene environment and context:\n"
            "- Environment Category (indoor/outdoor/office/lab/street/nature/etc.):\n"
            "- Setting & Spatial Layout:\n"
            "- Visible Activities & Interactions:\n"
            "- Atmosphere / Visual Cues:"
        )
        return f"{base}\nQuestion: {user_q}" if user_q else base
    if mode == "chart_diagram":
        base = (
            "Interpret this chart, graph, or diagram:\n"
            "- Type (bar/line/pie/flowchart/block/architecture/technical):\n"
            "- Visible Components / Axes / Labels:\n"
            "- Key Relationships & Trends:\n"
            "- Unclear / Unreadable Values or Limitations:"
        )
        return f"{base}\nQuestion: {user_q}" if user_q else base
    if mode == "screenshot":
        base = (
            "Analyze this application/desktop screenshot:\n"
            "- Visible Application(s):\n"
            "- Main Interface Sections:\n"
            "- Key Buttons & Controls:\n"
            "- Error Messages / Status Notices:\n"
            "- Relevant Visible Text & Likely User Activity:"
        )
        return f"{base}\nQuestion: {user_q}" if user_q else base
    if mode == "compare":
        base = (
            "Compare Image 1 (first image) and Image 2 (second image):\n"
            "- Observable Differences:\n"
            "- Objects/Elements Unique to Image 1 vs Image 2:\n"
            "- Shared / Unchanged Elements:\n"
            "- Uncertain or Ambiguous Visual Interpretations:"
        )
        return f"{base}\nSpecific Comparison Question: {user_q}" if user_q else base
    return user_q or "What is visible in this image?"


def _parse_json_or_sections(
    mode: ImageAnalysisMode, raw_answer: str
) -> tuple[str, dict[str, Any], list[DetectedObjectItem]]:
    """Parse structured JSON for object mode or labeled Markdown sections cleanly."""
    cleaned = raw_answer.strip()
    if mode == "objects":
        candidate = cleaned
        if "```" in candidate:
            match = re.search(r"```(?:json)?\s*([\s\S]*?)```", candidate, re.IGNORECASE)
            if match:
                candidate = match.group(1).strip()
        elif "{" in candidate and "}" in candidate:
            candidate = candidate[candidate.find("{") : candidate.rfind("}") + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                summary = str(parsed.get("summary") or "").strip()
                raw_objs = parsed.get("objects") or []
                objects: list[DetectedObjectItem] = []
                if isinstance(raw_objs, list):
                    for entry in raw_objs[:40]:
                        if not isinstance(entry, dict):
                            continue
                        name = str(entry.get("name") or "").strip()
                        if not name:
                            continue
                        loc = str(entry.get("location") or "unspecified").strip()
                        desc = str(entry.get("description") or "").strip()
                        raw_conf = entry.get("confidence")
                        conf_val: float | None = None
                        if isinstance(raw_conf, (int, float)) and 0.0 <= float(raw_conf) <= 1.0:
                            conf_val = round(float(raw_conf), 3)
                        objects.append(
                            DetectedObjectItem(
                                name=name,
                                location=loc,
                                description=desc,
                                confidence=conf_val,
                            )
                        )
                return (
                    summary or f"Identified {len(objects)} object(s).",
                    {"objects": [asdict(o) for o in objects]},
                    objects,
                )
        except json.JSONDecodeError:
            pass

    sections: dict[str, str] = {}
    section_re = re.compile(
        r"^(?:[-*]\s+|\d+\.\s+)?(?:\*\*)?([A-Za-z0-9 /&_-]{2,48})(?:\*\*)?:\s*(.+)$"
    )
    for line in cleaned.splitlines():
        m = section_re.match(line)
        if m:
            sections[m.group(1).strip()] = m.group(2).strip()

    first_para = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), cleaned)
    return first_para[:260], {"sections": sections}, []


class ImageUnderstandingService:
    """Manages local image uploads/validation and explicit multimodal analysis."""

    def __init__(
        self,
        captures_dir: Path,
        vision_provider: VisionProvider,
        *,
        max_upload_bytes: int = MAX_IMAGE_UPLOAD_BYTES,
        max_history: int = MAX_IMAGE_HISTORY,
    ) -> None:
        self._root = captures_dir.resolve() / "images"
        self._root.mkdir(parents=True, exist_ok=True)
        self._index_path = self._root / "index.json"
        self._provider = vision_provider
        self._max_upload_bytes = max_upload_bytes
        self._max_history = max(5, max_history)
        self._lock = threading.Lock()
        self._records: list[StoredImageRecord] = self._load_index()

    def _safe_path(self, filename: str) -> Path:
        candidate = (self._root / filename).resolve()
        if candidate.parent != self._root:
            raise ImageUnderstandingError("Invalid image path traversal attempt.")
        return candidate

    def _load_index(self) -> list[StoredImageRecord]:
        if not self._index_path.exists():
            return []
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
            items: list[StoredImageRecord] = []
            for row in raw:
                if not isinstance(row, dict):
                    continue
                iid = str(row.get("id", ""))
                sname = str(row.get("stored_name", ""))
                if not IMAGE_ID_RE.match(iid) or not sname:
                    continue
                if not self._safe_path(sname).exists():
                    continue
                items.append(StoredImageRecord(**row))
            return items
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load image index; starting fresh: %s", exc)
            return []

    def _save_index(self) -> None:
        self._index_path.write_text(
            json.dumps([asdict(r) for r in self._records], indent=2),
            encoding="utf-8",
        )

    def _sanitize_name(self, filename: str) -> str:
        base = Path(filename or "image.png").name
        clean = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
        return clean[:120] or "image.png"

    def store_upload(
        self,
        *,
        filename: str,
        content_type: str | None,
        raw_bytes: bytes,
    ) -> StoredImageRecord:
        """Validate signature/MIME/dimensions/size locally (never sends to Groq)."""
        if len(raw_bytes) > self._max_upload_bytes:
            limit_str = (
                f"{self._max_upload_bytes // (1024 * 1024)} MB"
                if self._max_upload_bytes >= 1024 * 1024
                else f"{self._max_upload_bytes // 1024} KB"
            )
            raise ImageUnderstandingError(f"Image exceeds the {limit_str} upload size limit.")

        ext = Path(filename or "").suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTS:
            allowed = ", ".join(sorted(ALLOWED_IMAGE_EXTS))
            raise ImageUnderstandingError(
                f"Unsupported image extension '{ext}'. Allowed: {allowed}"
            )

        try:
            kind, mime_type = detect_file_kind(filename, content_type, raw_bytes)
        except DocumentValidationError as exc:
            raise ImageUnderstandingError(str(exc)) from exc
        if kind != "image":
            raise ImageUnderstandingError("Uploaded payload is not a supported image.")

        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                fmt = (opened.format or ext.lstrip(".")).upper()
                transposed = ImageOps.exif_transpose(opened)
                transposed.load()
                width, height = transposed.size
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageUnderstandingError(f"Corrupted or unreadable image file: {exc}") from exc

        if width < 8 or height < 8:
            raise ImageUnderstandingError("Image dimensions are too small (minimum 8x8 px).")
        if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
            raise ImageUnderstandingError(
                f"Image dimensions ({width}x{height}) exceed {MAX_IMAGE_DIMENSION}px safety limit."
            )

        img_id = str(uuid.uuid4())
        stored_name = f"{img_id}{ext}"
        self._safe_path(stored_name).write_bytes(raw_bytes)

        rec = StoredImageRecord(
            id=img_id,
            filename=self._sanitize_name(filename),
            stored_name=stored_name,
            mime_type=mime_type,
            format_name=fmt,
            width=width,
            height=height,
            size_bytes=len(raw_bytes),
            sha256_prefix=hashlib.sha256(raw_bytes).hexdigest()[:12],
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        with self._lock:
            self._records.insert(0, rec)
            while len(self._records) > self._max_history:
                evicted = self._records.pop()
                self._safe_path(evicted.stored_name).unlink(missing_ok=True)
            self._save_index()
        return rec

    def list_images(self) -> list[dict[str, Any]]:
        with self._lock:
            return [r.to_public_dict() for r in self._records]

    def get_record(self, image_id: str) -> StoredImageRecord:
        if not IMAGE_ID_RE.match(image_id):
            raise ImageUnderstandingError("Invalid image identifier.")
        with self._lock:
            for r in self._records:
                if r.id == image_id:
                    return r
        raise ImageUnderstandingError(f"Image '{image_id}' not found.")

    def get_image_bytes(self, image_id: str) -> bytes:
        rec = self.get_record(image_id)
        path = self._safe_path(rec.stored_name)
        if not path.exists():
            raise ImageUnderstandingError("Stored image file no longer exists on disk.")
        return path.read_bytes()

    def get_preview_png(self, image_id: str) -> bytes:
        """Render safe normalized PNG preview without executing anything."""
        raw = self.get_image_bytes(image_id)
        with Image.open(io.BytesIO(raw)) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
            rgb.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue()

    def delete_image(self, image_id: str) -> bool:
        if not IMAGE_ID_RE.match(image_id):
            raise ImageUnderstandingError("Invalid image identifier.")
        with self._lock:
            for idx, rec in enumerate(self._records):
                if rec.id == image_id:
                    self._records.pop(idx)
                    self._safe_path(rec.stored_name).unlink(missing_ok=True)
                    self._save_index()
                    return True
        return False

    def clear_history(self) -> int:
        with self._lock:
            count = len(self._records)
            for rec in self._records:
                self._safe_path(rec.stored_name).unlink(missing_ok=True)
            self._records.clear()
            self._save_index()
            return count

    def _update_record_analysis(
        self, image_id: str | None, *, mode: str, summary: str, model: str
    ) -> None:
        if not image_id:
            return
        with self._lock:
            for rec in self._records:
                if rec.id == image_id:
                    rec.last_mode = mode
                    rec.last_summary = summary
                    rec.last_model = model
                    self._save_index()
                    return

    def _to_output(
        self,
        mode: ImageAnalysisMode,
        res: VisionAnalysisResult,
    ) -> ImageUnderstandingOutput:
        if not res.success:
            return ImageUnderstandingOutput(
                success=False,
                mode=mode,
                summary="",
                raw_answer="",
                model_used=res.model_used,
                error_code=res.error_code,
                error_message=res.error_message or "Image analysis failed.",
                latency_ms=res.latency_ms,
                width=res.width,
                height=res.height,
                compressed_bytes=res.compressed_bytes,
                cloud_sent=res.error_code not in {"not_configured", "invalid_image"},
            )

        summary, structured, objects = _parse_json_or_sections(mode, res.answer)
        return ImageUnderstandingOutput(
            success=True,
            mode=mode,
            summary=summary,
            raw_answer=res.answer,
            structured=structured,
            objects=objects,
            model_used=res.model_used,
            latency_ms=res.latency_ms,
            width=res.width,
            height=res.height,
            compressed_bytes=res.compressed_bytes,
            cloud_sent=True,
        )

    async def analyze_bytes(
        self,
        image_bytes: bytes,
        *,
        mode: ImageAnalysisMode = "describe",
        question: str = "",
        image_id: str | None = None,
    ) -> ImageUnderstandingOutput:
        """Analyze one image with a capability-tailored prompt via VisionProvider."""
        prompt = build_mode_prompt(mode, question)
        sys_prompt = MODE_SYSTEM_PROMPTS.get(mode, MODE_SYSTEM_PROMPTS["qa"])
        res = await self._provider.analyze_images(
            [image_bytes],
            prompt,
            system_prompt=sys_prompt,
            max_tokens=850,
        )
        out = self._to_output(mode, res)
        if out.success:
            self._update_record_analysis(
                image_id, mode=mode, summary=out.summary, model=out.model_used or ""
            )
        return out

    async def compare_bytes(
        self,
        first_bytes: bytes,
        second_bytes: bytes,
        *,
        question: str = "",
        primary_image_id: str | None = None,
    ) -> ImageUnderstandingOutput:
        """Compare two images side-by-side via multimodal VisionProvider."""
        prompt = build_mode_prompt("compare", question)
        res = await self._provider.analyze_images(
            [first_bytes, second_bytes],
            prompt,
            system_prompt=MODE_SYSTEM_PROMPTS["compare"],
            max_tokens=900,
            max_edge=1024,
        )
        out = self._to_output("compare", res)
        if out.success:
            self._update_record_analysis(
                primary_image_id,
                mode="compare",
                summary=out.summary,
                model=out.model_used or "",
            )
        return out
