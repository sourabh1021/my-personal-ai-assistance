"""Secure upload validation, hybrid PDF/OCR extraction, and document retention."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import statistics
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pymupdf as fitz
from PIL import Image

from vision.ocr import OcrError, OcrService

logger = logging.getLogger("jarvis.vision.documents")

DOC_ID_RE = re.compile(r"^[a-f0-9-]{8,40}$")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_PDF_PAGES = 25
MAX_DOC_HISTORY = 30
PDF_PROCESSING_TIMEOUT_SEC = 60.0

ALLOWED_EXTENSIONS: dict[str, tuple[str, ...]] = {
    ".pdf": ("application/pdf",),
    ".png": ("image/png",),
    ".jpg": ("image/jpeg", "image/jpg"),
    ".jpeg": ("image/jpeg", "image/jpg"),
    ".webp": ("image/webp",),
    ".bmp": ("image/bmp", "image/x-ms-bmp"),
    ".tif": ("image/tiff",),
    ".tiff": ("image/tiff",),
}


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails signature, MIME, size, or page-count checks."""


@dataclass(slots=True)
class DocumentPageResult:
    """Extracted text, headings, tables, and OCR confidence for one page."""

    page_number: int
    extraction_method: str  # 'pdf_text' | 'ocr' | 'mixed'
    text: str
    headings: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    mean_confidence: float = 100.0
    word_count: int = 0
    low_confidence_count: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DocumentRecord:
    """Stored document extraction record (never exposes host paths to frontend)."""

    id: str
    filename: str
    safe_stored_name: str
    source_type: str  # 'pdf' | 'image' | 'screenshot'
    mime_type: str
    size_bytes: int
    page_count: int
    language: str
    extraction_summary: str
    mean_confidence: float
    total_words: int
    warnings: list[str]
    created_at: str
    sha256_prefix: str
    last_ai_task: str = ""
    last_ai_answer: str = ""
    last_ai_model: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "source_type": self.source_type,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "page_count": self.page_count,
            "language": self.language,
            "extraction_summary": self.extraction_summary,
            "mean_confidence": round(self.mean_confidence, 2),
            "total_words": self.total_words,
            "warnings": list(self.warnings),
            "created_at": self.created_at,
            "sha256_prefix": self.sha256_prefix,
            "last_ai_task": self.last_ai_task,
            "last_ai_answer": self.last_ai_answer,
            "last_ai_model": self.last_ai_model,
            "preview_url": f"/api/vision/documents/{self.id}/preview?page=1",
        }


def detect_file_kind(filename: str, content_type: str | None, raw_bytes: bytes) -> tuple[str, str]:
    """Validate extension, declared MIME type, and actual binary signature."""
    if not raw_bytes:
        raise DocumentValidationError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise DocumentValidationError(f"File exceeds the {mb} MB upload size limit.")

    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS.keys()))
        raise DocumentValidationError(f"Unsupported file extension '{ext}'. Allowed: {allowed}")

    declared_mime = (content_type or "").split(";")[0].strip().lower()
    if declared_mime and declared_mime != "application/octet-stream":
        allowed_mimes = ALLOWED_EXTENSIONS[ext]
        if declared_mime not in allowed_mimes:
            raise DocumentValidationError(
                f"MIME type '{declared_mime}' does not match file extension '{ext}'."
            )

    head = raw_bytes[:1024]
    if ext == ".pdf":
        if b"%PDF-" not in head:
            raise DocumentValidationError("File signature is not a valid PDF document.")
        return "pdf", "application/pdf"
    if ext == ".png":
        if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise DocumentValidationError("File signature does not match PNG format.")
        return "image", "image/png"
    if ext in {".jpg", ".jpeg"}:
        if not raw_bytes.startswith(b"\xff\xd8\xff"):
            raise DocumentValidationError("File signature does not match JPEG format.")
        return "image", "image/jpeg"
    if ext == ".bmp":
        if not raw_bytes.startswith(b"BM"):
            raise DocumentValidationError("File signature does not match BMP format.")
        return "image", "image/bmp"
    if ext in {".tif", ".tiff"}:
        if not (raw_bytes.startswith(b"II*\x00") or raw_bytes.startswith(b"MM\x00*")):
            raise DocumentValidationError("File signature does not match TIFF format.")
        return "image", "image/tiff"
    if ext == ".webp":
        if not (len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"):
            raise DocumentValidationError("File signature does not match WEBP format.")
        return "image", "image/webp"

    raise DocumentValidationError("Unsupported document type.")


def _sanitize_display_name(filename: str) -> str:
    base = Path(filename or "document").name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
    return (cleaned[:120] or "document")


def _extract_headings_from_dict(page_dict: dict[str, Any]) -> list[str]:
    """Identify likely headings using median body font size heuristics."""
    sizes: list[float] = []
    candidates: list[tuple[float, str, bool]] = []
    for blk in page_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            spans = line.get("spans", [])
            line_text = "".join(str(s.get("text", "")) for s in spans).strip()
            if not line_text or len(line_text) > 110:
                continue
            max_size = max((float(s.get("size", 0.0) or 0.0) for s in spans), default=0.0)
            is_bold = any(bool(int(s.get("flags", 0) or 0) & 16) for s in spans)
            if max_size > 0:
                sizes.append(max_size)
                candidates.append((max_size, line_text, is_bold))

    if not sizes:
        return []
    body_size = statistics.median(sizes)
    headings: list[str] = []
    seen: set[str] = set()
    for sz, txt, is_bold in candidates:
        if (sz >= body_size * 1.22 or (is_bold and sz >= body_size * 1.05)) and txt not in seen:
            if len(txt.split()) <= 14:
                seen.add(txt)
                headings.append(txt)
    return headings[:15]


def _extract_tables_markdown(page: fitz.Page) -> list[str]:
    """Extract tables cleanly as pipe-delimited Markdown strings when PyMuPDF finds them."""
    rendered: list[str] = []
    try:
        finder = page.find_tables()
    except Exception:  # noqa: BLE001
        return []
    tables = getattr(finder, "tables", None) or []
    for table in tables[:8]:
        try:
            rows = table.extract()
        except Exception:  # noqa: BLE001
            continue
        clean_rows: list[list[str]] = []
        for row in rows:
            if not isinstance(row, list):
                continue
            cells = [re.sub(r"\s+", " ", str(cell or "").strip()) for cell in row]
            if any(cells):
                clean_rows.append(cells)
        if len(clean_rows) < 2:
            continue
        lines = [" | ".join(clean_rows[0]), " | ".join(["---"] * len(clean_rows[0]))]
        for row in clean_rows[1:]:
            lines.append(" | ".join(row))
        rendered.append("\n".join(lines))
    return rendered


class DocumentService:
    """Processes uploaded images/PDFs locally and stores isolated extracted text/metadata."""

    def __init__(
        self,
        captures_dir: Path,
        ocr_service: OcrService,
        *,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
        max_pdf_pages: int = MAX_PDF_PAGES,
        max_history: int = MAX_DOC_HISTORY,
        processing_timeout_sec: float = PDF_PROCESSING_TIMEOUT_SEC,
    ) -> None:
        self._root = captures_dir.resolve() / "documents"
        self._root.mkdir(parents=True, exist_ok=True)
        self._index_path = self._root / "index.json"
        self._ocr = ocr_service
        self._max_upload_bytes = max_upload_bytes
        self._max_pdf_pages = max_pdf_pages
        self._max_history = max(5, max_history)
        self._timeout_sec = processing_timeout_sec
        self._lock = threading.Lock()
        self._records: list[DocumentRecord] = self._load_index()

    def _safe_path(self, filename: str) -> Path:
        candidate = (self._root / filename).resolve()
        if candidate.parent != self._root:
            raise DocumentValidationError("Invalid document path traversal attempt.")
        return candidate

    def _load_index(self) -> list[DocumentRecord]:
        if not self._index_path.exists():
            return []
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
            items: list[DocumentRecord] = []
            for row in raw:
                if not isinstance(row, dict):
                    continue
                did = str(row.get("id", ""))
                sname = str(row.get("safe_stored_name", ""))
                if not DOC_ID_RE.match(did) or not sname:
                    continue
                if not self._safe_path(sname).exists():
                    continue
                items.append(DocumentRecord(**row))
            return items
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load document index; starting fresh: %s", exc)
            return []

    def _save_index(self) -> None:
        self._index_path.write_text(
            json.dumps([asdict(rec) for rec in self._records], indent=2),
            encoding="utf-8",
        )

    def _pages_json_path(self, doc_id: str) -> Path:
        if not DOC_ID_RE.match(doc_id):
            raise DocumentValidationError("Invalid document identifier.")
        return self._safe_path(f"{doc_id}.pages.json")

    def _save_pages(self, doc_id: str, pages: list[DocumentPageResult]) -> None:
        payload = [asdict(page) for page in pages]
        self._pages_json_path(doc_id).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def get_pages(self, doc_id: str) -> list[DocumentPageResult]:
        """Return extracted structured pages for a retained document."""
        path = self._pages_json_path(doc_id)
        if not path.exists():
            raise DocumentValidationError(f"Document '{doc_id}' not found.")
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [DocumentPageResult(**item) for item in raw]

    def get_record(self, doc_id: str) -> DocumentRecord:
        if not DOC_ID_RE.match(doc_id):
            raise DocumentValidationError("Invalid document identifier.")
        with self._lock:
            for rec in self._records:
                if rec.id == doc_id:
                    return rec
        raise DocumentValidationError(f"Document '{doc_id}' not found.")

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            return [rec.to_public_dict() for rec in self._records]

    def get_document_bundle(self, doc_id: str) -> dict[str, Any]:
        """Return metadata, extracted pages, and assembled full text (local data only)."""
        rec = self.get_record(doc_id)
        pages = self.get_pages(doc_id)
        full_text = "\n\n".join(
            f"--- Page {p.page_number} ({p.extraction_method}) ---\n{p.text}" for p in pages
        ).strip()
        return {
            "document": rec.to_public_dict(),
            "pages": [asdict(p) for p in pages],
            "full_text": full_text,
        }

    def render_page_preview_png(self, doc_id: str, page_number: int = 1) -> bytes:
        """Render safe PNG bytes for an image or a PDF page without executing anything."""
        rec = self.get_record(doc_id)
        stored_path = self._safe_path(rec.safe_stored_name)
        if not stored_path.exists():
            raise DocumentValidationError("Document payload no longer exists on disk.")

        raw = stored_path.read_bytes()
        if rec.source_type in {"image", "screenshot"}:
            with Image.open(io.BytesIO(raw)) as img:
                rgb = img.convert("RGB")
                rgb.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                return buf.getvalue()

        with fitz.open(stream=raw, filetype="pdf") as pdf:
            idx = max(0, min(len(pdf) - 1, page_number - 1))
            pix = pdf[idx].get_pixmap(dpi=130, alpha=False)
            return pix.tobytes("png")

    def process_upload(
        self,
        *,
        filename: str,
        content_type: str | None,
        raw_bytes: bytes,
        language: str = "eng",
        preprocess: bool = True,
    ) -> dict[str, Any]:
        """Validate upload signature/limits and extract text locally using PyMuPDF + Tesseract."""
        if len(raw_bytes) > self._max_upload_bytes:
            limit_str = (
                f"{self._max_upload_bytes // (1024 * 1024)} MB"
                if self._max_upload_bytes >= 1024 * 1024
                else f"{self._max_upload_bytes // 1024} KB"
            )
            raise DocumentValidationError(f"File exceeds the {limit_str} upload size limit.")

        kind, mime_type = detect_file_kind(filename, content_type, raw_bytes)
        display_name = _sanitize_display_name(filename)
        doc_id = str(uuid.uuid4())
        ext = Path(display_name).suffix.lower() or (".pdf" if kind == "pdf" else ".png")
        stored_name = f"{doc_id}{ext}"

        if kind == "image":
            pages, warnings = self._extract_image_document(
                raw_bytes, language=language, preprocess=preprocess
            )
            summary = f"OCR extracted from image ({pages[0].word_count} words)"
        else:
            pages, warnings = self._extract_pdf_document(
                raw_bytes, language=language, preprocess=preprocess
            )
            summary = self._summarize_pdf_extraction(pages)

        stored_path = self._safe_path(stored_name)
        stored_path.write_bytes(raw_bytes)
        self._save_pages(doc_id, pages)

        total_words = sum(p.word_count for p in pages)
        mean_conf = (
            round(sum(p.mean_confidence for p in pages) / len(pages), 2) if pages else 0.0
        )
        rec = DocumentRecord(
            id=doc_id,
            filename=display_name,
            safe_stored_name=stored_name,
            source_type=kind,
            mime_type=mime_type,
            size_bytes=len(raw_bytes),
            page_count=len(pages),
            language=language,
            extraction_summary=summary,
            mean_confidence=mean_conf,
            total_words=total_words,
            warnings=warnings,
            created_at=datetime.now().isoformat(timespec="seconds"),
            sha256_prefix=hashlib.sha256(raw_bytes).hexdigest()[:12],
        )
        self._append_record(rec)
        return self.get_document_bundle(doc_id)

    def process_screenshot_ocr(
        self,
        *,
        screenshot_name: str,
        raw_bytes: bytes,
        language: str = "eng",
        preprocess: bool = True,
        region: tuple[int, int, int, int] | None = None,
    ) -> dict[str, Any]:
        """Run local OCR on a captured JARVIS screenshot and store editable document history."""
        doc_id = str(uuid.uuid4())
        stored_name = f"{doc_id}.png"
        pages, warnings = self._extract_image_document(
            raw_bytes, language=language, preprocess=preprocess, region=region
        )
        self._safe_path(stored_name).write_bytes(raw_bytes)
        self._save_pages(doc_id, pages)
        rec = DocumentRecord(
            id=doc_id,
            filename=_sanitize_display_name(screenshot_name),
            safe_stored_name=stored_name,
            source_type="screenshot",
            mime_type="image/png",
            size_bytes=len(raw_bytes),
            page_count=1,
            language=language,
            extraction_summary=f"Screenshot OCR ({pages[0].word_count} words)",
            mean_confidence=pages[0].mean_confidence,
            total_words=pages[0].word_count,
            warnings=warnings,
            created_at=datetime.now().isoformat(timespec="seconds"),
            sha256_prefix=hashlib.sha256(raw_bytes).hexdigest()[:12],
        )
        self._append_record(rec)
        return self.get_document_bundle(doc_id)

    def _append_record(self, rec: DocumentRecord) -> None:
        with self._lock:
            self._records.insert(0, rec)
            while len(self._records) > self._max_history:
                evicted = self._records.pop()
                self._remove_files(evicted)
            self._save_index()

    def _remove_files(self, rec: DocumentRecord) -> None:
        self._safe_path(rec.safe_stored_name).unlink(missing_ok=True)
        self._pages_json_path(rec.id).unlink(missing_ok=True)

    def update_ai_result(
        self, doc_id: str, *, task: str, answer: str, model: str
    ) -> dict[str, Any]:
        with self._lock:
            for rec in self._records:
                if rec.id == doc_id:
                    rec.last_ai_task = task
                    rec.last_ai_answer = answer
                    rec.last_ai_model = model
                    self._save_index()
                    return rec.to_public_dict()
        raise DocumentValidationError(f"Document '{doc_id}' not found.")

    def delete_document(self, doc_id: str) -> bool:
        if not DOC_ID_RE.match(doc_id):
            raise DocumentValidationError("Invalid document identifier.")
        with self._lock:
            for idx, rec in enumerate(self._records):
                if rec.id == doc_id:
                    self._records.pop(idx)
                    self._remove_files(rec)
                    self._save_index()
                    return True
        return False

    def clear_history(self) -> int:
        with self._lock:
            count = len(self._records)
            for rec in self._records:
                self._remove_files(rec)
            self._records.clear()
            self._save_index()
            return count

    def _extract_image_document(
        self,
        raw_bytes: bytes,
        *,
        language: str,
        preprocess: bool,
        region: tuple[int, int, int, int] | None = None,
    ) -> tuple[list[DocumentPageResult], list[str]]:
        try:
            ocr_res = self._ocr.extract_from_bytes(
                raw_bytes,
                language=language,
                preprocess=preprocess,
                region=region,
            )
        except OcrError as exc:
            raise DocumentValidationError(str(exc)) from exc

        page = DocumentPageResult(
            page_number=1,
            extraction_method="ocr",
            text=ocr_res.text,
            headings=[],
            tables=[],
            mean_confidence=ocr_res.mean_confidence,
            word_count=ocr_res.word_count,
            low_confidence_count=ocr_res.low_confidence_count,
            warnings=list(ocr_res.warnings),
        )
        return [page], list(ocr_res.warnings)

    def _extract_pdf_document(
        self,
        raw_bytes: bytes,
        *,
        language: str,
        preprocess: bool,
    ) -> tuple[list[DocumentPageResult], list[str]]:
        try:
            pdf = fitz.open(stream=raw_bytes, filetype="pdf")
        except Exception as exc:  # noqa: BLE001
            raise DocumentValidationError(f"Could not open PDF document: {exc}") from exc

        with pdf:
            if len(pdf) == 0:
                raise DocumentValidationError("PDF contains zero pages.")
            if len(pdf) > self._max_pdf_pages:
                raise DocumentValidationError(
                    f"PDF has {len(pdf)} pages; maximum allowed is {self._max_pdf_pages} pages."
                )

            pages: list[DocumentPageResult] = []
            doc_warnings: list[str] = []
            started = time.monotonic()

            for page_idx in range(len(pdf)):
                if time.monotonic() - started > self._timeout_sec:
                    doc_warnings.append(
                        f"Stopped after page {page_idx} due to processing time safeguard."
                    )
                    break

                page = pdf[page_idx]
                direct_text = (page.get_text("text", sort=True) or "").strip()
                page_dict = page.get_text("dict", sort=True)
                headings = _extract_headings_from_dict(page_dict)
                tables = _extract_tables_markdown(page)
                images = page.get_images(full=True)
                has_significant_images = self._has_significant_images(pdf, images)

                if len(direct_text) >= 25 and not has_significant_images:
                    full_page_text = self._combine_text_and_tables(direct_text, tables)
                    pages.append(
                        DocumentPageResult(
                            page_number=page_idx + 1,
                            extraction_method="pdf_text",
                            text=full_page_text,
                            headings=headings,
                            tables=tables,
                            mean_confidence=100.0,
                            word_count=len(full_page_text.split()),
                            low_confidence_count=0,
                            warnings=[],
                        )
                    )
                    continue

                # Scanned or mixed page -> render bitmap and run local Tesseract OCR
                pix = page.get_pixmap(dpi=200, alpha=False)
                png_bytes = pix.tobytes("png")
                if not self._ocr.is_available and not direct_text:
                    raise DocumentValidationError(
                        "Scanned PDF page encountered, but Tesseract OCR is not available."
                    )

                if self._ocr.is_available:
                    try:
                        ocr_res = self._ocr.extract_from_bytes(
                            png_bytes, language=language, preprocess=preprocess
                        )
                    except OcrError as exc:
                        ocr_text = ""
                        ocr_conf = 0.0
                        low_cnt = 0
                        page_warns = [str(exc)]
                    else:
                        ocr_text = ocr_res.text
                        ocr_conf = ocr_res.mean_confidence
                        low_cnt = ocr_res.low_confidence_count
                        page_warns = list(ocr_res.warnings)
                else:
                    ocr_text = ""
                    ocr_conf = 0.0
                    low_cnt = 0
                    page_warns = ["Tesseract unavailable; OCR skipped on embedded raster content."]

                if len(direct_text) >= 25:
                    # Mixed page: merge selectable text cleanly with non-duplicate OCR lines
                    merged = self._merge_direct_and_ocr(direct_text, ocr_text)
                    combined = self._combine_text_and_tables(merged, tables)
                    pages.append(
                        DocumentPageResult(
                            page_number=page_idx + 1,
                            extraction_method="mixed",
                            text=combined,
                            headings=headings,
                            tables=tables,
                            mean_confidence=ocr_conf if ocr_text else 100.0,
                            word_count=len(combined.split()),
                            low_confidence_count=low_cnt,
                            warnings=page_warns,
                        )
                    )
                else:
                    combined = self._combine_text_and_tables(ocr_text, tables)
                    pages.append(
                        DocumentPageResult(
                            page_number=page_idx + 1,
                            extraction_method="ocr",
                            text=combined,
                            headings=headings,
                            tables=tables,
                            mean_confidence=ocr_conf,
                            word_count=len(ocr_text.split()),
                            low_confidence_count=low_cnt,
                            warnings=page_warns,
                        )
                    )

            for p in pages:
                for w in p.warnings:
                    tagged = f"Page {p.page_number}: {w}"
                    if tagged not in doc_warnings:
                        doc_warnings.append(tagged)

            return pages, doc_warnings

    def _has_significant_images(self, pdf: fitz.Document, images: list[Any]) -> bool:
        for info in images:
            xref = info[0]
            try:
                img_meta = pdf.extract_image(xref)
                if int(img_meta.get("width", 0)) >= 120 and int(img_meta.get("height", 0)) >= 120:
                    return True
            except Exception:  # noqa: BLE001
                return True
        return False

    def _combine_text_and_tables(self, text: str, tables: list[str]) -> str:
        if not tables:
            return text
        parts = [text] if text else []
        for idx, tbl in enumerate(tables, start=1):
            if tbl.strip() and tbl.splitlines()[0] not in text:
                parts.append(f"\n[Table {idx}]\n{tbl}")
        return "\n".join(parts).strip()

    def _merge_direct_and_ocr(self, direct_text: str, ocr_text: str) -> str:
        if not ocr_text:
            return direct_text
        existing_norm = {
            re.sub(r"\W+", "", line.lower())
            for line in direct_text.splitlines()
            if line.strip()
        }
        extra_lines: list[str] = []
        for line in ocr_text.splitlines():
            clean = line.strip()
            norm = re.sub(r"\W+", "", clean.lower())
            if len(norm) >= 3 and norm not in existing_norm:
                extra_lines.append(clean)
        if not extra_lines:
            return direct_text
        return f"{direct_text}\n\n[Image OCR Content]\n" + "\n".join(extra_lines)

    def _summarize_pdf_extraction(self, pages: list[DocumentPageResult]) -> str:
        text_pages = sum(1 for p in pages if p.extraction_method == "pdf_text")
        ocr_pages = sum(1 for p in pages if p.extraction_method == "ocr")
        mixed_pages = sum(1 for p in pages if p.extraction_method == "mixed")
        parts = [f"{len(pages)} page(s)"]
        if text_pages:
            parts.append(f"{text_pages} text")
        if ocr_pages:
            parts.append(f"{ocr_pages} scanned/OCR")
        if mixed_pages:
            parts.append(f"{mixed_pages} mixed")
        return "PDF processed: " + ", ".join(parts)
