"""Unit tests for Phase 9 Subtask 9.2: OCR & Document Intelligence."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pymupdf as fitz
import pytest
from PIL import Image, ImageDraw, ImageFont

from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.tool_registry import PermissionDeniedError, build_default_tool_registry
from config import Settings
from security.permissions import PermissionManager
from vision.document_qa import DocumentAnalyzer
from vision.documents import DocumentService, DocumentValidationError
from vision.ocr import OcrError, OcrService
from vision.screenshot import MonitorBounds, ScreenshotService


def _render_text_image_bytes(
    lines: list[str],
    *,
    fmt: str = "PNG",
    size: tuple[int, int] = (920, 340),
    rotate_deg: int = 0,
    skew_deg: float = 0.0,
) -> bytes:
    img = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    y = 45
    for line in lines:
        draw.text((48, y), line, fill=(10, 10, 10), font=font)
        y += 64
    if skew_deg:
        img = img.rotate(skew_deg, expand=True, fillcolor=(255, 255, 255))
    if rotate_deg:
        img = img.rotate(rotate_deg, expand=True, fillcolor=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_pdf_bytes(kind: str) -> bytes:
    doc = fitz.open()
    if kind in {"text_multipage", "mixed"}:
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((72, 72), "Quarterly Engineering Report", fontsize=22)
        p1.insert_text(
            (72, 120),
            "Project Owner: Jarvis Team. Review deadline is March 15.",
            fontsize=12,
        )
        # Draw simple ruled 2x2 table grid for PyMuPDF table detection
        x0, y0, col_w, row_h = 72, 180, 180, 32
        for r in range(3):
            p1.draw_line((x0, y0 + r * row_h), (x0 + 2 * col_w, y0 + r * row_h))
        for c in range(3):
            p1.draw_line((x0 + c * col_w, y0), (x0 + c * col_w, y0 + 2 * row_h))
        p1.insert_text((x0 + 8, y0 + 22), "Metric", fontsize=11)
        p1.insert_text((x0 + col_w + 8, y0 + 22), "Value", fontsize=11)
        p1.insert_text((x0 + 8, y0 + row_h + 22), "Latency", fontsize=11)
        p1.insert_text((x0 + col_w + 8, y0 + row_h + 22), "1120 ms", fontsize=11)

        p2 = doc.new_page(width=595, height=842)
        if kind == "text_multipage":
            p2.insert_text((72, 90), "Page Two Continuation Notes", fontsize=16)
            p2.insert_text((72, 130), "All safety checks passed without warnings.", fontsize=12)
        else:
            # Mixed page: selectable header + embedded scanned PNG containing unique text
            p2.insert_text(
                (72, 80),
                "Selectable Header Invoice Summary",
                fontsize=15,
            )
            scan_png = _render_text_image_bytes(
                ["Scanned Receipt Total 420 USD"], size=(780, 180)
            )
            p2.insert_image(fitz.Rect(72, 130, 500, 260), stream=scan_png)
    elif kind == "scanned":
        p1 = doc.new_page(width=595, height=842)
        scan_png = _render_text_image_bytes(
            ["CONFIDENTIAL SCAN DOC", "Account Number 98421"], size=(860, 260)
        )
        p1.insert_image(fitz.Rect(50, 80, 540, 260), stream=scan_png)
    elif kind == "oversized_pages":
        for i in range(6):
            pg = doc.new_page(width=595, height=842)
            pg.insert_text((72, 72), f"Page {i + 1}", fontsize=14)
    return doc.tobytes()


@pytest.fixture()
def real_ocr() -> OcrService:
    svc = OcrService(Settings().resolved_tesseract_cmd)
    if not svc.is_available:
        pytest.skip("Tesseract executable unavailable in test environment.")
    return svc


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "BMP", "TIFF"])
def test_image_ocr_supports_multiple_formats_with_boxes_and_confidence(
    real_ocr: OcrService, fmt: str
) -> None:
    raw = _render_text_image_bytes(["JARVIS SYSTEM CHECK", "STATUS NOMINAL 2026"], fmt=fmt)
    res = real_ocr.extract_from_bytes(raw, language="eng", preprocess=True)
    upper = res.text.upper()
    assert "JARVIS" in upper
    assert "NOMINAL" in upper
    assert res.word_count >= 4
    assert res.mean_confidence > 50.0
    assert len(res.words) == res.word_count
    assert res.words[0].width > 0 and res.words[0].height > 0


def test_image_ocr_handles_empty_corrupt_and_rotated_inputs(real_ocr: OcrService) -> None:
    blank_buf = io.BytesIO()
    Image.new("RGB", (400, 200), color=(255, 255, 255)).save(blank_buf, format="PNG")
    blank = real_ocr.extract_from_bytes(blank_buf.getvalue())
    assert blank.text == ""
    assert blank.warnings

    with pytest.raises(OcrError):
        real_ocr.extract_from_bytes(b"not-an-image-payload")

    rotated = _render_text_image_bytes(
        [
            "INVOICE RECORD SUMMARY",
            "APPROVED ON DECEMBER",
            "TOTAL AMOUNT PAID",
            "DOCUMENT VERIFIED OK",
        ],
        size=(920, 420),
        rotate_deg=90,
    )
    rot_res = real_ocr.extract_from_bytes(rotated, preprocess=True, auto_rotate=True)
    assert "INVOICE" in rot_res.text.upper() or "APPROVED" in rot_res.text.upper()


def test_ocr_preserves_low_confidence_tokens_without_silent_discard(tmp_path: Path) -> None:
    fake_cmd = tmp_path / "tesseract.exe"
    fake_cmd.write_bytes(b"MZ")
    svc = OcrService(fake_cmd)

    # Tiny contrast image passes blank check
    buf = io.BytesIO()
    img = Image.new("RGB", (120, 80), color=(255, 255, 255))
    img.putpixel((20, 20), (0, 0, 0))
    img.save(buf, format="PNG")

    import vision.ocr as ocr_mod

    orig_data = ocr_mod.pytesseract.image_to_data
    orig_langs = ocr_mod.pytesseract.get_languages
    ocr_mod.pytesseract.get_languages = lambda config="": ["eng"]
    ocr_mod.pytesseract.image_to_data = lambda *_a, **_kw: {
        "text": ["blurry", "word"],
        "conf": ["28", "42"],
        "left": [10, 60],
        "top": [10, 10],
        "width": [40, 40],
        "height": [20, 20],
        "block_num": [1, 1],
        "par_num": [1, 1],
        "line_num": [1, 1],
    }
    try:
        res = svc.extract_from_bytes(buf.getvalue(), preprocess=False, auto_rotate=False)
    finally:
        ocr_mod.pytesseract.image_to_data = orig_data
        ocr_mod.pytesseract.get_languages = orig_langs

    assert res.text == "blurry word"
    assert res.low_confidence_count == 2
    assert res.mean_confidence == 35.0
    assert any("Low overall OCR confidence" in w for w in res.warnings)


def test_pdf_text_scanned_mixed_limits_and_deletion(tmp_path: Path, real_ocr: OcrService) -> None:
    docs = DocumentService(tmp_path, real_ocr, max_upload_bytes=1_200_000, max_pdf_pages=4)

    # 1. Multi-page text PDF (headings + tables + reading order)
    text_bundle = docs.process_upload(
        filename="report.pdf",
        content_type="application/pdf",
        raw_bytes=_make_pdf_bytes("text_multipage"),
    )
    assert text_bundle["document"]["page_count"] == 2
    p1, p2 = text_bundle["pages"]
    assert p1["extraction_method"] == "pdf_text"
    assert "Quarterly Engineering Report" in p1["headings"]
    assert "Latency" in p1["text"]
    assert p2["extraction_method"] == "pdf_text"
    assert "Page Two Continuation Notes" in p2["text"]

    # 2. Scanned PDF
    scanned_bundle = docs.process_upload(
        filename="scanned.pdf",
        content_type="application/pdf",
        raw_bytes=_make_pdf_bytes("scanned"),
    )
    assert scanned_bundle["pages"][0]["extraction_method"] == "ocr"
    assert "98421" in scanned_bundle["pages"][0]["text"]

    # 3. Mixed PDF (selectable text + embedded raster OCR)
    mixed_bundle = docs.process_upload(
        filename="mixed.pdf",
        content_type="application/pdf",
        raw_bytes=_make_pdf_bytes("mixed"),
    )
    assert mixed_bundle["pages"][1]["extraction_method"] == "mixed"
    assert "Selectable Header Invoice Summary" in mixed_bundle["pages"][1]["text"]
    assert "420" in mixed_bundle["pages"][1]["text"]

    # 4. Invalid spoofed upload & oversized size/pages rejected cleanly
    with pytest.raises(DocumentValidationError):
        docs.process_upload(
            filename="evil.pdf",
            content_type="application/pdf",
            raw_bytes=b"MZ\x90\x00not a real pdf",
        )
    with pytest.raises(DocumentValidationError):
        docs.process_upload(
            filename="huge.pdf",
            content_type="application/pdf",
            raw_bytes=b"%PDF-" + b"x" * 1_300_000,
        )
    with pytest.raises(DocumentValidationError):
        docs.process_upload(
            filename="many.pdf",
            content_type="application/pdf",
            raw_bytes=_make_pdf_bytes("oversized_pages"),
        )

    # 5. Deletion removes record and files from disk
    doc_id = text_bundle["document"]["id"]
    assert docs.delete_document(doc_id) is True
    with pytest.raises(DocumentValidationError):
        docs.get_document_bundle(doc_id)


@pytest.mark.asyncio
async def test_document_analyzer_privacy_qa_and_ocr_tool_permissions(
    tmp_path: Path, real_ocr: OcrService
) -> None:
    docs = DocumentService(tmp_path, real_ocr)
    bundle = docs.process_upload(
        filename="brief.pdf",
        content_type="application/pdf",
        raw_bytes=_make_pdf_bytes("text_multipage"),
    )

    called_prompts: list[str] = []

    async def _fake_chat(messages, **_kwargs):
        called_prompts.append(messages[-1]["content"])
        return ("Observed: Latency 1120 ms (Page 1).\nInterpretation: Nominal.", "fake-groq")

    fake_groq = SimpleNamespace(is_configured=True, chat_completion=_fake_chat)
    analyzer = DocumentAnalyzer(fake_groq)  # type: ignore[arg-type]

    # Upload alone never contacted Groq
    assert called_prompts == []

    rec = docs.get_record(bundle["document"]["id"])
    pages = docs.get_pages(bundle["document"]["id"])
    out = await analyzer.analyze(rec, pages, task="qa", question="What was the latency?")
    assert out.success is True
    assert "1120 ms" in out.answer
    assert "What was the latency?" in called_prompts[0]

    # IntentRecognizer + ToolRegistry permission enforcement for ocr_extract
    recognizer = IntentRecognizer()
    intent_res = await recognizer.recognize("Extract text from my screen")
    assert intent_res.intent == IntentType.OCR

    shot_bytes = _render_text_image_bytes(["SCREEN TERMINAL OUTPUT", "BUILD PASSED"])
    img = Image.open(io.BytesIO(shot_bytes))
    shots = ScreenshotService(
        tmp_path,
        grabber=lambda *_a: img,
        monitors_fn=lambda: [MonitorBounds(0, 0, 0, img.width, img.height, True)],
    )
    perms = PermissionManager()
    reg = build_default_tool_registry(perms, screenshot_service=shots, ocr_service=real_ocr)

    with pytest.raises(PermissionDeniedError):
        await reg.execute("ocr_extract", {"mode": "full"}, user_confirmed=False)

    ok_res = await reg.execute("ocr_extract", {"mode": "full"}, user_confirmed=True)
    assert ok_res.success is True
    assert "BUILD PASSED" in ok_res.message.upper()
