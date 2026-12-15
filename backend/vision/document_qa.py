"""Explicit cloud-opt-in Groq document understanding separated from raw OCR text."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from ai_engine.groq_client import AIServiceError, GroqClient
from vision.documents import DocumentPageResult, DocumentRecord

logger = logging.getLogger("jarvis.vision.document_qa")

MAX_DOC_PROMPT_CHARS = 14_000

DocumentTaskType = Literal[
    "summarize",
    "key_points",
    "entities_dates",
    "topics",
    "tables_numbers",
    "structured",
    "qa",
]

TASK_INSTRUCTIONS: dict[DocumentTaskType, str] = {
    "summarize": (
        "Provide a clear, accurate executive summary grounded strictly in the extracted pages."
    ),
    "key_points": (
        "Extract the most important bulleted key points with exact page citations."
    ),
    "entities_dates": (
        "List important names, organizations, dates, deadlines, amounts, and identifiers found."
    ),
    "topics": (
        "Identify the primary topics and sections covered across the document."
    ),
    "tables_numbers": (
        "Explain any tables, numerical metrics, calculations, or trends observed."
    ),
    "structured": (
        "Produce structured sections (Document Type, Key Facts, Action Items, Metrics/Tables)."
    ),
    "qa": "Answer the user's specific question directly using only evidence from the document.",
}


@dataclass(slots=True)
class DocumentAnalysisOutput:
    """Grounded AI answer distinguishing extracted source text from interpretation."""

    success: bool
    answer: str
    task: DocumentTaskType
    model_used: str | None = None
    error_code: str | None = None
    error_message: str = ""
    sent_chars: int = 0
    truncated: bool = False


class DocumentAnalyzer:
    """Runs Groq understanding strictly when explicitly triggered by the user."""

    def __init__(self, groq_client: GroqClient) -> None:
        self._groq = groq_client

    async def analyze(
        self,
        record: DocumentRecord,
        pages: list[DocumentPageResult],
        *,
        task: DocumentTaskType = "summarize",
        question: str = "",
    ) -> DocumentAnalysisOutput:
        """Send extracted document text to Groq only when requested, preserving citations."""
        if not self._groq.is_configured:
            return DocumentAnalysisOutput(
                success=False,
                answer="",
                task=task,
                error_code="not_configured",
                error_message="Groq API key is not configured for document understanding.",
            )

        assembled_parts: list[str] = []
        used_chars = 0
        truncated = False
        for page in pages:
            page_text = (page.text or "").strip() or "[No readable text extracted on this page]"
            block = (
                f"[Page {page.page_number} | source={page.extraction_method} | "
                f"ocr_confidence={page.mean_confidence:.1f}%]\n{page_text}"
            )
            if used_chars + len(block) > MAX_DOC_PROMPT_CHARS:
                remaining = max(0, MAX_DOC_PROMPT_CHARS - used_chars)
                if remaining > 200:
                    assembled_parts.append(block[:remaining] + "\n...[truncated]")
                    used_chars += remaining
                truncated = True
                break
            assembled_parts.append(block)
            used_chars += len(block)

        context_text = "\n\n".join(assembled_parts)
        if not context_text.strip():
            return DocumentAnalysisOutput(
                success=False,
                answer="",
                task=task,
                error_code="empty_document",
                error_message="This document contains no extracted text to analyze.",
            )

        system_prompt = (
            "You are JARVIS AI 3.0 Document Intelligence. Analyze the extracted document text "
            "accurately and cite page numbers like (Page 1). Always format your response into two "
            "explicit sections:\n"
            "1. **Observed Extracted Content**: direct facts, quotes, dates, headings, or table "
            "values actually present in the text.\n"
            "2. **AI Interpretation & Summary**: concise synthesis or answer derived from those "
            "facts.\n"
            "Never invent content not present in the extracted text, and note if OCR confidence is "
            "low (<60%)."
        )
        task_instruction = TASK_INSTRUCTIONS.get(task, TASK_INSTRUCTIONS["qa"])
        user_msg = (
            f"Document: {record.filename} ({record.page_count} page(s), "
            f"type={record.source_type})\n"
            f"Task: {task_instruction}\n"
            + (f"User Question: {question.strip()}\n" if question.strip() else "")
            + f"\n--- EXTRACTED DOCUMENT CONTENT ---\n{context_text}"
        )

        try:
            answer, model_used = await self._groq.chat_completion(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.2,
                max_tokens=900,
            )
            return DocumentAnalysisOutput(
                success=True,
                answer=answer,
                task=task,
                model_used=model_used,
                sent_chars=len(context_text),
                truncated=truncated,
            )
        except AIServiceError as exc:
            return DocumentAnalysisOutput(
                success=False,
                answer="",
                task=task,
                error_code=exc.error_code,
                error_message=str(exc),
                sent_chars=len(context_text),
                truncated=truncated,
            )
