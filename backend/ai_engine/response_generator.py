"""Generates concise natural-language responses from tool outputs or AI errors."""

import re

from ai_engine.groq_client import AIServiceError
from ai_engine.tool_registry import ToolOutput


def _strip_markdown_for_speech(text: str, max_chars: int | None = None) -> str:
    """Clean Markdown formatting into natural, complete sentences safe for UTF-8 TTS."""
    cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", text)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*\s*[\s\S]*?```", " code example shown on screen ", cleaned)
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"(^|\n)\s*(\d+)\.\s+", r"\1\2: ", cleaned)
    cleaned = re.sub(r"[*_~#>|]", " ", cleaned)
    cleaned = re.sub(r"[\U00010000-\U0010FFFF\uD800-\uDFFF]", "", cleaned)
    cleaned = cleaned.encode("utf-8", errors="ignore").decode("utf-8")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_chars is None or len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars]
    last_end = max(clipped.rfind(". "), clipped.rfind("! "), clipped.rfind("? "))
    if last_end > 90:
        return clipped[: last_end + 1].strip()
    return clipped.rsplit(" ", 1)[0].rstrip(",;:") + "."


class ResponseGenerator:
    """Formats verified tool execution outputs and AI errors honestly."""

    def from_tool_output(self, tool_name: str, output: ToolOutput) -> str:
        """Convert a ToolOutput into a detailed transcript response."""
        return output.message

    def to_spoken_summary(
        self, tool_name: str, output: ToolOutput, fallback_text: str = ""
    ) -> str:
        """Build a concise, natural spoken summary suitable for TTS playback."""
        text = (fallback_text or output.message).strip()
        if not output.success:
            return _strip_markdown_for_speech(text, max_chars=300)

        if tool_name == "ocr_extract":
            ocr = output.data.get("ocr") if isinstance(output.data, dict) else None
            if isinstance(ocr, dict):
                word_count = int(ocr.get("word_count") or 0)
                raw_txt = str(ocr.get("text") or "").strip()
                if word_count == 0 or not raw_txt:
                    return "No readable text was found."
                snippet = _strip_markdown_for_speech(raw_txt, max_chars=180)
                return (
                    f"I extracted {word_count} words of text. "
                    f"It reads: {snippet} The full text is shown in your transcript."
                )

        if tool_name == "object_detect":
            counts = (
                output.data.get("counts_by_class")
                if isinstance(output.data, dict)
                else None
            )
            if isinstance(counts, dict) and counts:
                parts = [
                    f"{cnt} {cls}" if int(cnt) == 1 else f"{cnt} {cls}s"
                    for cls, cnt in sorted(counts.items())
                ]
                joined = (
                    ", ".join(parts[:-1]) + f", and {parts[-1]}"
                    if len(parts) > 1
                    else parts[0]
                )
                return f"I can see {joined} in the image."
            total = int(output.data.get("total_count", 0)) if isinstance(output.data, dict) else 0
            return f"Detected {total} objects in the image."

        if tool_name == "object_count":
            if isinstance(output.data, dict):
                total = int(output.data.get("total_count", 0))
                filt = output.data.get("class_filter") or []
                label = str(filt[0]) if filt else "matching item"
                noun = label if total == 1 else f"{label}s"
                return f"Counted {total} {noun} in the image."

        if tool_name == "scene_recognize" and isinstance(output.data, dict):
            primary = str(output.data.get("primary_scene") or "").strip()
            if primary:
                return f"The scene appears to be {primary}."

        if tool_name == "face_detect" and isinstance(output.data, dict):
            count = int(output.data.get("face_count", 0))
            if count == 0:
                return "Webcam is active, and no faces are currently visible."
            noun = "face" if count == 1 else "faces"
            return f"I can see {count} {noun} in front of the camera."

        if tool_name == "visual_context_retrieve" and isinstance(output.data, dict):
            item = output.data.get("item")
            if isinstance(item, dict):
                label = str(item.get("title") or item.get("source_type") or "recent visual")
                details: list[str] = [f"The last visual from this session is {label}."]
                if item.get("analysis_summary"):
                    details.append(
                        _strip_markdown_for_speech(str(item["analysis_summary"]), max_chars=240)
                    )
                elif item.get("ocr_summary"):
                    ocr_snip = _strip_markdown_for_speech(str(item["ocr_summary"]), max_chars=160)
                    details.append(f"Extracted text starts with: {ocr_snip}")
                if item.get("object_summary"):
                    details.append(f"Detected objects: {item['object_summary']}.")
                if item.get("scene_category"):
                    details.append(f"The scene appears to be {item['scene_category']}.")
                return " ".join(details).strip()

        if tool_name in {
            "image_analyze",
            "image_describe",
            "image_question_answer",
            "image_compare",
            "document_analyze",
            "visual_context_compare",
        }:
            return _strip_markdown_for_speech(text, max_chars=None)

        return _strip_markdown_for_speech(text, max_chars=None)

    def from_permission_denial(self, tool_name: str, reason: str) -> str:
        """Explain why an action was blocked or awaits confirmation."""
        return f"Action '{tool_name}' was not executed: {reason}"

    def from_voice_permission_request(self, tool_name: str, _reason: str) -> str:
        """Generate a concise spoken confirmation prompt for blocked sensitive vision actions."""
        label_map = {
            "screenshot_capture": "Screen capture",
            "image_analyze": "Screen capture and visual analysis",
            "ocr_extract": "Screen OCR extraction",
            "camera_capture": "Webcam activation",
            "image_describe": "Cloud image analysis",
            "image_question_answer": "Cloud visual question answering",
            "image_compare": "Cloud image comparison",
            "visual_context_compare": "Cloud visual comparison",
            "document_analyze": "Cloud document analysis",
            "visual_memory_save": "Saving visual memory permanently",
        }
        action_label = label_map.get(tool_name, tool_name.replace("_", " "))
        return (
            f"{action_label} requires your confirmation. "
            "Say confirm to proceed once, or click Allow Once in the window."
        )

    def from_ai_error(self, error: AIServiceError) -> str:
        """Return an honest, user-friendly explanation of a Groq API error."""
        if error.error_code == "not_configured":
            return (
                "Groq AI is not configured yet. Please add your GROQ_API_KEY in `.env` "
                "and restart or re-verify AI connection."
            )
        return f"AI service unavailable ({error.error_code}): {error}"
