"""Local OCR service powered by the configured Tesseract installation and OpenCV preprocessing."""

from __future__ import annotations

import io
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps, UnidentifiedImageError
from pytesseract import Output, TesseractError

logger = logging.getLogger("jarvis.vision.ocr")

MAX_OCR_IMAGE_EDGE = 3200


class OcrError(RuntimeError):
    """Raised when Tesseract binary is unavailable or OCR input cannot be decoded."""


@dataclass(frozen=True, slots=True)
class OcrWordBox:
    """Single recognized word with coordinates and Tesseract confidence (0-100)."""

    text: str
    confidence: float
    left: int
    top: int
    width: int
    height: int
    block_num: int
    line_num: int


@dataclass(frozen=True, slots=True)
class OcrPreprocessInfo:
    """Audit details describing image preprocessing applied prior to Tesseract OCR."""

    applied_steps: list[str]
    osd_rotation_deg: int
    deskew_angle_deg: float
    processed_width: int
    processed_height: int


@dataclass(slots=True)
class OcrResult:
    """Structured output returned from local Tesseract OCR."""

    text: str
    language: str
    mean_confidence: float
    word_count: int
    low_confidence_count: int
    words: list[OcrWordBox] = field(default_factory=list)
    preprocess: OcrPreprocessInfo | None = None
    warnings: list[str] = field(default_factory=list)
    width: int = 0
    height: int = 0

    def to_dict(self, *, include_words: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": self.text,
            "language": self.language,
            "mean_confidence": round(self.mean_confidence, 2),
            "word_count": self.word_count,
            "low_confidence_count": self.low_confidence_count,
            "preprocess": asdict(self.preprocess) if self.preprocess else None,
            "warnings": list(self.warnings),
            "width": self.width,
            "height": self.height,
        }
        if include_words:
            payload["words"] = [asdict(w) for w in self.words]
        return payload


class OcrService:
    """Local Tesseract wrapper with rotation, denoising, contrast, and deskew preprocessing."""

    def __init__(self, tesseract_cmd: Path | None) -> None:
        self._tesseract_cmd = tesseract_cmd
        self._configure_pytesseract()

    def _configure_pytesseract(self) -> None:
        if self._tesseract_cmd is not None:
            pytesseract.pytesseract.tesseract_cmd = str(self._tesseract_cmd)

    @property
    def is_available(self) -> bool:
        return self._tesseract_cmd is not None and self._tesseract_cmd.exists()

    def available_languages(self) -> list[str]:
        """List installed Tesseract language packs, excluding auxiliary 'osd' unless needed."""
        if not self.is_available:
            return []
        self._configure_pytesseract()
        try:
            langs = [lang.strip() for lang in pytesseract.get_languages(config="") if lang.strip()]
            return sorted(lang for lang in langs if lang != "osd") or ["eng"]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to list Tesseract languages: %s", exc)
            return ["eng"]

    def _detect_osd_rotation(self, gray: np.ndarray) -> tuple[int, float]:
        """Detect coarse 0/90/180/270 orientation and confidence via Tesseract OSD."""
        h, w = gray.shape[:2]
        if h < 120 or w < 120:
            return 0, 0.0
        try:
            osd = pytesseract.image_to_osd(gray, output_type=Output.DICT)
            rotate = int(osd.get("rotate", 0) or 0)
            conf = float(osd.get("orientation_conf", 0.0) or 0.0)
            if rotate in (90, 180, 270):
                return rotate, conf
        except (TesseractError, ValueError, RuntimeError):
            return 0, 0.0
        return 0, 0.0

    @staticmethod
    def _rotate_gray(gray: np.ndarray, deg: int) -> np.ndarray:
        if deg == 90:
            return cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
        if deg == 180:
            return cv2.rotate(gray, cv2.ROTATE_180)
        if deg == 270:
            return cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return gray

    @staticmethod
    def _has_vertical_lines(gray: np.ndarray) -> bool:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        row_var = float(np.var(binary.mean(axis=1)))
        col_var = float(np.var(binary.mean(axis=0)))
        return col_var > row_var * 1.25

    def _estimate_skew_angle(self, gray: np.ndarray) -> float:
        """Estimate fine skew angle within +-20 degrees using foreground text bounding rect."""
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        coords = cv2.findNonZero(thresh)
        if coords is None or len(coords) < 40:
            return 0.0
        # Ignore border artifacts if almost entire image is ink
        ink_ratio = float(len(coords)) / float(gray.shape[0] * gray.shape[1])
        if ink_ratio > 0.65 or ink_ratio < 0.001:
            return 0.0
        rect = cv2.minAreaRect(coords)
        (_, _), (rw, rh), angle = rect
        if rw < 10 or rh < 10:
            return 0.0
        if angle < -45.0:
            angle = 90.0 + angle
        elif angle > 45.0:
            angle = angle - 90.0
        if abs(angle) < 0.6 or abs(angle) > 20.0:
            return 0.0
        return float(angle)

    def preprocess_image(
        self,
        pil_img: Image.Image,
        *,
        auto_rotate: bool = True,
        denoise: bool = True,
        enhance_contrast: bool = True,
        deskew: bool = True,
    ) -> tuple[np.ndarray, OcrPreprocessInfo]:
        """Normalize orientation, upscale small text, denoise, enhance contrast, and deskew."""
        applied: list[str] = []
        rgb = np.array(pil_img.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        h, w = gray.shape[:2]
        if max(h, w) > MAX_OCR_IMAGE_EDGE:
            scale = MAX_OCR_IMAGE_EDGE / float(max(h, w))
            gray = cv2.resize(
                gray,
                (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            applied.append("downscale")
        elif min(h, w) >= 20 and max(h, w) < 1000:
            scale = min(2.5, 1200.0 / float(max(h, w)))
            gray = cv2.resize(
                gray,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
            applied.append("upscale")

        osd_rot = 0
        osd_hint = 0
        if auto_rotate and self.is_available:
            detected_rot, detected_conf = self._detect_osd_rotation(gray)
            if detected_rot in (90, 180, 270) and detected_conf >= 1.5:
                osd_rot = detected_rot
                gray = self._rotate_gray(gray, osd_rot)
                applied.append(f"rotate_{osd_rot}")
            elif detected_rot in (90, 180, 270):
                osd_hint = detected_rot

        if denoise:
            if gray.shape[0] * gray.shape[1] <= 2_500_000:
                gray = cv2.bilateralFilter(gray, d=5, sigmaColor=40, sigmaSpace=40)
            else:
                gray = cv2.medianBlur(gray, 3)
            applied.append("denoise")

        if enhance_contrast:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            applied.append("clahe_contrast")

        deskew_angle = 0.0
        if deskew:
            deskew_angle = self._estimate_skew_angle(gray)
            if abs(deskew_angle) >= 0.6:
                gh, gw = gray.shape[:2]
                center = (gw / 2.0, gh / 2.0)
                rot_mat = cv2.getRotationMatrix2D(center, deskew_angle, 1.0)
                gray = cv2.warpAffine(
                    gray,
                    rot_mat,
                    (gw, gh),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                applied.append("deskew")

        if osd_hint:
            applied.append(f"osd_hint_{osd_hint}")

        return gray, OcrPreprocessInfo(
            applied_steps=applied,
            osd_rotation_deg=osd_rot,
            deskew_angle_deg=round(deskew_angle, 2),
            processed_width=int(gray.shape[1]),
            processed_height=int(gray.shape[0]),
        )

    def extract_from_bytes(
        self,
        image_bytes: bytes,
        *,
        language: str = "eng",
        preprocess: bool = True,
        auto_rotate: bool = True,
        region: tuple[int, int, int, int] | None = None,
    ) -> OcrResult:
        """Run local Tesseract OCR on image bytes, keeping low-confidence tokens and coordinates."""
        if not self.is_available:
            raise OcrError(
                "Tesseract OCR executable is not available. Configure TESSERACT_CMD in .env."
            )
        self._configure_pytesseract()

        lang = re.sub(r"[^a-zA-Z0-9_+]", "", language.strip()) or "eng"
        available = self.available_languages()
        for part in lang.split("+"):
            if available and part not in available:
                raise OcrError(
                    f"OCR language '{part}' is not installed. Available: {', '.join(available)}"
                )

        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                pil_img = ImageOps.exif_transpose(opened).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise OcrError(f"Unreadable or corrupted image data: {exc}") from exc

        orig_w, orig_h = pil_img.size
        if orig_w < 8 or orig_h < 8:
            return OcrResult(
                text="",
                language=lang,
                mean_confidence=0.0,
                word_count=0,
                low_confidence_count=0,
                warnings=["Image is too small to contain readable text."],
                width=orig_w,
                height=orig_h,
            )

        if region is not None:
            rx, ry, rw, rh = region
            left = max(0, min(orig_w - 1, rx))
            top = max(0, min(orig_h - 1, ry))
            right = max(left + 1, min(orig_w, left + max(1, rw)))
            bottom = max(top + 1, min(orig_h, top + max(1, rh)))
            pil_img = pil_img.crop((left, top, right, bottom))

        crop_w, crop_h = pil_img.size
        if preprocess:
            ocr_input, prep_info = self.preprocess_image(pil_img, auto_rotate=auto_rotate)
        else:
            ocr_input = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
            prep_info = OcrPreprocessInfo(
                applied_steps=[],
                osd_rotation_deg=0,
                deskew_angle_deg=0.0,
                processed_width=crop_w,
                processed_height=crop_h,
            )

        # Reject near-uniform empty canvas cleanly without false confidence
        if float(np.std(ocr_input)) < 1.5:
            return OcrResult(
                text="",
                language=lang,
                mean_confidence=0.0,
                word_count=0,
                low_confidence_count=0,
                preprocess=prep_info,
                warnings=["No visible text contrast detected (blank or uniform image)."],
                width=crop_w,
                height=crop_h,
            )

        res = self._run_tesseract_pass(
            ocr_input, lang=lang, prep_info=prep_info, w=crop_w, h=crop_h
        )

        # If initial pass has weak confidence on rotated/vertical text, verify candidate orientation
        if auto_rotate and prep_info.osd_rotation_deg == 0 and res.mean_confidence < 58.0:
            hint_steps = [s for s in prep_info.applied_steps if s.startswith("osd_hint_")]
            candidates: list[int] = []
            if hint_steps:
                candidates.append(int(hint_steps[0].removeprefix("osd_hint_")))
            elif self._has_vertical_lines(ocr_input):
                candidates.extend([90, 270])

            for cand_deg in candidates:
                rotated_arr = self._rotate_gray(ocr_input, cand_deg)
                cand_prep = OcrPreprocessInfo(
                    applied_steps=[*prep_info.applied_steps, f"fallback_rotate_{cand_deg}"],
                    osd_rotation_deg=cand_deg,
                    deskew_angle_deg=prep_info.deskew_angle_deg,
                    processed_width=int(rotated_arr.shape[1]),
                    processed_height=int(rotated_arr.shape[0]),
                )
                cand_res = self._run_tesseract_pass(
                    rotated_arr, lang=lang, prep_info=cand_prep, w=crop_w, h=crop_h
                )
                if (
                    cand_res.word_count > 0
                    and cand_res.mean_confidence > res.mean_confidence + 10.0
                ):
                    res = cand_res
                    break

        return res

    def _run_tesseract_pass(
        self,
        ocr_input: np.ndarray,
        *,
        lang: str,
        prep_info: OcrPreprocessInfo,
        w: int,
        h: int,
    ) -> OcrResult:
        try:
            data = pytesseract.image_to_data(
                ocr_input,
                lang=lang,
                config="--psm 3",
                output_type=Output.DICT,
            )
        except TesseractError as exc:
            raise OcrError(f"Tesseract OCR execution failed: {exc}") from exc

        words: list[OcrWordBox] = []
        lines_map: dict[tuple[int, int, int], list[str]] = {}
        confs: list[float] = []
        low_conf_count = 0

        total = len(data.get("text", []))
        for idx in range(total):
            token = str(data["text"][idx] or "").strip()
            if not token:
                continue
            raw_conf = data["conf"][idx]
            try:
                conf = float(raw_conf)
            except (TypeError, ValueError):
                conf = 0.0
            if conf < 0:
                conf = 0.0
            if conf < 60.0:
                low_conf_count += 1
            confs.append(conf)
            blk = int(data["block_num"][idx])
            par = int(data["par_num"][idx])
            line_num = int(data["line_num"][idx])
            words.append(
                OcrWordBox(
                    text=token,
                    confidence=round(conf, 2),
                    left=int(data["left"][idx]),
                    top=int(data["top"][idx]),
                    width=int(data["width"][idx]),
                    height=int(data["height"][idx]),
                    block_num=blk,
                    line_num=line_num,
                )
            )
            lines_map.setdefault((blk, par, line_num), []).append(token)

        reconstructed_lines: list[str] = []
        prev_block: tuple[int, int] | None = None
        for key in sorted(lines_map.keys()):
            blk_par = (key[0], key[1])
            if prev_block is not None and blk_par != prev_block:
                reconstructed_lines.append("")
            reconstructed_lines.append(" ".join(lines_map[key]))
            prev_block = blk_par

        extracted_text = "\n".join(reconstructed_lines).strip()
        mean_conf = sum(confs) / len(confs) if confs else 0.0
        warnings: list[str] = []
        if not extracted_text:
            warnings.append("No readable text detected in image.")
        elif mean_conf < 60.0:
            warnings.append(
                f"Low overall OCR confidence ({mean_conf:.1f}%). Review extracted text carefully."
            )
        elif low_conf_count > 0:
            warnings.append(
                f"{low_conf_count} word(s) had low OCR confidence (<60%) and were retained."
            )

        return OcrResult(
            text=extracted_text,
            language=lang,
            mean_confidence=round(mean_conf, 2),
            word_count=len(words),
            low_confidence_count=low_conf_count,
            words=words,
            preprocess=prep_info,
            warnings=warnings,
            width=w,
            height=h,
        )
