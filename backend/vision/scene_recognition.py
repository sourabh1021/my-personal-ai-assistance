"""Local pretrained Places365 scene recognition service via ONNX Runtime."""

from __future__ import annotations

import io
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

from vision.object_detection import DevicePreference, ObjectDetectionError, resolve_ort_providers

logger = logging.getLogger("jarvis.vision.scene_recognition")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class SceneRecognitionError(RuntimeError):
    """Raised when Places365 scene inference fails or image payload is unreadable."""


@dataclass(frozen=True, slots=True)
class SceneCandidate:
    """Single predicted scene category with softmax probability."""

    category: str
    raw_label: str
    confidence: float


@dataclass(slots=True)
class SceneRecognitionResult:
    """Structured scene classification output separate from object detection and VLM."""

    success: bool
    primary_scene: str
    raw_label: str
    confidence: float | None
    uncertain: bool
    secondary_categories: list[SceneCandidate] = field(default_factory=list)
    explanation: str = ""
    model_name: str = "resnet18_places365"
    execution_provider: str = ""
    inference_ms: float = 0.0
    error_code: str | None = None
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "primary_scene": self.primary_scene,
            "raw_label": self.raw_label,
            "confidence": round(self.confidence, 4) if self.confidence is not None else None,
            "uncertain": self.uncertain,
            "secondary_categories": [asdict(c) for c in self.secondary_categories],
            "explanation": self.explanation,
            "model_name": self.model_name,
            "execution_provider": self.execution_provider,
            "inference_ms": round(self.inference_ms, 2),
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


def load_places365_labels(path: Path) -> list[tuple[str, str]]:
    """Parse official 'categories_places365.txt' entries into (pretty_name, raw_slug)."""
    if not path.exists():
        return []
    parsed: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if not clean:
            continue
        raw_path = clean.split()[0]
        parts = [p for p in raw_path.split("/") if p]
        slug = parts[1:] if len(parts) > 1 else parts
        pretty = " ".join(slug).replace("_", " ").title()
        parsed.append((pretty, raw_path))
    return parsed


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(np.clip(shifted, -50.0, 50.0))
    denom = float(np.sum(exps))
    return exps / (denom if denom > 0.0 else 1.0)


class SceneRecognitionService:
    """Lazy-loaded local ResNet18-Places365 ONNX classifier covering 365 scene categories."""

    MODEL_NAME = "resnet18_places365"
    MODEL_LICENSE = "MIT / CSAIL Places365"

    def __init__(
        self,
        models_dir: Path,
        *,
        default_device: DevicePreference = "auto",
        runner: Callable[[np.ndarray, str], tuple[np.ndarray, str]] | None = None,
    ) -> None:
        self._models_dir = models_dir.resolve()
        self._model_path = self._models_dir / "resnet18_places365.onnx"
        self._labels_path = self._models_dir / "categories_places365.txt"
        self._default_device: DevicePreference = default_device
        self._runner = runner
        self._session_lock = threading.Lock()
        self._sessions: dict[str, tuple[ort.InferenceSession, str, str]] = {}
        self._labels = load_places365_labels(self._labels_path)

    @property
    def model_available(self) -> bool:
        return self._runner is not None or (
            self._model_path.exists() and len(self._labels) == 365
        )

    def status(self) -> dict[str, Any]:
        return {
            "model_name": self.MODEL_NAME,
            "model_license": self.MODEL_LICENSE,
            "model_available": self.model_available,
            "category_count": len(self._labels),
            "default_device": self._default_device,
        }

    def _get_or_create_session(
        self, device: DevicePreference
    ) -> tuple[ort.InferenceSession, str, str]:
        with self._session_lock:
            cached = self._sessions.get(device)
            if cached is not None:
                return cached
            if not self._model_path.exists() or len(self._labels) == 0:
                raise SceneRecognitionError(
                    "Places365 scene model or categories file is unavailable."
                )
            try:
                providers, _ = resolve_ort_providers(device)
            except ObjectDetectionError as exc:
                raise SceneRecognitionError(str(exc)) from exc

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(self._model_path), opts, providers=providers)
            active_list = session.get_providers()
            active = active_list[0] if active_list else "CPUExecutionProvider"
            if device == "gpu" and active not in ("DmlExecutionProvider", "CUDAExecutionProvider"):
                raise SceneRecognitionError(
                    f"GPU execution requested for scene model, but session used {active}."
                )
            entry = (session, session.get_inputs()[0].name, active)
            self._sessions[device] = entry
            return entry

    def _preprocess_scene(self, image_bytes: bytes) -> np.ndarray:
        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise SceneRecognitionError(f"Unreadable image for scene recognition: {exc}") from exc

        # Standard Places365 resize shortest edge -> 256, center crop 224x224
        short = min(rgb.width, rgb.height)
        scale = 256.0 / float(max(1, short))
        resized = rgb.resize(
            (max(224, int(round(rgb.width * scale))), max(224, int(round(rgb.height * scale)))),
            Image.Resampling.BILINEAR,
        )
        left = (resized.width - 224) // 2
        top = (resized.height - 224) // 2
        cropped = resized.crop((left, top, left + 224, top + 224))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0
        chw = arr.transpose(2, 0, 1)[None, ...]
        normalized = (chw - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(normalized, dtype=np.float32)

    def classify_bytes(
        self,
        image_bytes: bytes,
        *,
        device: DevicePreference | None = None,
        top_k: int = 5,
    ) -> SceneRecognitionResult:
        """Predict top scene categories using local Places365 ONNX classification."""
        req_device: DevicePreference = device or self._default_device
        if not self.model_available:
            return SceneRecognitionResult(
                success=False,
                primary_scene="Unavailable",
                raw_label="",
                confidence=None,
                uncertain=True,
                explanation=(
                    "Places365 scene model or category list is missing; no scene category invented."
                ),
                error_code="model_missing",
                error_message="Places365 scene classification model is not installed.",
            )

        tensor = self._preprocess_scene(image_bytes)
        t0 = time.perf_counter()
        if self._runner is not None:
            logits, exec_provider = self._runner(tensor, req_device)
        else:
            session, input_name, exec_provider = self._get_or_create_session(req_device)
            logits = session.run(None, {input_name: tensor})[0]
        inference_ms = (time.perf_counter() - t0) * 1000.0

        flat_logits = logits[0] if logits.ndim == 2 else logits
        probs = _softmax(flat_logits)
        top_indices = np.argsort(probs)[::-1][: max(1, min(10, top_k))]

        candidates: list[SceneCandidate] = []
        for idx in top_indices:
            cidx = int(idx)
            if cidx < len(self._labels):
                pretty, raw_slug = self._labels[cidx]
            else:
                pretty, raw_slug = f"Scene #{cidx}", str(cidx)
            candidates.append(
                SceneCandidate(
                    category=pretty,
                    raw_label=raw_slug,
                    confidence=round(float(probs[cidx]), 4),
                )
            )

        best = candidates[0]
        uncertain = best.confidence < 0.22
        explanation = (
            f"Low confidence ({best.confidence * 100:.1f}%) — scene may be synthetic, "
            f"abstract, or occluded; closest match is {best.category}."
            if uncertain
            else f"Places365 classified the overall setting as {best.category} "
            f"({best.confidence * 100:.1f}% confidence)."
        )
        return SceneRecognitionResult(
            success=True,
            primary_scene=best.category,
            raw_label=best.raw_label,
            confidence=best.confidence,
            uncertain=uncertain,
            secondary_categories=candidates[1:],
            explanation=explanation,
            model_name=self.MODEL_NAME,
            execution_provider=exec_provider,
            inference_ms=round(inference_ms, 2),
        )
