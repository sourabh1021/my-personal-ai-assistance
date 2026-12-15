"""Local pretrained YOLOX-S object detection with DirectML GPU and CPU ONNX Runtime."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger("jarvis.vision.object_detection")

DET_ID_RE = re.compile(r"^[a-f0-9-]{8,40}$")
MAX_DET_HISTORY = 30
DEFAULT_INPUT_SIZE = 640
NMS_IOU_THRESHOLD = 0.45
COORDINATE_CONVENTION = "xyxy_pixels_top_left"

DevicePreference = Literal["auto", "gpu", "cpu"]

# High-contrast palette cycled cleanly by COCO class ID
BOX_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (235, 206, 20),
    (80, 210, 120),
    (40, 175, 255),
    (210, 130, 250),
    (255, 195, 70),
    (120, 240, 220),
    (250, 140, 90),
    (180, 230, 100),
)


class ObjectDetectionError(RuntimeError):
    """Raised when object detection configuration, model files, or image data fail."""


@dataclass(frozen=True, slots=True)
class DetectedBox:
    """Single detected object using top-left xyxy pixel coordinates."""

    object_index: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[int]
    width: int
    height: int
    normalized_xyxy: list[float]


@dataclass(slots=True)
class DetectionRecord:
    """Stored detection output (never exposes OS filesystem paths)."""

    id: str
    annotated_filename: str
    source_name: str
    model_name: str
    coordinate_convention: str
    requested_device: str
    execution_provider: str
    confidence_threshold: float
    image_width: int
    image_height: int
    total_count: int
    counts_by_class: dict[str, int]
    detections: list[DetectedBox]
    inference_ms: float
    class_filter: list[str]
    created_at: str
    input_sha256_prefix: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_name": self.source_name,
            "model_name": self.model_name,
            "coordinate_convention": self.coordinate_convention,
            "requested_device": self.requested_device,
            "execution_provider": self.execution_provider,
            "confidence_threshold": self.confidence_threshold,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "total_count": self.total_count,
            "counts_by_class": dict(self.counts_by_class),
            "detections": [asdict(d) for d in self.detections],
            "inference_ms": round(self.inference_ms, 2),
            "class_filter": list(self.class_filter),
            "created_at": self.created_at,
            "preview_url": f"/api/vision/detection/{self.id}/preview",
        }


def resolve_ort_providers(device: DevicePreference) -> tuple[list[str], str]:
    """Select ONNX Runtime providers strictly honoring explicit GPU vs CPU preference."""
    available = list(ort.get_available_providers())
    gpu_candidates = [
        p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in available
    ]

    if device == "cpu":
        return ["CPUExecutionProvider"], "CPUExecutionProvider"
    if device == "gpu":
        if not gpu_candidates:
            raise ObjectDetectionError(
                "GPU execution was requested, but no DirectML or CUDA ONNX provider "
                f"is available (found: {', '.join(available) or 'none'})."
            )
        chosen = [gpu_candidates[0], "CPUExecutionProvider"]
        return chosen, gpu_candidates[0]

    # auto: prefer GPU if present, otherwise CPU
    if gpu_candidates:
        return [gpu_candidates[0], "CPUExecutionProvider"], gpu_candidates[0]
    if "CPUExecutionProvider" in available:
        return ["CPUExecutionProvider"], "CPUExecutionProvider"
    raise ObjectDetectionError("No usable ONNX Runtime execution provider found.")


def load_class_names(labels_path: Path) -> list[str]:
    """Load supported detection labels from text file."""
    if not labels_path.exists():
        return []
    return [
        line.strip()
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _build_yolox_grids(input_size: int = DEFAULT_INPUT_SIZE) -> tuple[np.ndarray, np.ndarray]:
    grids: list[np.ndarray] = []
    strides: list[np.ndarray] = []
    for stride in (8, 16, 32):
        grid_dim = input_size // stride
        xv, yv = np.meshgrid(np.arange(grid_dim), np.arange(grid_dim))
        grid = np.stack((xv, yv), axis=-1).reshape(-1, 2).astype(np.float32)
        grids.append(grid)
        strides.append(np.full((grid.shape[0], 1), float(stride), dtype=np.float32))
    return np.concatenate(grids, axis=0), np.concatenate(strides, axis=0)


class ObjectDetectionService:
    """Lazy-loaded local YOLOX-S detector generating boxes, counts, and annotated previews."""

    MODEL_NAME = "yolox_s"
    MODEL_LICENSE = "Apache-2.0 (Megvii YOLOX)"

    def __init__(
        self,
        captures_dir: Path,
        models_dir: Path,
        *,
        default_device: DevicePreference = "auto",
        max_history: int = MAX_DET_HISTORY,
        max_image_edge: int = 2560,
        session_runner: Callable[[np.ndarray, str], tuple[np.ndarray, str]] | None = None,
    ) -> None:
        self._root = captures_dir.resolve() / "detections"
        self._root.mkdir(parents=True, exist_ok=True)
        self._index_path = self._root / "index.json"
        self._models_dir = models_dir.resolve()
        self._model_path = self._models_dir / "yolox_s.onnx"
        self._labels_path = self._models_dir / "coco_classes.txt"
        self._default_device: DevicePreference = default_device
        self._max_history = max(5, max_history)
        self._max_image_edge = max(640, max_image_edge)
        self._session_runner = session_runner

        self._lock = threading.Lock()
        self._session_lock = threading.Lock()
        self._sessions: dict[str, tuple[ort.InferenceSession, str, str]] = {}
        self._grids, self._expanded_strides = _build_yolox_grids(DEFAULT_INPUT_SIZE)
        self._classes = load_class_names(self._labels_path)
        self._records: list[DetectionRecord] = self._load_index()

    def _safe_path(self, filename: str) -> Path:
        candidate = (self._root / filename).resolve()
        if candidate.parent != self._root:
            raise ObjectDetectionError("Invalid detection artifact path.")
        return candidate

    def _load_index(self) -> list[DetectionRecord]:
        if not self._index_path.exists():
            return []
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
            loaded: list[DetectionRecord] = []
            for row in raw:
                if not isinstance(row, dict):
                    continue
                rid = str(row.get("id", ""))
                afname = str(row.get("annotated_filename", ""))
                if not DET_ID_RE.match(rid) or not afname:
                    continue
                if not self._safe_path(afname).exists():
                    continue
                boxes = [DetectedBox(**b) for b in row.get("detections", [])]
                row_copy = dict(row)
                row_copy["detections"] = boxes
                loaded.append(DetectionRecord(**row_copy))
            return loaded
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load detection index; resetting: %s", exc)
            return []

    def _save_index(self) -> None:
        serialized: list[dict[str, Any]] = []
        for rec in self._records:
            item = asdict(rec)
            serialized.append(item)
        self._index_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

    @property
    def model_available(self) -> bool:
        return self._session_runner is not None or (
            self._model_path.exists() and len(self._classes) > 0
        )

    def status(self) -> dict[str, Any]:
        """Return model readiness, supported classes, and execution provider info."""
        available_providers = list(ort.get_available_providers())
        gpu_provider = next(
            (
                p
                for p in ("DmlExecutionProvider", "CUDAExecutionProvider")
                if p in available_providers
            ),
            None,
        )
        loaded_providers = {k: v[2] for k, v in self._sessions.items()}
        return {
            "model_name": self.MODEL_NAME,
            "model_license": self.MODEL_LICENSE,
            "model_available": self.model_available,
            "supported_class_count": len(self._classes),
            "supported_classes": list(self._classes),
            "coordinate_convention": COORDINATE_CONVENTION,
            "default_device": self._default_device,
            "available_providers": available_providers,
            "gpu_available": gpu_provider is not None,
            "preferred_execution_provider": gpu_provider or "CPUExecutionProvider",
            "loaded_sessions": loaded_providers,
            "history_count": len(self._records),
        }

    def _get_or_create_session(
        self, device: DevicePreference
    ) -> tuple[ort.InferenceSession, str, str]:
        with self._session_lock:
            cached = self._sessions.get(device)
            if cached is not None:
                return cached

            if not self._model_path.exists():
                raise ObjectDetectionError(
                    f"Detection model file '{self._model_path.name}' is missing in models folder."
                )
            if not self._classes:
                raise ObjectDetectionError("COCO class labels file is missing or empty.")

            providers, _ = resolve_ort_providers(device)
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            try:
                session = ort.InferenceSession(str(self._model_path), opts, providers=providers)
            except Exception as exc:  # noqa: BLE001
                raise ObjectDetectionError(
                    f"Failed to initialize ONNX detection session: {exc}"
                ) from exc

            active_list = session.get_providers()
            active = active_list[0] if active_list else "CPUExecutionProvider"
            if device == "gpu" and active not in ("DmlExecutionProvider", "CUDAExecutionProvider"):
                raise ObjectDetectionError(
                    f"GPU execution requested, but session fell back to {active}."
                )
            input_name = session.get_inputs()[0].name
            entry = (session, input_name, active)
            self._sessions[device] = entry
            return entry

    def _decode_image(self, image_bytes: bytes) -> tuple[np.ndarray, int, int]:
        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                rgb_img = ImageOps.exif_transpose(opened).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ObjectDetectionError(f"Invalid or corrupted image for detection: {exc}") from exc

        if rgb_img.width < 16 or rgb_img.height < 16:
            raise ObjectDetectionError("Image is too small for object detection (min 16x16 px).")

        if max(rgb_img.width, rgb_img.height) > self._max_image_edge:
            scale = self._max_image_edge / float(max(rgb_img.width, rgb_img.height))
            rgb_img = rgb_img.resize(
                (
                    max(32, int(round(rgb_img.width * scale))),
                    max(32, int(round(rgb_img.height * scale))),
                ),
                Image.Resampling.LANCZOS,
            )

        bgr = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2BGR)
        return bgr, rgb_img.width, rgb_img.height

    def _preprocess_letterbox(
        self, bgr: np.ndarray, input_size: int = DEFAULT_INPUT_SIZE
    ) -> tuple[np.ndarray, float]:
        ratio = min(input_size / float(bgr.shape[0]), input_size / float(bgr.shape[1]))
        new_w = max(1, int(bgr.shape[1] * ratio))
        new_h = max(1, int(bgr.shape[0] * ratio))
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        chw = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        return chw, ratio

    def _postprocess_yolox(
        self,
        raw_output: np.ndarray,
        *,
        ratio: float,
        img_w: int,
        img_h: int,
        conf_threshold: float,
        class_filter: set[str],
    ) -> list[DetectedBox]:
        preds = raw_output[0] if raw_output.ndim == 3 else raw_output
        if preds.ndim != 2 or preds.shape[1] < 6:
            raise ObjectDetectionError("Unexpected detection tensor shape from model output.")

        xy = (preds[:, :2] + self._grids) * self._expanded_strides
        wh = np.exp(np.clip(preds[:, 2:4], -20.0, 20.0)) * self._expanded_strides
        obj_conf = preds[:, 4:5]
        cls_scores = preds[:, 5:]
        scores = obj_conf * cls_scores

        class_ids = np.argmax(scores, axis=1)
        class_confs = scores[np.arange(len(scores)), class_ids]
        keep_mask = class_confs >= conf_threshold
        if not np.any(keep_mask):
            return []

        xy = xy[keep_mask] / ratio
        wh = wh[keep_mask] / ratio
        sel_ids = class_ids[keep_mask]
        sel_confs = class_confs[keep_mask]

        x1 = np.clip(xy[:, 0] - wh[:, 0] / 2.0, 0.0, float(img_w))
        y1 = np.clip(xy[:, 1] - wh[:, 1] / 2.0, 0.0, float(img_h))
        x2 = np.clip(xy[:, 0] + wh[:, 0] / 2.0, 0.0, float(img_w))
        y2 = np.clip(xy[:, 1] + wh[:, 1] / 2.0, 0.0, float(img_h))

        # Per-class Non-Maximum Suppression using class offset trick
        boxes_xywh = np.stack([x1, y1, np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1)], axis=1)
        offset = sel_ids.astype(np.float32) * float(max(img_w, img_h) + 1000)
        shifted_boxes = boxes_xywh.copy()
        shifted_boxes[:, 0] += offset
        shifted_boxes[:, 1] += offset

        nms_indices = cv2.dnn.NMSBoxes(
            shifted_boxes.tolist(),
            sel_confs.tolist(),
            score_threshold=conf_threshold,
            nms_threshold=NMS_IOU_THRESHOLD,
        )
        if len(nms_indices) == 0:
            return []
        flat_indices = [
            int(i[0]) if isinstance(i, (list, tuple, np.ndarray)) else int(i)
            for i in nms_indices
        ]
        flat_indices.sort(key=lambda idx: float(sel_confs[idx]), reverse=True)

        results: list[DetectedBox] = []
        for idx in flat_indices:
            cid = int(sel_ids[idx])
            cname = self._classes[cid] if cid < len(self._classes) else f"class_{cid}"
            if class_filter and cname.lower() not in class_filter:
                continue
            bx1 = int(round(float(x1[idx])))
            by1 = int(round(float(y1[idx])))
            bx2 = int(round(float(x2[idx])))
            by2 = int(round(float(y2[idx])))
            if bx2 <= bx1 or by2 <= by1:
                continue
            results.append(
                DetectedBox(
                    object_index=len(results) + 1,
                    class_id=cid,
                    class_name=cname,
                    confidence=round(float(sel_confs[idx]), 4),
                    bbox_xyxy=[bx1, by1, bx2, by2],
                    width=bx2 - bx1,
                    height=by2 - by1,
                    normalized_xyxy=[
                        round(bx1 / float(img_w), 4),
                        round(by1 / float(img_h), 4),
                        round(bx2 / float(img_w), 4),
                        round(by2 / float(img_h), 4),
                    ],
                )
            )
        return results

    def _render_annotated_png(
        self, bgr: np.ndarray, detections: list[DetectedBox]
    ) -> bytes:
        canvas = bgr.copy()
        thickness = max(2, int(round(min(canvas.shape[:2]) / 320.0)))
        font_scale = max(0.5, min(1.0, min(canvas.shape[:2]) / 900.0))

        for det in detections:
            bx1, by1, bx2, by2 = det.bbox_xyxy
            color = BOX_PALETTE_BGR[det.class_id % len(BOX_PALETTE_BGR)]
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, thickness)
            label = f"#{det.object_index} {det.class_name} {det.confidence * 100:.0f}%"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
            )
            tag_top = max(0, by1 - th - baseline - 8)
            cv2.rectangle(
                canvas,
                (bx1, tag_top),
                (min(canvas.shape[1] - 1, bx1 + tw + 8), max(by1, tag_top + th + baseline + 8)),
                color,
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (bx1 + 4, max(th + 3, by1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (10, 15, 25),
                max(1, thickness - 1),
                cv2.LINE_AA,
            )

        ok, encoded = cv2.imencode(".png", canvas)
        if not ok:
            raise ObjectDetectionError("Failed to encode annotated detection PNG.")
        return encoded.tobytes()

    def detect_bytes(
        self,
        image_bytes: bytes,
        *,
        source_name: str = "image.png",
        confidence_threshold: float = 0.4,
        class_filter: list[str] | None = None,
        device: DevicePreference | None = None,
    ) -> DetectionRecord:
        """Run local object detection, count objects by class, and save annotated PNG copy."""
        conf = max(0.05, min(0.95, float(confidence_threshold)))
        req_device: DevicePreference = device or self._default_device
        filter_set = {c.strip().lower() for c in (class_filter or []) if c.strip()}

        bgr, img_w, img_h = self._decode_image(image_bytes)
        inp, ratio = self._preprocess_letterbox(bgr, DEFAULT_INPUT_SIZE)

        t0 = time.perf_counter()
        if self._session_runner is not None:
            raw_out, exec_provider = self._session_runner(inp, req_device)
        else:
            session, input_name, exec_provider = self._get_or_create_session(req_device)
            raw_out = session.run(None, {input_name: inp})[0]
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections = self._postprocess_yolox(
            raw_out,
            ratio=ratio,
            img_w=img_w,
            img_h=img_h,
            conf_threshold=conf,
            class_filter=filter_set,
        )
        counts = dict(sorted(Counter(d.class_name for d in detections).items()))
        annotated_png = self._render_annotated_png(bgr, detections)

        result_id = str(uuid.uuid4())
        annotated_name = f"{result_id}.png"
        self._safe_path(annotated_name).write_bytes(annotated_png)

        rec = DetectionRecord(
            id=result_id,
            annotated_filename=annotated_name,
            source_name=source_name[:120] or "image.png",
            model_name=self.MODEL_NAME,
            coordinate_convention=COORDINATE_CONVENTION,
            requested_device=req_device,
            execution_provider=exec_provider,
            confidence_threshold=round(conf, 3),
            image_width=img_w,
            image_height=img_h,
            total_count=len(detections),
            counts_by_class=counts,
            detections=detections,
            inference_ms=round(inference_ms, 2),
            class_filter=sorted(filter_set),
            created_at=datetime.now().isoformat(timespec="seconds"),
            input_sha256_prefix=hashlib.sha256(image_bytes).hexdigest()[:12],
        )
        with self._lock:
            self._records.insert(0, rec)
            while len(self._records) > self._max_history:
                evicted = self._records.pop()
                self._safe_path(evicted.annotated_filename).unlink(missing_ok=True)
            self._save_index()
        return rec

    def get_record(self, result_id: str) -> DetectionRecord:
        if not DET_ID_RE.match(result_id):
            raise ObjectDetectionError("Invalid detection identifier.")
        with self._lock:
            for rec in self._records:
                if rec.id == result_id:
                    return rec
        raise ObjectDetectionError(f"Detection result '{result_id}' not found.")

    def get_annotated_png(self, result_id: str) -> bytes:
        rec = self.get_record(result_id)
        path = self._safe_path(rec.annotated_filename)
        if not path.exists():
            raise ObjectDetectionError("Annotated detection image is missing on disk.")
        return path.read_bytes()

    def list_results(self) -> list[dict[str, Any]]:
        with self._lock:
            return [r.to_public_dict() for r in self._records]

    def delete_result(self, result_id: str) -> bool:
        if not DET_ID_RE.match(result_id):
            raise ObjectDetectionError("Invalid detection identifier.")
        with self._lock:
            for idx, rec in enumerate(self._records):
                if rec.id == result_id:
                    self._records.pop(idx)
                    self._safe_path(rec.annotated_filename).unlink(missing_ok=True)
                    self._save_index()
                    return True
        return False

    def clear_history(self) -> int:
        with self._lock:
            count = len(self._records)
            for rec in self._records:
                self._safe_path(rec.annotated_filename).unlink(missing_ok=True)
            self._records.clear()
            self._save_index()
            return count
