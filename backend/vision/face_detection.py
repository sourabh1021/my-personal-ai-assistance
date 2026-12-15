"""Local pretrained YuNet face detection and ephemeral multi-face session tracking."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from vision.object_detection import DevicePreference, ObjectDetectionError, resolve_ort_providers

logger = logging.getLogger("jarvis.vision.face_detection")

YUNET_INPUT_SIZE = 640
YUNET_STRIDES = (8, 16, 32)
YUNET_NMS_IOU = 0.35


class FaceDetectionError(RuntimeError):
    """Raised when face detection model initialization or inference fails."""


@dataclass(frozen=True, slots=True)
class DetectedFace:
    """Single detected face geometry without biometric or identity data."""

    track_id: int | None
    bbox_xyxy: list[int]
    normalized_xyxy: list[float]
    confidence: float
    center: list[int]
    normalized_center: list[float]
    frame_region: str


@dataclass(slots=True)
class _TrackState:
    track_id: int
    bbox_xyxy: list[int]
    center: tuple[float, float]
    last_seen: float


def describe_frame_region(nx: float, ny: float) -> str:
    """Convert normalized (0..1, 0..1) face center into a human-readable frame region."""
    horiz = "left" if nx < 0.36 else ("right" if nx > 0.64 else "center")
    vert = "top" if ny < 0.34 else ("bottom" if ny > 0.66 else "middle")
    if horiz == "center" and vert == "middle":
        return "center"
    return f"{vert}-{horiz}"


def _box_iou(a: list[int], b: list[int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(area_a + area_b - inter)


class EphemeralFaceTracker:
    """Session-scoped multi-face tracker assigning temporary IDs with expiry."""

    def __init__(self, *, expiry_seconds: float = 2.0) -> None:
        self._expiry_seconds = max(0.2, float(expiry_seconds))
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        """Erase all active temporary tracks when camera session stops."""
        with self._lock:
            self._tracks.clear()
            self._next_id = 1

    def active_track_ids(self, *, now: float | None = None) -> list[int]:
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._purge_expired(ts)
            return sorted(self._tracks.keys())

    def _purge_expired(self, now: float) -> None:
        stale = [
            tid
            for tid, tr in self._tracks.items()
            if (now - tr.last_seen) > self._expiry_seconds
        ]
        for tid in stale:
            del self._tracks[tid]

    def update(
        self,
        detections: list[DetectedFace],
        *,
        frame_width: int,
        frame_height: int,
        now: float | None = None,
    ) -> list[DetectedFace]:
        """Match detections to active temporary tracks, assigning new IDs when needed."""
        ts = time.monotonic() if now is None else now
        diag = math.hypot(max(1, frame_width), max(1, frame_height))

        with self._lock:
            self._purge_expired(ts)
            if not detections:
                return []

            pairs: list[tuple[float, int, int]] = []
            for det_idx, det in enumerate(detections):
                dcx, dcy = det.center
                for tid, tr in self._tracks.items():
                    iou = _box_iou(det.bbox_xyxy, tr.bbox_xyxy)
                    dist_norm = math.hypot(dcx - tr.center[0], dcy - tr.center[1]) / diag
                    if iou >= 0.2 or dist_norm <= 0.16:
                        score = (iou * 0.7) + max(0.0, 1.0 - dist_norm * 4.0) * 0.3
                        pairs.append((score, det_idx, tid))

            pairs.sort(key=lambda item: item[0], reverse=True)
            used_dets: set[int] = set()
            used_tracks: set[int] = set()
            assigned: dict[int, int] = {}

            for _score, det_idx, tid in pairs:
                if det_idx in used_dets or tid in used_tracks:
                    continue
                used_dets.add(det_idx)
                used_tracks.add(tid)
                assigned[det_idx] = tid

            tracked: list[DetectedFace] = []
            for det_idx, det in enumerate(detections):
                tid = assigned.get(det_idx)
                if tid is None:
                    tid = self._next_id
                    self._next_id += 1
                self._tracks[tid] = _TrackState(
                    track_id=tid,
                    bbox_xyxy=list(det.bbox_xyxy),
                    center=(float(det.center[0]), float(det.center[1])),
                    last_seen=ts,
                )
                tracked.append(
                    DetectedFace(
                        track_id=tid,
                        bbox_xyxy=det.bbox_xyxy,
                        normalized_xyxy=det.normalized_xyxy,
                        confidence=det.confidence,
                        center=det.center,
                        normalized_center=det.normalized_center,
                        frame_region=det.frame_region,
                    )
                )
            return tracked


def _build_yunet_grids(input_size: int = YUNET_INPUT_SIZE) -> dict[int, np.ndarray]:
    grids: dict[int, np.ndarray] = {}
    for stride in YUNET_STRIDES:
        dim = input_size // stride
        xv, yv = np.meshgrid(np.arange(dim), np.arange(dim))
        grids[stride] = np.stack((xv, yv), axis=-1).reshape(-1, 2).astype(np.float32)
    return grids


class FaceDetectionService:
    """Lazy-loaded YuNet ONNX face detector supporting DirectML GPU and CPU providers."""

    MODEL_NAME = "face_detection_yunet_2023mar"
    MODEL_LICENSE = "MIT (OpenCV Zoo)"

    def __init__(
        self,
        models_dir: Path,
        *,
        default_device: DevicePreference = "auto",
        runner: Callable[[np.ndarray, str], tuple[dict[str, np.ndarray], str]] | None = None,
    ) -> None:
        self._model_path = models_dir.resolve() / "face_detection_yunet_2023mar.onnx"
        self._default_device: DevicePreference = default_device
        self._runner = runner
        self._session_lock = threading.Lock()
        self._sessions: dict[str, tuple[ort.InferenceSession, str, list[str], str]] = {}
        self._grids = _build_yunet_grids(YUNET_INPUT_SIZE)

    @property
    def model_available(self) -> bool:
        return self._runner is not None or self._model_path.exists()

    def status(self) -> dict[str, Any]:
        available = list(ort.get_available_providers())
        gpu_provider = next(
            (p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in available),
            None,
        )
        return {
            "model_name": self.MODEL_NAME,
            "model_license": self.MODEL_LICENSE,
            "model_available": self.model_available,
            "default_device": self._default_device,
            "preferred_execution_provider": gpu_provider or "CPUExecutionProvider",
        }

    def _get_or_create_session(
        self, device: DevicePreference
    ) -> tuple[ort.InferenceSession, str, list[str], str]:
        with self._session_lock:
            cached = self._sessions.get(device)
            if cached is not None:
                return cached
            if not self._model_path.exists():
                raise FaceDetectionError(
                    f"YuNet model '{self._model_path.name}' is missing in models folder."
                )
            try:
                providers, _ = resolve_ort_providers(device)
            except ObjectDetectionError as exc:
                raise FaceDetectionError(str(exc)) from exc

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            try:
                session = ort.InferenceSession(str(self._model_path), opts, providers=providers)
            except Exception as exc:  # noqa: BLE001
                raise FaceDetectionError(f"Failed to initialize YuNet ONNX session: {exc}") from exc

            active_list = session.get_providers()
            active = active_list[0] if active_list else "CPUExecutionProvider"
            if device == "gpu" and active not in ("DmlExecutionProvider", "CUDAExecutionProvider"):
                raise FaceDetectionError(
                    f"GPU execution requested for YuNet, but session used {active}."
                )
            in_name = session.get_inputs()[0].name
            out_names = [o.name for o in session.get_outputs()]
            entry = (session, in_name, out_names, active)
            self._sessions[device] = entry
            return entry

    def _preprocess_frame(self, bgr: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = bgr.shape[:2]
        ratio = min(YUNET_INPUT_SIZE / float(h), YUNET_INPUT_SIZE / float(w))
        new_w = max(1, int(w * ratio))
        new_h = max(1, int(h * ratio))
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((YUNET_INPUT_SIZE, YUNET_INPUT_SIZE, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        chw = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        return chw, ratio

    def _decode_outputs(
        self,
        outputs: dict[str, np.ndarray],
        *,
        ratio: float,
        frame_w: int,
        frame_h: int,
        score_threshold: float,
    ) -> list[DetectedFace]:
        cand_boxes: list[list[float]] = []
        cand_scores: list[float] = []

        for stride in YUNET_STRIDES:
            cls_arr = outputs[f"cls_{stride}"][0, :, 0]
            obj_arr = outputs[f"obj_{stride}"][0, :, 0]
            bbox_arr = outputs[f"bbox_{stride}"][0]
            scores = np.sqrt(np.clip(cls_arr, 0.0, 1.0) * np.clip(obj_arr, 0.0, 1.0))

            keep = scores >= score_threshold
            if not np.any(keep):
                continue

            grids = self._grids[stride][keep]
            deltas = bbox_arr[keep]
            kept_scores = scores[keep]

            cx = (grids[:, 0] + deltas[:, 0]) * float(stride) / ratio
            cy = (grids[:, 1] + deltas[:, 1]) * float(stride) / ratio
            bw = np.exp(np.clip(deltas[:, 2], -10.0, 10.0)) * float(stride) / ratio
            bh = np.exp(np.clip(deltas[:, 3], -10.0, 10.0)) * float(stride) / ratio

            x1 = np.clip(cx - bw / 2.0, 0.0, float(frame_w))
            y1 = np.clip(cy - bh / 2.0, 0.0, float(frame_h))
            x2 = np.clip(cx + bw / 2.0, 0.0, float(frame_w))
            y2 = np.clip(cy + bh / 2.0, 0.0, float(frame_h))

            for idx in range(len(kept_scores)):
                w_box = float(x2[idx] - x1[idx])
                h_box = float(y2[idx] - y1[idx])
                if w_box >= 4.0 and h_box >= 4.0:
                    cand_boxes.append([float(x1[idx]), float(y1[idx]), w_box, h_box])
                    cand_scores.append(float(kept_scores[idx]))

        if not cand_boxes:
            return []

        nms = cv2.dnn.NMSBoxes(
            cand_boxes, cand_scores, score_threshold=score_threshold, nms_threshold=YUNET_NMS_IOU
        )
        if len(nms) == 0:
            return []

        indices = [int(i[0]) if isinstance(i, (list, tuple, np.ndarray)) else int(i) for i in nms]
        indices.sort(key=lambda idx: cand_scores[idx], reverse=True)

        faces: list[DetectedFace] = []
        for idx in indices:
            bx, by, bw, bh = cand_boxes[idx]
            ix1 = max(0, int(round(bx)))
            iy1 = max(0, int(round(by)))
            ix2 = min(frame_w, int(round(bx + bw)))
            iy2 = min(frame_h, int(round(by + bh)))
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            cx = (ix1 + ix2) // 2
            cy = (iy1 + iy2) // 2
            nx = round(cx / float(max(1, frame_w)), 4)
            ny = round(cy / float(max(1, frame_h)), 4)
            faces.append(
                DetectedFace(
                    track_id=None,
                    bbox_xyxy=[ix1, iy1, ix2, iy2],
                    normalized_xyxy=[
                        round(ix1 / float(max(1, frame_w)), 4),
                        round(iy1 / float(max(1, frame_h)), 4),
                        round(ix2 / float(max(1, frame_w)), 4),
                        round(iy2 / float(max(1, frame_h)), 4),
                    ],
                    confidence=round(cand_scores[idx], 4),
                    center=[cx, cy],
                    normalized_center=[nx, ny],
                    frame_region=describe_frame_region(nx, ny),
                )
            )
        return faces

    def detect_frame(
        self,
        bgr_frame: np.ndarray,
        *,
        score_threshold: float = 0.6,
        device: DevicePreference | None = None,
        tracker: EphemeralFaceTracker | None = None,
    ) -> tuple[list[DetectedFace], str, float]:
        """Run YuNet face detection on one BGR frame and optionally track IDs."""
        if (
            bgr_frame is None
            or bgr_frame.ndim != 3
            or bgr_frame.shape[0] < 8
            or bgr_frame.shape[1] < 8
        ):
            raise FaceDetectionError("Invalid camera frame geometry for face detection.")

        req_dev: DevicePreference = device or self._default_device
        thresh = max(0.2, min(0.95, float(score_threshold)))
        frame_h, frame_w = bgr_frame.shape[:2]
        inp, ratio = self._preprocess_frame(bgr_frame)

        t0 = time.perf_counter()
        if self._runner is not None:
            outputs, exec_provider = self._runner(inp, req_dev)
        else:
            session, in_name, out_names, exec_provider = self._get_or_create_session(req_dev)
            raw_list = session.run(out_names, {in_name: inp})
            outputs = dict(zip(out_names, raw_list, strict=True))
        infer_ms = (time.perf_counter() - t0) * 1000.0

        faces = self._decode_outputs(
            outputs,
            ratio=ratio,
            frame_w=frame_w,
            frame_h=frame_h,
            score_threshold=thresh,
        )
        if tracker is not None:
            faces = tracker.update(faces, frame_width=frame_w, frame_height=frame_h)
        return faces, exec_provider, round(infer_ms, 2)

    @staticmethod
    def faces_to_dicts(faces: list[DetectedFace]) -> list[dict[str, Any]]:
        return [asdict(f) for f in faces]
