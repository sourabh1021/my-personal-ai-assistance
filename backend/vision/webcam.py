"""Privacy-first webcam lifecycle, frame capture, and real-time face tracking."""

from __future__ import annotations

import asyncio
import base64
import logging
import subprocess
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from vision.face_detection import (
    DetectedFace,
    EphemeralFaceTracker,
    FaceDetectionError,
    FaceDetectionService,
)
from vision.object_detection import DevicePreference

logger = logging.getLogger("jarvis.vision.webcam")


class WebcamError(RuntimeError):
    """Raised when camera opening, selection, or permission fails."""


@dataclass(frozen=True, slots=True)
class CameraDeviceInfo:
    """Safe camera metadata without exposing OS device instance paths."""

    index: int
    name: str
    backend: str
    width: int
    height: int


def _friendly_windows_camera_names() -> list[str]:
    """Query user-facing Windows camera names without returning hardware paths."""
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-PnpDevice -Class Camera -Status OK -ErrorAction SilentlyContinue "
                "| Select-Object -ExpandProperty FriendlyName",
            ],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:  # noqa: BLE001
        return []


def _default_probe_devices(max_index: int = 4) -> list[CameraDeviceInfo]:
    names = _friendly_windows_camera_names()
    found: list[CameraDeviceInfo] = []
    for idx in range(max_index):
        for backend_name, backend_flag in (("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)):
            cap = cv2.VideoCapture(idx, backend_flag)
            try:
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
                    label = names[len(found)] if len(found) < len(names) else f"Camera {idx}"
                    found.append(
                        CameraDeviceInfo(
                            index=idx,
                            name=label,
                            backend=backend_name,
                            width=w,
                            height=h,
                        )
                    )
                    break
            finally:
                cap.release()
    return found


def _default_open_capture(index: int, width: int, height: int) -> Any:
    for backend_flag in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(index, backend_flag)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    return None


def _draw_face_overlays(bgr: np.ndarray, faces: list[DetectedFace]) -> np.ndarray:
    canvas = bgr.copy()
    for face in faces:
        x1, y1, x2, y2 = face.bbox_xyxy
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (240, 210, 30), 2)
        tag = f"ID #{face.track_id} " if face.track_id is not None else "Face "
        label = f"{tag}{face.confidence * 100:.0f}% ({face.frame_region})"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(
            canvas,
            (x1, top),
            (min(canvas.shape[1], x1 + tw + 8), y1),
            (240, 210, 30),
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 4, max(th + 3, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (10, 15, 25),
            1,
            cv2.LINE_AA,
        )
    return canvas


class WebcamService:
    """Manages explicit camera start/stop, bounded live processing, and subscriber streams."""

    def __init__(
        self,
        face_detector: FaceDetectionService,
        *,
        probe_fn: Callable[[], list[CameraDeviceInfo]] | None = None,
        capture_factory: Callable[[int, int, int], Any] | None = None,
        track_expiry_seconds: float = 2.0,
    ) -> None:
        self._face_detector = face_detector
        self._probe_fn = probe_fn or _default_probe_devices
        self._capture_factory = capture_factory or _default_open_capture
        self._tracker = EphemeralFaceTracker(expiry_seconds=track_expiry_seconds)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._cap: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

        self._active = False
        self._device_index: int | None = None
        self._device_name = ""
        self._resolution: tuple[int, int] = (0, 0)
        self._target_fps = 12.0
        self._actual_fps = 0.0
        self._latency_ms = 0.0
        self._score_threshold = 0.6
        self._device_pref: DevicePreference = "auto"
        self._exec_provider = ""
        self._faces: list[DetectedFace] = []
        self._latest_jpeg_b64: str | None = None
        self._dropped_frames = 0
        self._error: str = ""
        self._cached_devices: list[CameraDeviceInfo] = []

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def discover_devices(self, *, refresh: bool = True) -> list[dict[str, Any]]:
        """Discover connected cameras safely without opening competing active streams."""
        with self._lock:
            if self._active:
                if self._cached_devices:
                    return [asdict(d) for d in self._cached_devices]
                if self._device_index is not None:
                    return [
                        asdict(
                            CameraDeviceInfo(
                                index=self._device_index,
                                name=self._device_name or f"Camera {self._device_index}",
                                backend="ACTIVE",
                                width=self._resolution[0],
                                height=self._resolution[1],
                            )
                        )
                    ]
                return []

        devices = (
            self._probe_fn()
            if (refresh or not self._cached_devices)
            else self._cached_devices
        )
        with self._lock:
            self._cached_devices = list(devices)
        return [asdict(d) for d in devices]

    def status(self) -> dict[str, Any]:
        with self._lock:
            faces_dicts = FaceDetectionService.faces_to_dicts(self._faces)
            active_ids = sorted(
                {f.track_id for f in self._faces if f.track_id is not None}
            )
            return {
                "active": self._active,
                "device_index": self._device_index,
                "device_name": self._device_name,
                "resolution": {"width": self._resolution[0], "height": self._resolution[1]},
                "target_fps": self._target_fps,
                "actual_fps": round(self._actual_fps, 1),
                "latency_ms": round(self._latency_ms, 2),
                "confidence_threshold": self._score_threshold,
                "face_present": len(self._faces) > 0,
                "face_count": len(self._faces),
                "faces": faces_dicts,
                "active_track_ids": active_ids,
                "execution_provider": self._exec_provider,
                "model_available": self._face_detector.model_available,
                "dropped_frames": self._dropped_frames,
                "error": self._error,
            }

    def latest_snapshot(self) -> dict[str, Any]:
        """Return latest in-memory annotated JPEG & metadata strictly while webcam is active."""
        with self._lock:
            if not self._active or self._latest_jpeg_b64 is None:
                raise WebcamError(
                    "Webcam is not active yet. Start the webcam explicitly to view a frame."
                )
            snap = self.status()
            snap["frame_jpeg_b64"] = self._latest_jpeg_b64
            return snap

    def start(
        self,
        *,
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 12,
        confidence_threshold: float = 0.6,
        device: DevicePreference = "auto",
    ) -> dict[str, Any]:
        """Explicitly open the requested webcam stream and begin background tracking."""
        if device_index < 0 or device_index > 16:
            raise WebcamError(f"Invalid camera index: {device_index}.")
        if not self._face_detector.model_available:
            raise WebcamError("YuNet face detection model is missing from models folder.")

        with self._lock:
            # If already streaming this same camera, update runtime settings cleanly
            if (
                self._active
                and self._device_index == device_index
                and self._worker
                and self._worker.is_alive()
            ):
                self._target_fps = float(max(2, min(30, target_fps)))
                self._score_threshold = max(0.2, min(0.95, float(confidence_threshold)))
                self._device_pref = device
                return self.status()

        # Stop any prior active camera cleanly before opening new index
        self.stop()

        devices = self._cached_devices or self._probe_fn()
        with self._lock:
            self._cached_devices = list(devices)
        matched = next((d for d in devices if d.index == device_index), None)
        if devices and matched is None:
            avail = ", ".join(f"{d.index} ({d.name})" for d in devices)
            raise WebcamError(f"Camera index {device_index} is unavailable. Detected: {avail}")

        cap = self._capture_factory(device_index, width, height)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise WebcamError(
                f"Could not open camera #{device_index}. Check connection or Windows "
                "camera privacy permissions."
            )

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)

        with self._lock:
            self._tracker.reset()
            self._stop_event.clear()
            self._cap = cap
            self._active = True
            self._device_index = device_index
            self._device_name = matched.name if matched else f"Camera {device_index}"
            self._resolution = (actual_w, actual_h)
            self._target_fps = float(max(2, min(30, target_fps)))
            self._score_threshold = max(0.2, min(0.95, float(confidence_threshold)))
            self._device_pref = device
            self._exec_provider = ""
            self._faces = []
            self._latest_jpeg_b64 = None
            self._dropped_frames = 0
            self._error = ""
            self._worker = threading.Thread(
                target=self._capture_loop,
                name="jarvis-webcam-worker",
                daemon=True,
            )
            self._worker.start()
            return self.status()

    def stop(self) -> dict[str, Any]:
        """Stop background processing and release hardware camera immediately."""
        self._stop_event.set()
        worker: threading.Thread | None
        cap: Any
        with self._lock:
            worker = self._worker
            self._worker = None
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=2.5)

        with self._lock:
            cap = self._cap
            self._cap = None
            self._active = False
            self._faces = []
            self._latest_jpeg_b64 = None
            self._actual_fps = 0.0
            self._latency_ms = 0.0
            self._tracker.reset()

        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass

        self._broadcast_frame_or_status(
            {"type": "webcam.status", "payload": self.status()}
        )
        return self.status()

    def shutdown(self) -> None:
        """FastAPI lifespan shutdown hook ensuring camera device release."""
        self.stop()

    async def subscribe(self) -> AsyncIterator[dict[str, Any]]:
        """Bounded per-client queue dropping stale frames automatically under backpressure."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=2)
        with self._lock:
            self._subscribers.add(queue)
        try:
            while True:
                item = await queue.get()
                yield item
        finally:
            with self._lock:
                self._subscribers.discard(queue)

    def _broadcast_frame_or_status(self, msg: dict[str, Any]) -> None:
        loop = self._loop
        with self._lock:
            subs = list(self._subscribers)
        if not subs or loop is None or loop.is_closed():
            return

        def _enqueue() -> None:
            for q in subs:
                if q.full():
                    try:
                        q.get_nowait()
                        with self._lock:
                            self._dropped_frames += 1
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(msg)
                except asyncio.QueueFull:
                    pass

        try:
            loop.call_soon_threadsafe(_enqueue)
        except RuntimeError:
            pass

    def _capture_loop(self) -> None:
        frame_timestamps: deque[float] = deque(maxlen=20)
        read_failures = 0
        got_first_frame = False

        while not self._stop_event.is_set():
            t_loop_start = time.perf_counter()
            with self._lock:
                cap = self._cap
                target_fps = self._target_fps
                score_thresh = self._score_threshold
                dev_pref = self._device_pref

            if cap is None:
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                read_failures += 1
                max_failures = 35 if not got_first_frame else 8
                if read_failures >= max_failures:
                    with self._lock:
                        self._error = "Camera feed disconnected or stopped returning frames."
                    break
                time.sleep(0.05)
                continue
            read_failures = 0
            got_first_frame = True

            # Drop extra queued frames on slow inference by timing budget awareness
            try:
                faces, exec_prov, infer_ms = self._face_detector.detect_frame(
                    frame,
                    score_threshold=score_thresh,
                    device=dev_pref,
                    tracker=self._tracker,
                )
            except FaceDetectionError as exc:
                with self._lock:
                    self._error = str(exc)
                break

            annotated = _draw_face_overlays(frame, faces)
            ok_enc, enc_buf = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 78]
            )
            if not ok_enc:
                continue
            frame_b64 = base64.b64encode(enc_buf.tobytes()).decode("ascii")

            now = time.perf_counter()
            frame_timestamps.append(now)
            fps = 0.0
            if len(frame_timestamps) >= 2:
                span = frame_timestamps[-1] - frame_timestamps[0]
                if span > 0.0:
                    fps = (len(frame_timestamps) - 1) / span
            total_latency = max(infer_ms, (now - t_loop_start) * 1000.0)

            with self._lock:
                self._resolution = (int(frame.shape[1]), int(frame.shape[0]))
                self._faces = faces
                self._exec_provider = exec_prov
                self._actual_fps = fps
                self._latency_ms = total_latency
                self._latest_jpeg_b64 = frame_b64
                self._error = ""
                payload = self.status()
                payload["frame_jpeg_b64"] = frame_b64

            self._broadcast_frame_or_status({"type": "webcam.frame", "payload": payload})

            budget = 1.0 / max(1.0, target_fps)
            elapsed = time.perf_counter() - t_loop_start
            if elapsed > budget:
                with self._lock:
                    self._dropped_frames += 1
            else:
                self._stop_event.wait(budget - elapsed)

        # Ensure handle released cleanly if loop exited due to disconnect or error
        if not self._stop_event.is_set():
            with self._lock:
                cap_to_close = self._cap
                self._cap = None
                self._active = False
                self._faces = []
                self._latest_jpeg_b64 = None
                self._actual_fps = 0.0
                self._tracker.reset()
            if cap_to_close is not None:
                try:
                    cap_to_close.release()
                except Exception:  # noqa: BLE001
                    pass
            self._broadcast_frame_or_status(
                {"type": "webcam.status", "payload": self.status()}
            )
