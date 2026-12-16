"""Isolated subprocess adapter for local RTX 4060 F5-TTS voice cloning (JARVIS_SHAAN)."""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from config import resolve_app_root
from voice.tts_providers.base import BaseTtsProvider, SynthesisResult

logger = logging.getLogger("jarvis.voice.f5")

PROJECT_ROOT = resolve_app_root()


def _resolve_voice_lab_root() -> Path:
    explicit = os.environ.get("JARVIS_VOICE_LAB_DIR", "").strip()
    if explicit:
        return Path(explicit)
    bundled = resolve_app_root() / "voice_lab"
    if bundled.exists():
        return bundled
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        user_vl = Path(local_app) / "JARVIS AI 3.0" / "voice_lab"
        if user_vl.exists():
            return user_vl
    return bundled


class F5TtsProvider(BaseTtsProvider):
    """Runs F5TTS_v1_Base inside the isolated voice_lab Python 3.11 CUDA environment."""

    provider_id = "f5_tts"
    display_name = "JARVIS_SHAAN (Local F5-TTS)"

    def __init__(
        self,
        *,
        worker_python: Path | None = None,
        worker_script: Path | None = None,
        profile_path: Path | None = None,
        on_status_change: Callable[[], None] | None = None,
        startup_timeout_seconds: float = 90.0,
        infer_timeout_seconds: float = 30.0,
    ) -> None:
        vl_root = _resolve_voice_lab_root()
        self._worker_python = worker_python or (
            vl_root / ".venv" / "Scripts" / "python.exe"
        )
        self._worker_script = worker_script or (vl_root / "f5_worker.py")
        self._profile_path = profile_path or (
            vl_root / "profiles" / "JARVIS_SHAAN.json"
        )
        self._on_status_change = on_status_change
        self._startup_timeout = startup_timeout_seconds
        self._infer_timeout = infer_timeout_seconds

        self._lock = threading.Lock()
        self._req_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._loader_thread: threading.Thread | None = None

        self._ready_event = threading.Event()
        self._stop_event = threading.Event()
        self._resp_cond = threading.Condition()
        self._responses: dict[int, dict[str, Any]] = {}
        self._stale_ids: set[int] = set()
        self._next_req_id = 1

        self._ready = False
        self._loading = False
        self._error: str | None = None
        self._device = "cuda"
        self._gpu_name = "CUDA GPU"
        self._vram_mb: float | None = None
        self._profile_name = "JARVIS_SHAAN"
        self._load_seconds: float | None = None
        self._stderr_tail: deque[str] = deque(maxlen=25)

    @property
    def last_error(self) -> str | None:
        return self._error

    @property
    def vram_mb(self) -> float | None:
        return self._vram_mb

    @property
    def device_summary(self) -> str:
        if self._device == "cuda":
            return f"{self._gpu_name} (CUDA)"
        return self._device

    def is_ready(self) -> bool:
        proc = self._proc
        return self._ready and proc is not None and proc.poll() is None

    def is_loading(self) -> bool:
        return self._loading and not self._stop_event.is_set()

    def list_voices(self) -> list[dict[str, str]]:
        return [
            {
                "id": "JARVIS_SHAAN",
                "name": "JARVIS_SHAAN (Local F5-TTS Clone)",
            }
        ]

    def configure(self, *, voice_id: str | None = None) -> None:
        return

    def initialize(self) -> None:
        """Launch the isolated F5-TTS worker asynchronously without blocking FastAPI."""
        with self._lock:
            if self._stop_event.is_set():
                return
            if self._loading or self.is_ready():
                return
            self._ready = False
            self._loading = True
            self._error = None
            self._ready_event.clear()

            if not self._worker_python.exists():
                self._loading = False
                self._error = "Isolated voice_lab Python 3.11 runtime not found"
                self._ready_event.set()
                self._notify()
                return
            if not self._worker_script.exists() or not self._profile_path.exists():
                self._loading = False
                self._error = "F5-TTS worker script or JARVIS_SHAAN profile missing"
                self._ready_event.set()
                self._notify()
                return

            self._loader_thread = threading.Thread(
                target=self._start_worker_bg,
                name="jarvis-f5-loader",
                daemon=True,
            )
            self._loader_thread.start()
        self._notify()

    def _notify(self) -> None:
        if self._on_status_change:
            try:
                self._on_status_change()
            except Exception:  # noqa: BLE001
                pass

    def _start_worker_bg(self) -> None:
        try:
            env = os.environ.copy()
            env["JARVIS_F5_PROFILE"] = str(self._profile_path)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8:replace"
            self._stderr_tail.clear()
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                [str(self._worker_python), str(self._worker_script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(PROJECT_ROOT),
                env=env,
                creationflags=creationflags,
            )
            self._proc = proc
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc,),
                name="jarvis-f5-stderr",
                daemon=True,
            )
            self._stderr_thread.start()

            handshake = self._read_handshake(proc)
            if handshake is None or handshake.get("type") != "ready":
                err_msg = (
                    handshake.get("error")
                    if isinstance(handshake, dict) and handshake.get("error")
                    else "F5-TTS worker failed startup handshake"
                )
                self._mark_worker_failed(str(err_msg))
                self._terminate_proc(proc)
                return

            self._profile_name = str(handshake.get("profile", "JARVIS_SHAAN"))
            self._device = str(handshake.get("device", "cuda"))
            self._gpu_name = str(handshake.get("gpu_name", "CUDA GPU"))
            raw_vram = handshake.get("vram_mb")
            self._vram_mb = float(raw_vram) if raw_vram is not None else None
            raw_load = handshake.get("load_seconds")
            self._load_seconds = float(raw_load) if raw_load is not None else None

            self._stdout_thread = threading.Thread(
                target=self._read_stdout_loop,
                args=(proc,),
                name="jarvis-f5-stdout",
                daemon=True,
            )
            self._stdout_thread.start()

            self._ready = True
            self._loading = False
            self._error = None
            logger.info(
                "F5-TTS worker ready (%s on %s, load=%ss, vram=%sMB)",
                self._profile_name,
                self._device,
                self._load_seconds,
                self._vram_mb,
            )
            self._ready_event.set()
            self._notify()
        except Exception as exc:  # noqa: BLE001
            self._mark_worker_failed(f"Failed to start F5-TTS worker: {exc}")

    def _read_handshake(self, proc: subprocess.Popen[str]) -> dict[str, Any] | None:
        if proc.stdout is None:
            return None
        holder: dict[str, Any] = {}
        done = threading.Event()

        def _wait_line() -> None:
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    cleaned = line.strip()
                    if not cleaned:
                        continue
                    try:
                        holder["msg"] = json.loads(cleaned)
                        break
                    except json.JSONDecodeError:
                        continue
            except Exception as exc:  # noqa: BLE001
                holder["err"] = str(exc)
            finally:
                done.set()

        t = threading.Thread(target=_wait_line, daemon=True)
        t.start()
        deadline = time.monotonic() + self._startup_timeout
        while not done.is_set() and not self._stop_event.is_set():
            if time.monotonic() >= deadline:
                return {"type": "init_error", "error": "F5-TTS worker startup timed out"}
            if proc.poll() is not None and not done.is_set():
                done.wait(timeout=0.2)
                break
            done.wait(timeout=0.1)

        if "msg" in holder:
            return holder["msg"]
        if "err" in holder:
            return {"type": "init_error", "error": holder["err"]}
        return None

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                text = line.strip()
                if text:
                    self._stderr_tail.append(text)
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug("[f5-worker] %s", text)
        except Exception:  # noqa: BLE001
            pass

    def _read_stdout_loop(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        try:
            for raw in proc.stdout:
                cleaned = raw.strip()
                if not cleaned:
                    continue
                try:
                    msg = json.loads(cleaned)
                except json.JSONDecodeError:
                    continue
                req_id = msg.get("id")
                with self._resp_cond:
                    if isinstance(req_id, int):
                        if req_id in self._stale_ids:
                            self._stale_ids.discard(req_id)
                        else:
                            self._responses[req_id] = msg
                    self._resp_cond.notify_all()
        except Exception:  # noqa: BLE001
            pass
        finally:
            if not self._stop_event.is_set():
                self._mark_worker_failed("F5-TTS worker process exited unexpectedly")

    def _mark_worker_failed(self, error_msg: str) -> None:
        self._ready = False
        self._loading = False
        self._error = error_msg
        tail = " | ".join(list(self._stderr_tail)[-5:])
        if tail:
            logger.warning("F5-TTS provider failure: %s (worker stderr: %s)", error_msg, tail)
        else:
            logger.warning("F5-TTS provider failure: %s", error_msg)
        self._ready_event.set()
        with self._resp_cond:
            self._resp_cond.notify_all()
        self._notify()

    def wait_until_ready(
        self, timeout_seconds: float, cancel_event: threading.Event | None = None
    ) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        while not self._stop_event.is_set():
            if self.is_ready():
                return True
            if not self.is_loading():
                return False
            if cancel_event is not None and cancel_event.is_set():
                return False
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            self._ready_event.wait(timeout=min(0.08, rem))
        return False

    @staticmethod
    def _scale_pcm_volume(pcm_bytes: bytes, volume: float) -> bytes:
        vol = max(0.0, min(1.0, volume))
        if vol >= 0.99 or not pcm_bytes:
            return pcm_bytes
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) * vol
        return np.clip(arr, -32767.0, 32767.0).astype(np.int16).tobytes()

    def synthesize_pcm(
        self,
        text: str,
        *,
        rate: int,
        volume: float,
        cancel_event: threading.Event | None = None,
    ) -> SynthesisResult:
        if not self.is_ready():
            raise RuntimeError(self._error or "F5-TTS worker is not ready")
        if cancel_event is not None and cancel_event.is_set():
            return SynthesisResult(b"", 16000, self.provider_id, self._profile_name)

        # Calibrated empirical mapping: default 145 WPM -> speed=0.66 (~140-146 WPM)
        speed = max(0.54, min(1.15, round(0.66 * (rate / 145.0), 3)))
        with self._req_lock:
            proc = self._proc
            if proc is None or proc.stdin is None or proc.poll() is not None:
                raise RuntimeError("F5-TTS worker pipe unavailable")
            req_id = self._next_req_id
            self._next_req_id += 1
            safe_text = text.encode("utf-8", errors="ignore").decode("utf-8")
            payload = json.dumps(
                {"id": req_id, "cmd": "synthesize", "text": safe_text, "speed": speed},
                ensure_ascii=True,
            )
            try:
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
            except Exception as exc:  # noqa: BLE001
                self._mark_worker_failed(f"Failed to send request to F5-TTS worker: {exc}")
                raise RuntimeError(self._error) from exc

        deadline = time.monotonic() + self._infer_timeout
        with self._resp_cond:
            while True:
                if req_id in self._responses:
                    msg = self._responses.pop(req_id)
                    break
                if cancel_event is not None and cancel_event.is_set():
                    self._stale_ids.add(req_id)
                    return SynthesisResult(b"", 16000, self.provider_id, self._profile_name)
                if not self.is_ready() or self._stop_event.is_set():
                    raise RuntimeError(self._error or "F5-TTS worker disconnected mid-synthesis")
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self._stale_ids.add(req_id)
                    raise RuntimeError("F5-TTS synthesis timed out")
                self._resp_cond.wait(timeout=min(0.04, rem))

        if msg.get("type") == "error":
            err = str(msg.get("error") or "F5-TTS inference error")
            if "cuda" in err.lower() or "out of memory" in err.lower():
                self._mark_worker_failed(err)
            raise RuntimeError(err)

        pcm_b64 = str(msg.get("pcm_b64", ""))
        pcm_raw = base64.b64decode(pcm_b64) if pcm_b64 else b""
        pcm_scaled = self._scale_pcm_volume(pcm_raw, volume)
        raw_vram = msg.get("vram_mb")
        if raw_vram is not None:
            self._vram_mb = float(raw_vram)
        infer_s = float(msg.get("infer_seconds") or 0.0)

        return SynthesisResult(
            pcm_bytes=pcm_scaled,
            sample_rate=int(msg.get("sample_rate") or 16000),
            provider_id=self.provider_id,
            voice_label=self._profile_name,
            infer_seconds=infer_s,
            vram_mb=self._vram_mb,
            char_spans=msg.get("align_spans"),
        )

    def restart(self) -> None:
        """Terminate failed worker and re-trigger clean load."""
        proc = self._proc
        self._proc = None
        self._ready = False
        self._loading = False
        if proc is not None:
            self._terminate_proc(proc)
        self.initialize()

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[str]) -> None:
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass

    def shutdown(self) -> None:
        """Stop worker process and discard pending futures cleanly."""
        self._stop_event.set()
        self._ready = False
        self._loading = False
        self._ready_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            self._terminate_proc(proc)
        with self._resp_cond:
            self._resp_cond.notify_all()
