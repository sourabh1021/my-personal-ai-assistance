"""Empirical benchmark comparing whisper-large-v3 vs whisper-large-v3-turbo on 64 samples."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from groq import Groq  # noqa: E402

from config import get_settings  # noqa: E402
from voice.evaluation import (  # noqa: E402
    DEFAULT_EVALUATION_DATASET,
    add_synthetic_noise_pcm,
    compute_wer_cer,
    export_dataset_manifest,
)
from voice.speech_to_text import highpass_80hz, sinc_resample_mono  # noqa: E402


def _read_wav_as_16k_pcm(wav_path: Path) -> bytes:
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if ch > 1:
        arr = arr.reshape(-1, ch)[:, 0]
    if sr != 16000:
        arr = sinc_resample_mono(arr, sr, 16000)
    return np.clip(arr, -32767.0, 32767.0).astype(np.int16).tobytes()


def _pcm_to_wav_bytes(pcm_16k: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_16k)
    return buf.getvalue()


def _synth_sapi5_batch(samples: list[tuple[str, str]], out_dir: Path) -> None:
    """Synthesize spoken WAV files locally using Windows SAPI5 in a helper process."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ps_items = "\n".join(
        f"$s = {json.dumps(txt)}; $p = {json.dumps(str(out_dir / f'{sid}.wav'))}; "
        "$synth.SetOutputToWaveFile($p); $synth.Speak($s);"
        for sid, txt in samples
    )
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$synth.Rate = 0; "
        f"{ps_items}\n"
        "$synth.SetOutputToNull(); $synth.Dispose();"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        check=True,
        capture_output=True,
        text=True,
    )


def _transcribe(client: Groq, wav_bytes: bytes, model: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        resp = client.audio.transcriptions.create(
            file=("eval.wav", wav_bytes),
            model=model,
            response_format="verbose_json",
            language="en",
            temperature=0.0,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        text = str(getattr(resp, "text", "") or "").strip()
        segs = getattr(resp, "segments", None) or []
        avg_lp = None
        no_sp = None
        if segs:
            lps = [float(s.get("avg_logprob", 0.0)) for s in segs if isinstance(s, dict)]
            nsps = [float(s.get("no_speech_prob", 0.0)) for s in segs if isinstance(s, dict)]
            if lps:
                avg_lp = round(sum(lps) / len(lps), 3)
            if nsps:
                no_sp = round(max(nsps), 3)
        return {
            "ok": True,
            "text": text,
            "latency_ms": ms,
            "avg_logprob": avg_lp,
            "no_speech_prob": no_sp,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "text": "",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "error": str(exc),
        }


def main() -> int:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    settings = get_settings()
    if not settings.groq_api_key.strip():
        print("GROQ_API_KEY missing in .env; cannot run live Whisper benchmark.")
        return 1

    eval_dir = PROJECT_ROOT / "data" / "eval"
    export_dataset_manifest(eval_dir / "speech_dataset.json")
    client = Groq(api_key=settings.groq_api_key.strip(), timeout=20.0)

    with tempfile.TemporaryDirectory() as tmp:
        wav_dir = Path(tmp) / "wavs"
        print(f"Synthesizing {len(DEFAULT_EVALUATION_DATASET)} recorded eval clips via SAPI5...")
        _synth_sapi5_batch(
            [(s.sample_id, s.text) for s in DEFAULT_EVALUATION_DATASET],
            wav_dir,
        )

        # Representative 12 clean + 6 noisy samples (short, medium, long, Indian English, tech)
        pick_ids = {
            "short_01", "short_04", "short_08", "short_11",
            "med_01", "med_02", "med_05", "med_07",
            "long_01", "long_02", "long_05", "long_09",
        }
        selected = [s for s in DEFAULT_EVALUATION_DATASET if s.sample_id in pick_ids]
        noisy_ids = {"short_01", "short_11", "med_01", "med_05", "long_01", "long_05"}
        noisy_subset = [s for s in selected if s.sample_id in noisy_ids]

        models = ["whisper-large-v3", "whisper-large-v3-turbo"]
        results: dict[str, Any] = {
            m: {"clean": [], "noisy_raw": [], "noisy_proc": []} for m in models
        }

        print(
            f"Benchmarking {len(selected)} clean + {len(noisy_subset)} noisy samples x 2 models...",
            flush=True,
        )
        for idx, sample in enumerate(selected, 1):
            pcm_16k = _read_wav_as_16k_pcm(wav_dir / f"{sample.sample_id}.wav")
            wav_bytes = _pcm_to_wav_bytes(pcm_16k, 16000)
            for model in models:
                r = _transcribe(client, wav_bytes, model)
                wer, cer = compute_wer_cer(sample.text, r["text"])
                results[model]["clean"].append(
                    {
                        "id": sample.sample_id,
                        "bucket": sample.bucket,
                        "category": sample.category,
                        "ref": sample.text,
                        "hyp": r["text"],
                        "wer": wer,
                        "cer": cer,
                        "latency_ms": r["latency_ms"],
                        "avg_logprob": r.get("avg_logprob"),
                        "no_speech_prob": r.get("no_speech_prob"),
                        "ok": r["ok"],
                    }
                )
            print(f"  clean {idx}/{len(selected)} ({sample.sample_id}) done", flush=True)

        for idx, sample in enumerate(noisy_subset, 1):
            pcm_16k = _read_wav_as_16k_pcm(wav_dir / f"{sample.sample_id}.wav")
            noisy_pcm = add_synthetic_noise_pcm(pcm_16k, snr_db=8.0, seed=101)
            proc_pcm = highpass_80hz(noisy_pcm, 16000)
            for label, clip in (("noisy_raw", noisy_pcm), ("noisy_proc", proc_pcm)):
                wav_b = _pcm_to_wav_bytes(clip, 16000)
                for model in models:
                    r = _transcribe(client, wav_b, model)
                    wer, cer = compute_wer_cer(sample.text, r["text"])
                    results[model][label].append(
                        {
                            "id": sample.sample_id,
                            "bucket": sample.bucket,
                            "ref": sample.text,
                            "hyp": r["text"],
                            "wer": wer,
                            "cer": cer,
                            "latency_ms": r["latency_ms"],
                            "ok": r["ok"],
                        }
                    )
            print(f"  noisy {idx}/{len(noisy_subset)} ({sample.sample_id}) done", flush=True)

        summary: dict[str, Any] = {}
        for model in models:
            summary[model] = {}
            for split in ("clean", "noisy_raw", "noisy_proc"):
                rows = results[model][split]
                n = max(1, len(rows))
                summary[model][split] = {
                    "samples": len(rows),
                    "avg_wer": round(sum(x["wer"] for x in rows) / n, 4),
                    "avg_cer": round(sum(x["cer"] for x in rows) / n, 4),
                    "avg_latency_ms": round(sum(x["latency_ms"] for x in rows) / n, 1),
                    "failure_rate": round(sum(1 for x in rows if not x["ok"]) / n, 4),
                    "short_wer": round(
                        sum(x["wer"] for x in rows if x["bucket"] == "short")
                        / max(1, sum(1 for x in rows if x["bucket"] == "short")),
                        4,
                    ),
                    "long_wer": round(
                        sum(x["wer"] for x in rows if x["bucket"] == "long")
                        / max(1, sum(1 for x in rows if x["bucket"] == "long")),
                        4,
                    ),
                }

        report = {"summary": summary, "details": results}
        out_file = eval_dir / "whisper_benchmark_report.json"
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"Full benchmark written to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
