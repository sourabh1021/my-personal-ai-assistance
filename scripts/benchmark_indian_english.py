"""Empirical Before/After benchmark on Indian-English speech (F5-TTS JARVIS_SHAAN + noise/array)."""

from __future__ import annotations

import io
import json
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from groq import Groq  # noqa: E402

from config import get_settings  # noqa: E402
from voice.evaluation import add_synthetic_noise_pcm  # noqa: E402
from voice.indian_english_eval import (  # noqa: E402
    INDIAN_ENGLISH_EVAL_DATASET,
    evaluate_prediction,
    export_indian_english_manifest,
)
from voice.speech_to_text import SpeechToTextEngine, sinc_resample_mono  # noqa: E402
from voice.tts_providers.f5_tts_provider import F5TtsProvider  # noqa: E402
from voice.vad import DEFAULT_VAD_MODEL_PATH, SileroVadDetector, SpeechEndpointDetector  # noqa: E402


def _simulate_comb_filtered_array(pcm_16k: bytes, delay_samples: int = 3) -> bytes:
    """Simulate legacy multi-mic averaging with ~0.19 ms acoustic bezel delay (comb filtering)."""
    arr = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32)
    if arr.size <= delay_samples:
        return pcm_16k
    delayed = np.empty_like(arr)
    delayed[:delay_samples] = arr[:delay_samples]
    delayed[delay_samples:] = arr[:-delay_samples]
    # Sum slightly attenuated opposite phase/delayed channel (destroys high consonants)
    mixed = 0.55 * arr + 0.45 * delayed
    return np.clip(mixed, -32767.0, 32767.0).astype(np.int16).tobytes()


def _pcm_to_wav_bytes(pcm_16k: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_16k)
    return buf.getvalue()


def main() -> int:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    settings = get_settings()
    if not settings.groq_api_key.strip():
        print("GROQ_API_KEY missing in .env; cannot run live Whisper benchmark.")
        return 1

    eval_dir = PROJECT_ROOT / "data" / "eval"
    export_indian_english_manifest(eval_dir / "indian_english_dataset.json")

    # Select balanced 14 Indian-English utterances spanning all key categories & lengths
    selected_ids = {
        "ie_sh1", "ie_sh3", "ie_sh5",
        "ie_a1", "ie_a5", "ie_w1",
        "ie_f2", "ie_y2", "ie_t2", "ie_t3",
        "ie_n1", "ie_n4", "ie_l1", "ie_l2",
    }
    samples = [s for s in INDIAN_ENGLISH_EVAL_DATASET if s.sample_id in selected_ids]

    print(
        "Booting local JARVIS_SHAAN F5-TTS worker for Indian-English audio synthesis...",
        flush=True,
    )
    f5 = F5TtsProvider()
    f5.initialize()
    if not f5.wait_until_ready(90.0):
        print(
            f"F5-TTS worker failed ({f5.last_error}); cannot synthesize Indian-English audio.",
            flush=True,
        )
        return 1

    client = Groq(api_key=settings.groq_api_key.strip(), timeout=20.0)
    vad = SileroVadDetector(model_path=DEFAULT_VAD_MODEL_PATH, sample_rate=16000)
    improved_stt = SpeechToTextEngine(
        groq_api_key=settings.groq_api_key,
        primary_model=settings.stt_primary_model,
        secondary_model=settings.stt_secondary_model,
        language=settings.stt_language,
    )

    before_rows: list[dict[str, Any]] = []
    after_rows: list[dict[str, Any]] = []

    try:
        for idx, sample in enumerate(samples, 1):
            synth = f5.synthesize_pcm(sample.text, rate=155, volume=1.0)
            if not synth.pcm_bytes:
                print(f"Skipping empty synthesis for {sample.sample_id}", flush=True)
                continue
            arr = np.frombuffer(synth.pcm_bytes, dtype=np.int16).astype(np.float32)
            if synth.sample_rate != 16000:
                arr = sinc_resample_mono(arr, synth.sample_rate, 16000)
            clean_16k = np.clip(arr, -32767.0, 32767.0).astype(np.int16).tobytes()

            # Leading/trailing silence (0.4s) + +12 dB SNR noise + comb-filtered legacy audio
            silence_pad = np.zeros(int(16000 * 0.4), dtype=np.int16).tobytes()
            clean_padded = silence_pad + clean_16k + silence_pad
            noisy_clean_ch = add_synthetic_noise_pcm(clean_padded, snr_db=12.0, seed=idx + 7)
            legacy_comb_audio = _simulate_comb_filtered_array(noisy_clean_ch, delay_samples=4)

            # BEFORE: legacy promptless turbo on comb-filtered noisy audio
            t0 = time.perf_counter()
            try:
                resp_old = client.audio.transcriptions.create(
                    file=("legacy.wav", _pcm_to_wav_bytes(legacy_comb_audio, 16000)),
                    model="whisper-large-v3-turbo",
                    response_format="json",
                    language="en",
                    temperature=0.0,
                )
                hyp_old = str(getattr(resp_old, "text", "") or "").strip()
                ok_old = True
            except Exception:  # noqa: BLE001
                hyp_old = ""
                ok_old = False
            lat_old = round((time.perf_counter() - t0) * 1000.0, 1)
            before_rows.append(evaluate_prediction(sample, hyp_old, latency_ms=lat_old, ok=ok_old))

            # AFTER: dominant clean channel -> Silero VAD -> Hybrid Whisper + vocab prompt
            vad.reset()
            detector = SpeechEndpointDetector(vad)
            captured = b""
            for off in range(0, len(noisy_clean_ch) - 1024, 1024):
                frame = noisy_clean_ch[off : off + 1024]
                frame_rms = float(
                    np.sqrt(np.mean(np.frombuffer(frame, dtype=np.int16).astype(np.float64) ** 2))
                )
                r_vad = detector.process_frame(
                    frame,
                    rms=frame_rms,
                    speech_threshold=220.0,
                    ambient_rms=80.0,
                )
                if r_vad.utterance_pcm is not None:
                    captured = r_vad.utterance_pcm
                    break
            target_audio = captured if captured else noisy_clean_ch
            res_new = improved_stt.transcribe_pcm(target_audio, 16000)
            after_rows.append(
                evaluate_prediction(
                    sample,
                    res_new.text,
                    latency_ms=res_new.latency_ms or 0.0,
                    ok=(res_new.status == "ok"),
                )
            )
            print(
                f"  [{idx}/{len(samples)}] {sample.sample_id}: "
                f"before WER={before_rows[-1]['wer']} -> after WER={after_rows[-1]['wer']}",
                flush=True,
            )
            time.sleep(0.35)

        # False speech acceptance check on 6 non-speech bursts (energy VAD vs Silero + Gate)
        rng = np.random.default_rng(99)
        false_before = 0
        false_after = 0
        for n_i in range(6):
            burst = (
                (rng.normal(0.0, 1.0, size=16000) * (150.0 + n_i * 80.0))
                .astype(np.int16)
                .tobytes()
            )
            rms_b = float(
                np.sqrt(np.mean(np.frombuffer(burst, dtype=np.int16).astype(np.float64) ** 2))
            )
            if rms_b >= 250.0:  # legacy energy-only threshold triggers ASR
                false_before += 1
            vad.reset()
            det = SpeechEndpointDetector(vad)
            hit = False
            for off in range(0, len(burst) - 1024, 1024):
                out_v = det.process_frame(
                    burst[off : off + 1024],
                    rms=rms_b,
                    speech_threshold=250.0,
                    ambient_rms=80.0,
                )
                if out_v.utterance_pcm is not None:
                    hit = True
                    break
            if hit:
                false_after += 1

        def _agg(rows: list[dict[str, Any]], false_cnt: int) -> dict[str, Any]:
            n = max(1, len(rows))
            short_r = [r for r in rows if r["bucket"] == "short"]
            long_r = [r for r in rows if r["bucket"] == "long"]
            tech_r = [r for r in rows if r["term_accuracy"] is not None]
            return {
                "samples": len(rows),
                "avg_wer": round(sum(r["wer"] for r in rows) / n, 4),
                "avg_cer": round(sum(r["cer"] for r in rows) / n, 4),
                "short_command_accuracy": round(
                    sum(1 for r in short_r if r["wer"] <= 0.15) / max(1, len(short_r)), 4
                ),
                "long_sentence_accuracy": round(
                    sum(1.0 - min(1.0, r["wer"]) for r in long_r) / max(1, len(long_r)), 4
                ),
                "technical_word_accuracy": round(
                    sum(r["term_accuracy"] for r in tech_r) / max(1, len(tech_r)), 4
                ),
                "first_word_preservation": round(
                    sum(1 for r in rows if r["first_word_ok"]) / n, 4
                ),
                "last_word_preservation": round(
                    sum(1 for r in rows if r["last_word_ok"]) / n, 4
                ),
                "false_speech_acceptance_rate": round(false_cnt / 6.0, 4),
                "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 1),
                "failure_rate": round(sum(1 for r in rows if not r["ok"]) / n, 4),
            }

        summary = {
            "audio_source": "f5_tts_jarvis_shaan_indian_english_synthesized_plus_12dB_noise",
            "before_legacy_pipeline": _agg(before_rows, false_before),
            "after_overhauled_pipeline": _agg(after_rows, false_after),
        }
        report_file = eval_dir / "indian_english_benchmark_report.json"
        report_file.write_text(
            json.dumps({"summary": summary, "before": before_rows, "after": after_rows}, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        f5.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
