"""Controlled F5-TTS CUDA voice-cloning benchmark across all prepared reference excerpts."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROOT = Path(r"D:\python\jarvis 3.0")
VOICE_LAB = ROOT / "voice_lab"
REF_DIR = VOICE_LAB / "reference"
OUT_ROOT = VOICE_LAB / "outputs" / "f5_v1_base"
CACHE_DIR = VOICE_LAB / "models_cache"

os.environ["HF_HOME"] = str(CACHE_DIR)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from f5_tts.api import F5TTS  # noqa: E402


def _soundfile_torchaudio_load(uri, *args, **kwargs):
    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
    # torchaudio.load returns (channels, samples)
    return torch.from_numpy(data.T.copy()), int(sr)


torchaudio.load = _soundfile_torchaudio_load

TEST_PROMPTS: list[tuple[str, str]] = [
    (
        "01_startup_greeting",
        "Hello! My name is Jarvis. I am your personal AI assistant, "
        "and all essential systems are online. How can I assist you today?",
    ),
    (
        "02_conversational",
        "Artificial intelligence works by finding useful patterns in data "
        "so software can reason cleanly and help you make faster decisions.",
    ),
    (
        "03_long_explanation",
        "Neural networks process information through layers of connected weights that "
        "gradually adjust during training. At first their outputs are mostly random, "
        "yet as they compare predictions against real examples over thousands of iterations, "
        "each layer learns to capture meaningful features ranging from simple edges in images "
        "to deep contextual relationships across long paragraphs of text.",
    ),
    (
        "04_question",
        "Would you like me to open your development workspace and search "
        "for the latest project files?",
    ),
    (
        "05_warning",
        "Warning. CPU temperature is elevated above normal levels. "
        "Please verify that your cooling fan airflow is unobstructed.",
    ),
    (
        "06_confirmation",
        "Done. Your voice preferences and conversation settings have been saved safely.",
    ),
    (
        "07_pauses_transitions",
        "Understood. Let us check that carefully. First, I will verify the database "
        "connection. Second, I will confirm the audio pipeline is ready.",
    ),
]


def measure_audio(wav: np.ndarray, sr: int) -> dict[str, object]:
    rms = float(np.sqrt(np.mean(wav ** 2)))
    peak = float(np.max(np.abs(wav)))
    clipped = int(np.sum(np.abs(wav) >= 0.999))
    return {
        "sample_rate_hz": sr,
        "duration_s": round(len(wav) / sr, 3),
        "rms_dbfs": round(20 * np.log10(max(rms, 1e-9)), 2),
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
        "clipped_samples": clipped,
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU required for benchmark"
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tts = F5TTS(
        model="F5TTS_v1_Base",
        ode_method="euler",
        use_ema=True,
        device="cuda",
        hf_cache_dir=str(CACHE_DIR),
    )
    load_s = time.perf_counter() - t0
    load_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(
        f"MODEL_LOADED: model=F5TTS_v1_Base device={tts.device} "
        f"load_s={load_s:.2f} load_vram_mb={load_vram_mb:.1f}"
    )

    excerpts = sorted(REF_DIR.glob("excerpt_*.wav"))
    benchmark_results: dict[str, object] = {
        "model": "F5TTS_v1_Base",
        "device": str(tts.device),
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cold_load_seconds": round(load_s, 3),
        "load_peak_vram_mb": round(load_vram_mb, 1),
        "inference_settings": {
            "nfe_step": 32,
            "cfg_strength": 2.0,
            "sway_sampling_coef": -1.0,
            "speed": 1.0,
            "target_rms": 0.1,
            "cross_fade_duration": 0.15,
            "ode_method": "euler",
            "seed": 42,
        },
        "excerpts": {},
    }

    for ex_wav in excerpts:
        ex_id = ex_wav.stem
        ex_txt = ex_wav.with_suffix(".txt")
        ref_text = ex_txt.read_text(encoding="utf-8").strip()
        ex_out_dir = OUT_ROOT / ex_id
        ex_out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== BENCHMARKING {ex_id} (ref_text_len={len(ref_text)}) ===")

        runs = []
        for idx, (prompt_id, prompt_text) in enumerate(TEST_PROMPTS):
            out_wav = ex_out_dir / f"{prompt_id}.wav"
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t_inf0 = time.perf_counter()
            wav, sr, _ = tts.infer(
                ref_file=str(ex_wav),
                ref_text=ref_text,
                gen_text=prompt_text,
                nfe_step=32,
                cfg_strength=2.0,
                sway_sampling_coef=-1.0,
                speed=1.0,
                target_rms=0.1,
                cross_fade_duration=0.15,
                remove_silence=False,
                seed=42 + idx,
                file_wave=str(out_wav),
            )
            torch.cuda.synchronize()
            inf_s = time.perf_counter() - t_inf0
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            # Re-read exported wav for exact file stats
            saved_wav, saved_sr = sf.read(str(out_wav), dtype="float32")
            metrics = measure_audio(saved_wav, saved_sr)
            dur = float(metrics["duration_s"])
            rtf = round(inf_s / max(dur, 0.01), 3)
            rec = {
                "prompt_id": prompt_id,
                "prompt_text": prompt_text,
                "out_wav": str(out_wav),
                "infer_s": round(inf_s, 3),
                "rtf": rtf,
                "peak_vram_mb": round(peak_vram_mb, 1),
                **metrics,
            }
            runs.append(rec)
            print(
                f"  {prompt_id}: infer_s={rec['infer_s']}s dur={dur}s rtf={rtf} "
                f"vram={rec['peak_vram_mb']}MB rms={rec['rms_dbfs']}dBFS"
            )

        benchmark_results["excerpts"][ex_id] = {
            "ref_wav": str(ex_wav),
            "ref_text": ref_text,
            "avg_rtf": round(sum(r["rtf"] for r in runs) / len(runs), 3),
            "max_peak_vram_mb": max(r["peak_vram_mb"] for r in runs),
            "runs": runs,
        }

    summary_path = VOICE_LAB / "outputs" / "f5_benchmark_results.json"
    summary_path.write_text(json.dumps(benchmark_results, indent=2), encoding="utf-8")
    print(f"\nBENCHMARK_DONE summary={summary_path}")


if __name__ == "__main__":
    main()
