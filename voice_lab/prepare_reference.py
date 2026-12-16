"""Convert shaan-audio.mp3 to clean uncompressed WAV and extract clean speech excerpts."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import soundfile as sf

ROOT = Path(r"D:\python\jarvis 3.0")
SRC_MP3 = ROOT / "assets" / "voice_reference" / "shaan-audio.mp3"
REF_DIR = ROOT / "voice_lab" / "reference"
FULL_WAV = REF_DIR / "shaan_full_24k.wav"


def decode_mp3_to_float_mono(mp3_path: Path) -> tuple[np.ndarray, int]:
    container = av.open(str(mp3_path))
    stream = container.streams.audio[0]
    sr = stream.rate
    resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        for out_frame in resampler.resample(frame):
            arr = out_frame.to_ndarray().reshape(-1)
            chunks.append(arr.astype(np.float32))
    container.close()
    audio = np.concatenate(chunks)
    return audio, int(sr)


def find_silence_regions(
    audio: np.ndarray,
    sr: int,
    *,
    frame_ms: int = 20,
    thresh_db: float = -42.0,
    min_sil_ms: int = 220,
) -> list[tuple[float, float]]:
    step = int(sr * frame_ms / 1000)
    thresh_lin = 10 ** (thresh_db / 20.0)
    n_frames = len(audio) // step
    silent = []
    for i in range(n_frames):
        rms = float(np.sqrt(np.mean(audio[i * step : (i + 1) * step] ** 2)))
        silent.append(rms < thresh_lin)

    regions: list[tuple[float, float]] = []
    start_idx = None
    for i, is_sil in enumerate(silent):
        if is_sil and start_idx is None:
            start_idx = i
        elif not is_sil and start_idx is not None:
            dur_ms = (i - start_idx) * frame_ms
            if dur_ms >= min_sil_ms:
                regions.append((start_idx * frame_ms / 1000.0, i * frame_ms / 1000.0))
            start_idx = None
    if start_idx is not None:
        regions.append((start_idx * frame_ms / 1000.0, len(audio) / sr))
    return regions


def audio_metrics(samples: np.ndarray, sr: int) -> dict[str, object]:
    rms = float(np.sqrt(np.mean(samples ** 2)))
    peak = float(np.max(np.abs(samples)))
    clipped = int(np.sum(np.abs(samples) >= 0.999))
    return {
        "sample_rate_hz": sr,
        "channels": 1,
        "duration_s": round(len(samples) / sr, 3),
        "rms_dbfs": round(20 * np.log10(max(rms, 1e-9)), 2),
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
        "clipped_samples": clipped,
    }


def main() -> None:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    audio, sr = decode_mp3_to_float_mono(SRC_MP3)
    sf.write(str(FULL_WAV), audio, sr, subtype="PCM_16")
    full_info = audio_metrics(audio, sr)
    pauses = find_silence_regions(audio, sr, min_sil_ms=260)
    print("FULL_WAV:", FULL_WAV, json.dumps(full_info))
    print("PAUSES:", [(round(a, 2), round(b, 2), round(b - a, 2)) for a, b in pauses])

    # Build ~7–11s clean non-overlapping speech spans segmented cleanly at pause midpoints
    total_s = len(audio) / sr
    mid_cuts = [
        round((a + b) / 2.0, 3) for a, b in pauses if 0.5 < (a + b) / 2.0 < total_s - 0.5
    ]
    cuts = [0.0, *mid_cuts, round(total_s, 3)]
    print("ALL_PAUSE_CUTS:", cuts)

    # Select 4 diverse excerpts spanning greetings, status, processing, and closing (~7-11s each)
    segments: list[tuple[float, float]] = []
    cur_start = cuts[0]
    for c in cuts[1:]:
        if (c - cur_start) >= 6.8:
            segments.append((cur_start, c))
            cur_start = c
    print("CANDIDATE_SEGMENTS:", [(round(s, 2), round(e, 2), round(e - s, 2)) for s, e in segments])

    selected_indices = [0, 1, 3, 5] if len(segments) >= 6 else list(range(min(4, len(segments))))
    # Deduplicate preserving order
    chosen = []
    for idx in selected_indices:
        if 0 <= idx < len(segments) and idx not in chosen:
            chosen.append(idx)

    report = {"source_mp3": str(SRC_MP3), "full_wav": full_info, "excerpts": []}
    for out_i, seg_idx in enumerate(chosen, start=1):
        t0, t1 = segments[seg_idx]
        chunk = audio[int(t0 * sr) : int(t1 * sr)]
        # Trim leading/trailing pure dead silence leaving 120ms breath margin
        abs_c = np.abs(chunk)
        nz = np.where(abs_c > 0.008)[0]
        if len(nz) > 0:
            pad = int(0.12 * sr)
            i0 = max(0, int(nz[0]) - pad)
            i1 = min(len(chunk), int(nz[-1]) + pad)
            chunk = chunk[i0:i1]
        out_path = REF_DIR / f"excerpt_{out_i:02d}.wav"
        sf.write(str(out_path), chunk, sr, subtype="PCM_16")
        m = audio_metrics(chunk, sr)
        m["file"] = str(out_path)
        m["source_span_s"] = [round(t0, 2), round(t1, 2)]
        report["excerpts"].append(m)
        print(f"EXCERPT_{out_i:02d}:", json.dumps(m))

    (REF_DIR / "reference_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
