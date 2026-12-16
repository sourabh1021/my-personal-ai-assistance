"""Fast isolated Python 3.11 + CUDA F5-TTS + concurrent MMS_FA worker."""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import threading
import time
import types
from math import gcd
from pathlib import Path
from typing import Any

# Save clean pipe for JSON IPC so third-party print() logs go safely to stderr
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
IPC_STDOUT = sys.stdout
if hasattr(IPC_STDOUT, "reconfigure"):
    IPC_STDOUT.reconfigure(encoding="utf-8", errors="replace")
sys.stdout = sys.stderr

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE_PATH = ROOT / "voice_lab" / "profiles" / "JARVIS_SHAAN.json"
PROFILE_PATH = Path(os.environ.get("JARVIS_F5_PROFILE", str(DEFAULT_PROFILE_PATH)))


def _emit(payload: dict[str, Any]) -> None:
    IPC_STDOUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    IPC_STDOUT.flush()


def _load_profile(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Voice profile not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _resample_to_16k_int16(wav_float: Any, src_sr: int) -> bytes:
    import numpy as np
    from scipy.signal import resample_poly

    arr = np.asarray(wav_float, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    if src_sr == 24000:
        arr_16k = resample_poly(arr, 2, 3)
    elif src_sr != 16000:
        g = gcd(src_sr, 16000)
        arr_16k = resample_poly(arr, 16000 // g, src_sr // g)
    else:
        arr_16k = arr
    clipped = np.clip(arr_16k, -0.99, 0.99)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def main() -> int:
    try:
        profile = _load_profile(PROFILE_PATH)
        model_cfg = profile["model"]
        ref_cfg = profile["reference"]
        inf_cfg = profile["inference_settings"]

        cache_dir = Path(model_cfg["cache_dir"])
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        os.environ["TORCH_HOME"] = str(cache_dir / "torch")
        if (cache_dir / "models--charactr--vocos-mel-24khz").exists():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        t0 = time.perf_counter()
        import soundfile as sf
        import torch
        import torchaudio
        from safetensors.torch import load_file, save_file
        from vocos import Vocos

        # Bypass f5_tts/model/__init__.py (which drags Trainer/transformers/distributed = +12s)
        sp_f5 = ROOT / "voice_lab" / ".venv" / "Lib" / "site-packages" / "f5_tts"
        if "f5_tts" not in sys.modules:
            pkg = types.ModuleType("f5_tts")
            pkg.__path__ = [str(sp_f5)]
            sys.modules["f5_tts"] = pkg
        if "f5_tts.model" not in sys.modules:
            m_pkg = types.ModuleType("f5_tts.model")
            m_pkg.__path__ = [str(sp_f5 / "model")]
            sys.modules["f5_tts.model"] = m_pkg

        from f5_tts.model.backbones.dit import DiT
        from f5_tts.model.cfm import CFM
        from f5_tts.model.utils import convert_char_to_pinyin, get_tokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        use_fp16 = bool(inf_cfg.get("fp16", True)) and device == "cuda"
        model_dtype = torch.float16 if use_fp16 else torch.float32
        nfe_step = int(inf_cfg.get("nfe_step", 14))
        cfg_strength = float(inf_cfg.get("cfg_strength", 2.0))
        sway_coef = float(inf_cfg.get("sway_sampling_coef", -1.0))
        target_rms = float(inf_cfg.get("target_rms", 0.1))
        target_sr = int(inf_cfg.get("output_sample_rate_hz", 24000))
        hop_length = 256

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # Load MMS_FA in parallel so forced-alignment load adds ~0s to critical startup path
        fa_holder: dict[str, Any] = {
            "model": None,
            "tokenizer": None,
            "aligner": None,
            "labels": (),
            "sr": 16000,
        }

        def _load_mms_fa() -> None:
            try:
                bundle = torchaudio.pipelines.MMS_FA
                fa_holder["model"] = bundle.get_model(with_star=False).to(device).eval()
                fa_holder["tokenizer"] = bundle.get_tokenizer()
                fa_holder["aligner"] = bundle.get_aligner()
                fa_holder["labels"] = tuple(bundle.get_labels(star=None))
                fa_holder["sr"] = int(bundle.sample_rate)
            except Exception as fa_exc:  # noqa: BLE001
                print(f"MMS_FA optional load skipped: {fa_exc}", file=sys.stderr)

        fa_thread = threading.Thread(target=_load_mms_fa, name="jarvis-mms-fa-loader", daemon=True)
        fa_thread.start()

        # Load Vocos directly from cached local snapshot (avoids HF lock/head checks)
        vocos_snaps_dir = cache_dir / "models--charactr--vocos-mel-24khz" / "snapshots"
        if vocos_snaps_dir.exists() and any(vocos_snaps_dir.iterdir()):
            snap = next(vocos_snaps_dir.iterdir())
            vocoder = Vocos.from_hparams(str(snap / "config.yaml"))
            voc_sd = torch.load(
                str(snap / "pytorch_model.bin"),
                map_location="cpu",
                weights_only=True,
            )
            vocoder.load_state_dict(voc_sd)
            del voc_sd
        else:
            vocoder = Vocos.from_pretrained("charactr/vocos-mel-24khz")
        vocoder = vocoder.eval().to(device)

        # Load F5TTS_v1_Base DiT + CFM directly in native FP16
        vocab_path = str(sp_f5 / "infer" / "examples" / "vocab.txt")
        vocab_char_map, vocab_size = get_tokenizer(vocab_path, "custom")
        backbone = DiT(
            dim=1024,
            depth=22,
            heads=16,
            ff_mult=2,
            text_dim=512,
            conv_layers=4,
            text_num_embeds=vocab_size,
            mel_dim=100,
        )
        ema_model = CFM(
            transformer=backbone,
            mel_spec_kwargs={
                "n_fft": 1024,
                "hop_length": hop_length,
                "win_length": 1024,
                "n_mel_channels": 100,
                "target_sample_rate": target_sr,
                "mel_spec_type": "vocos",
            },
            odeint_kwargs={"method": str(inf_cfg.get("ode_method", "euler"))},
            vocab_char_map=vocab_char_map,
        ).to(model_dtype)

        ckpt_path = Path(model_cfg.get("checkpoint_path", ""))
        fp16_cache_path = cache_dir / "f5_v1_base_ema_fp16.safetensors"
        if use_fp16 and fp16_cache_path.exists():
            ema_sd = load_file(str(fp16_cache_path), device="cpu")
            ema_model.load_state_dict(ema_sd, strict=False, assign=True)
            del ema_sd
            ema_model = ema_model.to(device).eval()
            if device == "cuda":
                torch.cuda.empty_cache()
        else:
            if not ckpt_path.exists():
                raise FileNotFoundError(f"F5-TTS checkpoint missing: {ckpt_path}")
            sd_raw = load_file(str(ckpt_path), device="cpu")
            ignored = {
                "initted",
                "step",
                "mel_spec.mel_stft.mel_scale.fb",
                "mel_spec.mel_stft.spectrogram.window",
            }
            ema_sd = {
                k.replace("ema_model.", ""): v.to(model_dtype)
                for k, v in sd_raw.items()
                if k.startswith("ema_model.") and k.replace("ema_model.", "") not in ignored
            }
            del sd_raw
            if use_fp16:
                try:
                    save_file(ema_sd, str(fp16_cache_path))
                except Exception:  # noqa: BLE001
                    pass
            ema_model.load_state_dict(ema_sd, strict=False)
            del ema_sd
            ema_model = ema_model.to(device).eval()

        # Pre-cache preprocessed reference conditioning tensor ONCE on GPU
        ref_wav = str(ref_cfg["audio_path"])
        ref_text = str(ref_cfg["transcript"]).strip()
        if not Path(ref_wav).exists():
            raise FileNotFoundError(f"Reference WAV missing: {ref_wav}")

        ref_data, ref_sr = sf.read(ref_wav, dtype="float32", always_2d=True)
        ref_tensor = torch.from_numpy(ref_data.T).mean(dim=0, keepdim=True)
        if int(ref_sr) != target_sr:
            ref_tensor = torchaudio.transforms.Resample(int(ref_sr), target_sr)(ref_tensor)
        ref_rms = torch.sqrt(torch.mean(torch.square(ref_tensor)))
        if float(ref_rms) < target_rms:
            ref_tensor = ref_tensor * target_rms / ref_rms
        cond_gpu = ref_tensor.to(device=device, dtype=model_dtype)
        ref_text_proc = f"{ref_text} "
        ref_audio_len = cond_gpu.shape[-1] // hop_length
        ref_text_len = max(1, len(ref_text_proc.encode("utf-8")))

        def _synthesize_and_align(
            gen_text: str, *, speed: float
        ) -> tuple[Any, list[dict[str, Any]] | None, float, float]:
            gen_text = gen_text.encode("utf-8", errors="ignore").decode("utf-8")
            local_speed = max(0.48, speed * 0.72) if len(gen_text.encode("utf-8")) < 8 else speed
            final_text_list = convert_char_to_pinyin([ref_text_proc + gen_text])
            gen_text_len = max(1, len(gen_text.encode("utf-8")))
            duration = ref_audio_len + int(
                ref_audio_len / ref_text_len * gen_text_len / local_speed
            )

            if device == "cuda":
                torch.cuda.synchronize()
            t_inf0 = time.perf_counter()
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
                    generated, _ = ema_model.sample(
                        cond=cond_gpu,
                        text=final_text_list,
                        duration=duration,
                        steps=nfe_step,
                        cfg_strength=cfg_strength,
                        sway_sampling_coef=sway_coef,
                    )
                generated = generated.to(torch.float32)[:, ref_audio_len:, :].permute(0, 2, 1)
                wave_t = vocoder.decode(generated)
                if float(ref_rms) < target_rms:
                    wave_t = wave_t * ref_rms / target_rms
            if device == "cuda":
                torch.cuda.synchronize()
            t_inf1 = time.perf_counter()

            if fa_thread.is_alive():
                fa_thread.join(timeout=2.0)
            fa_model = fa_holder["model"]
            fa_tokenizer = fa_holder["tokenizer"]
            fa_aligner = fa_holder["aligner"]
            fa_labels = fa_holder["labels"]
            fa_sr = int(fa_holder["sr"])

            align_spans: list[dict[str, Any]] | None = None
            t_fa0 = time.perf_counter()
            if fa_model is not None and fa_tokenizer is not None and fa_aligner is not None:
                words_raw = re.findall(r"[A-Za-z0-9']+", gen_text)
                words_fa = [re.sub(r"[^a-z']", "", w.lower()) for w in words_raw]
                words_fa = [w for w in words_fa if any("a" <= c <= "z" for c in w)]
                if words_fa and wave_t.numel() > 400:
                    try:
                        with torch.inference_mode():
                            wav_16k = torchaudio.functional.resample(
                                wave_t.reshape(1, -1).to(torch.float32),
                                target_sr,
                                fa_sr,
                            )
                            emission, _ = fa_model(wav_16k)
                        tokenized = fa_tokenizer(words_fa)
                        spans_per_word = fa_aligner(emission[0], tokenized)
                        ratio = wav_16k.shape[1] / emission.shape[1] / fa_sr
                        align_spans = [
                            {
                                "word": word_str,
                                "chars": [
                                    {
                                        "c": fa_labels[s.token],
                                        "s": max(0, int(round(s.start * ratio * 1000.0))),
                                        "e": max(0, int(round(s.end * ratio * 1000.0))),
                                    }
                                    for s in wspans
                                ],
                            }
                            for word_str, wspans in zip(words_fa, spans_per_word, strict=True)
                        ]
                    except Exception:  # noqa: BLE001
                        align_spans = None
            if device == "cuda":
                torch.cuda.synchronize()
            t_fa1 = time.perf_counter()

            wave_np = wave_t.squeeze().detach().cpu().numpy()
            return (
                wave_np,
                align_spans,
                round(t_inf1 - t_inf0, 3),
                round((t_fa1 - t_fa0) * 1000.0, 1),
            )

        # Warm CUDA SDPA/Conv kernels BEFORE announcing ready
        _warm_spd = float(inf_cfg.get("speed", 0.66))
        _synthesize_and_align("System ready.", speed=_warm_spd)
        _synthesize_and_align("Hello.", speed=_warm_spd)
        if fa_thread.is_alive():
            fa_thread.join(timeout=4.0)

        load_s = round(time.perf_counter() - t0, 3)
        vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            if device == "cuda"
            else 0.0
        )

        _emit(
            {
                "type": "ready",
                "profile": profile.get("profile_name", "JARVIS_SHAAN"),
                "model": str(model_cfg.get("name", "F5TTS_v1_Base")),
                "device": device,
                "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                "load_seconds": load_s,
                "vram_mb": vram_mb,
                "warmed_up": True,
                "mms_fa_ready": fa_holder["model"] is not None,
            }
        )
    except Exception as exc:  # noqa: BLE001
        _emit({"type": "init_error", "error": f"{type(exc).__name__}: {exc}"})
        return 1

    # Request loop
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit({"type": "error", "id": None, "error": f"Invalid JSON request: {exc}"})
            continue

        cmd = req.get("cmd")
        req_id = req.get("id")
        if cmd == "shutdown":
            _emit({"type": "shutdown_ack", "id": req_id})
            return 0
        if cmd == "ping":
            cur_vram = (
                round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
                if device == "cuda"
                else 0.0
            )
            _emit({"type": "pong", "id": req_id, "device": device, "vram_mb": cur_vram})
            continue
        if cmd != "synthesize":
            _emit({"type": "error", "id": req_id, "error": f"Unknown command: {cmd}"})
            continue

        text = str(req.get("text", "")).strip()
        if not text:
            _emit(
                {
                    "type": "audio",
                    "id": req_id,
                    "pcm_b64": "",
                    "sample_rate": 16000,
                    "vram_mb": vram_mb,
                }
            )
            continue

        speed = float(req.get("speed", inf_cfg.get("speed", 0.66)))
        speed = max(0.52, min(1.25, speed))
        try:
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            wav, align_spans, infer_s, align_ms = _synthesize_and_align(text, speed=speed)
            peak_vram = (
                round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
                if device == "cuda"
                else 0.0
            )

            if wav is None or wav.size == 0:
                _emit(
                    {
                        "type": "audio",
                        "id": req_id,
                        "pcm_b64": "",
                        "sample_rate": 16000,
                        "vram_mb": peak_vram,
                        "infer_seconds": infer_s,
                    }
                )
                continue

            pcm_16k = _resample_to_16k_int16(wav, target_sr)
            _emit(
                {
                    "type": "audio",
                    "id": req_id,
                    "pcm_b64": base64.b64encode(pcm_16k).decode("ascii"),
                    "sample_rate": 16000,
                    "vram_mb": peak_vram,
                    "infer_seconds": infer_s,
                    "align_ms": align_ms,
                    "align_spans": align_spans,
                }
            )
        except Exception as exc:  # noqa: BLE001
            _emit({"type": "error", "id": req_id, "error": f"{type(exc).__name__}: {exc}"})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
