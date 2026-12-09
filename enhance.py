#!/usr/bin/env python
"""Studio-quality voice enhancement, fully local and resource-capped.

Pipeline: decode (ffmpeg) -> Resemble Enhance (neural denoise + generative
restoration to 44.1 kHz) -> mastering chain (high-pass, de-esser, compressor,
EBU R128 loudness normalization to podcast standard) -> encode.

Designed to leave the machine usable while it runs: the model stage uses the
Apple GPU only in an isolated, memory-capped subprocess (CPU fallback), the
rest runs on capped CPU threads, small processing chunks, progress + ETA on
every chunk.

Usage:
    ./enhance input.mp3                  # writes input_studio.mp3
    ./enhance input.mp3 out.wav          # output format follows extension
    ./enhance input.mp3 --denoise-only   # skip generative stage (faster, subtler)
    ./enhance input.mp3 --nfe 64         # more diffusion steps = better, slower
    ./enhance input.mp3 --threads 2      # even gentler on the machine
"""

import argparse
import gc
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RUN_DIR = PROJECT_DIR / "models" / "enhancer_stage2"

# Tuned via blind A/B testing against a commercial reference, with human and
# AI (Gemini) listening feedback: chest warmth (160 Hz shelf, 400 Hz fill),
# a small 280 Hz dip for articulation, air shelves at 9-10 kHz, light 2:1
# compression, -19 LUFS. Peak clipping is handled upstream in main().
_TONE = (
    "bass=g=3.5:f=160,"
    "equalizer=f=400:t=q:w=1.2:g=1.5,"
    "equalizer=f=280:t=q:w=0.9:g=-1.5,"
    "treble=g=2.5:f=9000,"
    "treble=g=1:f=10000,"
    "deesser,"
)
MASTER_PRESETS = {
    "podcast": (
        _TONE +
        "acompressor=threshold=-22dB:ratio=2:attack=10:release=180:makeup=3,"
        "alimiter=limit=0.89:level=false,"
        "loudnorm=I=-19:TP=-1.5:LRA=6,"
        "aresample=44100"  # loudnorm silently upsamples to 192 kHz
    ),
    # Same tone, even lighter dynamics.
    "natural": (
        _TONE +
        "acompressor=threshold=-20dB:ratio=1.7:attack=12:release=220:makeup=2,"
        "alimiter=limit=0.89:level=false,"
        "loudnorm=I=-19:TP=-1.5:LRA=7,"
        "aresample=44100"
    ),
}


def parse_args():
    cpu_count = os.cpu_count() or 4
    parser = argparse.ArgumentParser(description="Enhance a voice recording to studio quality (local, private).")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--denoise-only", action="store_true", help="neural denoise without generative restoration")
    parser.add_argument("--no-master", action="store_true", help="skip EQ/compression/loudness mastering")
    parser.add_argument("--preview", type=float, default=None, metavar="SECONDS",
                        help="process only the first N seconds - a quick sample instead of the full run")
    parser.add_argument("--no-clarity", action="store_true",
                        help="skip the ClearerVoice clarity front-end (cleans the recording "
                             "before re-synthesis; improves word intelligibility)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"],
                        help="auto (default): try Apple GPU in an isolated, memory-capped "
                             "subprocess, fall back to cpu on any failure. gpu is ~4-5x faster.")
    parser.add_argument("--preset", default="podcast", choices=sorted(MASTER_PRESETS),
                        help="mastering flavor: 'podcast' (warm, produced, -16 LUFS) or "
                             "'natural' (neutral, dynamic, -19 LUFS). default podcast")
    parser.add_argument("--threads", type=int, default=max(1, cpu_count // 2),
                        help=f"CPU threads for the model (default {max(1, cpu_count // 2)} of {cpu_count}, "
                             "leaving the rest for the OS)")
    parser.add_argument("--chunk-seconds", type=float, default=10.0,
                        help="audio chunk size; smaller = less RAM, default 10")
    parser.add_argument("--nfe", type=int, default=64, help="diffusion solver steps (quality vs speed), default 64")
    parser.add_argument("--lambd", type=float, default=0.4,
                        help="denoise strength 0..1, default 0.4 (higher gets watery)")
    parser.add_argument("--no-blend", action="store_true",
                        help="skip blending in the phase-preserving denoised original (see --blend)")
    parser.add_argument("--blend", type=float, default=0.25,
                        help="how much DeepFilterNet-denoised original to mix in for natural "
                             "voice grain, 0..1, default 0.25")
    parser.add_argument("--tau", type=float, default=0.5, help="prior temperature 0..1, default 0.5")
    parser.add_argument("--engine", default="torch", choices=["torch", "mlx"],
                        help="runtime for the clarity and blend-denoise stages: 'torch' (default) "
                             "or 'mlx' (native Apple GPU via .venv-mlx, experimental)")
    return parser.parse_args()


ARGS = parse_args()

# Cap math-library threads BEFORE torch/numpy get imported.
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = str(ARGS.threads)
# GPU history: MPS once froze a 16 GB machine (unbounded memory) and later
# silently corrupted vocoder output (Metal convs >65535 channels). Both are
# solved in gpu_runner.py: hard memory caps that error cleanly, subprocess
# isolation, chunked convs verified bit-accurate vs CPU. The model stage runs
# on GPU when available; everything else stays on CPU. --device cpu opts out.


def ffmpeg_exe():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args):
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args]
    subprocess.run(cmd, check=True)


def decode_to_wav(src: Path, dst: Path, seconds: float | None = None):
    args = ["-i", str(src)]
    if seconds:
        args += ["-t", str(seconds)]
    run_ffmpeg([*args, "-ac", "1", "-ar", "44100", "-c:a", "pcm_f32le", str(dst)])


def encode_output(src: Path, dst: Path, master: bool, preset: str = "podcast"):
    args = ["-i", str(src)]
    if master:
        args += ["-af", MASTER_PRESETS[preset]]
    if dst.suffix.lower() == ".mp3":
        args += ["-c:a", "libmp3lame", "-b:a", "192k"]
    elif dst.suffix.lower() in (".m4a", ".aac"):
        args += ["-c:a", "aac", "-b:a", "192k"]
    else:
        args += ["-c:a", "pcm_s16le"]
    run_ffmpeg([*args, str(dst)])


def dfn_denoise(src: Path, tmp: Path):
    """Denoise the original recording with DeepFilterNet (phase-preserving).

    Runs in its own venv (.venv-dfn) because it needs an older torch than the
    main environment. Returns the path to a mono 44.1 kHz wav, or None if the
    venv is missing (setup.sh not rerun) so the caller can skip blending.
    """
    import os
    import subprocess

    dfn = PROJECT_DIR / ".venv-dfn" / "bin" / "deepFilter"
    mlx_py = PROJECT_DIR / ".venv-mlx" / "bin" / "python"
    use_mlx = ARGS.engine == "mlx" and mlx_py.exists()
    if not use_mlx and not dfn.exists():
        return None
    in48 = tmp / "dfn_in.wav"
    # -6 dB of headroom: DeepFilterNet writes 16-bit output and will hard-clip
    # peaks above full scale into audible crackle.
    args = ["-i", str(src)]
    if ARGS.preview:
        args += ["-t", str(ARGS.preview)]
    run_ffmpeg([*args, "-af", "volume=0.5", "-ac", "1", "-ar", "48000", str(in48)])
    env = {**os.environ,
           "OMP_NUM_THREADS": str(ARGS.threads),
           "XDG_CACHE_HOME": str(PROJECT_DIR / "models" / "dfn-cache")}
    out48 = tmp / "dfn_in_DeepFilterNet3.wav"
    if use_mlx:
        try:
            subprocess.run([str(mlx_py), str(PROJECT_DIR / "mlx_runner.py"), "dfn", str(in48), str(out48)],
                           check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"note: mlx DeepFilterNet failed ({e}), using torch", flush=True)
            use_mlx = False
    if not use_mlx:
        if not dfn.exists():
            return None
        subprocess.run([str(dfn), str(in48), "-o", str(tmp)], check=True, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out44 = tmp / "dfn_44.wav"
    run_ffmpeg(["-i", str(out48), "-af", "volume=2.0", "-ac", "1", "-ar", "44100", str(out44)])
    return out44


def clarity_stage(tmp: Path):
    """Pre-clean the recording with ClearerVoice (MossFormer2_SE_48K) before
    re-synthesis. Won the blind A/B for word intelligibility. Returns the
    cleaned wav path, or None to continue without it."""
    import subprocess

    runner_py = PROJECT_DIR / ".venv-cv" / "bin" / "python"
    runner = [str(runner_py), str(PROJECT_DIR / "cv_runner.py")]
    mlx_py = PROJECT_DIR / ".venv-mlx" / "bin" / "python"
    if ARGS.engine == "mlx" and mlx_py.exists():
        runner = [str(mlx_py), str(PROJECT_DIR / "mlx_runner.py"), "clarity"]
    elif not runner_py.exists():
        print("note: .venv-cv missing, skipping clarity front-end (rerun setup.sh)", flush=True)
        return None
    in48 = tmp / "clarity_in.wav"
    args = ["-i", str(ARGS.input)]
    if ARGS.preview:
        args += ["-t", str(ARGS.preview)]
    # -6 dB headroom: models can emit peaks above full scale
    run_ffmpeg([*args, "-af", "volume=0.5", "-ac", "1", "-ar", "48000", str(in48)])
    out = tmp / "clarity_out.wav"
    print(f"clarity front-end (MossFormer2, {ARGS.engine}) ...", flush=True)
    try:
        subprocess.run([*runner, str(in48), str(out)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f"clarity front-end unavailable ({e}), continuing without it", flush=True)
        return None
    return out if out.exists() else None


def try_gpu_model(decoded: Path, tmp: Path, args):
    """Run the model stage on Apple GPU via the isolated runner subprocess.
    Returns (hwav tensor, sr) or None to signal CPU fallback."""
    import subprocess

    runner_py = PROJECT_DIR / ".venv-gpu" / "bin" / "python"
    # The runner only implements the full enhancer; --denoise-only (the light
    # UNet denoiser, fast on CPU) goes through run_model instead.
    if (args.device == "cpu" or args.denoise_only or sys.platform != "darwin"
            or not runner_py.exists()):
        return None
    out = tmp / "gpu_out.wav"
    cmd = [str(runner_py), str(PROJECT_DIR / "gpu_runner.py"), str(decoded), str(out),
           str(args.nfe), str(args.lambd), str(args.tau)]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait() != 0 or not out.exists():
            raise RuntimeError("gpu runner failed")
    except Exception as e:
        print(f"gpu path unavailable ({e}), falling back to cpu", flush=True)
        return None
    import soundfile as sf
    import torch

    audio, sr = sf.read(out, dtype="float32")
    return torch.from_numpy(audio), sr


def rss_gb():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3


def fmt_secs(s):
    return f"{int(s) // 60}m{int(s) % 60:02d}s"


def run_model(dwav, sr, args):
    """Chunked inference with progress + ETA, keeping memory bounded."""
    import torch
    from resemble_enhance.enhancer.inference import load_enhancer
    from resemble_enhance.inference import (
        inference_chunk,
        merge_chunks,
        remove_weight_norm_recursively,
    )
    from torchaudio.functional import resample

    torch.set_num_threads(args.threads)
    # This is the CPU path (the GPU path is try_gpu_model). args.device may be
    # "auto" or "gpu" when we land here as the fallback, and torch rejects both.
    device = "cpu"

    print(f"loading model (device={device}, threads={args.threads}) ...", flush=True)
    t0 = time.time()
    enhancer = load_enhancer(RUN_DIR, device)
    if args.denoise_only:
        model = enhancer.denoiser
    else:
        enhancer.configurate_(nfe=args.nfe, solver="midpoint", lambd=args.lambd, tau=args.tau)
        model = enhancer
    remove_weight_norm_recursively(model)
    print(f"model loaded in {time.time() - t0:.1f}s | rss {rss_gb():.1f} GB", flush=True)

    hp = model.hp
    dwav = resample(dwav, orig_freq=sr, new_freq=hp.wav_rate,
                    lowpass_filter_width=64, rolloff=0.9475937167399596,
                    resampling_method="sinc_interp_kaiser", beta=14.769656459379492)
    sr = hp.wav_rate

    chunk_length = int(sr * args.chunk_seconds)
    overlap_length = int(sr * 1.0)
    hop_length = chunk_length - overlap_length
    starts = list(range(0, dwav.shape[-1], hop_length))
    total = len(starts)

    chunks = []
    t0 = time.time()
    for i, start in enumerate(starts, 1):
        chunks.append(inference_chunk(model, dwav[start : start + chunk_length], sr, device))
        gc.collect()
        elapsed = time.time() - t0
        eta = elapsed / i * (total - i)
        print(f"[chunk {i}/{total}] {i / total * 100:3.0f}% | elapsed {fmt_secs(elapsed)} | "
              f"eta {fmt_secs(eta)} | rss {rss_gb():.1f} GB", flush=True)

    hwav = merge_chunks(chunks, chunk_length, hop_length, sr=sr, length=dwav.shape[-1])
    return hwav.cpu(), sr


def main():
    args = ARGS
    if not args.input.exists():
        sys.exit(f"input not found: {args.input}")
    out = args.output or args.input.with_name(args.input.stem + "_studio.mp3")

    import soundfile as sf
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = args.input
        if not args.no_clarity:
            cleaned = clarity_stage(tmp)
            if cleaned is not None:
                src = cleaned

        decoded = tmp / "decoded.wav"
        decode_to_wav(src, decoded, args.preview if src == args.input else None)
        audio, sr = sf.read(decoded, dtype="float32")
        dwav = torch.from_numpy(audio)
        note = f" (preview: first {args.preview:g}s only)" if args.preview else ""
        print(f"input: {args.input.name} ({len(audio) / sr:.1f}s @ {sr} Hz){note}", flush=True)

        gpu_result = try_gpu_model(decoded, tmp, args)
        if gpu_result is not None:
            hwav, new_sr = gpu_result
        else:
            hwav, new_sr = run_model(dwav, sr, args)

        # Blend in the phase-preserving denoised original: restores natural
        # voice grain and chest resonance the re-synthesis loses. (This won the
        # blind A/B against pure model output and pure denoise.)
        if not args.no_blend and args.blend > 0:
            dfn_wav = dfn_denoise(src, tmp)
            if dfn_wav is not None:
                print("blending in denoised original "
                      f"({1 - args.blend:.0%}/{args.blend:.0%}) ...", flush=True)
                dfn_audio, dfn_sr = sf.read(dfn_wav, dtype="float32")
                if dfn_sr != new_sr:
                    dfn_audio = torch.from_numpy(dfn_audio)
                    from torchaudio.functional import resample as ta_resample
                    dfn_audio = ta_resample(dfn_audio, dfn_sr, new_sr).numpy()
                n = min(len(hwav), len(dfn_audio))
                hwav = (1 - args.blend) * hwav[:n] + args.blend * torch.from_numpy(dfn_audio[:n])
            else:
                print("note: .venv-dfn missing, skipping blend (rerun setup.sh)", flush=True)

        # The model can emit peaks above digital full scale; without this,
        # 16-bit/lossy encoding hard-clips them into audible crackle.
        peak = float(hwav.abs().max())
        if peak > 0.98:
            hwav = hwav * (0.98 / peak)

        enhanced = tmp / "enhanced.wav"
        sf.write(enhanced, hwav.numpy(), new_sr)
        encode_output(enhanced, out, master=not args.no_master, preset=args.preset)

    print(f"wrote: {out}")


if __name__ == "__main__":
    main()
