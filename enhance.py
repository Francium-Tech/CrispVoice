#!/usr/bin/env python
"""Studio-quality voice enhancement, fully local and resource-capped.

Pipeline: clarity (ClearerVoice MossFormer2_SE_48K speech enhancement)
-> DeepFilterNet3 (phase-preserving denoise) -> peak safety
-> mastering chain (EQ, de-esser, gentle compression, EBU R128 loudness)
-> encode.

Nothing generative: the voice is cleaned, never re-synthesized. Generative
restoration (Resemble Enhance, removed Dec 2026) added bandwidth but left a
subtle robotic quality that listeners could hear; cleaning only keeps the
voice human.

Designed to leave the machine usable while it runs: models run on CPU with
capped threads at low priority, each in its own short-lived subprocess.

Usage:
    ./enhance input.mp3                  # writes input_studio.mp3
    ./enhance input.mp3 out.wav          # output format follows extension
    ./enhance input.mp3 --preview 30     # only the first 30 seconds
    ./enhance input.mp3 --threads 2      # even gentler on the machine
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CLARITY_PY = PROJECT_DIR / ".venv" / "bin" / "python"
DEEPFILTER = PROJECT_DIR / ".venv-dfn" / "bin" / "deepFilter"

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
    parser.add_argument("--preview", type=float, default=None, metavar="SECONDS",
                        help="process only the first N seconds - a quick sample instead of the full run")
    parser.add_argument("--no-clarity", action="store_true",
                        help="skip the MossFormer2 clarity stage (DeepFilterNet denoise only)")
    parser.add_argument("--no-master", action="store_true", help="skip EQ/compression/loudness mastering")
    parser.add_argument("--preset", default="podcast", choices=sorted(MASTER_PRESETS),
                        help="mastering flavor, both -19 LUFS: 'podcast' (default, produced) or "
                             "'natural' (lighter compression, more dynamics)")
    parser.add_argument("--threads", type=int, default=max(1, cpu_count // 2),
                        help=f"CPU threads for the models (default {max(1, cpu_count // 2)} of {cpu_count}, "
                             "leaving the rest for the OS)")
    return parser.parse_args()


ARGS = parse_args()


def ffmpeg_exe():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args):
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args]
    subprocess.run(cmd, check=True)


def to_48k_with_headroom(src: Path, dst: Path, preview: float | None):
    """Mono 48 kHz at -6 dB: both models work at 48 kHz, and can emit peaks
    above full scale that would otherwise hard-clip into audible crackle."""
    args = ["-i", str(src)]
    if preview:
        args += ["-t", str(preview)]
    run_ffmpeg([*args, "-af", "volume=0.5", "-ac", "1", "-ar", "48000", str(dst)])


def model_env():
    return {**os.environ,
            "OMP_NUM_THREADS": str(ARGS.threads),
            "MKL_NUM_THREADS": str(ARGS.threads),
            "XDG_CACHE_HOME": str(PROJECT_DIR / "models" / "dfn-cache")}


def run_stage(cmd):
    """Run a model subprocess; on failure show its output, then stop."""
    proc = subprocess.run(cmd, env=model_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        sys.exit(f"stage failed: {Path(cmd[1]).name if len(cmd) > 1 else cmd[0]}")


def clarity_stage(tmp: Path) -> Path:
    """ClearerVoice MossFormer2_SE_48K: removes noise and reverb, sharpens
    words. Returns a 48 kHz wav (peak <= 0.98)."""
    in48 = tmp / "clarity_in.wav"
    out = tmp / "clarity_out.wav"
    to_48k_with_headroom(ARGS.input, in48, ARGS.preview)
    run_stage([str(CLARITY_PY), str(PROJECT_DIR / "cv_runner.py"), str(in48), str(out)])
    return out


def deepfilter_stage(src: Path, tmp: Path, preview: float | None) -> Path:
    """DeepFilterNet3: phase-preserving denoise of what is left. Keeps
    transients, breaths and room decay intact. Returns a 44.1 kHz wav."""
    in48 = tmp / "dfn_in.wav"
    to_48k_with_headroom(src, in48, preview)
    run_stage([str(DEEPFILTER), str(in48), "-o", str(tmp)])
    out44 = tmp / "dfn_44.wav"
    # undo the -6 dB headroom
    run_ffmpeg(["-i", str(tmp / "dfn_in_DeepFilterNet3.wav"),
                "-af", "volume=2.0", "-ac", "1", "-ar", "44100", str(out44)])
    return out44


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


def step(label, t0):
    print(f"{label} ({time.time() - t0:.1f}s)", flush=True)


def main():
    args = ARGS
    if not args.input.exists():
        sys.exit(f"input not found: {args.input}")
    if not DEEPFILTER.exists() or not CLARITY_PY.exists():
        sys.exit("environments missing: run ./setup.sh")
    out = args.output or args.input.with_name(args.input.stem + "_studio.mp3")

    import numpy as np
    import soundfile as sf

    note = f" (preview: first {args.preview:g}s)" if args.preview else ""
    print(f"input: {args.input.name}{note}", flush=True)
    t_all = time.time()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, preview = args.input, args.preview
        if not args.no_clarity:
            t0 = time.time()
            src, preview = clarity_stage(tmp), None  # already trimmed
            step("clarity: MossFormer2 done", t0)

        t0 = time.time()
        cleaned = deepfilter_stage(src, tmp, preview)
        step("denoise: DeepFilterNet3 done", t0)

        # Models can emit peaks above digital full scale; without this,
        # 16-bit/lossy encoding hard-clips them into audible crackle.
        audio, sr = sf.read(cleaned, dtype="float32")
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        if peak > 0.98:
            audio = audio * (0.98 / peak)
        safe = tmp / "safe.wav"
        sf.write(safe, audio, sr, subtype="FLOAT")

        t0 = time.time()
        encode_output(safe, out, master=not args.no_master, preset=args.preset)
        step("master + encode done", t0)

    print(f"wrote: {out}  ({len(audio) / sr:.1f}s audio in {time.time() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
