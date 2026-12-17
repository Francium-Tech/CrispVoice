#!/usr/bin/env python
"""Studio-quality voice enhancement, fully local and fast by default.

Pipeline: clarity (ClearerVoice MossFormer2_SE_48K speech enhancement)
-> DeepFilterNet3 (phase-preserving denoise) -> peak safety
-> mastering chain (EQ, de-esser, gentle compression, EBU R128 loudness)
-> encode.

Nothing generative: the voice is cleaned, never re-synthesized. Generative
restoration (Resemble Enhance, removed Dec 2026) added bandwidth but left a
subtle robotic quality that listeners could hear; cleaning only keeps the
voice human.

Fast by default: clarity runs on the Apple GPU (ClearVoice picks MPS itself),
DeepFilterNet runs as its native Rust build (deep-filter, from mise), each
model in its own short-lived subprocess, nothing throttled. --threads caps
the clarity model's CPU threads.

Usage:
    ./enhance input.mp3                  # writes input_studio.mp3
    ./enhance input.mp3 out.wav          # output format follows extension
    ./enhance input.mp3 --preview 30     # only the first 30 seconds
    ./enhance input.mp3 --threads 4      # cap the clarity model's CPU threads
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CLARITY_PY = PROJECT_DIR / ".venv" / "bin" / "python"
# DeepFilterNet's Rust build, installed by mise and linked here by setup.sh.
DEEP_FILTER = PROJECT_DIR / ".venv" / "bin" / "deep-filter"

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
    parser.add_argument("--no-level", action="store_true",
                        help="skip the leveler that lifts phrases spoken more quietly than the rest")
    parser.add_argument("--preset", default="podcast", choices=sorted(MASTER_PRESETS),
                        help="mastering flavor, both -19 LUFS: 'podcast' (default, produced) or "
                             "'natural' (lighter compression, more dynamics)")
    parser.add_argument("--threads", type=int, default=cpu_count,
                        help=f"CPU threads for the models (default: all {cpu_count} cores; "
                             "lower it to keep the machine responsive)")
    return parser.parse_args()


ARGS = parse_args()


def ffmpeg_exe():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args, total_seconds=None, bar=None):
    """Run ffmpeg. It never sees the keyboard: by default it treats key
    presses as live commands ('q' quits, 'c' opens a command prompt), so an
    accidental arrow key could stall or abort a run. With a bar, ffmpeg's
    own -progress report drives it; that only reports, it changes nothing."""
    cmd = [ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if bar is None:
        subprocess.run([*cmd, *args], check=True, stdin=subprocess.DEVNULL)
        return
    proc = subprocess.Popen([*cmd, "-progress", "pipe:1", "-nostats", *args],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    for line in proc.stdout:
        key, _, value = line.strip().partition("=")
        if key == "out_time_us" and value.isdigit() and total_seconds:
            bar.update(min(int(value) / 1e6, total_seconds), total_seconds)
    err = proc.stderr.read()
    if proc.wait() != 0:
        print()
        sys.stderr.write(err)
        raise subprocess.CalledProcessError(proc.returncode, cmd)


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
            "MKL_NUM_THREADS": str(ARGS.threads)}


def fmt_secs(s):
    s = int(s)
    return f"{s // 60}:{s % 60:02d}"


class Bar:
    """One-line progress bar on a terminal; a line per 10% otherwise."""

    WIDTH = 28

    def __init__(self, label, estimated=False):
        self.label, self.estimated = label, estimated
        self.t0 = time.time()
        self.tty = sys.stdout.isatty()
        self.last_decile = -1

    def update(self, done, total):
        frac = done / total if total else 1.0
        elapsed = time.time() - self.t0
        left = elapsed / frac - elapsed if frac > 0.02 else None
        mark = "~" if self.estimated else ""
        eta = f"{mark}{fmt_secs(left)} left" if left is not None and frac < 1 else ""
        if self.estimated and 0.99 <= frac < 1:
            eta = "finishing..."  # the estimate ran out; the real call has not
        fill = int(frac * self.WIDTH)
        line = (f"{self.label:<9} [{'#' * fill}{'-' * (self.WIDTH - fill)}] "
                f"{mark}{frac * 100:3.0f}%  {fmt_secs(elapsed)} elapsed  {eta}")
        if self.tty:
            print("\r" + line.ljust(78), end="", flush=True)
        elif int(frac * 10) != self.last_decile:
            self.last_decile = int(frac * 10)
            print(line, flush=True)

    def finish(self, note):
        if self.tty:
            print("\r" + " " * 78 + "\r", end="")
        print(f"{self.label:<9} done in {fmt_secs(time.time() - self.t0)}  {note}", flush=True)


def run_stage(cmd, label, note, estimated=False):
    """Run a model subprocess, drawing a bar from its PROGRESS lines.
    Anything else it prints is kept and shown only if it fails."""
    bar = Bar(label, estimated)
    other = []
    proc = subprocess.Popen(cmd, env=model_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        parts = line.split()
        if len(parts) == 3 and parts[0] == "PROGRESS":
            bar.update(int(parts[1]), int(parts[2]))
        else:
            other.append(line)
    if proc.wait() != 0:
        print()
        sys.stderr.write("".join(other))
        sys.exit(f"stage failed: {label}")
    bar.finish(note)


def clarity_stage(tmp: Path) -> Path:
    """ClearerVoice MossFormer2_SE_48K: removes noise and reverb, sharpens
    words. Returns a 48 kHz wav (peak <= 0.98)."""
    in48 = tmp / "clarity_in.wav"
    out = tmp / "clarity_out.wav"
    to_48k_with_headroom(ARGS.input, in48, ARGS.preview)
    run_stage([str(CLARITY_PY), str(PROJECT_DIR / "cv_runner.py"), str(in48), str(out)],
              "clarity", "(MossFormer2)")
    return out


def time_deep_filter(in48: Path, tmp: Path, seconds: float) -> float:
    """Run deep-filter on the first `seconds` of in48 (output thrown away)
    and return the wall time. Used only to calibrate the progress bar."""
    clip = tmp / f"cal_{seconds:g}.wav"
    run_ffmpeg(["-i", str(in48), "-t", str(seconds), "-c:a", "copy", str(clip)])
    t0 = time.time()
    subprocess.run([str(DEEP_FILTER), "-D", "-o", str(tmp / "cal"), str(clip)],
                   check=True, capture_output=True, stdin=subprocess.DEVNULL)
    return time.time() - t0


def deepfilter_stage(src: Path, tmp: Path, preview: float | None) -> Path:
    """DeepFilterNet3 (Rust build): phase-preserving denoise of what is left.
    Keeps transients, breaths and room decay intact. Returns a 44.1 kHz wav.

    The binary prints no progress, but its speed per audio second is constant
    (it streams with fixed memory), so timing a 5 s and a 15 s slice separates
    start-up cost from speed and gives an accurate estimate for the bar.
    The real run is untouched by this."""
    import soundfile as sf

    in48 = tmp / "dfn_in.wav"
    to_48k_with_headroom(src, in48, preview)
    length = sf.info(in48).duration
    if length > 30:
        t5, t15 = time_deep_filter(in48, tmp, 5), time_deep_filter(in48, tmp, 15)
        per_sec = max((t15 - t5) / 10, 1e-4)
        expected = max(t5 - 5 * per_sec, 0) + per_sec * length
    else:  # short file: done in about a second, calibration not worth it
        expected = 0.3 + 0.03 * length

    bar = Bar("denoise", estimated=True)
    out_dir = tmp / "dfn_out"
    proc = subprocess.Popen([str(DEEP_FILTER), "-D", "-o", str(out_dir), str(in48)],
                            env=model_env(), stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    t0 = time.time()
    while proc.poll() is None:
        bar.update(min(0.99, (time.time() - t0) / expected), 1)
        time.sleep(0.25)
    if proc.returncode != 0:
        print()
        sys.stderr.write(proc.stdout.read())
        sys.exit("stage failed: denoise")
    bar.update(1, 1)
    bar.finish("(DeepFilterNet3, Rust)")

    out44 = tmp / "dfn_44.wav"
    # undo the -6 dB headroom
    run_ffmpeg(["-i", str(out_dir / in48.name),
                "-af", "volume=2.0", "-ac", "1", "-ar", "44100", str(out44)])
    return out44


def encode_output(src: Path, dst: Path, master: bool, preset: str = "podcast",
                  total_seconds=None, bar=None):
    args = ["-i", str(src)]
    if master:
        args += ["-af", MASTER_PRESETS[preset]]
    if dst.suffix.lower() == ".mp3":
        args += ["-c:a", "libmp3lame", "-b:a", "192k"]
    elif dst.suffix.lower() in (".m4a", ".aac"):
        args += ["-c:a", "aac", "-b:a", "192k"]
    else:
        args += ["-c:a", "pcm_s16le"]
    run_ffmpeg([*args, str(dst)], total_seconds, bar)


def master_compressor(preset):
    """(threshold dB, ratio, attack s, release s) of a preset's acompressor."""
    m = re.search(r"acompressor=threshold=(-?[\d.]+)dB:ratio=([\d.]+):attack=([\d.]+):release=([\d.]+)",
                  MASTER_PRESETS[preset])
    thr, ratio, attack, release = (float(v) for v in m.groups())
    return thr, ratio, attack / 1000, release / 1000


def level_stage(audio, sr, preset):
    """Lift phrases spoken more quietly than the rest (see leveler.py)."""
    import leveler
    bar = Bar("level")
    bar.update(0, 1)
    audio, g = leveler.level(audio, sr, master_compressor(preset) if preset else None)
    lifted = float((g > 0.5).mean()) * 100
    bar.update(1, 1)
    bar.finish(f"(lifted quiet passages, {lifted:.0f}% of the recording)" if lifted >= 1
               else "(already even, nothing to lift)")
    return audio


def main():
    args = ARGS
    if not args.input.exists():
        sys.exit(f"input not found: {args.input}")
    if not DEEP_FILTER.exists() or not CLARITY_PY.exists():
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
            src, preview = clarity_stage(tmp), None  # already trimmed
        cleaned = deepfilter_stage(src, tmp, preview)

        audio, sr = sf.read(cleaned, dtype="float32")
        if not args.no_level:
            audio = level_stage(audio, sr, None if args.no_master else args.preset)

        # Models can emit peaks above digital full scale; without this,
        # 16-bit/lossy encoding hard-clips them into audible crackle.
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        if peak > 0.98:
            audio = audio * (0.98 / peak)
        safe = tmp / "safe.wav"
        sf.write(safe, audio, sr, subtype="FLOAT")

        bar = Bar("master")
        bar.update(0, 1)
        encode_output(safe, out, master=not args.no_master, preset=args.preset,
                      total_seconds=len(audio) / sr, bar=bar)
        bar.update(1, 1)
        bar.finish("(EQ, compression, -19 LUFS, encode)")

    print(f"wrote: {out}  ({fmt_secs(len(audio) / sr)} of audio in {fmt_secs(time.time() - t_all)})")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Children share the terminal's process group, so they got the
        # Ctrl-C too; the temp dir is already cleaned up by its context.
        print("\ncancelled", file=sys.stderr)
        sys.exit(130)
