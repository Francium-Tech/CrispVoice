#!/usr/bin/env python
"""Clarity front-end runner: ClearerVoice MossFormer2_SE_48K.

Executed by enhance.py as a subprocess (fresh process per run, so the model's
memory is released when it exits). Removes noise and reverb before the
DeepFilterNet stage; measurably improves word intelligibility.

Safety pattern (learned the hard way): give the model -6 dB input headroom,
capture its output array directly instead of trusting its 16-bit writer, and
peak-normalize before writing - otherwise peaks above full scale bake
crackles into the intermediate.

Usage: cv_runner.py in.wav out.wav   (both 48 kHz mono wav)
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
PROJECT_DIR = Path(__file__).resolve().parent
# checkpoints download to ./checkpoints relative to cwd on first run
ckpt_home = PROJECT_DIR / "models" / "clearvoice"
ckpt_home.mkdir(parents=True, exist_ok=True)
os.chdir(ckpt_home)

import numpy as np
import soundfile as sf
from clearvoice import ClearVoice


def window_count(n, sr=48000, one_time=20, win_s=4):
    """How many model windows ClearVoice will run for n samples; mirrors the
    padding in clearvoice/utils/decode.py:decode_one_audio_mossformer2_se_48k."""
    if n <= sr * one_time:
        return 1
    window = int(sr * win_s)
    stride = int(window * 0.75)
    t = n
    if t < window:
        t = window
    elif t < window + stride:
        t = window + stride
    elif (t - window) % stride != 0:
        t += t - (t - window) // stride * stride
    return (t - window) // stride + 1


def report_progress(total):
    """Count ClearVoice's per-window feature extraction (one call per model
    window) and print PROGRESS lines for enhance.py. Output is unaffected."""
    import clearvoice.utils.decode as dec

    inner = dec.compute_fbank
    state = {"done": 0, "shown": -1}

    def counted(*a, **k):
        r = inner(*a, **k)
        state["done"] = min(total, state["done"] + 1)
        pct = state["done"] * 100 // total
        if pct != state["shown"]:
            state["shown"] = pct
            print(f"PROGRESS {state['done']} {total}", flush=True)
        return r

    dec.compute_fbank = counted
    print(f"PROGRESS 0 {total}", flush=True)


def main():
    in_wav, out_wav = sys.argv[1], sys.argv[2]
    report_progress(window_count(sf.info(in_wav).frames))
    cv = ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"])
    out = cv(input_path=in_wav, online_write=False)
    x = np.asarray(out, dtype=np.float32).squeeze()
    if not np.isfinite(x).all():
        sys.exit("clarity model produced non-finite samples")
    peak = np.abs(x).max()
    if peak > 0.98:
        x = x * (0.98 / peak)
    sf.write(out_wav, x, 48000, subtype="PCM_16")


if __name__ == "__main__":
    main()
