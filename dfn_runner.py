#!/usr/bin/env python
"""DeepFilterNet3 runner with an estimated progress bar. Executed by
enhance.py as a subprocess using .venv-dfn (it needs torch 2.1); never
imported by the main pipeline.

Processing is exactly the `deepFilter` CLI's: same model and defaults
(DeepFilterNet3, no post-filter, delay compensation on, no attenuation
limit), same loader, the whole file in ONE enhance() call, same 16-bit
writer. Progress must never change processing, so the bar is an estimate:
a 10-second slice is timed first on a separately loaded model and state
(their output is thrown away), and a side thread advances the bar against
that speed while the real call runs. It never claims 100% until the real
call has returned.

Prints "PROGRESS <done> <total>" lines for enhance.py to draw a bar.

Usage: dfn_runner.py in.wav out.wav   (both 48 kHz mono wav)
"""

import os
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")

import torch

STEPS = 100
CALIBRATION_SECONDS = 10.0


def main():
    in_wav, out_wav = sys.argv[1], sys.argv[2]
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

    from df.enhance import enhance, init_df
    from df.io import load_audio, save_audio

    def fresh():
        return init_df(log_level="ERROR", post_filter=False, config_allow_defaults=True)[:2]

    # Estimate speed on a throwaway model + state, so the real run below
    # starts from exactly the state the CLI would.
    cal_model, cal_state = fresh()
    sr = cal_state.sr()
    audio, _ = load_audio(in_wav, sr)
    total_s = audio.shape[-1] / sr
    cal = audio[:, : int(CALIBRATION_SECONDS * sr)]
    t0 = time.time()
    enhance(cal_model, cal_state, cal, pad=True, atten_lim_db=None)
    rate = (time.time() - t0) / max(cal.shape[-1] / sr, 1e-3)  # seconds per audio second
    del cal_model, cal_state
    # Speed per audio second is not constant: the whole-file spectrogram
    # outgrows CPU caches, so long files run slower than the slice. Measured
    # on an M5: 21 ms/s up to 2 min, 27 ms/s at 5 min, ~37 ms/s at 20 min.
    # 1 + length/1500 s tracks that (1.2x at 5 min, 1.8x at 20 min).
    expected = max(rate * total_s * (1 + total_s / 1500), 1e-3)

    done = threading.Event()

    def tick():
        start, shown = time.time(), -1
        print(f"PROGRESS 0 {STEPS}", flush=True)
        while not done.wait(0.5):
            step = min(STEPS - 1, int((time.time() - start) / expected * STEPS))
            if step != shown:
                shown = step
                print(f"PROGRESS {step} {STEPS}", flush=True)

    model, df_state = fresh()
    ticker = threading.Thread(target=tick, daemon=True)
    ticker.start()
    with torch.no_grad():
        enhanced = enhance(model, df_state, audio, pad=True, atten_lim_db=None)
    done.set()
    ticker.join()
    print(f"PROGRESS {STEPS} {STEPS}", flush=True)

    save_audio(out_wav, enhanced, sr=sr)  # 16-bit, as the CLI writes it


if __name__ == "__main__":
    main()
