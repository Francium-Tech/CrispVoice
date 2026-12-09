# CrispVoice - Technical Stack and Processing Flow

A fully local, privacy-first alternative to cleanvoice.ai: takes any voice
recording (mp3/m4a/wav) and outputs studio-quality podcast audio. No audio
ever leaves the machine.

## The approach: clean, never re-synthesize

"Studio quality" here means removing what should not be there - background
noise, hum, room reverb - while leaving the voice itself untouched, then
giving it a broadcast-style master.

Until December 2026 the pipeline also did **generative restoration**: Resemble
Enhance re-synthesized the voice at 44.1 kHz to add back bandwidth and body a
cheap microphone never captured, with 25% of a denoised original blended back
in to soften its synthetic edge. Even with that blend, listeners heard a
subtle robotic quality. A blind A/B on a fresh recording and the three demo
clips was unanimous: clarity + DeepFilterNet3 + master, with nothing
generative, sounded more like a real person doing a podcast. The generative
stage, its GPU runner, its weights and two of the four environments were
removed. Together with calling DeepFilterNet directly instead of through its
CLI (whose data-loader workers dominated start-up), a demo clip now takes
3-4 s instead of 28-31 s, and a 20-minute recording about 2.5 minutes
instead of over 10.

## Technical stack

| Layer | Choice | Why |
|---|---|---|
| Runtimes / env manager | mise (Python 3.11.18, uv 0.13.13, pinned in `mise.toml`) + uv venvs | Runtimes come only from mise; uv never downloads its own Python (`UV_PYTHON_DOWNLOADS=never`). Packages live in two project venvs built on mise's interpreter; `uninstall.sh` removes them |
| Main env | `.venv`: torch 2.15, clearvoice 0.1.2, soundfile, imageio-ffmpeg | Runs `enhance.py` and, as a subprocess, `cv_runner.py` |
| Clarity | ClearerVoice MossFormer2_SE_48K (Apache-2.0) | Transformer speech enhancement: removes noise and reverb, sharpens words. Checkpoint (~211 MB) in `models/clearvoice/`, downloaded on first run |
| Denoise | DeepFilterNet3 (MIT / Apache-2.0), own venv `.venv-dfn`, run by `dfn_runner.py` | Phase-preserving deep filtering; keeps transients, breaths and room decay. Needs torch 2.1.2, hence its own venv. The runner does exactly what the `deepFilter` CLI does (byte-identical output) minus its slow data-loader start-up |
| Audio I/O + DSP | ffmpeg (bundled via imageio-ffmpeg) | Decode any input format, resample, apply the mastering filter chain, encode output. soundfile handles wav at the Python boundary |
| Entry point | `./enhance` -> `enhance.py` | Shell wrapper runs the project Python at normal priority |

## Processing flow

```mermaid
flowchart TD
    A["input file<br/>(mp3 / m4a / wav)"] --> P1["ffmpeg: mono, 48 kHz, -6 dB headroom"]
    P1 --> CL["clarity<br/>ClearerVoice MossFormer2_SE_48K<br/>(cv_runner.py subprocess)"]
    CL --> P2["ffmpeg: 48 kHz, -6 dB headroom"]
    P2 --> D["DeepFilterNet3<br/>phase-preserving denoise<br/>(dfn_runner.py subprocess)"]
    D --> P3["ffmpeg: undo headroom, 44.1 kHz"]
    P3 --> K["peak normalize to 0.98<br/>(prevents hard clipping)"]
    K --> F["mastering chain (ffmpeg)"]
    F --> G["encode output<br/>mp3 (default) / wav / m4a"]

    subgraph F2["mastering chain detail"]
        direction TB
        M1["bass shelf +3.5 dB @ 160 Hz<br/>(chest warmth)"] --> M2["+1.5 dB @ 400 Hz (body)<br/>-1.5 dB @ 280 Hz (articulation)"]
        M2 --> M3["air: +2.5 dB @ 9 kHz<br/>+1 dB @ 10 kHz"]
        M3 --> M6["de-esser"]
        M6 --> M7["compressor 2:1 @ -22 dB<br/>(gentle, keeps dynamics)"]
        M7 --> M8["limiter, then loudnorm<br/>-19 LUFS EBU R128"]
    end

    F -.-> F2
```

## How the pipeline was tuned

The mastering chain came out of roughly fifty variants blind A/B tested
against a CleanVoice output of the same recording, judged by a human listener
and by AI review (Gemini audio analysis for verbal diagnosis; DNSMOS/SQUIM MOS
predictors as sanity checks). Hard-won lessons:

1. **Peak clipping was the biggest bug.** Models emit peaks above digital full
   scale; encoding without normalization hard-clips them into audible
   crackle. Spectral averages never show this - waveform peaks do. Every model
   stage therefore gets -6 dB input headroom and a peak check on output.
2. **Static spectral matching fails.** A 28-band FIR match EQ fitted to the
   reference measured within +-1 dB yet sounded phasey and smeared (FIR
   ringing). Gentle low-order filters beat surgical curves.
3. **Re-synthesis sounds synthetic, and blending only hides part of it.**
   Blending 25% of the denoised original back in helped, but a human could
   still hear it. Removing the generative stage fixed it outright (Dec 2026).
4. **Aggressive denoising sounds watery.** Noise gates and multiband
   compressors introduced more artifacts than they removed.
5. **Measure ports before trusting them.** The MLX port of MossFormer2 was
   tried in Dec 2026 and rendered differently from the torch original (corr
   0.89, even after restoring ClearVoice's input normalization it omits);
   the MLX DeepFilterNet3 matched exactly. Neither ships today.

## Progress reporting

Each stage draws a progress bar from `PROGRESS <done> <total>` lines its
runner prints. Rule: **progress must never change processing.**

- Clarity: `cv_runner.py` counts ClearVoice's own per-window feature calls
  (one per 4 s model window on long audio). Exact, and byte-identical output.
- Denoise: DeepFilterNet processes the whole file in one opaque call, so its
  bar is an estimate (marked `~`): a 10 s slice is timed first on a separate
  model instance, and the bar advances against that speed. Splitting the file
  into pieces would give exact progress but changes the output (-45 to
  -73 dB depending on lead-in), so it is not done.

## Resources: fast by default

Speed wins by default; `--threads` is the opt-out.

- Clarity runs on the Apple GPU: ClearVoice selects MPS on its own when it is
  available (CUDA on NVIDIA, else CPU).
- DeepFilterNet and ffmpeg may use every CPU core (`--threads`, default all),
  at normal priority. In practice DeepFilterNet barely scales: it steps
  through the audio frame by frame, and on an M5 (4 performance + 6
  efficiency cores) 4, 6 and 10 threads all took 6.6-7.3 s for 5 minutes of
  audio, within run-to-run noise. Output is byte-identical at any thread
  count. On long files it is memory-bound instead (21 ms per audio second up
  to 2 minutes, ~37 ms at 20 minutes), so free RAM matters more than cores.
- DeepFilterNet stays on CPU: on MPS some of its internal tensors are created
  on the CPU, so running it there would mean changing the model code, and as
  a frame-by-frame recurrent model it has little to gain.
- Each model runs in its own subprocess, so its memory is returned to the OS
  as soon as the stage ends.

## Repo layout

```
enhance            launcher (project venv)
enhance.py         pipeline: clarity -> DeepFilterNet3 -> peak safety -> master -> encode
cv_runner.py       ClearerVoice MossFormer2 runner (subprocess, exact progress)
dfn_runner.py      DeepFilterNet3 runner (subprocess, estimated progress)
setup.sh           builds .venv and .venv-dfn on mise's Python
uninstall.sh       deletes the entire project + prunes uv wheel cache
mise.toml          toolchain pin: Python + uv, mise only (see README "Toolchain policy")
demo/              published before/after clips
.venv/             torch, clearvoice, bundled ffmpeg       (not in git)
.venv-dfn/         deepfilternet, torch 2.1.2              (not in git)
models/            ClearerVoice checkpoint, DFN cache      (not in git)
```
