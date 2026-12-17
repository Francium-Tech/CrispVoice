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
stage, its GPU runner, its weights and three of the five environments were
removed. A demo clip now takes 3-4 s instead of 28-31 s, and a 20-minute
recording about 2 minutes instead of over 10.

DeepFilterNet then moved from its PyTorch package to its official Rust build
(`deep-filter`, tract runtime). The Rust build streams with constant memory,
so its speed per audio second stays flat while the PyTorch version slowed
down on long files: 34.8 s against 65.7 s for 20 minutes of audio. It is not
bit-identical (it skips decoder work on near-silent or already-clean frames;
the difference measured -41 to -54 dB), and a blind A/B on four clips was
judged identical by ear, so it shipped. This also removed the second Python
environment (`.venv-dfn`, torch 2.1.2).

## Technical stack

| Layer | Choice | Why |
|---|---|---|
| Runtimes / env manager | mise (Python 3.11.18, uv 0.13.13, deep-filter 0.5.6, pinned in `mise.toml`) + one uv venv | Runtimes and binaries come only from mise; uv never downloads its own Python (`UV_PYTHON_DOWNLOADS=never`). Packages live in one project venv built on mise's interpreter; `uninstall.sh` removes it |
| Main env | `.venv`: torch 2.15, clearvoice 0.1.2, soundfile, imageio-ffmpeg | Runs `enhance.py` and, as a subprocess, `cv_runner.py`. `setup.sh` links `deep-filter` into `.venv/bin` |
| Clarity | ClearerVoice MossFormer2_SE_48K (Apache-2.0) | Transformer speech enhancement: removes noise and reverb, sharpens words. Checkpoint (~211 MB) in `models/clearvoice/`, fetched by `setup.sh` so runs never touch the network |
| Denoise | DeepFilterNet3 (MIT / Apache-2.0), official Rust build `deep-filter` 0.5.6, installed by mise (`mise.toml`) | Phase-preserving deep filtering; keeps transients, breaths and room decay. Run with `-D` (delay compensation) and otherwise default settings. Streams with constant memory, ~29 ms per audio second on an M5 at any length |
| Leveler | `leveler.py`, numpy only | Lifts phrases spoken more quietly than the rest toward the speaker's typical level, accounting for the master's compressor. No model, no randomness; about 1 s per 20 minutes of audio. See [The leveler](#the-leveler) |
| Audio I/O + DSP | ffmpeg (bundled via imageio-ffmpeg) | Decode any input format, resample, apply the mastering filter chain, encode output. soundfile handles wav at the Python boundary |
| Entry point | `./enhance` -> `enhance.py` | Shell wrapper runs the project Python at normal priority |

## Processing flow

```mermaid
flowchart TD
    A["input file<br/>(mp3 / m4a / wav)"] --> P1["ffmpeg: mono, 48 kHz, -6 dB headroom"]
    P1 --> CL["clarity<br/>ClearerVoice MossFormer2_SE_48K<br/>(cv_runner.py subprocess)"]
    CL --> P2["ffmpeg: 48 kHz, -6 dB headroom"]
    P2 --> D["DeepFilterNet3<br/>phase-preserving denoise<br/>(deep-filter, Rust)"]
    D --> P3["ffmpeg: undo headroom, 44.1 kHz"]
    P3 --> L["leveler (leveler.py)<br/>lift quiet phrases"]
    L --> K["peak normalize to 0.98<br/>(prevents hard clipping)"]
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
   the MLX DeepFilterNet3 came within -59 dB. Neither ships today; the Rust
   DeepFilterNet build that does ship was measured (-41 to -54 dB) and then
   judged by ear in a blind A/B.
6. **Cheaper maths changes the sound.** For the clarity model on the M5 GPU:
   fp16 was 1.2x faster but broke the output (-3 dB difference, a different
   sound); bf16 stayed close (-36.6 dB) for only 1.1x; the MLX port of the
   network, fed ClearVoice's exact features, was 1.35x faster but its masks
   differed by -14 dB. None shipped; batching (bit-identical) did.
7. **Newer is not automatically better.** Inworld Voice Isolator v1
   (Apache-2.0, 48 kHz, Nov 2026) was blind A/B tested in the clarity slot
   in Dec 2026 on four clips. On its own it left very subtle residual
   noise; followed by DeepFilterNet it was indistinguishable from
   MossFormer2 + DeepFilterNet. It also ran ~11x slower on an M5 GPU
   (0.44 s per audio second against 0.04 s), so MossFormer2 stays.

## The leveler

People drop their voice: an aside, the end of a thought, turning away from
the mic. The leveler lifts those passages back toward the speaker's typical
level, the way an engineer rides a fader. It runs on the cleaned audio,
between denoise and the master, so it never lifts background noise.

- **Phrases, not syllables.** Speech is split into phrases at pauses. Each
  phrase's level is measured over a 2 s window that never reaches past the
  phrase, so a quiet phrase is not averaged with the louder speech around it
  and natural intonation inside a sentence is left alone.
- **Only up, only speech.** The typical level is the median over all
  phrases. Phrases within 1.5 dB of it are untouched; quieter ones are lifted
  fully, at most +10 dB as heard. Louder speech is never turned down.
- **Not breaths.** Sounds under 0.6 s of speech (breaths, "umm", clicks) get
  no boost of their own. Gain changes glide inside pauses and return to 0 dB
  after 1.2 s of silence, so nothing pumps.
- **It accounts for the master.** The master's 2:1 compressor halves any
  level difference above its threshold, so a plain boost before it is half
  undone: the first lab version lifted a passage by 8.7 dB and only ~2 dB
  reached the final file. The leveler therefore predicts the compressor per
  10 ms frame (same threshold, ratio, attack, release and knee as the chosen
  preset) and tops the boost up until the predicted result is level.

Rendering the real master to check each round would be more exact, but costs a
full master pass per round: 40-75 s more on a 20-minute file. Predicting it
costs about 1.3 s and gets 75-90% of the same lift (Times Square demo: a
passage 4.5 dB below the speaker's level ends 2.1 dB below, against 1.9 dB
with rendering). Speech that is already even is left alone (the broadcast and
interview clips get no audible change). `--no-level` skips the stage, and the
output is then byte-identical to the pipeline without it.

## Progress reporting

Each stage draws a progress bar. Rule: **progress must never change
processing.**

- Clarity: exact. `cv_runner.py` counts the 4 s windows as their features
  are computed and as each batch of them leaves the model.
- Denoise: `deep-filter` prints no progress, so its bar is an estimate
  (marked `~`). Its speed per audio second is constant, so on files over
  30 s `enhance.py` first times it on a 5 s and a 15 s slice (outputs thrown
  away), which separates start-up cost from speed; the estimate held to the
  second on 5 minutes of audio. The bar never claims 100% until the real run
  has finished. Splitting the file for exact progress would change the
  output, so it is not done.
- Level: a single step; it finishes in about a second even on long files.
- Master: ffmpeg's own `-progress` report (encoded time so far) drives an
  exact bar. Encodes are byte-identical with and without it.

No child process reads the keyboard: ffmpeg runs with `-nostdin` and every
other subprocess gets an empty stdin. Interactive ffmpeg treats key presses
as commands (`q` quits, `c` opens a command prompt), so a stray arrow key
used to stall a run. Ctrl-C cancels cleanly (exit code 130, temp files
removed, no traceback).

## Resources: fast by default

Speed wins by default; `--threads` is the opt-out.

- Clarity runs on the Apple GPU: ClearVoice selects MPS on its own when it is
  available (CUDA on NVIDIA, else CPU). ClearVoice calls the model once per
  4 s window; the windows are independent, so `cv_runner.py` replaces its
  decoder with a copy that sends 16 windows per call and is otherwise
  identical (same windows, features in the same order so the random dither
  matches, same stitching). Bit-identical output, ~1.3x faster on an M5.
  Profiling showed the model itself is ~86% of the stage, so there is little
  left to win around it.
- Everything runs at normal priority. `--threads` (default: all cores) caps
  the CPU threads of the clarity model's subprocess; the Rust `deep-filter`
  binary and ffmpeg's mastering filters manage their own (the filters are
  single-threaded, about 15 s for 20 minutes of audio).
- DeepFilterNet (Rust) streams frame by frame on the CPU with constant
  memory. The PyTorch version it replaced barely scaled with threads (4 to 10
  threads within run-to-run noise) and became memory-bound on long files;
  the Rust build fixed the latter.
- Each model runs in its own subprocess, so its memory is returned to the OS
  as soon as the stage ends.

## Repo layout

```
enhance            launcher (project venv)
enhance.py         pipeline: clarity -> DeepFilterNet3 -> leveler -> peak safety -> master -> encode
leveler.py         phrase leveler: lifts quiet passages (numpy, predicts the master's compressor)
cv_runner.py       ClearerVoice MossFormer2 runner (subprocess, exact progress)
setup.sh           installs the mise toolchain, builds .venv, links deep-filter
uninstall.sh       deletes the entire project + prunes uv wheel cache
mise.toml          toolchain pin: Python, uv, deep-filter; mise only (see README)
demo/              published before/after clips
.venv/             torch, clearvoice, bundled ffmpeg       (not in git)
models/            ClearerVoice checkpoint                 (not in git)
```
