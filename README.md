# CrispVoice

**Studio-quality voice enhancement that never uploads your voice.**

Live demo with before/after audio: [crispvoice.francium.tech](https://crispvoice.francium.tech)

Take any voice recording - a phone memo, a laptop-mic capture, a noisy call -
and get back clean, full-bodied, podcast-ready audio. Runs 100% locally:
your audio never leaves your machine.

Inspired by the excellent [cleanvoice.ai](https://cleanvoice.ai/) and tools
like Adobe Podcast Enhance. They showed what is possible; this project open
sources *how* it is done, for anyone who wants the same result without
sending their voice to a server.

## What it does

CrispVoice cleans the voice and leaves it human. Nothing is generated or
re-synthesized:

1. **Clarity** - a speech-enhancement transformer
   ([ClearerVoice](https://github.com/modelscope/ClearerVoice-Studio)
   MossFormer2_SE_48K) removes background noise and room reverb and sharpens
   the words.
2. **Denoise** - [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet)
   takes out what is left with phase-preserving filtering, so transients,
   breaths and the natural grain of the voice survive.
3. **Mastering** - a broadcast-style ffmpeg chain: chest warmth, articulation
   and air EQ, de-essing, gentle 2:1 compression, and EBU R128 loudness
   normalization to -19 LUFS.

Earlier versions also re-synthesized the voice with a generative model
(Resemble Enhance) to add back bandwidth a cheap microphone never captured.
In blind listening it left a subtle robotic quality a human could pick out,
so it was removed in December 2026: a podcast voice has to sound like a
person first.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full technical breakdown,
including how the mastering EQ was fitted band-by-band against a commercial
tool's output.

## Hear it

Three short clips, before and after (or use the players on the
[demo page](https://crispvoice.francium.tech)):

| Voice | Before | After |
|---|---|---|
| Interview, room noise | [demo/noise.m4a](demo/noise.m4a) | [demo/crispvoice.mp3](demo/crispvoice.mp3) |
| Broadcast clip, compressed | [demo/woman.m4a](demo/woman.m4a) | [demo/woman_crispvoice.mp3](demo/woman_crispvoice.mp3) |
| Casual memo, mild background noise | [demo/umm.m4a](demo/umm.m4a) | [demo/umm_crispvoice.mp3](demo/umm_crispvoice.mp3) |

## Quickstart

Requires [mise](https://mise.jdx.dev) and curl. Tested on macOS
(Apple Silicon); Linux x86_64 should work. ~2 GB disk total (two model
environments plus weights; everything except the shared mise interpreter
lives inside this folder and uninstalls with it).

```sh
git clone https://github.com/Francium-Tech/CrispVoice.git
cd CrispVoice
./setup.sh                    # one-time: mise toolchain + PyTorch + models
./enhance recording.mp3       # writes recording_studio.mp3
```

More options:

```sh
./enhance in.mp3 out.wav          # output format follows the extension; use .wav for lossless
./enhance in.mp3 --preview 30     # quick sample: process only the first 30 seconds
./enhance in.mp3 --preset natural # lighter compression, more dynamics
./enhance in.mp3 --no-clarity     # DeepFilterNet denoise only
./enhance in.mp3 --threads 4      # leave some CPU for other work (default: all cores)
./enhance in.mp3 --no-master      # skip the mastering chain
```

Each stage shows a progress bar with time left. A 20-minute recording takes
about 2.5 minutes on an Apple M5.

## Design principles

- **Private by default.** No network calls after setup. Ever.
- **Self-contained.** PyTorch, model weights, and even the ffmpeg binary all
  live inside the project folder. `./uninstall.sh` removes every trace in
  one go.
- **Fast by default.** The clarity model runs on the Apple GPU; DeepFilterNet
  and the mastering chain use every CPU core at normal priority. Each model
  runs in its own short-lived subprocess, so its memory is released as soon
  as the stage ends. `--threads 4` leaves room for other work.
- **Every runtime comes from mise.** See the toolchain policy below.

## Toolchain policy: mise only

Python and uv are installed **only** through [mise](https://mise.jdx.dev),
pinned in [`mise.toml`](mise.toml). This is a hard rule, not a preference:

- No Homebrew, apt, pyenv, python.org installers, or `curl | sh` installs of
  Python or uv for this project.
- uv never downloads an interpreter of its own: `mise.toml` sets
  `UV_PYTHON_DOWNLOADS=never`, and `setup.sh` builds every venv on
  `$(mise which python)`.
- Never `pip install` into a system or Homebrew Python. Packages live only in
  the project venvs (`.venv` and `.venv-dfn`), which
  `setup.sh` creates on mise's Python.
- To change a version, edit `mise.toml`, delete the `.venv*` folders, and
  rerun `./setup.sh`. Python stays on 3.11 while the DeepFilterNet env pins
  torch 2.1.2, which has no wheels for newer Pythons.

## Credits

- [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)
  for the MossFormer2 speech-enhancement model.
- [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) for the
  phase-preserving denoiser.
- [Resemble AI](https://github.com/resemble-ai/resemble-enhance), whose
  enhancement model powered CrispVoice through 2026.
- [cleanvoice.ai](https://cleanvoice.ai/) for the inspiration and the
  quality bar to chase.
- [FFmpeg](https://ffmpeg.org/) for decoding, mastering, and encoding.

## About

CrispVoice is an open source project by [Francium Tech](https://francium.tech).

## License

MIT. Model weights are downloaded from their own projects at setup or first
run and are not part of this repository.
