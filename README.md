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

"Studio quality" is two problems, and this pipeline solves both:

1. **Clarity front-end** - a speech-enhancement transformer
   ([ClearerVoice](https://github.com/modelscope/ClearerVoice-Studio)
   MossFormer2) pre-cleans the recording. Feeding the re-synthesis a clean
   input measurably improves word intelligibility of the final output.
2. **Restoration** - a generative model ([Resemble
   Enhance](https://github.com/resemble-ai/resemble-enhance), MIT)
   re-synthesizes the voice at 44.1 kHz, adding back the bandwidth and body a
   cheap microphone never captured.
3. **Texture blend** - 25% of a
   [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet)-denoised copy is
   mixed back in. Re-synthesis alone sounds subtly synthetic; the blend
   restores natural transients, breaths, and room decay. This stage came out
   of blind A/B testing against a commercial reference and moved the quality
   from "processed" to "studio."
4. **Mastering** - a broadcast-style ffmpeg chain: chest warmth, articulation
   and air EQ, de-essing, gentle 2:1 compression, and EBU R128 loudness
   normalization to -19 LUFS.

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
(Apple Silicon); Linux x86_64 should work. ~9 GB disk total (four model
environments; everything except the shared mise interpreter lives inside
this folder and uninstalls with it).

```sh
git clone https://github.com/Francium-Tech/CrispVoice.git
cd CrispVoice
./setup.sh                    # one-time: mise toolchain + PyTorch + model weights
./enhance recording.mp3       # writes recording_studio.mp3
```

More options:

```sh
./enhance in.mp3 out.wav          # output format follows the extension; use .wav for lossless
./enhance in.mp3 --preview 30     # quick sample: process only the first 30 seconds
./enhance in.mp3 --nfe 32         # ~2x faster, slightly lower quality (default 64)
./enhance in.mp3 --blend 0.4      # more natural texture (default 0.25)
./enhance in.mp3 --preset natural # lighter compression, more dynamics
./enhance in.mp3 --device cpu     # skip the Apple GPU fast path (auto by default)
./enhance in.mp3 --no-clarity     # skip the ClearerVoice pre-clean stage
./enhance in.mp3 --engine mlx     # experimental: clarity + blend stages on native MLX (Apple GPU)
./enhance in.mp3 --denoise-only   # cleanup without generative re-synthesis
./enhance in.mp3 --threads 2      # use even less CPU
./enhance in.mp3 --no-master      # skip the mastering chain
```

Progress, ETA, and memory usage are printed for every chunk.

## Design principles

- **Private by default.** No network calls after setup. Ever.
- **Self-contained.** PyTorch, model weights, and even the ffmpeg binary all
  live inside the project folder. `./uninstall.sh` removes every trace in
  one go.
- **Never hog the machine.** On Apple Silicon the heavy model stage runs on
  the GPU by default, but only inside an isolated subprocess with hard
  memory caps: the GPU shares unified memory with macOS, and an uncapped
  PyTorch MPS run once froze the development machine. If the GPU run fails
  for any reason, that subprocess dies and the stage falls back to CPU.
  Everything else runs on CPU with half the cores, at low process priority,
  with memory bounded by 10-second chunks. An 8-minute recording takes
  roughly 5 minutes; pure CPU (`--device cpu`) is roughly 2.5x real time
  (~20 minutes for the same file).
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
  the project venvs (`.venv`, `.venv-cv`, `.venv-dfn`, `.venv-gpu`), which
  `setup.sh` creates on mise's Python.
- To change a version, edit `mise.toml`, delete the `.venv*` folders, and
  rerun `./setup.sh`. Python stays on 3.11 while the DeepFilterNet env pins
  torch 2.1.2, which has no wheels for newer Pythons.

## Credits

- [Resemble AI](https://github.com/resemble-ai/resemble-enhance) for the
  MIT-licensed enhancement model that does the heavy lifting.
- [cleanvoice.ai](https://cleanvoice.ai/) for the inspiration and the
  quality bar to chase.
- [FFmpeg](https://ffmpeg.org/) for decoding, mastering, and encoding.

## About

CrispVoice is an open source project by [Francium Tech](https://francium.tech).

## License

MIT. Model weights are downloaded separately from
[ResembleAI/resemble-enhance](https://huggingface.co/ResembleAI/resemble-enhance)
(also MIT) and are not part of this repository.
