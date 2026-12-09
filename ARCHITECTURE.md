# CrispVoice - Technical Stack and Processing Flow

A fully local, privacy-first alternative to cleanvoice.ai: takes any voice
recording (mp3/m4a/wav) and outputs studio-quality podcast audio. No audio
ever leaves the machine.

## The two problems being solved

"Studio quality" is not one operation but two:

1. **Subtractive cleanup** - remove what should not be there: background
   noise, hum, room reverb. Classic denoising.
2. **Generative restoration** - add back what a cheap microphone never
   captured: full frequency bandwidth, body, clarity. The information is not
   in the recording, so a neural network re-synthesizes the voice conditioned
   on the input. This is the "high-end mic" effect commercial tools sell.

Both are followed by a broadcast-style mastering chain for the final polish.

## Technical stack

| Layer | Choice | Why |
|---|---|---|
| Runtimes / env manager | mise (Python 3.11.18, uv 0.13.13, pinned in `mise.toml`) + uv venvs | Runtimes come only from mise; uv never downloads its own Python (`UV_PYTHON_DOWNLOADS=never`). Packages live in project venvs (`.venv`, `.venv-cv`, `.venv-dfn`, `.venv-gpu`) built on mise's interpreter; one `uninstall.sh` removes them |
| ML runtime | PyTorch 2.2.2 on CPU (main env) | numpy pinned <2 for compatibility. Decode, blend, and mastering always run on CPU; only the Resemble Enhance model stage may use the GPU (see the GPU fast path row) |
| Clarity front-end | ClearerVoice MossFormer2_SE_48K (own venv `.venv-cv`) | Transformer speech enhancement pre-cleans the input; feeding re-synthesis a clean signal won the blind A/B for word intelligibility. Checkpoint (~211 MB) in `models/clearvoice/` |
| Enhancement model | Resemble Enhance (MIT) | Two-stage: UNet denoiser + latent conditional flow matching (diffusion-style) enhancer, outputs re-synthesized 44.1 kHz speech. Weights (~713 MB) in `models/enhancer_stage2/` |
| GPU fast path | torch 2.7 MPS in isolated subprocess (`.venv-gpu`, `gpu_runner.py`) | ~4.6x faster model stage; hard memory caps + CPU fallback; chunked convs work around Metal's silent >65535-channel corruption |
| Dependency patch | Stub `deepspeed` package in site-packages | Real deepspeed is training-only and does not build on macOS; the stub satisfies imports, inference never calls it |
| Audio I/O + DSP | ffmpeg 7.1 (bundled inside the venv via imageio-ffmpeg) | Decode any input format, apply the mastering filter chain, encode output. soundfile handles wav read/write at the Python boundary |
| Entry point | `./enhance` -> `enhance.py` | Shell wrapper runs Python under `nice -n 15` |

## Processing flow

```mermaid
flowchart TD
    A["input file<br/>(mp3 / m4a / wav)"] --> CL["clarity front-end<br/>ClearerVoice MossFormer2 SE<br/>pre-cleans for word intelligibility"]
    CL --> B["ffmpeg decode<br/>mono, 44.1 kHz, float32"]
    B --> C["chunker<br/>10 s chunks, 1 s overlap"]
    C --> D["Resemble Enhance (Apple GPU, CPU fallback)<br/>generative re-synthesis<br/>(CFM, lambd 0.4, nfe 64)"]
    D --> E["merge chunks<br/>cross-correlation alignment<br/>+ crossfade"]
    CL --> H["DeepFilterNet3<br/>phase-preserving denoise<br/>of the cleaned original"]
    E --> J["texture blend<br/>75% synthesis + 25% original<br/>restores transients, breaths,<br/>room decay"]
    H --> J
    J --> K["peak normalize<br/>(prevents hard clipping)"]
    K --> F["mastering chain (ffmpeg)"]
    F --> G["encode output<br/>wav / mp3 / m4a"]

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

Roughly fifty variants were blind A/B tested against a CleanVoice output of
the same recording, judged by a human listener and by AI review (Gemini
audio analysis for verbal diagnosis; DNSMOS/SQUIM MOS predictors as sanity
checks). The final version scores within a few percent of the commercial
reference. Hard-won lessons:

1. **Peak clipping was the biggest bug.** The model emits peaks above digital
   full scale; encoding without normalization hard-clips them into audible
   crackle. Spectral averages never show this - waveform peaks do.
2. **Static spectral matching fails.** A 28-band FIR match EQ fitted to the
   reference measured within +-1 dB yet sounded phasey and smeared (FIR
   ringing). Gentle low-order filters beat surgical curves.
3. **Re-synthesis alone sounds synthetic.** The winning move was blending
   25% of a phase-preserving denoise of the original back in - it restores
   micro-transients, breath envelopes, and room decay that generative models
   round off.
4. **Aggressive denoising sounds watery.** lambd 0.4 beat 0.9; noise gates
   and multiband compressors introduced more artifacts than they removed.

## Resource safety (hard requirement)

The machine must stay usable while processing:

- The GPU is used for the model stage only, and only inside the isolated
  `gpu_runner.py` subprocess. An early in-process MPS version froze the
  development machine (unbounded unified memory); the current path sets hard
  MPS watermarks (`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5`, low 0.4) so
  over-allocation raises a clean error, the subprocess dies, and the stage
  reruns on CPU. Never run MPS in the main process or without those caps.
- Model uses half the CPU cores (`--threads` to lower further), at low
  process priority (`nice 15`).
- 10-second chunks bound peak memory (~6.6 GB RSS, ordinary swappable
  memory).
- Per-chunk progress lines: percent, elapsed, ETA, and RSS (CPU) or MPS memory (GPU).
- Default device is auto: the model stage runs on Apple GPU (isolated,
  memory-capped subprocess with CPU fallback), ~4.6x faster than CPU; an
  8.5 min file takes ~5 min. --device cpu is ~2.5x real time (~20 min).

## Repo layout

```
enhance            launcher (nice + project venv)
enhance.py         pipeline: decode -> chunked inference -> master -> encode
uninstall.sh       deletes the entire project + prunes uv wheel cache
mise.toml          toolchain pin: Python + uv, mise only (see README "Toolchain policy")
.venv/             torch, resemble-enhance, bundled ffmpeg, deepspeed stub
models/            Resemble Enhance checkpoint + hparams
samples/           test clips and A/B tuning variants
```
