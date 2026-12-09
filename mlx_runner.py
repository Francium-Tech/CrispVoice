#!/usr/bin/env python
"""MLX (Apple GPU) runner for the clarity and blend-denoise stages.

Executed by enhance.py as a subprocess using .venv-mlx; never imported by the
main pipeline. Native MLX ports of the same models the torch path uses:

  clarity  MossFormer2_SE_48K   (replaces cv_runner.py / .venv-cv)
  dfn      DeepFilterNet3       (replaces the deepFilter CLI / .venv-dfn)

Safety model, same as gpu_runner.py: the GPU shares unified memory with
macOS, so MLX gets a hard memory limit (a quarter of RAM) and a small buffer
cache. Over-allocation fails this process cleanly; enhance.py then falls back
to the torch path. Inputs arrive with -6 dB headroom; clarity output is
peak-normalized before writing so no peak above full scale reaches a file.

Usage: mlx_runner.py {clarity|dfn} in.wav out.wav   (both 48 kHz mono wav)
"""

import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
# Keep downloaded weights inside the project (uninstall.sh removes them).
os.environ.setdefault("HF_HOME", str(PROJECT_DIR / "models" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import mlx.core as mx
import numpy as np
import soundfile as sf

SR = 48000


def cap_memory():
    total = mx.device_info()["memory_size"]
    mx.set_memory_limit(total // 4)
    mx.set_cache_limit(512 * 1024**2)


MOSSFORMER_REPO = "starkdmi/MossFormer2_SE_48K_MLX"


def mossformer_dir():
    """Local model dir in the layout mlx-audio's loader expects.

    The upstream MLX repo now ships only model_<precision>.safetensors and no
    config.json, which mlx-audio 0.6.x still asks for. Fetch the fp32 weights
    (lossless vs the torch checkpoint) and write the default config beside them.
    """
    import json

    from huggingface_hub import hf_hub_download
    from mlx_audio.sts.models.mossformer2_se import MossFormer2SEConfig

    d = PROJECT_DIR / "models" / "mossformer2_se_mlx"
    d.mkdir(parents=True, exist_ok=True)
    weights = d / "model.safetensors"
    if not weights.exists():
        src = hf_hub_download(repo_id=MOSSFORMER_REPO, filename="model_fp32.safetensors")
        weights.symlink_to(src)
    cfg = d / "config.json"
    if not cfg.exists():
        cfg.write_text(json.dumps(MossFormer2SEConfig().to_dict(), indent=2))
    return d


def clearvoice_norm(x, eps=1e-6):
    """ClearVoice's input normalization, which the MLX port omits.

    The model is level-dependent: ClearVoice scales input to -25 dB RMS (then
    again on the louder-than-average samples), runs the model, and multiplies
    the output by the returned factor. Without this the MLX output differs
    audibly from torch (corr 0.75 on a 10 s test clip).
    Mirrors clearvoice/dataloader/dataloader.py:audio_norm.
    """
    target = 10 ** (-25 / 20)
    s1 = target / (np.sqrt(np.mean(x**2)) + eps)
    x = x * s1
    p = x**2
    s2 = target / (np.sqrt(p[p > p.mean()].mean()) + eps)
    return x * s2, 1 / (s1 * s2 + eps)


def load_mono(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    if sr != SR:
        sys.exit(f"expected {SR} Hz input, got {sr} Hz")
    return x


def finish(x, out_wav, label):
    x = np.asarray(x, dtype=np.float32).squeeze()
    if not np.isfinite(x).all():
        sys.exit(f"{label}: model produced non-finite samples")
    peak = float(np.abs(x).max()) if x.size else 0.0
    if label == "clarity" and peak > 0.98:
        x = x * (0.98 / peak)
    sf.write(out_wav, x, SR, subtype="FLOAT")
    print(f"{label}: done, peak {float(np.abs(x).max()):.3f}, "
          f"mlx peak mem {mx.get_peak_memory() / 1e9:.2f} GB", flush=True)


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("clarity", "dfn"):
        sys.exit(__doc__.strip().splitlines()[-1])
    mode, in_wav, out_wav = sys.argv[1:]
    cap_memory()
    x = load_mono(in_wav)
    if mode == "clarity":
        from mlx_audio.sts.models.mossformer2_se import MossFormer2SEModel
        model = MossFormer2SEModel.from_pretrained(str(mossformer_dir()))
        xn, undo = clearvoice_norm(x)
        y = model.enhance(xn) * undo
    else:
        from mlx_audio.sts.models.deepfilternet import DeepFilterNetModel
        model = DeepFilterNetModel.from_pretrained(version=3)
        y = model.enhance_array(x)
    finish(y, out_wav, mode)


if __name__ == "__main__":
    main()
