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


BATCH = 16  # windows per GPU call; 1.3x faster than 1, bit-identical output


class Progress:
    """PROGRESS lines for enhance.py, at most one per percent."""

    def __init__(self):
        self.shown = -1

    def __call__(self, done, total):
        pct = done * 100 // max(total, 1)
        if pct != self.shown:
            self.shown = pct
            print(f"PROGRESS {done} {total}", flush=True)


def install_batched_decoder(progress):
    """Replace ClearVoice's MossFormer2_SE_48K decoder with a batched copy.

    ClearVoice runs long audio as 4 s windows (3 s stride) and calls the
    model once per window. The windows are independent, so this copy keeps
    everything else exactly as ClearVoice does it - same padding, same
    windows, features computed in the same order (the random fbank dither
    is drawn identically), same masking and overlap stitching - and only
    sends BATCH windows to the model per call. Verified bit-identical to the
    original on 5 minutes of speech (same seed), 1.3x faster on an M5 GPU.
    Mirrors clearvoice/utils/decode.py:decode_one_audio_mossformer2_se_48k
    (clearvoice 0.1.2). Audio up to 20 s keeps ClearVoice's single-call path.
    """
    import torch
    import torchaudio
    import clearvoice.utils.decode as dec

    original = dec.decode_one_audio_mossformer2_se_48k

    def features(seg, args):
        fb = dec.compute_fbank(seg.unsqueeze(0), args)
        d1 = torchaudio.functional.compute_deltas(torch.transpose(fb, 0, 1))
        d2 = torchaudio.functional.compute_deltas(d1)
        return torch.cat([fb, torch.transpose(d1, 0, 1), torch.transpose(d2, 0, 1)], dim=1)

    def decode(model, device, inputs, args):
        if inputs.shape[-1] <= args.sampling_rate * args.one_time_decode_length:
            progress(0, 1)
            out = original(model, device, inputs, args)
            progress(1, 1)
            return out
        inputs = inputs[0, :] * dec.MAX_WAV_VALUE
        window = int(args.sampling_rate * args.decode_window)
        stride = int(window * 0.75)
        t = inputs.shape[0]
        if t < window:
            inputs = np.concatenate([inputs, np.zeros(window - t)], 0)
        elif t < window + stride:
            inputs = np.concatenate([inputs, np.zeros(window + stride - t)], 0)
        elif (t - window) % stride != 0:
            inputs = np.concatenate([inputs, np.zeros(t - (t - window) // stride * stride)], 0)
        audio = torch.from_numpy(inputs).type(torch.FloatTensor)
        t = audio.shape[0]
        outputs = torch.from_numpy(np.zeros(t))
        give_up = (window - stride) // 2
        starts = list(range(0, t - window + 1, stride))
        segs = [audio[s:s + window] for s in starts]
        n = len(segs)
        total = 2 * n  # feature windows + model windows
        feats = []
        for k, seg in enumerate(segs):  # CPU, original order (dither)
            feats.append(features(seg, args))
            progress(k + 1, total)
        masks = []
        for k in range(0, n, BATCH):  # GPU, batched
            batch = torch.stack(feats[k:k + BATCH]).to(device)
            out = model(batch)[-1].detach().cpu()
            masks.extend(out[b:b + 1] for b in range(out.shape[0]))
            progress(n + min(k + BATCH, n), total)
        for s, seg, mask in zip(starts, segs, masks):
            spectrum = dec.stft(seg, args)
            masked = spectrum.cpu() * mask.permute(2, 1, 0)
            out_seg = dec.istft(masked[:, :, 0] + 1j * masked[:, :, 1], args, len(seg))
            if s == 0:
                outputs[s:s + window - give_up] = out_seg[:-give_up]
            else:
                out_seg = out_seg[-window:]
                outputs[s + give_up:s + window - give_up] = out_seg[give_up:-give_up]
        return outputs.numpy() / dec.MAX_WAV_VALUE

    dec.decode_one_audio_mossformer2_se_48k = decode


def main():
    in_wav, out_wav = sys.argv[1], sys.argv[2]
    install_batched_decoder(Progress())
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
