"""Phrase leveler: lifts speech phrases that are quieter than the speaker's
typical level, so the voice stays consistent. It only ever adds gain, only to
speech, and never to short sounds (breaths, "umm", clicks) or long silences.

It runs between denoise and the master. The master's compressor shrinks any
level difference above its threshold (2:1 halves it), so a boost applied
before it is partly undone. Rendering the master to check would cost a full
extra pass per round, so the compressor is predicted here instead, per 10 ms
frame, and the boost is topped up until the predicted result is level. On an
Apple M5 this takes about 1 s per 20 minutes of audio.

Pure numpy; no models, no randomness.
"""

import numpy as np

HOP = 0.010          # analysis hop, s
WIN = 0.020          # frame RMS window, s
TOL_DB = 1.5         # phrases within this of typical are left alone
MAX_BOOST_DB = 10.0  # most a phrase is lifted, as heard after mastering
MIN_PHRASE = 0.6     # s of speech: shorter blips get no boost
JOIN_GAP = 0.25      # s: pauses shorter than this stay inside one phrase
LOCAL = 2.0          # s: level window inside a phrase (passages, not syllables)
SILENCE_RESET = 1.2  # s without speech: gain returns to 0 dB
EQ_OFFSET = 0.25     # dB the master's tone EQ adds to voice (measured on the demo clips)


def frame_db(x, sr):
    """Per-frame energy and dB, 20 ms windows every 10 ms (O(n) via cumulative sums)."""
    hop, win = int(HOP * sr), int(WIN * sr)
    n = max(1, (len(x) - win) // hop + 1)
    cs = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = np.arange(n) * hop
    e = (cs[np.minimum(starts + win, len(x))] - cs[starts]) / win
    return e, 10 * np.log10(e + 1e-12)


def speech_mask(db):
    return db > max(np.percentile(db, 10) + 12, np.percentile(db, 95) - 25)


def smooth(g, secs):
    """Zero-phase box smoothing; edges extend the end values instead of pulling toward 0."""
    k = max(1, int(secs / HOP))
    ker = np.ones(k) / k
    for _ in range(2):
        g = np.convolve(np.pad(g, (k, k), mode="edge"), ker, "same")[k:-k][::-1]
    return g


def phrases(speech):
    """(start, end) frame runs of speech, joining pauses shorter than JOIN_GAP."""
    idx = np.flatnonzero(speech)
    if not len(idx):
        return []
    runs, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > JOIN_GAP / HOP:
            runs.append((s, prev + 1))
            s = i
        prev = i
    runs.append((s, prev + 1))
    return runs


def boost_curve(e, db, speech, tol=TOL_DB):
    """Gain in dB per frame that lifts quiet phrases toward the typical level."""
    runs = [(a, b) for a, b in phrases(speech) if speech[a:b].sum() * HOP >= MIN_PHRASE]
    if not runs:
        return np.zeros(len(db))
    # Local speech level inside each phrase; the window never reaches past the
    # phrase, so a quiet phrase is not averaged with louder speech around it.
    k = int(LOCAL / HOP) | 1
    local = np.full(len(db), -120.0)
    for a, b in runs:
        es, sp = (e * speech)[a:b], speech[a:b].astype(float)
        i = np.arange(b - a)
        lo, hi = np.maximum(i - k // 2, 0), np.minimum(i + k // 2 + 1, b - a)
        ce, cs = np.concatenate([[0], np.cumsum(es)]), np.concatenate([[0], np.cumsum(sp)])
        local[a:b] = 10 * np.log10((ce[hi] - ce[lo]) / np.maximum(cs[hi] - cs[lo], 1) + 1e-12)
    typical = float(np.median(np.concatenate([local[a:b][speech[a:b]] for a, b in runs])))
    deficit = typical - local
    knee = np.clip((deficit - tol) / max(tol, 0.25), 0, 1)       # soft deadband, then full correction
    want = np.clip(deficit * knee, 0, MAX_BOOST_DB)
    g = np.full(len(db), np.nan)
    for a, b in runs:
        g[a:b] = smooth(want[a:b], 0.4) if b - a > 3 else want[a:b]
    # Between phrases: glide from one phrase's gain to the next inside the pause,
    # or back to 0 dB across long silences and at the edges.
    known = ~np.isnan(g)
    filled = np.interp(np.arange(len(g)), np.flatnonzero(known), g[known])
    gap, i = int(SILENCE_RESET / HOP), 0
    while i < len(g):
        if known[i]:
            i += 1
            continue
        j = i
        while j < len(g) and not known[j]:
            j += 1
        if j - i >= gap or i == 0 or j == len(g):
            filled[i:j] = 0
        i = j
    return np.maximum(smooth(filled, 0.12), 0)


def predict_compressor(db, comp):
    """Level per frame after the master's compressor (attack/release follower,
    soft knee). Only differences matter: loudnorm afterwards is a near-constant offset."""
    if comp is None:
        return db
    thr, ratio, attack, release = comp
    lvl = db + EQ_OFFSET
    a, r = np.exp(-HOP / attack), np.exp(-HOP / release)
    env = np.empty_like(lvl)
    v = lvl[0]
    for i, l in enumerate(lvl):
        v = a * v + (1 - a) * l if l > v else r * v + (1 - r) * l
        env[i] = v
    over, k = env - thr, 2.82843                                 # ffmpeg acompressor's default knee
    gr = np.where(over <= -k / 2, 0.0,
         np.where(over >= k / 2, (1 / ratio - 1) * over,
                  (1 / ratio - 1) * (over + k / 2) ** 2 / (2 * k)))
    return lvl + gr


def level(x, sr, comp, rounds=6):
    """Return (leveled audio, gain in dB per frame). comp = (threshold dB, ratio,
    attack s, release s) of the master's compressor, or None without a master."""
    if len(x) < int(WIN * sr) * 4:
        return x, np.zeros(1)
    e, db = frame_db(x, sr)
    speech = speech_mask(db)
    g = boost_curve(e, db, speech)
    if g.max() <= 0:
        return x, g
    for _ in range(rounds):                                      # top up what the compressor takes back
        out = predict_compressor(db + g, comp)
        rest = boost_curve(10 ** (out / 10), out, speech, tol=0.5)
        if rest.max() < 0.4:
            break
        g = np.clip(g + rest, 0, 2 * MAX_BOOST_DB)
    t = np.arange(len(g)) * HOP + WIN / 2
    gain = 10 ** (np.interp(np.arange(len(x)) / sr, t, g) / 20)
    return (x * gain).astype(x.dtype), g
