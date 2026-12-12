"""Reconcile ambiguous intonation with independent recurrences of a voicing."""

from collections import Counter
from dataclasses import replace

import numpy as np
import soundfile as sf


def triad(chord):
    pcs = {p % 12 for p in chord}
    return any(
        {root, (root + third) % 12, (root + 7) % 12} == pcs for root in pcs for third in (3, 4)
    )


def deviation(audio, sr, event, neighbors):
    """Scan +/-110 cents using harmonics not masked by the other players."""
    sample = audio[int(sr * event.start) : int(sr * event.end)]
    if len(sample) < 0.16 * sr:
        return None
    nfft = 1 << max(14, (sr - 1).bit_length())
    i = len(sample) // 2
    x = sample[max(0, i - nfft // 2) : i + nfft // 2]
    amp = abs(np.fft.rfft(x * np.hanning(len(x)), n=nfft))
    cents = np.arange(-110, 111)
    frequencies = 440 * 2 ** ((event.pitch - 69 + cents[:, None] / 100) / 12) * np.arange(1, 8)
    mask = np.ones_like(frequencies)
    for other in neighbors:
        fundamental = 440 * 2 ** ((other - 69) / 12)
        separation = (
            abs(frequencies / fundamental - np.maximum(1, (frequencies / fundamental).round()))
            * fundamental
        )
        mask *= np.minimum(1, separation / (9 + frequencies * 0.025))
    mag = np.interp(frequencies, np.arange(len(amp)) * sr / nfft, amp)
    support = (np.sqrt(mag) * mask).sum(axis=1)
    if not support.max() or support.max() < 1.25 * np.median(support):
        return None
    return int(cents[support.argmax()])


def review(score, info, audio):
    """Only revisit isolated nontriadic attacks a semitone from a repeated chord."""
    y, sr = sf.read(audio)
    if y.ndim > 1:
        y = y.mean(axis=1)
    attacks = {}
    for k, c, n in score.rows():
        attacks.setdefault(c.a, {})[k] = c
    ids = list(score.parts)
    if len(ids) < 3:
        return
    chords = {
        t: tuple(group[k].notes[0].pitch for k in ids)
        for t, group in attacks.items()
        if len(group) == len(ids)
    }
    common = Counter(chords.values())
    for t, p in chords.items():
        if common[p] > 1 or triad(p):
            continue
        options = []
        for i, k in enumerate(ids):
            for step in (-1, 1):
                q = (*p[:i], p[i] + step, *p[i + 1 :])
                if common[q] and triad(q):
                    options.append((i, k, step, q))
        if len(options) != 1:
            continue
        i, k, step, q = options[0]
        ch = attacks[t][k]
        note = ch.notes[0]
        cents = deviation(y, sr, note, p[:i] + p[i + 1 :])
        if cents is None or not 30 <= cents * step <= 80:
            continue
        row = next(e for e in info["attacks"] if e["tick"] == t and e["part"] == info["parts"][i])
        info["interpretation"]["edits"].append(
            {
                "rule": "ambiguous intonation",
                "part": row["part"],
                "tick": t,
                "onset_seconds": note.start,
                "original_pitch": note.pitch,
                "revised_pitch": q[i],
                "cents_from_original": cents,
                "matching_ticks": [tick for tick, v in chords.items() if v == q],
            }
        )
        row["original_pitch"] = note.pitch
        row["pitch"] = q[i]
        ch.notes = (replace(note, pitch=q[i]),)
