"""Independent, post hoc cross-check against a different MIDI realization.

Only the grader reads the MIDI. The time warp is inferred from the source
waveform and the reference, with no access to the estimated note list.
"""

import csv
import json
from collections import defaultdict, deque
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
import soxr
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

from .fetch import download

MIDIS = [
    ("1st-movement-Allegro-maestoso-Totenfeier", "747ae7f042eff4850d4eb2d27912ee43"),
    ("2nd-movement-Andante-moderato", "8642ce7c16e6600075ed0638c3ae7803"),
    ("3rd-movement-Scherzo-In-ruhig-fliessenttaca", "dcc9aa32dcff42d25ca0e17c70ca2240"),
    ("4th-movement-Ulrich-Sehr-feierlich-aber", "52c01977930dcb986025347ccec86e9d"),
    ("5th-movement-Im-Tempo-Des-Scherzo-Wild-H", "79104089fe8bf8a84109c700e8e540e9"),
]
FPS = 5


def ref_roll(i):
    url, digest = MIDIS[i - 1]
    path = download(
        "https://gustavmahler.com/site/midi/symphony2/" + url + ".midi",
        f"data/grading/{i}.mid",
        digest,
    )
    mid = mido.MidiFile(path)
    changes = [(0, 500000)]
    for tr in mid.tracks:
        t = 0
        for e in tr:
            t += e.time
            if e.type == "set_tempo":
                changes.append((t, e.tempo))
    ticks, tempo = np.array(sorted(dict(changes).items())).T
    seconds = np.r_[0, np.cumsum(np.diff(ticks) * tempo[:-1] / 1e6 / mid.ticks_per_beat)]

    def sec(t):
        j = np.searchsorted(ticks, t, side="right") - 1
        return seconds[j] + (t - ticks[j]) * tempo[j] / 1e6 / mid.ticks_per_beat

    notes = []
    for tr in mid.tracks:
        if "DRUM" in tr.name.upper():
            continue
        t = 0
        pending = defaultdict(deque)
        for e in tr:
            t += e.time
            if e.type not in ("note_on", "note_off"):
                continue
            if e.type == "note_on" and e.velocity:
                pending[e.note].append(t)
            elif pending[e.note]:
                notes.append((sec(pending[e.note].popleft()), sec(t), e.note))
    return roll(notes, round(mid.length * FPS) + 1)


def roll(notes, n):
    x = np.zeros((n, 128), bool)
    for a, b, p in notes:
        # Mark presence at the centre of each frame. Very short notes may
        # fall between sampling instants, equally for both rolls.
        x[max(0, round(a * FPS)) : max(0, round(b * FPS)), p] = True
    return x


def spectrum(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = soxr.resample(y.mean(axis=1), sr, 12000)
    hop = 12000 // FPS
    n = 8192
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, n // 2), n)[hop // 2 :: hop]
    bins = np.arange(n // 2 + 1) * 12000 / n
    ok = (bins > 40) & (bins < 2400)
    midi = np.rint(69 + 12 * np.log2(bins[ok] / 440)).astype(int)
    starts = np.r_[0, np.flatnonzero(np.diff(midi)) + 1]
    sal = np.zeros((len(frames), 128), np.float32)
    window = np.hanning(n).astype(np.float32)
    for lo in range(0, len(frames), 512):
        mag = abs(rfft(frames[lo : lo + 512] * window, workers=3, axis=1))[:, ok]
        sal[lo : lo + len(mag), midi[starts]] = np.maximum.reduceat(mag, starts, axis=1) ** 0.65
    return np.maximum(0, sal - 0.85 * gaussian_filter1d(sal, 3.0, axis=1))


def desc(x):
    x = gaussian_filter1d(x.astype(np.float32), 0.75, axis=0)
    chroma = np.pad(x, ((0, 0), (0, 4))).reshape(len(x), 11, 12).sum(axis=1)
    y = np.column_stack([x, chroma * 0.8])
    y /= np.maximum(1e-6, np.linalg.norm(y, axis=1, keepdims=True))
    return y


def warp(audio, ref):
    # Anti-diagonal vectorization of constrained DTW. Regularize away rapid
    # local tempo fluctuations, allowing slopes from 1/2 to 2.
    x, y = desc(audio), desc(ref)
    n, m = len(x), len(y)
    cost = 1 - x @ y.T
    dp = np.full((n + 2, m + 2), np.inf, np.float32)
    dp[1, 1] = 0
    choice = np.zeros((n, m), np.int8)
    for k in range(n + m - 1):
        a = np.arange(max(0, k - m + 1), min(k + 1, n))
        b = k - a
        near = abs(a / n - b / m) < 0.12
        a, b = a[near], b[near]
        v = cost[a, b]
        candidates = np.stack(
            [dp[a + 1, b + 1] + v, dp[a, b + 1] + 1.5 * v + 0.07, dp[a + 1, b] + 1.5 * v + 0.07]
        )
        dp[a + 2, b + 2] = candidates.min(0)
        choice[a, b] = candidates.argmin(0)
    assert np.isfinite(dp[-1, -1])
    i, j = n - 1, m - 1
    route = []
    while i >= 0 and j >= 0:
        route.append((i, j))
        step = choice[i, j]
        i -= 1 + int(step == 1)
        j -= 1 + int(step == 2)
    a, b = np.array(route[::-1]).T
    return np.interp(np.arange(n), a, b).round().astype(int)


def check(i):
    ref = ref_roll(i)
    spec = spectrum(f"data/mahler/{i}.mp3")
    index = warp(spec, ref)
    gold = ref[index]
    with open(f"outputs/{i}/notes.csv") as f:
        notes = [
            (float(r["written_onset_s"]), float(r["written_end_s"]), int(r["midi_pitch"]))
            for r in csv.DictReader(f)
            if r["staff"] != "Percussion"
        ]
    est = roll(notes, len(index))

    def f1(g):
        return 2 * int((est & g).sum()) / max(1, int(est.sum() + g.sum()))

    linear = ref[np.linspace(0, len(ref) - 1, len(est)).round().astype(int)]
    return {
        "unique_pitch_frame_f1": f1(gold),
        "linear_f1": f1(linear),
        "shift_30s_control_f1": f1(np.roll(gold, 30 * FPS, axis=0)),
        "matched": int((est & gold).sum()),
        "predicted": int(est.sum()),
        "reference": int(gold.sum()),
        "seconds": len(est) / FPS,
    }


if __name__ == "__main__":
    import sys

    for i in map(int, sys.argv[1:] or range(1, 6)):
        result = check(i)
        print(i, result, flush=True)
        Path(f"outputs/{i}/crosscheck.json").write_text(json.dumps(result, indent=2))
