"""Fit reusable additive wind profiles from isolated development tracks."""

import itertools

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, median_filter

from .oboe import RATE

H = np.arange(1, 41)
HOP = 256
FFT = 8192
SIZE = 2048
# Time relative to the onset, normalized sustain, and time relative to release.
ATTACK = np.array([-0.025, -0.012, 0.0, 0.012, 0.025, 0.04, 0.06, 0.085, 0.11])
BODY = np.array([0.32, 0.48, 0.64])
END = np.array([-0.08, -0.05, -0.025, 0, 0.025, 0.055, 0.09])
BANDS = np.array([150, 500, 1300, 2700, 4600, 8000, 13000])
PARTS = (
    "Flute",
    "Oboe",
    "Clarinet",
    "Alto sax",
    "Flugelhorn",
    "Baritone sax",
    "Bass clarinet",
    "Trombone",
)


def timepoints(duration):
    return np.r_[
        np.minimum(1, duration / 0.4) * ATTACK,
        duration * BODY,
        duration + min(1, duration / 0.4) * END,
    ]


def harmonic_frames(audio, nominal):
    """Estimate tuned partial amplitudes and the quiet spectrum between them."""
    view = np.lib.stride_tricks.sliding_window_view(np.pad(audio, SIZE // 2), SIZE)[::HOP]
    win = np.hanning(SIZE + 1)[:-1]
    result = []
    grid = 2 ** (np.arange(-60, 61, 3) / 1200)
    for indices in np.array_split(np.arange(len(view)), 1 + len(view) // 64):
        f = nominal[indices]
        mag = abs(rfft(view[indices] * win, FFT)) * 2 / win.sum()
        idx = np.rint(f[:, None, None] * grid[None, :, None] * H[:12] * FFT / RATE).astype(int)
        i = np.arange(len(indices))
        score = np.sum(np.sqrt(mag[i[:, None, None], idx]) * H[:12] ** 0.3, axis=-1)
        tuned = f * grid[score.argmax(axis=1)]
        loc = tuned[:, None] * H * FFT / RATE
        a = np.minimum(loc.astype(int), FFT // 2 - 1)
        frac = loc - a
        amp = (mag[i[:, None], a] * (1 - frac) + mag[i[:, None], a + 1] * frac) * (loc < 0.46 * FFT)
        air = []
        for lo, hi in itertools.pairwise(BANDS):
            band = mag[:, round(lo * FFT / RATE) : round(hi * FFT / RATE)]
            # Lower quantiles avoid the deterministic peaks. Retain band power only.
            air.append(np.quantile(band, 0.25, axis=1) * np.sqrt(band.shape[1] / 6))
        result.append(np.column_stack([tuned, amp, *air]))
    return np.vstack(result)


def measured(audio, observations):
    """Observations contain onset, duration and frequency from the calibration take."""
    starts, _duration, nominal = observations.T
    t = np.arange(len(audio) // HOP + 1) * HOP / RATE
    which = np.searchsorted(starts - 0.025, t, side="right").clip(1, len(starts)) - 1
    desc = harmonic_frames(audio, nominal[which])
    cents = 1200 * np.log2(desc[:, 0] / nominal[which])
    amp = desc[:, 1:41]
    power = np.linalg.norm(amp, axis=1)
    profiles = []
    vibrato = []
    for j, (a, d, f) in enumerate(observations):
        inner = (t >= a + 0.22 * d) & (t < a + 0.77 * d)
        norm = np.median(power[inner])
        if d < 0.18 or not norm > 1e-5:
            continue
        midi = 69 + 12 * np.log2(f / 440)
        p = round(midi)
        # Exclude neighboring attacks from late-release samples.
        query = a + timepoints(d)
        if j + 1 < len(starts):
            query = np.minimum(query, max(a + d - 0.04, starts[j + 1] - 0.035))
        index = np.clip(np.rint(query * RATE / HOP).astype(int), 0, len(t) - 1)
        data = desc[index, 1:] / norm
        data = np.minimum(data, 2)
        data[:, 40:] = np.minimum(data[:, 40:], 0.08)
        bend = gaussian_filter1d(median_filter(cents[index], size=3), 1)
        bend -= np.median(bend[len(ATTACK) : len(ATTACK) + 3])
        profiles.append((p, (midi - p) * 100, norm, data, bend))
        if d > 0.65:
            v = cents[(t > a + 0.09) & (t < a + d - 0.08)]
            freqs = np.arange(4, 7.51, 0.1)
            y = (v - np.mean(v)) * np.hanning(len(v))
            spectrum = (
                4
                * abs(np.exp(-2j * np.pi * freqs[:, None] * np.arange(len(v)) * HOP / RATE) @ y)
                / len(v)
            )
            vibrato.append((freqs[spectrum.argmax()], spectrum.max()))
    if len(profiles) < 4:
        raise ValueError("Insufficient calibration notes")
    return profiles, np.median(vibrato, axis=0) if vibrato else np.array([5.0, 0.0])


def fit_voice(audio, observations):
    rows, vibrato = measured(audio, observations)
    pitch, cents, amp, values, bend = map(np.asarray, zip(*rows, strict=True))
    anchors = np.unique(pitch)
    shapes = []
    deviation = []
    # Interpolate among nearby notes, never select a recorded snippet for playback.
    for p in anchors:
        weight = np.exp(-0.5 * ((pitch - p) / 1.35) ** 2)
        weight /= weight.sum()
        shapes.append(np.einsum("i,itj->tj", weight, values))
        deviation.append(weight @ cents)
    return {
        "pitches": anchors,
        "shapes": np.asarray(shapes),
        "cents": np.asarray(deviation),
        "bend": np.median(bend, axis=0),
        "vibrato": vibrato,
        "scatter": np.array([np.std(cents), np.std(20 * np.log10(amp))]),
    }


def together(rows):
    """Estimate offsets from the median attack of at least five distinct chairs."""
    delays = []
    for obs in rows:
        errors = []
        for start in obs[:, 0]:
            nearest = np.array([line[np.argmin(abs(line[:, 0] - start)), 0] for line in rows])
            same = nearest[abs(nearest - start) < 0.15]
            if len(same) >= 5:
                errors.append(start - np.median(same))
        if not errors:
            raise ValueError("No matching ensemble attacks")
        center = np.median(errors)
        delays.append([center, 1.4826 * np.median(abs(np.asarray(errors) - center))])
    return np.array(delays)


def interpolate(voice, pitch):
    anchors = voice["pitches"]
    x = np.interp(pitch, anchors, np.arange(len(anchors)))
    i = int(x)
    w = x - i
    shape = (1 - w) * voice["shapes"][i] + w * voice["shapes"][min(i + 1, len(anchors) - 1)]
    cents = np.interp(pitch, anchors, voice["cents"])
    return shape, cents
