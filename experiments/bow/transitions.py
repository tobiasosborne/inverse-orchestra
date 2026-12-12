"""Model the short, two-sided gesture around a change of violin note."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from .analysis import RATE

TIMES = np.arange(-90, 91, 5) / 1000
INNER = np.abs(TIMES) <= 0.060
OFFSETS = np.rint(TIMES * RATE).astype(int)
HALF = round(0.010 * RATE)
REFERENCE = np.linspace(0, 1, len(TIMES))
HIGH = butter(2, 2400, fs=RATE, btype="highpass", output="sos")


def eligible(notes):
    """Use only adjacent, monophonic joins with room for both anchor windows."""
    a, b, _p = notes[:, :3].T
    if np.any(np.diff(a) < 0):
        raise ValueError("Unsorted attacks")
    result = []
    for j in range(1, len(a)):
        t = a[j]
        if not -0.030001 <= t - b[j - 1] <= 0.100001:
            continue
        if min(b[j] - t, b[j - 1] - a[j - 1]) < 0.115 or t - a[j - 1] < 0.110:
            continue
        if np.count_nonzero((b > t - 0.11) & (a < t + 0.11)) != 2:
            continue
        if t >= 0.11:
            result.append(j)
    return np.asarray(result, dtype=int)


def features(notes, j):
    """Use only the supplied score and time controls, never target amplitudes."""
    a, b, p = notes[:, :3].T
    delta = p[j] - p[j - 1]
    incoming = a[j] - a[j - 1]
    gap = max(0.0, a[j] - b[j - 1])
    before = j >= 2 and a[j - 1] - b[j - 2] < 0.1
    after = j + 1 < len(p) and a[j + 1] - b[j] < 0.1
    rise = p[j - 1] - p[j - 2] if before else 0
    fall = p[j + 1] - p[j] if after else 0
    return np.array(
        [
            3.0 * (delta == 0),
            min(gap / 0.035, 2.4),
            np.log(incoming) / 0.85,
            np.log(b[j] - a[j]) / 0.95,
            min(abs(delta), 12) / 4,
            np.sign(delta) * 0.55,
            p[j] / 15,
            p[j - 1] / 15,
            0.42 * np.sign(delta * rise),
            0.42 * np.sign(delta * fall),
            0.35 * before,
            0.35 * after,
        ]
    )


def db(signal):
    return 10 * np.log10(1e-14 + np.mean(signal**2, axis=-1))


def line(values):
    return (
        values[..., :4].mean(axis=-1, keepdims=True) * (1 - REFERENCE)
        + values[..., -4:].mean(axis=-1, keepdims=True) * REFERENCE
    )


def windows(x, t):
    centers = np.rint(RATE * t).astype(int)
    return x[centers[:, None, None] + OFFSETS[None, :, None] + np.arange(-HALF, HALF)]


def measure(x, t):
    """Relative energy, brightness, and how far the spectrum has moved to the new note."""
    if len(t) == 0:
        return np.empty((0, 3, len(TIMES)))
    if np.min(t) < 0.101 or np.max(t) > (len(x) / RATE - 0.101):
        raise ValueError("Incomplete transition flanks")
    pieces = []
    for chunk in np.array_split(t, len(t) // 48 + 1):
        signal = windows(x, chunk)
        level = db(signal)
        color = db(np.diff(signal, axis=-1)) - level
        mag = abs(rfft(signal * np.hanning(2 * HALF), 2048, axis=-1))[..., :470]
        mag /= np.maximum(1e-9, np.linalg.norm(mag, axis=-1, keepdims=True))
        first = mag[:, :4].mean(axis=1, keepdims=True)
        last = mag[:, -4:].mean(axis=1, keepdims=True)
        delta = last - first
        length = (delta**2).sum(axis=-1)
        progress = ((mag - first) * delta).sum(-1) / np.maximum(0.05, length)
        # Repeated pitches with indistinguishable spectra have no measurable
        # handoff time. Use a short exchange centered on the new attack.
        progress = np.where(length < 0.08, np.clip(0.5 + TIMES / 0.024, 0, 1), progress)
        pieces.append(
            np.stack([level - line(level), color - line(color), progress.clip(0, 1)], axis=1)
        )
    return np.vstack(pieces)


def examples(x, notes):
    indices = eligible(notes)
    if not len(indices):
        raise ValueError("No unobstructed transitions")
    return np.vstack([features(notes, i) for i in indices]), measure(x, notes[indices, 0])


def fit(groups):
    """Store shuffled, dimensionless transition measurements without carrier phase."""
    x, y = [np.concatenate(v) for v in zip(*groups, strict=True)]
    order = np.random.default_rng(349).permutation(len(x))
    return {
        "context": x[order].astype(np.float32),
        "shape": y[order].astype(np.float32),
        "pooled": np.median(y, axis=0).astype(np.float32),
    }


def estimate(model, context, pooled=False):
    if pooled:
        shape = model["pooled"].astype(float)
    else:
        distance = ((model["context"] - context) ** 2).sum(axis=1)
        take = np.argsort(distance)[:48]
        weights = np.exp(-(distance[take] - distance[take[0]]) / 1.35)
        # Interpolate local medians. A single loud exception must not
        # determine the level at a new transition.
        close = model["shape"][take]
        order = np.argsort(close, axis=0)
        total = np.cumsum(weights[order], axis=0)
        index = np.argmax(total >= weights.sum() * 0.5, axis=0)
        shape = np.take_along_axis(np.sort(close, axis=0), index[None], axis=0)[0].astype(float)
    loud, color, amount = gaussian_filter1d(shape, 1.4, axis=1)
    amount = np.maximum.accumulate(amount.clip(0, 1))
    amount = (amount - amount[0]) / max(0.1, amount[-1] - amount[0])
    # Once the new voice takes over, never return to the old pitch.
    amount[TIMES <= -0.065] = 0
    amount[TIMES >= 0.065] = 1
    amount = gaussian_filter1d(amount, 0.8)
    return loud.clip(-16, 4), color.clip(-4, 5), amount


def bridge(x, center, signals, shape, width):
    """Replace only the center of the join. Phase matches the original at each flank."""
    u = np.arange(-width, width)
    seconds = u / RATE
    local = x[center + u]
    loud, color, progress = shape
    phase = np.interp(seconds, TIMES, progress) * np.pi / 2
    new = np.cos(phase) * signals[0] + np.sin(phase) * signals[1]
    # The anchors come from the already-synthesized notes, not the recording.
    anchors = windows(x, np.array([center / RATE]))[0]
    target = line(db(anchors)) + loud
    tint = 10 ** (np.interp(seconds, TIMES, color) / 20) - 1.0
    new += sosfiltfilt(HIGH, new) * tint
    energy = gaussian_filter1d(new**2, sigma=RATE * 0.005, mode="nearest")
    gains = 10 ** (np.interp(seconds, TIMES, target) / 20) / np.sqrt(energy + 1e-9)
    new *= np.minimum(gains, 4.0)
    weight = np.clip((1 - np.abs(u) / width) / 0.48, 0, 1)
    weight = np.sin(0.5 * np.pi * weight) ** 2
    return local + (new - local) * weight


def render(performer, notes, trace, count, model, seed=300):
    """One draw of every bow stroke. Reuse its carriers for all test conditions."""
    if len(trace) != len(notes):
        raise ValueError("Unmatched note controls")
    x = np.zeros(count)
    rng = np.random.default_rng(seed)
    used = []
    carriers = []
    starts = []
    previous = None
    for note in trace:
        start = round(note["start"] * RATE)
        tone, index = performer.bow(note, previous, rng, capture=carriers)
        x[start : start + len(tone)] += tone
        previous = note
        starts.append(start)
        used.append(index)
    outputs = {"original": x, "common": x.copy(), "context": x.copy()}
    indices = eligible(notes)
    mask = np.zeros(count, bool)
    report = []
    for j in indices:
        center = starts[j]
        width = min(round(0.09 * RATE), int(0.46 * (center - starts[j - 1])))
        if j + 1 < len(starts):
            width = min(width, int(0.46 * (starts[j + 1] - center)))
        region = slice(center - width, center + width)
        if mask[region].any():
            raise ValueError("Overlapping edit windows")
        mask[region] = True
        signals = []
        for k in (j - 1, j):
            samples, pad = carriers[k]
            pos = pad + center - starts[k]
            if pos - width < 0 or pos + width > len(samples):
                raise ValueError("Missing oscillator continuation")
            signals.append(samples[pos - width : pos + width])
        pre = features(notes, j)
        for key in ("common", "context"):
            shape = estimate(model, pre, pooled=key == "common")
            outputs[key][region] = bridge(x, center, signals, shape, width)
        report.append([int(j), center, width])
    for y in outputs.values():
        np.testing.assert_array_equal(y[~mask], x[~mask])
    return outputs, report, used
