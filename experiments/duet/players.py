"""Measure additive player models from estimated stems and predicted attacks only."""

import numpy as np
from scipy.fft import rfft
from scipy.signal import butter, sosfilt

SOURCE = 16000
RATE = 44100
WIDTH = 1152
NFFT = 4096
HOP = 80
H = np.arange(1, 33)


def freq(p):
    return 440 * 2 ** ((np.asarray(p) - 69) / 12)


def frequencies(pitch, stiffness):
    return freq(pitch) * H * np.sqrt(1 + stiffness * (H**2 - 1))


def analyze(x):
    win = np.hanning(WIDTH)
    blocks = np.lib.stride_tricks.sliding_window_view(np.pad(x, WIDTH // 2), WIDTH)[::HOP]
    mag = np.empty((len(blocks), NFFT // 2 + 1), np.float32)
    for i in range(0, len(blocks), 300):
        mag[i : i + 300] = abs(rfft(blocks[i : i + 300] * win, n=NFFT)) * (2 / win.sum())
    return mag


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def track(mag, p, idx, piano):
    # Joint inharmonicity / detuning fit. The selected piano mode is shared
    # across a note. Violin intonation can change every analysis frame.
    cents = np.arange(-40, 49, 4) if piano else np.arange(-72, 81, 4)
    B = (
        np.array([0.0, 0.00005, 0.00013, 0.0003, 0.00065, 0.0012, 0.0025])
        if piano
        else np.array([0.0])
    )
    hz = frequencies(p + cents[None, :, None] / 100, B[:, None, None])
    bins = np.rint(hz * NFFT / SOURCE).astype(int)
    valid = bins < NFFT // 2
    bins = np.minimum(bins, NFFT // 2)
    sub = mag[idx]
    scores = []
    for spec, mask in zip(bins, valid, strict=True):
        a = sub[:, spec[:, :14]] * mask[None, :, :14]
        scores.append((np.sqrt(a) * H[None, None, :14] ** 0.17).sum(axis=-1))
    score = np.stack(scores)
    mode = score.max(axis=2).mean(axis=1).argmax()
    best = score[mode].argmax(axis=1)
    if piano:
        best[:] = score[mode].sum(axis=0).argmax()
    chosen = bins[mode, best]
    levels = sub[np.arange(len(idx))[:, None], chosen] * valid[mode, best]
    return cents[best], float(B[mode]), levels, hz[mode, best]


def note_examples(x, events, piano):
    """Estimate exposed partials. Mask energy that another sounding key could own."""
    mag = analyze(x)
    examples = []
    for j, (a, b, midi, _) in enumerate(events):
        p = int(midi)
        available = (events[:, 0] - a)[(events[:, 2] == p) & (events[:, 0] > a + 0.04)]
        end = min(float(available.min()) if len(available) else 2.0, 0.36 if piano else b - a)
        if end < 0.075:
            continue
        index = np.arange(round((a - 0.035) * SOURCE / HOP), round((a + end) * SOURCE / HOP))
        index = index[(index >= 0) & (index < len(mag))]
        if len(index) < 11:
            continue
        t = index * HOP / SOURCE - a
        cents, B, level, hz = track(mag, p, index, piano)
        exposed = hz < 0.46 * SOURCE
        for k in np.flatnonzero((events[:, 0] < a + end) & (events[:, 1] > a - 0.14)):
            if k == j:
                continue
            other = freq(events[k, 2])
            multiple = np.maximum(1, np.rint(hz / other))
            near = abs(hz - other * multiple) < np.maximum(18.0, 0.012 * hz)
            overlap = (a + t >= events[k, 0] - 0.02) & (a + t < events[k, 1] + 0.12)
            exposed &= ~(overlap[:, None] & near)
        # A piano onset must supply new energy above already ringing keys.
        if piano:
            level = (
                np.sqrt(np.maximum(level**2 - 0.78 * np.mean(level[t < 0] ** 2, axis=0), 0))
                if np.any(t < 0)
                else level
            )
        use = (t >= 0.025) & (t < min(end, 0.18) if piano else t < end - 0.02)
        if not use.any():
            continue
        norm = np.median(np.linalg.norm(level[use, :12], axis=1))
        if norm < 0.006:
            continue
        body = normalized(np.median(level[use], axis=0))
        clear = exposed[use].mean(axis=0) > 0.55
        if not clear[:6].any() or np.linalg.norm(body[:6]) < 0.45:
            continue
        attack = normalized(np.mean(level[(t >= 0) & (t < 0.055)], axis=0))
        early = np.median(np.linalg.norm(level[(t >= 0.03) & (t < 0.08)], axis=1))
        late = (
            np.median(np.linalg.norm(level[t > 0.16], axis=1))
            if end > 0.20 and (t > 0.16).any()
            else 0
        )
        fall = float(np.log(early / late) / 0.2) if min(early, late) > 1e-6 else np.nan
        vib = 0.0
        depth = 0.0
        if not piano and end > 0.42:
            ctr = cents[use]
            freqs = np.arange(4.0, 8.3, 0.1)
            y = (ctr - ctr.mean()) * np.hanning(len(ctr))
            energy = 4 * abs(np.exp(-2j * np.pi * freqs[:, None] * t[use]) @ y) / len(ctr)
            vib = freqs[energy.argmax()]
            depth = energy.max()
        examples.append((p, body, clear, attack, np.median(cents[use]), B, fall, vib, depth))
    return examples


def fit(x, events, piano):
    examples = note_examples(x, events, piano)
    if len(examples) < 8:
        raise ValueError("Too few usable note estimates to fit this chair")
    p, body, mask, attack, tune, stiffness, fall, vib, depth = map(
        np.asarray, zip(*examples, strict=True)
    )
    anchors = np.unique(p)
    profiles = []
    settings = []
    for note in anchors:
        weights = np.exp(-0.5 * ((p - note) / (2.3 if piano else 1.65)) ** 2)
        weights /= weights.sum()
        # Shrink unreliable and colliding partials towards the instrument mean.
        w = weights[:, None] * (0.15 + 0.85 * mask)

        def profile(values, w=w, note=note):
            global_mean = np.sum(values * mask, axis=0) / np.maximum(mask.sum(axis=0), 1)
            shape = ((w * values).sum(axis=0) + 0.07 * global_mean) / (w.sum(axis=0) + 0.07)
            shape *= np.clip((8000 - freq(note) * H) / 1200, 0, 1)
            return normalized(shape)

        profiles.append([profile(attack), profile(body)])
        stretch = weights @ stiffness.clip(0, 0.0012)
        decline = weights @ np.nan_to_num(fall, nan=2.5).clip(0.5, 6)
        settings.append([weights @ tune.clip(-25, 30), stretch, decline])
    return {
        "anchors": anchors,
        "profiles": np.array(profiles),
        "controls": np.array(settings),
        "vibrato": np.array([np.median(vib[vib > 0]), np.median(depth[vib > 0])])
        if np.any(vib > 0)
        else np.zeros(2),
        "examples": np.array(len(p)),
    }


def closest(voice, pitch):
    f = np.interp(pitch, voice["anchors"], np.arange(len(voice["anchors"])))
    i = int(f)
    j = min(i + 1, len(voice["anchors"]) - 1)
    return tuple(
        (1 - f + i) * voice[k][i] + (f - i) * voice[k][j] for k in ("profiles", "controls")
    )


def noise(rng, t, lo, hi):
    y = sosfilt(
        butter(2, [lo, hi], fs=RATE, btype="bandpass", output="sos"), rng.standard_normal(len(t))
    )
    return y / max(1e-10, np.std(y))


def piano_key(voice, pitch, hold, velocity, rng):
    shapes, (tune, stretch, decline) = closest(voice, pitch)
    t = np.arange(round(RATE * (hold + 0.5))) / RATE
    hit = np.clip((velocity - 65) / 40, -1, 1)
    gain = (velocity / 76) ** 1.6
    f0 = pitch + tune / 100
    hz = frequencies(f0, stretch)
    # Coupled strings beat against each other after the hammer leaves.
    detuning = rng.uniform(0.36, 1.42) * 2 ** ((pitch - 60) / 65)
    phases = rng.uniform(-np.pi, np.pi, len(H))
    partials = normalized(shapes * H ** (0.27 * hit))
    y = np.zeros_like(t)
    early = np.exp(-t / 0.048)
    for h, f, phase, start, body in zip(H, hz, phases, *partials, strict=True):
        if f > 0.45 * RATE or max(start, body) < 0.001:
            continue
        ring = 2 * np.pi * f * t
        env = (body + (start - body) * early) * np.exp(
            -t * (0.28 * decline + 0.12 + 0.012 * h**1.5)
        )
        detune = ring * (2 ** (detuning / 1200) - 1)
        signal = 0.72 * np.sin(ring + phase) + 0.28 * np.sin(ring + detune + phase)
        y += env * signal
    y += noise(rng, t, 900, 7000) * 0.055 * np.exp(-t / 0.013)
    y *= 1 - np.exp(-t / 0.0036)
    y *= np.exp(-np.maximum(0, t - hold) / 0.061)
    y[-256:] *= np.linspace(1, 0, 256)
    return gain * y


def bowed(voice, pitch, hold, velocity, previous, linked, rng):
    shapes, (tune, _, _) = closest(voice, pitch)
    t = np.arange(round((hold + 0.099) * RATE)) / RATE
    rate, depth = voice["vibrato"]
    vibrato = min(36, max(7, depth)) * np.sin(
        2 * np.pi * (rate + rng.uniform(-0.24, 0.24)) * t + rng.uniform(0, 6.28)
    )
    phase = np.clip((t - 0.05) / 0.19, 0, 1)
    drift = np.interp(
        t,
        np.linspace(0, t[-1], max(3, round(10 * t[-1]))),
        rng.normal(0, 2.1, max(3, round(10 * t[-1]))),
    )
    approach = (
        np.clip((previous - pitch) * 14, -72, 72) * np.exp(-t / 0.026)
        if linked
        else -13 * np.exp(-t / 0.025)
    )
    cents = tune + approach + drift + (0.42 + 0.58 * phase) * vibrato
    phi = np.cumsum(freq(pitch + cents / 100)) * 2 * np.pi / RATE
    y = np.zeros_like(t)
    early = np.exp(-t / 0.056)
    strength = np.clip((velocity - 65) / 36, -1.0, 1.0)
    for h, start, body in zip(H, *normalized(shapes * H ** (0.34 * strength)), strict=True):
        if h * freq(pitch) > 0.43 * RATE or max(start, body) < 0.001:
            continue
        shimmer = 1 + 0.045 * np.sin(2 * np.pi * rng.uniform(3, 12) * t + rng.uniform(0, 6.28))
        y += np.sin(h * phi + rng.uniform(0, 6.28)) * (body + (start - body) * early) * shimmer
    air = noise(rng, t, 1700, 9800)
    y += air * (0.011 + (0.018 if linked else 0.045) * early)
    attack = 0.021 if linked else 0.046
    env = np.sin(0.5 * np.pi * np.clip(t / attack, 0, 1)) ** 2
    env *= np.cos(0.5 * np.pi * np.clip((t - hold) / 0.099, 0, 1)) ** 2
    env *= 1 + 0.105 * np.sin(np.pi * t / t[-1]) + 0.036 * phase * vibrato / 25
    return env * (velocity / 74) ** 1.42 * y
