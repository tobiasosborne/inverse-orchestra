"""Estimate sparse resonance locations, individual decay envelopes and noise levels."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from experiments.library.analysis import analyze
from experiments.library.features import LIMIT, H, hz, norm
from experiments.library.learn import compile_bank
from experiments.library.profile import local_weights
from experiments.provenance import file_sha256

from .material import RATE
from .modal import BANDS, MODES, PITCHES, TAIL, TIMES, VELOCITIES, VERSION

BASE = Path("runs/library/bank.npz")
FFT = 32768
FREQ = np.fft.rfftfreq(FFT, 1 / RATE)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=float))))


def spectrum(x, start, stop):
    a, b = round(start * RATE), round(stop * RATE)
    y = x[a:b]
    if len(y) < 32:
        return np.zeros(len(FREQ))
    window = np.hanning(len(y))
    return abs(np.fft.rfft(window * y, n=FFT)) ** 2 * (2 / (FFT * (window @ window)))


def peak_data(recording, x):
    level = rms(x[: RATE // 10])
    y = x / max(level, 1e-8)
    power = spectrum(y, 0.008, 0.42)
    index = find_peaks(power, distance=11)[0]
    index = index[(FREQ[index] >= 30) & (FREQ[index] < 10000)]
    index = index[np.argsort(-power[index])[:72]]
    pitch = 1.0
    if recording.instrument == "Timpani":
        pitch = float(hz(recording.pitch))
        nearby = index[abs(FREQ[index] / pitch - 1) < 0.035]
        if len(nearby):
            pitch = FREQ[nearby[0]]
    return y, 20 * np.log10(level), FREQ[index] / pitch, np.sqrt(power[index]), pitch


def centers(measured, drum):
    """Learn a common ordered set of spectral peaks for a family of hits."""
    a, b = (-1.5, 4.7) if drum else (4.8, 13.3)
    grid = np.arange(a, b, 0.01)
    histogram = np.zeros(len(grid))
    for _, _, freq, amp, _ in measured:
        j = np.rint((np.log2(freq) - a) / 0.01).astype(int)
        use = (j >= 0) & (j < len(grid))
        np.add.at(histogram, j[use], amp[use] ** 0.7)
    density = gaussian_filter1d(histogram, 2)
    order = np.argsort(-density)
    chosen = [0.0] if drum else []
    for k in order:
        if all(abs(grid[k] - v) > 0.13 for v in chosen):
            chosen.append(grid[k])
        if len(chosen) == MODES:
            break
    return np.exp2(sorted(chosen))


def partials(row, base, name):
    x, _, freq, energy, pitch = row
    center = base.copy()
    # Select a single strong peak per interval. Leave the other power for
    # the stochastic residual. Weak or absent peaks keep the common location.
    edges = np.sqrt(base[:-1] * base[1:])
    assignment = np.searchsorted(edges, freq)
    active = np.zeros(MODES, bool)
    for k in range(MODES):
        found = np.flatnonzero(assignment == k)
        if len(found) and energy[found[0]] > 0.014 * energy.max():
            center[k] = freq[found[0]]
            active[k] = True
    absolute = center * pitch
    # Separate all bins into mutually exclusive neighborhoods.
    nearest = np.searchsorted(np.sqrt(absolute[:-1] * absolute[1:]), FREQ)
    ceiling = {"Timpani": 0.97, "Bass drum": 0.88, "Snare": 0.38, "Clash cymbals": 0.15}[name]
    curves = []
    for t in TIMES:
        span = min(t, 0.135)
        power = spectrum(x, t - span, t + span)
        keep = abs(FREQ - absolute[nearest]) < np.maximum(0.012 * FREQ, 1.3 / span)
        tone = power * keep * active[nearest] * ceiling
        tonal = np.bincount(nearest, weights=tone, minlength=MODES)
        residual = np.histogram(FREQ, bins=BANDS, weights=power - tone)[0]
        curves.append(np.sqrt(np.maximum(np.r_[tonal, residual], 0)))
    return center, np.array(curves)


def modal_grid(rows):
    name = rows[0][0].instrument
    records, _ = zip(*rows, strict=True)
    measured = [peak_data(r, x) for r, x in rows]
    pitch = np.array([r.pitch for r in records])
    velocity = np.array([r.velocity for r in records])
    base = centers(measured, name == "Timpani")
    positions, amps = (
        np.array(a) for a in zip(*(partials(obs, base, name) for obs in measured), strict=True)
    )
    levels = np.array([v[1] for v in measured])
    # Separate recording gain from the velocity response of the player.
    level_slope = float(np.clip(np.polyfit(velocity - 80, levels, 1)[0], 0.09, 0.30))
    gain = np.clip(levels - np.median(levels) - level_slope * (velocity - 80), -6, 6)
    strength = np.maximum(amps[:, 2, :MODES], 1e-5)
    points = PITCHES if name == "Timpani" else [pitch[0]]
    result = []
    for q in points:
        w = local_weights(pitch, velocity, np.full(len(VELOCITIES), q), VELOCITIES, 2.4, 26)
        ratios = (w @ (strength * positions)) / (w @ strength)
        if name == "Timpani":
            ratios[:, np.argmin(abs(base - 1))] = 1
        curves = np.einsum("mn,ntk->mtk", w, amps**1.5) ** (1 / 1.5)
        db = 20 * np.log10(curves.clip(min=0.0002))
        # Tails cannot swell on their own or follow the source noise floor.
        for i in range(2, len(TIMES)):
            bound = db[:, i - 1] - 3 * (TIMES[i] - TIMES[i - 1])
            db[:, i] = np.minimum(db[:, i], bound)
        level = (VELOCITIES - 80) * level_slope + 0.35 * (w @ gain)
        result.append(np.column_stack([level, ratios, db.reshape(len(level), -1)]))
    return np.array(result, np.float32)


def pitched(rows):
    """Harmonic envelope and dynamic interpolation for the existing Library format."""
    records, waves = zip(*rows, strict=True)
    pluck = records[0].instrument == "Harp"
    pitch = np.array([r.pitch for r in records])
    velocity = np.array([r.velocity for r in records])
    measured = [
        analyze(x[: min(len(x), round((0.50 if pluck else 1.6) * RATE))], p)
        for x, p in zip(waves, pitch, strict=True)
    ]
    q = np.repeat(np.arange(128), 5)
    v = np.tile([44, 62, 80, 98, 116], 128)
    w = local_weights(pitch, velocity, q, v, 3.8 if pluck else 6.5, 20)
    amp = np.array([s.shape for s in measured])
    noise = np.array([s.noise for s in measured])
    shape = np.einsum("mn,nth->mth", w, amp**0.55) ** (1 / 0.55)
    valid = hz(q[:, None]) * H < LIMIT
    shape = norm(shape * valid[:, None, :])
    air = np.einsum("mn,ntb->mtb", w, noise.clip(0, 0.15)) * 0.60
    ctrl = w @ np.array([s.controls for s in measured])
    ctrl[:, 6] = (v - 80) * (0.185 if pluck else 0.15)
    ctrl[:, 5] = np.clip(0.30 * ctrl[:, 5], 0, 0.7)
    ctrl[:, 2] = np.clip(ctrl[:, 2], -12, 12)
    ctrl[:, 0] = np.clip(ctrl[:, 0], 0.025, 0.10)
    ctrl[:, 1] = np.clip(ctrl[:, 1], 0.08, 0.22)
    if pluck:
        rates = []
        for x in waves:
            initial = rms(x[: RATE // 10])
            knots = np.array([0.15, 0.35, 0.75, 1.2])
            values = [
                max(rms(x[int(RATE * k) : int(RATE * (k + 0.08))]), 1e-7)
                if len(x) > RATE * (k + 0.08)
                else 1e-7
                for k in knots
            ]
            levels = np.minimum(-20 * np.log10(np.array(values) / initial), 48)
            rates.append(np.clip((levels @ knots) / (knots @ knots), 5, 55))
        ctrl[:, 0] = 0.006
        ctrl[:, 1] = 0.55
        ctrl[:, 2:6] = 0
        ctrl[:, 7] = w @ rates
        air[:, 1] *= 0.08
    return tuple(arr.reshape(128, 5, *arr.shape[1:]) for arr in (shape, air, ctrl))


def fit(observations, output):
    """Merge unchanged original harmonic grids with new voices. Store modes separately."""
    with np.load(BASE, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["metadata"]))
        names = manifest["voices"]
        sources = [manifest["sources"][name] for name in names]
        voices = list(
            zip(
                names, sources, archive["shape"], archive["noise"], archive["controls"], strict=True
            )
        )
    drums = {}
    provenance = {}
    for name in ("Piccolo", "Harp", *TAIL):
        rows = [(r, x) for r, x in observations if r.instrument == name]
        pitches = [r.pitch for r, x in rows]
        support = [
            [r.pitch for r, x in rows if lo <= r.velocity < hi]
            for lo, hi in ((0, 70), (70, 95), (95, 128))
        ]
        meta = {
            "range": [min(pitches), max(pitches)],
            "counts": [len(k) for k in support],
            "pitches": [sorted(set(k or pitches)) for k in support],
            "recordings": [r.sha256 for r, x in rows],
            "source": rows[0][0].source,
        }
        if name in TAIL:
            drums[name] = modal_grid(rows)
            provenance[name] = meta
        else:
            values = pitched(rows)
            voices.append((name, meta, *values))
            if name == "Harp":
                voices.append(("Harp bass", meta, *values))
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    compile_bank(output / "pitched.npz", voices)
    metadata = {"version": VERSION, "voices": provenance, "prior": file_sha256(BASE)}
    np.savez_compressed(
        output / "drums.npz", metadata=json.dumps(metadata, sort_keys=True), **drums
    )
