"""Summarize isolated recordings without retaining the samples or phases."""

import io
import itertools
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.fft import rfft, rfftfreq
from scipy.ndimage import binary_closing, find_objects, gaussian_filter1d, label
from scipy.signal import butter, find_peaks, sosfiltfilt

from .features import LIMIT, NOISE_EDGES, H, db, hz, norm

RATE = 24000
FFT = 8192
FREQ = rfftfreq(FFT, 1 / RATE)
HOP = RATE // 100
NOTES = re.compile(r"([A-G])([b#]?)([0-8])")
# Source-side corrections from the training scale audit. These are never
# applied to the other Iowa players or TinySOL. No missing notes are filled in.
SPANS = {
    "Violin.arco.pp.sulA.A4B4.mono.aif": (69, 83),
    "Violin.arco.pp.sulA.C5B5.mono.aif": (84, 95),
    "Violin.arco.pp.sulA.C6.mono.aif": (96, 96),
    "Violin.arco.pp.sulD.C6Db6.mono.aif": (84, 86),
    "Violin.arco.mf.sulG.C4B5.mono.aif": (60, 71),
    "Viola.arco.sulC.mf.C3B3.mono.aif": (48, 57),
    "Viola.arco.sulC.mf.C4C5.mono.aif": (58, 70),
}
# D7 and E-flat7 also appear in the other dynamic's C7 scale.
# Keep the originals in the correctly labeled octave. Cello C2-B2 also
# appears at the start of the longer C2-D3 file.
OMIT = {
    "Violin.arco.ff.sulE.C6B6.mono.aif": {2, 3},
    "Violin.arco.mf.sulE.C6B6.mono.aif": {2, 3},
    "Cello.arco.ff.sulC.C2B2.mono.aif": set(range(12)),
}


def pitch_labels(name):
    if name in SPANS:
        return SPANS[name]
    labels = []
    for step, alter, octave in NOTES.findall(name):
        pc = "C D EF G A B".index(step) + (alter == "#") - (alter == "b")
        labels.append(12 * (int(octave) + 1) + pc)
    if not labels:
        raise ValueError(f"No pitch span in {name}")
    return labels[0], labels[-1]


def dynamic(name):
    return {"pp": -1, "mf": 0, "ff": 1}[re.search(r"\.(pp|mf|ff)\.", name.lower())[1]]


def read(raw, name=""):
    x, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    if name.startswith("Viola.") and ".mono." in name and rate == 44100:
        # 2012 only. The files are labeled 44.1 kHz, but their partials are
        # spaced at 44.1/96 of the expected fundamental, including open strings.
        rate = 96000
    if rate < 22050 or not np.isfinite(x).all():
        raise ValueError("Invalid input recording")
    audio = x.mean(axis=1)
    if rate != RATE:
        audio = soxr.resample(audio, rate, RATE)
    return audio - np.median(audio)


def scales(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if "__MACOSX" in name or "silence" in name.lower():
                    continue
                if name.lower().endswith((".aif", ".aiff", ".wav")):
                    yield Path(name).name, read(z.read(name), Path(name).name)
    else:
        yield path.name, read(path.read_bytes())


def levels(x):
    frames = x[: len(x) // HOP * HOP].reshape(-1, HOP)
    return np.sqrt(gaussian_filter1d((frames**2).mean(axis=1), 0.8))


def cuts(x, ratio=0.11, bridge=1, minimum=22):
    """Return contiguous note spans in samples."""
    power = levels(x)
    threshold = max(float(np.quantile(power, 0.93)) * ratio, 1e-5)
    on = binary_closing(np.pad(power > threshold, 10), iterations=bridge)
    spans = find_objects(label(on)[0])
    return [
        ((s.start - 10) * HOP, (s.stop - 10) * HOP) for (s,) in spans if s.stop - s.start >= minimum
    ]


def spectra(x, centers, size):
    indices = centers[:, None] + np.arange(size)[None, :] - size // 2
    v = x[indices.clip(0, len(x) - 1)]
    return np.abs(rfft(v * np.hanning(size).astype(np.float32), n=FFT))


def fundamental(mag, candidates):
    """One fundamental for the entire harmonic stack, including weak first partials."""
    h = H[:16]
    bins = candidates[:, None] * h * (FFT / RATE)
    i = np.minimum(bins.astype(int), FFT // 2 - 1)
    frac = bins - i
    # The square root limits domination by single peaks and favors a complete stack.
    values = np.sqrt(mag)
    amps = values[:, i] * (1 - frac) + values[:, i + 1] * frac
    weight = (bins < LIMIT * FFT / RATE) / h**0.65
    scores = (amps * weight).sum(axis=-1)
    return candidates[np.argmax(scores, axis=1)]


def condition(x, name):
    # Suppress low-frequency handling and room noise before locating attacks.
    lo, _ = pitch_labels(name)
    highpass = butter(5, 0.70 * hz(lo), btype="highpass", fs=RATE, output="sos")
    return sosfiltfilt(highpass, x).astype(np.float32)


def audit(x, name, pluck=False):
    """Audit expected chromatic order by the spectral pitches of the detected regions."""
    lo, hi = pitch_labels(name)
    if pluck:
        power = levels(x)
        peaks, _ = find_peaks(np.pad(power, 10), distance=130, prominence=0.045 * power.max())
        peaks -= 10
        peaks = np.sort(peaks[np.argsort(-power[peaks])[: hi - lo + 1]])
        spans = [(max(0, j - 2) * HOP, min(len(x), (j + 60) * HOP)) for j in peaks]
        centers = peaks * HOP + 380
    else:
        if ".mono." in name:
            spans = cuts(x, ratio=0.06, bridge=6, minimum=50 if name.startswith("Bass.") else 24)
        elif name.startswith("flute.vib."):
            spans = cuts(x, ratio=0.065, bridge=8, minimum=35)
        elif name.startswith("tuba.pp."):
            spans = cuts(x, ratio=0.20)
        else:
            spans = cuts(x)
        centers = np.array([(a + b) // 2 for a, b in spans])
    if not spans:
        raise ValueError(f"No notes detected in {name}")
    mag = spectra(x, centers, round(RATE * np.clip(8 / hz(lo), 0.045 if pluck else 0.065, 0.24)))
    pad = 4 if pluck or name.startswith("Bass.") else 2
    grid = hz(np.arange(lo - pad, hi + pad + 0.1, 0.02))
    estimates = 69 + 12 * np.log2(fundamental(mag, grid) / 440)
    intended = np.arange(lo, hi + 1)
    pitches = np.rint(estimates).astype(int)
    if not pluck and len(spans) == len(intended):
        # Prefer the known chromatic order over prominent overtones. A few
        # complete bass scales are displaced by several notes.
        if name.startswith("Bass.") and ".mono." in name:
            close = abs(estimates - intended) <= 0.60
            pitches[close] = intended[close]
        else:
            pitches = intended
    return spans, pitches, estimates


@dataclass
class Measurement:
    shape: np.ndarray
    noise: np.ndarray
    controls: np.ndarray


def noise_ratio(mag, f0, size):
    """Estimate broadband energy from bins between harmonics relative to total RMS."""
    nearest = np.rint(FREQ / f0[:, None]) * f0[:, None]
    clean = np.abs(FREQ - nearest) > np.maximum(2 * RATE / size, 0.11 * f0[:, None])
    energies = []
    for lo, hi in itertools.pairwise(NOISE_EDGES):
        indices = slice(np.searchsorted(FREQ, lo), np.searchsorted(FREQ, hi))
        select = clean[:, indices]
        count = select.sum(axis=1)
        power = ((mag[:, indices] ** 2) * select).sum(axis=1) / count.clip(min=1)
        energies.append(power * select.shape[1])
    return np.sqrt(np.column_stack(energies) / (mag**2).sum(axis=1, keepdims=True).clip(min=1e-12))


def analyze(x, pitch, pluck=False):
    """Analyze the already trimmed active part of one note."""
    if len(x) < 4 * HOP:
        raise ValueError("Insufficient active audio")
    level = levels(x)
    f = hz(pitch)
    size = int(min(len(x), RATE * np.clip(8 / f, 0.055, 0.21)))
    # About fifty pitch estimates per second, including both ends of a long note.
    centers = np.unique(
        np.linspace(size // 2, len(x) - size // 2, min(len(level) // 2, 150)).astype(int)
    )
    age = centers / RATE
    mag = spectra(x, centers, size)
    grid = f * np.exp2(np.arange(-70, 71, 2) / 1200)
    f0 = fundamental(mag, grid)
    cents = 1200 * np.log2(f0 / f)
    freqs = f0[:, None] * H
    bins = np.rint(freqs * FFT / RATE).astype(int)
    # A small neighborhood tolerates vibrato within a frame.
    offsets = np.arange(-3, 4)
    peaks = mag[np.arange(len(mag))[:, None, None], (bins[..., None] + offsets).clip(0, FFT // 2)]
    amplitude = norm(peaks.max(axis=2) * (f * H < LIMIT))
    noise = noise_ratio(mag, f0, size)
    n = len(age)
    start = slice(None, max(1, min(n // 4, int(np.searchsorted(age, 0.105)))))
    core = slice(n // 4, n - n // 4)
    if pluck:
        start = slice(None, max(1, int(np.searchsorted(age, 0.060))))
        core = slice(max(0, start.stop - 1), max(start.stop, int(np.searchsorted(age, 0.165))))
    shape = norm(np.stack([np.median(amplitude[s], axis=0) for s in (start, core)]))
    air = np.stack([np.median(noise[s], axis=0) for s in (start, core)])
    target = np.quantile(level, 0.8)
    above = np.flatnonzero(level >= 0.72 * target)
    rise = (above[0] + 1) / 100
    release = (len(level) - above[-1]) / 100
    sweep = np.median(cents[start]) - np.median(cents[core])
    # Demodulate pitch modulation in the plausible vibrato band. An unmodulated
    # player should get near-zero depth, even when there is a slow drift.
    middle = slice(n // 8, n - n // 8)
    z = cents[middle] - np.mean(cents[middle])
    rates = np.arange(4.0, 7.6, 0.2)
    depth = 2 * abs(np.exp(2j * np.pi * rates[:, None] * age[middle]) @ z) / len(z)
    i = depth.argmax()
    decibels = db(level / max(target, 1e-8))
    flutter = np.std(decibels - gaussian_filter1d(decibels, 8))
    decay = 0.0
    if pluck:
        a = int(np.argmax(level))
        b = min(a + 45, len(level) - 1)
        decay = max(0, (decibels[a] - decibels[b]) * 100 / max(1, b - a))
    control = [
        rise,
        release,
        sweep,
        rates[i],
        depth[i],
        flutter,
        20 * np.log10(max(target, 1e-8)),
        decay,
    ]
    return Measurement(shape, air, np.array(control))
