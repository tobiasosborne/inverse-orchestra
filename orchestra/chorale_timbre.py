"""Recognize line timbres from partials that competing notes leave exposed."""

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from .chorale_parts import category

HARMONICS = np.arange(1, 33)


def fundamental(pitch):
    return 440 * 2 ** ((np.asarray(pitch) - 69) / 12)


def spectrum(samples, sr, t, p):
    """Measure a short excerpt near the middle of the sounding note."""
    radius = round(0.11 * sr)
    center = round(t * sr)
    x = samples[max(0, center - radius) : center + radius]
    nfft = 1 << (max(len(x), round(sr / 2)) - 1).bit_length()
    amplitude = abs(np.fft.rfft(x * np.hanning(len(x)), nfft))
    f = fundamental(p) * HARMONICS
    df = np.maximum(8, f * 0.018)
    lo = np.floor((f - df) * nfft / sr).astype(int)
    hi = np.ceil((f + df) * nfft / sr).astype(int)
    return np.array([amplitude[l : r + 1].max(initial=0) for l, r in zip(lo, hi)]) ** 0.5


def exposed(p, others):
    """Ignore overtones that another instrument could explain just as well."""
    f = fundamental(p) * HARMONICS
    visible = f < 8000
    for other in others:
        base = fundamental(other)
        nearest = base * np.rint(f / base).clip(min=1)
        visible &= abs(f - nearest) > np.maximum(18, 0.035 * f)
    return visible


def similarities(bank, p, amplitude, usable):
    # Compare shapes on identical support. Remove note loudness and
    # speaker gain. Match register locally within each instrument.
    pitches, templates = bank
    x = amplitude[usable]
    y = templates[:, usable]
    sim = y @ x / (np.linalg.norm(x) * np.linalg.norm(y, axis=1)).clip(min=1e-10)
    distance = (pitches - p) ** 2
    w = np.exp(-0.5 * (distance - distance.min()) / 2**2)
    return np.average(sim, weights=w)


def spectral_votes(samples, sr, lines, library):
    rows = []
    counts = []
    for v, line in enumerate(lines):
        votes = []
        for start, end, p in line:
            if end - start < 0.18:
                continue
            t = (start + end) / 2
            others = [
                q
                for i, notes in enumerate(lines)
                if i != v
                for a, b, q in notes
                if a - 0.06 < t < b + 0.06
            ]
            mask = exposed(p, others)
            if np.count_nonzero(mask) < 3:
                continue
            amps = spectrum(samples, sr, t, p)
            votes.append([similarities(bank, p, amps, mask) for bank in library.values()])
        counts.append(len(votes))
        rows.append(np.mean(votes, axis=0) if votes else np.zeros(len(library)))
    return np.array(rows), counts


def classify(audio, path, features, bank, candidates=None):
    samples, sr = sf.read(audio)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    with np.load(bank) as data:
        library = {k: (x[:, 0], x[:, 1:]) for k, x in data.items()}
    if candidates is not None:
        unknown = set(candidates) - set(library)
        if unknown:
            raise ValueError(f"Not present in the timbre library: {sorted(unknown)}")
        library = {k: v for k, v in library.items() if k in candidates}
    if len(library) < path.shape[1]:
        raise ValueError("Timbre library smaller than the inferred ensemble")
    codes = list(features["instruments"])
    columns = [codes.index(category(k)) for k in library]
    lines = []
    priors = []
    for line in path.T:
        indices = line[np.r_[True, np.diff(line) != 0]]
        lines.append(features["meta"][indices, :3].astype(float).tolist())
        priors.append(features["prob"][indices].mean(axis=0)[columns])
    priors = np.array(priors).clip(min=1e-8)
    similarity, counts = spectral_votes(samples, sr, lines, library)
    # Resolve plausible instrument alternatives by their exposed harmonics.
    # A soft penalty below one tenth of the best class keeps assignment feasible
    # when simultaneous lines vote for the same instrument.
    log_ratio = np.log(priors / priors.max(axis=1, keepdims=True))
    costs = similarity + np.minimum(0, log_ratio + np.log(10))
    costs[np.array(counts) == 0] = log_ratio[np.array(counts) == 0]

    def assign(matrix):
        _, choice = linear_sum_assignment(matrix, maximize=True)
        return [list(library)[j] for j in choice]

    return {
        "classes": list(library),
        "usable_notes": counts,
        "similarity": similarity.tolist(),
        "network": priors.tolist(),
        "spectrum_only": assign(similarity),
        "combined": assign(costs),
    }
