"""Fixed separation of likely capture noise from a solo performance, before inference."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter
from scipy.signal import istft, stft


@dataclass(frozen=True)
class Recording:
    performance: np.ndarray
    residual: np.ndarray
    bursts: tuple[tuple[int, int], ...]
    quiet_frames: int


def _impulses(x, rate):
    """Short high-frequency bursts with quieter neighborhoods on BOTH sides."""
    block = max(2, round(rate * 0.00025))
    length = len(x) // block
    detail = np.diff(x, 2, prepend=[x[0], x[0]])[: length * block]
    level = np.sqrt(np.mean(detail.reshape(length, block) ** 2, axis=1))
    # A sustained attack raises the level after it. Use the higher median to
    # keep the attack, and require an exceptional, isolated peak.
    radius = 8
    background = median_filter(level, size=2 * radius + 1, mode="nearest")
    margin = radius + 4
    local = np.maximum(np.roll(background, margin), np.roll(background, -margin))
    marks = level > 8 * np.maximum(local, np.max(abs(x)) * 1e-5)
    marks[: margin + radius] = False
    marks[-margin - radius :] = False
    indices = np.flatnonzero(marks)
    cleaned = x.copy()
    spans = []
    for group in np.split(indices, np.flatnonzero(np.diff(indices) > 3) + 1):
        if not len(group) or group[-1] - group[0] > 4:
            continue
        a, b = (int(group[0]) - 1) * block, (int(group[-1]) + 2) * block
        # Interpolate just the burst via the surrounding signal's local
        # autoregression. Both boundaries constrain the unknown samples.
        width = round(0.005 * rate)
        order = min(24, block * 2)
        if a < width or b + width > len(x):
            continue
        region = x[a - width : b + width]
        windows = np.lib.stride_tricks.sliding_window_view(region, order + 1)
        support = np.vstack((windows[: width - order], windows[width + b - a :]))
        design = np.vstack([support, support[:, ::-1]])
        covariance = design.T @ design
        ridge = max(1e-18, 1e-5 * np.trace(covariance))
        filt = np.r_[
            np.linalg.solve(covariance[:-1, :-1] + ridge * np.eye(order), -covariance[:-1, -1]), 1.0
        ]
        signal = x[a - order : b + order].copy()
        signal[order:-order] = 0
        # Find the bridge with the smallest total forward/backward prediction error.
        cols = np.eye(len(signal))[:, order:-order]
        basis = np.lib.stride_tricks.sliding_window_view(cols, order + 1, axis=0)
        rhs = np.lib.stride_tricks.sliding_window_view(signal, order + 1)
        filters = np.stack([filt, filt[::-1]]).T
        matrix = (basis @ filters).transpose(2, 0, 1).reshape(-1, b - a)
        fit = np.linalg.lstsq(matrix, -(rhs @ filters).T.ravel(), rcond=1e-6)[0]
        limit = np.max(abs(support))
        cleaned[a:b] = np.clip(fit, -limit, limit)
        spans.append((a, b))
    return cleaned, tuple(spans)


def separate(audio, rate):
    """Return one immutable choice of target per recording, independent of candidates."""
    x = np.asarray(audio, dtype=float)
    if rate < 8000 or x.ndim != 1 or len(x) < 0.1 * rate or not np.isfinite(x).all():
        raise ValueError("Expected finite mono audio, at least 100 ms at 8 kHz or higher")
    y, bursts = _impulses(x, rate)
    size = 2 * round(0.012 * rate)
    overlap = 3 * size // 4
    _, _, z = stft(y, rate, nperseg=size, noverlap=overlap)
    power = abs(z) ** 2
    energy = power.sum(axis=0)
    # Require real quiet intervals and ignore digital silence. Skip tonal
    # frames so a soft sustained note cannot set its own suppression level.
    peak = np.quantile(energy, 0.95)
    quiet = (energy < peak * 0.001) & (energy > peak * 1e-12) & (power.max(axis=0) < 0.24 * energy)
    quiet[[0, -1]] = False
    if quiet.sum() >= 12:
        floor = np.median(power[:, quiet], axis=1)[:, None] / np.log(2)
        local = uniform_filter(power, size=(3, 3))
        gain = np.clip(1 - 2 * floor / np.maximum(local, 1e-25), 0, 1)
        _, y = istft(z * gain, rate, nperseg=size, noverlap=overlap)
        y = y[: len(x)]
    residual = x - y
    y.setflags(write=False)
    residual.setflags(write=False)
    return Recording(y, residual, bursts, int(quiet.sum()))
