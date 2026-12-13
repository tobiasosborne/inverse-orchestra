"""Spectral synchronization without consulting any note or score prediction."""

from dataclasses import dataclass

import numpy as np
import soundfile as sf
import soxr
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

RATE = 12000
FPS = 25
HOP = RATE // FPS


def audio(path):
    with sf.SoundFile(path) as src:
        resampler = soxr.ResampleStream(src.samplerate, RATE, 1, dtype="float32")
        return np.concatenate(
            [
                resampler.resample_chunk(block.mean(axis=1), last=src.tell() == src.frames)
                for block in src.blocks(
                    dtype="float32", always_2d=True, blocksize=5 * src.samplerate
                )
            ]
        )


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-6)


def spectrum(y):
    """Tone peaks and onsets after removing slowly varying orchestral colour."""
    if y.ndim != 1 or not np.isfinite(y).all() or len(y) < 2 * RATE:
        raise ValueError("Expected finite mono audio, at least two seconds")
    width, fft = 2496, 4096
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, width // 2), width)[::HOP]
    bins = np.arange(fft // 2 + 1) * RATE / fft
    valid = (bins > 40) & (bins < 3600)
    pitch = 69 + 12 * np.log2(bins[valid] / 440)
    tap = np.hanning(width).astype(np.float32)
    rows = []
    for a in range(0, len(frames), 256):
        x = np.abs(rfft(frames[a : a + 256] * tap, n=fft))[:, valid]
        rows.append(x)
    mag = np.concatenate(rows)
    # A pitch-class-independent tuning estimate from distinct spectral peaks.
    peaks = (mag[:, 1:-1] > mag[:, :-2]) & (mag[:, 1:-1] >= mag[:, 2:])
    weight = np.sqrt(mag[:, 1:-1]) * peaks * (pitch[1:-1] > 50) * (pitch[1:-1] < 88)
    resultant = weight.sum(axis=0) @ np.exp(2j * np.pi * pitch[1:-1])
    cents = np.angle(resultant) / (2 * np.pi) * 100 if abs(resultant) > 0.08 * weight.sum() else 0.0
    key = np.rint(pitch - cents / 100).astype(int)
    start = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
    result = np.zeros((len(frames), 108), np.float32)
    result[:, key[start]] = np.maximum.reduceat(mag, start, axis=1)
    feature = np.sqrt(result)
    harmonic = np.maximum(feature - 0.92 * gaussian_filter1d(feature, 3.0, axis=1), 0)
    coarse = harmonic.reshape(len(harmonic), 9, 12).sum(axis=1)
    difference = np.maximum(harmonic - np.vstack([harmonic[:2], harmonic[:-2]]), 0.0)
    return unit(
        np.column_stack([unit(harmonic), 0.60 * unit(coarse), 0.51 * unit(difference)])
    ), float(cents)


def _cost(x, y, lo, width):
    result = np.empty((len(x), width), np.float32)
    if width == len(y):
        return 1.0 - x @ y.T
    indexes = np.arange(width)
    for i in range(0, len(x), 96):
        indices = lo[i : i + 96, None] + indexes[None]
        result[i : i + 96] = 1.0 - np.einsum("nk,njk->nj", x[i : i + 96], y[indices])
    return result


def path(x, y, center=None, radius=45):
    """Find a monotone alignment with slope 1/2, 1 or 2.

    Each dynamic-program row stores a band around the preceding estimate.
    The anti-diagonal traversal only touches reachable band cells.
    """
    n, m = len(x), len(y)
    if n < 2 or m < 2 or min(n, m) * 2 <= max(n, m):
        raise ValueError("Insufficient common duration")
    if center is None:
        center = np.linspace(0, m - 1, n)
        radius = max(radius, int(0.15 * m))
    center = np.asarray(center)
    if (
        len(center) != n
        or radius < 1
        or np.any(np.diff(center) < 0)
        or not np.isfinite(center).all()
        or abs(center[0]) > radius
        or abs(center[-1] - (m - 1)) > radius
    ):
        raise ValueError("Expected a complete monotone coarse path")
    w = min(m, 2 * radius + 1)
    lo = np.clip(np.rint(center).astype(int) - radius, 0, m - w)
    cost = _cost(x, y, lo, w)
    dp = np.full((n, w), np.inf, np.float32)
    steps = np.zeros((n, w), np.uint8)
    dp[0, 0] = cost[0, 0]
    starts = np.arange(n) + lo
    ends = starts + w
    diagonals = np.arange(2, n + m - 1)
    left = np.maximum(1, ends.searchsorted(diagonals, side="right"))
    right = np.minimum(starts.searchsorted(diagonals, side="right"), diagonals)
    for t, a, b in zip(diagonals, left, right, strict=True):
        if a >= b:
            continue
        i = np.arange(a, b)
        j = t - i
        k = j - lo[i]
        h = j - 1 - lo[i - 1]
        l = j - 1 - lo[i - 2]
        same = dp[i - 1, h.clip(0, w - 1)]
        skip_x = dp[i - 2, l.clip(0, w - 1)] + 0.5 * cost[i - 1, (h + 1).clip(0, w - 1)] + 0.045
        skip_y = dp[i - 1, (h - 1).clip(0, w - 1)] + 0.5 * cost[i, (k - 1).clip(0, w - 1)] + 0.045
        same[(h < 0) | (h >= w)] = np.inf
        skip_x[(i < 2) | (l < 0) | (l >= w) | (h + 1 >= w)] = np.inf
        skip_y[(j < 2) | (h < 1) | (h > w) | (k < 1)] = np.inf
        candidates = np.vstack([same, skip_x, skip_y])
        dp[i, k] = cost[i, k] + candidates.min(axis=0)
        steps[i, k] = candidates.argmin(axis=0)
    if not np.isfinite(dp[-1, -1]):
        raise ValueError("No complete path in the allowed corridor")
    i, j = n - 1, m - 1
    route = []
    while True:
        route.append((i, j))
        if i == 0 and j == 0:
            break
        v = steps[i, j - lo[i]]
        i -= 1 + int(v == 1)
        j -= 1 + int(v == 2)
    return np.array(route[::-1], int)


def reduce_frames(x, n):
    count = len(x) // n
    return unit(x[: count * n].reshape(count, n, -1).mean(1))


@dataclass(frozen=True)
class Warp:
    left: np.ndarray
    right: np.ndarray
    similarity: np.ndarray
    offset_baseline: np.ndarray
    linear_mean: float

    def __post_init__(self):
        if (
            len(self.left) < 2
            or self.left.ndim != 1
            or any(
                x.shape != self.left.shape or not np.isfinite(x).all()
                for x in (self.left, self.right, self.similarity, self.offset_baseline)
            )
            or min(self.left[0], self.right[0]) < 0
            or min(np.diff(self.left).min(), np.diff(self.right).min()) <= 0
        ):
            raise ValueError("Malformed performance path")

    def map(self, seconds):
        t = np.asarray(seconds)
        if not np.isfinite(t).all() or np.any((t < self.left[0]) | (t > self.left[-1])):
            raise ValueError("Time outside the matched recording")
        return np.interp(t, self.left, self.right)

    def inverse(self):
        return Warp(self.right, self.left, self.similarity, self.offset_baseline, self.linear_mean)

    def summary(self):
        return {
            "knots": len(self.left),
            "seconds": [float(self.left[-1]), float(self.right[-1])],
            "mean_similarity": float(self.similarity.mean()),
            "offset_mean": float(self.offset_baseline.mean()),
            "linear_mean": self.linear_mean,
            "gain": float((self.similarity - self.offset_baseline).mean()),
        }


def align(x, y):
    if (
        x.ndim != 2
        or y.ndim != 2
        or x.shape[1] != y.shape[1]
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected finite features on common channels")
    n, m = len(x), len(y)
    first = path(reduce_frames(x, 5), reduce_frames(y, 5))
    center = np.interp(np.arange(n), first[:, 0] * 5, first[:, 1] * 5)
    direct = path(x, y, center)
    a, b = direct.T
    dot = np.einsum("ij,ij->i", x[a], y[b])
    offset = np.mean(
        [np.einsum("ij,ij->i", x[a], y[(b + s * FPS) % m]) for s in (-11, -4, 4, 11)], axis=0
    )
    linear = np.einsum("ij,ij->i", x, y[np.linspace(0, m - 1, n).round().astype(int)])
    return Warp(a / FPS, b / FPS, dot, offset, float(linear.mean()))
