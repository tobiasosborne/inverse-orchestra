"""Structural evidence of meter from repeated accents, releases and harmonic change."""

import numpy as np

from .clock import attacks


def structure(d, options):
    seq = d["meta"][attacks(d)]
    a, b, p = seq[:, :3].T.astype(float)
    frames = round(float(d["seconds"]) * 50) + 1
    t = np.arange(frames) * 0.02
    # Chromatic pitch-class energy, available even without a key estimate.
    playing = (a <= t[:, None] + 0.025) & (b > t[:, None] + 0.025)
    chroma = playing @ np.eye(12)[p.astype(int) % 12]
    chroma /= np.maximum(1, np.linalg.norm(chroma, axis=1, keepdims=True))
    cache = {}

    def accent(path, steps):
        if steps not in cache:
            quarter = path.position(a)
            extent = path.position(b) - quarter
            spacing = 1 / path.ppq
            pulse = quarter / spacing
            end = path.position(b) / spacing
            table = {}
            for n in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
                # n ticks each pulse, contrast beats with weak subdivisions.
                v = pulse * n
                table[n] = np.mean(np.cos(2 * np.pi * v))
            cache[steps] = (pulse, end, extent, table)
        return cache[steps]

    result = []
    for path in options:
        count = len(path.times) - 1
        x, y, _, harmonic = accent(path, count)
        scale = path.ppq
        size = path.bar * scale
        q = x / scale
        z = y / scale
        length = path.length
        period = (path.times[-1] - path.times[0]) / length
        # A long step between attacks makes short notes less likely.
        local = np.diff(np.sort(q))
        gaps = local[local * period > 0.068]
        gap_stats = np.quantile(gaps, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(gaps) else np.ones(5)
        strength = seq[:, 4].astype(float)
        bass = (p <= np.quantile(p, 0.25)).astype(float)
        rows = [
            np.log(period),
            1 / period,
            length,
            abs(np.log2(period / 0.55)),
            path.bars % 2,
            path.bars % 4,
            path.bars % 8 == 0,
            path.bars == 4,
            *gap_stats,
            len(gaps) / length,
            len(a) * period / length,
            np.quantile(z - q, 0.95),
            len(a) / np.maximum(len(gaps), 1),
        ]
        for unit in (path.bar, 1.0, 0.5, 0.25):
            phase = 2 * np.pi * q / unit
            cosine = np.cos(phase)
            rows.extend(
                [
                    np.mean(cosine),
                    np.mean(np.sin(phase)),
                    np.mean(cosine * bass),
                    np.mean(cosine * strength),
                    np.mean(np.cos(2 * np.pi * z / unit)),
                    np.mean(np.abs((q / unit) - np.round(q / unit))),
                ]
            )
        # Do attacks, pitch changes and silences repeat after a written bar?
        down = path.time(np.arange(0, length, 0.25))
        ix = np.rint(down * 50).astype(int).clip(0, frames - 1)
        slots = np.bincount(
            np.minimum(np.rint(q * 4).astype(int), len(down) - 1), minlength=len(down)
        )
        hist = chroma[ix]
        changed = 1 - np.sum(hist * np.roll(hist, 1, axis=0), axis=1)
        k = round(path.bar * 4)
        weight = np.arange(len(down)) % k == 0
        rows.extend(
            [
                changed[weight].mean(),
                changed[~weight].mean(),
                np.mean(slots[weight]),
                np.mean(slots[weight] == 0),
                np.mean(slots[~weight] == 0),
            ]
        )
        for lag in (k, k * 2, 4, 2):
            if lag >= len(slots):
                rows.extend([0, 0, 0])
            else:
                rows.extend(
                    [
                        np.mean(abs(slots[lag:] - slots[:-lag])),
                        np.mean((slots[lag:] == 0) == (slots[:-lag] == 0)),
                        np.mean(np.sum(hist[lag:] * hist[:-lag], axis=1)),
                    ]
                )
        for frac in (0.5, 1, 2):
            v = x * frac / size
            peak = np.exp(-0.5 * ((v - v.round()) * size / 0.095 / frac) ** 2)
            rows.extend([np.mean(peak), np.sum(peak * bass) / path.bars])
        rows.extend(harmonic.values())
        result.append(rows)
    return np.array(result)
