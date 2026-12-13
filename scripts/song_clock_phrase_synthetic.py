"""Simulate returning phrases with varying tempo, articulation and occasional holds."""

import itertools

import numpy as np
from scipy.special import logit

from experiments.conductor import Clock
from scripts.song_clock_synthetic import Case, synth

RETURNS = (
    "return",
    "return_hold",
    "return_noise",
    "variation",
    "secondary",
    "shuffled",
    "return_reset",
    "restated",
    "augmentation",
)


def performance(name, seed):
    if name not in RETURNS:
        return synth(name, seed)
    rng = np.random.default_rng(seed)
    prevailing = 3 + seed % 2
    count = [prevailing] * 5
    count[2] = prevailing - 1 if seed % 3 == 0 else prevailing
    base = np.array(count)
    # Three occurrences of one five-bar phrase separated by different music.
    sequence = [0, 1, 0, 2, 0]
    if name == "shuffled":
        sequence = [0, 1, 2, 3, 4]
    meters = np.tile(base, len(sequence))
    if name == "variation":
        meters[13] += 1
    # In augmentation the middle five bars each become two real bars.
    # This preserves the contour and relative durations in a longer span.
    ratio = np.ones(len(meters), int)
    if name == "augmentation":
        ratio[10:15] = 2
    edges = np.r_[0, np.cumsum(meters * ratio)]
    written = np.repeat(meters, ratio)
    boundaries = np.r_[0, np.cumsum(written)]
    total = edges[-1]
    units = np.arange(total + 1)
    period = rng.uniform(0.72, 1.14) * np.exp(0.075 * np.sin(units[:-1] / 4))
    period *= rng.uniform(0.84, 1.16, len(sequence)).repeat(np.diff(edges[::5]))
    if name == "return_reset":
        period[edges[10] : edges[15]] *= 0.62
    release = edges[14]
    if name in ("return_hold", "restated"):
        period[release - 1] *= rng.uniform(1.7, 2.2)
    times = np.r_[0, np.cumsum(period)] + 1.0
    clock = Clock(
        times, units.astype(float), boundaries.astype(float), tuple((int(m), 4) for m in written)
    )
    events = []
    sung = []
    for j, (a, b) in enumerate(itertools.pairwise(edges)):
        section, index = divmod(j, 5)
        score = np.random.default_rng([seed, sequence[section], index])
        harmony = int(score.integers(0, 12)) + 40
        shift = (0, 0, 5, -2, 0)[section]

        def add(
            offset, pitch, length, voice=False, vel=70, *, a=a, b=b, section=section, shift=shift
        ):
            q = a + offset
            t, u = clock.time([q, min(q + length, b)])
            delay = rng.normal(0.03 if voice else 0, 0.025)
            start = t + delay
            stop = max(start + 0.06, t + rng.uniform(0.80, 0.99) * (u - t) + delay)
            if voice:
                sung.append((q, start))
            if rng.random() < (0.15 if name == "return_noise" and section == 2 else 0.04):
                return
            events.append((start, stop, pitch + shift, float(voice), vel, rng.uniform(0.62, 0.95)))

        changed = name == "restated" and section == 2
        bass = harmony if not changed else int(rng.integers(38, 51))
        for key in (0, 7, 12, 16):
            add(0, bass + key, b - a, vel=82)
        level = score.integers(-2, 3)
        pos = 0.0
        while pos < meters[j]:
            length = min(meters[j] - pos, float(score.choice([0.5, 1.0, 1.5], p=[0.3, 0.55, 0.15])))
            add(pos * ratio[j], harmony + 17 + int(level), length * ratio[j], True, 77)
            level += score.choice([-4, -2, 2, 3])
            pos += length
        for offset in range(1, b - a):
            if name == "secondary" and offset * 2 == b - a:
                for key in (5, 9, 14):
                    add(offset, harmony + key, 1.0, vel=88)
            else:
                add(offset, bass + int(score.choice([2, 4, 7, 11, 14, 16])), 1.0)
    events = np.array(sorted(events))
    size = round((times[-1] + 1) * 50)
    env = np.zeros(size)
    for start, stop, *_ in events:
        env[round(start * 50) : round(stop * 50)] += 1
    env = np.sqrt(env) + rng.uniform(0, 0.05, len(env))
    pulses = np.full((2, size), 0.025)
    for j, t in enumerate(times[:-1]):
        gap = edges[10] <= j < edges[15]
        loud = not gap or name not in ("return_hold", "return_noise", "return_reset", "restated")
        if loud or rng.random() > 0.60:
            i = round((t + rng.normal(0, 0.028)) * 50)
            pulses[0, i] = rng.uniform(0.5, 0.93)
            if j in boundaries:
                pulses[1, i] = rng.uniform(0.65, 0.97)
        if name == "secondary" and j not in edges and j - 2 in edges:
            pulses[1, round(t * 50)] = 0.9
    return Case(clock, {"env": env, "beat": logit(pulses)}, events, np.array(sung))
