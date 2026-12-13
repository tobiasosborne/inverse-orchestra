"""Shape glottal excitation, vowel motion, intonation and breathing across note boundaries."""

from dataclasses import dataclass

import numpy as np

from .voice import VOWELS, hz

CONTROL = 200
EYE = np.eye(len(VOWELS))


def ease(x):
    z = np.clip(x, 0.0, 1.0)
    return z * z * (3 - 2 * z)


def drift(rng, t, interval):
    nodes = np.arange(0, t[-1] + 2 * interval, interval)
    return np.interp(t, nodes, rng.standard_normal(len(nodes)))


@dataclass
class Phrase:
    start_s: float
    duration: float
    time_s: np.ndarray
    f0_hz: np.ndarray
    velocity: np.ndarray
    vowels: np.ndarray
    gain: np.ndarray
    breaths: tuple[tuple[float, float], ...]


def groups(tones, rng, *, detached=False, chorus=False):
    """Plan joins and staggered inhalations, retaining the score clock."""
    if not tones:
        return
    t = np.array([n.start_s for n in tones], float)
    width = np.array([n.end_s - n.start_s for n in tones])
    shift = np.zeros(len(t))
    if chorus:
        local = np.minimum(width, np.r_[width[0], width[:-1]])
        shift = (rng.normal(0, 0.012, len(t)) + rng.normal(0, 0.009)).clip(-0.036, 0.036)
        shift = np.clip(shift, -0.23 * local, 0.23 * local)
    start = np.maximum(t + shift, 0)
    end = t + width + shift
    first = 0
    limit = rng.uniform(5.4, 8.7)
    need_air = bool(tones[0].breath or start[0] > 0.25)
    for i in range(1, len(t)):
        gap = tones[i].start_s - tones[i - 1].end_s
        take_air = bool(tones[i].breath or (chorus and start[i] - start[first] >= limit))
        joined = (
            not detached
            and not take_air
            and tones[i].legato is not False
            and gap <= (0.24 if tones[i].legato else 0.060001)
        )
        if joined:
            continue
        breath = take_air or gap > 0.32
        if take_air:
            end[i - 1] = min(end[i - 1], max(start[i - 1] + 0.035, start[i] - 0.21))
        tail = min(0.125, max(0.008, start[i] - end[i - 1] + 0.012))
        left = min(end[i - 1], max(start[i] - 0.012, start[i - 1] + 0.01))
        yield tones[first:i], start[first:i], left, tail, need_air
        first = i
        need_air = breath
        limit = rng.uniform(5.4, 8.7)
    yield tones[first:], start[first:], end[-1], 0.13, need_air


def shape(model, role, group, player, rng, a4_hz, *, chorus=False, still=False):
    tones, starts, release, tail, inhale = group
    onset = starts[0]
    duration = release - onset + tail
    t = np.arange(int(np.ceil(duration * CONTROL)) + 1) / CONTROL
    centers = starts - onset
    stops = np.r_[centers[1:], max(release - onset, centers[-1] + 0.001)]
    index = np.maximum(np.searchsorted(centers, t, side="right") - 1, 0)
    widths = stops - centers
    u = np.clip((t - centers[index]) / widths[index], 0, 1)
    pitch = np.array([n.pitch for n in tones], float)[index]
    first = np.array([n.velocity for n in tones])[index]
    last = np.array([n.final for n in tones])[index]
    v = first + (last - first) * ease(u)
    initial = np.array([VOWELS.index(n.vowel) for n in tones])[index]
    final = np.array([VOWELS.index(n.end_vowel or n.vowel) for n in tones])[index]
    blend = ease((u - 0.17) / 0.7)[:, None]
    weights = EYE[initial] * (1 - blend) + EYE[final] * blend
    loudness = np.ones_like(t)
    movement = 0.0 if still else player.motion_scale
    for i in range(1, len(tones)):
        old, new = tones[i - 1], tones[i]
        change = new.pitch - old.pitch
        length = min(
            (0.060 + 0.011 * min(abs(change), 11)) * player.glide_scale,
            0.82 * min(widths[i - 1], widths[i]),
        )
        length = max(length, 0.004)
        dt = t - centers[i]
        use = (dt >= -0.55 * length) & (dt <= 0.45 * length)
        pitch[use] = old.pitch + change * ease(dt[use] / length + 0.55)
        # A small overshoot settles after a leap. Anticipate the vowel a little earlier.
        late = np.maximum(0, dt - 0.35 * length)
        pitch += movement * np.tanh(change / 3) * 0.10 * (late / 0.035) * np.exp(1 - late / 0.035)
        span = max(0.005, min(0.13, 0.74 * min(widths[i - 1], widths[i])))
        near = (dt >= -0.63 * span) & (dt < 0.37 * span)
        z = ease(dt[near] / span + 0.63)
        weights[near] = (1 - z[:, None]) * EYE[VOWELS.index(old.end_vowel or old.vowel)] + z[
            :, None
        ] * EYE[VOWELS.index(new.vowel)]
        v[near] = old.final + (new.velocity - old.final) * z
        valley = 0.52 if abs(change) < 0.35 else 0.15 + 0.08 * np.tanh(abs(change) / 6)
        loudness *= 1 - valley * np.exp(-0.5 * ((dt + 0.008) / max(0.009, span * 0.21)) ** 2)

    rate, depth, delay = model.vibrato(role, pitch, v).T
    rate *= player.vibrato_rate * (1 + 0.025 * drift(rng, t, 0.18))
    phase = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.cumsum(rate) / CONTROL
    life = np.maximum(0.12, release - onset)
    depth *= ease((t - delay * 0.5) / 0.275) * min(1, life / 0.53) * player.vibrato_depth
    # Carry phase across joins. The phrase begins slightly under pitch.
    bend = depth * (1 + 0.072 * drift(rng, t, 0.24)) * np.sin(phase)
    settle = -16 * np.exp(-t / 0.053) - 9 * ease((t - life + 0.085) / 0.16)
    cents = player.detune_cents + movement * (
        bend + settle + 3.4 * drift(rng, t, 0.16) + 1.2 * drift(rng, t, 0.018)
    )
    f0 = hz(pitch + cents / 100, a4_hz)
    attack = min(0.067 * player.attack_scale, 0.45 * widths[0])
    gain = ease(t / max(0.003, attack)) * ease((duration - t) / tail)
    gain *= loudness * (1 + 0.07 * np.sin(np.pi * np.minimum(1, t / life)))
    gain *= 10 ** (
        (0.205 * (v - 78) + movement * (0.34 * drift(rng, t, 0.09) + 0.30 * np.sin(phase + 0.33)))
        / 20
    )
    breaths = []
    if inhale:
        breaths.append((-0.245, -0.022))
    if chorus:
        # A single long held tone cannot supply a convenient note boundary.
        gap = rng.uniform(6.5, 9.5)
        while gap < life - 0.35:
            gain *= 1 - ease((t - gap + 0.15) / 0.085) * ease((gap + 0.15 - t) / 0.085)
            breaths.append((gap - 0.12, gap + 0.04))
            gap += rng.uniform(6.5, 9.5)
    return Phrase(float(onset), duration, t, f0, v, weights, 0.054 * gain, tuple(breaths))
