"""Generate individual players, a synthetic room and an analytic recording chain."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfilt

from experiments.cantabile import Cantabile, Line, Player, Tone
from experiments.colours import Colours
from symphony.performance import (
    PerformanceConfig,
    RenderToggles,
    RoomConfig,
    build_conductor_map,
    build_hall_ir,
    build_roster,
)
from symphony.performance.planner import plan_player_events
from symphony.performance.room import StreamingConvolver

from .model import GROUPS, RATE, Profile

SEED = 719


def group(section):
    if section in (8, 9):
        return 0
    if section in (10, 11):
        return 1
    if section in (0, 1, 2, 3, 16):
        return 2
    if section in (4, 5, 6, 17):
        return 3
    if section in (12, 13):
        return 4
    return 5


def place(dest, mono, start, x):
    """Constant-power seating and a small near-ear delay."""
    angle = (np.clip(x, -1, 1) + 1) * np.pi / 4
    for j, g in enumerate((np.cos(angle), np.sin(angle))):
        at = start + round(0.00026 * RATE * max(0.0, x if j == 0 else -x))
        lo = max(0, at)
        hi = min(len(dest), at + len(mono))
        if hi > lo:
            dest[lo:hi, j] += mono[lo - at : hi - at] * g


def solo_events(events):
    """A fixed rounded vowel on all ledger proposals. No fitted note trajectory."""
    tones = []
    for a in sorted(events, key=lambda q: q.start):
        if tones and a.start < tones[-1].end_s:
            raise ValueError("The estimated singer must be monophonic")
        v = 0.6 * a.velocity + 0.4 * 76
        tones.append(Tone(a.start, a.end, a.pitch, "o", v))
    return Line("A", tones)


def players(
    score, profile, start, end, *, solo=None, preset="solo", seed=SEED, rolls=None, desks=None
):
    """Return six stereo groups from notes overlapping [start,end), with absolute timing."""
    cfg = PerformanceConfig(
        mode="performance",
        sample_rate=RATE,
        a4_hz=profile.a4_hz,
        preset=preset,
        seed=seed,
        max_workers=1,
        desks=desks or {},
        toggles=RenderToggles(humanize_timing=False, phrase_timing=False),
    )
    rolls = rolls or {}
    s0 = round(RATE * start)
    n = round(RATE * end) - s0
    if start < 0 or n < 1:
        raise ValueError("Expected a nonempty interval")
    audio = np.zeros((len(GROUPS), n, 2), np.float32)
    rows = [(w, a) for w, a in score.rows() if a.start < end + 0.25 and a.end > start - 2]
    band = replace(score, notes=tuple(w for w, a in rows if group(a.part) != 4))
    orchestra = Colours(sample_rate=RATE, a4_hz=profile.a4_hz)
    seats = build_roster(band, cfg)
    time = build_conductor_map(band, cfg)
    for chair in band.chairs:
        for actor in seats[chair.code]:
            plan = plan_player_events(
                band, chair, actor, time, cfg, max_release_s=orchestra.backend.max_release_s
            )
            for event in plan:
                rate = rolls.get((chair.code, event.written_start, event.pitch))
                idx, y, _ = orchestra.event(event, actor, cfg, roll_hz=rate)
                place(audio[group(chair.section)], y, idx - s0, actor.stage_x)
    if solo is None:
        solo = solo_events([a for _, a in rows if group(a.part) == 4])
    if solo.tones:
        # Preserve timing, including silent lead-in. Vowels for original works
        # are explicit and belong to that work alone.
        bank = Cantabile(sample_rate=RATE, a4_hz=profile.a4_hz)
        movement = profile.ensemble.gesture
        singer = Player(
            tract_shift=-0.22,
            tilt_db_octave=-0.20,
            vibrato_depth=movement.vibrato_depth,
            vibrato_rate=movement.vibrato_rate,
        )
        y = bank.solo(solo, seconds=end, seed=seed, player=singer)
        place(audio[4], 1.9 * y, -s0, -0.055)
    return audio


def filter_row(frequency, db, kind="peak", quality=0.68):
    """Normalized biquad coefficients, expressed as one second-order section."""
    a = 10 ** (db / 40)
    w = 2 * np.pi * frequency / RATE
    c = np.cos(w)
    if kind == "peak":
        k = np.sin(w) / (2 * quality)
        b0, b1, b2 = 1 + k * a, -2 * c, 1 - k * a
        a0, a1, a2 = 1 + k / a, -2 * c, 1 - k / a
    else:
        # Reverse the low shelf around Nyquist for the high shelf.
        s = 1 if kind == "low" else -1
        c *= s
        k = np.sqrt(2 * a) * np.sin(w)
        b0 = a * ((a + 1) - (a - 1) * c + k)
        b1 = s * 2 * a * ((a - 1) - (a + 1) * c)
        b2 = a * ((a + 1) - (a - 1) * c - k)
        a0 = (a + 1) + (a - 1) * c + k
        a1 = s * (-2) * ((a - 1) + (a + 1) * c)
        a2 = (a + 1) + (a - 1) * c - k
    return np.array([b0, b1, b2, a0, a1, a2]) / a0


def signal_chain(recorder):
    return np.vstack(
        [
            butter(2, 35.0, "highpass", fs=RATE, output="sos"),
            filter_row(185, recorder.bass_db, "low"),
            filter_row(480, recorder.body_db),
            filter_row(1760, recorder.presence_db),
            filter_row(3980, recorder.air_db, "high"),
            butter(4, 10400.0, "lowpass", fs=RATE, output="sos"),
        ]
    )


def desk(y, db, tilt):
    if tilt:
        y = sosfilt(filter_row(1240, tilt, "high")[None], y, axis=0).astype(np.float32)
    return y * np.float32(10 ** ((db - tilt * 0.5) / 20.0))


@lru_cache(maxsize=12)
def hall_ir(decay):
    return build_hall_ir(
        RoomConfig(
            rt60_low_s=1.18 * decay,
            rt60_mid_s=decay,
            rt60_high_s=0.68 * decay,
            predelay_s=0.028,
            room_seed=3991,
        ),
        RATE,
    )


def space(y, hall):
    if not hall.late:
        return y
    early = y.copy()
    for seconds, g in ((0.017, 0.19), (0.031, -0.23), (0.047, 0.14), (0.061, 0.16)):
        offset = round(seconds * RATE)
        early[offset:] += np.float32(hall.late * g) * y[:-offset, ::-1]
    late = StreamingConvolver(hall_ir(hall.decay_s)).process(y)
    return early + np.float32(hall.late) * late


def post(y, r):
    x = sosfilt(signal_chain(r), y, axis=0).astype(np.float32)
    mid = x.mean(1)
    side = (x[:, 0] - x[:, 1]) * (0.5 * r.side)
    return np.stack((mid + side, mid - side), axis=1).astype(np.float32)


def perform(buses, profile):
    y = np.zeros_like(buses[0])
    for signal, gain, tilt in zip(
        buses, profile.ensemble.balance_db, profile.ensemble.tilt_db, strict=True
    ):
        if np.any(signal):
            y += desk(signal, gain, tilt)
    return post(space(y, profile.hall), profile.recorder)


def render(score, profile=None, *, seconds=None, **kwargs):
    profile = profile or Profile()
    if seconds is None:
        seconds = max(a.end for _, a in score.rows()) + 4.0
    return perform(players(score, profile, 0.0, seconds, **kwargs), profile)
