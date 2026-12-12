"""Read the inferred pulse as a written metre and reuse the duet engraver."""

import numpy as np
from scipy.special import expit

from experiments.duet.pulse import FPS, Reading
from experiments.duet.score import Draft, grid, hands, line, positions
from orchestra.notation import tonality

from .pulse import DEFAULT, track


def _entrance(native, events):
    # Same pickup rescue as the frozen duet scorer. An unclassified opening
    # attack can be the only indication that a partial bar is needed.
    first = events[:, 0].min()
    more = [
        (a, b, p, int(40 <= k < 52 and k != 46))
        for a, b, p, k in native
        if a + 0.24 < first and b - a > 0.17
    ]
    if more:
        events = np.vstack([more, events])
    return events[np.argsort(events[:, 0], kind="stable")]


def _pickup(t, phase, count, attacks, accent, dt):
    """Treat an isolated opening note as a held upbeat, even over a long pause."""
    first = attacks[0]
    boundary = phase or count
    if (
        1 < boundary < len(t)
        and (phase or (accent[0] < 0.35 and accent[boundary] > 0.6))
        and not np.any(abs(attacks[:, None] - t[None, 1:boundary]) < 0.25 * dt)
    ):
        t = np.r_[t[0], t[boundary:]]
        phase = 1
    # If the entrance precedes the first pulse by half a beat and the
    # stronger accent comes later, it can be a two-beat anacrusis.
    if phase == 0 and count == 4 and t[0] - first > 0.4 * dt and accent[2] > accent[0]:
        phase = 2
    if phase == 1 and t[0] - first > 0.45 * dt and not np.any(abs(attacks - t[0]) < 0.24 * dt):
        t = np.r_[first, t[1:]]
    if t[0] - first > max(0.17, 0.55 * dt):
        t = np.r_[first, t]
        phase = (phase + 1) % count
    return t, phase


def _cadences(t, count, phase, events):
    """Test a stretched bar against two regular bars at a solo pickup.

    Look for chords in the accompaniment on both outer downbeats, silence
    between them, and an accelerating solo line heading into the return.
    Keep the outside anchors fixed and place the second beat on the soloist.
    """
    piano, violin = (events[events[:, 3] == k, 0] for k in (0, 1))
    if not (len(piano) and len(violin)):
        return t
    dt = np.median(np.diff(t))
    assigned = t.copy()
    keep = np.ones(len(t), bool)
    for j in range(phase, len(t) - 2 * count, count):
        start, end = t[j], t[j + 2 * count]
        # Limit the scan to this window even for a long performance.
        left, right = np.searchsorted(piano, [start - dt, end + dt])
        local = piano[left:right]
        if (
            np.sum(abs(local - start) < 0.25 * dt) < 2
            or np.sum(abs(local - end) < 0.6 * dt) < 2
            or np.any((local > start + 0.35 * dt) & (local < end - 0.65 * dt))
        ):
            continue
        left = violin.searchsorted(start + 0.15 * dt, side="right")
        right = violin.searchsorted(end + 0.1 * dt)
        melody = violin[left:right]
        if len(melody) < 4:
            continue
        melody = melody[np.r_[True, np.diff(melody) > 0.15 * dt]]
        intervals = np.diff(melody)
        if len(intervals) < 3 or np.median(intervals[:2]) < 1.38 * np.median(intervals[-2:]):
            continue
        middle = (start + end) / 2
        anchor = melody[np.argmin(abs(melody - middle))]
        if abs(anchor - middle) <= 0.56 * dt:
            assigned[j + 1 : j + count] = np.linspace(anchor, end, count)[:-1]
            keep[j + count : j + 2 * count] = False
    return assigned[keep]


def interpret(beat, events, t, count, phase, settings=DEFAULT):
    """Separate the measured pulse from the unit printed on the page."""
    dt = np.median(np.diff(t))
    attacks = events[:, 0]
    coordinate = np.interp(attacks, t, np.arange(len(t)))
    # Circular harmonics of the attacks are unaffected by a common timing
    # offset. A strong fourth with a weak second suggests two quarters per
    # pulse. In compound time, thirds and sixths can both carry the rhythm.
    second, third, fourth, sixth = (
        abs(np.mean(np.exp(2j * np.pi * coordinate * h))) for h in (2, 3, 4, 6)
    )
    compound = (
        settings.subdivision
        and count == 4
        and (
            third > max(0.47, second + 0.12)
            or sixth > max(0.52, fourth + 0.20)
            or (
                third > 0.135
                and dt > 0.42
                and fourth < 0.45
                and second > 0.23
                and sixth > 0.61 * fourth
            )
        )
    )
    if settings.subdivision and count == 4 and (fourth > second + 0.085 or compound):
        count, phase = 2, phase % 2

    accent = expit(beat[1, np.rint(t * FPS).astype(int)])
    t, phase = _pickup(t, phase, count, attacks, accent, dt)
    meter = count, 4
    if compound:
        meter = 6, 8
    elif count == 2 and dt < 1.17:
        meter = 2, 2
        if dt < 0.75 or second < 0.32:
            # Resolve the subdivisions as four explicit quarters.
            t = np.interp(np.arange(2 * len(t) - 1) * 0.5, np.arange(len(t)), t)
            count, phase, meter = 4, phase * 2, (4, 4)
    if settings.phrase_cues:
        t = _cadences(t, count, phase, events)
    return Reading(t, meter, phase, count)


def reading(d, events, settings=DEFAULT):
    events = np.asarray(events, dtype=float)
    beat = np.asarray(d["beat"], dtype=float)
    if events.ndim != 2 or events.shape[1] != 4 or not len(events):
        raise ValueError("Expected nonempty onset, offset, pitch, player rows")
    if beat.ndim != 2 or beat.shape[0] != 2 or not np.isfinite(beat).all():
        raise ValueError("Expected two finite pulse logit curves")
    events = _entrance(d.get("base", ()), events)
    return interpret(beat, events, *track(beat, events, settings), settings), events


def arrange(d, events, *, settings=DEFAULT) -> Draft:
    """Infer a score from two acoustic logit curves, optional native attacks and duet events."""
    choice, events = reading(d, events, settings)
    beats, bars, unit = grid(choice, events)
    starts, slots, times, triplets = positions(events, beats, unit)
    groups = []
    for k in (0, 1):
        unique = {}
        for start, row in zip(starts, events, strict=True):
            if row[3] == k:
                unique.setdefault(start, {})[row[2]] = row
        groups.append([(a, list(v.values())) for a, v in sorted(unique.items())])
    treble, bass = hands(groups[0])
    staffs = [
        line(seq, slots, times, unit, i == 0) for i, seq in enumerate((groups[1], treble, bass))
    ]
    key, mode = tonality([n for staff in staffs for ch in staff for n in ch.notes])
    return Draft(choice, beats, bars, staffs, triplets, key, mode, choice.phase * unit)
