"""Reconstruct written time from the attacks and releases of a wind chorale.

A collective breath interrupts the performance clock. Fit the notes within
each phrase first, then decide how much *written* time to put at each join.
No waveform identifier or evidence from a different performance is needed.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import find_peaks

from .chorale import key_signature
from .evidence import Event
from .notation import Chord, Score
from .pulse import FPS, Grid, Q


@dataclass
class Phrase:
    start: int
    end: int
    ticks: np.ndarray
    accent: np.ndarray
    sounding: float
    elapsed: float

    @property
    def length(self):
        length, remainder = divmod(int(self.ticks[-1]), Q)
        return length + remainder / Q if remainder else length


def _pulse(beat, seed):
    """The median inter-attack interval can be an eighth, or a half."""
    peaks = find_peaks(beat[0], height=0, distance=round(FPS * 0.28))[0]
    periods = np.diff(peaks) / FPS
    matches = []
    for factor in (0.5, 1, 2):
        period = seed * factor
        if not 0.32 <= period <= 1.18:
            continue
        near = periods[abs(periods / period - 1) < 0.24]
        if len(near) >= 3:
            matches.append((len(near), factor, float(np.median(near))))
    if not matches:
        return seed
    support, factor, observed = max(matches)
    if factor != 1 and support < len(periods) / 2:
        return seed
    return (observed + factor * seed) / 2


def _cluster(score, pulse, edits):
    """Reunite complementary desks split by the acoustic attack window."""
    groups = {}
    for part, ch, n in score.rows():
        groups.setdefault(ch.a, {})[part] = n
    result = []
    origin = {}
    for old, notes in sorted(groups.items()):
        if result:
            prev = result[-1]
            dt = _time(notes) - _time(prev)
            if (
                0 <= dt < 0.32 * pulse
                and len(prev | notes) == len(score.parts)
                and prev.keys().isdisjoint(notes)
                and min(n.end for n in prev.values()) > _time(notes) + 0.2 * pulse
            ):
                edits.append({"rule": "staggered entry", "time": _time(notes), "lag": dt})
                prev.update(notes)
            else:
                result.append(notes)
        else:
            result.append(notes)
        origin[old] = len(result) - 1
    return result, origin


def _time(notes):
    return float(np.median([n.start for n in notes.values()]))


def _phrases(groups, times, beat, pulse):
    last = {}
    spans = []
    start = 0
    intervals = np.diff(times) / pulse
    brief = intervals[intervals < 2.4]
    # Avoid introducing isolated eighths in a passage with no subdivisions.
    has_eighths = np.count_nonzero(brief < 0.69) >= 2
    for j, notes in enumerate(groups):
        last.update(notes)
        release = float(np.median([n.end for n in last.values()]))
        hold = (release - times[j]) / pulse
        final = j + 1 == len(times)
        elapsed = hold if final else float(intervals[j])
        if not final and (elapsed < 2.45 or elapsed - hold < 0.45):
            continue
        unit = 2 if has_eighths else 1
        steps = np.rint(unit * intervals[start:j]).clip(min=1).astype(int)
        ticks = np.r_[0, steps.cumsum()] * (Q // unit)
        quarters = np.arange(0, ticks[-1] + 1, Q)
        seconds = np.interp(quarters, ticks, times[start : j + 1])
        frames = np.rint(seconds * FPS).astype(int)[:, None] + np.arange(-4, 5)
        accent = beat[1, frames.clip(0, beat.shape[1] - 1)].max(axis=1).astype(float)
        spans.append(Phrase(start, j, ticks, accent, float(hold), elapsed))
        start = j + 1
    return spans


def _phrase_vote(spans):
    """Test a shared meter and entry phase without weighting long verses more.

    A sustained fermata can confuse pulse tracking. A phrase with four
    repeated false downbeats should not drown out four short responses.
    Prefer balanced two-, four- or eight-bar phrases, all else being equal.
    Require positive support and a clear margin over the next reading.
    """
    if len(spans) < 3:
        return None
    alternatives = []
    for meter in (3, 4):
        for phase in (0, 1):
            values = []
            durations = []
            for span in spans:
                gap = meter - (span.length - phase) % meter - phase
                if gap <= 0 or len(span.accent) <= phase:
                    break
                values.append(float(np.clip(span.accent[phase::meter], -4, 4).mean()))
                count = (span.length + gap) // meter
                if count >= 2 and not count & (count - 1):
                    values[-1] += 1.0
                values[-1] -= 0.4 * min(abs(gap - span.sounding), 2)
                durations.append(gap)
            if len(values) == len(spans):
                alternatives.append((float(np.mean(values)), meter, phase, durations))
    alternatives.sort(reverse=True)
    if (
        len(alternatives) < 2
        or alternatives[0][0] < 1
        or alternatives[0][0] - alternatives[1][0] < 1
    ):
        return None
    _, meter, phase, durations = alternatives[0]
    return [(meter, phase)] * len(spans), durations[:-1]


def _metre(spans):
    """Viterbi over the phase and metre at phrase entries.

    State includes the number of beats before the first full bar. A phrase
    beginning on the last beat needs one beat of room in the preceding bar.
    """
    states = [(m, p) for m in (4, 3, 2) for p in range(m)]
    paths = {}
    for i, span in enumerate(spans):
        current = {}
        for m, p in states:
            if p > span.length:
                continue
            phase = (span.length - p) % m
            # Bound the influence of a single badly calibrated logit.
            signal = np.clip(span.accent, -5, 5)
            local = float(np.sum(signal[p::m]))
            local -= 0.72 * (m == 2) * len(signal[p::m])
            local += 1.2 * (phase == 0) - 4.0 * (p > 1)
            if not i:
                current[m, p] = (local, [(m, p)], [])
                continue
            prev = spans[i - 1]
            for (last, pickup), (score, route, holds) in paths.items():
                if p and last != m:
                    continue
                gap = last - (prev.length - pickup) % last - p
                if gap <= 0:
                    continue
                cost = 6 * (last != m) + 1.8 * (p != pickup)
                # Most of the time prior to the next attack is sustained,
                # with slack for a breath. Prefer even pairs of bars when
                # phase and performance both permit a balanced phrase.
                cost += 2.2 * (gap > prev.sounding + 0.85)
                cost += 1.5 * abs(gap - min(prev.sounding, prev.elapsed * 0.6))
                cost += 2.5 * ((prev.length + gap) % (2 * last) != 0)
                total = score + local - cost
                if total > current.get((m, p), (-np.inf,))[0]:
                    current[m, p] = total, [*route, (m, p)], [*holds, gap]
        paths = current
    _, route, holds = max(paths.values(), key=lambda path: path[0])
    consensus = _phrase_vote(spans)
    if consensus is not None:
        route, holds = consensus
    m, p = route[-1]
    remaining = m - (spans[-1].length - p) % m
    pickup = route[0][1]
    terminal = spans[-1].sounding >= 2.5
    if terminal:
        ending = remaining - pickup if remaining > pickup else remaining
    else:
        ending = max(0.5, round(2 * spans[-1].sounding) / 2)
    return route, [*holds, ending], bool(terminal)


def _repetitions(parts, audit, d, pulse, times, ticks, edits, entries=()):
    """Check suspect attacks against strict repetitions *in the same take*.

    Leave out the line under consideration. A matching context must span
    several chords and at least two other parts. A missing note needs its own
    acoustic peak. Shared detections with an implausible leap are exceptional.
    """
    if len(parts) < 3:
        return
    step = Q // 2
    length = max(c.b for line in parts.values() for c in line) // step
    keys = list(parts)
    pitch = np.zeros((len(keys), length), int)
    attack = np.zeros_like(pitch, bool)
    for v, line in enumerate(parts.values()):
        for c in line:
            pitch[v, c.a // step : c.b // step] = c.notes[0].pitch
            attack[v, c.a // step] = True
    proposals = []
    for v, line in enumerate(parts.values()):
        other = np.arange(len(keys)) != v
        for j in range(1, len(line) - 1):
            c = line[j]
            n = c.notes[0]
            a, b = c.a // step, c.b // step
            source = audit[id(n)]["source"]
            shared = source in ("shared peak", "weak peak")
            # A single peak in a passing voice is sometimes "borrowed" by
            # a second desk whose true note has just tailed off. Prefer the
            # sustain to two leaps through that same, very short, peak.
            if source == "shared peak" and b - a == 1:
                out = abs(n.pitch - pitch[v, b])
                into = abs(n.pitch - pitch[v, a - 1])
                if min(into, out) >= 5 and max(into, out) > 12:
                    proposals.append((line, c, "sustain", None, None))
                    continue
            if not shared and b - a <= 1:
                continue
            lo, hi = max(0, a - 6), min(length, b + 6)
            # Repeats often have different continuations. Do not penalize
            # a matching cadence for the beginning of the next phrase.
            boundary = next((tick // step for tick in entries if tick >= c.b), length)
            if boundary - lo >= 9:
                hi = min(hi, boundary)
            if hi - lo < 9:
                continue
            possible = np.flatnonzero((pitch[other] == pitch[other, a, None]).sum(axis=0) >= 1)
            best = None
            for alt in possible:
                dx = int(alt) - a
                if (
                    a + dx < 1
                    or b + dx >= length
                    or lo + dx < 0
                    or hi + dx > length
                    or abs(dx) <= hi - lo
                ):
                    continue
                context = slice(lo, hi)
                test = slice(lo + dx, hi + dx)
                agreement = pitch[other, context] == pitch[other, test]
                repeated = attack[other, context] == attack[other, test]
                if agreement.mean() < 0.88 or repeated.mean() < 0.85:
                    continue
                if pitch[v, a - 1] != pitch[v, a + dx - 1] or pitch[v, b] != pitch[v, b + dx]:
                    continue
                candidate = (float(agreement.mean() + repeated.mean()), dx)
                if best is None or candidate > best:
                    best = candidate
            if best is None:
                continue
            _, dx = best
            model = pitch[v, a + dx : b + dx]
            strikes = np.flatnonzero(attack[v, a + dx : b + dx])
            if not len(strikes) and shared and (model == pitch[v, a - 1]).all():
                proposals.append((line, c, "sustain", dx, None))
            elif len(strikes) == 1 and strikes[0] and model[-1] == n.pitch:
                target = int(a + strikes[0]) * step
                sec = np.interp(target, ticks, times)
                if abs(n.start - sec) < 0.38 * pulse:
                    proposals.append((line, c, "late beat", dx, target))
            elif (
                len(strikes) == 1
                and strikes[0] == 0
                and n.pitch != model[0]
                and source == "shared peak"
                and n.end > line[j + 1].notes[0].start + 0.2 * pulse
            ):
                proposals.append((line, c, "split unison", dx, int(model[0])))
            elif len(strikes) == 1 and strikes[0] == 0 and n.pitch != model[0] and "meta" in d:
                # The voice-leading penalty can choose a smaller leap over
                # a better acoustic peak. Require support from the parallel
                # phrase and both independent stages of the note detector.
                meta = d["meta"]
                matching = np.flatnonzero(
                    (abs(meta[:, 0] - n.start) < 0.12 * pulse)
                    & (abs(meta[:, 1] - n.end) < 0.25 * pulse)
                    & (meta[:, 2] == model[0])
                    & (meta[:, 4] > n.affinity)
                    & (d["repair"] > n.confidence)
                )
                if len(matching) and model[0] not in pitch[other, a]:
                    row = int(max(matching, key=lambda r: meta[r, 4]))
                    proposals.append((line, c, "repeat alternative", dx, (c.a, row)))
            if not len(strikes) or strikes[-1] == 0:
                continue
            target = int(a + strikes[-1]) * step
            sec = np.interp(target, ticks, times)
            if n.end > sec + 0.32 * pulse or model[-1] == n.pitch or abs(n.pitch - model[-1]) > 5:
                continue
            meta = d["meta"]
            matching = np.flatnonzero(
                (np.abs(meta[:, 0] - sec) < 0.18 * pulse)
                & (meta[:, 2] == model[-1])
                & (meta[:, 1] > sec + 0.25 * pulse)
            )
            if len(matching):
                row = int(max(matching, key=lambda r: meta[r, 4]))
                proposals.append((line, c, "repeat peak", dx, (target, row)))
    for line, c, rule, dx, value in proposals:
        n = c.notes[0]
        record = audit[id(n)]
        edits.append(
            {
                "rule": rule,
                "part": record["part"],
                "tick": c.a,
                "parallel_tick": c.a + dx * step if dx else None,
                "row": record["row"],
                "original_pitch": n.pitch,
            }
        )
        j = line.index(c)
        if rule == "sustain":
            line[j - 1].b = c.b
            line.remove(c)
            del audit[id(n)]
        elif rule == "late beat":
            edits[-1]["revised_tick"] = value
            line[j - 1].b = c.a = value
            record["tick"] = value
        elif rule == "split unison":
            edits[-1]["revised_pitch"] = value
            new = replace(n, pitch=value)
            del audit[id(n)]
            audit[id(new)] = dict(record, source=rule, pitch=value)
            c.notes = (new,)
        else:
            target, row = value
            onset, end, p = d["meta"][row, :3]
            new = Event(
                float(onset),
                float(end),
                int(p),
                n.part,
                float(d["repair"][row]),
                float(d["meta"][row, 4]),
            )
            audit[id(new)] = dict(
                record,
                source=rule,
                pitch=new.pitch,
                tick=target,
                row=row,
                onset=new.start,
                release=new.end,
            )
            if rule == "repeat alternative":
                edits[-1].update(revised_row=row, revised_pitch=new.pitch)
                del audit[id(n)]
                c.notes = (new,)
                continue
            edits[-1].update(added_row=row, added_tick=target, added_pitch=new.pitch)
            line.insert(j + 1, Chord(target, c.b, (new,)))
            c.b = target


def _compound(bars, meters, review, pulse):
    """Combine rapid, aligned groups of three around phrase boundaries.

    A pair of groups gives two dotted-half beats. Use a third group at a
    cadence when pairing across the breath would obscure a new downbeat.
    Require evidence of the longer periodicity in more than one phrase.
    """
    if pulse > 0.53 or len(review) < 3 or any(m != [3, 4] for m in meters):
        return bars, meters
    downbeats = [p["onset_tick"] + p["entry_pickup"] * Q for p in review]
    widths = np.diff([*downbeats, bars[-1]]) // (3 * Q)
    if np.any(widths < 2) or np.count_nonzero(widths % 2 == 0) < 2:
        return bars, meters
    group = [0]
    signatures = []
    if downbeats[0]:
        group.append(downbeats[0])
        signatures.append([9 if widths[0] == 3 else 6, 4])
    for width in widths:
        while width:
            n = 3 if width == 3 else 2
            signatures.append([3 * n, 4])
            group.append(group[-1] + 3 * n * Q)
            width -= n
    return group, signatures


def _rests(parts, spans, review, edits):
    """Write a collective break when it fits the unexpanded metric grid.

    A late re-entry after a stretched fermata alone is poor evidence of a
    rest. Where the next attack arrives in tempo, look for a common release
    at least half a beat before it, rounded to the closest whole beat.
    """
    for span, phrase in zip(spans[:-1], review):
        written = phrase["written_pulses"]
        note = max(1, round(span.sounding))
        if abs(span.elapsed - written) > 0.28 or note >= written:
            continue
        if span.elapsed - span.sounding < 0.6:
            continue
        a = phrase["cadence_tick"]
        end = a + int(written * Q)
        if not all(any(c.a <= a and c.b == end for c in line) for line in parts.values()):
            continue
        for line in parts.values():
            next(c for c in line if c.b == end).b = a + note * Q
        phrase["rest_ticks"] = int((written - note) * Q)
        edits.append(
            {"rule": "collective rest", "tick": a + note * Q, "duration": int((written - note) * Q)}
        )


def interpret(score, info, d):
    """Return a fresh score and matching evidence, preserving desk and event IDs."""
    edits = []
    pulse = _pulse(d["beat"], info["pulse_seconds"])
    groups, origin = _cluster(score, pulse, edits)
    times = np.array([_time(g) for g in groups])
    spans = _phrases(groups, times, d["beat"], pulse)
    route, holds, terminal = _metre(spans)
    pickup = route[0][1]
    ticks = []
    bars = [0]
    meters = []
    fermatas = []
    review = []
    start = 0
    for i, (span, (m, p), hold) in enumerate(zip(spans, route, holds)):
        ticks.extend((span.ticks + start).tolist())
        if i < len(spans) - 1 or terminal:
            fermatas.append(ticks[-1])
        if not i and p:
            meters.append([m, 4])
            bars.append(p * Q)
        start = ticks[-1] + int(hold * Q)
        while bars[-1] < start:
            bars.append(bars[-1] + m * Q)
            meters.append([m, 4])
        review.append(
            {
                "onset_tick": ticks[span.start],
                "onset_seconds": float(times[span.start]),
                "cadence_seconds": float(times[span.end]),
                "cadence_tick": ticks[-1],
                "elapsed_pulses": span.elapsed,
                "sounding_pulses": span.sounding,
                "written_pulses": hold,
                "meter": [m, 4],
                "entry_pickup": p,
                "downbeat_logits": span.accent.tolist(),
            }
        )
    stop = start
    bars, meters = _compound(bars, meters, review, pulse)
    for phrase in review:
        phrase["pulse_group"] = phrase.pop("meter")
        phrase["meter"] = meters[np.searchsorted(bars, phrase["onset_tick"], side="right") - 1]
    grid_time = np.interp(
        np.arange(0, bars[-1] + 1, Q),
        [*ticks, stop, bars[-1] + Q],
        [
            *times,
            times[-1] + spans[-1].sounding * pulse,
            times[-1] + (spans[-1].sounding + (bars[-1] - stop) / Q + 1) * pulse,
        ],
    )
    grid = Grid(grid_time, np.asarray(bars), set())
    parts = {k: [] for k in score.parts}
    labels = dict(zip(info["parts"], parts))
    audit = {}
    for record in info["attacks"]:
        index = origin[record["tick"]]
        n = groups[index][labels[record["part"]]]
        audit[id(n)] = dict(record, tick=ticks[index])
    for t, group in zip(ticks, groups):
        for part, n in group.items():
            line = parts[part]
            if line:
                line[-1].b = t
            line.append(Chord(t, stop, (n,)))
    _repetitions(
        parts, audit, d, pulse, times, ticks, edits, [phrase["onset_tick"] for phrase in review]
    )
    _rests(parts, spans, review, edits)
    records = sorted(
        audit.values(), key=lambda row: (row["tick"], info["parts"].index(row["part"]))
    )
    # Include recovered attacks in both the audit and the tonal histogram.
    sounding = {}
    chords = []
    timeline = {}
    for row in records:
        timeline.setdefault(row["tick"], {})[row["part"]] = row["pitch"]
    ticks = list(timeline)
    for group in timeline.values():
        sounding.update(group)
        chords.append([sounding[name] for name in labels])
    weights = np.diff([*ticks, stop])
    for phrase in review:
        if "rest_ticks" in phrase:
            weights[ticks.index(phrase["cadence_tick"])] -= phrase["rest_ticks"]
    key, mode = key_signature(np.array(chords), weights)
    out = dict(info)
    out.update(
        meter=meters[0][0],
        meters=meters,
        pickup=pickup,
        pickup_ticks=pickup * Q,
        fifths=key,
        mode=mode,
        fermata=terminal,
        fermatas=fermatas,
        terminal_beats=spans[-1].sounding,
        pulse_seconds=pulse,
        slices=len(ticks),
        attacks=records,
        interpretation={
            "phrases": review,
            "edits": edits,
            "onsets_ticks": ticks,
            "bars": bars,
            "terminal_rest_ticks": bars[-1] - stop,
        },
    )
    return Score(grid, parts, key, mode, score.dynamics.copy()), out
