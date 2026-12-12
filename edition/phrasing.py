"""Conservative wind-part conventions for releases and modal key signatures."""

import itertools
from collections import Counter

import numpy as np

from orchestra.pulse import Q


def prepare(score, info):
    """Apply the same editorial policy to all players in one performance.

    Start with a private score from interpret(). Never move an attack here.
    """
    review = info["interpretation"]
    phrases = review["phrases"]
    edits = review["edits"]
    # Preserve the actual note/silence proportions even if the whole phrase
    # ending slows down. Require space for a sustained note and a separate
    # quarter rest. Leave short suspended cadences to the players.
    for p in phrases[:-1]:
        beats = p["written_pulses"]
        if beats < 3 or p.get("rest_ticks"):
            continue
        period = p["elapsed_pulses"]
        silence = period - p["sounding_pulses"]
        if silence < 0.6 or beats * silence / period < 0.6:
            continue
        ticks = int(beats * Q)
        written = max(2, round(beats * p["sounding_pulses"] / period)) * Q
        if written < ticks:
            _release(score, p, ticks - written, "proportional breath", edits)
    # A final held note has no next onset. A recurring cadence that always
    # gives way to a full beat of silence supplies a stronger rhythmic cue.
    final = phrases[-1]
    matches = [
        p
        for p in phrases[:-1]
        if p["written_pulses"] == final["written_pulses"]
        and p["pulse_group"] == final["pulse_group"]
    ]
    if (
        len(matches) >= 2
        and all(p.get("rest_ticks") == Q for p in matches)
        and not review["terminal_rest_ticks"]
        and final["sounding_pulses"] < 1.5 * final["written_pulses"]
    ):
        _release(score, final, Q, "recurring final release", edits)
        review["terminal_rest_ticks"] = final.get("rest_ticks", 0)
    # Line up a notated rest with the measured release in the tempo map.
    for p in phrases:
        if p.get("rest_ticks"):
            t = p["cadence_tick"] + int(p["written_pulses"] * Q) - p["rest_ticks"]
            if t % Q == 0:
                times = score.grid.times
                idx = t // Q
                start = p["cadence_tick"] // Q
                release = p["cadence_seconds"] + info["pulse_seconds"] * p["sounding_pulses"]
                if start < idx < len(times) - 1 and times[start] < release < times[idx + 1]:
                    times[start : idx + 1] = np.linspace(times[start], release, idx - start + 1)
    # Mark only substantial lengthening. A straightforward release into a
    # rest needs no additional hold symbol.
    for p in phrases[:-1]:
        if p.get("rest_ticks") and abs(p["elapsed_pulses"] - p["written_pulses"]) < 0.35:
            a = p["cadence_tick"]
            if a in info["fermatas"]:
                info["fermatas"].remove(a)
                edits.append({"rule": "in-tempo breath", "tick": a})
    # Minor sound with a pervasive natural sixth and flat seventh. Prefer
    # the Dorian signature when it removes repeated cancellations.
    if score.mode == "minor" and score.key < 6:
        tonic = (score.key * 7 + 9) % 12
        dist = Counter((n.pitch - tonic) % 12 for _, _, n in score.rows())
        if dist[9] >= 4 and dist[9] > 4 * dist[8] and dist[10] >= dist[11] and dist[3] > dist[4]:
            edits.append({"rule": "Dorian signature", "previous_fifths": score.key})
            score.key += 1
            score.mode = "dorian"
            info["fifths"] = score.key
            info["mode"] = score.mode
    return score, info


def _release(score, p, rest, rule, edits):
    a = p["cadence_tick"]
    end = a + int(p["written_pulses"] * Q)
    last = [
        next((c for c in line if c.a <= a and c.b == end), None) for line in score.parts.values()
    ]
    if all(last):
        for ch in last:
            ch.b = end - rest
        p["rest_ticks"] = rest
        edits.append({"rule": rule, "tick": end - rest, "duration": rest})


def cadence_bars(score, info):
    """Offer a cadence-led barring for fast compound time.

    Identify neighbouring repeated sections by rhythm, pitch and release.
    End each section on a strong cadence. When at least three cadences
    recur at a common spacing, use that spacing as the local bar length.
    Elsewhere keep two large beats to the bar where possible.
    """
    review = info["interpretation"]
    phrases = review["phrases"]
    if info["pickup_ticks"] or not all(tuple(m) in ((6, 4), (9, 4)) for m in info["meters"]):
        return
    unit = 3 * Q
    end = int(score.grid.bars[-1])
    cadences = [p["cadence_tick"] for p in phrases]
    if len(cadences) < 3 or any(t % unit for t in [*cadences, end]):
        return
    # Compare complete statements, not isolated equal chords or chords on
    # a shared cadence. A repeated section must start at a phrase entrance.
    edges = [p["onset_tick"] for p in phrases if p["onset_tick"] % unit == 0] + [end]
    events = list(score.rows())

    def content(a, b):
        return {(k, c.a - a, c.b - c.a, n.pitch) for k, c, n in events if a <= c.a < b}

    sections = {0, end}
    for lo in edges:
        for mid in edges:
            hi = 2 * mid - lo
            if mid - lo < 4 * unit or hi not in edges:
                continue
            u, v = content(lo, mid), content(mid, hi)
            if u and len(u & v) / max(len(u), len(v)) >= 0.90:
                sections.update([lo, mid, hi])
    bars = [0]

    def fill(stop):
        while bars[-1] < stop:
            bars.append(min(stop, bars[-1] + 2 * unit))

    sections = sorted(sections)
    for start, stop in itertools.pairwise(sections):
        anchors = [t for t in cadences if start <= t < stop]
        if not anchors or stop - anchors[-1] != unit:
            fill(stop)
            continue
        for a, b, c in zip(anchors, anchors[1:], anchors[2:]):
            if b - a == c - b and b - a in (2 * unit, 3 * unit):
                if bars[-1] <= a:
                    fill(a)
                if bars[-1] == a:
                    bars.append(b)
                if bars[-1] == b:
                    bars.append(c)
        fill(anchors[-1])
        fill(stop)
    if bars == list(score.grid.bars):
        return
    review["phrase_barring"] = {"bars": list(map(int, score.grid.bars)), "meters": info["meters"]}
    review["edits"].append({"rule": "cadential downbeats", "section_ticks": sections})
    review["bars"] = bars
    score.grid.bars = np.array(bars, dtype=int)
    info["meters"] = [[(b - a) // Q, 4] for a, b in itertools.pairwise(bars)]
    info["meter"] = info["meters"][0][0]
    for p in phrases:
        p["meter"] = info["meters"][np.searchsorted(bars, p["onset_tick"], side="right") - 1]
