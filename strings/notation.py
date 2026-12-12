"""Contextual accidentals, conservative dynamics and phrasing on a string score."""

import numpy as np

from edition.notation import Edition
from orchestra.engrave import LETTERS, NATURAL
from orchestra.pulse import Q


class StringEdition(Edition):
    def __init__(self, score, info, work):
        super().__init__(score, info, work)
        self.names = {}
        for line in score.parts.values():
            for i, ch in enumerate(line):
                p = ch.notes[0].pitch
                below = [n.pitch for _, c, n in score.rows() if c.a <= ch.a < c.b and n.pitch < p]
                direction = 0
                if i + 1 < len(line) and line[i + 1].a == ch.b:
                    direction = line[i + 1].notes[0].pitch - p
                previous = line[i - 1].notes[0].pitch if i and line[i - 1].b == ch.a else None
                if previous == p and id(line[i - 1]) in self.names:
                    self.names[id(ch)] = self.names[id(line[i - 1])]
                    continue
                if score.key != 0:
                    continue
                if p % 12 in NATURAL:
                    self.names[id(ch)] = (LETTERS[NATURAL.index(p % 12)], 0, p // 12 - 1)
                    continue
                # Resolve a leading tone upwards, a flattened passing note
                # downwards. Prefer thirds, sixths and sevenths above a pedal.
                options = []
                for l, n in enumerate(NATURAL):
                    a = (p - n + 6) % 12 - 6
                    if abs(a) != 1:
                        continue
                    gain = 0.0
                    if direction == a:
                        gain += 2.2
                    if direction == -a:
                        gain -= 1.4
                    if previous is not None and (p - previous) == a:
                        # Keep a stepwise figure legible, and preserve
                        # repeated chromatic neighbors across a barline.
                        gain += 0.25 if abs(direction) == 1 else -1.0
                    if direction == 2 * a:
                        gain -= 0.35
                    if below:
                        interval = (p - min(below)) % 12
                        if interval in (3, 8, 10) and a < 0:
                            gain += 1.2
                        if interval in (4, 6, 11) and a > 0:
                            gain += 0.6
                    if a < 0:
                        gain += 0.08
                    options.append((gain, LETTERS[l], a, (p - a) // 12 - 1))
                if options:
                    self.names[id(ch)] = max(options)[1:]
        if self.size >= 5:
            self.breaks = self.plan_strings(False)
            self.part_breaks = self.plan_strings(True)

    def plan_strings(self, solo):
        old = self.weights
        # Slower excerpts frequently contain sustained notes in the upper
        # voices and fast subdivisions in just one part.
        self.weights = np.array(old) * (1.32 if solo else 1.48)
        result = self.plan(solo)
        self.weights = old
        return result

    def pitch(self, ch, tr):
        if id(ch) in self.names and not tr.shift:
            return self.names[id(ch)]
        return super().pitch(ch, tr)


def expression(score, info, env):
    """Make editorial markings from ensemble level and coordinated attacks.

    Relative level can indicate a crescendo but has no absolute dynamic
    scale. Paired, strongly attacked stepwise figures suggest portato.
    """
    from itertools import pairwise

    db = 20 * np.log10(env + 1e-7)
    bars = list(map(int, score.grid.bars))
    levels = []
    for a, b in pairwise(bars):
        left, right = [round(score.grid.time(t) * 50) for t in (a, b)]
        levels.append(
            float(np.median(db[left:right]))
            if left < len(db) and right > left
            else float(np.median(db))
        )
    ceiling = max(levels)
    # Detect a rise over an entire bar and reserve the strong marking
    # for the local peak. Require a clear level reset before starting again.
    crests = []
    for j in range(1, len(levels)):
        top = max(levels[j - 1 : min(len(levels), j + 2)])
        if (
            levels[j] == top
            and levels[j] >= ceiling - 4
            and levels[j] - min(levels[max(0, j - 2) : j]) > 5
        ):
            crests.append(j)
    marks = {}
    wedges = {}
    dots = {}
    slurs = {}
    for k, line in score.parts.items():
        dynamics = {}
        hair = {}
        staccato = []
        curves = []
        if not line:
            continue
        current = None
        for i, (a, b) in enumerate(pairwise(bars)):
            present = [c for c in line if a <= c.a < b]
            crossing = any(c.a < a < c.b for c in line)
            if not present and not crossing:
                continue
            first = a if crossing else present[0].a
            # A lone release on a downbeat can still belong to the
            # preceding swell. Mark the re-entry after the rest.
            if (
                present
                and (current is None or (current == "f" and levels[i] < ceiling - 5))
                and (current is None or len(present) > 1 or present[0].b >= b)
            ):
                dynamics[str(present[0].a)] = "p" if levels[i] <= ceiling - 2.5 else "mf"
                current = dynamics[str(present[0].a)]
            if i in crests and current != "f":
                dynamics[str(first)] = "f"
                current = "f"
                before = bars[i - 1]
                if any(c.a <= before < c.b for c in line) and first - before >= Q:
                    hair[str(before)] = "crescendo"
                    hair[str(first)] = "stop"
        # Detached subdivisions must have their own onset evidence and
        # supporting parallel movement on a different desk.
        peers = [{c.a: c for c in vv} for l, vv in score.parts.items() if k != l]
        for other in peers:
            for i in range(len(line) - 2):
                run = line[i : i + 3]
                if not all(
                    c.a in other
                    and c.b == other[c.a].b
                    and c.b - c.a == Q / 2
                    and c.notes[0].affinity >= 0.6
                    for c in run
                ):
                    continue
                if any(c.b != n.a for c, n in pairwise(run)):
                    continue
                lead = [c.notes[0].pitch for c in run]
                echo = [other[c.a].notes[0].pitch for c in run]
                distances = np.abs(np.subtract(lead, echo))
                if min(distances) < 3 or max(distances) > 10:
                    continue
                motion = np.diff(lead)
                if (
                    max(abs(motion)) <= 2
                    and max(abs(np.diff(echo))) <= 2
                    and min(motion * np.diff(echo)) > 0
                ):
                    staccato.extend(c.a for c in run)
        # Phrase marks are suggestions. Limit a single bow to one metric
        # unit for rapid motion and a bar for slower sustained gestures.
        for a, b in pairwise(bars):
            sounding = [c for c in line if c.b > a and c.a < b]
            segments = []
            for c in sounding:
                t = max(c.a, a)
                start = not segments
                if not start:
                    prev = segments[-1][-1]
                    jump = abs(c.notes[0].pitch - prev.notes[0].pitch)
                    short = any(q.b - q.a < Q / 2 for q in sounding) or any(
                        q.a in staccato for q in sounding
                    )
                    split = short and t % Q == 0 and len(segments[-1]) >= 2
                    detached_change = (prev.a in staccato) != (c.a in staccato)
                    start = (
                        prev.b < t
                        or jump == 0
                        or jump > 7
                        or split
                        or len(segments[-1]) >= 4
                        or detached_change
                    )
                if start:
                    segments.append([])
                segments[-1].append(c)
            for run in segments:
                if len(run) < 2:
                    continue
                if len(run) == 2 and max(c.b - c.a for c in run) > 2 * Q:
                    continue
                opening = max(run[0].a, a)
                finish = run[-1].a
                index = sounding.index(run[0])
                if (
                    index
                    and sounding[index - 1].notes[0].pitch == run[0].notes[0].pitch
                    and len(run) > 2
                ):
                    opening = run[1].a
                if opening < finish:
                    curves.append([opening, finish])
        marks[str(k)] = dynamics
        wedges[str(k)] = hair
        dots[str(k)] = sorted(set(staccato))
        slurs[str(k)] = curves
    info.update(
        expression=marks, hairpins=wedges, articulation=dots, slurs=slurs, bar_levels_db=levels
    )
