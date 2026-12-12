"""Infer sparse editorial contours from the synchronized ensemble envelope."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, pairwise
from statistics import median

import numpy as np

from orchestra.parts import PERC
from symphony.score import PPQ

from .plan import Dynamic, ExpressionConfig, ExpressionPlan, Hairpin, Support, source_digest

_PLATEAU_PULSES = 3
_MIN_WEDGE_PULSES = 4
_MAX_WEDGE_PULSES = 8
_MIN_WEDGE_QUARTERS = 2
_MIN_WEDGE_SECONDS = 0.8
_PHRASE_GAP = PPQ
_DEFAULT_CONFIG = ExpressionConfig()


@dataclass(frozen=True)
class _Pulse:
    start: int
    stop: int
    velocity: float | None
    temporal_samples: int
    sections: frozenset
    texture: frozenset
    density: float
    detached: float


@dataclass(frozen=True)
class _Lane:
    ticks: tuple[int, ...]
    phrases: tuple[int, ...]


def _pulse_grid(score):
    for i, bar in enumerate(score.bars):
        beats, denominator = bar.meter
        tick = bar.stop - bar.full if i == 0 and bar.short else bar.start
        unit = 4 * PPQ // denominator
        grouping = (1,) * beats
        if beats >= 6 and beats % 3 == 0 and denominator >= 8:
            grouping = (3,) * (beats // 3)
        elif denominator >= 8 and beats in (5, 7):
            grouping = (3, 2) if beats == 5 else (2, 2, 3)
        for width in grouping:
            stop = min(tick + width * unit, bar.stop)
            if stop > bar.start:
                yield max(tick, bar.start), stop
            tick += width * unit
            if tick >= bar.stop:
                break


def _eligible(attack, error, config):
    return (
        attack.chair.section != PERC
        and attack.confidence >= config.minimum_confidence
        and attack.affinity >= config.minimum_affinity
        and error <= config.maximum_onset_error
    )


def _union(intervals):
    begin = end = -1
    for start, stop in sorted(intervals):
        if start > end:
            if end >= 0:
                yield begin, end
            begin = start
        end = max(stop, end)
    if end >= 0:
        yield begin, end


def _collect(score, cfg, counts):
    grid = tuple(_pulse_grid(score))
    starts = [a for a, _ in grid]
    frames = [defaultdict(list) for _ in grid]
    texture = [defaultdict(int) for _ in grid]
    intervals = defaultdict(list)
    onsets = defaultdict(dict)
    attack_times = score.time([note.start for note in score.notes])
    for (note, attack), time in zip(score.rows(), attack_times, strict=True):
        chair = attack.chair
        if chair.section == PERC:
            counts["unpitched_attacks"] += 1
            continue
        intervals[chair].append((note.start, note.stop))
        if not _eligible(attack, abs(attack.start - time), cfg):
            counts["insufficient_attack_evidence"] += 1
            continue
        index = bisect_right(starts, note.start) - 1
        frames[index][round(attack.start * 25)].append(
            (attack.velocity, chair.section, note.detached)
        )
        prior = onsets[chair].get(note.start, note.stop)
        onsets[chair][note.start] = max(note.stop, prior)
        counts["eligible_attacks"] += 1
    for chair, spans in intervals.items():
        for start, stop in _union(spans):
            lo, hi = bisect_right(starts, start) - 1, bisect_left(starts, stop)
            for i in range(lo, hi):
                a, b = grid[i]
                texture[i][chair] += min(b, stop) - max(a, start)
    pulses = []
    for i, (start, stop) in enumerate(grid):
        by_frame = frames[i]
        width = stop - start
        if by_frame:
            values = [median(velocity for velocity, _, _ in items) for items in by_frame.values()]
            articulation = [
                sum(detached for _, _, detached in items) / len(items)
                for items in by_frame.values()
            ]
            value = float(median(values))
            detached = float(median(articulation))
            sections = frozenset(section for items in by_frame.values() for _, section, _ in items)
        else:
            value, detached, sections = None, 0.0, frozenset()
            counts["pulses_without_samples"] += 1
        pulses.append(
            _Pulse(
                start,
                stop,
                value,
                len(by_frame),
                sections,
                frozenset(chair for chair, ticks in texture[i].items() if 4 * ticks >= width),
                len(by_frame) * PPQ / width,
                detached,
            )
        )
    lanes = {}
    for chair, events in onsets.items():
        starts = sorted(events)
        groups = []
        end = phrase = 0
        for tick in starts:
            if tick - end > _PHRASE_GAP:
                phrase += 1
            groups.append(phrase)
            end = max(events[tick], end)
        lanes[chair] = _Lane(tuple(starts), tuple(groups))
    counts["pulses"] = len(pulses)
    counts["independent_temporal_samples"] = sum(p.temporal_samples for p in pulses)
    return pulses, lanes


def _half_members(pulses, attribute):
    counts = Counter(member for pulse in pulses for member in getattr(pulse, attribute))
    return {member for member, amount in counts.items() if 2 * amount >= len(pulses)}


def _stability(pulses, minimum_sections, config):
    """Compare the active texture and sections with attacks at both ends."""
    split = len(pulses) // 2
    first, last = pulses[:split], pulses[-split:]
    sections = _half_members(first, "sections") & _half_members(last, "sections")
    if len(sections) < minimum_sections:
        return "neighbor_support", None
    early, late = _half_members(first, "texture"), _half_members(last, "texture")
    overlap = len(early & late) / max(1, len(early | late))
    if overlap < config.minimum_texture_overlap:
        return "texture_change", None
    early_density = median(p.density for p in first)
    late_density = median(p.density for p in last)
    density_ratio = max(early_density, late_density) / min(early_density, late_density)
    if density_ratio > config.maximum_density_ratio:
        return "attack_density_change", None
    detached_shift = abs(median(p.detached for p in first) - median(p.detached for p in last))
    if detached_shift > config.maximum_detached_shift:
        return "articulation_change", None
    return "", (tuple(sorted(sections)), overlap, density_ratio, detached_shift)


def _support(kind, cells, stability, direction=None):
    sections, overlap, ratio, detached = stability
    return Support(
        kind,
        cells[0].start,
        cells[-1].stop,
        tuple(cell.start for cell in cells),
        tuple(cell.velocity for cell in cells),
        tuple(cell.temporal_samples for cell in cells),
        sections,
        overlap,
        ratio,
        detached,
        direction,
    )


def _motion(cells, config):
    values = tuple(cell.velocity for cell in cells)
    n = len(values)
    edge = 2 if n >= 6 else 1
    delta = median(values[-edge:]) - median(values[:edge])
    if abs(delta) < config.minimum_change:
        return "small_velocity_change", 0.0, delta
    sign = 1 if delta > 0 else -1
    changes = [sign * (b - a) for a, b in pairwise(values)]
    if max(changes) >= 0.65 * sum(max(0, d) for d in changes):
        return "abrupt_velocity_step", 0.0, delta
    pairs = [sign * (b - a) for a, b in combinations(values, 2)]
    concordance = sum(1 if diff > 1 else 0.5 if diff >= -1 else 0 for diff in pairs) / len(pairs)
    if concordance < 0.78 or min(changes) < -max(5, 0.32 * abs(delta)):
        return "irregular_velocity", concordance, delta
    return "", concordance, delta


def _anchors(lane, cells):
    start = bisect_left(lane.ticks, cells[0].start)
    end = bisect_left(lane.ticks, cells[-1].stop)
    if end - start < 3 or lane.phrases[start] != lane.phrases[end - 1]:
        return None
    first, last = lane.ticks[start], lane.ticks[end - 1]
    if first >= cells[0].stop or last < cells[-1].start:
        return None
    if sum(
        bisect_left(lane.ticks, cell.start) < bisect_left(lane.ticks, cell.stop) for cell in cells
    ) < max(3, (2 * len(cells) + 2) // 3):
        return None
    return first, last


def _wedge_candidates(score, pulses, lanes, needed, cfg, counts):
    times = score.time([p.start for p in pulses] + [pulses[-1].stop])
    candidates = []
    for lo, pulse in enumerate(pulses):
        for width in range(_MIN_WEDGE_PULSES, min(_MAX_WEDGE_PULSES, len(pulses) - lo) + 1):
            hi = lo + width
            cells = pulses[lo:hi]
            counts["wedge_windows_considered"] += 1
            if any(cell.velocity is None for cell in cells):
                counts["wedge_missing_samples"] += 1
                continue
            if (
                cells[-1].stop - pulse.start < _MIN_WEDGE_QUARTERS * PPQ
                or times[hi] - times[lo] < _MIN_WEDGE_SECONDS
            ):
                counts["wedge_short_span"] += 1
                continue
            cause, direction, delta = _motion(cells, cfg)
            if cause:
                counts[f"wedge_{cause}"] += 1
                continue
            cause, state = _stability(cells, needed, cfg)
            if cause:
                counts[f"wedge_{cause}"] += 1
                continue
            kind = "crescendo" if delta > 0 else "diminuendo"
            accepted = {
                chair: interval
                for chair, lane in lanes.items()
                if chair.section in state[0] and (interval := _anchors(lane, cells)) is not None
            }
            if len({chair.section for chair in accepted}) < needed:
                counts["wedge_player_phrase_gap"] += 1
                continue
            strength = abs(delta) * direction + 1.5 * len(cells)
            candidates.append(
                (-strength, lo, hi, _support(kind, cells, state, direction), accepted)
            )
    return candidates


def _wedges(score, pulses, lanes, needed, cfg, counts, supports):
    candidates = _wedge_candidates(score, pulses, lanes, needed, cfg, counts)
    spans = set()
    marks = []
    for _, lo, hi, contour, accepted in sorted(candidates, key=lambda x: x[:3]):
        window = set(range(lo, hi))
        if window & spans:
            counts["wedge_overlapping_window"] += 1
            continue
        spans.update(window)
        ref = len(supports)
        supports.append(contour)
        marks.extend(
            Hairpin(chair.code, a, b, contour.kind, ref) for chair, (a, b) in accepted.items()
        )
        counts["accepted_wedge_contours"] += 1
    return marks, spans


def _level_label(value, quiet, loud):
    relative = (value - quiet) / (loud - quiet)
    if relative < 0.24:
        return "p"
    if relative < 0.5:
        return "mp"
    return "mf" if relative < 0.76 else "f"


def _levels(pulses, lanes, needed, cfg, counts, supports, used):
    available = [p.velocity for p in pulses if p.velocity is not None]
    if len(available) < 6:
        counts["level_insufficient_score_profile"] += 1
        return []
    quiet, loud = np.percentile(available, [10, 90])
    if loud - quiet < cfg.minimum_change:
        counts["level_insufficient_score_contrast"] += 1
        return []
    marks = []
    prior = level = leading = None
    for lo in range(len(pulses) - _PLATEAU_PULSES + 1):
        cells = pulses[lo : lo + _PLATEAU_PULSES]
        counts["level_windows_considered"] += 1
        if any(lo + i in used for i in range(_PLATEAU_PULSES)):
            counts["level_within_hairpin"] += 1
            continue
        values = [cell.velocity for cell in cells]
        if None in values:
            counts["level_missing_samples"] += 1
            continue
        if max(values) - min(values) > cfg.plateau_range:
            counts["level_unstable_velocity"] += 1
            continue
        value = median(values)
        label = _level_label(value, quiet, loud)
        if prior is not None and (
            abs(value - prior) < cfg.minimum_change or label == level or lo - leading < 4
        ):
            counts["level_no_sustained_change"] += 1
            continue
        cause, state = _stability(cells, needed, cfg)
        if cause:
            counts[f"level_{cause}"] += 1
            continue
        accepted = {}
        accepted_sections = set()
        for chair, lane in lanes.items():
            if chair.section not in state[0]:
                continue
            first = bisect_left(lane.ticks, cells[0].start)
            second = bisect_left(lane.ticks, cells[0].stop)
            end = bisect_left(lane.ticks, cells[-1].stop)
            if first < second < end and lane.phrases[first] == lane.phrases[end - 1]:
                accepted[chair.code] = lane.ticks[first]
                accepted_sections.add(chair.section)
        if len(accepted_sections) < needed:
            counts["level_player_phrase_gap"] += 1
            continue
        ref = len(supports)
        supports.append(_support("level", cells, state))
        marks.extend(Dynamic(code, tick, label, ref) for code, tick in accepted.items())
        counts["accepted_plateaus"] += 1
        prior, level, leading = value, label, lo
    return marks


def infer_expression(score, config=_DEFAULT_CONFIG):
    """Suggest score-bound dynamics and hairpins with measured support."""
    counts = Counter()
    pulses, lanes = _collect(score, config, counts)
    roster = {chair.section for chair in score.chairs if chair.section != PERC}
    needed = min(config.minimum_sections, len(roster))
    supports = []
    hairpins, occupied = _wedges(score, pulses, lanes, needed, config, counts, supports)
    dynamics = _levels(pulses, lanes, needed, config, counts, supports, occupied)
    return ExpressionPlan(
        source_digest(score),
        config,
        tuple(supports),
        tuple(sorted(dynamics)),
        tuple(sorted(hairpins)),
        tuple(sorted(counts.items())),
    )
