"""Generate a deterministic large orchestral score for publication profiling."""

import argparse
from itertools import cycle
from pathlib import Path

from symphony.score import PPQ, Attack, Bar, Chair, Score, Written

_ROSTER = (
    (16, 1),
    (0, 2),
    (1, 2),
    (2, 2),
    (3, 2),
    (4, 4),
    (5, 2),
    (6, 2),
    (17, 1),
    (7, 1),
    (18, 1),
    (8, 2),
    (9, 1),
    (10, 1),
    (11, 1),
)
_KEYS = (0, 2, -2, 3, 0, -3, 1, -1, 4, 0)
_DIA = (0, 2, 4, 5, 7, 9, 11)


def build_fixture(count=30_000):
    """Make a workload with exactly count written attacks and no external inputs."""
    if count < 1:
        raise ValueError("The fixture needs at least one attack")
    chairs = [Chair(section, desk) for section, desks in _ROSTER for desk in range(1, desks + 1)]
    bars = [Bar(0, 12, 4, 4)]
    clock = [(0, 0.19), (12, 0.43)]
    attacks = []
    written = []
    meters = cycle(((4, 4), (3, 4), (6, 8), (5, 8)))
    measure = 0
    while len(attacks) < count:
        if measure % 24 == 0:
            meter = next(meters)
        numerator, denominator = meter
        start, time = clock[-1]
        unit = 4 * PPQ // denominator
        stop = start + unit * numerator
        key = _KEYS[(measure // 19) % len(_KEYS)]
        mode = "minor" if measure // 19 % 5 == 3 else "major"
        bars.append(Bar(start, stop, numerator, denominator, key, mode))
        sec_per_tick = (0.50 + 0.04 * (measure % 13) / 12) / PPQ
        center = start + (stop - start) // 2
        center_time = time + (center - start) * sec_per_tick
        final_time = center_time + (stop - center) * 1.015 * sec_per_tick
        clock.extend(((center, center_time), (stop, final_time)))
        for chair_no, chair in enumerate(chairs):
            if (measure + chair_no) % 17 < 3 or (measure // 12 + chair_no) % 11 == 0:
                continue
            instrument = chair.part
            base = min(
                instrument.high - 22,
                max(instrument.low + 5, (instrument.low + instrument.high) // 2 - 12),
            )
            for beat in range(numerator):
                turn = (chair_no + measure + beat) % 10
                if turn == 0:
                    spans = ((0, 2 * unit // 3), (2 * unit // 3, unit))
                elif turn == 1:
                    spans = ((0, unit // 3), (unit // 3, 2 * unit // 3), (2 * unit // 3, unit))
                elif turn < 4:
                    spans = ((0, unit),)
                elif turn < 8:
                    spans = ((0, unit // 2), (unit // 2, unit))
                else:
                    spans = ((unit // 4, 3 * unit // 4),)
                for j, (a, b) in enumerate(spans):
                    low_tone = base + _DIA[(measure * 3 + chair_no + beat + j) % 7]
                    pitches = (low_tone, low_tone + 7) if turn == 5 and not j else (low_tone,)
                    if chair.section == 18:
                        pitches = ((36, 38, 42, 49)[(measure + beat + j) % 4],)
                    for pitch in pitches:
                        if len(attacks) == count:
                            break
                        x, y = start + beat * unit + a, start + beat * unit + b
                        t = time + (x - start) * sec_per_tick
                        end = time + (y - start) * sec_per_tick - 0.018
                        attacks.append(Attack(t, end, pitch, chair, 58 + turn, 0.96, 0.95))
                        written.append(Written(len(attacks) - 1, x, y, 1, turn == 9))
                if beat == 0 and turn == 5 and chair.section != 18 and len(attacks) < count:
                    pitch = base + 19
                    attacks.append(
                        Attack(
                            time, time + sec_per_tick * unit - 0.02, pitch, chair, 65, 0.94, 0.93
                        )
                    )
                    written.append(Written(len(attacks) - 1, start, start + unit, 2))
        measure += 1
    return Score(tuple(bars), tuple(clock), tuple(attacks), tuple(written))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("--attacks", type=int, default=30_000)
    args = parser.parse_args(argv)
    score = build_fixture(args.attacks)
    score.save(args.score)
    print(f"{len(score.notes)} attacks, {len(score.chairs)} players, {len(score.bars)} measures")


if __name__ == "__main__":
    main()
