"""Stress the repairer on a long rubato performance without any recording."""

import json
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np

from experiments.conductor import Clock
from experiments.time_repair import repair
from scripts.metre_rank_scale import ensemble


def main():
    data, attacks = ensemble(30)
    indices = np.arange(3600)
    dt = 0.5 + 0.04 * np.sin(indices / 17) + 0.02 * np.cos(indices / 49)
    times = np.r_[0, np.cumsum(dt)]
    q = np.arange(3601, dtype=float)
    correct = Clock(times, q, q[::4], ((4, 4),) * 900)
    wrong = q.copy()
    for a, b, r in (
        (200, 380, 1.5),
        (500, 740, 2 / 3),
        (1040, 1160, 2.0),
        (1900, 2220, 0.5),
        (2750, 2798, 1.5),
        (3300, 3384, 2 / 3),
    ):
        wrong += (r - 1) * np.clip(q - a, 0, b - a)
    bars = np.arange(int(np.ceil(wrong[-1] / 4)) + 1) * 4.0
    if wrong[-1] < bars[-1]:
        times = np.r_[times, times[-1] + 0.5 * (bars[-1] - wrong[-1])]
        wrong = np.r_[wrong, bars[-1]]
    fault = Clock(times, wrong, bars, ((4, 4),) * (len(bars) - 1))
    for label, base in [("clean", correct), ("disturbed", fault)]:
        start = perf_counter()
        revised, report = repair(base, attacks, data)
        elapsed = perf_counter() - start
        err = abs(revised.position(correct.times) - correct.quarters)
        print(
            json.dumps(
                {
                    "case": label,
                    "attacks": len(attacks),
                    "within": float(np.mean(err < 0.125)),
                    "changed": report["changed"],
                    "max_error": float(err.max()),
                    "wall_seconds": elapsed,
                    "peak_mib_linux": getrusage(RUSAGE_SELF).ru_maxrss / 1024,
                }
            )
        )


if __name__ == "__main__":
    main()
