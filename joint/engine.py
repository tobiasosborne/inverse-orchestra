"""Preserve exact score hypotheses and the synthesis decisions for auditing."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from orchestra.grade import rendered
from orchestra.notation import arrange
from orchestra.parts import PARTS
from orchestra.pulse import Grid

from .audio import replay, save
from .observations import OUT, load, material
from .score import PathState, build
from .search import infer


def describe(state, i, j):
    if j < 0:
        return "rest"
    a, b, k, p = map(int, state.rows[j, :4])
    return f"{PARTS[k].name} {p} @{a}+{b - a}"


def audit(state, folder):
    with open(folder / "decisions.csv", "w") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "site",
                "seconds",
                "observed_pitch",
                "before_waveform",
                "selected",
                "selected_mass",
                "runner_up",
                "runner_up_mass",
                "off_mass",
                "sampled_presence",
                "local_audio_delta",
                "local_energy_delta",
                "accepted",
            ]
        )
        for i, j in enumerate(state.chosen):
            lo, hi = state.bounds[i : i + 2]
            ids = np.arange(lo, hi)
            q = [(-1, state.off[i])] + [(k, state.probs[k]) for k in ids if state.probs[k] > 0]
            runner = max(((prob, k) for k, prob in q if k != j), default=(0.0, -1))
            prob = state.off[i] if j < 0 else state.probs[j]
            presence = np.mean(state.draws[:, i] >= 0) if len(state.draws) else ""
            wr.writerow(
                [
                    i,
                    round(state.sites[i].time, 4),
                    state.sites[i].pitch,
                    describe(state, i, state.before[i]),
                    describe(state, i, j),
                    round(float(prob), 6),
                    describe(state, i, runner[1]),
                    round(float(runner[0]), 6),
                    round(float(state.off[i]), 6),
                    presence,
                    *state.changes[i].tolist(),
                ]
            )


def store_state(s, d, folder):
    np.savez_compressed(
        folder / "posterior.npz",
        bounds=s.bounds,
        rows=s.rows,
        chosen=s.chosen,
        amplitudes=s.gain,
        probabilities=s.probs,
        off=s.off,
        samples=s.draws,
        before=s.before,
        trace=s.trace,
        changes=s.changes,
        times=s.grid.times,
        bars=s.grid.bars,
        tuplets=sorted(s.grid.tuplets),
        denominator=s.grid.unit,
        roll=[r.roll for r in s.sites],
        env=d["env"],
    )
    audit(s, folder)


def read_score(folder):
    from types import SimpleNamespace

    data = dict(np.load(folder / "posterior.npz"))
    g = Grid(data["times"], data["bars"], set(data["tuplets"]), int(data["denominator"]))
    s = PathState(
        g,
        [SimpleNamespace(roll=bool(a)) for a in data["roll"]],
        data["rows"],
        data["bounds"],
        data["chosen"],
        data["amplitudes"],
        data["probabilities"],
        data["off"],
        data["trace"],
        data["samples"],
        0,
        None,
        None,
        None,
        None,
        data["before"],
        data["changes"],
    )
    return s.score(data)[0]


def process(job):
    wav, path, dest, keep, beam, passes = job
    start = time.monotonic()
    d = load(path)
    s, d, log, initial = infer(d, wav, beam=beam, passes=passes)
    sc, perf = s.score(d)
    folder = Path(dest)
    folder.mkdir(exist_ok=True, parents=True)
    stats = s.stats
    if not np.all(np.isfinite(s.rendered)):
        raise ValueError("Invalid synthesized signal")
    if np.max(abs(np.add.reduceat(s.probs, s.bounds[:-1]) + s.off - 1)) > 1.0e-4:
        raise ValueError("Unnormalized uncertainty")
    inactive = s.chosen < 0
    before = s.before.copy()
    ia = np.flatnonzero((s.chosen >= 0) & (before >= 0))
    changes = s.rows[s.chosen[ia], :4] != s.rows[before[ia], :4]
    delta = s.energy()[-1] - s.energy()[-2] + log["audio_weight"] * (stats[3] - stats[0])
    if delta > 0.01 or abs(s.changes[:, 1].sum() - delta) > max(0.02, abs(delta) * 0.001):
        raise ValueError(f"Inconsistent joint score cost {delta} {s.changes[:, 1].sum()}")
    before_score = replace(s, chosen=s.before).score(d)[0]
    # The test reference is not read here. Save the exact renderable decisions
    # at each stage for a later independent evaluation.
    # Compare against a normalized quarter-pulse reading as a separate
    # diagnostic. It has exactly the same notes, timing and audio.
    quarter = rendered(sc)
    quarter[:, 5] = np.floor(quarter[:, 5] / 100) * 100 + 4
    np.savez_compressed(
        folder / "predictions.npz",
        quarter=quarter,
        baseline=rendered(arrange(d["base"], d["baseline_grid"], d["env"])),
        proposal=rendered(initial.score(d)[0]),
        pre_pcm=rendered(before_score),
        final=rendered(sc),
        performed=perf[:, :4],
    )
    log.update(
        sha256=str(d["sha256"]),
        seconds=float(d["seconds"]),
        written_notes=len(perf),
        bars=len(sc.grid.bars) - 1,
        changed_at_waveform={
            "added": int(sum((before < 0) & ~inactive)),
            "removed": int(sum((before >= 0) & inactive)),
            "start": int(sum(changes[:, 0])),
            "end": int(sum(changes[:, 1])),
            "section": int(sum(changes[:, 2])),
            "pitch": int(sum(changes[:, 3])),
            "symbolic": int(sum(s.before != s.chosen)),
        },
        pcm_before=stats[:3].tolist(),
        pcm_after=stats[3:6].tolist(),
        trials=int(stats[6]),
        accepted=int(stats[7]),
        joint_delta=float(delta),
        global_gain=float(stats[9]),
        objective_steps=s.energy().tolist(),
    )
    if keep:
        store_state(s, d, folder)
        log["playback_gain"] = save(s, d, folder / "performance.npz")
        out, _ = replay(folder / "performance.npz")
        log["replay_max_difference"] = float(np.max(abs(out - s.rendered)))
        if log["replay_max_difference"] > 1.0e-6:
            raise ValueError("Replay mismatch")
    log["runtime"] = time.monotonic() - start
    (folder / "search.json").write_text(json.dumps(log, indent=2, default=lambda v: v.item()))
    print(
        path.stem,
        round(log["runtime"], 2),
        log["selected"],
        len(perf),
        log["changed_at_waveform"],
        round(delta, 3),
        flush=True,
    )


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test", "mahler"])
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--beam", type=int, default=2)
    parser.add_argument("--passes", type=int, default=1)
    args = parser.parse_args()
    build()
    jobs = []
    for w, p in material(args.split):
        out = args.dest / args.split / p.stem
        jobs.append((w, p, out, args.split == "mahler", args.beam, args.passes))
    if args.split == "mahler":
        jobs.sort(key=lambda t: -t[0].stat().st_size)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(process, jobs))


if __name__ == "__main__":
    main()
