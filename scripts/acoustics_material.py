"""Create an original calibration score and independent evaluation recordings."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from experiments.acoustics import ChairTone, Profile, dry, mix
from experiments.acoustics.controls import rotate_phase
from experiments.acoustics.music import PLAYERS, answers, calls, crossing_light
from symphony.performance import RoomConfig, build_roster, render_window, score_digest

from .acoustics_common import CASES, ROOT, SONGS, config, dump, finish, freeze, stats, wav


def perturbation(alternate=False):
    """Known perturbations relative to the original library and player roster."""
    decay = 1.03 if alternate else 2.56
    room = RoomConfig(
        rt60_low_s=2.05 * decay / 1.75,
        rt60_mid_s=decay,
        rt60_high_s=1.15 * decay / 1.75,
        wet=0.15 if alternate else 0.53,
        early_level=0.11 if alternate else 0.43,
        seating="european" if alternate else "american",
        hall_width=1.23 if alternate else 0.74,
    )
    gain = (-4.1, 3.3, -2.8, 4.7, -3.4, 2.3)
    color = (5.0, -4.0, 4.0, -5.0, -3.0, 3.0)
    factor = -0.80 if alternate else 1.0
    controls = tuple(
        ChairTone(chair.code, g * factor, t * factor)
        for chair, g, t in zip(PLAYERS, gain, color, strict=True)
    )
    return Profile(room, 1.8 if alternate else -2.3, -2.2 if alternate else 2.6, controls)


def independent(score, source, seconds):
    """A changed performance and hall with a true synthesis-layer timbre change."""
    cfg = replace(
        config(),
        seed=9347,
        a4_hz=442.3,
        master_gain=0.85 * 10 ** (source.level_db / 20),
        room=replace(source.room, room_seed=734, rt60_high_s=1.31),
    )
    by_code = {x.chair: x for x in source.chairs}
    overrides = {}
    for key, players in build_roster(score, cfg).items():
        tone = by_code.get(key, ChairTone(key))
        for p in players:
            overrides[p.player_id] = {
                "tilt_db_per_octave": p.tilt_db_per_octave + (source.color_db + tone.color_db) / 4,
                "gain_db": p.gain_db + tone.gain_db,
            }
    cfg = replace(cfg, player_overrides=overrides)
    return render_window(score, 0.0, seconds, cfg).mix


def build(job):
    index, folder = job
    t = time.monotonic()
    name = SONGS[index]
    score = (calls, answers, crossing_light)[index]()
    path = folder / "scores" / (name + ".json")
    path.parent.mkdir(exist_ok=True, parents=True)
    score.save(path)
    take = dry(score, config())
    first, second = perturbation(), perturbation(True)
    for case in CASES:
        if case == "A":
            y = mix(take, first)
        elif case == "B":
            y = mix(take, second)
        elif case == "phase":
            y = mix(rotate_phase(take, 2451 + index), first)
        else:
            y = independent(score, first, take.samples / take.sample_rate)
        wav(folder / case / (name + ".wav"), y, take.sample_rate)
    return {
        "sha256": score_digest(score),
        "events": len(score.notes),
        "chairs": len(score.chairs),
        "players": len(take.stems),
        "frames": take.samples,
        "elapsed_s": time.monotonic() - t,
        **stats(),
    }


def main(dest):
    expected = ["sources.json", *[f"scores/{k}.json" for k in SONGS]]
    expected.extend(f"{case}/{song}.wav" for case in CASES for song in SONGS)
    run = freeze(
        dest,
        [],
        expected,
        scripts=["material"],
        settings={"scores": list(SONGS), "cases": list(CASES), "synthesis": config().to_dict()},
    )
    folder = dest / "files"
    with ProcessPoolExecutor(3) as pool:
        data = dict(
            zip(SONGS, pool.map(build, [(j, folder) for j in range(len(SONGS))]), strict=True)
        )
    dump(
        folder / "sources.json",
        {"scores": data, "A": perturbation().as_dict(), "B": perturbation(True).as_dict()},
    )
    finish(dest, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / "material")
    main(parser.parse_args().dest)
