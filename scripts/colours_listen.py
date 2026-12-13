"""An original chamber miniature and level-matched blind pairs for the six new colours."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.colours import Colours, blocks
from experiments.provenance import file_sha256
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.performance import PerformanceConfig, RoomConfig, build_roster
from symphony.score import Attack, Bar, Chair, Score, Written

TITLE = "Aubade in D minor"
SEATS = {
    "Timpani": Chair(7),
    "Harp": Chair(14),
    "Harp bass": Chair(15),
    "Piccolo": Chair(16),
    "Snare": Chair(18, 1),
    "Bass drum": Chair(18, 2),
    "Cymbals": Chair(18, 3),
    "Viola": Chair(9),
}
STEMS = {
    "Timpani": ("Timpani",),
    "Harp": ("Harp", "Harp bass"),
    "Piccolo": ("Piccolo",),
    "Percussion": ("Snare", "Bass drum", "Cymbals"),
}


def miniature():
    """Six eighth notes per bar. The harp and the piccolo answer the opening strokes."""
    pulse = [
        0.335,
        0.33,
        0.32,
        0.31,
        0.30,
        0.32,
        0.29,
        0.28,
        0.28,
        0.30,
        0.246,
        0.242,
        0.240,
        0.265,
        0.29,
        0.30,
        0.32,
        0.37,
    ]
    bars = tuple(Bar(i * 72, (i + 1) * 72, 6, 8, -1, "minor") for i in range(len(pulse)))
    edges = np.r_[0.26, 0.26 + np.cumsum(np.repeat(pulse, 6))]
    clock = tuple((12 * i, float(s)) for i, s in enumerate(edges))
    attacks = []
    notes = []
    rolls = {}

    def play(name, bar, at, length, pitch, velocity, roll=None, short=False):
        first = 6 * (bar - 1) + at
        last = first + length
        chair = SEATS[name]
        i = len(attacks)
        attacks.append(
            Attack(float(edges[first]), float(edges[last]), pitch, chair, velocity, 1.0, 1.0, i)
        )
        notes.append(Written(i, 12 * first, 12 * last, detached=short))
        if roll:
            rolls[chair.code, 12 * first, pitch] = roll

    # Bass note and three harp chord tones per bar.
    chords = [
        (38, 57, 62, 65),
        (34, 53, 62, 65),
        (43, 58, 62, 67),
        (33, 57, 61, 64),
        (38, 57, 62, 65),
        (41, 57, 60, 65),
        (36, 55, 60, 64),
        (33, 57, 61, 67),
        (38, 57, 62, 65),
        (38, 57, 62, 65),
        (43, 58, 62, 67),
        (33, 57, 61, 64),
        (34, 53, 62, 65),
        (43, 58, 62, 67),
        (33, 57, 61, 64),
        (38, 57, 62, 66),
    ]
    for bar, (bass, low, middle, high) in enumerate(chords, 3):
        if bar in (11, 12):
            continue
        play("Harp bass", bar, 0, 6, bass, 75 if bar < 11 else 80)
        line = (
            (low, middle, high, low + 12, high, middle)
            if bar % 2
            else (low, high, middle, high, middle + 12, high)
        )
        if bar == 18:
            for pitch in (low, middle, high, low + 12):
                play("Harp", bar, 0, 6, pitch, 71)
        else:
            for j, pitch in enumerate(line):
                play("Harp", bar, j, 1, pitch, (76, 65, 68, 80, 68, 61)[j])
        if bar in (5, 6, 7, 8, 9, 10, 15, 16, 17, 18):
            play("Viola", bar, 0, 6, middle, 55 if bar != 18 else 51)

    # Pitch and number of eighths to sustain.
    songs = {
        7: ((81, 1), (86, 2), (89, 1), (88, 1), (86, 1)),
        8: ((84, 2), (81, 1), (84, 3)),
        9: ((88, 1), (91, 1), (88, 1), (84, 2), (83, 1)),
        10: ((81, 2), (85, 1), (88, 2)),
        13: ((86, 1), (86, 1), (86, 1), (91, 2)),
        14: ((88, 1), (85, 1), (81, 1), (85, 3)),
        15: ((86, 1), (89, 2), (93, 2), (89, 1)),
        16: ((91, 1), (89, 1), (86, 1), (82, 2), (79, 1)),
        17: ((81, 1), (85, 1), (88, 1), (93, 1), (88, 1), (85, 1)),
        18: ((86, 5),),
    }
    for bar, line in songs.items():
        at = 0
        for p, d in line:
            play(
                "Piccolo",
                bar,
                at,
                d,
                p,
                73 if at % 3 == 0 else 65,
                short=bar in (13, 17) and d == 1,
            )
            at += d

    strokes = [
        (1, 0, 3, 38, 78),
        (1, 3, 2, 45, 63),
        (1, 5, 1, 45, 68),
        (2, 0, 6, 50, 73, 11.8),
        (3, 0, 4, 38, 63),
        (5, 0, 4, 45, 57),
        (6, 3, 3, 45, 65, 11.0),
        (7, 0, 5, 50, 81),
        (10, 0, 6, 45, 78, 11.2),
        (11, 0, 2, 38, 93),
        (11, 3, 2, 45, 87),
        (12, 0, 3, 50, 90),
        (12, 3, 3, 45, 85, 11.6),
        (13, 0, 3, 38, 86),
        (14, 0, 6, 45, 87, 12.0),
        (15, 0, 4, 50, 88),
        (17, 0, 6, 45, 76, 11.0),
        (18, 0, 6, 38, 91),
    ]
    for values in strokes:
        play("Timpani", *values)
    for bar in (11, 12, 13, 14):
        play("Bass drum", bar, 0, 4, 36, 82 if bar == 11 else 72)
        for j in (1, 2, 3, 5):
            play("Snare", bar, j, 1, 38, 79 if j == 3 else 61, short=True)
    play("Cymbals", 11, 0, 6, 49, 86)
    play("Cymbals", 18, 0, 6, 49, 78)
    return Score(bars, clock, tuple(attacks), tuple(notes)), rolls


def render(score, rolls, bank, cfg, fallback):
    roster = build_roster(score, cfg)
    groups = {name: [p.player_id for p in roster[chair.code]] for name, chair in SEATS.items()}
    mixes = []
    tracks = {k: [] for k in groups}
    log = []
    for block in blocks(score, bank, cfg, rolls=rolls, fallback=fallback):
        mixes.append(block.audio)
        for name, players in groups.items():
            tracks[name].append(sum(block.dry[pid] for pid in players))
        log.extend(block.decisions)
    stacks = {k: np.concatenate(v) for k, v in tracks.items()}
    tracks = {name: sum(stacks[k] for k in names)[:, None] for name, names in STEMS.items()}
    return {"Ensemble": np.vstack(mixes), **tracks}, stacks["Viola"], log


def matched(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Unaligned or nonfinite takes")
    pair = np.stack([a, b])
    rms = np.sqrt(np.mean(pair.astype(float) ** 2, axis=(1, 2), keepdims=True))
    if rms.min() <= 0:
        raise ValueError("Empty demonstration")
    pair = pair / rms
    return (pair * min(0.085, 0.87 / np.max(abs(pair)))).astype(np.float32)


def write_comparison(dest, bank_path):
    score, rolls = miniature()
    score.save(dest / "score.json")
    score = Score.load(dest / "score.json")
    xml = write_musicxml(score, dest / "concert.musicxml", title=TITLE)
    midi = write_midi(score, dest / "score.mid")
    audit_musicxml(score, xml)
    audit_midi(score, midi)
    cfg = PerformanceConfig(
        seed=414,
        preset="solo",
        max_workers=1,
        block_seconds=2.5,
        room=RoomConfig(wet=0.29, early_level=0.18),
    )
    session = {"performance": cfg.to_dict(), "rolls": [[*k, v] for k, v in sorted(rolls.items())]}
    (dest / "performance.json").write_text(json.dumps(session, indent=2) + "\n")
    sr = cfg.sample_rate
    before, viola, old = render(score, rolls, Colours(bank_path), cfg, True)
    after, same, new = render(score, rolls, Colours(bank_path), cfg, False)
    if not np.array_equal(viola, same):
        raise ValueError("The viola control changed")
    if [{k: v for k, v in r.items() if k != "voice"} for r in old] != [
        {k: v for k, v in r.items() if k != "voice"} for r in new
    ]:
        raise ValueError("The schedule changed")
    pairs = {k: matched(before[k], after[k]) for k in before}
    hashes = {}
    for name, y in zip(("fallback", "measured"), pairs["Ensemble"], strict=True):
        out = dest / (name + ".wav")
        sf.write(out, y, sr, subtype="PCM_24")
        hashes[name] = file_sha256(out)
    loaded = json.loads((dest / "performance.json").read_text())
    replay_cfg = PerformanceConfig.from_dict(loaded["performance"])
    replay_rolls = {(c, t, p): rate for c, t, p, rate in loaded["rolls"]}
    repeat, _, _ = render(
        Score.load(dest / "score.json"), replay_rolls, Colours(bank_path), replay_cfg, False
    )
    if not all(np.array_equal(after[k], repeat[k]) for k in after):
        raise ValueError("Replay changed")
    report = {
        "original_events": len(score.notes),
        "schedule": new,
        "waves": hashes,
        "replay_exact": True,
        "bank": {p: file_sha256(bank_path / p) for p in ("pitched.npz", "drums.npz")},
        "viola_sha256": hashlib.sha256(viola.tobytes()).hexdigest(),
    }
    (dest / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    names = {SEATS[s].code: k for k, chairs in STEMS.items() for s in chairs}
    notes = [
        [
            names[e["chair"]],
            round(e["onset_s"], 4),
            round(e["duration_s"], 4),
            e["pitch"],
            e["roll_hz"],
        ]
        for e in new
        if e["chair"] in names
    ]
    data = {
        "sr": sr,
        "notes": notes,
        "seconds": len(viola) / sr,
        "bars": [float(score.time(b.start)) for b in score.bars],
        "tracks": {},
    }
    for key, pair in pairs.items():
        data["tracks"][key] = [
            base64.b64encode(np.rint(y * 32767).astype("<i2").tobytes()).decode("ascii")
            for y in pair
        ]
    template = Path("experiments/colours/listen.html").read_text()
    (dest / "listen.html").write_text(
        template.replace("@@DATA@@", json.dumps(data, separators=(",", ":")))
    )
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("runs/colours/bank"))
    parser.add_argument("-o", "--output", type=Path, default=Path("outputs/colours/aubade"))
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    print(write_comparison(args.output, args.bank))


if __name__ == "__main__":
    main()
