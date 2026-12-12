"""Write an original acoustic exercise, a blinded listening desk and replayable JSON."""

import argparse
import base64
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.library import Library, Note, Player
from experiments.library.features import INSTRUMENTS, STRINGS
from scripts.library_render import impulse, perform

CHAIRS = ("Violin I", "Violin II", *INSTRUMENTS[1:])
PAN = (-0.65, -0.38, 0.12, 0.48, 0.71, -0.34, -0.13, 0.18, 0.36, -0.47, 0.22, 0.44, 0.60)
# Bass, cello, viola, second violin. One chord per bar in concert pitch.
HARMONY = (
    (39, 51, 58, 63),
    (36, 48, 55, 63),
    (32, 48, 56, 63),
    (34, 50, 56, 65),
    (39, 51, 58, 67),
    (43, 55, 58, 67),
    (32, 51, 60, 68),
    (34, 53, 62, 68),
    (36, 48, 55, 63),
    (32, 48, 56, 63),
    (41, 53, 60, 68),
    (34, 50, 56, 65),
    (39, 51, 58, 67),
    (32, 48, 56, 63),
    (34, 50, 56, 65),
    (39, 51, 58, 67),
)
# Consecutive eighth notes. The second half of a repeated pitch is held.
MELODY = (
    (67, 67, 70, 72, 75, 75),
    (74, 74, 72, 72, 67, 67),
    (72, 72, 70, 68, 67, 68),
    (65, 65, 62, 62, 58, 58),
    (70, 70, 75, 77, 79, 79),
    (77, 77, 74, 74, 70, 70),
    (75, 75, 72, 70, 68, 68),
    (70, 70, 74, 74, 77, 77),
    (79, 79, 75, 75, 72, 72),
    (75, 75, 72, 70, 68, 68),
    (65, 65, 68, 70, 72, 72),
    (74, 74, 70, 70, 65, 65),
    (67, 67, 70, 72, 75, 75),
    (80, 80, 79, 77, 75, 75),
    (74, 74, 72, 70, 68, 65),
    (63, 63, 63, 63, 63, 63),
)


def score():
    players = {}
    for i, chair in enumerate(CHAIRS):
        family = "Violin" if i < 2 else chair
        string = family in STRINGS
        players[chair] = Player(
            family,
            seed=30 + i,
            detune_cents=(2, -3, 1, -1, 0)[i] if string else 0,
            vibrato_cents=(22, 19, 18, 14, 7)[i] if string else None,
            vibrato_hz=(5.4, 5.8, 5.2, 5.0, 4.7)[i] if string else None,
            attack_scale=0.61 if string else 0.8,
        )
    pulse = np.array(
        [
            0.645,
            0.64,
            0.65,
            0.702,
            0.65,
            0.63,
            0.625,
            0.66,
            0.63,
            0.61,
            0.62,
            0.685,
            0.63,
            0.65,
            0.70,
            0.80,
        ]
    )
    bars = (0.32 + np.r_[0, np.cumsum(3 * pulse)]).tolist()
    events = []
    for bar, (chord, line, beat) in enumerate(zip(HARMONY, MELODY, pulse, strict=True)):

        def add(chair, pitch, at, hold, velocity, kind="normal", end=None, *, bar=bar, beat=beat):
            events.append(
                Note(
                    chair,
                    pitch,
                    float(bars[bar] + at * beat),
                    float(beat * hold),
                    velocity,
                    kind,
                    end,
                )
            )

        # Transfer the melody to the reeds, then brass, then back to the strings.
        lead = ("Violin I", "Oboe", "Horn", "Violin I")[bar // 4]
        j = 0
        while j < 6:
            stop = j + 1
            while stop < 6 and line[stop] == line[j]:
                stop += 1
            pitch = line[j] - (12 if lead == "Horn" else 0)
            kind = "normal" if not j else "legato"
            strength = (82, 87, 81, 73)[bar % 4] + (3 if j == 0 else -2)
            add(lead, pitch, j / 2, (stop - j) / 2, strength, kind, 55 if bar == 15 else None)
            j = stop
        if bar in (4, 5, 6, 7):
            add("Flute", line[-1] + 12, 2.1, 0.68, 61, "short")
            add("Clarinet", chord[-1], 0, 2.75, 65, "normal", 54)
            add("Bassoon", chord[1], 0, 2.67, 68)
        if bar in (8, 9, 10, 11, 15):
            add("Trumpet", chord[3] + (12 if bar == 15 else 0), 0, 2.75, 58, "normal", 47)
            add("Trombone", chord[1], 0, 2.6, 58)
            add("Tuba", chord[0], 0, 2.56, 55)
        if bar in (12, 13, 14, 15):
            add("Flute", line[0] + 12, 0, 2.85, 62, "normal", 48)
            add("Oboe", chord[3], 0, 2.85, 65, "normal", 50)
            add("Clarinet", chord[2], 0, 2.85, 67, "normal", 51)
            add("Bassoon", chord[1], 0, 2.65, 60)
        if bar == 15:
            add("Horn", 58, 0, 2.8, 65, "normal", 41)
        if bar < 8:
            add("Double bass", chord[0], 0, 0.88, 76, "pizzicato")
            add("Cello", chord[1], 0, 0.96, 77, "pizzicato")
            for offset in (1, 2):
                add("Viola", chord[2], offset, 0.73, 74 if offset == 1 else 67, "pizzicato")
                add("Violin II", chord[3], offset, 0.70, 71 if offset == 1 else 66, "pizzicato")
        else:
            for chair, pitch in zip(
                ("Double bass", "Cello", "Viola", "Violin II"), chord, strict=True
            ):
                add(
                    chair, pitch, 0, 2.85, 62 if bar < 12 else 68, "normal", 53 if bar == 15 else 70
                )
    return {
        "title": "The Turning Stair",
        "sample_rate": 24000,
        "a4_hz": 440.0,
        "bars": bars,
        "seconds": bars[-1] + 1.7,
        "pan": dict(zip(CHAIRS, PAN, strict=True)),
        "room": 0.38,
        "players": {k: asdict(p) for k, p in players.items()},
        "notes": [asdict(n) for n in events],
    }


def alternatives(main):
    people = main["players"]
    still = {k: {**p, "motion_scale": 0} for k, p in people.items()}
    solo = replace(
        Player(**people["Violin I"]),
        tilt_db_per_octave=-3.5,
        attack_scale=1.02,
        vibrato_hz=6.3,
        vibrato_cents=11,
    )
    changed = {**people, "Violin I": asdict(solo)}
    return {
        "ensemble": main,
        "still": {**main, "players": still},
        "substitute": {**main, "players": changed},
    }


def pcm(data, scale):
    return base64.b64encode(np.rint(data * scale * 32767).astype("<i2").tobytes()).decode("ascii")


def listen_page(folder, session, stems, balances):
    tracks = [*stems[0].values(), *stems[1].values(), stems[2]["Violin I"]]
    gain = min(0.97 / max(abs(s).max() for s in tracks), 1.0)
    data = {
        "session": session,
        "tracks": [pcm(s, gain) for s in tracks],
        "hall": pcm(impulse(session["sample_rate"]), 1.0),
        "levels": [v / gain for v in balances],
    }
    template = Path("experiments/library/listen.html").read_text()
    (folder / "listen.html").write_text(
        template.replace("@@DATA@@", json.dumps(data, separators=(",", ":")))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("runs/library/bank.npz"))
    parser.add_argument("-o", "--output", type=Path, default=Path("outputs/library"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    master = score()
    library = Library(args.bank, sample_rate=master["sample_rate"])
    sessions = alternatives(master)
    performances = [perform(library, s) for s in sessions.values()]
    mixes, stems = zip(*performances, strict=True)
    # Verify both the per-chair boundary and fresh replay from persisted state.
    same = [k for k in CHAIRS if np.array_equal(stems[0][k], stems[2][k])]
    if same != list(CHAIRS[1:]):
        raise AssertionError("Unexpected change in the other chairs")
    target = min(0.115, min(0.90 * np.sqrt(np.mean(m * m)) / np.max(np.abs(m)) for m in mixes))
    gains = [float(target / np.sqrt(np.mean(m * m))) for m in mixes]
    hashes = {}
    for (name, session), mix, gain in zip(sessions.items(), mixes, gains, strict=True):
        session["gain"] = gain
        path = args.output / (name + ".json")
        path.write_text(json.dumps(session, indent=2) + "\n")
        replay = perform(Library(args.bank), json.loads(path.read_text()))[0]
        if not np.array_equal(mix, replay):
            raise AssertionError("Replay changed")
        out = args.output / (name + ".wav")
        sf.write(out, mix * gain, library.sample_rate, subtype="PCM_24")
        hashes[name] = hashlib.sha256(out.read_bytes()).hexdigest()
    report = {
        "unchanged_dry_chairs": same,
        "wav_sha256": hashes,
        "replay": "bit-exact",
        "model_sha256": library.digest,
        "events": len(master["notes"]),
    }
    (args.output / "performance.json").write_text(json.dumps(report, indent=2) + "\n")
    listen_page(args.output, master, stems, gains)
    print(report)


if __name__ == "__main__":
    main()
