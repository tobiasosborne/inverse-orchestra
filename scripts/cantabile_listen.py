"""Still Water, First Light. An original wordless solo and SATB miniature in six."""

import argparse
import base64
import json
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.cantabile import Cantabile, Line, Player
from experiments.cantabile.play import DEFAULT, DIGEST
from experiments.provenance import file_sha256
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.performance import PlayerSpec, RoomConfig, StreamingStageMixer
from symphony.score import Attack, Bar, Chair, Score, Written

TITLE = "Still Water, First Light"
SEATS = {
    "Solo": Chair(12, 1),
    "S": Chair(12, 2),
    "A": Chair(12, 3),
    "T": Chair(13, 1),
    "B": Chair(13, 2),
}
SEED = 520
COUNTS = {"S": 5, "A": 5, "T": 4, "B": 4}
SOLOIST = Player(vibrato_depth=0.78, tract_shift=-0.21, tilt_db_octave=-0.25, glide_scale=1.12)
ROOM = RoomConfig(wet=0.29, early_level=0.19, rt60_low_s=2.3, rt60_mid_s=1.94, rt60_high_s=1.4)


def piece():
    beat = [
        0.38,
        0.36,
        0.33,
        0.41,
        0.35,
        0.33,
        0.32,
        0.38,
        0.30,
        0.29,
        0.30,
        0.31,
        0.29,
        0.27,
        0.25,
        0.29,
        0.32,
        0.31,
        0.28,
        0.33,
        0.36,
        0.38,
        0.40,
        0.48,
    ]
    dynamics = [
        63,
        69,
        76,
        61,
        51,
        59,
        68,
        61,
        67,
        75,
        72,
        65,
        66,
        74,
        81,
        80,
        87,
        91,
        85,
        78,
        73,
        67,
        57,
        51,
    ]
    starts = np.r_[0.4, 0.4 + np.cumsum(np.repeat(beat, 6))]
    clock = tuple((12 * i, float(t)) for i, t in enumerate(starts))
    bars = tuple(Bar(i * 72, (i + 1) * 72, 6, 8, -1, "minor") for i in range(len(beat)))
    attacks = []
    written = []
    controls = {p: [] for p in SEATS}

    def sing(part, bar, pattern, vowels, *, air=False, close=None, swell=0):
        slot = 6 * (bar - 1)
        at = slot
        count = 0
        for key, d in pattern:
            if key:
                a = len(attacks)
                velocity = dynamics[bar - 1] + (6 if part == "Solo" else 0) + (-3 if at % 3 else 1)
                vowel = vowels[count % len(vowels)]
                attacks.append(
                    Attack(
                        float(starts[at]),
                        float(starts[at + d]),
                        key,
                        SEATS[part],
                        velocity,
                        1.0,
                        1.0,
                        a,
                    )
                )
                written.append(Written(a, 12 * at, 12 * (at + d)))
                controls[part].append(
                    {
                        "vowel": vowel,
                        "breath": air and count == 0,
                        "end_vowel": close if d >= 3 else None,
                        "end_velocity": int(velocity + swell) if d >= 3 else None,
                    }
                )
                count += 1
            at += d
        if at - slot != 6:
            raise ValueError((part, bar))

    # A ninth from the opening low A to B-flat, with an answer a tone lower.
    solo = {
        1: ([(57, 1), (62, 3), (65, 2)], "uoa"),
        2: ([(67, 1), (69, 2), (70, 1), (69, 1), (67, 1)], "eaaao"),
        3: ([(65, 3), (64, 1), (62, 2)], "aei"),
        4: ([(61, 2), (57, 3), (0, 1)], "ou"),
        5: ([(62, 3), (65, 2), (69, 1)], "oae"),
        6: ([(70, 3), (69, 1), (65, 2)], "aao"),
        7: ([(67, 2), (65, 1), (64, 1), (62, 2)], "aeio"),
        8: ([(61, 4), (0, 2)], "u"),
        13: ([(0, 2), (62, 1), (65, 1), (70, 2)], "oea"),
        14: ([(70, 2), (69, 1), (67, 3)], "aeo"),
        15: ([(69, 3), (74, 2), (72, 1)], "a"),
        16: ([(73, 2), (69, 1), (67, 2), (0, 1)], "eao"),
        17: ([(69, 2), (72, 1), (74, 3)], "eaa"),
        18: ([(76, 3), (74, 1), (72, 2)], "aae"),
        19: ([(70, 2), (69, 1), (65, 1), (67, 2)], "oeoa"),
        20: ([(64, 2), (61, 3), (0, 1)], "eo"),
        21: ([(62, 1), (67, 3), (65, 2)], "uoa"),
        22: ([(64, 1), (62, 2), (57, 3)], "eou"),
        23: ([(57, 1), (61, 2), (64, 3)], "uoe"),
        24: ([(62, 6)], "o"),
    }
    for bar, (line, vowels) in solo.items():
        sing(
            "Solo",
            bar,
            line,
            vowels,
            air=bar in (1, 5, 13, 17, 21),
            close={1: "a", 4: "o", 8: "o", 17: "e", 24: "u"}.get(bar),
            swell={1: 8, 4: -8, 8: -9, 17: 6, 24: -14}.get(bar, 0),
        )

    # Each row is a chord from soprano to bass. Individual lines below
    # prepare suspensions, imitate the soloist or divide a sustained chord.
    harmony = {
        5: (69, 65, 62, 50),
        6: (65, 62, 58, 46),
        7: (70, 67, 62, 43),
        8: (69, 64, 61, 45),
        9: (69, 65, 62, 50),
        10: (72, 65, 57, 53),
        11: (72, 64, 55, 48),
        12: (72, 64, 57, 45),
        13: (74, 65, 58, 46),
        14: (70, 67, 62, 43),
        15: (74, 69, 65, 53),
        16: (76, 67, 61, 45),
        17: (77, 69, 62, 50),
        18: (79, 67, 64, 48),
        19: (77, 70, 62, 46),
        20: (76, 67, 61, 45),
        21: (74, 67, 58, 43),
        22: (69, 65, 62, 45),
        23: (69, 64, 61, 45),
        24: (74, 69, 54, 50),
    }
    melodies = {
        ("S", 5): [(0, 3), (69, 3)],
        ("A", 5): [(0, 2), (65, 4)],
        ("T", 5): [(0, 1), (62, 5)],
        ("B", 6): [(46, 3), (50, 3)],
        ("S", 7): [(70, 3), (69, 1), (67, 2)],
        ("T", 8): [(62, 3), (61, 3)],
        ("A", 8): [(67, 3), (64, 3)],
        ("T", 9): [(57, 1), (62, 3), (65, 2)],
        ("S", 9): [(0, 6)],
        ("A", 9): [(0, 4), (57, 2)],
        ("A", 10): [(60, 1), (65, 3), (69, 2)],
        ("T", 10): [(65, 1), (64, 1), (60, 1), (57, 3)],
        ("S", 10): [(0, 3), (67, 1), (69, 2)],
        ("B", 10): [(53, 3), (52, 1), (50, 2)],
        ("S", 11): [(67, 1), (72, 3), (76, 2)],
        ("A", 11): [(67, 2), (64, 2), (60, 2)],
        ("T", 11): [(55, 3), (60, 3)],
        ("B", 11): [(48, 3), (55, 3)],
        ("S", 12): [(76, 2), (74, 1), (72, 2), (0, 1)],
        ("A", 12): [(69, 3), (64, 3)],
        ("T", 12): [(60, 1), (59, 1), (57, 4)],
        ("S", 13): [(74, 3), (72, 1), (70, 2)],
        ("B", 14): [(43, 3), (50, 3)],
        ("A", 15): [(65, 1), (69, 3), (65, 2)],
        ("T", 15): [(62, 3), (57, 3)],
        ("S", 16): [(76, 3), (73, 3)],
        ("A", 16): [(67, 2), (65, 1), (64, 2), (0, 1)],
        ("T", 17): [(62, 2), (65, 1), (62, 3)],
        ("B", 17): [(50, 2), (50, 1), (50, 3)],
        ("A", 18): [(67, 2), (69, 1), (67, 3)],
        ("S", 18): [(79, 3), (76, 3)],
        ("T", 19): [(62, 3), (65, 2), (62, 1)],
        ("S", 19): [(77, 1), (76, 1), (74, 4)],
        ("S", 20): [(76, 2), (73, 3), (0, 1)],
        ("B", 20): [(45, 3), (52, 3)],
        ("S", 21): [(74, 3), (70, 3)],
        ("A", 21): [(67, 1), (65, 2), (62, 3)],
        ("B", 22): [(45, 3), (50, 3)],
        ("T", 23): [(62, 3), (61, 3)],
        ("S", 23): [(69, 2), (73, 4)],
    }
    color = [
        "u",
        "o",
        "o",
        "u",
        "uoa",
        "oea",
        "eoa",
        "ou",
        "o",
        "e",
        "a",
        "o",
        "a",
        "a",
        "e",
        "o",
        "o",
        "o",
        "u",
        "o",
    ]
    for bar, chord in harmony.items():
        for part, p in zip("SATB", chord, strict=True):
            sing(
                part,
                bar,
                melodies.get((part, bar), [(p, 6)]),
                color[bar - 5],
                close={5: "o", 8: "o", 13: "a", 17: "e", 20: "u", 24: "u"}.get(bar),
                swell={5: 8, 8: -6, 13: 6, 16: 5, 20: -8, 24: -16}.get(bar, 0),
            )
    return Score(bars, clock, tuple(attacks), tuple(written)), controls


def lines(score, controls):
    parts = {}
    for part, chair in SEATS.items():
        role = "A" if part == "Solo" else part
        plain = Line.from_score(role, score, chair)
        parts[part] = Line(
            role,
            [replace(n, **entry) for n, entry in zip(plain.tones, controls[part], strict=True)],
        )
    return parts


def solo_stage(dry, room, sr):
    chair = PlayerSpec(
        "alto", "Solo", 12, 1, 0, 1, "Voice", role="soloist", stage_x=-0.06, stage_y=0.17
    )
    stage = StreamingStageMixer((chair,), room, sr)
    width = sr * 3
    return np.vstack(
        [
            stage.process_block({"alto": dry[k : k + width]}, len(dry[k : k + width]))
            for k in range(0, len(dry), width)
        ]
    )


def rms(wave):
    return float(np.mean(wave.astype(float) ** 2) ** 0.5)


def session(score, settings, bank, *, all_stems):
    sr = bank.sample_rate
    parts = lines(score, settings["notes"])
    seconds = settings["length"]
    room = RoomConfig(**settings["room"])
    seed = settings["seed"]
    dry = bank.solo(parts["Solo"], seed=seed, player=Player(**settings["soloist"]), seconds=seconds)
    lead = solo_stage(dry, room, sr)
    family = [parts[k] for k in "SATB"]

    def section(lines, quartet):
        return bank.choir(
            lines,
            seconds=seconds,
            counts=settings["counts"],
            seed=seed + 1,
            room=room,
            unison=quartet,
        )

    ensemble = section(family, False)
    lead_rms = rms(lead)
    choir_rms = rms(ensemble)
    if not all_stems:
        return (lead * settings["lead"] + ensemble * settings["choir"]) * settings["gain"]
    tracks = {"lead": lead}
    for key in ("detached", "fixed"):
        signal = bank.solo(
            parts["Solo"],
            seed=seed,
            player=Player(**settings["soloist"]),
            seconds=seconds,
            variant="fixed" if key == "fixed" else "full",
            detached=key == "detached",
        )
        bus = solo_stage(signal, room, sr)
        tracks[key] = bus * (lead_rms / rms(bus))
    for label, small in (("choir", False), ("quartet", True)):
        reference = section(family, True) if small else ensemble
        stems = {}
        for role in "SATB":
            select = [line if line.role == role else Line(line.role, ()) for line in family]
            stems[role] = section(select, small)
        reconstructed = sum(stems.values())
        if np.max(np.abs(reconstructed - reference)) > 3e-6:
            raise ValueError("Isolated voices do not sum to the ensemble")
        correction = choir_rms / rms(reference)
        for k, bus in stems.items():
            tracks[label + k] = bus * correction
    settings["lead"] = 1.0
    settings["choir"] = lead_rms / choir_rms
    for name in tracks:
        tracks[name] *= settings["lead" if name in ("lead", "detached", "fixed") else "choir"]
    # Bound every possible sum of stems, including switches with the level held.
    solo = np.maximum.reduce([abs(tracks[k]) for k in ("lead", "detached", "fixed")])
    chorus = np.maximum.reduce(
        [sum(abs(tracks[group + role]) for role in "SATB") for group in ("choir", "quartet")]
    )
    gain = min(
        0.080 / rms(lead + settings["choir"] * ensemble), 0.86 / float(np.max(solo + chorus))
    )
    settings["gain"] = float(gain)
    natural = (lead * settings["lead"] + ensemble * settings["choir"]) * gain
    for k in tracks:
        tracks[k] *= gain
    return dry, natural, tracks


def encode(y):
    f = BytesIO()
    sf.write(f, y, 24000, format="FLAC", subtype="PCM_16")
    data = f.getvalue()
    restored, sr = sf.read(BytesIO(data), dtype="float32")
    if sr != 24000 or restored.shape != y.shape or np.max(abs(y - restored)) > 1.6e-5:
        raise ValueError("Embedded audio failed readback")
    return base64.b64encode(data).decode("ascii")


def listen_data(score, settings, tracks):
    roles = {chair.code: role for role, chair in SEATS.items()}
    parts = lines(score, settings["notes"])
    notes = {}
    for role, line in parts.items():
        notes[role] = [
            [round(t.start_s, 5), round(t.end_s, 5), t.pitch, t.vowel, t.end_vowel, t.velocity]
            for t in line.tones
        ]
    return {
        "bars": [float(score.time(b.start)) for b in score.bars],
        "notes": notes,
        "seconds": settings["length"],
        "rate": 24000,
        "roles": roles,
        "tracks": {name: encode(y) for name, y in tracks.items()},
    }


def song(bank, out, digest):
    out.mkdir(parents=True)
    score, controls = piece()
    score.save(out / "score.json")
    score = Score.load(out / "score.json")
    xml = write_musicxml(score, out / "concert.musicxml", title=TITLE)
    midi = write_midi(score, out / "score.mid")
    exports = {"xml": audit_musicxml(score, xml), "midi": audit_midi(score, midi)}
    settings = {
        "notes": controls,
        "seed": SEED,
        "counts": COUNTS,
        "soloist": asdict(SOLOIST),
        "room": asdict(ROOM),
        "length": round(score.clock[-1][1] + 3.0, 6),
        "bank": digest,
        "parts": {key: chair.code for key, chair in SEATS.items()},
    }
    dry, mix, tracks = session(score, settings, bank, all_stems=True)
    (out / "session.json").write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
    hall = sum(tracks["choir" + k] for k in "SATB")
    quartet = sum(tracks["quartet" + k] for k in "SATB")
    if np.max(abs(mix - tracks["lead"] - hall)) > 3e-6:
        raise ValueError("The page and recording differ")
    waves = {
        "ensemble": mix,
        "dry-alto": dry,
        "quartet": tracks["lead"] + quartet,
        "detached": tracks["detached"] + hall,
        "fixed": tracks["fixed"] + hall,
    }
    levels = {}
    for name, x in waves.items():
        peak = float(np.max(abs(x)))
        if not (0 < peak < 1):
            raise ValueError(f"Bad level for {name}")
        levels[name] = {"rms": rms(x), "peak": peak}
        sf.write(out / (name + ".wav"), x, bank.sample_rate, subtype="PCM_24")
    page = Path("experiments/cantabile/listen.html").read_text()
    (out / "listen.html").write_text(
        page.replace(
            "@@DATA@@", json.dumps(listen_data(score, settings, tracks), separators=(",", ":"))
        )
    )
    summary = {
        "levels": levels,
        "exports": exports,
        "sha256": {p.name: file_sha256(p) for p in out.iterdir()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


def replay(bank, folder, digest, target):
    if target.exists():
        raise FileExistsError(target)
    score = Score.load(folder / "score.json")
    settings = json.loads((folder / "session.json").read_text())
    if settings["bank"] != digest:
        raise ValueError("Different voice parameters")
    wave = session(score, settings, bank, all_stems=False)
    sf.write(target, wave, bank.sample_rate, subtype="PCM_24")
    print("Replay", file_sha256(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replay", type=Path, help="Directory with score.json and session.json")
    parser.add_argument("--bank", type=Path, default=DEFAULT)
    parser.add_argument("--digest", default=DIGEST)
    args = parser.parse_args()
    bank = Cantabile(args.bank, args.digest)
    if args.replay:
        replay(bank, args.replay, args.digest, args.out or args.replay / "replay.wav")
    else:
        song(bank, args.out or Path("outputs/cantabile/first-light"), args.digest)


if __name__ == "__main__":
    main()
