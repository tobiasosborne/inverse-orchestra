"""Re-perform the detected events. Use the same neutral audition player for all readers."""

import argparse
import base64
import json
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from experiments.cantabile import Cantabile, Line, Tone
from experiments.colours import Colours
from experiments.library import Note, Player
from experiments.provenance import file_sha256
from experiments.provenance.history import verify_history
from experiments.selfplay.measure import pairs
from experiments.selfplay.studio import RATE, events
from experiments.visiting import Profile, perform
from experiments.visiting.play import group, place
from orchestra.parts import PARTS, PERC
from symphony.performance import PerformanceConfig, build_chair_players
from symphony.score import Chair

MODES = ("single", "replace", "pooled")
ROOT = Path("outputs/selfplay")
TEMPLATE = Path("experiments/selfplay/listen.html")


def lanes(rows):
    """Split overlaps deterministically so reattacks of a key do not cut one another off."""
    output = []
    for a, b, key, *_ in sorted(rows.tolist()):
        for slot in output:
            if slot[-1][1] <= a:
                break
        else:
            slot = []
            output.append(slot)
        slot.append((a, b, int(key)))
    return output


def midi(rows, path):
    clock = mido.MidiFile(type=1, ticks_per_beat=500)
    leader = clock.add_track("Millisecond performance clock")
    leader.append(mido.MetaMessage("set_tempo", tempo=500000))
    expected = []
    for k, item in enumerate(PARTS):
        for lane in lanes(rows[rows[:, 3] == k]):
            expected.append(
                [
                    (round(1000 * t), p, int(on))
                    for a, b, p in lane
                    for t, on in ((a, True), (b, False))
                ]
            )
            index = len(expected) - 1
            ch = index % 15
            channel = 9 if k == PERC else ch + int(ch >= 9)
            track = clock.add_track(item.name)
            track.append(mido.MetaMessage("midi_port", port=index // 15))
            track.append(mido.Message("program_change", program=item.gm, channel=channel))
            tick = 0
            for stamp, p, on in expected[-1]:
                track.append(
                    mido.Message(
                        "note_on" if on else "note_off",
                        note=p,
                        velocity=75 if on else 0,
                        channel=channel,
                        time=stamp - tick,
                    )
                )
                tick = stamp
    clock.save(path)
    restored = mido.MidiFile(path)
    if len(restored.tracks) != len(expected) + 1 or restored.ticks_per_beat != 500:
        raise ValueError("MIDI track map changed")
    for truth, track in zip(expected, restored.tracks[1:], strict=True):
        t = 0
        found = []
        for msg in track:
            t += msg.time
            if msg.type in ("note_on", "note_off"):
                found.append((t, msg.note, int(msg.type == "note_on")))
        if found != truth:
            raise ValueError("MIDI lost events")
    if sum(len(r) for r in expected) != 2 * len(rows):
        raise ValueError("Unassigned notes")


def synth(rows, length):
    stage = np.zeros((6, length, 2), np.float32)
    bank = Colours()
    voices = Cantabile()
    config = PerformanceConfig(preset="solo", seed=2591)
    for k, instrument in enumerate(PARTS):
        spec = build_chair_players(Chair(k), config)[0]
        for j, lane in enumerate(lanes(rows[rows[:, 3] == k])):
            seed = 9217 + 59 * k + j
            if k in (12, 13):
                line = Line("A" if k == 12 else "T", [Tone(a, b, p, "o", 76) for a, b, p in lane])
                raw = voices.solo(line, seconds=length / RATE, seed=seed)
                place(stage[4], 1.9 * raw, 0, -0.055)
            else:
                player = Player(instrument.name, seed=seed)
                for a, b, p in lane:
                    note = Note(f"{k}/{j}", p, a, b - a, 76)
                    raw = bank.tone(note, player)
                    place(stage[group(k)], raw, round(a * RATE), spec.stage_x)
    return perform(stage, Profile())


def audition(job):
    room, mode, rows, length, dest = job
    y = synth(rows, length)
    midi(rows, dest / f"{room}-{mode}.mid")
    return room, mode, y


def encode(y):
    f = BytesIO()
    sf.write(f, y, RATE, format="FLAC", subtype="PCM_16")
    data = f.getvalue()
    z, sr = sf.read(BytesIO(data), dtype="float32", always_2d=True)
    if sr != RATE or z.shape != y.shape or np.max(abs(y - z)) > 1.6e-5:
        raise ValueError("Embedded stem readback failed")
    return base64.b64encode(data).decode("ascii")


def compare(guide, pred):
    info = np.zeros(len(pred), int)
    truth = np.array(guide)
    a, b = pairs(truth, pred).T
    info[b] = 1
    rest = np.setdiff1d(np.arange(len(truth)), a)
    proposed = np.setdiff1d(np.arange(len(pred)), b)
    _, others = pairs(truth[rest], pred[proposed], sections=False).T
    info[proposed[others]] = 2
    return [
        [round(float(t), 4), round(float(u), 4), int(p), int(k), int(i)]
        for (t, u, p, k, *_), i in zip(pred, info, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "audition")
    parser.add_argument("--grade", type=Path, default=ROOT / "grade.json")
    parser.add_argument("--predictions", type=Path, default=ROOT / "first")
    parser.add_argument("--audio", type=Path, default=Path("runs/selfplay/unknown/audio"))
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    a = parser.parse_args()
    grade = json.loads(a.grade.read_text())
    verify_history(
        Path.cwd(),
        a.predictions,
        grade["seal"],
        revision="b95fd82dce51f4797c850bd4ecfce1539c24026e",
    )
    # The answer ledger serves only to draw the input after grading.
    from scripts.visiting_piece import compose

    truth, book = compose()
    guide = events(truth)
    a.out.mkdir(parents=True)
    jobs = []
    waves = {}
    data = {
        "rate": RATE,
        "names": [part.name for part in PARTS],
        "seconds": book["duration"],
        "room": {},
    }
    for room, h in grade["keys"].items():
        source = a.audio / (h + ".wav")
        if file_sha256(source) != h:
            raise ValueError("Wrong audio")
        x, sr = sf.read(source, dtype="float32", always_2d=True)
        if sr != RATE:
            raise ValueError("Wrong sample rate")
        waves[room, "input"] = x
        takes = {"input": {"events": guide}}
        with np.load(a.predictions / (h + ".npz"), allow_pickle=False) as prepared:
            for method in MODES:
                row = prepared[method]
                jobs.append((room, method, row, len(x), a.out))
                report = grade["results"][room][method]
                takes[method] = {
                    "events": compare(guide, row),
                    "score": report["section"],
                    "pitch": report["pitch"]["f1"],
                }
        data["room"][room] = takes
    with ProcessPoolExecutor(a.workers) as pool:
        for room, mode, y in pool.map(audition, jobs):
            waves[room, mode] = y
    level = {k: float(np.mean(x.astype(float) ** 2) ** 0.5) for k, x in waves.items()}
    gain = min(0.070, 0.87 / max(float(np.max(abs(y))) / level[k] for k, y in waves.items()))
    for (room, method), y in waves.items():
        wave = y * (gain / level[room, method])
        data["room"][room][method]["audio"] = encode(wave)
        if method != "input":
            sf.write(a.out / f"{room}-{method}.wav", wave, RATE, subtype="PCM_24")
    (a.out / "listen.html").write_text(
        TEMPLATE.read_text().replace(
            "@@DATA@@", json.dumps(data, separators=(",", ":"), allow_nan=False)
        )
    )
    receipt = {
        "gain": gain,
        "forecast": grade["seal"],
        "sha256": {p.name: file_sha256(p) for p in a.out.iterdir()},
    }
    (a.out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print("Audition", file_sha256(a.out / "receipt.json"))


if __name__ == "__main__":
    main()
