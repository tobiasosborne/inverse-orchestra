"""Reopen the sealed exports before comparing them with the original MIDI commands."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import mido
import numpy as np

from experiments.provenance import _write_record, begin_run, file_sha256, verify_run
from orchestra.grade import counts, summarize
from orchestra.parts import PARTS
from symphony.engraving import audit_midi, audit_musicxml
from symphony.midi_performance import read_midi
from symphony.score import PPQ, Score

from .cycle_run import ARMS, BASE, FIRST, WAVES

MIDI = BASE / "neutral/the-tern.mid"
EXPECTED = "ce9970df6c6a86be7e7f7c56e77d7878469b9a817a63c41ecbb807a0b7f02af4"
METRICS = (
    "exact",
    "gate",
    "bar_onset",
    "position",
    "elapsed",
    "section100",
    "pitch100",
    "placed100",
)


def reference(source):
    midi = mido.MidiFile(source)
    meters = [(msg.numerator, msg.denominator) for msg in midi if msg.type == "time_signature"]
    if meters != [(6, 8)]:
        raise ValueError("This grader requires the supplied constant-meter piece")
    perf = read_midi(source)
    if perf.source_sha256 != EXPECTED or len(perf.events) != 243:
        raise ValueError("Changed original MIDI")
    return [
        (
            e.chair.section,
            e.pitch,
            e.start_s,
            e.end_s,
            Fraction(e.start_tick, perf.ppq),
            Fraction(e.end_tick - e.start_tick, perf.ppq),
        )
        for e in perf.events
    ]


def tally(ref, pred):
    a, b = Counter(ref), Counter(pred)
    return summarize(((a & b).total(), b.total(), a.total()))


def measure(ref, score):
    original = []
    for k, p, t, end, q, span in ref:
        original.append((k, p, q // 3, q % 3, (6, 8), span))
    actual = []
    played = []
    placed = []
    elapsed = []
    if score is not None:
        played = [(a.start, a.end, a.pitch, a.part) for a in score.attacks]
        for n, a in score.rows():
            i, offset = score.locate(n.start)
            actual.append(
                (
                    a.part,
                    a.pitch,
                    i,
                    Fraction(offset, PPQ),
                    score.bars[i].meter,
                    Fraction(n.stop - n.start, PPQ),
                )
            )
            elapsed.append([n.start / PPQ, n.stop / PPQ, a.pitch, a.part])
            placed.append([a.start, a.end, a.pitch, a.part])

    def arr(rows):
        return np.asarray(rows, float).reshape(-1, 4)

    audio = arr([(t, e, p, k) for k, p, t, e, _, _ in ref])
    schedule = arr([(float(q), float(q + d), p, k) for k, p, _, _, q, d in ref])
    acoustic = arr(played)
    names = sorted({int(a[3]) for a in [*audio, *acoustic]})

    def section(x, k):
        return x[x[:, 3] == k]

    return {
        "ok": score is not None,
        "bars": len(score.bars) if score is not None else 0,
        "meters": dict(Counter(f"{b.numerator}/{b.denominator}" for b in score.bars))
        if score is not None
        else {},
        "unwritten": len(played) - len(placed),
        "gate": tally(original, actual),
        "exact": tally([x[:5] for x in original], [x[:5] for x in actual]),
        "bar_onset": tally([x[:4] for x in original], [x[:4] for x in actual]),
        "position": tally([x[1:4] for x in original], [x[1:4] for x in actual]),
        "elapsed": summarize(counts(schedule, arr(elapsed), tol=1 / 12)),
        "section100": summarize(counts(audio, acoustic)),
        "pitch100": summarize(counts(audio, acoustic, section=False)),
        "placed100": summarize(counts(audio, arr(placed))),
        "parts": {
            PARTS[k].name: summarize(counts(section(audio, k), section(acoustic, k))) for k in names
        },
    }


def recovered(folder, files):
    attempt = folder / "attempt.json"
    if str(attempt) not in files:
        raise ValueError("Missing sealed attempt")
    info = json.loads(attempt.read_bytes())
    if not info["ok"]:
        return None
    ledger = folder / "ledger.json"
    xml = folder / "concert.musicxml"
    midi = folder / "score.mid"
    if (
        any(str(p) not in files for p in (ledger, xml, midi))
        or files[str(ledger)] != info["ledger"]
    ):
        raise ValueError("Prediction mismatch")
    score = Score.load(ledger)
    audit_musicxml(score, xml)
    audit_midi(score, midi)
    return score


def run(folder, seal, out):
    inputs = verify_run(Path.cwd(), folder, seal)
    settings = json.loads((folder / "freeze.json").read_bytes())["settings"]
    if (
        settings["audio"] != sorted(WAVES.values())
        or settings["arms"] != list(ARMS)
        or settings["primary"] != "pooled"
    ):
        raise ValueError("Unexpected issue")
    report = out / "grades.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *inputs,
            folder / "seal.json",
            folder / "freeze.json",
            "benchmarks/tern.md",
            MIDI,
            Path(__file__),
            "scripts/cycle_run.py",
            "scripts/cycle_listen.py",
            "orchestra/corpus.py",
            "orchestra/grade.py",
            "orchestra/parts.py",
            "symphony/score.py",
            "experiments/provenance/__init__.py",
            *(
                p
                for name in WAVES
                for p in [BASE / name / "receipt.json", BASE / name / "events.json"]
            ),
            *Path("symphony/engraving").glob("*.py"),
            *Path("symphony/midi_performance").glob("*.py"),
        ],
        outputs=[report],
        settings={"forecast": seal, "primary": "exact", "reader": "pooled", "against": "single"},
    )
    ref = reference(MIDI)
    data = {}
    for name, key in WAVES.items():
        rec = json.loads((BASE / name / "receipt.json").read_bytes())
        commands = BASE / name / "events.json"
        if (
            rec["input_sha256"] != EXPECTED
            or rec["sha256"]["ensemble.wav"] != key
            or rec["sha256"]["events.json"] != file_sha256(commands)
        ):
            raise ValueError("Playback input changed")
        rows = [
            (
                e["chair"]["section"],
                e["pitch"],
                e["start_s"],
                e["end_s"],
                Fraction(e["start_tick"], rec["ppq"]),
                Fraction(e["end_tick"] - e["start_tick"], rec["ppq"]),
            )
            for e in json.loads(commands.read_bytes())
        ]
        if Counter(rows) != Counter(ref):
            raise ValueError("Rendered schedules differ")
        data[name] = {k: measure(ref, recovered(folder / key / k, inputs)) for k in ARMS}
    means = {
        k: {m: float(np.mean([d[k][m]["f1"] for d in data.values()])) for m in METRICS}
        for k in ARMS
    }
    _write_record(
        report,
        {
            "takes": data,
            "means": means,
            "commands": len(ref),
            "representable_onsets": sum((q * PPQ).denominator == 1 for *_, q, d in ref),
            "representable_spans": sum(
                (q * PPQ).denominator == (d * PPQ).denominator == 1 for *_, q, d in ref
            ),
        },
    )
    stamp = frozen.seal()
    verify_run(Path.cwd(), out, stamp)
    print("Grade seal", stamp)
    print(*METRICS)
    for k, values in means.items():
        print(k, *[round(100 * v, 2) for v in values.values()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal")
    p.add_argument("--out", type=Path, default=Path("outputs/tern/grade"))
    p.add_argument("--forecast", type=Path, default=FIRST)
    a = p.parse_args()
    run(a.forecast, a.seal, a.out)
