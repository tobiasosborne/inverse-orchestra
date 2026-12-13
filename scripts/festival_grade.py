"""Post-seal metrics for three previously unread performances of known movements."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import mido
import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from orchestra.parts import PERC
from symphony.engraving import audit_midi, audit_musicxml
from symphony.score import PPQ, Score

from .concert_transfer import store
from .festival_listen import ARMS, PRIMARY
from .mahler_check import FPS, roll, spectrum, warp
from .mahler_reference_proxy import midi_roll

DIGESTS = {
    1: "39a8ba95cd0ec86158c249480e7a8018d6a88e868960ab6ae56eb90893f239a4",
    3: "f7064199806a8ea50eef77d79e47a0240fe32f50be93fa344f39296ec633e09e",
    5: "35a59329ab8f1f86ec2602bb5293b9fbddc694e512aafa00e310cb8da237f302",
}


def source(path):
    music = mido.MidiFile(path)
    notes = []
    for track in music.tracks:
        if "DRUM" in track.name.upper():
            continue
        t = 0
        for event in track:
            t += event.time
            if event.type == "note_on" and event.velocity:
                notes.append((Fraction(t, music.ticks_per_beat), event.note))
    if not notes:
        raise ValueError("MIDI realization has no pitched attacks")
    return notes


def summary(hits, predicted, reference):
    return {
        "matches": int(hits),
        "predicted": int(predicted),
        "reference": int(reference),
        "f1": float(2 * hits / max(1, predicted + reference)),
    }


def onsets(target, estimate, *, tolerance=Fraction(1, 12), center=False, scale=Fraction(1)):
    """Maximum cardinality per MIDI pitch on a line, preserving every doubled attack."""
    if tolerance < 0 or scale <= 0:
        raise ValueError("Invalid metric")

    def lanes(events, multiplier):
        start = min((t for t, _ in events), default=0) if center else 0
        result = defaultdict(list)
        for t, p in sorted(events):
            result[p].append((t - start) * multiplier)
        return result

    ref, pred = lanes(target, 1), lanes(estimate, scale)
    count = 0
    for p, r in ref.items():
        i = j = 0
        q = pred[p]
        while i < len(r) and j < len(q):
            if r[i] + tolerance < q[j]:
                i += 1
            elif q[j] + tolerance < r[i]:
                j += 1
            else:
                i += 1
                j += 1
                count += 1
    return summary(count, len(estimate), len(target))


def assess(folder, target, rolls):
    score = Score.load(folder / "ledger.json")
    audit_musicxml(score, folder / "concert.musicxml")
    audit_midi(score, folder / "score.mid")
    pitched = [(n, a) for n, a in score.rows() if a.part != PERC]
    notes = [(Fraction(n.start, PPQ), a.pitch) for n, a in pitched]
    frames = roll(
        [(score.time(n.start).item(), score.time(n.stop).item(), a.pitch) for n, a in pitched],
        len(rolls["aligned"]),
    )
    return {
        "notes": len(score.notes),
        "bars": len(score.bars),
        "unwritten": len(score.attacks) - len(score.notes),
        "quarters": str(Fraction(score.bars[-1].stop, PPQ)),
        "literal": onsets(target, notes, tolerance=Fraction(0)),
        "elapsed": onsets(target, notes),
        "centered": {
            str(k): onsets(target, notes, center=True, scale=k)
            for k in (Fraction(1, 2), Fraction(1), Fraction(2))
        },
        "frames": {
            name: summary((frames & other).sum(), frames.sum(), other.sum())
            for name, other in rolls.items()
        },
    }


def run(folder, seal, wav, out):
    inputs = verify_run(Path.cwd(), folder, seal)
    spec = folder / "freeze.json"
    cfg = json.loads(spec.read_bytes())["settings"]
    track = cfg["track"]
    if (
        cfg["readings"] != list(ARMS)
        or cfg["primary"] != PRIMARY
        or file_sha256(wav) != cfg["audio"]
    ):
        raise ValueError("Unexpected concert forecast")
    midi = Path("data/grading") / f"{track}.mid"
    if file_sha256(midi) != DIGESTS[track]:
        raise ValueError("Unknown realization")
    report = out / "grades.json"
    job = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            spec,
            folder / "seal.json",
            *inputs,
            wav,
            midi,
            "scripts/festival_listen.py",
            "scripts/mahler_check.py",
            "scripts/fetch.py",
            "scripts/mahler_reference_grade.py",
            "scripts/mahler_reference_proxy.py",
            "scripts/concert_transfer.py",
            *Path("symphony/engraving").glob("*.py"),
            "symphony/score.py",
            "orchestra/parts.py",
        ],
        outputs=[report],
        settings={"forecast": seal, "known_work": True, "metric": "elapsed", "primary": PRIMARY},
    )
    target = source(midi)
    full = midi_roll(midi)
    alignment = warp(spectrum(wav), full)
    aligned = full[alignment]
    rolls = {
        "aligned": aligned,
        "shifted": np.roll(aligned, 30 * FPS, axis=0),
        "linear": full[np.linspace(0, len(full) - 1, len(aligned)).round().astype(int)],
    }
    results = {}
    for name in ARMS:
        path = folder / "predictions" / name
        attempt = path / "attempt.json"
        if str(attempt) not in inputs:
            raise ValueError("Missing sealed attempt")
        card = json.loads(attempt.read_bytes())
        if card["audio"] != cfg["audio"] or card["method"] != name:
            raise ValueError("Inconsistent source or arm")
        if "failure" in card:
            results[name] = {"failure": card["failure"], "elapsed": summary(0, 0, len(target))}
            continue
        for k in ("ledger.json", "concert.musicxml", "score.mid", "notes.csv"):
            if inputs[str(path / k)] != card["digests"][k]:
                raise ValueError("Changed forecast")
        results[name] = assess(path, target, rolls)
        print(
            name,
            results[name]["bars"],
            results[name]["notes"],
            round(100 * results[name]["elapsed"]["f1"], 2),
            {k: round(100 * r["f1"], 2) for k, r in results[name]["frames"].items()},
            flush=True,
        )
    store(
        report,
        {
            "reference": "MIDI realization only",
            "forecast": seal,
            "primary": PRIMARY,
            "reading": results,
            "seconds": len(aligned) / FPS,
        },
    )
    signature = job.seal()
    verify_run(Path.cwd(), out, signature)
    print("Grade seal", signature)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("seal")
    p.add_argument("wav", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.folder, args.seal, args.wav, args.out)
