"""Reproduce the quartet development, stress and transfer tests in three separate stages."""

import argparse
import csv
import hashlib
import itertools
import json
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf

from orchestra.chorale_parts import CATALOG
from orchestra.grade import counts, summarize

from .chorale_check import signature

BACH = "Bach_IchStehAnDeinerKrippe"
SOURCE = Path("runs/candidate/01_AudioAndAnnotations")
TARGET = Path("outputs/candidate")
RUN = Path("runs/chorale")
OUT = Path("outputs/chorale")
PIECES = ["Crueger_AufAufMeinHerzMitFreuden", "Drese_JesuGehVoran", "Gesius_BefiehlDuDeineWege"]
TRACKS = ["01_ob", "02_cl", "03_fho", "04_tb"]
OTHER = [
    ["01_ob", "02_cl", "03_tb", "04_tba"],
    ["01_fl", "02_cl", "03_fho", "04_tb"],
    ["01_tp", "02_cl", "03_fho", "04_tb"],
]
NAMES = {
    "ob": "Oboe",
    "cl": "Clarinet",
    "fho": "Horn",
    "tb": "Trombone",
    "tba": "Tuba",
    "fl": "Flute",
    "tp": "Trumpet",
}
IDS = {p.name: i for i, p in enumerate(CATALOG)}
STRESS = ["half_gain", "lead_in", "noise_30db"]
MODES = ["network", "network_list", "timbre", "timbre_list"]
BANK = Path("weights/chorale.npz")


def mixes():
    for i, name in enumerate(PIECES, 1):
        for label, tracks in [(str(i), TRACKS), ("alt" + str(i), OTHER[i - 1])]:
            yield label, name, tracks


def names(tracks):
    return [NAMES[k.split("_")[1]] for k in tracks]


def mix(name, tracks, dest):
    inputs = [sf.read(SOURCE / name / "tracks_normalized" / f"{k}.wav") for k in tracks]
    assert {sr for _, sr in inputs} == {44100}
    y = np.sum([a for a, _ in inputs], axis=0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest, 0.92 * y / np.max(abs(y)), 44100, subtype="PCM_24")


def references():
    """Stage only the files needed by the independent Bach grader."""
    target = TARGET / "grading"
    (target / "annotations").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE / BACH / f"{BACH}.musicxml", target / "reference.musicxml")
    for track in TRACKS:
        rel = Path("annotations") / f"{track}_notes.csv"
        shutil.copyfile(SOURCE / BACH / rel, target / rel)


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    mix(BACH, TRACKS, TARGET / "input/quartet.wav")
    for label, name, tracks in mixes():
        mix(name, tracks, RUN / f"{label}.wav")
    a, sr = sf.read(TARGET / "input/quartet.wav")
    noise = np.random.default_rng(42).standard_normal(len(a)) * np.std(a) / np.sqrt(1000)
    for name, x in zip(STRESS, [a * 0.5, np.pad(a, (round(0.257 * sr), 0)), a + noise]):
        sf.write(RUN / f"{name}.wav", x, sr, subtype="PCM_24")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases():
    yield "quartet", TARGET / "input/quartet.wav", TRACKS
    for label in STRESS:
        yield label, RUN / f"{label}.wav", TRACKS
    for label, _, tracks in mixes():
        yield label, RUN / f"{label}.wav", tracks


def infer(permutations=False):
    """No grading inputs. List mode receives the names sorted alphabetically."""
    from orchestra.chorale import decode
    from orchestra.chorale_print import musicxml

    model = None
    for label, audio, tracks in cases():
        digest = sha(audio)
        features = RUN / "acoustic" / (digest + ".npz")
        if not features.exists():
            from orchestra.listen import Listener

            if model is None:
                model = Listener()
            model.extract(audio, features)
        with np.load(features) as data:
            assert str(data["sha256"]) == digest
            d = dict(data)
        for mode in ["network"] if label in STRESS else MODES:
            if permutations and not mode.endswith("_list"):
                continue
            roster = sorted(names(tracks)) if mode.endswith("_list") else None
            bank = BANK if mode.startswith("timbre") else None
            dest = OUT / mode / label
            scorefile = dest / "score.musicxml"
            if permutations:
                with tempfile.TemporaryDirectory() as tmp:
                    test = Path(tmp) / "test.musicxml"
                    for order in itertools.permutations(roster):
                        score, info = decode(d, order, audio=audio, bank=bank)
                        musicxml(score, info, test)
                        assert test.read_bytes() == scorefile.read_bytes(), (label, mode, order)
                print(label, mode, "all input orders identical", flush=True)
                continue
            score, info = decode(d, roster, audio=audio, bank=bank)
            dest.mkdir(parents=True, exist_ok=True)
            info["sha256"] = digest
            (dest / "decisions.json").write_text(json.dumps(info, indent=2) + "\n")
            musicxml(score, info, scorefile)
            print(label, mode, info["parts"], flush=True)


def performance(root, tracks):
    events = []
    for track, name in zip(tracks, names(tracks)):
        with (root / "annotations" / (track + "_notes.csv")).open() as f:
            for row in csv.DictReader(f):
                t = float(row["TIME"])
                events.append(
                    (
                        t,
                        t + float(row["DURATION"]),
                        round(69 + 12 * np.log2(float(row["VALUE"]) / 440)),
                        IDS[name],
                    )
                )
    return np.array(events)


def meters(xml):
    out = []
    for bar in ET.parse(xml).findall("part")[0].findall("measure"):
        ts = bar.find("attributes/time")
        if ts is not None:
            meter = ts.findtext("beats") + "/" + ts.findtext("beat-type")
        out.append(meter)
    return out


def evaluate(folder, audio, tracks, ref, reference=None):
    info = json.loads((folder / "decisions.json").read_text())
    assert info["sha256"] == sha(audio)
    prediction = folder / "score.musicxml"
    expected = names(tracks)
    result = {
        "audio": info["sha256"],
        "prediction": sha(prediction),
        "parts": info["parts"],
        "expected": expected,
        "correct_lines": sum(a == b for a, b in zip(info["parts"], expected)),
        "estimated_meter": meters(prediction),
    }
    notes = info["attacks"]
    pred = np.array([(e["onset"], e["release"], e["pitch"], IDS[e["part"]]) for e in notes])
    result["pitch100ms"] = summarize(counts(ref, pred, section=False))
    result["part100ms"] = summarize(counts(ref, pred))
    if reference is None:
        grid, events = signature(TARGET / "grading/reference.musicxml", reference=True)
        g, p = signature(prediction)
        result.update(
            exact=(g == grid and p == events),
            matches=sum((events & p).values()),
            extras=sum((p - events).values()),
            grid=(g == grid),
        )
    else:
        # Alternate players can sound an octave away from the written chorale.
        # Compare the time signatures and bar count independently of pitch.
        result["written_meter"] = meters(reference)
        result["meter_and_count"] = result["written_meter"] == result["estimated_meter"]
    return result


def grade():
    refs = {label: SOURCE / name for label, name, _ in mixes()}
    results = {}
    for label, audio, tracks in cases():
        root = refs.get(label, TARGET / "grading")
        ref = performance(root, tracks)
        if label == "lead_in":
            ref[:, :2] += round(0.257 * 44100) / 44100
        xml = root / (root.name + ".musicxml") if label in refs else None
        results[label] = {}
        for mode in ["network"] if label in STRESS else MODES:
            results[label][mode] = evaluate(OUT / mode / label, audio, tracks, ref, xml)
    if (TARGET / "voices/score.musicxml").exists():
        assert sha(TARGET / "voices/score.musicxml") == results["quartet"]["network"]["prediction"]
    summary = {}
    for mode in MODES:
        rows = [results[k][mode] for k in refs]
        agg = {
            "lines": sum(r["correct_lines"] for r in rows),
            "total_lines": sum(len(r["expected"]) for r in rows),
            "correct_meter_and_count": sum(r["meter_and_count"] for r in rows),
        }
        for key in ["pitch100ms", "part100ms"]:
            agg[key] = summarize(
                [sum(r[key][k] for r in rows) for k in ["correct", "predicted", "reference"]]
            )
        summary[mode] = agg
        print(mode, agg)
    for key in ["quartet", *STRESS]:
        print(key, [(mode, row["matches"], row["exact"]) for mode, row in results[key].items()])
    (OUT / "results.json").write_text(
        json.dumps({"transfer": summary, "cases": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    steps = {
        "prepare": prepare,
        "references": references,
        "infer": infer,
        "grade": grade,
        "permutations": lambda: infer(True),
    }
    parser.add_argument("step", choices=steps)
    steps[parser.parse_args().step]()
