"""Only the grader opens held pitch contours or a separate concert MIDI performance."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mido
import numpy as np

from experiments.choir_read import ROLES
from experiments.choir_read.infer import PRIMARY
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.singing import FPS as TRACK_FPS
from experiments.singing import PITCH_MIN

from .choir_read_data import DATASETS, labels
from .choir_read_forecast import DEST, NAMES
from .choir_read_round import CORE, HELD, target_set
from .duet_data import dump
from .singing_data import Stem
from .singing_proxy import compare

ARIA = "3c04ce496e2104907020d86c016558d155a61caedd7c8d20d652153bd1465c95"


def set_metrics(pred, gold, fps):
    """One vote per pitch, including errors under the right voice activity."""
    if pred.ndim != 2 or len(pred) != len(gold):
        raise ValueError("Wrong set support")
    actual = gold.sum(1)
    heard = pred.sum(1)
    multi = actual >= 2
    active = actual > 0
    return {
        **compare(pred, gold),
        "seconds": len(actual) / fps,
        "true_voiced": int(active.sum()),
        "estimated_voiced": int(sum(heard > 0)),
        "reference_cardinality": np.bincount(actual).tolist(),
        "predicted_cardinality": np.bincount(heard).tolist(),
        "multi": compare(pred[multi], gold[multi]),
        "single": compare(pred[actual == 1], gold[actual == 1]),
        "exact_set_if_voiced": int((np.all(pred == gold, axis=1) & active).sum())
        / max(1, int(active.sum())),
        "wrong_cells_while_silent": int(pred[~active].sum()),
        "seconds_with_false_voice": int((heard[~active] > 0).sum()) / fps,
        "wrong_cells_while_sung": int((pred[active] & ~gold[active]).sum()),
    }


def channels(pred, truth, known):
    """Retain the four roles, counting a wrong octave or role twice."""
    out = {}
    for i, k in enumerate(ROLES):
        t = truth[i]
        p = pred[i]
        ok = known[i]
        hit = int(((p == t) & (t > 0) & ok).sum())
        a = int(((p > 0) & ok).sum())
        b = int(((t > 0) & ok).sum())
        out[k] = {"matches": hit, "expected": b, "estimated": a, "f1": 2 * hit / max(1, a + b)}
    hit, a, b = (sum(r[k] for r in out.values()) for k in ("matches", "estimated", "expected"))
    out["all"] = {"matches": hit, "expected": b, "estimated": a, "f1": 2 * hit / max(1, a + b)}
    return out


def evaluate(examples, truth, valid, lines, estimates, selection, roles):
    keep = valid & selection[:, None]
    gold = truth.transpose(0, 2, 1)[keep]
    result = {"eligible": len(gold), "available": int(sum(selection) * valid.shape[1])}
    result["methods"] = {
        k: set_metrics(v.transpose(0, 2, 1)[keep], gold, TRACK_FPS) for k, v in estimates.items()
    }
    if roles:
        actual = examples[selection].transpose(1, 0, 2)
        result["roles"] = channels(
            lines[selection].transpose(1, 0, 2), np.rint(actual), actual >= 0
        )
    return result


def held(root, seal, dest, data):
    files = verify_run(Path.cwd(), root, seal)
    audio = json.loads((root / "freeze.json").read_text())["settings"]["data"]
    verified = verify_run(Path.cwd(), data, audio)
    cases = data / "cases.json"
    if str(cases) not in verified:
        raise ValueError("Unbound test schedule")
    rows = json.loads(cases.read_text())
    answers = [Stem(**x).curve for r in rows for x in r["stems"] if x]
    inputs = [
        *map(Path, files),
        root / "seal.json",
        data / "seal.json",
        cases,
        *answers,
        *(
            Path("scripts") / (k + ".py")
            for k in (
                "choir_read_data",
                "choir_read_grade",
                "choir_read_round",
                "singing_data",
                "singing_proxy",
                "duet_data",
            )
        ),
        Path("experiments/singing/__init__.py"),
    ]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "report.json"],
        settings={"prediction": seal, "timebase_hz": TRACK_FPS, "primary": PRIMARY},
    )
    examples = np.stack([labels(r) for r in rows])
    truth, valid = target_set(examples)
    with np.load(root / "predictions.npz", allow_pickle=False) as datafile:
        lines = datafile["lines"]
        estimates = {k: datafile[k] for k in datafile if k != "lines"}
    estimates["shift"] = np.roll(estimates[PRIMARY], 2 * TRACK_FPS, axis=2)
    kinds = np.asarray([r["kind"] for r in rows])
    groups = np.asarray([r["group"] for r in rows])
    summary = {}
    for name in sorted(set(kinds)):
        selection = kinds == name
        run = evaluate(examples, truth, valid, lines, estimates, selection, name in CORE)
        pieces = {
            g: evaluate(
                examples, truth, valid, lines, estimates, selection & (groups == g), name in CORE
            )
            for g in sorted(set(groups[selection]))
        }
        summary[name] = {
            "clips": int(selection.sum()),
            "pooled": run,
            "groups": pieces,
            "macro": {
                k: float(np.mean([p["methods"][k]["pitch_set_f1"] for p in pieces.values()]))
                for k in estimates
            },
        }
    dump(dest / "report.json", summary)
    h = trial.seal()
    verify_run(Path.cwd(), dest, h)
    print("Held grade", h)
    for k, item in summary.items():
        scores = item["pooled"]["methods"]
        print(
            k,
            item["clips"],
            item["pooled"]["eligible"],
            *[
                round(
                    scores[m]["nonvocal_false_alarm"]
                    if k == "orchestra"
                    else scores[m]["pitch_set_f1"],
                    4,
                )
                for m in (PRIMARY, "solo", "raw", "votes", "choir", "equal_votes", "wide", "strict")
            ],
        )


def split_proxy(path, dest):
    """Preserve every delta tick and tempo event, muting the three other parts."""
    from .mahler_reference_proxy import midi_roll

    parts = []
    for role in NAMES:
        midi = mido.MidiFile(path)
        matches = 0
        for tr in midi.tracks:
            if tr.name.strip().upper() == role.upper():
                matches += 1
                continue
            for i, msg in enumerate(tr):
                if msg.type in ("note_on", "note_off"):
                    tr[i] = mido.MetaMessage("text", time=msg.time)
        if matches != 1:
            raise ValueError("Ambiguous role")
        with TemporaryDirectory(dir=dest) as tmp:
            sample = Path(tmp) / "part.mid"
            midi.save(sample)
            parts.append(midi_roll(sample))
    return np.stack(parts)


def sample_set(contour, n, fps):
    ids = ((np.arange(n) + 0.5) * TRACK_FPS / fps).astype(int)
    valid = ids < contour.shape[1]
    result = np.zeros((n, 128), bool)
    result[valid, PITCH_MIN : PITCH_MIN + contour.shape[0]] = contour[:, ids[valid]].T
    return result


def concert(root, seal, dest, audio, midi):
    # No answer content is read until all original inputs and predictions verify.
    files = verify_run(Path.cwd(), root, seal)
    from .mahler_check import FPS, spectrum, warp
    from .mahler_reference_proxy import midi_roll
    from .singing_proxy import sample, vocal_roll

    key = file_sha256(audio)
    pred = root / "predictions" / key / "evidence.npz"
    if str(pred) not in files:
        raise ValueError("Not a sealed forecast for this audio")
    original = Path("outputs/aria/first")
    old = original / "estimates" / (key + ".npz")
    previous = original / "seal.json"
    if (
        file_sha256(previous) != ARIA
        or file_sha256(old) != json.loads(previous.read_text())["outputs"][str(old)]
    ):
        raise ValueError("Different solo control")
    inputs = [
        audio,
        midi,
        root / "seal.json",
        *map(Path, files),
        previous,
        old,
        *(
            Path("scripts") / (name + ".py")
            for name in (
                "choir_read_grade",
                "choir_read_forecast",
                "duet_data",
                "aria_proxy",
                "singing_proxy",
                "mahler_check",
                "mahler_reference_proxy",
            )
        ),
        Path("experiments/singing/__init__.py"),
    ]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "report.json"],
        settings={
            "prediction": seal,
            "primary": PRIMARY,
            "timebase_hz": FPS,
            "development": True,
            "solo_control": ARIA,
        },
    )
    # This is the same full-mixture warp as aria_proxy, shared by every arm and section.
    full = midi_roll(midi)
    vocals = vocal_roll(midi)
    idx = warp(spectrum(audio), full)
    gold = vocals[idx]
    actual = split_proxy(midi, dest)[:, idx]
    if not np.array_equal(actual.any(axis=0), gold):
        raise ValueError("Isolated voice tracks disagree with aggregate proxy")
    with np.load(pred, allow_pickle=False) as material:
        methods = {
            k: sample_set(material[k], len(gold), FPS)
            for k in material
            if k not in ("lines", "events")
        }
        assigned = np.stack([sample(x, len(gold)) for x in material["lines"]])
        note_count = len(material["events"])
    if not np.array_equal(assigned.any(axis=0), methods[PRIMARY]):
        raise ValueError("Sampled role and aggregate pitches disagree")
    with np.load(old, allow_pickle=False) as previous:
        saved = sample(previous["solo_pitch"], len(gold))
    methods["archived_solo"] = saved
    scores = {name: set_metrics(prediction, gold, FPS) for name, prediction in methods.items()}
    shift = {
        name: compare(prediction, np.roll(gold, FPS * 30, axis=0))
        for name, prediction in methods.items()
    }
    linear = vocals[np.rint(np.linspace(0, len(vocals) - 1, len(gold))).astype(int)]
    sections = {name: compare(p, r) for name, p, r in zip(ROLES, assigned, actual, strict=True)}
    sections["all"] = compare(assigned.reshape(-1, 128), actual.reshape(-1, 128))
    report = {
        "metrics": scores,
        "shift": shift,
        "roles": sections,
        "events": note_count,
        "solo_disagreements": int((methods["solo"] != saved).any(1).sum()),
        "linear": {name: compare(p, linear) for name, p in methods.items()},
    }
    dump(dest / "report.json", report)
    h = trial.seal()
    verify_run(Path.cwd(), dest, h)
    print("Concert grade", h)
    for name, v in scores.items():
        print(
            name,
            v["matches"],
            v["estimated"],
            v["expected"],
            *[
                round(v[k], 4)
                for k in (
                    "pitch_set_f1",
                    "precision",
                    "recall",
                    "voicing_f1",
                    "nonvocal_false_alarm",
                )
            ],
            round(v["multi"]["pitch_set_f1"], 4),
            round(shift[name]["pitch_set_f1"], 4),
        )
    print("Role F1", {k: round(v["pitch_set_f1"], 4) for k, v in sections.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("held", "concert"))
    p.add_argument("seal")
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--data", type=Path, default=DATASETS / "test")
    p.add_argument("--audio", type=Path, default=Path("data/mahler/5.mp3"))
    p.add_argument("--midi", type=Path, default=Path("data/grading/5.mid"))
    args = p.parse_args()
    root = args.root or (HELD if args.stage == "held" else DEST)
    dest = args.out or root / "grade"
    if args.stage == "held":
        held(root, args.seal, dest, args.data)
    else:
        concert(root, args.seal, dest, args.audio, args.midi)
