"""Transcribe a local violin–piano recording into an engraved draft and separate performance MIDI."""

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from lxml import etree

from experiments.duet.auditory import measured
from experiments.duet.events import evidence, grouped
from experiments.duet.fusion import decode
from experiments.duet.separate import separate
from experiments.duet.write import count_events, ledger, playback, write
from experiments.metre.score import arrange
from experiments.quartet.export import validator
from experiments.reattack import refine

from .duet_data import ROOT, dump, sha
from .duet_publish import performance, print_score

END_MODEL = Path("runs/reattack/model.joblib")
FUSION = ROOT / "fusion.joblib"


def export(draft, dest, *, kraisler=False):
    """Check all voices and ties against the note ledger before issuing the draft."""
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "score.musicxml"
    write(draft, file)
    tree = etree.parse(str(file))
    if not kraisler:
        # The research writer embeds attribution for a specific benchmark recording.
        rights = tree.find("identification/rights")
        rights.getparent().remove(rights)
        tree.write(str(file), encoding="UTF-8", xml_declaration=True)
    validator().assertValid(etree.parse(str(file)))
    if count_events(file) != Counter(ledger(draft)):
        raise ValueError("Mismatched XML ledger")
    playback(draft, dest / "playback.mid")
    return file


def load_fit(path):
    if sha(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
        raise ValueError(f"Stale model {path}")
    return joblib.load(path)


def listen(wav, cache, mode):
    from orchestra.listen import Listener

    Listener().extract(wav, cache)
    with np.load(cache) as f:
        d = dict(f)
    if mode == "native":
        raw = grouped(d)
        return d, raw, raw, {}
    if mode != "fusion":
        raise ValueError("Unknown note detector")
    from .duet_listen import Listener as SourceListener
    from .duet_train import source

    detector = SourceListener()
    x = source(wav)
    stems = separate(detector.model, x)
    np.testing.assert_allclose(stems.sum(0), x, atol=2e-6)
    parts = {
        name + "_" + k: v
        for name, y in zip(("pf", "vn"), stems, strict=True)
        for k, v in detector.notes(y).items()
    }
    levels = measured(stems)
    features, candidates = evidence(d, parts, levels)
    raw = decode(candidates, [m.estimate(features) for m in load_fit(FUSION)])
    # Keep measured key-up and bow release independent of notated values.
    played = refine(load_fit(END_MODEL), raw, s=parts, levels=levels)
    np.testing.assert_array_equal(raw[:, [0, 2, 3]], played[:, [0, 2, 3]])
    return (
        d,
        raw,
        played,
        {"fusion": sha(FUSION), "boundary": sha(END_MODEL), "separator": detector.id},
    )


def transcribe(wav, dest, mode="native"):
    if mode not in ("native", "fusion"):
        raise ValueError("Unknown note detector")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Use an empty output directory to preserve previous estimates")
    key = sha(wav)
    dest.mkdir(exist_ok=True, parents=True)
    d, events, played, models = listen(wav, dest / "features.npz", mode)
    if str(d["sha256"]) != key or sha(wav) != key:
        raise ValueError("Input changed")
    if len(events) < 2:
        raise ValueError("Insufficient pitched attacks for a metrical score")
    np.savez_compressed(dest / "events.npz", sha256=key, notation=events, performance=played)
    performance(played, d["env"], dest / "performance.mid")
    draft = arrange(d, events)
    export(draft, dest)
    result = print_score(draft, dest, "Duet", external=True)
    files = (
        "features.npz",
        "events.npz",
        "performance.mid",
        "score.musicxml",
        "playback.mid",
        "score.pdf",
    )
    report = {
        "input": key,
        "detector": mode,
        "models": models,
        "performed": len(played),
        "written": len(ledger(draft)),
        "meter": draft.reading.meter,
        "bars": draft.bars.tolist(),
        "clock_seconds": draft.times.tolist(),
        "files": {k: sha(dest / k) for k in files},
        **result,
    }
    dump(dest / "audit.json", report)
    print(
        f"Played attacks {len(played)} · written notes {report['written']} · "
        f"pages {result['pages']} · warnings {len(result['warnings'])}"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--detector",
        choices=("native", "fusion"),
        default="native",
        help="Native grouping by default. Fusion also requires the trained duet and note boundary models.",
    )
    args = parser.parse_args()
    transcribe(args.audio, args.out, args.detector)
