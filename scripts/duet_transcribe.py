"""One anonymous WAV to two estimated stems, concert notation and performance MIDI."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf

from experiments.duet.auditory import measured
from experiments.duet.events import evidence
from experiments.duet.fusion import decode
from experiments.duet.score import arrange
from experiments.duet.separate import SR, separate

from .duet_data import ROOT, dump, sha
from .duet_listen import Listener
from .duet_publish import performance, print_score
from .duet_score import publish
from .duet_train import source


def transcribe(wav, out, pdf=True):
    from orchestra.listen import Listener as Mixture

    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new folder to keep previous estimates intact")
    out.mkdir(parents=True, exist_ok=True)
    file = ROOT / "fusion.joblib"
    if sha(file) != json.loads(file.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("Unexpected event model")
    models = joblib.load(file)
    name = sha(wav)
    mix = Mixture()
    features = out / "mixture.npz"
    mix.extract(wav, features)
    del mix
    with np.load(features) as data:
        if str(data["sha256"]) != name:
            raise ValueError("Different audio")
        direct = dict(data)
    other = Listener()
    x = source(wav)
    stems = separate(other.model, x)
    np.testing.assert_allclose(stems.sum(0), x, atol=2e-6)
    subset = {}
    for k, y in zip(("pf", "vn"), stems, strict=True):
        for label, values in other.notes(y).items():
            subset[k + "_" + label] = values
        sf.write(out / ("piano.wav" if k == "pf" else "violin.wav"), y, SR, subtype="FLOAT")
    sf.write(out / "mix.wav", x, SR, subtype="FLOAT")
    features, proposals = evidence(direct, subset, measured(stems))
    stats = [m.estimate(features) for m in models]
    events = decode(proposals, stats)
    np.savez_compressed(out / "performance.npz", events=events, stats=stats, proposals=proposals)
    performance(events, direct["env"], out / "performance.mid")
    result = publish(direct, events, out)
    if pdf:
        result.update(print_score(arrange(direct, events), out, "Violin and piano"))
    dump(
        out / "analysis.json",
        result
        | {"input": name, "separator": other.id, "fusion": sha(file), "attacks": len(events)},
    )
    print(
        f"{len(events)} performance attacks, {len(result['events'])} written notes to {out}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    transcribe(args.audio, args.out, not args.no_pdf)
