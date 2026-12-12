"""Transcribe just one waveform in a fresh process. No score or catalogue lookup."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from edition.notation import Work
from edition.publish import export_data, render_all

from .audio import Spectra
from .inverse import render
from .notation import StringEdition, expression
from .notes import extract
from .players import assign

CREDIT = "Transcription of a QuartSet v1 recording, Erika Rumbold and George Tzanetakis, https://doi.org/10.5281/zenodo.15708701 · CC BY 4.0 · https://creativecommons.org/licenses/by/4.0/"


def analyze(audio, cache, players=None):
    digest = hashlib.sha256(audio.read_bytes()).hexdigest()
    f = cache / (digest + ".npz")
    if not f.exists():
        from orchestra.listen import Listener

        Listener().extract(audio, f)
    with np.load(f) as features:
        if str(features["sha256"]) != digest:
            raise ValueError("Cache mismatch")
        data = dict(features)
    spec = Spectra(audio, data["tuning"][0])
    from .revisit import pickup_context

    data = pickup_context(data, spec, cache, digest)
    notes, grid, info = extract(data, spec)
    score, assignments = assign(notes, grid, info, data, players)
    from .revisit import decorate

    decorate(score, info, spec)
    expression(score, info, data["env"])
    info["sha256"] = digest
    for m in info["player_models"]:
        if m:
            m["overtones"] = m["overtones"].tolist()
    return score, info, data["env"], spec, notes, assignments


def publish(audio, cache, out, players=None, work=None, include_sound=True):
    score, info, env, spec, notes, assignments = analyze(audio, cache, players)
    if include_sound:
        for m in info["player_models"]:
            if m:
                m["overtones"] = np.asarray(m["overtones"])
        render(spec, notes, assignments, info, out / "Audio")
        for m in info["player_models"]:
            if m:
                m["overtones"] = m["overtones"].tolist()
    ed = StringEdition(score, info, work or Work("Quartet excerpt"))
    export_data(ed, env, out)
    render_all([(ed, out)])
    print(
        info["parts"], len(info["attacks"]), ed.tempo, ed.meters, score.key, score.mode, flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--players", nargs="+")
    parser.add_argument("--cache", type=Path, default=Path("runs/strings/acoustic"))
    parser.add_argument("--no-sound", action="store_true")
    args = parser.parse_args()
    publish(args.audio, args.cache, args.output, args.players, include_sound=not args.no_sound)


if __name__ == "__main__":
    main()
