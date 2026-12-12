"""Perform the same MIDI and oscillator draws with and without phrase variation."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from experiments.bow.analysis import RATE
from experiments.duet.concert import SEED as ROOM_SEED
from experiments.duet.concert import dry, events, room
from experiments.phrase.performance import DRAWS, SEED, render

from .bow_play import BANK, MIDI, renderer, rms
from .duet_data import dump, sha
from .phrase_data import OUT
from .phrase_fit import FILE
from .transition_fit import BANK as TRANSITIONS
from .transition_fit import load
from .transition_play import DEST as PRIOR
from .transition_play import nominal
from .wind_play import DIRECTION

DEST = OUT / "night-ferry"
CONTEXT = "148dd0ef749ac749554ca9aae3e4175bdf7e586e6f4efe239eba2869cbe225c4"


def play(midi, dest, *, study=False, seed=SEED, strength=1.0, bank=BANK):
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    torch.set_num_threads(2)
    performer = renderer()
    with np.load(bank) as f:
        players = dict(f)
    with np.load(FILE) as f:
        model = dict(f)
    rows, step = events(midi)
    plan = [(bar / 24, ratio, offset) for bar, ratio, offset in DIRECTION] if study else None
    stems, trace = dry(players, rows, step, plan)
    line = [n for n in trace if n["part"] == 0]
    if not line:
        raise ValueError("No violin part")
    score = nominal(rows, line)
    n = stems.shape[1]
    original, _ = performer.play(line, n)
    gain = rms(stems[0]) / rms(original)
    idx, ensemble = render(performer, score, line, n, load(), model, seed=seed, strength=strength)

    def mix(violin):
        x = stems.copy()
        x[0] = violin * gain
        return room(x, 1.52, ROOM_SEED + 7)

    piano = mix(0)
    # Always take draw zero. No selection by listening or comparison to the test set.
    wet = {k: mix(v[0].astype(float)) for k, v in ensemble.items()}
    solo = {k: v - piano for k, v in wet.items()}
    peak = max(abs(x).max() for x in [piano, *wet.values(), *solo.values()])
    if study:
        control = json.loads((PRIOR / "report.json").read_text())
        prior = PRIOR / "context.wav"
        if sha(prior) != CONTEXT or sha(midi) != control["midi"]:
            raise ValueError("Unexpected audition control")
        fixed = max(abs(x).max() for x in [room(stems, 1.52, ROOM_SEED + 7), mix(original), piano])
        scale = 0.89 / fixed
        for key, x in [
            ("piano", piano),
            ("context", wet["context"]),
            ("context-solo", solo["context"]),
        ]:
            data, rate = sf.read(PRIOR / (key + ".wav"))
            if rate != RATE:
                raise ValueError("Unexpected sample rate")
            np.testing.assert_allclose(x * scale, data, rtol=0, atol=5e-7)
    scale = 0.89 / max(1e-8, peak, fixed if study else 0)
    if not np.isfinite(peak) or peak * scale >= 1:
        raise ValueError("Insufficient headroom")
    dest.mkdir(exist_ok=True, parents=True)
    audio = {}
    for key, x in {"piano": piano, **wet, **{k + "-solo": v for k, v in solo.items()}}.items():
        path = dest / (key + ".wav")
        sf.write(path, x * scale, RATE, subtype="PCM_24")
        audio[key] = sha(path)
    report = {
        "midi": sha(midi),
        "player_bank": sha(bank),
        "transitions": sha(TRANSITIONS),
        "motion": sha(FILE),
        "seed": seed,
        "draw": 0,
        "draws": DRAWS,
        "strength": strength,
        "audio": audio,
        "max_peak": float(peak * scale),
        "change_from_original_master_db": float(20 * np.log10(fixed * scale / 0.89))
        if study
        else None,
        "relative_db": {
            k: float(20 * np.log10(rms(v) / rms(wet["context"]))) for k, v in wet.items()
        },
        "joins": idx.tolist(),
        "melody": [[r["pitch"], r["start"], r["hold"]] for r in line],
    }
    dump(dest / "report.json", report)
    print(len(idx), "joins", report["relative_db"], report["max_peak"], audio["phrase"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--midi", type=Path)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args()
    default = args.midi is None and args.bank == BANK
    if (not default or args.strength != 1 or args.seed != SEED) and (
        not args.out or args.out.resolve() == DEST.resolve()
    ):
        parser.error("Use --out to keep the Night Ferry comparison intact")
    play(
        args.midi or MIDI,
        args.out or DEST,
        study=default,
        seed=args.seed,
        strength=args.strength,
        bank=args.bank,
    )
