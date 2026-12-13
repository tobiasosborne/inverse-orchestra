"""Anonymous live-chamber inference. No catalogue or grading module enters this process."""

import argparse
import json
import random
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.chamber.listening import Listening
from experiments.chamber.model import load
from experiments.chamber.trajectory import chairs
from experiments.metre_rank import Model, rank
from experiments.provenance import _atomic_file, file_sha256
from experiments.sections.detect import play_level
from symphony.chamber import DIGEST, MODEL, clocks, observe, write_attacks
from symphony.score import Attack, Chair
from symphony.transcribe import edition

WEIGHTS = Path("runs/metre-rank/fit/all.npz")
WEIGHTS_SHA = "09587da4fe5b4aed8e760c99b3f0fd73708282e7c1a14e90aea80db6368473a3"
ARMS = ("original", "ranked")
SEED = 401


def dump(path, values):
    with _atomic_file(path) as f:
        f.write(
            (
                json.dumps(values, sort_keys=True, allow_nan=False, default=lambda x: x.item())
                + "\n"
            ).encode()
        )


def pitch_attacks(notes, level):
    """Use one neutral container for a pitch-only roll, with no timbre evidence."""
    values = play_level(level)
    key = Chair(8)
    return tuple(
        Attack(
            float(a),
            float(b),
            int(p),
            key,
            int(values[max(0, min(len(values) - 1, round(a * 50)))]),
            1.0,
            1.0,
            i,
        )
        for i, (a, b, p) in enumerate(notes)
    )


class PitchOnly:
    """The main experiment cannot load the section network or instrument bank."""

    def __init__(self, device):
        from beat_this.inference import Audio2Frames
        from dettato.evidence import EvidenceRepairer
        from dettato.transcriber import Transcriber

        self.device = device
        self.transcriber = Transcriber.from_pretrained(device)
        self.repair = EvidenceRepairer.from_pretrained(device)
        self.beats = Audio2Frames("weights/final0.ckpt", device=device, float16=device == "cuda")

    @torch.no_grad()
    def __call__(self, path, key, roster):
        from dettato import audio
        from dettato.grouper import retune

        if roster is not None:
            raise ValueError("Pitch-only listening cannot receive a roster")
        recording = audio.load(str(path))
        x = recording.at(16000)
        cents, strength, _, ratio = retune.ratio(x)
        y = retune.resample(x, ratio) if ratio != 1 else x
        maps, taps = self.transcriber.run(
            y,
            hop_frac=0.25,
            batch=6 if self.device == "cuda" else 2,
            taps=("hidden",),
            buf_device="cpu",
        )
        fixed, _, _ = self.repair.from_run(self.transcriber, maps, taps.pop("hidden"))
        notes = np.column_stack(
            [
                fixed["onset"] * ratio,
                np.maximum(fixed["offset"], fixed["onset"] + 0.030) * ratio,
                fixed["pitch"],
            ]
        )
        notes = notes[np.lexsort((notes[:, 2], notes[:, 0]))].astype(float)
        env = np.sqrt(np.mean(np.pad(x, (0, (-len(x)) % 320)).reshape(-1, 320) ** 2, axis=1))
        beat = np.stack(
            [t.float().cpu().numpy() for t in self.beats(recording.samples, recording.rate)]
        )
        return (
            {"notes": notes, "env": env, "beat": beat},
            pitch_attacks(notes, env),
            {
                "tuning_cents": float(cents),
                "tuning_strength": float(strength),
                "container": "pitch only",
                "view": "mono",
            },
        )


class Ensemble:
    def __init__(self, device, supplied):
        from orchestra.listen import Listener

        self.ears = Listening()
        self.reader = load(MODEL, DIGEST)
        self.supplied = supplied
        self.net = None if supplied else Listener(device)

    def __call__(self, path, key, roster):
        if self.supplied != (roster is not None):
            raise ValueError("Inconsistent information budget")
        if self.net is not None and self.ears.views.observe(path, self.net) != key:
            raise ValueError("Unrecognised observation")
        d = observe(self.ears, path, key)
        if roster is None:
            attacks, options = self.reader.anonymous(d)
            selected = sorted(options[0][0])
        else:
            attacks = dict(self.reader.proposals(d, chairs(roster), controls=False))["unisons"]
            selected = sorted(roster)
        return d, tuple(attacks), {"roster": selected, "supplied": self.supplied}


def issue(folder, method, attacks, acoustic_hash, clock, diagnostics):
    score, placement = write_attacks(attacks, clock)
    if score.attacks != attacks:
        raise ValueError("The clock changed pitch or acoustic assignments")
    receipt = edition(score, folder / method)
    dump(
        folder / f"{method}.json",
        {
            "attacks_sha256": acoustic_hash,
            "clock": clock.as_dict(),
            "musicxml": f"{method}/concert.musicxml",
            "part_map": {c.code: [c.section, c.desk] for c in score.chairs},
            "receipt": receipt,
            "placement": placement,
            "diagnostics": diagnostics,
        },
    )


def fail_remaining(folder, reason):
    ledger = folder / "attacks.json"
    if not ledger.exists():
        dump(ledger, {"attacks": [], "failure": reason})
    for arm in ARMS:
        path = folder / f"{arm}.json"
        if not path.exists():
            dump(path, {"attacks_sha256": file_sha256(ledger), "failure": reason})


def infer_one(path, key, roster, listener, ranker, folder):
    if file_sha256(path) != key or any(folder.iterdir()):
        raise ValueError("Expected new output and checksum-addressed audio")
    d, attacks, evidence = listener(path, key, roster)
    if file_sha256(path) != key:
        raise ValueError("Waveform changed during analysis")
    ledger = folder / "attacks.json"
    dump(ledger, {"attacks": [asdict(a) for a in attacks], "measurement": evidence})
    sig = file_sha256(ledger)
    seed = clocks(d, "chamber")[0]
    acoustic = {"env": d["env"], "beat": d["beat"]}
    for name in ARMS:
        try:
            diagnostics = {}
            timebase = seed
            if name == "ranked":
                selected = rank(acoustic, attacks, seed=seed, model=ranker, limit=2)
                timebase = selected[0].clock
                diagnostics = {
                    "terms": selected[0].terms,
                    "margin": selected[0].margin if len(selected) > 1 else None,
                    "pauses": [asdict(edit) for edit in selected[0].pauses],
                }
            issue(folder, name, attacks, sig, timebase, diagnostics)
        except Exception as exc:  # noqa: BLE001 - record each failed export separately
            traceback.print_exc()
            dump(folder / f"{name}.json", {"attacks_sha256": sig, "failure": repr(exc)})


def run(mode, device):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if file_sha256(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("Wrong fitted ranker")
    ranker = Model.load(WEIGHTS)
    if mode == "ungrouped":
        if MODEL.exists() or Path("weights/dettato-grouper").exists():
            raise ValueError("The pitch experiment must run without section weights")
        listener = PitchOnly(device)
    else:
        listener = Ensemble(device, mode == "supplied")
    panel = json.loads(Path("panel.json").read_bytes())
    for key, roster in sorted(panel.items()):
        start = time.monotonic()
        folder = Path("results") / key
        try:
            infer_one(Path("audio") / (key + ".wav"), key, roster, listener, ranker, folder)
        except Exception as exc:  # noqa: BLE001 - all recordings require a result
            traceback.print_exc()
            fail_remaining(folder, repr(exc))
        print(mode, key[:9], round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("ungrouped", "withheld", "supplied"))
    p.add_argument("device", choices=("cpu", "cuda"))
    args = p.parse_args()
    run(args.mode, args.device)
