"""Simultaneous controls. Only numeric waveform samples reach the estimators."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.provenance import file_sha256
from experiments.singing import PITCH_MIN
from experiments.singing.read import voiced

from .audio import prepare
from .control import CALIBRATION, notes_from_track, original, sources, stabilize
from .infer import Singer, performance
from .network import KEYS, load
from .read import posterior

CONTROLS = ("noctc", "nopiano", "cold")
CORE = ("original", "calibrated", "smooth", "frames", "path", "single", "adapted")


class Study:
    def __init__(self, bank, digest, device, *, fits=None):
        self.reader = Singer(bank, digest, device=device)
        self.paths = [bank / "model.json", *sorted(bank.glob("*.npz"))]
        self.device = device
        self.extra = {}
        if fits is not None:
            self.paths.extend([CALIBRATION, *[p for p, _ in sources()]])
            self.legacy = original(device)
            self.gates = json.loads((bank / "model.json").read_text())["controls"]
            for name, (path, sig) in sorted(fits.items()):
                self.extra[name] = load(path, sig, device)
                self.paths.append(path)

    def estimate(self, audio, sr):
        seconds = len(audio) / sr
        data = self.reader.evidence(audio, sr)
        answer = {}

        def add(name, evidence, cfg):
            out = performance(evidence, cfg, seconds)
            answer[name] = (out.pitch, out.presence, out.notes)

        def frames(name, raw, cut):
            events = notes_from_track(raw, cut)
            events[:, 1] = np.minimum(events[:, 1], seconds)
            answer[name] = (voiced(raw, cut), raw[0], events)

        cfg = self.reader.settings
        add("adapted", data, cfg)
        if hasattr(self, "legacy"):
            x, n = prepare(audio, sr)
            raw = self.legacy.track(x)["ensemble"][:, :n]
            frames("original", raw, 0.70)
            frames("calibrated", raw, self.gates["calibrated"])
            frames("smooth", stabilize(raw, self.gates["width"]), self.gates["smooth"])
            best = data[1 : KEYS + 1].argmax(0) + PITCH_MIN
            frames("frames", np.stack((1 - data[0], best)), 0.5)
            add("path", data, replace(cfg, attack=0.0))
            for name, model in [("single", self.reader.models[0]), *self.extra.items()]:
                add(name, posterior([model], x, n, self.device), cfg)
        return answer


def locked_fits(folder, lock):
    """The lock contains model hashes and no evaluation metadata."""
    if not isinstance(folder, Path):
        folder = Path(folder)
    info = json.loads(Path(lock).read_text())
    fits = {}
    for name in CONTROLS:
        path = folder / name / "singer.npz"
        digest = info["fits"][name]
        if file_sha256(path) != digest:
            raise ValueError(f"Different fitted variant for {name}")
        fits[name] = (path, digest)
    return fits
