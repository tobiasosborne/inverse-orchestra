"""Instrument-conditioned retranscription. Inputs are the mixture and fixed models only."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from experiments.duet.separate import SR, Splitter, separate

from .duet_data import AUDIO, ROOT, rows, sha
from .duet_train import source

MODEL = ROOT / "separator" / "splitter.pt"
SPLIT = ROOT / "reheard"


class Listener:
    def __init__(self):
        from dettato.evidence import EvidenceRepairer
        from dettato.transcriber import Transcriber

        torch.set_num_threads(3)
        torch.manual_seed(401)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Splitter()
        self.id = sha(MODEL)
        if self.id != json.loads(MODEL.with_name("fit.json").read_text())["sha256"]:
            raise ValueError("Mismatched separator weights")
        self.model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()
        os.environ.setdefault("DETTATO_WEIGHTS", str(Path("weights").absolute()))
        self.transcriber = Transcriber.from_pretrained(self.device)
        self.repairer = EvidenceRepairer.from_pretrained(self.device)

    @torch.no_grad()
    def notes(self, audio):
        from dettato.grouper import retune
        from dettato.transcriber.decode import decode

        t = self.transcriber
        # Silence on both sides supplies context at a clipped boundary.
        delta, _, _, ratio = retune.ratio(audio)
        track = np.pad(audio, (SR, SR))
        tuned = retune.resample(track, ratio) if ratio != 1 else track
        maps, state = t.run(
            tuned, hop_frac=0.5, batch=5 if self.device == "cuda" else 2, taps=("hidden",)
        )
        rep, _, _ = self.repairer.from_run(t, maps, state.pop("hidden"))
        notes = np.column_stack([rep[k] for k in ("onset", "offset", "pitch", "score")])
        raw = decode(maps["onset"], maps["frame"], maps["offset"], t.hop, on_th=0.065, fr_th=0.18)
        weak = np.array(
            [
                [
                    a,
                    b,
                    p,
                    float(maps["onset"][min(len(maps["onset"]) - 1, round(a / t.hop)), p - 21]),
                ]
                for a, b, p in raw
            ]
        ).reshape(-1, 4)
        times = np.arange(0, len(audio) / SR, 0.01)
        ind = np.rint((times + 1) / ratio / t.hop).astype(int).clip(0, len(maps["frame"]) - 1)
        features = np.stack([maps[k][ind] for k in ("onset", "frame", "offset")])

        def unpad(n):
            n[:, :2] = n[:, :2] * ratio - 1
            keep = (n[:, 1] > 0.02) & (n[:, 0] < len(audio) / SR) & (n[:, 0] > -0.08)
            n[:, :2] = n[:, :2].clip(0, len(audio) / SR)
            return n[keep]

        return {
            "notes": unpad(notes),
            "weak": unpad(weak),
            "maps": np.rint(features.clip(0, 1) * 255).astype(np.uint8),
            "cents": delta,
        }

    def extract(self, wav, file):
        x = source(wav)
        stems = separate(self.model, x)
        np.testing.assert_allclose(stems.sum(0), x, atol=2e-6)
        result = {"sha256": sha(wav), "model": self.id}
        for name, y in zip(("pf", "vn"), stems, strict=True):
            for k, v in self.notes(y).items():
                result[name + "_" + k] = v
        file.parent.mkdir(exist_ok=True, parents=True)
        tmp = file.with_suffix(".pending.npz")
        np.savez_compressed(tmp, **result)
        tmp.replace(file)


def run(roles):
    listener = Listener()
    start = time.monotonic()
    for role in roles:
        for i, r in enumerate(rows(role)):
            key = r["sha256"]
            wav = AUDIO / (key + ".wav")
            if sha(wav) != key:
                raise ValueError("Unexpected mixture")
            file = SPLIT / (key + ".npz")
            if not file.exists():
                listener.extract(wav, file)
            with np.load(file) as data:
                if str(data["model"]) != listener.id or str(data["sha256"]) != key:
                    raise ValueError("Stale result")
                print(
                    role,
                    i,
                    round(time.monotonic() - start, 1),
                    len(data["pf_notes"]),
                    len(data["vn_notes"]),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=("train", "dev", "test"))
    run(parser.parse_args().roles)
