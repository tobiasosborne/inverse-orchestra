"""Waveform -> note lattice and rhythmic evidence. No score input."""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from beat_this.inference import Audio2Frames
from dettato import Dettato, audio
from dettato.grouper import retune
from dettato.grouper.core import _Song
from dettato.grouper.decode import decode as cluster
from dettato.grouper.instruments import INSTRUMENTS, K
from dettato.transcriber.decode import decode as peaks


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lattice(maps, rep, hop):
    """Retain low-salience peaks for an orchestral classifier to reconsider."""
    fixed = np.column_stack([rep["onset"], rep["offset"], rep["pitch"], rep["score"]])
    proposals = peaks(maps["onset"], maps["frame"], maps["offset"], hop, on_th=0.075, fr_th=0.24)
    known = {p: fixed[fixed[:, 2] == p, 0] for p in range(21, 109)}
    rows = [(*r, 0.0) for r in proposals if not np.any(abs(known[r[2]] - r[0]) < 0.075)]
    all_rows = np.vstack((fixed, np.asarray(rows).reshape(-1, 4)))
    all_rows[:, 1] = np.maximum(all_rows[:, 1], all_rows[:, 0] + 0.03)
    return all_rows[np.lexsort((all_rows[:, 2], all_rows[:, 0]))]


class Listener:
    def __init__(self, device=None):
        torch.set_num_threads(4)
        torch.manual_seed(401)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if Path("weights/dettato").exists():
            os.environ.setdefault("DETTATO_WEIGHTS", str(Path("weights").absolute()))
        self.net = Dettato.from_pretrained(self.device)
        beatpath = "weights/final0.ckpt"
        self.beats = Audio2Frames(
            beatpath if Path(beatpath).exists() else "final0",
            device=self.device,
            float16=self.device == "cuda",
        )

    @torch.no_grad()
    def pitched(self, x, tuning):
        net = self.net
        g, t = net.grouper, net.transcriber
        r = tuning[-1]
        y = retune.resample(x, r) if r != 1 else x
        maps, taps, sub = t.run(
            y,
            hop_frac=0.25,
            batch=6 if self.device == "cuda" else 2,
            taps=("hidden",),
            sub_hop_frac=0.5,
            sub_taps=("hidden", "stem"),
        )
        rep, _, _ = net.repairer.from_run(t, maps, taps.pop("hidden"))
        rows = lattice(maps, rep, t.hop)
        if not len(rows):
            return {}
        # Baseline uses the unexpanded, repaired candidate list.
        m0, f0, s0 = g.features_from_run(*sub, rows[rows[:, 3] > 0, :3], t)
        base = []
        if len(m0):
            pred = g.predict(_Song(y, m0, f0, s0))
            on, off, pitch = m0[:, :3].T.astype(float)
            groups = cluster(pred, (on, off, pitch), g.th, **g.params)
            for track in g._tracks(on * r, off * r, pitch, m0[:, 4], groups):
                base += [[a, b, p, track["program"]] for a, b, p, _ in track["notes"]]
        meta, feat, sc = g.features_from_run(*sub, rows[:, :3], t)
        pred = g.predict(_Song(y, meta, feat, sc))
        # Pitched-lane evidence immediately before, under and after the attack.
        fr = (meta[:, 0] / t.hop).round().astype(int)[:, None]
        lane = (meta[:, 2].astype(int) - 21)[:, None]
        idx = np.clip(fr + np.array([-6, -3, -1, 0, 1, 3, 6, 12]), 0, len(maps["onset"]) - 1)
        shape = np.column_stack([maps[k][idx, lane] for k in ("frame", "onset", "offset")])
        meta[:, :2] *= r
        return {
            "meta": meta,
            "prob": pred["probs"],
            "hidden": pred["h"],
            "emb": pred["emb"],
            "shape": shape,
            "repair": rows[:, 3],
            "base": np.array(base).reshape(-1, 4),
        }

    def extract(self, path, dest):
        start = time.monotonic()
        rec = audio.load(str(path))
        x = rec.at(16000)
        if len(x) < 3200:
            raise ValueError("Need at least 0.2 s of audio")
        tuning = retune.ratio(x)
        beat = np.stack(
            [z.detach().float().cpu().numpy() for z in self.beats(rec.samples, rec.rate)]
        )
        # Excise context at seams by onset ownership. No cut at the core boundary
        # for offsets. Keep GPU memory independent of movement length.
        pieces, drum = [], []
        for lo in range(0, len(x), 16000 * 144):
            stop = min(lo + 16000 * 144, len(x))
            a, b = max(0, lo - 16000 * 12), min(len(x), stop + 16000 * 12)
            part = self.pitched(x[a:b], tuning)
            if part:
                for k in ("meta", "base"):
                    part[k][:, :2] += a / 16000
                for k in ("base", "meta"):
                    mask = (part[k][:, 0] >= lo / 16000) & (part[k][:, 0] < stop / 16000)
                    for key in part:
                        if (key == "base") == (k == "base"):
                            part[key] = part[key][mask]
                pieces.append(part)
            if rec.rate >= 40000:
                hits = self.net.drums.transcribe(
                    rec.samples[a * rec.rate // 16000 : b * rec.rate // 16000], rec.rate
                )
                if self.net.drums.last_info["model"] == "orchestral":
                    drum.extend(
                        (h["onset"] + a / 16000, h["pitch"], h["velocity"])
                        for h in hits
                        if lo / 16000 <= h["onset"] + a / 16000 < stop / 16000
                    )
            print(
                path,
                round(stop / 16000, 2),
                "/",
                round(rec.seconds, 2),
                round(time.monotonic() - start, 1),
                "seconds elapsed",
                flush=True,
            )
        if pieces:
            result = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
        else:
            result = {
                "meta": np.zeros((0, 12)),
                "prob": np.zeros((0, K)),
                "hidden": np.zeros((0, 176)),
                "emb": np.zeros((0, 32)),
                "shape": np.zeros((0, 24)),
                "repair": np.zeros(0),
                "base": np.zeros((0, 4)),
            }
        env = np.sqrt(np.mean(np.pad(x, (0, (-len(x)) % 320)).reshape(-1, 320) ** 2, axis=1))
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest,
            **result,
            beat=beat,
            env=env,
            drum=np.array(drum).reshape(-1, 3),
            tuning=tuning,
            seconds=rec.seconds,
            sha256=sha(path),
            instruments=INSTRUMENTS,
        )
        print(
            dest,
            "candidates",
            len(result["meta"]),
            "base",
            len(result["base"]),
            "tuning",
            tuning,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("runs/audio"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    model = Listener(args.device)
    for path in args.audio:
        dest = args.output / (path.stem + ".npz")
        if dest.exists() and str(np.load(dest)["sha256"]) == sha(path):
            continue
        model.extract(path, dest)


if __name__ == "__main__":
    main()
