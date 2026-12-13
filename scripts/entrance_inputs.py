"""Recompute 50 Hz acoustic evidence on CPU for the signed pitch-only readings."""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256
from symphony.score import Attack, Chair

LIVE = Path("outputs/chamber-live/first")
INBOX = Path("runs/entrance/live")
WEIGHTS = Path("weights/final0.ckpt")
SOURCE = "faad28d856b72f42d7c5b27d32cf26969ae5025ecbe54284bcb4f27242633ad7"


def catalog():
    path = LIVE / "seal.json"
    if file_sha256(path) != SOURCE:
        raise ValueError("Wrong historical reader seal")
    originals = json.loads(path.read_bytes())["outputs"]
    keys = LIVE / "inputs/ungrouped.json"
    if file_sha256(keys) != originals[str(keys)]:
        raise ValueError("Changed ungrouped panel")
    index = {}
    for key in json.loads(keys.read_bytes()):
        wave = LIVE / "inputs/audio" / f"{key}.wav"
        base = LIVE / "predictions" / key / "ungrouped"
        paths = wave, base / "attacks.json", base / "original.json"
        if any(originals[str(p)] != file_sha256(p) for p in paths):
            raise ValueError(f"Original input changed for {key}")
        index[key] = paths
    return index


def read(key, source):
    _, notes, clock = source
    raw = json.loads(notes.read_bytes())["attacks"]
    attacks = tuple(Attack(**(r | {"chair": Chair(**r["chair"])})) for r in raw)
    if len({a.chair for a in attacks}) != 1:
        raise ValueError("Pitch-only attacks must share one chair")
    seed = Clock.from_dict(json.loads(clock.read_bytes())["clock"])
    with np.load(INBOX / f"{key}.npz", allow_pickle=False) as data:
        d = {k: data[k] for k in ("beat", "env")}
    return d, attacks, seed


def main():
    import torch
    from beat_this.inference import Audio2Frames

    torch.set_num_threads(5)
    torch.manual_seed(614)
    if file_sha256(WEIGHTS) != "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331":
        raise ValueError("Check local beat model")
    panel = catalog()
    job = begin_run(
        Path.cwd(),
        INBOX,
        inputs=[
            Path(__file__),
            WEIGHTS,
            LIVE / "seal.json",
            LIVE / "inputs/ungrouped.json",
            *(p for src in panel.values() for p in src),
        ],
        outputs=[INBOX / f"{key}.npz" for key in panel],
        settings={k: version(k) for k in ("torch", "beat-this", "soundfile", "numpy", "soxr")},
    )
    model = Audio2Frames(str(WEIGHTS), device="cpu", float16=False)
    for key, (path, _, _) in panel.items():
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(1)
        hop = sr // 50
        layout = np.pad(audio, (0, -len(audio) % hop)).reshape(-1, hop)
        env = np.sqrt(np.mean(layout**2, axis=1))
        beat = np.stack([x.numpy() for x in model(audio, sr)])
        with (INBOX / f"{key}.npz").open("xb") as f:
            np.savez_compressed(f, beat=beat, env=env)
        print(key[:9], "ready", flush=True)
    print("Acoustic seal", job.seal())


if __name__ == "__main__":
    main()
