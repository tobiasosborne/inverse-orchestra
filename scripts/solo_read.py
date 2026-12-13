"""One anonymous orchestral recording to an optional monophonic solo part and ensemble."""

import argparse
import gc
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from experiments.aria.parts import panels
from experiments.aria.register import estimate
from experiments.aria.solo import METHODS, infer
from experiments.aria.vibrato import motion
from experiments.lied import Singer
from experiments.lied.audio import prepare
from experiments.lied.infer import DEFAULT
from experiments.provenance import file_sha256
from experiments.sections.views import VIEWS, Views
from symphony.movement import PRIMARY
from symphony.solo import replace_singer
from symphony.transcribe import edition

from .movement_read import analyze, dump, write_audit
from .movement_read import sources as ensemble_sources

WAV = Path("signal.wav")
DEST = Path("reading")
CACHE = Path("runs/sections/acoustic")


def sources():
    files = set(ensemble_sources())
    files.update(("scripts/solo_read.py", "symphony/solo.py"))
    for package in ("singing", "aria"):
        files.update(str(f) for f in Path("experiments", package).glob("*.py"))
    for name in ("__init__", "audio", "decode", "infer", "network", "read"):
        files.add(f"experiments/lied/{name}.py")
    files.update(str(DEFAULT / name) for name in ("model.json", "a.npz", "b.npz", "c.npz"))
    return sorted(files)


def vocal_tracks(wav, cache, key, device):
    wave, sr = sf.read(wav, always_2d=True, dtype="float32")
    seconds = len(wave) / sr
    x, count = prepare(wave, sr)
    del wave
    signals = panels([cache.load(v, key) for v in VIEWS], count)
    singer = Singer(device=device)
    versions = np.stack([m.astype(np.float16) for _, m in estimate(singer, x, 16000)]).astype(
        np.float32
    )
    if versions.shape[-1] != count:
        raise ValueError("Clock changed during resampling")
    vibrato = motion(x, count)
    result = {}
    for name, contour, notes in infer(versions, signals, vibrato, seconds):
        result[name + "_pitch"] = contour
        result[name + "_notes"] = notes
    return result


def perform(wave, key, dest, cache, device):
    if file_sha256(wave) != key:
        raise ValueError("Unexpected waveform")
    reader = analyze(wave, cache, device=device, workers=4)
    draft = reader.draft(PRIMARY)
    first = draft.score
    env = reader.pulses["env"]
    write_audit(reader.evidence.audit, dest / "evidence.json.gz")
    dump(dest / "analysis.json", draft.report)
    del reader, draft
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    tracks = vocal_tracks(wave, cache, key, device)
    if file_sha256(wave) != key:
        raise ValueError("Acoustic source changed")
    with (dest / "estimates.npz").open("xb") as f:
        np.savez_compressed(f, **tracks)
    part, ensemble, info = replace_singer(first, tracks["solo_notes"], env)
    dump(dest / "decisions.json", info)
    publications = {}
    for name, score in (("original", first), ("solo", part), ("combined", ensemble)):
        try:
            publications[name] = edition(score, dest / name)
        except Exception as exc:  # noqa: BLE001 - all three exports get a recorded disposition
            traceback.print_exc()
            publications[name] = {"failure": str(exc)}
    return {"audio": key, "methods": list(METHODS), "editions": publications}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key")
    p.add_argument("device", choices=("cpu", "cuda"))
    args = p.parse_args()
    if any(DEST.iterdir()) or any(CACHE.iterdir()):
        raise FileExistsError("Use fresh archival directories")
    result = perform(WAV, args.key, DEST, Views(), args.device)
    dump(DEST / "attempt.json", result)
