"""Secondary frozen SATB forecast on one waveform and its five isolated views.

The parent archives execute_once's fresh destination as an output directory.
Only grade() uses the known work's separate MIDI, after verifying that seal.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run

AUDIO = Path("inbox/performance.wav")
OUTPUT = Path("reading")
CONFIG = Path("runs/choir-read/calibration/config.json")
DIGEST = "2a3606f1b7e05307ad5ddf924fd916d406d858c2b391f3be5807a73484152649"
NAMES = ("mix", "left", "right", "down", "up")
PRIMARY = "fused"
METHODS = (PRIMARY, "solo", "raw", "equal_votes")
TRACK_FPS = 25


def sources():
    """Literal allowlist, independent of other files in these directories."""
    packages = {
        "aria": ("__init__", "parts", "register", "solo"),
        "choir_read": ("__init__", "model", "read", "decode", "infer"),
        "lied": ("__init__", "audio", "decode", "infer", "network", "read"),
        "singing": ("__init__", "network"),
        "provenance": ("__init__",),
    }
    return sorted(
        [
            "scripts/festival_choir.py",
            "experiments/__init__.py",
            *(
                f"experiments/{family}/{name}.py"
                for family, names in packages.items()
                for name in names
            ),
            str(CONFIG),
            "runs/choir-read/fit/net.npz",
            "runs/choir-read/ensemble/net.npz",
            *(f"runs/lied/bank/{f}" for f in ("model.json", "a.npz", "b.npz", "c.npz")),
        ]
    )


def host_sources():
    """Additional host code. Detector weights belong to the upstream producer."""
    return sorted(
        [
            "scripts/anonymous_audio.py",
            "experiments/sections/__init__.py",
            "experiments/sections/views.py",
            "experiments/provenance/cache.py",
            "orchestra/listen.py",
            "scripts/models.sha256",
            "scripts/singing_proxy.py",
            "scripts/mahler_check.py",
            "scripts/mahler_reference_proxy.py",
        ]
    )


def _dump(path, doc):
    with path.open("x") as stream:
        json.dump(doc, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")


def _panels(key, digests, count):
    from experiments.aria.parts import panels

    total = None
    available = 0
    for name, digest in zip(NAMES, digests, strict=True):
        source = Path("views") / (name + ".npz")
        if file_sha256(source) != digest:
            raise ValueError("Changed acoustic input")
        with np.load(source, allow_pickle=False) as data:
            if str(data["sha256"]) != key:
                raise ValueError("Wrong audio view")
            block = {k: data[k] for k in ("meta", "instruments", "prob", "repair")}
        if len(block["meta"]):
            observed = panels([block], count)
            total = observed if total is None else total + observed
            available += 1
    if not available:
        raise ValueError("No acoustic support in the supplied views")
    return total / available


def _worker(key, device, digests):
    import soundfile as sf
    import torch

    from experiments.aria.register import estimate
    from experiments.aria.solo import infer
    from experiments.choir_read.infer import noteset, open_config, reader, transcribe
    from experiments.lied import Singer

    source = AUDIO if AUDIO.is_file() else AUDIO.with_suffix(".mp3")
    if any(OUTPUT.iterdir()) or file_sha256(source) != key:
        raise ValueError("Unexpected waveform or previous output")
    torch.set_num_threads(2)
    torch.manual_seed(401)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.095)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    config = open_config(CONFIG, DIGEST)
    if config["cuts"][PRIMARY] != 0.30:
        raise ValueError("Changed first-reader cutoff")
    wave, sr = sf.read(source, dtype="float32", always_2d=True)
    count = (len(wave) * TRACK_FPS + sr - 1) // sr
    parts = _panels(key, digests, count)
    # Recreate the six register views, including the original float16 archive roundtrip.
    singer = Singer(device=device)
    versions = np.stack([m.astype(np.float16) for _, m in estimate(singer, wave, sr)]).astype(
        np.float32
    )
    _, solo, _ = next(
        infer(versions, parts, np.zeros_like(parts[0]), len(wave) / sr, methods=("solo",))
    )
    band = np.sqrt(versions[:, 0].max(axis=0) * versions[:, 0].mean(axis=0))
    del singer, versions
    out = transcribe(reader(config, device), wave, sr, parts, band, solo, config["cuts"])
    if not np.array_equal(noteset(out["lines"]), out[PRIMARY]):
        raise ValueError("Lost pitches during role allocation")
    path = OUTPUT / "evidence.npz"
    with path.open("xb") as file:
        np.savez_compressed(file, **{k: out[k] for k in (*METHODS, "lines", "events")})
    _dump(
        OUTPUT / "attempt.json",
        {
            "audio": key,
            "config": DIGEST,
            "frames": count,
            "timebase_hz": TRACK_FPS,
            "methods": METHODS,
            "primary": PRIMARY,
            "events": len(out["events"]),
            "evidence": file_sha256(path),
            "views": dict(zip(NAMES, digests, strict=True)),
            "cells": {k: int(out[k].sum()) for k in METHODS},
        },
    )


def _relative(path):
    path = Path(path)
    return path.relative_to(Path.cwd()) if path.is_absolute() else path


def execute_once(wav, cache_dir, dest, files, device, key):
    """Use only the five validated files for this key, never a cache directory mount."""
    from experiments.sections.views import VIEWS, Views

    from .anonymous_audio import execute

    wav, cache_dir, dest = map(_relative, (wav, cache_dir, dest))
    if files != sources() or device not in ("cpu", "cuda") or file_sha256(wav) != key:
        raise ValueError("Wrong frozen worker inputs")
    if tuple(v.name for v in VIEWS) != NAMES:
        raise ValueError("Changed view order")
    cache = Views(directory=cache_dir)
    # libsndfile needs the MP3 suffix to replay the prior development capture.
    name = AUDIO.with_suffix(".mp3") if wav.suffix.lower() == ".mp3" else AUDIO
    read = {str(name): wav}
    hashes = []
    for view in VIEWS:
        path = cache.path(view, key)
        digest = file_sha256(path)
        # Revalidate the cache identity, array fingerprints and waveform key.
        cache.load(view, key)
        hashes.append(digest)
        read[f"views/{view.name}.npz"] = path
    dest.mkdir(parents=True, exist_ok=True)
    execute(
        Path.cwd(),
        files,
        read=read,
        write={str(OUTPUT): dest},
        module="scripts.festival_choir",
        args=("worker", key, device, *hashes),
        cuda=device == "cuda",
    )
    report = json.loads((dest / "attempt.json").read_text())
    if (
        file_sha256(wav) != key
        or report["audio"] != key
        or report["config"] != DIGEST
        or report["views"] != dict(zip(NAMES, hashes, strict=True))
        or report["evidence"] != file_sha256(dest / "evidence.npz")
    ):
        raise ValueError("Unverifiable secondary forecast")
    return report


def sample_set(contour, n, fps):
    """Direct pitch-set counterpart of singing_proxy.sample."""
    from experiments.singing import PITCH_MAX, PITCH_MIN

    if (
        contour.dtype != bool
        or contour.ndim != 2
        or contour.shape[0] != PITCH_MAX - PITCH_MIN + 1
        or abs(n - contour.shape[1] * fps / TRACK_FPS) > 1
        or np.any(contour.sum(axis=0) > 4)
    ):
        raise ValueError("Incompatible pitch-set prediction")
    ids = ((np.arange(n) + 0.5) * TRACK_FPS / fps).astype(int)
    valid = ids < contour.shape[1]
    result = np.zeros((n, 128), bool)
    result[valid, PITCH_MIN : PITCH_MAX + 1] = contour[:, ids[valid]].T
    return result


def grade(root, seal, wav, dest, out):
    """Host only. Verify the containing forecast before opening the proxy."""
    root, wav, dest, out = map(_relative, (root, wav, dest, out))
    signed = verify_run(Path.cwd(), root, seal)
    path = dest / "evidence.npz"
    attempt = dest / "attempt.json"
    if not {str(path), str(attempt)} <= signed.keys():
        raise ValueError("Incomplete sealed choir predictions")
    record = json.loads(attempt.read_text())
    if (
        record.get("audio") != file_sha256(wav)
        or record.get("config") != DIGEST
        or record.get("primary") != PRIMARY
        or record.get("methods") != list(METHODS)
        or record.get("evidence") != signed[str(path)]
    ):
        raise ValueError("Different input or secondary forecast")
    from .mahler_check import FPS, spectrum, warp
    from .mahler_reference_proxy import midi_roll
    from .singing_proxy import compare, vocal_roll

    midi = Path("data/grading/5.mid")
    if file_sha256(midi) != "35a59329ab8f1f86ec2602bb5293b9fbddc694e512aafa00e310cb8da237f302":
        raise ValueError("Unexpected proxy")
    target = out / "report.json"
    trial = begin_run(
        Path.cwd(),
        out,
        inputs=[
            root / "seal.json",
            attempt,
            path,
            wav,
            midi,
            "scripts/festival_choir.py",
            *host_sources(),
            "experiments/singing/__init__.py",
        ],
        outputs=[target],
        settings={"forecast": seal, "primary": PRIMARY, "rate": FPS},
    )
    # One full-mixture warp. Never align a voice estimate to its answer.
    reference = midi_roll(midi)
    index = warp(spectrum(wav), reference)
    voices = vocal_roll(midi)
    n = len(index)
    expected = voices[index]
    shifted = np.roll(expected, 30 * FPS, axis=0)
    linear = voices[np.linspace(0, len(voices) - 1, n).round().astype(int)]
    multi = expected.sum(1) >= 2
    scores = {}
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {*METHODS, "lines", "events"}:
            raise ValueError("Incomplete control predictions")
        for method in METHODS:
            y = sample_set(data[method], n, FPS)
            scores[method] = {
                "aligned": compare(y, expected),
                "shifted": compare(y, shifted),
                "linear": compare(y, linear),
                "multi": compare(y[multi], expected[multi]),
            }
    _dump(
        target, {"frames": n, "primary": PRIMARY, "events": record["events"], "comparisons": scores}
    )
    digest = trial.seal()
    verify_run(Path.cwd(), out, digest)
    print(
        "SATB proxy",
        digest,
        {k: round(s["aligned"]["pitch_set_f1"], 4) for k, s in scores.items()},
        flush=True,
    )
    return digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("key")
    worker.add_argument("device", choices=("cpu", "cuda"))
    worker.add_argument("hashes", nargs=len(NAMES))
    check = sub.add_parser("grade")
    for name in ("root", "seal", "wav", "dest", "out"):
        check.add_argument(name)
    args = p.parse_args()
    if args.action == "worker":
        _worker(args.key, args.device, args.hashes)
    else:
        grade(args.root, args.seal, args.wav, args.dest, args.out)
