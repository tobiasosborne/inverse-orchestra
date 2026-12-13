"""Verify the sealed stereo stems and package lossless local Web Audio input."""

import base64
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile

from experiments.provenance import file_sha256

SR = 24_000
ROLES = ("solo", "orchestra", "ensemble")
_BLOCK = 4 * SR
_PCM_STEP = 256  # libsndfile returns PCM_24 as signed, left-justified int32


def sealed_outputs(folder, names):
    """Verify only the released outputs. Historical input paths remain unopened."""
    location = Path(folder)
    freeze_path = location / "freeze.json"
    seal = json.loads((location / "seal.json").read_bytes())
    if seal["format"] != 1 or seal["freeze"] != file_sha256(freeze_path):
        raise ValueError(f"Freeze does not match the release seal: {folder}")
    files = {Path(path).name: digest for path, digest in seal["outputs"].items()}
    if len(seal["outputs"]) != len(names) or files.keys() != set(names):
        raise ValueError(f"Unexpected released audio files in {folder}")
    if any(file_sha256(location / name) != wanted for name, wanted in files.items()):
        raise ValueError(f"A released audio file changed in {folder}")
    return files, json.loads(freeze_path.read_bytes())


def wave_info(path):
    info = soundfile.info(path)
    if (
        info.format not in ("WAV", "WAVEX", "RF64")
        or info.channels != 2
        or info.samplerate != SR
        or info.subtype not in ("PCM_16", "PCM_24")
        or info.frames < 1
    ):
        raise ValueError(f"Expected a stereo 24 kHz PCM WAV: {path}")
    return info


def check_stem_sum(files, frames):
    """Check that the released gain-matched stems sum to the ensemble in PCM."""
    from contextlib import ExitStack

    peak = error = 0
    with ExitStack() as stack:
        solo, orchestra, ensemble = (
            stack.enter_context(soundfile.SoundFile(files[role])) for role in ROLES
        )
        for start in range(0, frames, _BLOCK):
            size = min(_BLOCK, frames - start)
            a, b, whole = (
                f.read(size, dtype="int32").astype(np.int64) for f in (solo, orchestra, ensemble)
            )
            error = max(error, int(np.max(np.abs(a + b - whole))))
            peak = max(peak, *(int(np.max(np.abs(y))) for y in (a, b, whole)))
    if error > 3 * _PCM_STEP or peak > 0.901 * 2**31:
        raise ValueError("The released stems do not reproduce the gain-matched ensemble")
    return {"sumErrorLsb": error // _PCM_STEP, "peak": round(peak / 2**31, 6)}


def released_mix(folder, mode, digest, count):
    folder = Path(folder)
    hashes, freeze = sealed_outputs(folder, (*[role + ".wav" for role in ROLES], "render.json"))
    report = json.loads((folder / "render.json").read_bytes())
    if (
        report["mode"] != mode
        or freeze["settings"]["mode"] != mode
        or report["ledger"] != digest
        or report["notes"] != count
        or report["sample_rate"] != SR
        or not all(isfinite(report[k]) and report[k] > 0 for k in ("ratio", "common_gain"))
        or report["sha256"] != {role: hashes[role + ".wav"] for role in ROLES}
    ):
        raise ValueError("The render receipt disagrees with the selected score or audio")
    files = {role: folder / (role + ".wav") for role in ROLES}
    descriptors = [wave_info(path) for path in files.values()]
    frames = descriptors[0].frames
    if (
        any(info.frames != frames or info.subtype != "PCM_24" for info in descriptors)
        or abs(report["seconds"] - frames / SR) > 1 / SR
    ):
        raise ValueError("The released stems have different sample timelines")
    validation = check_stem_sum(files, frames)
    validation["sourceSha256"] = {role: hashes[role + ".wav"] for role in ROLES}
    return files, frames, validation, freeze


def pack_audio(source, destination, key):
    """Put exact stereo PCM in a lossless script for file:// decoding.

    A local script element can load from file:// without an XHR or fetch.
    The script only passes encoded audio bytes to the named receiver.
    """
    info = wave_info(source)
    with TemporaryDirectory(prefix="flac-", dir=destination.parent) as temp:
        compressed = Path(temp) / "audio.flac"
        with (
            soundfile.SoundFile(source) as source_file,
            soundfile.SoundFile(
                compressed,
                mode="w",
                format="FLAC",
                subtype=info.subtype,
                samplerate=SR,
                channels=2,
            ) as sink,
        ):
            for block in source_file.blocks(blocksize=_BLOCK, dtype="int32", always_2d=True):
                sink.write(block)
        if soundfile.info(compressed).frames != info.frames:
            raise ValueError("Lossless audio copy has a different frame count")
        with compressed.open("rb") as stream, destination.open("xb") as script:
            script.write(("window.voiceDeskAudio(" + json.dumps(key) + ', "').encode())
            for data in iter(lambda: stream.read(192 * 1024), b""):
                script.write(base64.b64encode(data))
            script.write(b'");\n')
    return info.frames
