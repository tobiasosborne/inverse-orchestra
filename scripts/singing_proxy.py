"""Exploratory vocal diagnostics after concert predictions have been sealed.

A performance of a MIDI arrangement is an uncertain proxy. Alignment uses the
whole instrumental and vocal mixture, never a predicted voice or selected part.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mido
import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.singing import FPS as VOICE_FPS
from experiments.singing.read import METHODS, voiced
from symphony.score import Score

from .duet_data import dump
from .mahler_check import FPS, roll, spectrum, warp
from .mahler_reference_proxy import midi_roll
from .singing_infer import CUTS

SATB = {"SOPRANO", "ALTO", "TENOR", "BASS"}
PREDICTIONS = "027a83181bbf09e7f1327a74b3f80ea174e938a94774fa1e1669ec56371a1c7b"


def vocal_roll(path):
    """Keep global tempo changes and every delta tick, muting only non-vocal notes."""
    mid = mido.MidiFile(path)
    found = set()
    for tr in mid.tracks:
        label = tr.name.strip().upper()
        if label in SATB:
            if label in found:
                raise ValueError(f"Ambiguous voice label {label}")
            found.add(label)
        else:
            for i, event in enumerate(tr):
                if event.type in ("note_on", "note_off"):
                    tr[i] = mido.MetaMessage("text", time=event.time)
    if found != SATB:
        raise ValueError("Expected distinct soprano, alto, tenor and bass tracks")
    with TemporaryDirectory() as tmp:
        muted = Path(tmp) / "voices.mid"
        mid.save(muted)
        return midi_roll(muted)


def compare(pred, target):
    """One vote per pitch and time. A solo estimate can never cover a full choir."""
    if pred.shape != target.shape or pred.dtype != bool or target.dtype != bool:
        raise ValueError("Pitch rolls must have identical shape and boolean cells")
    match = pred & target
    a, b = pred.any(1), target.any(1)
    right, heard, expected = map(int, (match.sum(), pred.sum(), target.sum()))
    return {
        "matches": right,
        "estimated": heard,
        "expected": expected,
        "precision": right / max(1, heard),
        "recall": right / max(1, expected),
        "pitch_set_f1": 2 * right / max(1, heard + expected),
        "voicing_f1": 2 * int((a & b).sum()) / max(1, int(a.sum() + b.sum())),
        "sung_frame_recall": int((a & b).sum()) / max(1, int(b.sum())),
        "any_pitch_given_both": int(match.any(1).sum()) / max(1, int((a & b).sum())),
        "nonvocal_false_alarm": int((a & ~b).sum()) / max(1, int((~b).sum())),
    }


def sample(voice, n):
    """The centre of each 200 ms proxy cell on the original 25 Hz clock."""
    if voice.ndim != 1 or not np.isfinite(voice).all() or np.any((voice < 0) | (voice > 127)):
        raise ValueError("Invalid voice contour")
    if abs(n - len(voice) * FPS / VOICE_FPS) > 1:
        raise ValueError("Contour does not cover the same recording")
    indices = ((np.arange(n) + 0.5) * VOICE_FPS / FPS).astype(int)
    index = np.flatnonzero(indices < len(voice))
    pitch = np.rint(voice[indices[index]]).astype(int)
    pred = np.zeros((n, 128), bool)
    pred[index[pitch > 0], pitch[pitch > 0]] = True
    return pred


def evaluate(audio, midi, tracks, ledger, cuts):
    full, vocal = midi_roll(midi), vocal_roll(midi)
    if full.shape != vocal.shape or not vocal.any() or (vocal & ~full).any():
        raise ValueError("The voice proxy is inconsistent with the full arrangement")
    indices = warp(spectrum(audio), full)
    ref = vocal[indices]
    n = len(ref)
    targets = {
        "aligned": ref,
        "linear": vocal[np.linspace(0, len(vocal) - 1, n).round().astype(int)],
        "shift_30s": np.roll(ref, 30 * FPS, axis=0),
    }
    events = Score.load(ledger).attacks
    beds = [(a.start, a.end, a.pitch) for a in events if a.chair.section in (12, 13)]
    readings = {"orchestral_voice": roll(beds, n)}
    with np.load(tracks, allow_pickle=False) as data:
        if set(data.files) != set(METHODS):
            raise ValueError("Incomplete concert reading")
        for method in METHODS:
            readings[method] = sample(voiced(data[method], cuts[method]["cut"]), n)
    return {
        "frames": n,
        "fps": FPS,
        "proxy_vocal_frames": int(ref.any(1).sum()),
        "polyphonic_frames": int((ref.sum(1) > 1).sum()),
        "scores": {
            name: {k: compare(pred, target) for k, target in targets.items()}
            for name, pred in readings.items()
        },
    }


def grade(predictions, digest, dest):
    files = verify_run(Path.cwd(), predictions, digest)
    inputs = []
    for i in (4, 5):
        audio = Path(f"data/mahler/{i}.mp3")
        tracks = predictions / file_sha256(audio) / "tracks.npz"
        if str(tracks) not in files:
            raise ValueError("Missing sealed voice prediction")
        inputs.append(
            (
                audio,
                Path(f"data/grading/{i}.mid"),
                tracks,
                Path(f"outputs/symphony/reassigned-v2/{i}/ledger.json"),
            )
        )
    paths = [dest / f"{i}.json" for i in (4, 5)]
    record = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            Path(__file__),
            "scripts/mahler_check.py",
            "scripts/mahler_reference_proxy.py",
            "scripts/singing_infer.py",
            "experiments/singing/read.py",
            "symphony/score.py",
            CUTS,
            *(p for row in inputs for p in row),
        ],
        outputs=paths,
        settings={"concert": digest, "fps": FPS, "development_only": True},
    )
    cuts = json.loads(CUTS.read_bytes())["methods"]
    for row, path in zip(inputs, paths, strict=True):
        report = evaluate(*row, cuts)
        dump(path, report)
        print(
            path,
            {k: round(v["aligned"]["pitch_set_f1"], 4) for k, v in report["scores"].items()},
            flush=True,
        )
    seal = record.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Proxy seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inference", type=Path, default=Path("outputs/singing/concert"))
    p.add_argument("--seal", default=PREDICTIONS)
    p.add_argument("--out", type=Path, default=Path("outputs/singing/proxy"))
    args = p.parse_args()
    grade(args.inference, args.seal, args.out)
