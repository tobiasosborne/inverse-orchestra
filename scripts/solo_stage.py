"""Fit compact musical controls once and replay a wordless singer without the concert."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.cantabile import Cantabile
from experiments.cantabile.play import DEFAULT
from experiments.colours import Colours
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.soloist.colour import RATE, fit
from experiments.soloist.play import SR, render
from symphony.score import Score
from symphony.solo import VOCAL

from .colours_render import BANK, BANK_SEAL, validated_bank
from .duet_data import dump

FIRST = Path("outputs/aria/editions")
SEALS = {
    "amsterdam": "6f84756977c8b437747c3a230a0d22313f4f82e07acf021ec993eb00711d80fb",
    "dupage": "7cfc971d373d9efa3d99ed53eb96aa0c3a5739528f9ea7e0af12713c24efb534",
}
CONCERT = {
    "amsterdam": Path("runs/aria/concert/performance.wav"),
    "dupage": Path("data/mahler/4.mp3"),
}
OUTPUT = Path("outputs/aria/audio")


def code():
    return [
        Path(__file__),
        "scripts/duet_data.py",
        "scripts/colours_render.py",
        "symphony/score.py",
        "symphony/solo.py",
        "orchestra/parts.py",
        *(
            p
            for name in (
                "experiments/cantabile",
                "experiments/colours",
                "experiments/library",
                "experiments/soloist",
                "symphony/performance",
            )
            for p in Path(name).glob("*.py")
        ),
    ]


def fit_take(name, dest):
    import soxr

    base = FIRST / name
    wave = CONCERT[name]
    outputs = verify_run(Path.cwd(), base, SEALS[name])
    ledger = base / "combined/ledger.json"
    frozen = json.loads((base / "freeze.json").read_bytes())
    if file_sha256(wave) != frozen["settings"]["audio"] or str(ledger) not in outputs:
        raise ValueError("Wrong vocal forecast or input")
    record = begin_run(
        Path.cwd(),
        dest,
        inputs=[*code(), DEFAULT, ledger, wave, base / "seal.json"],
        outputs=[dest / "controls.json"],
        settings={"pitch_source": SEALS[name], "role": "A"},
    )
    roster = Score.load(ledger)
    events = [a for a in roster.attacks if a.part in VOCAL]
    # Stream long high-rate archive files in speech-band mono. Do not
    # preserve clips, phase traces, lyrics or any measured residual.
    with sf.SoundFile(wave) as f:
        resampler = soxr.ResampleStream(f.samplerate, RATE, 1, dtype="float32")
        x = np.concatenate(
            [
                resampler.resample_chunk(a.mean(axis=1), last=f.tell() == f.frames)
                for a in f.blocks(blocksize=f.samplerate * 6, always_2d=True, dtype="float32")
            ]
        )
    data = fit(Cantabile(), events, x, "A")
    data.update(ledger_sha256=file_sha256(ledger), source="estimated vocal part")
    dump(dest / "controls.json", data)
    sig = record.seal()
    verify_run(Path.cwd(), dest, sig)
    print("Vowel session", file_sha256(dest / "controls.json"), "seal", sig, flush=True)
    return file_sha256(dest / "controls.json")


def perform(ledger, dest, mode, *, controls=None, digest=None):
    """The renderer depends only on notes, synthesis banks and optional bounded controls."""
    source = [*code(), *validated_bank(BANK, BANK_SEAL), DEFAULT, ledger]
    session = None
    if mode == "performance":
        if controls is None or file_sha256(controls) != digest:
            raise ValueError("Wrong performance controls")
        session = json.loads(controls.read_bytes())
        if file_sha256(ledger) != session["ledger_sha256"]:
            raise ValueError("Session belongs to a different score")
        source.append(controls)
    record = begin_run(
        Path.cwd(),
        dest,
        inputs=source,
        outputs=[dest / p for p in ("ensemble.wav", "solo.wav", "orchestra.wav", "render.json")],
        settings={"mode": mode, "seed": 785, "version": 1},
    )
    signals, report = render(Score.load(ledger), Cantabile(), Colours(), mode, session)
    for k, y in signals.items():
        if not np.isfinite(y).all() or abs(y).max() > 0.901:
            raise ValueError("Invalid concert mix")
        sf.write(dest / (k + ".wav"), y, SR, subtype="PCM_24")
    report.update(
        ledger=file_sha256(ledger), sha256={k: file_sha256(dest / (k + ".wav")) for k in signals}
    )
    a, b, c = (
        sf.read(dest / (name + ".wav"), dtype="float32")[0]
        for name in ("ensemble", "solo", "orchestra")
    )
    if abs(a - b - c).max() > 1.0e-6:
        raise ValueError("Published stems do not reproduce the mix")
    dump(dest / "render.json", report)
    sig = record.seal()
    verify_run(Path.cwd(), dest, sig)
    print(mode, report["notes"], round(report["seconds"], 2), "seal", sig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    study = cmd.add_parser("fit")
    study.add_argument("take", choices=SEALS)
    play = cmd.add_parser("render")
    play.add_argument("ledger", type=Path)
    play.add_argument("--out", required=True, type=Path)
    play.add_argument("--controls", type=Path)
    play.add_argument("--digest")
    a = p.parse_args()
    if a.action == "fit":
        fit_take(a.take, OUTPUT / a.take / "fit")
    else:
        if bool(a.digest) != bool(a.controls):
            p.error("Supply controls and their digest as a pair")
        perform(
            a.ledger,
            a.out,
            "performance" if a.controls else "readback",
            controls=a.controls,
            digest=a.digest,
        )
