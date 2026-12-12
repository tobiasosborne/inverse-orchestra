"""Render a concert-pitch performance JSON with a standalone bank."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

from experiments.library import Library, Note, Player


def impulse(sr):
    """Short, decorrelated synthetic hall returns. The instruments themselves stay dry."""
    t = np.arange(round(sr * 1.65)) / sr
    rng = np.random.default_rng(411)
    low_pass = butter(2, 0.43, output="sos")
    noise = sosfilt(low_pass, rng.standard_normal((len(t), 2)), axis=0)
    late = noise * (np.exp(-5.1 * t) * np.clip((t - 0.035) / 0.06, 0, 1))[:, None]
    late /= np.maximum(1e-8, np.linalg.norm(late, axis=0))
    for channel, times in enumerate(((0.018, 0.044, 0.061), (0.023, 0.039, 0.069))):
        for lag, level in zip(times, (0.38, -0.24, 0.15), strict=True):
            late[round(lag * sr), channel] += level
    return late.astype(np.float32)


def stereo(stems, pan, sr, room):
    if not stems or not 0 <= room <= 1:
        raise ValueError("Expected at least one player and room send between 0 and 1")
    out = np.zeros((len(next(iter(stems.values()))), 2), np.float64)
    for name, y in stems.items():
        placement = pan.get(name, 0)
        if not -1 <= placement <= 1:
            raise ValueError("Pan must lie between -1 and 1")
        angle = (placement + 1) * np.pi / 4
        out += y[:, None] * np.array([np.cos(angle), np.sin(angle)])
    if room:
        hall = fftconvolve(out.mean(axis=1, keepdims=True), impulse(sr), axes=0)[: len(out)]
        out += room * hall
    return out.astype(np.float32)


def perform(bank, session):
    players = {chair: Player(**params) for chair, params in session["players"].items()}
    score = [Note(**event) for event in session["notes"]]
    stems = bank.render(score, players, session["seconds"])
    mix = stereo(stems, session.get("pan", {}), bank.sample_rate, session.get("room", 0))
    return mix, stems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("--bank", type=Path, default=Path("runs/library/bank.npz"))
    parser.add_argument("-o", "--output", type=Path, default=Path("outputs/library/replay.wav"))
    args = parser.parse_args()
    session = json.loads(args.score.read_text())
    bank = Library(
        args.bank, sample_rate=session.get("sample_rate", 24000), a4_hz=session.get("a4_hz", 440)
    )
    mix, _ = perform(bank, session)
    gain = session.get("gain", 0.9 / max(np.max(np.abs(mix)), 1e-8))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    sf.write(args.output, mix * gain, bank.sample_rate, subtype="PCM_24")
    print(args.output)


if __name__ == "__main__":
    main()
