"""Audition the calibration phrase played by the isolated tracks and fitted players."""

import csv

import numpy as np
import soundfile as sf

from experiments.perform import PAN, RATE, tone
from experiments.wind import PARTS

from .wind_fit import DEST, JAN, SONGS, TRACKS


def main():
    n = 11 * RATE
    mixtures = np.zeros((2, 2, n))
    with np.load(DEST / "winds.npz") as state:
        bank = dict(state)
    for i, (name, track) in enumerate(zip(PARTS, TRACKS, strict=True)):
        rng = np.random.default_rng(617 + 100 + i)
        voice = {k.split("_", 1)[1]: bank[k] for k in bank if k.startswith(name + "_")}
        original, r = sf.read(SONGS / JAN / "tracks_normalized" / (track + ".wav"), frames=n)
        if r != RATE or original.shape != (n,):
            raise ValueError("Invalid source")
        estimate = np.zeros(n)
        with (SONGS / JAN / "annotations" / (track + "_notes.csv")).open() as f:
            for row in csv.DictReader(f):
                t, d, hz = (float(row[k]) for k in ("TIME", "DURATION", "VALUE"))
                start = round(t * RATE)
                if start >= n:
                    continue
                note = {
                    "part": i,
                    "pitch": round(69 + 12 * np.log2(hz / 440)),
                    "velocity": 74,
                    "duration": d,
                    "load": 0,
                }
                y = tone(voice, note, rng)
                estimate[start : start + len(y)] += y
        # A single scalar per chair. No performance waveforms are added to the synth.
        estimate *= np.linalg.norm(original) / np.linalg.norm(estimate)
        stereo = np.sqrt(0.5 * np.array([1 - PAN[i], 1 + PAN[i]]))
        mixtures += stereo[None, :, None] * np.stack((original, estimate))[:, None, :]
    # One RMS adjustment per stereo recording, with a common peak ceiling.
    fade = np.ones(n)
    fade[-4410:] = np.linspace(1, 0, 4410)
    fade[:441] = np.linspace(0, 1, 441)
    mixtures *= fade
    mixtures /= np.sqrt(np.mean(mixtures**2, axis=(1, 2), keepdims=True))
    mixtures *= 0.87 / np.max(abs(mixtures))
    audition = np.vstack([mixtures[0].T, np.zeros((RATE, 2)), mixtures[1].T])
    sf.write(DEST / "rehearsal.wav", audition, RATE, subtype="PCM_24")


if __name__ == "__main__":
    main()
