"""Can waveform feedback correct an octave error? No corpus or weights required."""

from pathlib import Path

import numpy as np
import soundfile as sf

from joint.score import Site, solve
from orchestra.export import midi, xml
from orchestra.parts import PARTS
from orchestra.pulse import Grid, Q

RATE = 16000
PITCHES = (57, 69)  # A3 and A4
STAFF = 8  # Violin staff. Use a single oscillator for both candidates.


def synthesize(hz):
    t = np.arange(round(0.96 * RATE)) / RATE
    envelope = np.clip(t / 0.029, 0, 1) * np.exp(-np.maximum(t - 0.72, 0) / 0.12)
    return (0.72 * envelope * np.cos(2 * np.pi * hz * t)).astype("f")


def infer(samples):
    """The prior prefers A3. The only discriminating input is the audio."""
    grid = Grid(np.arange(5) * 0.24, np.array([0, 4 * Q]), set())
    site = Site(0, 0.72, PITCHES[0], 0.9, ((STAFF, 57, 0.6), (STAFF, 69, 0.4)), False, True)
    # Both candidates have identical timing, staff and coarse spectral evidence.
    rows = np.array(
        [
            [0, 3 * Q, STAFF, p, 0, 18, prior, 0, 0.72, 1.0]
            for p, prior in zip(PITCHES, (-2.0, -1.9))
        ]
    )
    coarse = (np.full((24, 1), 0.6, "f"), np.ones((len(PARTS), 128, 1), "f"))
    harmonics = np.zeros((len(PARTS), 128, 2, 40), "f")
    harmonics[STAFF, list(PITCHES), :, 0] = 1
    stereo = np.column_stack([samples, samples])
    pcm = (stereo, np.ones(24, "f"), harmonics, np.zeros(len(PARTS), "f"), RATE, 0.0)
    return solve(grid, [site], coarse, 3.0, table=(rows, np.array([0, 2], "i")), pcm=pcm)


def main():
    out = Path("outputs/demo")
    out.mkdir(parents=True, exist_ok=True)
    samples = synthesize(440)
    state = infer(samples)
    if min(state.before[0], state.chosen[0]) < 0:
        raise RuntimeError("Both hypotheses rejected")
    print(
        "MIDI pitch before and after waveform comparison",
        PITCHES[state.before[0]],
        "->",
        PITCHES[state.chosen[0]],
    )
    score, _ = state.score({"env": np.ones(48)})
    sf.write(out / "target.wav", samples, RATE)
    sf.write(out / "render.wav", state.rendered, RATE)
    xml(score, out / "score.musicxml", "Octave test", "One synthetic note", "Inverse Orchestra")
    midi(score, out / "score.mid")
    print("Wrote the target, fitted signal, MusicXML and MIDI to", out)


if __name__ == "__main__":
    main()
