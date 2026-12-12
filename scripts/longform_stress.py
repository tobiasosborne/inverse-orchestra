"""Measure whether a pulse detector grouping error propagates past its final beat."""

import numpy as np

from experiments.conductor import infer as guide
from experiments.longform import infer


def synthesize(bars):
    """32 triple bars and a one-beat upbeat. Place a fast run after ten bars."""
    pulse = 0.6
    t = np.arange(98) * pulse + 0.12
    ix = np.rint(t[:-1] * 50).astype(int)
    z = np.full((2, int((t[-1] + 0.9) * 50)), -10.0)
    z[0, ix] = 6.0
    z[1, ix[1::3]] = 6.0
    a, b = 31, 31 + bars * 3
    # Deliberately group the run in fours while the notes continue in
    # thirds. All signals return to the original pattern after the run.
    z[:, ix[a] : ix[b]] = -10
    z[0, ix[a] : ix[b] : 40] = 5
    z[1, ix[a] : ix[b] : 120] = 5
    notes = []
    for j in range(len(ix)):
        if a <= j < b:
            for k in range(3):
                frame = ix[j] + k * 10
                start = frame / 50
                pitch = 60 + (3 * (j - a) + k) % 8
                notes.append((start, start + 0.15, pitch, 1))
        else:
            if j % 3 == 1:
                notes.append((t[j], t[j] + 1.35 * pulse, 40 + j % 7, 0))
            for k in range(2):
                start = t[j] + k * pulse / 2
                notes.append((start, start + 0.4 * pulse, 68 + j % 5 + k, 1))
    return {"beat": z}, np.array(notes), t


def main():
    for length in (0, 6, 8, 10, 12):
        d, notes, times = synthesize(length)
        for reader in (guide, infer):
            c = reader(d, notes)
            slip = (c.position(times[-9]) - (len(times) - 9)) / 3
            print(length, reader.__module__, len(c.meters), round(float(slip), 3), flush=True)


if __name__ == "__main__":
    main()
