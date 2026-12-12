"""Render isolated notes with FluidSynth for paired mixture experiments."""

from pathlib import Path

import numpy as np

from orchestra.parts import NTRAIN, PARTS

from .fetch import FLUID, TIM

SR = 16000
SIZE = 8192
PRE = 1536
DYNAMICS = [44, 80, 112]
BANK = Path("runs/explore/bank.npz")


def render():
    import fluidsynth

    keys = []
    samples = []
    for f, font in enumerate([TIM, FLUID]):
        fs = fluidsynth.Synth(
            gain=0.55,
            samplerate=float(SR),
            **{"synth.reverb.active": False, "synth.chorus.active": False},
        )
        sfid = fs.sfload(str(font))
        if sfid < 0:
            raise FileNotFoundError(font)
        for k, part in enumerate(PARTS[:NTRAIN]):
            assert fs.program_select(0, sfid, 0, part.gm) == 0
            for pitch in range(part.low, part.high + 1):
                for v in DYNAMICS:
                    fs.all_sounds_off(0)
                    fs.get_samples(512)
                    fs.noteon(0, pitch, v)
                    x = fs.get_samples(SIZE).reshape(-1, 2).mean(1).astype(np.float32) / 32768.0
                    fs.noteoff(0, pitch)
                    keys.append((f, k, pitch, v))
                    samples.append(x)
        fs.delete()
    key = np.array(keys)
    x = np.array(samples)
    rms = np.sqrt((x[:, : SIZE // 2] ** 2).mean(1))
    print(len(keys), "renders. RMS", np.percentile(rms, [0, 1, 25, 50, 99, 100]), flush=True)
    valid = rms > 1.0e-4
    for f in (0, 1):
        print(f, "invalid", key[(~valid) & (key[:, 0] == f)][:15])
        print("valid by program", np.bincount(key[valid & (key[:, 0] == f), 1]))
    BANK.parent.mkdir(parents=True, exist_ok=True)
    np.savez(BANK, key=key[valid], x=x[valid] / rms[valid, None])


if __name__ == "__main__":
    render()
