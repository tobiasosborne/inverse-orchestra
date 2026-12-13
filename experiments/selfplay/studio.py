"""Two analytic studios. No measured concert or historical profile is used."""

from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.provenance import file_sha256
from experiments.visiting import Hall, Profile, Recorder, perform, players

HOME = Path("runs/selfplay")
LEARN = HOME / "learn"
RATE = 24000
ROOMS = {
    "near": Profile(hall=Hall(1.05, 0.21), recorder=Recorder(side=1.20, bass_db=-1.5, air_db=2.0)),
    "far": Profile(hall=Hall(2.65, 0.85), recorder=Recorder(side=0.53, bass_db=2.0, air_db=-3.0)),
}
BANKS = [
    Path(p)
    for p in (
        "runs/colours/bank/pitched.npz",
        "runs/colours/bank/drums.npz",
        "runs/cantabile/bank/voice.npz",
    )
]


def render(score, duration, folder, **options):
    dry = players(score, Profile(), 0, duration, **options)
    mapping = {}
    for name, p in ROOMS.items():
        signal = perform(dry, p)
        peak = float(np.max(abs(signal)))
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError("Invalid synthesized signal")
        path = folder / f"{name}.wav"
        with sf.SoundFile(path, mode="x", samplerate=RATE, channels=2, subtype="PCM_24") as f:
            f.write(signal * (0.86 / peak))
        mapping[name] = file_sha256(path)
    return mapping


def events(score):
    return sorted([[a.start, a.end, a.pitch, a.part] for _, a in score.rows()])
