"""Switch only the violin in Night Ferry. Preserve piano samples and all timing decisions."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from experiments.bow.analysis import RATE
from experiments.bow.network import Envelope
from experiments.bow.play import Performer
from experiments.duet.concert import SEED, dry, events, room

from .bow_phrase import OUT
from .duet_data import dump, sha
from .wind_play import DIRECTION

BANK = Path("outputs/duet/replay/players.npz")
MIDI = Path("outputs/duet/night-ferry/night-ferry.mid")


def rms(a):
    return float(np.sqrt(np.mean(a.astype(float) ** 2)))


def renderer():
    net = Envelope()
    net.load_state_dict(torch.load(OUT / "envelope.pt", map_location="cpu", weights_only=True))
    with np.load(OUT / "motions.npz") as f:
        motion = dict(f)
    return Performer(net.eval(), motion, np.random.default_rng(116).uniform(-np.pi, np.pi, 40))


def main():
    torch.set_num_threads(2)
    performer = renderer()
    with np.load(BANK) as bank:
        players = dict(bank)
    notes, step = events(MIDI)
    plan = [(bar / 24, ratio, offset) for bar, ratio, offset in DIRECTION]
    stems, trace = dry(players, notes, step, plan)
    original = room(stems, 1.52, SEED + 7)
    next_voice, used = performer.play(trace, stems.shape[1])
    replacement = stems.copy()
    replacement[0] = next_voice * (rms(stems[0]) / rms(next_voice))
    np.testing.assert_array_equal(stems[1:], replacement[1:])
    revised = room(replacement, 1.52, SEED + 7)
    piano = stems.copy()
    piano[0] = 0
    accompaniment = room(piano, 1.52, SEED + 7)
    scale = 0.89 / max(abs(revised).max(), abs(original).max(), abs(accompaniment).max())
    folder = OUT / "comparison"
    folder.mkdir(parents=True, exist_ok=True)
    sounds = {
        "previous": original,
        "night-ferry": revised,
        "piano": accompaniment,
        "old-solo": original - accompaniment,
        "new-solo": revised - accompaniment,
    }
    for name, value in sounds.items():
        if np.max(abs(value) * scale) >= 1 or not np.isfinite(value).all():
            raise ValueError("Invalid signal")
        sf.write(folder / (name + ".wav"), value * scale, RATE, subtype="PCM_24")
    first = folder / "baseline.wav"
    sf.write(first, original * (0.89 / abs(original).max()), RATE, subtype="PCM_24")
    reference = MIDI.with_suffix(".wav")
    if reference.is_file() and sha(reference) != sha(first):
        raise ValueError("Original render did not reproduce")
    report = {
        "baseline": sha(first),
        "revised": sha(folder / "night-ferry.wav"),
        "notes": len(used),
        "motions": len(set(used)),
        "mixture_delta_db": float(20 * np.log10(rms(revised) / rms(original))),
        "piano": sha(folder / "piano.wav"),
        "player_bank": sha(BANK),
        "midi": sha(MIDI),
    }
    print(report)
    dump(folder / "comparison.json", report)


if __name__ == "__main__":
    main()
