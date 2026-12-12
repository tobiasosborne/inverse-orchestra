"""External check on plain mono sums of the four PHENICX-Anechoic excerpts."""

import numpy as np
import soundfile as sf

from .bounds import CACHE
from .fetch import PH

ROOT = PH / "PHENICX-Anechoic"
STEMS = {
    "flute": 0,
    "oboe": 1,
    "clarinet": 2,
    "bassoon": 3,
    "horn": 4,
    "trumpet": 5,
    "violin": 8,
    "viola": 9,
    "cello": 10,
    "doublebass": 11,
}


def reference(path):
    import pretty_midi

    piece = path.stem.split("-")[-1]
    result = []
    for f in sorted((ROOT / "annotations" / piece).glob("*.txt")):
        if f.stem.endswith("_o"):
            continue
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            a, b, n = line.split(",")
            result.append(
                (float(a), float(b), pretty_midi.note_name_to_number(n.strip()), STEMS[f.stem])
            )
    return np.array(sorted(result))


def paths():
    return [CACHE / f"ph-{piece}.npz" for piece in ("beethoven", "bruckner", "mahler", "mozart")]


def mix(piece, out):
    tracks = sorted((ROOT / "audio" / piece).glob("*.wav"))
    y = np.zeros(max(sf.info(p).frames for p in tracks), np.float64)
    for p in tracks:
        signal, sr = sf.read(p)
        assert signal.ndim == 1 and sr == 44100
        y[: len(signal)] += signal
    sf.write(out, 0.9 * y / np.max(np.abs(y)), 44100, subtype="FLOAT")


def main():
    from orchestra.listen import Listener

    from .probe import run

    listener = Listener()
    items = []
    for path in paths():
        wav = path.with_suffix(".wav")
        mix(path.stem[3:], wav)
        if not path.exists():
            listener.extract(wav, path)
        items.append((path, wav))
    run(items)


if __name__ == "__main__":
    main()
