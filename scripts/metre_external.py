"""Seal two written readings of the existing MusicNet Fusion events, without label input."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from lxml import etree

from experiments.duet.score import arrange as original
from experiments.duet.write import count_events, ledger, playback, write
from experiments.metre.score import arrange
from experiments.quartet.export import validator

from .duet_data import dump, sha
from .external_duet import OUT, ROOT, SECONDS, verify

DEST = Path("outputs/metre/musicnet")
READERS = {"original": original, "metre": arrange}
PROTOCOL = {
    "primary": "pitch, player and absolute quarter onset from tied MusicXML",
    "secondary": "add full reference quarter duration if verified against named note values",
    "grid": "exact multiple of 1/24 quarter, allowing 0.005 quarter for decimal storage",
    "clock": "fraction of labeled attacks within 1/8 quarter using predicted time map",
    "panel": "all first 40 seconds, frozen Fusion, no shifts, no rate correction or tuning",
    "mean": "recordings within movement, movements within work, works uniform",
}


def freeze():
    panel = verify()
    files = [
        Path("scripts/metre_external.py"),
        *Path("experiments/metre").glob("*.py"),
        *(Path("experiments/duet") / f for f in ("pulse.py", "score.py", "write.py")),
        Path("orchestra/notation.py"),
        Path("edition/notation.py"),
        Path("orchestra/export.py"),
    ]
    return {
        "protocol": PROTOCOL,
        "code": {str(p): sha(p) for p in files},
        "fusion": sha(OUT / "seal.json"),
        "features": {key: sha(ROOT / "features" / (key + ".npz")) for key in panel},
    }


def infer(key):
    with np.load(ROOT / "features" / (key + ".npz")) as f:
        if str(f["sha256"]) != key:
            raise ValueError("Mismatched audio features")
        d = {k: f[k] for k in ("beat", "base")}
    with np.load(OUT / "predictions" / (key + ".npz")) as f:
        events = f["fusion"]
    window = events[(events[:, 0] >= 0) & (events[:, 0] < SECONDS)]
    window[:, 1] = np.minimum(SECONDS, window[:, 1])
    for name, read in READERS.items():
        dest = DEST / name / key
        dest.mkdir(parents=True, exist_ok=False)
        score = dest / "score.musicxml"
        midi = dest / "playback.mid"
        try:
            draft = read(d, window.copy())
            write(draft, score)
            validator().assertValid(etree.parse(str(score)))
            if count_events(score) != Counter(ledger(draft)):
                raise ValueError("Score and ledger disagree")
            playback(draft, midi)
            record = {
                "events": ledger(draft),
                "times": draft.times.tolist(),
                "quarters": draft.reading.quarters,
                "meter": draft.reading.meter,
                "pickup": draft.pickup,
            }
        except Exception as exc:  # noqa: BLE001 - record failure before seeing labels
            record = {"failure": str(exc)}
        dump(dest / "ledger.json", record)


def manifest():
    return {
        str(path.relative_to(DEST)): sha(path)
        for name in READERS
        for path in (DEST / name).glob("*/*")
        if path.is_file()
    }


def run():
    settings = freeze()
    validator()
    DEST.mkdir(parents=True, exist_ok=False)
    dump(DEST / "freeze.json", settings)
    keys = sorted(settings["features"])
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(infer, keys))
    if freeze() != settings:
        raise ValueError("Inputs changed during inference")
    seal = DEST / "seal.json"
    dump(seal, {"freeze": sha(DEST / "freeze.json"), "outputs": manifest()})
    print("MusicNet written predictions", sha(seal))


def check():
    seal = json.loads((DEST / "seal.json").read_text())
    path = DEST / "freeze.json"
    frozen = json.loads(path.read_text())
    if sha(path) != seal["freeze"] or freeze() != frozen or manifest() != seal["outputs"]:
        raise ValueError("Changed inputs or sealed files")
    for key in frozen["features"]:
        for name in READERS:
            if not (DEST / name / key / "ledger.json").is_file():
                raise ValueError("Missing attempt")
    return frozen


if __name__ == "__main__":
    run()
