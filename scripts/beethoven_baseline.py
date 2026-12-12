"""Freeze MusicXML predictions from the original Beethoven audio evidence caches."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from orchestra import export
from orchestra.evidence import events
from orchestra.notation import arrange
from orchestra.parts import PERC
from orchestra.pulse import Q, make_grid

CACHE = Path("runs/bsed")
WEIGHTS = Path("weights/sections.npz")
OUTPUT = Path("runs/beethoven/baseline")
THRESHOLD = 0.36
DOUBLE = 0.44


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def render(job):
    feature, weights, output = job
    with np.load(feature) as f, np.load(weights) as w:
        data = dict(f)
        decoded = events(data, dict(w), THRESHOLD, DOUBLE)
    folder = output / feature.stem
    folder.mkdir()
    prediction = folder / "score.musicxml"
    data_path = folder / "engraved.npz"
    if decoded:
        grid = make_grid(data["beat"], decoded)
        score = arrange(decoded, grid, data["env"])
        export.xml(score, prediction, "Audio transcription", feature.stem, "")
        rows = []
        coordinates = []
        for section, chord, note in score.rows():
            if section == PERC:
                continue
            bar = np.searchsorted(grid.bars, chord.a, side="right") - 1
            width = grid.bars[bar + 1] - grid.bars[bar]
            rows.append(
                (
                    grid.time(chord.a),
                    grid.time(chord.b),
                    note.pitch,
                    section,
                    (chord.a - grid.bars[bar]) / width,
                    int(width // Q) * 100 + grid.unit,
                    (chord.b - chord.a) / width,
                )
            )
            coordinates.append((bar, chord.a - grid.bars[bar], chord.b - chord.a))
        np.savez(
            data_path,
            rows=np.asarray(rows).reshape(-1, 7),
            coordinates=np.asarray(coordinates, dtype=int).reshape(-1, 3),
            unit=grid.unit,
        )
    else:
        prediction.write_text('<score-partwise version="4.0"><part-list/></score-partwise>\n')
        np.savez(data_path, rows=np.empty((0, 7)), coordinates=np.empty((0, 3), dtype=int), unit=4)
    return feature.stem, {
        "source_sha256": digest(feature),
        "xml_sha256": digest(prediction),
        "engraved_sha256": digest(data_path),
    }


def freeze(cache=CACHE, weights=WEIGHTS, output=OUTPUT, workers=1):
    paths = sorted(cache.glob("BSED-??_[1234]_*.npz"))
    expected = {(i, j) for i in range(1, 21) for j in range(1, 5)}
    found = {(int(p.name[5:7]), int(p.name[8])) for p in paths}
    if found != expected or len(paths) != len(expected):
        raise ValueError(
            f"Expected four original audio caches for each excerpt, found {len(paths)}"
        )
    output.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        files = dict(pool.map(render, ((p, weights, output) for p in paths)))
    seal = {
        "weights_sha256": digest(weights),
        "threshold": THRESHOLD,
        "double": DOUBLE,
        "files": files,
    }
    (output / "seal.json").write_text(json.dumps(seal, indent=2) + "\n")
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    result = freeze(args.cache, args.weights, args.output, args.workers)
    print(f"Sealed {len(result['files'])} audio-only MusicXML predictions in {args.output}")


if __name__ == "__main__":
    main()
