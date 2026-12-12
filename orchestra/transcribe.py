"""Transcribe arbitrary orchestral audio or a saved acoustic pass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .engrave import render
from .evidence import events
from .export import audit, midi, xml
from .notation import arrange
from .parts import PARTS
from .pulse import Q, make_grid


def write_score(path, out, title, subtitle, credit, workers=6):
    out.mkdir(exist_ok=True, parents=True)
    with np.load(path) as a:
        d = dict(a)
    weights = dict(np.load("weights/sections.npz"))
    e = events(d, weights)
    if not e:
        raise ValueError(f"No notes detected for {path}")
    grid = make_grid(d["beat"], e)
    score = arrange(e, grid, d["env"])
    n = sum(1 for _ in score.rows())
    metadata = {
        "title": title,
        "subtitle": subtitle,
        "source_credit": credit,
        "audio_sha256": str(d["sha256"]),
        "seconds": float(d["seconds"]),
        "tuning_cents": round(float(d["tuning"][0]), 2),
        "key_fifths": score.key,
        "mode": score.mode,
        "raw_notes": len(d["base"]),
        "candidates": len(d["meta"]),
        "decoded": len(e),
        "written_notes": n,
        "bars": len(grid.bars) - 1,
        "notes_by_staff": {
            PARTS[k].name: sum(len(ch.notes) for ch in cs) for k, cs in score.parts.items()
        },
    }
    print(json.dumps(metadata), flush=True)
    audit(score, out / "notes.csv")
    (out / "pulse.json").write_text(
        json.dumps(
            {
                "quarter_times": grid.times.tolist(),
                "bar_start_quarters": (grid.bars[:-1] // Q).tolist(),
                "triplet_quarters": sorted(grid.tuplets),
            }
        )
    )
    xml(score, out / "score.musicxml", title, subtitle, credit)
    midi(score, out / "score.mid")
    metadata["pages"] = render(score, out, title, subtitle, credit, workers=workers)
    (out / "summary.json").write_text(json.dumps(metadata, indent=2))
    print(out, metadata["pages"], "pages", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--title")
    parser.add_argument("--subtitle", default="Orchestral transcription")
    parser.add_argument("--credit", default="Automatic draft in concert pitch")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.source
    if path.suffix != ".npz":
        from .listen import Listener

        path = args.output / "acoustic.npz"
        Listener().extract(args.source, path)
    write_score(
        path, args.output, args.title or args.source.stem, args.subtitle, args.credit, args.workers
    )


if __name__ == "__main__":
    main()
