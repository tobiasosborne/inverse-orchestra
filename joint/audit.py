"""Cross-check notation, performance controls, score posterior and every export."""

import csv
import json
from collections import Counter
from pathlib import Path

import mido
import numpy as np
from lxml import etree

from scripts.fetch import download
from scripts.validate import check

from .engine import read_score
from .observations import OUT


def schema():
    folder = Path("runs/schema")
    for name in ["xml.xsd", "xlink.xsd", "musicxml.xsd"]:
        download(
            "https://raw.githubusercontent.com/w3c/musicxml/v4.0/schema/" + name, folder / name
        )
    source = folder / "musicxml.xsd"
    text = source.read_bytes().replace(b"http://www.musicxml.org/xsd/", b"")
    return etree.XMLSchema(etree.fromstring(text, base_url=source.resolve().as_uri()))


def audit(folder, spec):
    sc = read_score(folder)
    check(folder)
    spec.assertValid(etree.parse(folder / "score.musicxml"))
    with np.load(folder / "performance.npz") as replay:
        np.testing.assert_array_equal(sc.grid.times, replay["grid"])
        np.testing.assert_array_equal(sc.grid.bars, replay["bars"])
        assert Counter(map(tuple, replay["notes"])) == Counter(
            (c.a, c.b, k, n.pitch) for k, c, n in sc.rows()
        )
    expected = Counter((k, n.pitch, c.a, c.b) for k, c, n in sc.rows())
    parsed = Counter()
    from orchestra.parts import PARTS

    mapping = {v.name: i for i, v in enumerate(PARTS)}
    delay = max(0, round(sc.grid.times[0] * 960))
    mult = 160 // sc.grid.unit
    for tr in mido.MidiFile(folder / "score.mid").tracks[1:]:
        pending = {}
        tick = 0
        for e in tr:
            tick += e.time
            if e.type not in ("note_on", "note_off"):
                continue
            assert (tick - delay) % mult == 0
            pos = (tick - delay) // mult
            if e.type == "note_on" and e.velocity:
                assert e.note not in pending
                pending[e.note] = pos
            else:
                parsed[mapping[tr.name], e.note, pending.pop(e.note), pos] += 1
        assert not pending
    assert parsed == expected
    z = np.load(folder / "posterior.npz")
    mass = z["off"] + np.add.reduceat(z["probabilities"], z["bounds"][:-1])
    assert np.max(abs(mass - 1)) < 1e-5
    with open(folder / "uncertainty.csv") as f:
        assert len(list(csv.DictReader(f))) == len(z["chosen"])
    log = json.loads((folder / "search.json").read_text())
    assert log["joint_delta"] <= 0.01 and log["pcm_after"][0] <= log["pcm_before"][0] + 0.01
    print(
        folder,
        "MIDI onsets and durations, score support, XML schema and decision probabilities OK",
        flush=True,
    )


if __name__ == "__main__":
    import sys

    spec = schema()
    for i in sys.argv[1:] or "12345":
        audit(OUT / "mahler" / i, spec)
