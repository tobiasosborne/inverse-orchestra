"""Generate a symbolic simulation panel. Keep MusicXML and labels outside inference."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from zipfile import ZipFile

import numpy as np
from lxml import etree

from scripts.denomination_fetch import ROOT, destination, selection

SEMITONE = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))


def bars(part):
    """Read MusicXML cursor movement, respecting chords, tuplets and staff backups."""
    meter = None
    scale = 1
    for measure in part.iterfind("measure"):
        cursor = previous = extent = 0.0
        notes = []
        for e in measure:
            if e.tag == "attributes":
                scale = int(e.findtext("divisions", scale))
                for signature in e.iterfind("time"):
                    n = signature.findtext("beats", "")
                    d = signature.findtext("beat-type", "")
                    meter = (int(n), int(d)) if n.isdigit() and d.isdigit() else None
            if e.tag not in ("note", "forward", "backup"):
                continue
            length = int(e.findtext("duration", 0)) / scale
            if e.tag == "backup":
                cursor -= length
                continue
            if e.find("chord") is not None:
                cursor = previous
            previous = cursor
            cursor += length
            extent = max(extent, cursor)
            if not length or e.find("pitch") is None:
                continue
            pitch = SEMITONE[e.findtext("pitch/step")]
            pitch += 12 * (1 + int(e.findtext("pitch/octave"))) + float(
                e.findtext("pitch/alter", 0)
            )
            voice = e.findtext("voice"), e.findtext("staff"), pitch
            ties = {t.get("type") for t in e.iterfind("tie")}
            notes.append((previous, cursor, voice, ties))
        if not meter or abs(extent - 4 * meter[0] / meter[1]) > 1e-5:
            yield None, ()
        else:
            yield meter, notes


def sections(parts):
    """Full consecutive measures in a single signature. Drop incomplete edges."""

    def meter(rows):
        signatures = {m for m, _ in rows}
        return next(iter(signatures)) if len(signatures) == 1 else None

    for signature, run in groupby(zip(*map(bars, parts), strict=True), meter):
        if not signature:
            continue
        n, d = signature
        events, sounding = [], {}
        size = 0
        for b, rows in enumerate(run):
            if b >= 24:
                break
            size += 1
            for part, (_, notes) in enumerate(rows):
                for start, stop, voice, ties in notes:
                    key = part, voice
                    # Strip the written scale before synthesis. A bar spans n units.
                    end = b * n + stop * d / 4
                    if "stop" in ties:
                        note = sounding.pop(key, None)
                        if note is None:
                            continue  # tied into the excerpt, no attack here
                        note[1] = end
                    else:
                        note = [b * n + start * d / 4, end, voice[-1]]
                        events.append(note)
                    if "start" in ties:
                        sounding[key] = note
        if size >= 8 and events:
            yield n, d, size, np.asarray(sorted(events))


def simulate(n, size, events, seed, noisy):
    """Absolute tempo, rubato and errors are sampled without the written unit."""
    rng = np.random.default_rng(seed)
    units = n * size
    step = rng.uniform(0.35, 0.85)
    times = np.r_[0, np.cumsum(step * np.exp(rng.normal(0, 0.06, units)))]
    start, stop, pitch = events.T
    anchors = np.arange(units + 1)
    if noisy:
        # Simulate imperfect note tracks and imperfect intermediate pulse knots.
        start = start + rng.normal(0, 0.035, len(start))
        duration = (events[:, 1] - events[:, 0]) * rng.uniform(0.65, 1.08, len(start))
        stop = start + np.maximum(0.04, duration + rng.normal(0, 0.045, len(start)))
        keep = rng.random(len(pitch)) >= 0.10
        false = rng.random(len(pitch)) < 0.04
        start = np.r_[start[keep], start[false] + 0.09]
        stop = np.r_[stop[keep], stop[false] + 0.09]
        pitch = np.r_[pitch[keep], pitch[false] + 12].clip(0, 127)
    on = np.interp(start, anchors, times)
    off = np.interp(stop, anchors, times)
    if noisy:
        times[1:-1] += step * rng.normal(0, 0.035, units - 1).clip(-0.2, 0.2)
    heard = np.column_stack((on, off, pitch))
    return times, heard[off > on]


def prepare(item):
    index, row = item
    split, _, _, _ = row
    path = destination(row)
    with ZipFile(path) as archive:
        root = etree.fromstring(archive.read("META-INF/container.xml"))
        xml = root.find(".//{*}rootfile").get("full-path")
        score = etree.fromstring(archive.read(xml), parser=etree.XMLParser(resolve_entities=False))
    out = []
    for j, (n, d, size, events) in enumerate(sections(score.findall("part"))):
        key = f"{index:04}-{j:03}"
        for mode, noisy in (("clean", False), ("jitter", True)):
            times, heard = simulate(n, size, events, [243, index, j], noisy)
            np.savez(ROOT / "events" / split / f"{key}-{mode}.npz", n=n, times=times, heard=heard)
        out.append((key, d))
        if split != "transfer":
            break
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("fit", "cal", "test", "transfer"))
    split = parser.parse_args().split
    (ROOT / "events" / split).mkdir(parents=True, exist_ok=False)
    rows = [item for item in enumerate(selection()) if item[1][0] == split]
    with ProcessPoolExecutor(5) as pool:
        labels = dict(pair for result in pool.map(prepare, rows) for pair in result)
    with (ROOT / f"{split}.json").open("x") as f:
        json.dump(labels, f, sort_keys=True)
    print(split, len(rows), "works,", len(labels), "sections")


if __name__ == "__main__":
    main()
