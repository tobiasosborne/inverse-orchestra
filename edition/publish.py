"""Publish a small wind ensemble edition from one mixed recording."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pypdf import PdfReader

from orchestra.chorale import decode
from orchestra.chorale_parts import CATALOG
from orchestra.engrave import compile_file
from orchestra.interpret import interpret

from . import engrave, intonation, phrasing, playback, press, xml
from .notation import Edition, Work


def analyze(audio, cache, players, bank, work, *, literal=False, phrase_bars=False):
    digest = hashlib.sha256(audio.read_bytes()).hexdigest()
    f = cache / (digest + ".npz")
    if not f.exists():
        from orchestra.listen import Listener

        Listener().extract(audio, f)
    with np.load(f) as features:
        if str(features["sha256"]) != digest:
            raise ValueError("Acoustic cache mismatch")
        d = dict(features)
    raw, obs = decode(d, players, audio=audio, bank=bank)
    score, info = interpret(raw, obs, d)
    score, info = phrasing.prepare(score, info)
    if not phrase_bars:
        phrasing.cadence_bars(score, info)
    if not literal:
        intonation.review(score, info, audio)
    info["sha256"] = digest
    return Edition(score, info, work), d["env"]


def views(ed):
    yield "Concert-score", False, None
    yield "Transposed-score", True, None
    for i, k in enumerate(ed.parts, 1):
        yield "Parts/" + str(i) + "-" + CATALOG[k].name.replace(" ", "-"), True, k


def export_data(ed, env, folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "Parts").mkdir(exist_ok=True)
    info = dict(ed.info)
    if "notation_evidence" in info:
        info["first_pass_evidence"] = info.pop("notation_evidence")
    info["measure_boundaries_ticks"] = ed.bars
    info["quarter_times"] = ed.score.grid.times.tolist()
    info["written_events"] = [
        {
            "part": CATALOG[k].name,
            "start": c.a,
            "end": c.b,
            "midi_pitch": n.pitch,
            "onset_s": n.start,
            "release_s": n.end,
            "fermata": c.a in ed.fermatas,
        }
        for k, c, n in ed.score.rows()
    ]
    (folder / "Decisions.json").write_text(
        json.dumps(info, indent=2, default=lambda v: v.item(), allow_nan=False) + "\n"
    )
    playback.write(ed, folder / "Playback.mid", env)
    for stem, written, solo in views(ed):
        xml.write(ed, folder / (stem + ".musicxml"), written, solo)


def render(ed, folder, stem, written, solo):
    src = folder / "Engraving" / (Path(stem).name + ".ly")
    src.parent.mkdir(exist_ok=True)
    kind = "Transposed score" if written else "Concert score"
    for scale in [1.0, 0.96, 0.92, 0.88, 0.84]:
        src.write_text(engrave.source(ed, written, solo, scale))
        raw = compile_file(src)
        log = src.with_suffix(".log").read_text()
        if "warning:" not in log and len(PdfReader(raw).pages) == 1:
            break
        if "barcheck failed" in log:
            raise ValueError(log)
    else:
        raise ValueError(f"{src} needs a layout review\n{log}")
    dest = folder / (stem + ".pdf")
    press.leaf(ed, raw, dest, kind, solo)
    raw.unlink()
    src.with_suffix(".log").unlink()
    return dest


def render_all(items, workers=6):
    press.fonts()
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(render, ed, folder, *v) for ed, folder in items for v in views(ed)]
        for job in jobs:
            print(job.result(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--phrase-bars", action="store_true", help="Retain the first phrase-based compound barring"
    )
    parser.add_argument(
        "--literal",
        action="store_true",
        help="Disable semitone reinterpretation of borderline intonation",
    )
    parser.add_argument("--title", default="Chorale")
    parser.add_argument("--melody", default="")
    parser.add_argument("--players", nargs="+")
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("runs/chorale/acoustic"))
    args = parser.parse_args()
    ed, env = analyze(
        args.audio,
        args.cache,
        args.players,
        args.bank,
        Work(args.title, args.melody),
        literal=args.literal,
        phrase_bars=args.phrase_bars,
    )
    export_data(ed, env, args.output)
    render_all([(ed, args.output)])


if __name__ == "__main__":
    main()
