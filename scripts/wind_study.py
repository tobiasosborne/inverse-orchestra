"""Reproduce the Telemann follow-up separately from the four-work edition."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from edition.check import audit
from edition.notation import Work
from edition.publish import analyze, export_data, render_all

from .wind_book import BANK, CACHE, SOURCE

NAME = "Telemann_DerLiebenSonneLichtUndPracht"
TRACKS = ["01_ob", "02_cl", "03_fho", "04_tba"]
MIX = Path("runs/press/new.wav")
OUT = Path("outputs/Telemann-study")
ROOT = Path("runs/candidate/01_AudioAndAnnotations") / NAME


def prepare():
    rows = [sf.read(ROOT / "tracks_normalized" / (tr + ".wav")) for tr in TRACKS]
    assert all(rate == 44100 for _, rate in rows)
    y = np.sum([x for x, _ in rows], axis=0)
    MIX.parent.mkdir(exist_ok=True, parents=True)
    sf.write(MIX, 0.92 * y / max(abs(y)), 44100, subtype="PCM_24")


def infer():
    work = Work("Der lieben Sonne Licht und Pracht", "Georg Philipp Telemann", "", SOURCE)
    ed, env = analyze(MIX, CACHE, ["Clarinet", "Horn", "Oboe", "Tuba"], BANK, work)
    export_data(ed, env, OUT)
    render_all([(ed, OUT)])


def grade():
    from .wind_check import compare

    report = {"exports": audit(OUT)}
    case = compare(OUT, ROOT / (NAME + ".musicxml"), TRACKS, ROOT / "annotations")
    report["cases"] = {"followup": case}
    (OUT / "Audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in case.items() if k != "differences"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    steps = {"prepare": prepare, "infer": infer, "grade": grade}
    p.add_argument("step", choices=steps)
    steps[p.parse_args().step]()
