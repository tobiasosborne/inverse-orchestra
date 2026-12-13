"""Join the paired clock report to existing local editions, without changing either."""

import json
import math
from pathlib import Path

import numpy as np
import soundfile

from experiments.count_disputes import Pages
from symphony.engraving import score_hash
from symphony.score import Score

from .catalog import DESK_PATH, FESTIVAL_DESK, ReleaseFiles

ASSETS = Path(__file__).parent / "assets"
FAMILIES = ("Strings", "Winds", "Brass", "Voices")


def roll(score: Score):
    """Written spans in milliseconds on the source clock, not the acoustic releases."""
    if not score.notes:
        return []
    ticks = [(note.start, note.stop) for note in score.notes]
    spans = np.rint(1000 * score.time(ticks)).astype(int).tolist()
    events = []
    for (start, end), (_, attack) in zip(spans, score.rows(), strict=True):
        family = attack.chair.part.family
        color = FAMILIES.index(family) if family in FAMILIES else len(FAMILIES)
        events.append([start, end, attack.pitch, color])
    return sorted(events)


def edition(files: ReleaseFiles, key, side, manifest, original, score, report):
    desk, audio = (
        (DESK_PATH, f"outputs/symphony/readback/{key}/mix.wav"),
        (FESTIVAL_DESK, f"outputs/festival/readback/{key}/ensemble.wav"),
    )[side]
    pages = Pages.from_score(score)
    digest = report["ledgers"][side]
    if (
        manifest["key"] != key
        or not manifest["verifiedEdition"]
        or score_hash(score) != digest
        or manifest["scoreSha256"] != digest
        or report["bars"][side] != len(pages.labels)
        or tuple(m["number"] for m in manifest["measures"]) != pages.labels
        or tuple(tuple(m["meter"]) for m in manifest["measures"]) != pages.meters
        or len(manifest["scoreTimes"]) != len(pages.edges)
        or not np.allclose(pages.edges, manifest["scoreTimes"], atol=1e-6, rtol=0)
    ):
        raise ValueError(f"{desk} does not describe the compared score in movement {key}")
    (track,) = [t for t in manifest["tracks"] if t["id"] == "readback"]
    files.verify_desk_url(track["url"], desk, audio)
    recorded = soundfile.info(files.path(original)).duration
    played = files.track(key, manifest["title"], "Readback", audio)
    cuts = np.asarray(track["cuts"], dtype=float)
    if (
        len(cuts) != len(pages.edges)
        or not np.isfinite(cuts).all()
        or not np.all(np.diff(cuts) > 0)
        or cuts[0] < 0
        or cuts[-1] > played.duration
        or not math.isclose(played.duration, track["duration"], abs_tol=0.01)
        or not math.isclose(recorded, report["seconds"][side], abs_tol=0.15)
    ):
        raise ValueError(f"Different playback clock for movement {key}")

    label = ("left", "right")[side]
    for block in report["blocks"]:
        if "seconds" in block:
            pos = pages.index(block["seconds"][side])
            if not (0 <= pos < len(pages.labels) and pages.labels[int(pos)] == block[label]):
                raise ValueError(f"Paired cue does not fall in the displayed {label} bar")

    return {
        "desk": f"{files.link(desk)}#movement={key}",
        "recorded": files.link(original),
        "readback": played.url,
        "clock": pages.edges.round(6).tolist(),
        "cuts": cuts.round(6).tolist(),
        "first": pages.labels[0],
        "meters": pages.meters,
        "notes": roll(score),
    }


def render(movements, seal):
    template = (ASSETS / "comparison.html").read_text(encoding="utf-8")
    bundle = json.dumps(
        {"movements": movements, "seal": seal},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    return (
        template.replace("/*STYLE*/", (ASSETS / "comparison.css").read_text(encoding="utf-8"))
        .replace("/*SCRIPT*/", (ASSETS / "comparison.js").read_text(encoding="utf-8"))
        .replace("/*DATA*/", bundle)
    )
