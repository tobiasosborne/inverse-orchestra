"""Generate a file-based paired listener from the released Andante drafts."""

import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, unquote, urlsplit

import numpy as np
import soundfile

from experiments.provenance import file_sha256
from symphony.engraving import audit_publication, score_hash
from symphony.performance import PerformanceConfig, build_conductor_map
from symphony.score import Score
from symphony.study.clock import audio_timeline
from symphony.study.pdf import map_pages, read_boxes

from .alignment import Alignment, audio_coverage, headroom, original_clock, trace

LEFT = Path("outputs/movement/andante-eighths")
RIGHT = Path("outputs/concert/eighths")
RIGHT_ORIGINAL = Path("outputs/concert/review-source.wav")
SYNC = Path("outputs/performances/pair-1/sync")
DESTINATION = Path("outputs/duo-desk")
RIGHT_CREDIT = Path("benchmarks/andante-source.json")
_ASSETS = Path(__file__).with_name("assets")
_MAX_BYTES = 1_000_000_000
_LEFT_CREDIT = {
    "label": "DuPage 2004",
    "performers": "DuPage Symphony Orchestra with soloists and chorus",
    "credit": "Barbara Schubert, conductor · Eric Pancer, recording · 22 May 2004",
    "source": "https://archive.org/details/dupageso-2004-05-22",
    "sourceLabel": "Internet Archive",
}


def _read(path):
    return json.loads(path.read_bytes())


def _url(path, destination):
    # File:// needs quoting even for spaces and fragment characters in local filenames.
    return quote(
        Path(os.path.relpath(path.resolve(strict=True), destination)).as_posix(), safe="/."
    )


def _sync(sync):
    seal = _read(sync / "seal.json")
    if seal["format"] != 1 or seal["freeze"] != file_sha256(sync / "freeze.json"):
        raise ValueError("The synchronization freeze does not match its seal")
    digests = {Path(key).name: value for key, value in seal["outputs"].items()}
    if len(seal["outputs"]) != 3 or digests.keys() != {
        "alignment.npz",
        "clocks.json",
        "decisions.json",
    }:
        raise ValueError("Unexpected synchronization output receipt")
    if any(file_sha256(sync / name) != want for name, want in digests.items()):
        raise ValueError("A published synchronization file changed")
    alignment = Alignment.load(sync / "alignment.npz")
    report = _read(sync / "decisions.json")
    warp = report["warp"]
    if (
        warp["knots"] != len(alignment.left)
        or not np.allclose(
            warp["seconds"], [alignment.left[-1], alignment.right[-1]], rtol=0, atol=1e-8
        )
        or not np.isclose(warp["mean_similarity"], alignment.similarity.mean(), rtol=0, atol=1e-6)
    ):
        raise ValueError("The published map and its summary disagree")
    regions = []
    for window in report.get("joint", {}).get("disputes", ()):
        first, last = window["seconds"]
        if not alignment.left[0] <= first < last <= alignment.left[-1]:
            raise ValueError("A reported review region is outside the alignment")
        regions.append({"start": first, "stop": last})
    regions.sort(key=lambda item: item["start"])
    return alignment, regions, digests


def _side_paths(desk, dest, score, digest, audit):
    index = desk / "index.html"
    matched = re.search(
        r'<script id="desk-data" type="application/json">(.*?)</script>',
        index.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    if matched is None:
        raise ValueError(f"No study desk metadata in {index}")
    document = json.loads(matched.group(1))
    if document["format"] != "inverse-orchestra/study-desk-1" or len(document["movements"]) != 1:
        raise ValueError(f"Unexpected study desk structure in {index}")
    move = document["movements"][0]
    page_count = audit["audits"]["conductor.pdf"]["pages"]
    if (
        move["scoreSha256"] != digest
        or len(move["measures"]) != len(score.bars)
        or len(move["mapping"]) != len(score.bars)
        or len(move["pages"]) != page_count
    ):
        raise ValueError(f"Study desk navigation disagrees with the released score: {index}")
    first = 0 if score.bars[0].short else 1
    labels = list(range(first, first + len(score.bars)))
    if [m["number"] for m in move["measures"]] != labels:
        raise ValueError(f"Study desk measure numbers disagree with the ledger: {index}")
    with TemporaryDirectory(prefix="duo-text-") as work:
        boxes = read_boxes(desk.parent / "edition" / "conductor.pdf", work)
    printed = map_pages(
        boxes,
        labels,
        verified=True,
        rehearsal_interval=audit["presentation"]["rehearsal_interval"],
    )
    if len(printed["pages"]) != page_count or printed["bars"] != move["mapping"]:
        raise ValueError("Existing navigation does not agree with the printed conductor pages")
    pages = []
    for page, evidence in zip(move["pages"], printed["pages"], strict=True):
        part = urlsplit(page["url"])
        if part.scheme or part.netloc or part.fragment or part.query:
            raise ValueError("An existing page preview must be a local relative file")
        path = (desk / unquote(part.path)).resolve(strict=True)
        if (
            not path.is_relative_to(desk.resolve())
            or path.suffix.lower() != ".png"
            or not path.is_file()
        ):
            raise ValueError("An existing preview escaped its desk")
        pages.append(
            {
                "url": _url(path, dest),
                "pixels": page["pixels"],
                "anchors": evidence["anchors"],
            }
        )
    return {
        "desk": _url(index, dest),
        "deskKey": move["key"],
        "pages": pages,
        "mapping": printed["bars"],
    }


def _side(folder, orig, dest):
    report = _read(folder / "report.json")
    ledger = folder / "ledger.json"
    score = Score.load(ledger)
    digest = score_hash(score)
    if (
        report["ledger"] != digest
        or file_sha256(ledger) != digest
        or report["bars"] != len(score.bars)
        or report["written_attacks"] != len(score.notes)
    ):
        raise ValueError(f"Release report disagrees with the ledger in {folder}")
    edition = folder / "edition"
    audit = audit_publication(score, edition, expected_audit_sha256=report["edition"])
    wav = soundfile.info(orig)
    if wav.format not in ("WAV", "WAVEX", "RF64") or wav.duration <= 0:
        raise ValueError(f"Expected a local review WAV: {orig}")
    readback = folder / "readback"
    if _read(readback / "report.json") != report["readback"]:
        raise ValueError("Readback receipt is different from the released report")
    generated = readback / "mix.wav"
    timing = audio_timeline(score, digest, generated, receipt=readback)
    if timing["sync"] != "rendered":
        raise ValueError("The local readback is not a score-clock render")
    render = _read(readback / "manifest.json")
    conductor = build_conductor_map(score, PerformanceConfig.from_dict(render["config"]))
    clock = original_clock(score)
    playback = {
        "ticks": conductor.ticks.tolist(),
        "seconds": (conductor.times_s - timing["origin"]).tolist(),
    }
    if not np.allclose(
        np.interp(clock["barTicks"], playback["ticks"], playback["seconds"]),
        timing["cuts"],
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError("The reconstructed readback clock does not match its audited bar cues")
    media = {
        "recording": {
            "url": _url(orig, dest),
            "duration": wav.duration,
            "sampleRate": wav.samplerate,
        },
        "readback": {
            "url": _url(generated, dest),
            "duration": timing["duration"],
            "sampleRate": timing["sampleRate"],
        },
    }
    first = 0 if score.bars[0].short else 1
    return {
        "clock": clock,
        "readbackClock": playback,
        "media": media,
        "scoreSha256": digest,
        "mediaSha256": {
            "recording": file_sha256(orig),
            "readback": report["readback"]["files"]["mix.wav"],
        },
        "measures": [
            {"number": index + first, "meter": list(bar.meter)}
            for index, bar in enumerate(score.bars)
        ],
        "pdf": _url(edition / "conductor.pdf", dest),
        "musicxml": _url(edition / "concert.musicxml", dest),
        **_side_paths(folder / "desk", dest, score, digest, audit),
    }


def write_site(destination, data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (_ASSETS / "index.html").read_text(encoding="utf-8")
    (destination / "index.html").write_text(template.replace("%%DATA%%", payload), encoding="utf-8")
    for name in ("desk.css", "desk.js"):
        shutil.copyfile(_ASSETS / name, destination / name)


def build_andante(
    output=DESTINATION, *, left=LEFT, right=RIGHT, right_original=RIGHT_ORIGINAL, sync=SYNC
):
    """Verify both releases and write the offline paired listening page."""
    dest = Path(output).resolve()
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError(f"Choose a new or empty destination: {dest}")
    origins = (
        Path(left).resolve(strict=True),
        Path(right).resolve(strict=True),
        Path(sync).resolve(strict=True),
    )
    if any(dest.is_relative_to(folder) or dest in folder.parents for folder in origins):
        raise ValueError("Keep the paired desk outside the released source directories")
    first, second, sync = origins
    a = _side(first, first / "original.wav", dest)
    b = _side(second, Path(right_original), dest)
    alignment, regions, digests = _sync(sync)
    durations = [item["media"]["recording"]["duration"] for item in (a, b)]
    if any(
        abs(duration - end) > 0.1
        for duration, end in zip(durations, (alignment.left[-1], alignment.right[-1]), strict=True)
    ):
        raise ValueError("The released review WAVs do not cover the expected recording window")
    credit = _read(RIGHT_CREDIT)
    a["credit"] = _LEFT_CREDIT
    b["credit"] = {
        "label": "Klemperer 1951",
        "performers": "Amsterdam Concertgebouw Orchestra",
        "credit": "Otto Klemperer, conductor · Holland Festival 1951 · Local 24 kHz excerpt from the published FLAC",
        "source": credit["catalogue"],
        "sourceLabel": "Liber Liber",
        "license": "CC BY-NC-SA 4.0",
        "licenseUrl": credit["catalogue_terms"],
    }
    recording = headroom(alignment, (0, durations[0]), (0, durations[1]))
    written = headroom(
        alignment, *[(m["clock"]["seconds"][0], m["clock"]["seconds"][-1]) for m in (a, b)]
    )
    readback = headroom(
        alignment,
        *[
            audio_coverage(m["clock"], m["readbackClock"], m["media"]["readback"]["duration"])
            for m in (a, b)
        ],
    )
    data = {
        "format": "inverse-orchestra/duo-desk-1",
        "sides": {"a": a, "b": b},
        "alignment": {"left": alignment.left.tolist(), "right": alignment.right.tolist()},
        "windows": {"recording": recording, "readback": readback, "written": written},
        "plot": trace(alignment, a["clock"], b["clock"], written),
        "review": regions,
        "syncSha256": digests,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".duo-desk-", dir=dest.parent) as temp:
        stage = Path(temp)
        write_site(stage, data)
        if sum(path.stat().st_size for path in stage.iterdir() if path.is_file()) > _MAX_BYTES:
            raise ValueError("Local listening assets exceed the disk budget")
        stage.replace(dest)
    return dest / "index.html"
