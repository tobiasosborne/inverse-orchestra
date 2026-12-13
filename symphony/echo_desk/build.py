"""Publish a local A/B desk from the released Haydn draft and its audio receipts."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np
import soundfile

from experiments.provenance import file_sha256
from symphony.engraving import audit_publication, score_hash
from symphony.performance import PerformanceConfig, build_conductor_map
from symphony.score import Score
from symphony.study.clock import audio_timeline
from symphony.study.pdf import map_pages, read_boxes

from .comparison import compare_returns

HAYDN = Path("outputs/movement/haydn")
CONCERT = Path("runs/classical/input/audio.wav")
DESTINATION = Path("outputs/echo-desk")
_ASSETS = Path(__file__).with_name("assets")
_BUDGET = 1_000_000_000
_ATTRIBUTION = {
    "performers": "Das Orchester Tsumugi / Takashi Inoue",
    "venue": "Fukuoka Symphony Hall",
    "date": "10 March 2024",
    "imslp": "907152",
    "license": "CC BY 4.0",
    "source": "https://imslp.org/wiki/Symphony_No.100_%28Haydn%2C_Joseph%29",
    "edition": "Transcription and renders by Inverse Orchestra",
}


def _read(path):
    return json.loads(path.read_bytes())


def relative_url(path, destination):
    """Make a local relative URL that also handles spaces and literal fragments."""
    relative = Path(os.path.relpath(Path(path).resolve(strict=True), destination)).as_posix()
    return quote(relative, safe="/.")


def _one_by_name(entries, names):
    result = {Path(p).name: value for p, value in entries.items() if Path(p).name in names}
    if result.keys() != set(names) or len(result) != sum(Path(p).name in names for p in entries):
        raise ValueError("Unexpected or ambiguous source receipt")
    return result


def _performance(ledger_digest, folder):
    seal = _read(folder / "seal.json")
    if seal["format"] != 1 or seal["freeze"] != file_sha256(folder / "freeze.json"):
        raise ValueError("Performance freeze does not match its seal")
    names = ("mix.wav", "performance.json")
    outputs = _one_by_name(seal["outputs"], names)
    if len(seal["outputs"]) != 2 or any(
        file_sha256(folder / name) != outputs[name] for name in names
    ):
        raise ValueError("Performance files do not match their seal")
    frozen = _read(folder / "freeze.json")
    config = frozen["settings"]["config"]
    sources = _one_by_name(frozen["inputs"], ("ledger.json",))
    report = _read(folder / "performance.json")
    wave = folder / "mix.wav"
    info = soundfile.info(wave)
    if (
        sources["ledger.json"] != ledger_digest
        or report["ledger_sha256"] != ledger_digest
        or report["sha256"] != outputs["mix.wav"]
        or report["mode"] != config["mode"]
        or report["mode"] != "performance"
        or config["sample_rate"] != info.samplerate
        or report["samples"] != info.frames
        or abs(report["seconds"] - info.duration) > 1 / info.samplerate
    ):
        raise ValueError("Performance report disagrees with the released score or WAV")
    return wave, outputs["mix.wav"]


def _media(score, digest, bundle, concert, destination, report):
    readback = bundle / "readback"
    saved_report = _read(readback / "report.json")
    if report["readback"] != saved_report:
        raise ValueError("Readback receipt is different from the released movement report")
    wave = readback / "mix.wav"
    timeline = audio_timeline(score, digest, wave, receipt=readback)
    if timeline["sync"] != "rendered":
        raise ValueError("The score readback has the wrong render mode")
    render = _read(readback / "manifest.json")
    cfg = PerformanceConfig.from_dict(render["config"])
    conductor = build_conductor_map(score, cfg)
    playback, playback_hash = _performance(digest, bundle / "performance")
    bar_ticks = [*(bar.start for bar in score.bars), score.bars[-1].stop]
    score_ticks, score_seconds = map(list, zip(*score.clock, strict=True))
    tracks = []
    for key, name, path, clue, fingerprint, evidence in (
        (
            "concert",
            "Concert recording",
            concert,
            "Draft clock · recording starts at WAV zero",
            file_sha256(concert),
            audio_timeline(score, digest, concert, origin=0),
        ),
        (
            "readback",
            "Score readback",
            wave,
            "Saved conductor clock · humanized attacks",
            saved_report["files"]["mix.wav"],
            timeline,
        ),
        (
            "performance",
            "Attack-timed render",
            playback,
            "Draft clock · render follows measured attacks",
            playback_hash,
            audio_timeline(score, digest, playback, origin=0),
        ),
    ):
        ticks = conductor.ticks.tolist() if key == "readback" else score_ticks
        seconds = conductor.times_s.tolist() if key == "readback" else score_seconds
        clock = {
            "bars": bar_ticks,
            "ticks": ticks,
            "seconds": [float(value) - evidence["origin"] for value in seconds],
        }
        if not np.allclose(
            np.interp(bar_ticks, ticks, clock["seconds"]), evidence["cuts"], rtol=0, atol=1e-8
        ):
            raise ValueError(f"{name} bar cues disagree with the underlying clock")
        tracks.append(
            {
                "key": key,
                "label": name,
                "url": relative_url(path, destination),
                "hint": clue,
                "sha256": fingerprint,
                "clock": clock,
                **evidence,
            }
        )
    return tracks, conductor


def apply_event_clock(phrases, score, conductor, tracks):
    """Put written attack cues and bar windows on the three local media clocks."""
    for phrase in phrases:
        for bar in phrase["bars"]:
            for track in tracks:
                for side in ("a", "b"):
                    i = bar[side]
                    start, stop = track["cuts"][i : i + 2]
                    if not -1e-8 <= start < stop <= track["duration"] + 1e-6:
                        raise ValueError(f"{track['label']} does not cover the comparison bars")
            for row in bar["rows"]:
                for side in ("a", "b"):
                    note = row[side]
                    if note is None:
                        continue
                    tick = note["writtenTick"]
                    note["draftCue"] = float(score.time(tick))
                    note["readbackCue"] = float(np.interp(tick, conductor.ticks, conductor.times_s))


def _pages(pdf, score, phrases, edition, staging):
    pdf_info = read_boxes(pdf, staging)
    if len(pdf_info) != edition["audits"]["conductor.pdf"]["pages"]:
        raise ValueError("Printed page count changed")
    first = 0 if score.bars[0].short else 1
    nav = map_pages(
        pdf_info,
        range(first, first + len(score.bars)),
        verified=True,
        rehearsal_interval=edition["presentation"]["rehearsal_interval"],
    )
    indices = sorted(
        {
            site["page"]
            for phrase in phrases
            for bar in phrase["bars"]
            for key in ("a", "b")
            if (site := nav["bars"][bar[key]]) is not None
        }
    )
    if len(indices) * 1_800**2 * 4 > _BUDGET - 10_000_000:
        raise ValueError("The conductor previews exceed the local asset budget")
    pages = staging / "pages"
    pages.mkdir()
    for index in indices:
        output = pages / f"conductor-{index + 1:02d}"
        subprocess.run(
            [
                "pdftocairo",
                "-cropbox",
                "-gray",
                "-png",
                "-scale-to",
                "1800",
                "-singlefile",
                "-f",
                str(index + 1),
                "-l",
                str(index + 1),
                str(pdf),
                str(output),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        if not output.with_suffix(".png").is_file():
            raise ValueError(f"Missing print preview for conductor page {index + 1}")
    for phrase in phrases:
        for bar in phrase["bars"]:
            for key in ("a", "b"):
                site = nav["bars"][bar[key]]
                page = None if site is None else site["page"] + 1
                bar[key + "Print"] = (
                    None
                    if site is None
                    else {
                        "page": page,
                        "kind": site["kind"],
                        "url": f"pages/conductor-{page:02d}.png",
                    }
                )


def write_site(destination, data):
    """Copy the local UI and embed its JSON so it can open directly from disk."""
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (_ASSETS / "index.html").read_text(encoding="utf-8")
    (destination / "index.html").write_text(template.replace("%%DATA%%", payload), encoding="utf-8")
    for name in ("desk.css", "desk.js"):
        shutil.copyfile(_ASSETS / name, destination / name)


def build_haydn(output=DESTINATION, *, bundle=HAYDN, concert=CONCERT):
    """Verify the published artifacts and write the offline comparison desk."""
    from experiments.reprise import discover
    from experiments.reprise.compare import align

    output = Path(output).resolve()
    bundle = Path(bundle).resolve(strict=True)
    concert = Path(concert).resolve(strict=True)
    if output.is_relative_to(bundle) or output in concert.parents:
        raise ValueError(
            "Place generated assets outside the released study and recording directory"
        )
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Study desk destination must be new or empty: {output}")
    score_file = bundle / "ledger.json"
    release = _read(bundle / "report.json")
    score = Score.load(score_file)
    digest = score_hash(score)
    if (
        release["ledger"] != digest
        or file_sha256(score_file) != digest
        or release["bars"] != len(score.bars)
        or release["parts"] != len(score.chairs)
        or release["written_attacks"] != len(score.notes)
    ):
        raise ValueError("Study report and released score disagree")
    edition = bundle / "edition"
    manifest = audit_publication(score, edition, expected_audit_sha256=release["edition"])
    pdf = edition / "conductor.pdf"
    phrases = compare_returns(score, discover(score), align)
    tracks, conductor = _media(score, digest, bundle, concert, output, release)
    apply_event_clock(phrases, score, conductor, tracks)
    presentation = manifest["presentation"]
    links = {
        "conductor": relative_url(pdf, output),
        "concertXml": relative_url(edition / "concert.musicxml", output),
        "writtenXml": relative_url(edition / "written.musicxml", output),
        "parts": {
            chair.code: relative_url(edition / "parts" / f"{chair.code}.pdf", output)
            for chair in score.chairs
            if f"parts/{chair.code}.pdf" in manifest["files_sha256"]
        },
    }
    data = {
        "format": "inverse-orchestra/echo-desk-1",
        "scoreSha256": digest,
        "title": presentation["title"],
        "movement": presentation["subtitle"].split("·")[0].strip(),
        "composer": presentation["composer"],
        "attribution": _ATTRIBUTION,
        "tracks": tracks,
        "links": links,
        "phrases": phrases,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".echo-desk-", dir=output.parent) as temp:
        staging = Path(temp)
        _pages(pdf, score, phrases, manifest, staging)
        write_site(staging, data)
        if sum(path.stat().st_size for path in staging.rglob("*") if path.is_file()) > _BUDGET:
            raise ValueError("The generated study desk exceeded the local asset budget")
        staging.replace(output)
    return output / "index.html"
