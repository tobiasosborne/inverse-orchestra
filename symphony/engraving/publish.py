"""Publish a verified orchestral edition as one directory."""

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfReader

from symphony.score import PPQ

from ._audit import require
from .lily import engrave_file, pdf_subject, source, write_source
from .midi import write_midi
from .midi_audit import audit_midi
from .musicxml import write_musicxml
from .pitch import Transposition, check_transpositions, transposition
from .rhythm import Layout
from .xml_audit import audit_musicxml

FORMAT = "inverse-orchestra/publication-1"


def _file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def score_hash(score):
    """Hash the canonical Score.save encoding without modifying the prediction."""
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(allow_nan=False, sort_keys=True, separators=(",", ":"))
    payload = {"format": score.FORMAT, "ticks_per_quarter": PPQ, **asdict(score)}
    for data in encoder.iterencode(payload):
        digest.update(data.encode("utf-8"))
    digest.update(b"\n")
    return digest.hexdigest()


def _pdf_check(path, chair, transpositions):
    solo = chair is not None
    width, height = (210, 297) if solo else (297, 420)
    with path.open("rb") as handle:
        reader = PdfReader(handle, strict=True)
        require(reader.pages, f"Empty PDF {path.name}")
        require(
            reader.metadata is not None
            and reader.metadata.subject == pdf_subject(chair, transpositions),
            f"Wrong ensemble or player identity in {path.name}",
        )
        for i, page in enumerate(reader.pages, 1):
            w, h = (
                float(amount) * 25.4 / 72 for amount in (page.mediabox.width, page.mediabox.height)
            )
            require(
                abs(w - width) < 1 and abs(h - height) < 1,
                f"Wrong page size in {path.name} page {i}",
            )
            content = page.get_contents()
            require(content is not None and content.get_data(), f"Empty page {i} in {path.name}")
        return len(reader.pages)


def _pdfs(score, stage, presentation, transpositions, workers, timeout, keep_sources, condense):
    layout = Layout(score)
    sources = stage / "sources"
    sources.mkdir()
    (sources / "parts").mkdir()
    parts = stage / "parts"
    parts.mkdir(exist_ok=True)
    jobs = []
    for chair in (None, *score.chairs):
        relative = Path("conductor.pdf") if chair is None else Path("parts") / f"{chair.code}.pdf"
        path = sources / relative.with_suffix(".ly")
        generated = source(
            layout, chair=chair, condense=condense, transpositions=transpositions, **presentation
        )
        jobs.append((chair, relative, write_source(path, generated)))

    def build(job):
        chair, relative, lily = job
        pdf, warnings = engrave_file(lily, timeout=timeout)
        report = {}
        # A long run of rests can make the requested opening turn impossible.
        # Retry ordinary spacing on the same ledger without shrinking the music.
        if chair is not None and any(
            "first page turn" in w or "over-full page" in w for w in warnings
        ):
            report["page_turn_warnings"] = warnings
            alternate = source(
                layout,
                chair=chair,
                condense=condense,
                transpositions=transpositions,
                prefer_turns=False,
                **presentation,
            )
            if alternate != lily.read_text():
                write_source(lily, alternate)
                pdf, warnings = engrave_file(lily, timeout=timeout)
                report["layout"] = "ordinary"
        pages = _pdf_check(pdf, chair, transpositions)
        pdf.replace(stage / relative)
        return relative.as_posix(), {**report, "pages": pages, "warnings": warnings}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        reports = dict(pool.map(build, jobs))
    if not keep_sources:
        shutil.rmtree(sources)
    return reports


def _structured_files(score, stage, presentation, transpositions, part_musicxml):
    reports = {}
    for written, name in ((False, "concert.musicxml"), (True, "written.musicxml")):
        path = write_musicxml(
            score, stage / name, written=written, transpositions=transpositions, **presentation
        )
        reports[name] = audit_musicxml(score, path, written=written, transpositions=transpositions)
    for playback, name in ((False, "score.mid"), (True, "playback.mid")):
        path = write_midi(score, stage / name, playback=playback)
        reports[name] = audit_midi(score, path, playback=playback)
    if part_musicxml:
        (stage / "parts").mkdir(exist_ok=True)
        for chair in score.chairs:
            relative = Path("parts") / f"{chair.code}.musicxml"
            path = write_musicxml(
                score,
                stage / relative,
                written=True,
                chair=chair,
                transpositions=transpositions,
                **presentation,
            )
            reports[relative.as_posix()] = audit_musicxml(
                score, path, written=True, chair=chair, transpositions=transpositions
            )
    return reports


def publish(
    score,
    directory,
    *,
    title="Untitled",
    subtitle="",
    composer="",
    workers=2,
    timeout=600,
    transpositions=None,
    rehearsal_interval=16,
    keep_sources=True,
    condense=True,
    part_musicxml=False,
    pdf=True,
):
    """Write all artifacts and their audit to a new or empty destination directory.

    The returned manifest contains file hashes, audit counts, transposition choices,
    and PDF page counts. Rendering uses at most six simultaneous LilyPond processes.
    """
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Choose one to six concurrent LilyPond processes")
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("The per-file engraving timeout must be positive")
    check_transpositions(score.chairs, transpositions)
    directory = Path(directory)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"Publication destination is not empty: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    presentation = {
        "title": title,
        "subtitle": subtitle,
        "composer": composer,
        "rehearsal_interval": rehearsal_interval,
    }
    with TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent) as temp:
        stage = Path(temp)
        reports = _structured_files(score, stage, presentation, transpositions, part_musicxml)
        if pdf:
            reports.update(
                _pdfs(
                    score,
                    stage,
                    presentation,
                    transpositions,
                    workers,
                    timeout,
                    keep_sources,
                    condense,
                )
            )
        files = {
            path.relative_to(stage).as_posix(): _file_hash(path)
            for path in sorted(stage.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "format": FORMAT,
            "presentation": presentation,
            "score_sha256": score_hash(score),
            "measures": len(score.bars),
            "written_attacks": len(score.notes),
            "players": {
                chair.code: {
                    "part": chair.label,
                    "written_to_sounding": asdict(transposition(chair, True, transpositions)),
                }
                for chair in score.chairs
            },
            "files_sha256": files,
            "audits": reports,
        }
        (stage / "audit.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        stage.replace(directory)
    return manifest


def audit_publication(score, directory):
    """Recheck the file hashes and score contents of an already published edition."""
    directory = Path(directory)
    manifest = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    require(manifest.get("format") == FORMAT, "Unknown publication format")
    require(
        manifest.get("score_sha256") == score_hash(score), "Publication has a different score hash"
    )
    player_info = manifest["players"]
    require(
        set(player_info) == {c.code for c in score.chairs}, "Publication has a different roster"
    )
    transpositions = {}
    for chair in score.chairs:
        info = player_info[chair.code]
        require(info["part"] == chair.label, f"Wrong player label for {chair.code}")
        interval = Transposition(**info["written_to_sounding"])
        if interval != transposition(chair, True):
            transpositions[chair] = interval
    check_transpositions(score.chairs, transpositions)

    required = {"concert.musicxml", "written.musicxml", "score.mid", "playback.mid"}
    files = manifest["files_sha256"]
    require(required <= files.keys(), "Publication lacks a core artifact")
    for file, digest in files.items():
        path = (directory / file).resolve()
        require(
            path.is_relative_to(directory.resolve()) and path.is_file(),
            f"Missing publication file {file}",
        )
        require(_file_hash(path) == digest, f"Publication hash mismatch for {file}")
    for name in sorted(required):
        require(name in manifest["audits"], f"Missing audit report for {name}")
    for written, file in ((False, "concert.musicxml"), (True, "written.musicxml")):
        audit_musicxml(score, directory / file, written=written, transpositions=transpositions)
    for playback, file in ((False, "score.mid"), (True, "playback.mid")):
        audit_midi(score, directory / file, playback=playback)
    if "conductor.pdf" in files:
        _pdf_check(directory / "conductor.pdf", None, transpositions)
        for chair in score.chairs:
            relative = f"parts/{chair.code}.pdf"
            require(relative in files, f"Publication lacks {relative}")
            _pdf_check(directory / relative, chair, transpositions)
    for chair in score.chairs:
        relative = f"parts/{chair.code}.musicxml"
        if relative in files:
            audit_musicxml(
                score,
                directory / relative,
                written=True,
                chair=chair,
                transpositions=transpositions,
            )
    return manifest
