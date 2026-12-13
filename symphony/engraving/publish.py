"""Publish a verified orchestral edition as one directory."""

import hashlib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfReader

from symphony.expression import ExpressionPlan, validate_expression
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
EXPRESSIVE_FORMAT = "inverse-orchestra/publication-2"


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


def _pdf_check(path, chair, transpositions, score_paper="a3"):
    solo = chair is not None
    require(score_paper in ("a4", "a3"), "Unexpected conductor paper size")
    width, height = (210, 297) if solo or score_paper == "a4" else (297, 420)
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


def _pdfs(
    score,
    stage,
    presentation,
    transpositions,
    workers,
    timeout,
    keep_sources,
    condense,
    expression,
    score_paper,
):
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
            layout,
            chair=chair,
            condense=condense,
            score_paper=score_paper,
            transpositions=transpositions,
            expression=expression,
            **presentation,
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
                score_paper=score_paper,
                expression=expression,
                **presentation,
            )
            if alternate != lily.read_text():
                write_source(lily, alternate)
                pdf, warnings = engrave_file(lily, timeout=timeout)
                report["layout"] = "ordinary"
        pages = _pdf_check(pdf, chair, transpositions, score_paper)
        pdf.replace(stage / relative)
        return relative.as_posix(), {**report, "pages": pages, "warnings": warnings}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        reports = dict(pool.map(build, jobs))
    if not keep_sources:
        shutil.rmtree(sources)
    return reports


def _structured_files(score, stage, presentation, transpositions, part_musicxml, expression):
    reports = {}
    for written, name in ((False, "concert.musicxml"), (True, "written.musicxml")):
        path = write_musicxml(
            score,
            stage / name,
            written=written,
            transpositions=transpositions,
            expression=expression,
            **presentation,
        )
        reports[name] = audit_musicxml(
            score, path, written=written, transpositions=transpositions, expression=expression
        )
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
                expression=expression,
                **presentation,
            )
            reports[relative.as_posix()] = audit_musicxml(
                score,
                path,
                written=True,
                chair=chair,
                transpositions=transpositions,
                expression=expression,
            )
    return reports


def _expression_summary(plan):
    return {
        "format": plan.FORMAT,
        "velocity_scope": plan.VELOCITY_SCOPE,
        "evidence_contours": len(plan.supports),
        "dynamics": len(plan.dynamics),
        "hairpins": len(plan.hairpins),
    }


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
    expression=None,
    score_paper="a3",
):
    """Write all artifacts and their audit to a new or empty destination directory.

    The returned manifest contains file hashes, audit counts, transposition choices,
    and PDF page counts. Rendering uses at most six simultaneous LilyPond processes.
    """
    if score_paper not in ("a4", "a3"):
        raise ValueError("Choose a3 or a4 conductor paper")
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Choose one to six concurrent LilyPond processes")
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("The per-file engraving timeout must be positive")
    check_transpositions(score.chairs, transpositions)
    if expression is not None:
        validate_expression(score, expression, replay=True)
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
        reports = _structured_files(
            score, stage, presentation, transpositions, part_musicxml, expression
        )
        if expression is not None:
            expression.save(stage / "expression.json")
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
                    expression,
                    score_paper,
                )
            )
        files = {
            path.relative_to(stage).as_posix(): _file_hash(path)
            for path in sorted(stage.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "format": FORMAT if expression is None else EXPRESSIVE_FORMAT,
            "presentation": presentation,
            **({"score_paper": score_paper} if score_paper != "a3" else {}),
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
        if expression is not None:
            manifest["expression"] = _expression_summary(expression)
        (stage / "audit.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        stage.replace(directory)
    return manifest


def _check_audit_report(manifest, name, actual):
    stored = manifest["audits"].get(name)
    require(
        json.dumps(stored, sort_keys=True) == json.dumps(actual, sort_keys=True),
        f"Stored audit differs for {name}",
    )


def _publication_files(directory, manifest, score):
    declared = manifest["files_sha256"]
    require(isinstance(declared, dict), "Publication file manifest must be an object")
    actual = set()
    for path in directory.rglob("*"):
        require(not path.is_symlink(), f"Unexpected publication symlink {path}")
        name = path.relative_to(directory).as_posix()
        if path.is_file() and name != "audit.json":
            actual.add(name)
    require(actual == declared.keys(), "Publication files differ from the declared file set")
    core = {"concert.musicxml", "written.musicxml", "score.mid", "playback.mid"}
    require(core <= actual, "Publication lacks a core artifact")
    pdfs = {"conductor.pdf", *(f"parts/{chair.code}.pdf" for chair in score.chairs)}
    actual_pdfs = {name for name in actual if name.endswith(".pdf")}
    require(
        not actual_pdfs or actual_pdfs == pdfs, "Publication has an incomplete or extra PDF roster"
    )
    part_xml = {f"parts/{chair.code}.musicxml" for chair in score.chairs}
    actual_part_xml = {
        name for name in actual if name.startswith("parts/") and name.endswith(".musicxml")
    }
    require(
        not actual_part_xml or actual_part_xml == part_xml,
        "Publication has an incomplete or extra MusicXML roster",
    )
    source_files = {
        f"sources/{Path(pdf).with_suffix(extension).as_posix()}"
        for pdf in actual_pdfs
        for extension in (".ly", ".log")
    }
    has_sources = any(name.startswith("sources/") for name in actual)
    artifacts = core | actual_pdfs | actual_part_xml
    expected = artifacts | (source_files if has_sources else set())
    if manifest["format"] == EXPRESSIVE_FORMAT:
        expected.add("expression.json")
    require(actual == expected, "Publication contains an unexpected artifact")
    require(
        manifest["audits"].keys() == artifacts,
        "Publication has an incomplete or extra audit report",
    )
    for file, digest in declared.items():
        require(_file_hash(directory / file) == digest, f"Publication hash mismatch for {file}")
    return actual


def audit_publication(score, directory, *, expected_audit_sha256=None):
    """Recheck the file hashes and score contents of an already published edition."""
    directory = Path(directory)
    audit = directory / "audit.json"
    require(not audit.is_symlink(), "Unexpected audit.json symlink")
    raw = audit.read_bytes()
    if expected_audit_sha256 is not None:
        require(
            hashlib.sha256(raw).hexdigest() == expected_audit_sha256,
            "Publication audit.json hash mismatch",
        )
    manifest = json.loads(raw)
    require(manifest.get("format") in (FORMAT, EXPRESSIVE_FORMAT), "Unknown publication format")
    require(
        manifest.get("score_sha256") == score_hash(score), "Publication has a different score hash"
    )
    require(
        type(manifest["measures"]) is int
        and manifest["measures"] == len(score.bars)
        and type(manifest["written_attacks"]) is int
        and manifest["written_attacks"] == len(score.notes),
        "Publication score totals differ from the input",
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

    files = _publication_files(directory, manifest, score)
    expression = None
    if manifest["format"] == EXPRESSIVE_FORMAT:
        expression = ExpressionPlan.load(directory / "expression.json")
        validate_expression(score, expression, replay=True)
        require(
            manifest["expression"] == _expression_summary(expression),
            "Publication expression totals differ",
        )
    else:
        require("expression" not in manifest, "Unexpected expression in baseline publication")
    for written, file in ((False, "concert.musicxml"), (True, "written.musicxml")):
        result = audit_musicxml(
            score,
            directory / file,
            written=written,
            transpositions=transpositions,
            expression=expression,
        )
        _check_audit_report(manifest, file, result)
    for playback, file in ((False, "score.mid"), (True, "playback.mid")):
        result = audit_midi(score, directory / file, playback=playback)
        _check_audit_report(manifest, file, result)
    if "conductor.pdf" in files:
        for chair in (None, *score.chairs):
            name = "conductor.pdf" if chair is None else f"parts/{chair.code}.pdf"
            pages = _pdf_check(
                directory / name, chair, transpositions, manifest.get("score_paper", "a3")
            )
            stored = manifest["audits"][name]
            require(
                type(stored.get("pages")) is int and stored["pages"] == pages,
                f"Wrong stored PDF count for {name}",
            )
            log = f"sources/{Path(name).with_suffix('.log').as_posix()}"
            if log in files:
                details = (directory / log).read_text(encoding="utf-8")
                warnings = re.findall(r"^.*\bwarning:.*$", details, re.MULTILINE | re.IGNORECASE)
                require(
                    stored.get("warnings") == warnings, f"Stored PDF warnings differ for {name}"
                )
    for chair in score.chairs:
        relative = f"parts/{chair.code}.musicxml"
        if relative in files:
            result = audit_musicxml(
                score,
                directory / relative,
                written=True,
                chair=chair,
                transpositions=transpositions,
                expression=expression,
            )
            _check_audit_report(manifest, relative, result)
    return manifest
