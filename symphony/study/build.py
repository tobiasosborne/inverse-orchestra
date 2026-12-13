"""Build a static study desk from local, already generated score artifacts."""

import json
import os
import re
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html import escape
from math import ceil, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from experiments.provenance import file_sha256
from symphony.engraving import score_hash
from symphony.score import Score

from .clock import audio_timeline, section_audit
from .pdf import map_pages, rasterize, read_boxes

FORMAT = "inverse-orchestra/study-desk-1"
MAX_BYTES = 1_500_000_000
_ASSETS = Path(__file__).with_name("assets")


@dataclass(frozen=True)
class MovementInput:
    key: str
    score: Path
    pdf: Path
    readback: Path
    title: str = ""
    symbol: str = ""
    edition_audit: Path | None = None
    edition_audit_sha256: str | None = None
    readback_receipt: Path | None = None
    readback_origin: float | None = None
    hearing: Path | None = None
    hearing_receipt: Path | None = None
    hearing_origin: float | None = None
    original: Path | None = None


def _relative(path, root):
    return quote(Path(os.path.relpath(Path(path).resolve(strict=True), root)).as_posix(), safe="/.")


def _edition(score, digest, movement, root):
    pdf = movement.pdf.resolve(strict=True)
    artifact = file_sha256(pdf)
    links = [{"label": "Conductor PDF", "url": _relative(pdf, root), "kind": "PDF"}]
    parts = []
    title, subtitle, composer = "", "", ""
    count = interval = None
    if movement.edition_audit is not None:
        audit = movement.edition_audit.resolve(strict=True)
        if (
            movement.edition_audit_sha256 is not None
            and file_sha256(audit) != movement.edition_audit_sha256
        ):
            raise ValueError(f"Edition audit fingerprint disagrees: {audit}")
        document = json.loads(audit.read_bytes())
        if (
            document["score_sha256"] != digest
            or document["files_sha256"]["conductor.pdf"] != artifact
            or document["measures"] != len(score.bars)
            or document["written_attacks"] != len(score.notes)
            or set(document["players"]) != {p.code for p in score.chairs}
        ):
            raise ValueError(f"Printed edition does not match the draft score: {audit}")
        directory = audit.parent
        meta = document["presentation"]
        title, subtitle, composer = meta["title"], meta["subtitle"], meta["composer"]
        count = document["audits"]["conductor.pdf"]["pages"]
        interval = meta.get("rehearsal_interval")
        if type(interval) is not int or interval < 0:
            raise ValueError(f"Invalid rehearsal interval in {audit}")
        declarations = document["files_sha256"]

        def artifact_link(name, label, kind):
            path = directory / name
            if name not in declarations:
                return None
            if file_sha256(path) != declarations[name]:
                raise ValueError(f"Changed edition artifact: {path}")
            return {"label": label, "url": _relative(path, root), "kind": kind}

        for name, label, kind in (
            ("concert.musicxml", "Concert score", "MusicXML"),
            ("written.musicxml", "Written score", "MusicXML"),
            ("score.mid", "Score timeline", "MIDI"),
            ("playback.mid", "Measured attack timing", "MIDI"),
        ):
            item = artifact_link(name, label, kind)
            if item is not None:
                links.append(item)
        links.append({"label": "Publication audit", "url": _relative(audit, root), "kind": "JSON"})
        for chair in score.chairs:
            part = [
                artifact_link(f"parts/{chair.code}.{extension}", chair.label, kind)
                for extension, kind in (("pdf", "PDF"), ("musicxml", "MusicXML"))
            ]
            selected = [item for item in part if item is not None]
            if selected:
                parts.append({"label": chair.label, "code": chair.code, "links": selected})
    elif movement.edition_audit_sha256 is not None:
        raise ValueError("An edition audit digest requires the audit file")
    if movement.original is not None:
        links.append(
            {
                "label": "Original recording",
                "url": _relative(movement.original, root),
                "kind": "Local audio",
            }
        )
    return (
        {
            "links": links,
            "parts": parts,
            "work": title,
            "subtitle": subtitle,
            "composer": composer,
            "pdfSha256": artifact,
            "verifiedEdition": movement.edition_audit is not None,
        },
        count,
        interval,
    )


def _timeline(score, digest, movement, root):
    sources = [
        (
            "readback",
            "Score readback",
            movement.readback,
            movement.readback_origin,
            movement.readback_receipt,
        )
    ]
    if movement.hearing is not None:
        sources.append(
            (
                "hearing",
                "Hearing study",
                movement.hearing,
                movement.hearing_origin,
                movement.hearing_receipt,
            )
        )
    result = []
    for key, label, name, origin, receipt in sources:
        result.append(
            {
                "id": key,
                "label": label,
                "url": _relative(name, root),
                **audio_timeline(score, digest, name, origin=origin, receipt=receipt),
            }
        )
    return result


def _prepare(move, root, staging):
    score = Score.load(move.score)
    digest = score_hash(score)
    edition, expected_size, interval = _edition(score, digest, move, root)
    clock = _timeline(score, digest, move, root)
    evidence = section_audit(score)
    boxes = read_boxes(move.pdf, staging)
    if expected_size is not None and len(boxes) != expected_size:
        raise ValueError(f"Page count disagrees with edition audit: {move.pdf}")
    labels = [bar["number"] for bar in evidence["measures"]]
    mapped = map_pages(
        boxes, labels, verified=edition["verifiedEdition"], rehearsal_interval=interval
    )
    profile = {
        "key": move.key,
        "symbol": move.symbol,
        "title": move.title or edition["subtitle"].split("·")[0].strip() or move.pdf.stem,
        "scoreSha256": digest,
        "chairs": len(score.chairs),
        "tracks": clock,
        "mapping": mapped["bars"],
        "pages": mapped["pages"],
        "systemLabels": mapped["systemLabels"],
        "rehearsalLabels": mapped["rehearsalLabels"],
        **edition,
        **evidence,
    }
    return move, profile


def _page_bytes(pages, scale):
    # Conservative uncompressed grayscale bound, including PNG row filters and metadata.
    return sum(
        ceil(scale * min(page["width"], page["height"]) / max(page["width"], page["height"]))
        * scale
        + 2 * scale
        + 65536
        for page in pages
    )


def _render(item, stage, scale):
    movement, profile = item
    location = stage / "pages" / movement.key
    images = rasterize(movement.pdf, location, scale)
    if len(images) != len(profile["pages"]):
        raise ValueError(f"PDF text and image counts disagree: {movement.pdf}")
    for path, data in zip(images, profile["pages"], strict=True):
        with path.open("rb") as stream:
            header = stream.read(26)
        if len(header) != 26 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[25] != 0:
            raise ValueError(f"Expected a grayscale page image: {path.name}")
        width, height = struct.unpack(">II", header[16:24])
        if abs(width - height * data["width"] / data["height"]) > 3:
            raise ValueError(f"PDF text and raster page sizes disagree: {path.name}")
        data["url"] = path.relative_to(stage).as_posix()
        data["pixels"] = [width, height]
    return profile


def _index(stage, data):
    template = (_ASSETS / "index.html").read_text(encoding="utf-8")
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    serialized = serialized.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    accessible = "".join(
        f'<li>{escape(move["title"])} <a href="{escape(move["links"][0]["url"])}">Conductor PDF</a>'
        f' · <a href="{escape(move["tracks"][0]["url"])}">Readback WAV</a></li>'
        for move in data["movements"]
    )
    index = template.replace("%%TITLE%%", escape(data["title"])).replace("%%DATA%%", serialized)
    index = index.replace("%%STATIC_LINKS%%", accessible)
    (stage / "index.html").write_text(index, encoding="utf-8")
    shutil.copyfile(_ASSETS / "desk.css", stage / "desk.css")
    shutil.copyfile(_ASSETS / "desk.js", stage / "desk.js")


def build_desk(movements, output, *, title=None, workers=4, scale=2400, budget=MAX_BYTES):
    """Create an offline study desk in a new or empty directory and return its index."""
    movements = tuple(movements)
    keys = [m.key for m in movements]
    if (
        not keys
        or len(set(keys)) != len(keys)
        or any(not re.fullmatch(r"[a-z0-9][a-z0-9-]*", k) for k in keys)
    ):
        raise ValueError("Expected distinct filesystem-safe movement keys")
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("Use one to four CPU workers")
    if type(scale) is not int or not 1200 <= scale <= 3000 or not 1 <= budget <= MAX_BYTES:
        raise ValueError("Expected a page size from 1200 to 3000 and a budget of at most 1.5 GB")
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Study desk destination must be new or empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".study-", dir=output.parent) as place:
        stage = Path(place)
        (stage / "pages").mkdir()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            prepared = list(pool.map(lambda move: _prepare(move, output, stage), movements))
            pages = [page for _, profile in prepared for page in profile["pages"]]
            reserve = 4_000_000
            if _page_bytes(pages, scale) > budget - reserve:
                scale = int(scale * sqrt(max(1, budget - reserve) / _page_bytes(pages, scale)))
                while scale >= 1200 and _page_bytes(pages, scale) > budget - reserve:
                    scale -= 20
            if scale < 1200:
                raise ValueError("The PDF page count exceeds this study desk's image budget")
            profiles = list(pool.map(lambda item: _render(item, stage, scale), prepared))
        data = {
            "format": FORMAT,
            "title": title or profiles[0]["work"] or "Orchestral study",
            "composer": profiles[0]["composer"],
            "pageScale": scale,
            "movements": profiles,
        }
        _index(stage, data)
        size = sum(path.stat().st_size for path in stage.rglob("*") if path.is_file())
        if size > budget:
            raise ValueError("The offline study desk exceeded its generated-asset budget")
        stage.replace(output)
    return output / "index.html"
