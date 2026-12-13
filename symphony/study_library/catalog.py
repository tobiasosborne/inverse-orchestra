"""Resolve the published study library without scanning release directories."""

import json
import math
import os
import re
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import soundfile


@dataclass(frozen=True)
class Track:
    key: str
    title: str
    edition: str
    url: str
    duration: float

    @property
    def clock(self) -> str:
        minutes, seconds = divmod(int(self.duration), 60)
        return f"{minutes}:{seconds:02d}"


@dataclass(frozen=True)
class Movement:
    number: str
    track: Track
    score: str
    desk: str = ""


@dataclass(frozen=True)
class Part:
    title: str
    pdf: str
    xml: str


@dataclass(frozen=True)
class Catalog:
    movements: tuple[Movement, ...]
    festival: tuple[Movement, ...]
    tracks: dict[str, Track]
    parts: tuple[Part, ...]
    links: dict[str, str]


class ReleaseFiles:
    """Check exact paths and construct portable, URL-escaped file links."""

    def __init__(self, root: Path, destination: Path):
        self.root = root.resolve()
        self.destination = destination.resolve()

    def path(self, relative: str) -> Path:
        logical = self.root / relative
        resolved = logical.resolve()
        if not resolved.is_relative_to(self.root) or logical != resolved:
            raise ValueError(f"Expected a direct file inside the library workspace: {relative}")
        return resolved

    def link(self, relative: str, *, digest: str | None = None) -> str:
        path = self.path(relative)
        if not path.is_file():
            raise FileNotFoundError(f"Missing library file: {relative}")
        if path.suffix in {".pdf", ".html", ".musicxml", ".png"} or digest is not None:
            with path.open("rb") as file:
                prefix = file.read(4096)
                if path.suffix == ".pdf" and not prefix.startswith(b"%PDF-"):
                    raise ValueError(f"Expected PDF: {relative}")
                if path.suffix == ".html" and not re.search(
                    rb"<!doctype html|<html\b", prefix, re.IGNORECASE
                ):
                    raise ValueError(f"Expected HTML: {relative}")
                if path.suffix == ".musicxml" and not re.search(
                    rb"<score-(?:partwise|timewise)\b", prefix
                ):
                    raise ValueError(f"Expected MusicXML score: {relative}")
                if path.suffix == ".png" and prefix[:8] != b"\x89PNG\r\n\x1a\n":
                    raise ValueError(f"Expected score preview PNG: {relative}")
                if digest is not None:
                    file.seek(0)
                    if file_digest(file, "sha256").hexdigest() != digest:
                        raise ValueError(f"Publication digest mismatch: {relative}")
        return quote(Path(os.path.relpath(path, self.destination)).as_posix(), safe="/")

    def track(self, key: str, title: str, edition: str, relative: str) -> Track:
        url = self.link(relative)
        try:
            with soundfile.SoundFile(self.path(relative)) as audio:
                if (
                    audio.format not in {"WAV", "WAVEX"}
                    or audio.frames < 1
                    or audio.samplerate < 1
                    or audio.channels not in {1, 2}
                    or audio.subtype not in {"PCM_16", "PCM_24", "PCM_32", "FLOAT"}
                ):
                    raise ValueError(f"Expected a playable mono or stereo WAV: {relative}")
                duration = audio.frames / audio.samplerate
                audio.seek(audio.frames - 1)
                if len(audio.read(1)) != 1:
                    raise ValueError(f"Cannot read final audio frame: {relative}")
        except soundfile.LibsndfileError as err:
            raise ValueError(f"Cannot read WAV {relative}: {err.error_string}") from err
        return Track(key, title, edition, url, duration)

    def verify_desk_url(self, url: str, desk: str, expected: str) -> None:
        parsed = urlsplit(url)
        relative = unquote(parsed.path)
        if (
            parsed.scheme
            or parsed.netloc
            or parsed.query
            or parsed.fragment
            or relative.startswith("/")
        ):
            raise ValueError(f"Unexpected study desk URL: {url}")
        lexical = Path(os.path.normpath(self.path(desk).parent / relative))
        if lexical != self.path(expected):
            raise ValueError(f"Study desk URL disagrees with release: {expected}")


REVIEW_PATH = "outputs/symphony/review"
DESK_PATH = "outputs/study-desk/index.html"
FESTIVAL_PATH = "outputs/festival"
FESTIVAL_DESK = f"{FESTIVAL_PATH}/desk/index.html"
LANTERN_EDITION = "outputs/visiting/lantern-edition"
MOVEMENT_KEYS = ("1", "2", "3", "4", "5")
MOVEMENT_NUMBERS = ("I", "II", "III", "IV", "V")
TERN = "outputs/play-midi/the-tern"
TAKES = {
    "neutral": "Learned instruments",
    "amsterdam": "Amsterdam profile",
    "dupage": "DuPage profile",
    "procedural": "Without learned instruments",
}


def tern_release(files: ReleaseFiles, tracks: dict[str, Track]) -> dict[str, str]:
    """Only offer synchronized switching for a complete set from the same MIDI."""
    midi = f"{TERN}/neutral/the-tern.mid"
    if not files.path(midi).is_file() or not all(
        files.path(f"{TERN}/{key}/receipt.json").is_file() for key in TAKES
    ):
        return {}
    with files.path(midi).open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    duration = None
    for key, label in TAKES.items():
        base = f"{TERN}/{key}"
        record = json.loads(files.path(f"{base}/receipt.json").read_bytes())
        wav = f"{base}/ensemble.wav"
        procedural = key == "procedural"
        if (
            record["format"] != "inverse-orchestra/midi-playback-1"
            or record["input_sha256"] != digest
            or record["backend"] != ("procedural" if procedural else "library")
            or record["profile"] != ("neutral" if procedural else key)
            or record["overrides"]
        ):
            raise ValueError(f"Different MIDI or playback settings for {key}")
        files.link(wav, digest=record["sha256"]["ensemble.wav"])
        track = files.track(f"tern-{key}", "The Tern", label, wav)
        if duration is not None and track.duration != duration:
            raise ValueError("The Tern takes have different playback lengths")
        duration = track.duration
        tracks[track.key] = track
    return {"tern_midi": files.link(midi)}


def desk_movements(files: ReleaseFiles, desk: str) -> list[dict]:
    html = files.path(desk).read_text(encoding="utf-8")
    match = re.search(
        r'<script id="desk-data" type="application/json">(.*?)</script>', html, re.DOTALL
    )
    if match is None:
        raise ValueError(f"The study desk does not have a movement manifest: {desk}")
    return json.loads(match[1])["movements"]


def mahler_draft(files: ReleaseFiles) -> tuple[Movement, ...]:
    movements = desk_movements(files, DESK_PATH)
    if tuple(item["key"] for item in movements) != MOVEMENT_KEYS:
        raise ValueError("Expected five ordered movement keys in the DuPage study desk")
    desk = files.link(DESK_PATH)
    result = []
    for item, number in zip(movements, MOVEMENT_NUMBERS, strict=True):
        key = item["key"]
        path = f"outputs/symphony/readback/{key}/mix.wav"
        conductor = f"{REVIEW_PATH}/{key}/conductor.pdf"
        readback = next((track for track in item["tracks"] if track["id"] == "readback"), None)
        pdf = next((link for link in item["links"] if link["label"] == "Conductor PDF"), None)
        if readback is None or pdf is None:
            raise ValueError(f"Movement {number} is missing the readback or conductor PDF link")
        files.verify_desk_url(readback["url"], DESK_PATH, path)
        files.verify_desk_url(pdf["url"], DESK_PATH, conductor)
        track = files.track(f"mahler-{key}", item["title"], "DuPage draft · score readback", path)
        if not math.isclose(track.duration, readback["duration"], abs_tol=0.01):
            raise ValueError(f"Readback duration disagrees with study desk for movement {number}")
        result.append(Movement(number, track, files.link(conductor), f"{desk}#movement={key}"))
    return tuple(result)


def festival_release(
    files: ReleaseFiles, movements: tuple[Movement, ...]
) -> tuple[tuple[Movement, ...], dict[str, str]]:
    combined = f"{FESTIVAL_PATH}/edition/mahler-ii.pdf"
    scores = [f"{FESTIVAL_PATH}/edition/{key}/conductor.pdf" for key in MOVEMENT_KEYS]
    audios = [f"{FESTIVAL_PATH}/readback/{key}/ensemble.wav" for key in MOVEMENT_KEYS]
    if not all(files.path(path).is_file() for path in [combined, *scores, *audios]):
        return (), {}

    links = {"festival_book": files.link(combined)}
    desk = ""
    if files.path(FESTIVAL_DESK).is_file():
        published = desk_movements(files, FESTIVAL_DESK)
        if tuple(item["key"] for item in published) == MOVEMENT_KEYS:
            desk = files.link(FESTIVAL_DESK)
            links["festival_desk"] = desk

    result = []
    for key, movement, score, audio in zip(MOVEMENT_KEYS, movements, scores, audios, strict=True):
        track = files.track(
            f"festival-{key}", movement.track.title, "Amsterdam draft · score readback", audio
        )
        route = f"{desk}#movement={key}" if desk else ""
        result.append(Movement(movement.number, track, files.link(score), route))
    return tuple(result), links


def lantern_scores(files: ReleaseFiles) -> tuple[tuple[Part, ...], dict[str, str]]:
    manifest = json.loads(files.path(f"{LANTERN_EDITION}/audit.json").read_text(encoding="utf-8"))
    stamps = manifest["files_sha256"]

    def checked_link(item: str) -> str:
        return files.link(f"{LANTERN_EDITION}/{item}", digest=stamps[item])

    parts = []
    for code, player in sorted(manifest["players"].items()):
        if not re.fullmatch(r"S\d{2}D\d{2}", code):
            raise ValueError(f"Unexpected Lantern part identifier: {code}")
        parts.append(
            Part(
                player["part"],
                checked_link(f"parts/{code}.pdf"),
                checked_link(f"parts/{code}.musicxml"),
            )
        )
    if not parts:
        raise ValueError("Lantern edition contains no player parts")
    return tuple(parts), {
        "lantern_score": checked_link("conductor.pdf"),
        "lantern_xml": checked_link("concert.musicxml"),
        "lantern_written": checked_link("written.musicxml"),
    }


def collect(root: Path, destination: Path) -> Catalog:
    files = ReleaseFiles(root, destination)
    movements = mahler_draft(files)
    festival, festival_links = festival_release(files, movements)
    parts, score_links = lantern_scores(files)
    tracks = {movement.track.key: movement.track for movement in (*movements, *festival)}

    def remember(key: str, title: str, edition: str, path: str) -> None:
        tracks[key] = files.track(key, title, edition, path)

    for key, label in [
        ("neutral", "Neutral synthesis"),
        ("amsterdam", "Amsterdam-fitted playback"),
        ("dupage", "DuPage-fitted playback"),
    ]:
        remember(
            f"lantern-{key}",
            "A Lantern in the Reeds",
            label,
            f"outputs/visiting/lantern/{key}/ensemble.wav",
        )

    for key, label in [
        ("choir", "Full choir"),
        ("S", "Soprano"),
        ("A", "Alto"),
        ("T", "Tenor"),
        ("B", "Bass"),
    ]:
        remember(
            f"choir-{key.lower()}",
            label,
            "Inferred choir · synthesized",
            f"outputs/choir-read/listen/{key}.wav",
        )

    for key, label in [
        ("ensemble", "Connected ensemble"),
        ("quartet", "Quartet only"),
        ("detached", "Fresh attacks"),
        ("fixed", "Fixed vowel resonances"),
    ]:
        remember(
            f"first-light-{key}",
            "Still Water, First Light",
            label,
            f"outputs/cantabile/first-light/{key}.wav",
        )

    remember(
        "turning-stair",
        "The Turning Stair",
        "Original instrumental miniature",
        "outputs/library/ensemble.wav",
    )
    remember(
        "haydn",
        "Haydn · Symphony No. 100",
        "Automatic draft · score readback",
        "outputs/movement/haydn/readback/mix.wav",
    )

    relative = {
        "mahler_desk": DESK_PATH,
        "mahler_book": f"{REVIEW_PATH}/mahler-ii.pdf",
        "mahler_page": "outputs/study-desk/pages/1/page-01.png",
        "andante_pair": "outputs/duo-desk/index.html",
        "urlicht": "outputs/voice-desk/index.html",
        "echo": "outputs/echo-desk/index.html",
        "choir": "outputs/choir-read/listen/index.html",
        "lantern": "outputs/visiting/lantern/listen.html",
        "first_light": "outputs/cantabile/first-light/listen.html",
        "first_light_xml": "outputs/cantabile/first-light/concert.musicxml",
        "turning_stair": "outputs/library/listen.html",
        "license": "LICENSE",
    }
    for key, path in {
        "tern_desk": "outputs/tern/study/desk/index.html",
        "compare_counts": "outputs/count-disputes/index.html",
        "andante_refined": "outputs/andante-desk/index.html",
        "andante_example": "outputs/andante-example/index.html",
        "lantern_teaching": "outputs/selfplay/audition/listen.html",
    }.items():
        if files.path(path).is_file():
            relative[key] = path
    links = {key: files.link(path) for key, path in relative.items()} | score_links | festival_links
    links.update(tern_release(files, tracks))
    return Catalog(movements, festival, tracks, parts, links)
