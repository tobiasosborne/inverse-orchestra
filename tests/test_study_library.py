import base64
import hashlib
import json
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest
import soundfile

from symphony.study_library import build_library
from symphony.study_library.catalog import DESK_PATH, FESTIVAL_DESK, LANTERN_EDITION, ReleaseFiles

HTML = '<!doctype html><html lang="en"><title>Release fixture</title><p>Fixture</p></html>'
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAD0lEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
)
MUSICXML = b"""<?xml version="1.0"?>
<score-partwise version="4.0">
<part-list><score-part id="P1"><part-name>Flute</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions></attributes>
<note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>
</measure></part></score-partwise>
"""


def write(root, relative, content):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def tiny_pdf():
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>",
        b"<< /Length 0 >>\nstream\n\nendstream",
    ]
    content = b"%PDF-1.4\n"
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(content))
        content += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(content)
    content += b"xref\n0 5\n0000000000 65535 f \n"
    content += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    return content + f"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


def wav(path, duration=12.375, *, subtype="PCM_16"):
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = 8000
    t = np.arange(round(duration * rate)) / rate
    sample = 0.1 * np.sin(2 * np.pi * 440 * t)
    soundfile.write(path, np.column_stack((sample, sample)), rate, subtype=subtype)


def desk_manifest():
    return {
        "movements": [
            {
                "key": str(key),
                "title": f"Movement {key}",
                "links": [
                    {
                        "label": "Conductor PDF",
                        "url": f"../symphony/review/{key}/conductor.pdf",
                    }
                ],
                "tracks": [
                    {
                        "id": "readback",
                        "url": f"../symphony/readback/{key}/mix.wav",
                        "duration": 12.375,
                    }
                ],
            }
            for key in range(1, 6)
        ]
    }


def write_desk(root, manifest, relative=DESK_PATH):
    head = '<script id="desk-data" type="application/json">'
    write(root, relative, HTML.replace("</html>", f"{head}{json.dumps(manifest)}</script></html>"))


@pytest.fixture
def releases(tmp_path):
    root = tmp_path / "workspace with spaces"
    write_desk(root, desk_manifest())
    for key in range(1, 6):
        write(root, f"outputs/symphony/review/{key}/conductor.pdf", tiny_pdf())
        wav(root / f"outputs/symphony/readback/{key}/mix.wav", subtype="FLOAT")
    write(root, "outputs/symphony/review/mahler-ii.pdf", tiny_pdf())
    write(root, "outputs/study-desk/pages/1/page-01.png", PNG)

    hashes = {}
    players = {"S00D01": {"part": "Flute I"}, "S08D01": {"part": "Violin I & chair"}}
    for path in ["conductor.pdf", "concert.musicxml", "written.musicxml"] + [
        f"parts/{code}.{ext}" for code in players for ext in ["pdf", "musicxml"]
    ]:
        blob = tiny_pdf() if path.endswith(".pdf") else MUSICXML
        hashes[path] = hashlib.sha256(blob).hexdigest()
        write(root, f"{LANTERN_EDITION}/{path}", blob)
    write(
        root,
        f"{LANTERN_EDITION}/audit.json",
        json.dumps({"players": players, "files_sha256": hashes}),
    )

    for release in [
        "duo-desk/index.html",
        "voice-desk/index.html",
        "echo-desk/index.html",
        "choir-read/listen/index.html",
        "visiting/lantern/listen.html",
        "cantabile/first-light/listen.html",
        "library/listen.html",
    ]:
        write(root, f"outputs/{release}", HTML)
    write(root, "outputs/cantabile/first-light/concert.musicxml", MUSICXML)
    write(root, "LICENSE", "AGPL-3.0-only fixture\n")

    for key in ["neutral", "amsterdam", "dupage"]:
        wav(root / f"outputs/visiting/lantern/{key}/ensemble.wav")
    for key in ["choir", "S", "A", "T", "B"]:
        wav(root / f"outputs/choir-read/listen/{key}.wav", duration=13.125)
    for key in ["ensemble", "quartet", "detached", "fixed"]:
        wav(root / f"outputs/cantabile/first-light/{key}.wav")
    wav(root / "outputs/library/ensemble.wav")
    wav(root / "outputs/movement/haydn/readback/mix.wav")
    return root


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.images = []
        self.tracks = {}
        self.has_audio = False
        self.autoplay = False
        self.inside_track_data = False
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "a":
            self.links.append(attributes["href"])
        elif tag == "img":
            self.images.append(attributes["src"])
        elif tag == "audio":
            self.has_audio = True
            self.autoplay = "autoplay" in attributes
        elif tag == "script":
            self.inside_track_data = attributes.get("id") == "library-data"

    def handle_endtag(self, tag):
        if tag == "script":
            self.inside_track_data = False

    def handle_data(self, data):
        if self.inside_track_data:
            self.tracks = json.loads(data)


def test_build_relative_links_and_durations(releases):
    path = build_library(releases)
    library = Page(path)
    assert library.has_audio and not library.autoplay
    assert len(library.tracks) == 19
    assert set(library.images) == {"../study-desk/pages/1/page-01.png"}
    for href in library.links + library.images:
        url = urlsplit(href)
        if url.scheme:
            assert url.scheme == "https"
        elif url.path:
            assert (path.parent / unquote(url.path)).is_file(), href
    for track in library.tracks.values():
        url = urlsplit(track["url"])
        assert not url.scheme and not url.netloc and not url.query and not url.fragment
        info = soundfile.info(path.parent / unquote(url.path))
        assert track["duration"] == info.frames / info.samplerate
    for key in range(1, 6):
        assert f"../study-desk/index.html#movement={key}" in library.links
        assert f"../symphony/review/{key}/conductor.pdf" in library.links
    assert "../visiting/lantern-edition/parts/S08D01.musicxml" in library.links
    assert "../visiting/lantern-edition/parts/S08D01.pdf" in library.links
    assert "../selfplay/audition/listen.html" not in library.links
    assert "../andante-desk/index.html" not in library.links
    assert "../festival/desk/index.html" not in library.links
    assert "Violin I &amp; chair" in path.read_text(encoding="utf-8")
    assert set(path.parent.iterdir()) == {path}
    original = path.read_bytes()
    assert build_library(releases) == path
    assert path.read_bytes() == original


def test_optional_releases_are_added_atomically(releases, monkeypatch):
    visits = set()
    original_path = ReleaseFiles.path

    def observed_path(self, relative):
        if relative.startswith("outputs/festival/"):
            visits.add(relative)
        return original_path(self, relative)

    monkeypatch.setattr(ReleaseFiles, "path", observed_path)
    combined = "outputs/festival/edition/mahler-ii.pdf"
    write(releases, combined, tiny_pdf())
    path = build_library(releases)
    assert "festival-1" not in Page(path).tracks
    write(releases, "outputs/andante-desk/index.html", HTML)
    write(releases, "outputs/selfplay/audition/listen.html", HTML)
    write(releases, "outputs/count-disputes/index.html", HTML)

    expected = {combined, FESTIVAL_DESK}
    for key in range(1, 6):
        score = f"outputs/festival/edition/{key}/conductor.pdf"
        audio = f"outputs/festival/readback/{key}/ensemble.wav"
        expected.update((score, audio))
        write(releases, score, tiny_pdf())
        wav(releases / audio, duration=9.25)
    build_library(releases)
    library = Page(path)
    assert len(library.tracks) == 24
    assert library.tracks["festival-5"]["duration"] == 9.25
    assert "../andante-desk/index.html" in library.links
    assert "../selfplay/audition/listen.html" in library.links
    assert "../count-disputes/index.html" in library.links
    assert "../festival/desk/index.html" not in library.links
    assert "../festival/edition/mahler-ii.pdf" in library.links
    assert "../festival/edition/3/conductor.pdf" in library.links
    assert "../symphony/review/3/conductor.pdf" in library.links
    assert visits == expected

    manifest = desk_manifest()
    write_desk(releases, {"movements": manifest["movements"][:-1]}, FESTIVAL_DESK)
    build_library(releases)
    assert "../festival/desk/index.html" not in Page(path).links

    write_desk(releases, manifest, FESTIVAL_DESK)
    build_library(releases)
    library = Page(path)
    assert len(library.tracks) == 24
    assert "../festival/desk/index.html" in library.links
    for key in range(1, 6):
        assert f"../festival/desk/index.html#movement={key}" in library.links
        assert f"../study-desk/index.html#movement={key}" in library.links
    assert visits == expected


def test_failed_refresh_leaves_previous_page_untouched(releases):
    path = build_library(releases)
    original = path.read_bytes()
    write(releases, f"{LANTERN_EDITION}/parts/S00D01.pdf", tiny_pdf() + b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        build_library(releases)
    assert path.read_bytes() == original
    assert set(path.parent.iterdir()) == {path}


def test_missing_required_link_is_reported(releases):
    (releases / "outputs/duo-desk/index.html").unlink()
    with pytest.raises(FileNotFoundError, match="duo-desk/index.html"):
        build_library(releases)
    assert not (releases / "outputs/library-desk").exists()


@pytest.mark.parametrize("change", ["wrong-link", "wrong-duration"])
def test_draft_metadata_must_match_local_assets(releases, change):
    manifest = desk_manifest()
    readback = manifest["movements"][1]["tracks"][0]
    if change == "wrong-link":
        readback["url"] = "../symphony/readback/3/mix.wav"
        message = "URL disagrees"
    else:
        readback["duration"] = 12.475
        message = "duration disagrees"
    write_desk(releases, manifest)
    with pytest.raises(ValueError, match=message):
        build_library(releases)


def test_output_refuses_to_replace_other_pages(releases):
    path = write(releases, "some other page.html", HTML)
    with pytest.raises(ValueError, match="outside the study library"):
        build_library(releases, path)
    assert path.read_text(encoding="utf-8") == HTML


def test_invalid_audio_and_special_characters(releases):
    files = ReleaseFiles(releases, releases / "outputs/space #2")
    name = "outputs/released études #6.wav"
    wav(releases / name, duration=3.625)
    assert files.track("fixture", "Fixture", "", name).url == "../released%20%C3%A9tudes%20%236.wav"
    write(releases, name, b"wrong format")
    with pytest.raises(ValueError, match="Cannot read WAV"):
        files.track("fixture", "Fixture", "", name)
    with pytest.raises(ValueError, match="direct file"):
        files.link("../another-root/read.wav")


def add_tern(releases):
    root = "outputs/play-midi/the-tern"
    midi = write(releases, f"{root}/neutral/the-tern.mid", b"MThd")
    for key in ("neutral", "amsterdam", "dupage", "procedural"):
        wav_path = releases / root / key / "ensemble.wav"
        wav(wav_path)
        settings = {
            "format": "inverse-orchestra/midi-playback-1",
            "input_sha256": hashlib.sha256(midi.read_bytes()).hexdigest(),
            "backend": "procedural" if key == "procedural" else "library",
            "profile": "neutral" if key == "procedural" else key,
            "overrides": [],
            "sha256": {"ensemble.wav": hashlib.sha256(wav_path.read_bytes()).hexdigest()},
        }
        write(releases, f"{root}/{key}/receipt.json", json.dumps(settings))
    return midi


def test_synchronized_midi_takes_require_the_same_input(releases):
    midi = add_tern(releases)
    write(releases, "outputs/tern/study/desk/index.html", HTML)
    page = Page(build_library(releases))
    assert len(page.tracks) == 23
    assert "../tern/study/desk/index.html" in page.links
    assert "../play-midi/the-tern/neutral/the-tern.mid" in page.links
    midi.write_bytes(b"other")
    with pytest.raises(ValueError, match="Different MIDI"):
        build_library(releases)


def test_offline_browser_transport(releases):
    playwright = pytest.importorskip("playwright.sync_api")
    add_tern(releases)
    path = build_library(releases)
    with playwright.sync_playwright() as browser_library:
        try:
            browser = browser_library.chromium.launch(
                args=["--disable-gpu", "--renderer-process-limit=1"]
            )
        except playwright.Error as err:
            if "Executable doesn't exist" in str(err):
                pytest.skip("local Playwright Chromium is unavailable")
            raise
        for width, height in [(1440, 900), (390, 844)]:
            page = browser.new_page(viewport={"width": width, "height": height}, offline=True)
            requests = []
            errors = []
            page.on("request", lambda request, requests=requests: requests.append(request.url))
            page.on("pageerror", errors.append)
            page.on(
                "console",
                lambda message, errors=errors: (
                    errors.append(message.text) if message.type == "error" else None
                ),
            )
            page.goto(path.as_uri())

            audio = page.locator("audio")
            page.wait_for_function("() => document.querySelector('audio').readyState >= 1")
            assert audio.evaluate("(a) => [a.paused, a.currentTime, a.duration]") == [
                True,
                0,
                12.375,
            ]
            assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")

            page.get_by_text("Play neutral rendering", exact=True).click()
            page.wait_for_function("() => document.querySelector('audio').currentTime > .1")
            assert page.get_by_text("Pause neutral rendering", exact=True).is_visible()
            page.get_by_role("button", name="Pause selected track").click()
            assert audio.evaluate("(a) => a.paused")

            seek = page.get_by_role("slider", name="Playback position")
            box = seek.bounding_box()
            assert box is not None
            page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            assert audio.evaluate("(a) => a.currentTime") == pytest.approx(6.1875, abs=0.25)
            page.locator("h1").click()
            page.keyboard.press("ArrowRight")
            assert audio.evaluate("(a) => a.currentTime") == pytest.approx(11.1875, abs=0.25)

            volume = page.get_by_role("slider", name="Volume level")
            volume.focus()
            page.keyboard.press("Home")
            assert audio.evaluate("(a) => a.volume") == 0
            page.keyboard.press("End")
            assert audio.evaluate("(a) => a.volume") == 1
            page.get_by_role("button", name="Mute", exact=True).click()
            assert audio.evaluate("(a) => a.muted")
            page.locator("h1").click()
            page.keyboard.press("m")
            assert not audio.evaluate("(a) => a.muted")
            page.keyboard.press("Space")
            assert not audio.evaluate("(a) => a.paused")

            page.locator('button[data-track="choir-s"]').click()
            page.wait_for_function(
                "() => { const a = document.querySelector('audio'); "
                "return a.readyState >= 1 && a.currentSrc.endsWith('/S.wav'); }"
            )
            assert page.locator("#track-title").inner_text() == "Soprano"
            assert audio.evaluate("(a) => a.duration") == 13.125
            assert audio.evaluate("(a) => a.currentTime") < 1
            page.locator('button[data-track="tern-amsterdam"]').click()
            page.wait_for_function(
                "() => audio.currentSrc.includes('tern/amsterdam') && audio.readyState >= 2"
            )
            audio.evaluate("(a) => { a.currentTime = 5; }")
            page.locator('button[data-track="tern-dupage"]').click()
            page.wait_for_function(
                "() => audio.currentSrc.includes('tern/dupage') && audio.readyState >= 2"
            )
            assert 4.9 <= audio.evaluate("(a) => a.currentTime") < 7
            assert not errors
            assert requests and all(url.startswith("file:") for url in requests)
            page.close()
        browser.close()
