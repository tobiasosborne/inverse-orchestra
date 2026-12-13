import shutil
import subprocess
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
import soundfile

from experiments.reprise import Pair
from experiments.reprise.compare import align
from symphony.echo_desk.build import apply_event_clock, relative_url, write_site
from symphony.echo_desk.comparison import compare_returns
from symphony.performance import SharedConductorMap
from symphony.score import Attack, Bar, Chair, Score, Written


@pytest.fixture
def repeated_score():
    bars = tuple(Bar(i * 96, (i + 1) * 96, 4, 4) for i in range(4))
    clock = ((0, 0.6), (96, 1.8), (192, 3.2), (288, 4.8), (384, 6.4))
    notes = [
        (0, 6, 12, 60, Chair(2)),
        (0, 24, 24, 65, Chair(8)),
        (0, 72, 12, 69, Chair(8)),
        (1, 0, 24, 67, Chair(8)),
        (2, 6, 12, 60, Chair(2)),
        (2, 27, 21, 65, Chair(10)),
        (2, 80, 12, 72, Chair(8)),
        (3, 0, 24, 67, Chair(8)),
    ]
    audio = []
    written = []
    for i, (bar, offset, duration, pitch, chair) in enumerate(notes):
        begin = clock[bar][1] + offset / 96 * (clock[bar + 1][1] - clock[bar][1])
        audio.append(Attack(begin, begin + 0.12, pitch, chair, 58, 0.8, 0.7))
        first = bar * 96 + offset
        written.append(Written(i, first, first + duration))
    return Score(bars, clock, tuple(audio), tuple(written)), Pair(0, 2, 0.8, 0.3, (True, False), 2)


def test_alignment_measures_changes_and_keeps_provisional_ledgers(repeated_score):
    score, hypothesis = repeated_score
    phrase = compare_returns(score, [hypothesis], align)[0]
    assert phrase["supported"] == 1
    assert phrase["stats"] == {"matched": 2, "exact": 1, "changed": 1, "onlyA": 1, "onlyB": 1}
    first, provisional = phrase["bars"]
    assert [row["kind"] for row in first["rows"]] == ["shared", "changed", "onlyA", "onlyB"]
    difference = first["rows"][1]
    assert difference["changes"] == ["Desk", "Onset", "Duration"]
    assert difference["a"]["onsetText"] == "1"
    assert difference["b"]["durationText"] == "7/8"
    assert provisional["aCount"] == provisional["bCount"] == 1
    assert all(
        row["kind"] == "provisional" and bool(row["a"]) != bool(row["b"])
        for row in provisional["rows"]
    )
    assert all(value == 0 for value in provisional["stats"].values())


@pytest.mark.parametrize("damage", ["pitch", "phase", "repeat", "missing", "confirmation"])
def test_alignment_rejects_false_pairs(repeated_score, damage):
    score, hypothesis = repeated_score
    outcome = align(score, hypothesis)
    if damage == "pitch":
        outcome[0]["matches"][0][1], outcome[0]["matches"][1][1] = (
            outcome[0]["matches"][1][1],
            outcome[0]["matches"][0][1],
        )
    elif damage == "phase":
        score = replace(
            score,
            notes=tuple(
                replace(note, start=note.start + 9) if note.attack == 4 else note
                for note in score.notes
            ),
        )
    elif damage == "repeat":
        outcome[0]["only_right"] = [4]
    elif damage == "missing":
        outcome[0]["only_left"].clear()
    else:
        outcome[1]["confirmed"] = True
    with pytest.raises(ValueError):
        compare_returns(score, [hypothesis], lambda *_: outcome)


def _clock_and_tracks(score):
    ticks, ends = map(np.array, zip(*score.clock, strict=True))
    clock = SharedConductorMap(ticks, ends + 0.12, np.zeros(len(ends)))
    tracks = []
    for key, offset, absolute in (
        ("concert", 0.25, ends),
        ("readback", 0.07, ends + 0.12),
        ("performance", 0, ends),
    ):
        tracks.append(
            {
                "key": key,
                "label": key.capitalize(),
                "hint": "Synthetic clock",
                "cuts": list(absolute - offset),
                "duration": 7.0,
                "origin": offset,
                "sampleRate": 16000,
            }
        )
    return clock, tracks


def test_events_keep_written_and_render_clock_separate(repeated_score):
    score, hypothesis = repeated_score
    phrases = compare_returns(score, [hypothesis], align)
    clock, tracks = _clock_and_tracks(score)
    apply_event_clock(phrases, score, clock, tracks)
    event = phrases[0]["bars"][0]["rows"][0]["a"]
    assert event["draftCue"] == pytest.approx(0.675)
    assert event["readbackCue"] == pytest.approx(0.795)
    original = deepcopy(tracks)
    original[1]["duration"] = 3
    with pytest.raises(ValueError, match="does not cover"):
        apply_event_clock(phrases, score, clock, original)


def test_node_phase_map_keeps_offsets_on_switch():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is unavailable")
    script = Path("symphony/echo_desk/assets/desk.js").resolve()
    text = """
const assert = require("node:assert/strict");
const {timeAt, phaseAt, sampleTolerance, clockLabel} = require(process.argv[1]);
const cuts = [.35, 1.55, 2.95, 4.55, 6.15];
assert.equal(timeAt(cuts,0,2,0), .35);
assert.equal(timeAt(cuts,2,2,0), 2.95);
const t = timeAt(cuts,0,2,.75);
assert.ok(Math.abs(phaseAt(cuts,0,2,t)-.75) < 1e-10);
assert.ok(Math.abs(timeAt(cuts,2,2,.75) - 4.15) < 1e-10);
assert.equal(timeAt(cuts,2,2,8), 6.15);
assert.equal(phaseAt(cuts,2,2,0), 0);
assert.equal(phaseAt(cuts,2,2,10), 2);
assert.ok(phaseAt(cuts,0,2,1.549999 + sampleTolerance(24000)) >= 1);
const clock = {
  bars: [0, 96, 192, 288, 384],
  ticks: [0, 48, 96, 192, 240, 288, 384],
  seconds: [.35, .59, 1.55, 2.95, 4.07, 4.55, 6.15]
};
assert.equal(timeAt(cuts,0,2,.5,clock), .59);
assert.equal(timeAt(cuts,2,2,.5,clock), 4.07);
assert.ok(Math.abs(phaseAt(cuts,2,2,4.07,clock)-.5) < 1e-10);
assert.equal(clockLabel(59.997), "1:00.00");
"""
    subprocess.run([node, "-e", text, str(script)], check=True)


def _bundle(tmp_path, score, hypothesis):
    site = tmp_path / "desk"
    site.mkdir()
    sources = tmp_path / "local music #1"
    sources.mkdir()
    tracks_data, tracks = _clock_and_tracks(score)
    for track in tracks:
        path = sources / f"{track['key']}.wav"
        t = np.arange(16000 * 7) / 16000
        soundfile.write(path, 0.025 * np.sin(2 * np.pi * 330 * t), 16000)
        track["url"] = relative_url(path, site)
        assert "%23" in track["url"]
    phrases = compare_returns(score, [hypothesis], align)
    apply_event_clock(phrases, score, tracks_data, tracks)
    for phrase in phrases:
        for bar in phrase["bars"]:
            bar["aPrint"] = bar["bPrint"] = None
    data = {
        "title": "Synthetic <music>",
        "composer": "Synthetic",
        "movement": "Two phrases",
        "attribution": {
            "performers": "Synthetic test player",
            "venue": "Synthetic",
            "date": "2000",
            "imslp": "test",
            "source": "https://example.invalid/",
            "license": "Synthetic input",
            "edition": "Synthetic output",
        },
        "tracks": tracks,
        "links": {"conductor": "../conductor.pdf", "concertXml": "../score.musicxml", "parts": {}},
        "phrases": phrases,
    }
    write_site(site, data)
    index = site / "index.html"
    assert "<music>" not in index.read_text(encoding="utf-8")
    return index


def test_local_browser_ab_at_corresponding_times(repeated_score, tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    index = _bundle(tmp_path, *repeated_score)
    with playwright.sync_playwright() as runtime:
        binary = Path(runtime.chromium.executable_path)
        if not binary.is_file():
            pytest.skip("No installed local Chromium")
        with runtime.chromium.launch(
            executable_path=str(binary), args=["--no-sandbox", "--disable-gpu"]
        ) as browser:
            page = browser.new_page(viewport={"width": 1280, "height": 900}, offline=True)
            errors, remote = [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "request",
                lambda request: (
                    remote.append(request.url)
                    if request.url.startswith(("http:", "https:"))
                    else None
                ),
            )
            page.goto(index.as_uri())

            def wait(expression):
                deadline = monotonic() + 6
                while monotonic() < deadline:
                    if page.evaluate(expression):
                        return
                    page.wait_for_timeout(20)
                pytest.fail("The offline browser did not reach " + expression)

            wait("() => Math.abs(document.querySelector('audio').currentTime - .35) < .02")
            page.evaluate(
                "() => {const e=document.getElementById('seek');e.value='.5';e.dispatchEvent(new Event('input'));}"
            )
            wait("() => Math.abs(document.querySelector('audio').currentTime - .95) < .02")
            page.get_by_role("button", name="B", exact=True).click()
            wait("() => Math.abs(document.querySelector('audio').currentTime - 3.75) < .02")
            page.get_by_label("Audio", exact=True).select_option("1")
            wait("() => Math.abs(document.querySelector('audio').currentTime - 4.05) < .02")
            page.get_by_role("button", name="Alternate A/B", exact=True).click()
            page.get_by_role("button", name="Play", exact=True).click()
            wait("() => !document.querySelector('audio').paused")
            page.evaluate("() => {document.querySelector('audio').currentTime = 4.68;}")
            wait("() => document.getElementById('side-a').getAttribute('aria-pressed') === 'true'")
            page.get_by_role("button", name="Pause", exact=True).click()
            page.get_by_role("button", name="Next bar pair").click()
            assert (
                page.locator("#comparison-status").text_content()
                == "Provisional link · independent attack lists"
            )
            assert page.locator("#differences").is_disabled()
            page.set_viewport_size({"width": 390, "height": 810})
            assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
            assert errors == []
            assert remote == []
