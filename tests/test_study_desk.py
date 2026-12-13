import json
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from time import monotonic
from urllib.parse import unquote

import numpy as np
import pytest
import soundfile
from reportlab.pdfgen import canvas

from experiments.provenance import file_sha256
from symphony.engraving import score_hash
from symphony.performance import PerformanceConfig
from symphony.performance.config import stable_hash
from symphony.score import Attack, Bar, Chair, Score, Written
from symphony.study import MovementInput, build_desk
from symphony.study.clock import audio_timeline, section_audit
from symphony.study.pdf import map_pages, parse_boxes


def _word(label, x, y, height=6.4):
    line = f'<word xMin="{x - len(str(label)) * 4}" yMin="{y}" xMax="{x}" yMax="{y + height}">{label}</word>'
    return line.encode()


def _boxes(page_words):
    lines = []
    for words in page_words:
        lines += [b'<page width="600" height="800">', *words, b"</page>"]
    return parse_boxes(lines)


def test_printed_geometry_and_clock_ranges_are_distinct():
    pages = _boxes(
        [
            [_word(1, 41, 28), _word(3, 250, 146), b"<word>\x07</word>"],
            [_word(2, 45, 28), _word(5, 65, 48), _word(8, 65, 350), _word(9, 250, 342, 7.2)],
            [_word(3, 41, 28), _word(12, 65, 52), _word(18, 65, 411)],
        ]
    )
    nav = map_pages(pages, list(range(24)), verified=True, rehearsal_interval=4)
    assert nav["systemLabels"] == 4
    assert nav["rehearsalLabels"] == 1
    assert [page["start"] for page in nav["pages"]] == [0, 5, 12]
    assert nav["bars"][0] == {"page": 0, "kind": "opening"}
    assert nav["bars"][5] == {"page": 1, "kind": "system"}
    assert nav["bars"][6] == {"page": 1, "kind": "range"}
    assert nav["bars"][9] == {"page": 1, "kind": "rehearsal"}
    assert nav["bars"][23] == {"page": 2, "kind": "range"}


def test_gapped_or_unbound_pages_do_not_invent_coordinates():
    pages = _boxes(
        [
            [],
            [_word(5, 65, 48), _word(8, 65, 350)],
            [],
            [_word(17, 65, 52), _word(21, 65, 411)],
        ]
    )
    nav = map_pages(pages, list(range(24)), verified=True)
    assert nav["bars"][6] == {"page": 1, "kind": "between"}
    assert nav["bars"][10] is None
    assert nav["bars"][16] is None
    assert not map_pages(_boxes([[]]), list(range(1, 5)))["bars"][0]


@pytest.fixture
def bundle(tmp_path):
    project = tmp_path / "source & #1"
    project.mkdir()
    bars = (Bar(0, 24, 4, 4), Bar(24, 120, 4, 4), Bar(120, 216, 4, 4))
    clock = ((0, 0.15), (24, 0.73), (120, 2.71), (216, 4.7))
    attacks = (
        Attack(0.25, 0.4, 69, Chair(8), 72, 0.9, 0.7),
        Attack(0.9, 1.2, 74, Chair(2), 60, 0.6, 0.4),
        Attack(3.0, 3.05, 78, Chair(2), 56, 0.5, 0.3),
    )
    score = Score(bars, clock, attacks, (Written(0, 0, 24), Written(1, 24, 120)))
    score_path = project / "draft.json"
    score.save(score_path)
    pdf = project / "conductor.pdf"
    draw = canvas.Canvas(str(pdf), pagesize=(600, 800))
    for label in (None, 1, 2):
        draw.setFont("Helvetica", 8)
        if label is not None:
            draw.drawRightString(65, 800 - 56, str(label))
        draw.drawString(150, 710, "Synthetic conductor page")
        for offset in range(0, 40, 8):
            draw.line(70, 680 + offset, 545, 680 + offset)
        draw.showPage()
    draw.save()
    wave = project / "mix.wav"
    t = np.arange(60000) / 12000
    soundfile.write(wave, 0.03 * np.sin(2 * np.pi * 440 * t), 12000)
    audit = project / "audit.json"
    payload = {
        "score_sha256": score_hash(score),
        "files_sha256": {"conductor.pdf": file_sha256(pdf)},
        "measures": len(score.bars),
        "written_attacks": len(score.notes),
        "players": {chair.code: {} for chair in score.chairs},
        "presentation": {
            "title": "Synthetic study",
            "subtitle": "Anonymous test",
            "composer": "",
            "rehearsal_interval": 0,
        },
        "audits": {"conductor.pdf": {"pages": 3}},
    }
    audit.write_text(json.dumps(payload), encoding="utf-8")
    return score, MovementInput(
        "case", score_path, pdf, wave, title="Anonymous <test>", edition_audit=audit
    )


def test_audio_clock_and_measure_evidence(bundle):
    score, move = bundle
    timeline = audio_timeline(score, score_hash(score), move.readback, origin=0.5)
    assert timeline["sync"] == "supplied"
    assert timeline["cuts"] == pytest.approx([-0.35, 0.23, 2.21, 4.2])
    assert timeline["covered"] == 3
    report = section_audit(score)
    assert report["measures"][0]["number"] == 0
    assert report["summary"]["attacks"] == 2
    assert report["measures"][1]["outside"] == 1
    assert report["measures"][2]["confidence"] is None
    with pytest.raises(ValueError, match="no overlapping"):
        audio_timeline(score, score_hash(score), move.readback, origin=-30)


def test_archived_render_receipt_and_wav_hash(bundle):
    score, move = bundle
    directory = move.readback.parent
    config = {
        **PerformanceConfig(sample_rate=12000).to_dict(),
        "version": "inverse-orchestra/performance-1",
    }
    manifest = {
        "version": config["version"],
        "config": config,
        "config_sha256": stable_hash(config),
        "sample_rate": 12000,
        "mode": "readback",
        "score_sha256": stable_hash(
            {k: v for k, v in score.payload().items() if k != "ticks_per_quarter"}
        ),
        "window_start_s": 0.0,
        "window_end_s": 5.0,
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = {
        "ledger": score_hash(score),
        "attacks": len(score.notes),
        "desks": len(score.chairs),
        "mode": "readback",
        "seconds": 5.0,
        "files": {
            "manifest.json": file_sha256(manifest_path),
            "mix.wav": file_sha256(move.readback),
        },
    }
    (directory / "report.json").write_text(json.dumps(report), encoding="utf-8")
    data = audio_timeline(score, score_hash(score), move.readback, receipt=directory)
    assert data["sync"] == "rendered"
    assert data["maxClockAdjustmentMs"] > 0
    assert data["cuts"][0] == pytest.approx(score.clock[0][1])
    with move.readback.open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="provenance"):
        audio_timeline(score, score_hash(score), move.readback, receipt=directory)


def _require_poppler():
    if not shutil.which("pdftotext") or not shutil.which("pdftocairo"):
        pytest.skip("Poppler is unavailable")


def _page_data(index):
    source = index.read_text(encoding="utf-8")
    text = re.search(
        r'<script id="desk-data" type="application/json">(.*?)</script>', source
    ).group(1)
    return json.loads(text)


def test_local_bundle_round_trip(bundle, tmp_path):
    _require_poppler()
    _, move = bundle
    index = build_desk([move], tmp_path / "different" / "desk", workers=1, scale=1200)
    payload = _page_data(index)
    stored = payload["movements"][0]
    assert stored["title"] == "Anonymous <test>"
    assert "<test>" not in index.read_text(encoding="utf-8")
    assert payload["title"] == "Synthetic study"
    assert [page["start"] for page in stored["pages"]] == [0, 1, 2]
    assert all((index.parent / page["url"]).is_file() for page in stored["pages"])
    path = stored["tracks"][0]["url"]
    assert "%23" in path and "file:" not in path
    assert (index.parent / unquote(path)).resolve() == move.readback
    assert stored["verifiedEdition"]
    wrong = replace(move, edition_audit_sha256="0" * 64)
    with pytest.raises(ValueError, match="audit fingerprint"):
        build_desk([wrong], tmp_path / "wrong-digest")
    with pytest.raises(FileExistsError):
        build_desk([move], index.parent)
    move.pdf.write_bytes(move.pdf.read_bytes() + b"\n% changed")
    with pytest.raises(ValueError, match="does not match"):
        build_desk([move], tmp_path / "altered")


def test_anonymous_draft_keeps_pdf_and_audio_uncertainty_visible(bundle, tmp_path):
    _require_poppler()
    _, move = bundle
    unbound = replace(move, edition_audit=None, original=move.readback)
    index = build_desk([unbound], tmp_path / "anonymous", scale=1200)
    stored = _page_data(index)["movements"][0]
    assert not stored["verifiedEdition"]
    assert stored["tracks"][0]["sync"] == "assumed"
    assert stored["systemLabels"] == 0
    assert [item["label"] for item in stored["links"]] == ["Conductor PDF", "Original recording"]


def test_browser_navigation_math_in_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is unavailable")
    path = Path("symphony/study/assets/desk.js").resolve()
    code = """
const assert = require("node:assert/strict");
const {barAt, spanOf, mediaTime, translateTime, timeText, routeOf} = require(process.argv[1]);
assert.equal(barAt([1, 3, 7, 9], 3), 1);
assert.equal(barAt([1, 3, 7, 9], .2), 0);
assert.equal(barAt([1, 3, 7, 9], 10), 2);
assert.equal(barAt([.1, 1.9123456, 3], mediaTime(1.912333, 24000)), 1);
assert.deepEqual(spanOf([-.2, .4, 2, 4], 3, 0, 1), [0, 2]);
assert.deepEqual(spanOf([-.2, .4, 2, 4], 3, 2), [2, 3]);
assert.equal(spanOf([1, 2, 3, 4], 1, 2), null);
assert.equal(translateTime([1, 3, 7], [.2, 4, 8], 5), 6);
assert.equal(timeText(3682), "1:01:22");
assert.deepEqual(routeOf("#movement=2&bar=0"), {movement: "2", bar: 0});
"""
    subprocess.run([node, "-e", code, str(path)], check=True)


def test_offline_browser_transport_without_server(bundle, tmp_path):
    _require_poppler()
    playwright = pytest.importorskip("playwright.sync_api")
    _, move = bundle
    hearing = move.readback.with_name("hearing.wav")
    shutil.copyfile(move.readback, hearing)
    move = replace(move, hearing=hearing, hearing_origin=0.4)
    index = build_desk([move], tmp_path / "browser-desk", workers=1, scale=1200)
    with playwright.sync_playwright() as runtime:
        executable = Path(runtime.chromium.executable_path)
        if not executable.is_file():
            pytest.skip("No installed local Chromium")
        with runtime.chromium.launch(
            executable_path=str(executable), args=["--no-sandbox"]
        ) as browser:
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            events, remote = [], []
            page.on("pageerror", lambda err: events.append(str(err)))
            page.on(
                "request",
                lambda request: (
                    remote.append(request.url)
                    if request.url.startswith(("http:", "https:"))
                    else None
                ),
            )
            page.goto(index.as_uri())
            assert page.locator("#workspace").is_visible()
            page.locator("#home-link").click()
            page.get_by_role("link", name=re.compile("Anonymous")).click()

            def wait(expression):
                deadline = monotonic() + 5
                while monotonic() < deadline:
                    if page.evaluate(expression):
                        return
                    page.wait_for_timeout(25)
                pytest.fail("The offline browser did not reach " + expression)

            wait("() => document.querySelector('audio').readyState >= 1")
            page.get_by_role("button", name="Next page").click()
            wait("() => document.getElementById('bar').value === '1'")
            wait("() => Math.abs(document.querySelector('audio').currentTime - .73) < .02")
            page.get_by_label("Audio track").select_option("hearing")
            wait("() => Math.abs(document.querySelector('audio').currentTime - .33) < .02")
            assert page.locator("#bar").input_value() == "1"
            page.get_by_role("button", name="Fit page", exact=True).click()
            assert page.locator("#fit-page").get_attribute("aria-pressed") == "true"
            page.get_by_role("button", name="Loop", exact=True).click()
            assert page.locator("#loop").get_attribute("aria-pressed") == "true"
            page.get_by_role("button", name="Play", exact=True).click()
            wait("() => document.querySelector('audio').currentTime > .43")
            page.evaluate("() => { document.querySelector('audio').currentTime = 2.45; }")
            wait("() => document.querySelector('audio').currentTime < .85")
            page.get_by_role("button", name="Pause", exact=True).click()
            assert not page.locator("#sheet").evaluate("(el) => !el.complete || !el.naturalWidth")
            assert events == []
            assert remote == []
