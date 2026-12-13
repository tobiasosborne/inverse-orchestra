"""The offline document must work on its own, without a model, score or sample bank."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from lxml import html

from scripts import field_guide


def test_catalogue_covers_every_report_and_all_local_links_resolve():
    doc = html.fromstring(field_guide.SOURCE.read_bytes(), parser=html.HTMLParser(encoding="utf-8"))
    ids = doc.xpath("//*[@id]/@id")
    assert len(set(ids)) == len(ids)
    terms = json.loads(doc.get_element_by_id("vocabulary").text)
    keys = {"t-" + row[0] for row in terms}
    assert len(keys) == len(terms)
    assert {"t-f1", "t-precision", "t-recall", "t-onset", "t-ir", "t-metric"} <= keys
    for href in doc.xpath("//a/@href"):
        assert href.startswith("https://") or (href.startswith("#") and href[1:] in set(ids) | keys)
    assert not doc.xpath("//script[@src]|//link[@href]|//iframe|//*[@src]")
    index = json.loads(doc.get_element_by_id("library").text)
    reports = [item[0] for group in index.values() for item in group]
    assert len(reports) == len(set(reports))
    assert set(reports) == {
        p.stem for p in Path("docs/research").glob("*.md") if p.stem != "README"
    }
    assert doc.get_element_by_id("media").text == "{}"


def test_media_builder_is_single_file_and_protects_unrelated_pages(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / field_guide.SOURCE).write_text(field_guide.SOURCE.read_text())
    target = tmp_path / field_guide.TARGET
    monkeypatch.setattr(field_guide, "listening", lambda root: {"title": "bound </script> example"})
    field_guide.build(tmp_path, field_guide.TARGET)
    payload = html.fromstring(target.read_bytes()).get_element_by_id("media").text
    assert json.loads(payload)["title"] == "bound </script> example"
    first = target.read_bytes()
    field_guide.build(tmp_path, field_guide.TARGET)
    assert target.read_bytes() == first
    with pytest.raises(ValueError):
        field_guide.build(tmp_path, field_guide.SOURCE)
    target.write_text("Inverse Orchestra, an unrelated file")
    with pytest.raises(FileExistsError):
        field_guide.build(tmp_path, field_guide.TARGET)
    assert target.read_text() == "Inverse Orchestra, an unrelated file"


def test_compressed_audio_roundtrips_with_a_defined_clock(tmp_path):
    if "MP3" not in sf.available_formats():
        pytest.skip("This libsndfile build has no MP3 support")
    path = tmp_path / "signal.wav"
    rate = 24000
    sf.write(path, 0.24 * np.sin(2 * np.pi * 440 * np.arange(3 * rate) / rate), rate)
    row = field_guide.take("tone", path, 0.75, 1.25)
    y, sr = sf.read(io.BytesIO(base64.b64decode(row["bytes"])))
    assert sr == rate and len(y) == 30000 and row["seconds"] == 1.25
    assert np.abs(y).max() < 1 and len(row["peaks"]) == 220
    with pytest.raises(ValueError):
        field_guide.take("wrong length", path, 1.1, 2)


def test_labs_and_glossary_run_offline(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    only = tmp_path / "guide.html"
    only.write_bytes(field_guide.SOURCE.read_bytes())
    with playwright.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(args=["--disable-gpu"])
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("No local Chromium")
            raise
        for width in (320, 390, 1280):
            p = browser.new_page(offline=True, viewport={"width": width, "height": 920})
            events = []
            p.on("pageerror", events.append)
            p.on(
                "request",
                lambda r, log=events: log.append(r.url) if r.url.startswith("http") else None,
            )
            p.goto(only.as_uri())
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert p.locator("#f1").inner_text() == "80.0%"
            for preset, expected in [("8,8", "66.7%"), ("4,0", "66.7%"), ("7,0", "93.3%")]:
                p.locator(f'[data-grade="{preset}"]').click()
                assert p.locator("#f1").inner_text() == expected
            p.locator("#hits").focus()
            p.keyboard.press("Home")
            assert p.locator("#f1").inner_text() == "0.0%"
            assert p.locator("#p-oboe").inner_text() == "Oboe 57.1%"
            p.locator("#phase").focus()
            p.keyboard.press("End")
            assert p.locator("#sample-error").inner_text() == "4.00"
            p.locator("#phase-align").click()
            assert p.locator("#sample-error").inner_text() == "0.00"
            p.locator('[data-meter="six"]').click()
            assert p.locator("#pulses .strong").count() == 2
            p.locator('a[href="#t-unison"]').click()
            assert p.locator("#word").inner_text() == "Unison"
            p.keyboard.press("Escape")
            p.locator("#find-term").fill("harmonic mean")
            assert p.locator("#t-f1").is_visible()
            p.locator("#find-research").fill("oboe")
            assert p.locator("#reports li:visible").count() > 0
            assert not events
            p.close()
        browser.close()
