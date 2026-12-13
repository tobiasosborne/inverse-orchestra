"""An original pickup, a silence and an independently timed readback."""

import json

import numpy as np
import pytest
import soundfile

from symphony.engraving import score_hash
from symphony.score import Attack, Bar, Chair, Score, Written
from symphony.study_library.catalog import DESK_PATH, ReleaseFiles
from symphony.study_library.comparison import edition, render, roll


@pytest.fixture
def rehearsal(tmp_path):
    source = "source.wav"
    sound = "outputs/symphony/readback/1/mix.wav"
    for path in (source, sound):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(target, np.zeros(12 * 8000, np.float32), 8000)
    desk = tmp_path / DESK_PATH
    desk.parent.mkdir(parents=True)
    desk.write_text("<!doctype html>")
    score = Score(
        (Bar(0, 24, 4, 4), Bar(24, 120, 4, 4)),
        ((0, 0.0), (24, 2.0), (120, 10.0)),
        (Attack(0.06, 0.3, 60, Chair(8), 70, 0.8, 0.9),),
        (Written(0, 0, 24),),
    )
    item = {
        "title": "Test",
        "key": "1",
        "verifiedEdition": True,
        "scoreSha256": score_hash(score),
        "measures": [{"number": i, "meter": [4, 4]} for i in (0, 1)],
        "scoreTimes": [0.0, 2.0, 10.0],
        "tracks": [
            {
                "id": "readback",
                "url": "../symphony/readback/1/mix.wav",
                "duration": 12,
                "cuts": [0.1, 3.1, 11.0],
            }
        ],
    }
    data = {
        "accepted": True,
        "changes": [],
        "stable": [],
        "ledgers": [score_hash(score)] * 2,
        "bars": [2, 2],
        "seconds": [12, 12],
        "blocks": [
            {
                "start": 0,
                "end": 6,
                "seconds": [1, 1],
                "left": 0,
                "right": 0,
                "coverage": 0.9,
                "same_meter": True,
                "difference": 0.0,
                "shift": 0,
            },
            {"start": 6, "end": 12, "coverage": 0.1, "shift": None},
        ],
    }
    return ReleaseFiles(tmp_path, tmp_path), "1", 0, item, source, score, data


def test_card_reads_written_times_and_routes_the_pickup(rehearsal):
    take = edition(*rehearsal)
    assert take["first"] == 0
    assert take["desk"].endswith("#movement=1")
    assert take["clock"] != take["cuts"]
    assert take["notes"] == [[0, 2000, 60, 0]]
    assert roll(Score(rehearsal[5].bars, rehearsal[5].clock, (), ())) == []


@pytest.mark.parametrize("what", ["scoreSha256", "number", "cue", "url", "clock", "cuts"])
def test_mixed_editions_bad_cues_and_bad_links_fail_closed(rehearsal, what):
    item, report = rehearsal[3], rehearsal[-1]
    if what == "scoreSha256":
        item[what] = "f" * 64
    if what == "number":
        item["measures"][0]["number"] = 1
    if what == "cue":
        report["blocks"][0]["seconds"][0] = 2.001
    if what == "url":
        item["tracks"][0]["url"] = "https://example.org/hit.wav"
    if what == "clock":
        item["scoreTimes"][1] = 1.99
    if what == "cuts":
        item["tracks"][0]["cuts"][1] = 11
    with pytest.raises(ValueError):
        edition(*rehearsal)


def test_html_encoder_keeps_text_out_of_script_context():
    label = "</script><script>1</script>"
    page = render([label], "a" * 64)
    assert label not in page
    assert json.loads(page.split('id="pair">')[1].split("</script>")[0])["movements"] == [label]


def test_browser_seeks_in_the_correct_clock_and_disables_gaps(rehearsal, tmp_path):
    tools = pytest.importorskip("playwright.sync_api")
    take = edition(*rehearsal)
    m = {**rehearsal[-1], "takes": [take, take], "key": "1", "title": "Toy"}
    page = tmp_path / "test.html"
    page.write_text(render([m], "a" * 64))
    with tools.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(args=["--disable-gpu"])
        except tools.Error as err:
            if "Executable doesn't exist" in str(err):
                pytest.skip("local Playwright Chromium is unavailable")
            raise
        window = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        errors = []
        window.on("pageerror", errors.append)
        window.goto(page.as_uri() + "#movement=1&window=0")
        assert window.locator("article a").first.get_attribute("href").endswith("=1&bar=0")
        assert window.evaluate("project(1, piece.takes[0].clock, piece.takes[0].cuts)") == 1.6
        window.locator("article button").nth(1).click()
        window.wait_for_function(
            "() => active && active.sound.readyState >= 2 && !active.cursor.hidden", timeout=6000
        )
        assert window.evaluate("active.sound.currentTime") >= 1.59
        window.locator("#next").click()
        assert window.evaluate("!active")
        assert window.locator("article a").first.is_hidden()
        assert window.locator("article button:disabled").count() == 4
        assert window.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors
        browser.close()
