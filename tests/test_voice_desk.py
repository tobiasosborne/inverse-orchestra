import base64
import json
import re
import shutil
import subprocess
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
import soundfile

from experiments.provenance import file_sha256
from symphony.score import Attack, Bar, Chair, Score, Written
from symphony.voice_desk.audio import SR, check_stem_sum, pack_audio, sealed_outputs
from symphony.voice_desk.build import contours, write_site


def _wave(path, peak, duration=4, subtype="PCM_24"):
    time = np.arange(round(duration * SR)) / SR
    data = peak * np.sin(2 * np.pi * 330 * time)
    soundfile.write(path, np.column_stack((data, data)), SR, subtype=subtype)


def test_stems_and_lossless_offline_package(tmp_path):
    files = {name: tmp_path / (name + ".wav") for name in ("solo", "orchestra", "ensemble")}
    for role, peak in (("solo", 0.16), ("orchestra", 0.04), ("ensemble", 0.20)):
        _wave(files[role], peak)
    check = check_stem_sum(files, 4 * SR)
    assert check["sumErrorLsb"] <= 2
    script = tmp_path / "stem.js"
    assert pack_audio(files["solo"], script, "fixture") == 4 * SR
    raw = re.search(r'window.voiceDeskAudio\("fixture", "([^"]+)"\);', script.read_text()).group(1)
    path = tmp_path / "test.flac"
    path.write_bytes(base64.b64decode(raw))
    decoded, rate = soundfile.read(path, dtype="int32")
    expected, _ = soundfile.read(files["solo"], dtype="int32")
    assert rate == SR and np.array_equal(decoded, expected)
    _wave(files["ensemble"], 0.30)
    with pytest.raises(ValueError, match="do not reproduce"):
        check_stem_sum(files, 4 * SR)


def test_release_verification_does_not_open_historical_inputs(tmp_path):
    file = tmp_path / "render.json"
    file.write_text('{"release":"example"}')
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"inputs": {"nonexistent/private/take.wav": "0" * 64}}))
    seal = {
        "format": 1,
        "freeze": file_sha256(freeze),
        "outputs": {"example/frozen/render.json": file_sha256(file)},
    }
    (tmp_path / "seal.json").write_text(json.dumps(seal))
    assert sealed_outputs(tmp_path, ("render.json",))[0]["render.json"] == file_sha256(file)
    file.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        sealed_outputs(tmp_path, ("render.json",))


def test_contour_keeps_unplaced_heard_note_separate():
    voice = Chair(12)
    accompaniment = Chair(10)
    score = Score(
        (Bar(0, 72, 6, 8, -5),),
        ((0, 0.8), (72, 2.8)),
        (
            Attack(0.2, 0.5, 61, voice, 62, 0.8, 0.7),
            Attack(0.8, 1.4, 63, voice, 60, 0.8, 0.7),
            Attack(1, 1.3, 60, accompaniment, 70, 0.8, 0.7),
        ),
        (Written(1, 0, 24), Written(2, 8, 20)),
    )
    colours = [
        {"start_s": 0.2, "end_s": 0.5, "pitch": 61, "vowel": "e", "end_vowel": None},
        {"start_s": 0.8, "end_s": 1.4, "pitch": 63, "vowel": "e", "end_vowel": "o"},
    ]
    result = contours(score, colours)
    first = result["performance"][0]
    assert first["label"] == "D♭4"
    assert first["written"] is False
    assert [note["id"] for note in result["readback"]] == [1]
    assert result["readback"][0]["stop"] == pytest.approx(1.4666666667)
    assert result["performance"][1]["colour"] == ["e", "o"]
    colours[0]["vowel"] = "words"
    with pytest.raises(ValueError, match="colour codes"):
        contours(score, colours)


def test_node_mixer_math_and_boundary_coordinates():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is unavailable")
    source = Path("symphony/voice_desk/assets/desk.js").resolve()
    script = """
const assert = require("node:assert/strict");
const {gainDb, mixTargets, measureAt, timeText} = require(process.argv[1]);
assert.equal(gainDb(0), 1);
assert.equal(gainDb(9), 1);
assert.ok(Math.abs(gainDb(-12)-.2511886)<.00001);
assert.deepEqual(mixTargets("both",{solo:0,orchestra:0}),{solo:1,orchestra:1});
assert.deepEqual(mixTargets("solo",{solo:0,orchestra:0}),{solo:1,orchestra:0});
assert.deepEqual(mixTargets("orchestra",{solo:0,orchestra:0}),{solo:0,orchestra:1});
assert.equal(measureAt([.8,1.5,2.4],0,.6), null);
assert.equal(measureAt([.8,1.5,2.4],0,1.5), 1);
assert.equal(measureAt([.8,1.5,2.4],0,2.4), null);
assert.equal(timeText(59.998), "1:00.00");
"""
    subprocess.run([node, "-e", script, str(source)], check=True)


def _browser_inputs(root):
    dest = root / "desk"
    dest.mkdir()
    (dest / "audio").mkdir()
    take_map = {}
    for name in ("amsterdam", "dupage"):
        media = {}
        factor = 1 if name == "amsterdam" else 0.6
        peaks = {
            "original": {"concert": 0.08},
            "performance": {"solo": 0.16, "orchestra": 0.04},
            "readback": {"solo": 0.11, "orchestra": 0.05},
        }
        for mode, stems in peaks.items():
            assets = {}
            for role, level in stems.items():
                key = f"{name}-{mode}-{role}"
                file = root / f"{key}.wav"
                _wave(file, level * factor)
                relative = f"audio/{key}.js"
                pack_audio(file, dest / relative, key)
                assets[role] = {"key": key, "url": relative}
            media[mode] = {"duration": 4.0, "frames": 4 * SR, "assets": assets}
        heard = [
            {
                "id": 0,
                "pitch": 61,
                "label": "D♭4",
                "start": 0.52,
                "stop": 0.8,
                "written": name != "amsterdam",
            },
            {"id": 1, "pitch": 63, "label": "E♭4", "start": 0.9, "stop": 2.5, "written": True},
        ]
        take_map[name] = {
            "key": name,
            "media": media,
            "firstMeasure": 1,
            "barTimes": [0.8, 1.7, 3.9],
            "notes": {
                "performance": heard,
                "readback": [item.copy() for item in heard if item["written"]],
            },
            "links": {
                "conductor": "conductor.pdf",
                "solo": "solo.pdf",
                "desk": "index.html",
                "deskKey": "desk",
            },
            "credit": {
                "label": name,
                "performers": "Synthetic",
                "credit": "Local",
                "source": "https://example.invalid/",
                "sourceLabel": "Credit",
            },
        }
    write_site(dest, {"sampleRate": SR, "takes": take_map})
    return dest / "index.html"


def test_offline_browser_mixes_both_stems_and_keeps_source_phase(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    index = _browser_inputs(tmp_path)
    with playwright.sync_playwright() as runtime:
        binary = Path(runtime.chromium.executable_path)
        if not binary.is_file():
            pytest.skip("No installed local Chromium")
        with runtime.chromium.launch(
            executable_path=str(binary), args=["--no-sandbox", "--disable-gpu"]
        ) as browser:
            page = browser.new_page(viewport={"width": 1280, "height": 900}, offline=True)
            errors, urls = [], []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.on("request", lambda request: urls.append(request.url))
            page.goto(index.as_uri() + "#t=1")

            def wait(expression):
                deadline = monotonic() + 8
                while monotonic() < deadline:
                    if page.evaluate(expression):
                        return
                    page.wait_for_timeout(16)
                pytest.fail(
                    "The offline browser did not reach "
                    + expression
                    + " · "
                    + page.locator("#notice").text_content()
                )

            def peak(lower, upper):
                wait(
                    f"() => {{const x=document.getElementById('output-level').value;return {lower}<x && x<{upper};}}"
                )

            page.get_by_role("button", name="Play", exact=True).click()
            peak(0.193, 0.207)
            page.get_by_role("button", name="Voice", exact=True).click()
            peak(0.154, 0.166)
            page.get_by_role("button", name="Orchestra", exact=True).click()
            peak(0.037, 0.043)
            page.get_by_role("button", name="Voice", exact=True).click()
            peak(0.154, 0.166)
            page.evaluate(
                "() => {const e=document.getElementById('gain-solo');e.value='-12';e.dispatchEvent(new Event('input'));}"
            )
            peak(0.037, 0.043)
            page.get_by_role("button", name="Restore matched gains", exact=True).click()
            peak(0.193, 0.207)
            page.locator("#mode-original").click()
            peak(0.077, 0.083)
            assert page.locator("#gain-solo").is_disabled()
            assert float(page.locator("#seek").input_value()) >= 1
            page.locator("#ab").click()
            peak(0.193, 0.207)
            page.locator("#mode-readback").click()
            peak(0.154, 0.166)
            page.locator("#take-dupage").click()
            assert page.locator("#elapsed").text_content() == "0:00.00"
            assert page.locator("#opening").is_hidden()
            assert page.get_by_role("button", name="Play", exact=True).is_visible()
            page.get_by_role("button", name="Play", exact=True).click()
            peak(0.115, 0.125)
            page.get_by_role("button", name="Pause", exact=True).click()
            assert errors == []
            assert urls and all(url.startswith("file:") for url in urls)
