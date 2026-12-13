import base64
import json
import shutil
import subprocess
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
import soundfile

from experiments.provenance import file_sha256
from symphony.duo_desk.alignment import Alignment, audio_coverage, bar_phase, headroom, trace
from symphony.duo_desk.build import _sync, write_site


def _alignment():
    return Alignment(
        np.array([0.0, 2.0, 4.0, 8.0]),
        np.array([0.0, 1.5, 4.2, 7.0]),
        np.array([0.78, 0.54, 0.82, 0.76]),
        np.array([0.39, 0.53, 0.58, 0.50]),
    )


def _clocks():
    return (
        {"ticks": [0, 12, 48, 84], "seconds": [0.5, 1.25, 4.0, 7.0], "barTicks": [0, 12, 48, 84]},
        {"ticks": [0, 12, 48, 84], "seconds": [0.6, 1.4, 3.8, 6.8], "barTicks": [0, 12, 48, 84]},
    )


def test_common_window_uses_both_clocks_and_score_pickup():
    alignment = _alignment()
    alignment.validate()
    a, b = _clocks()
    start, stop = headroom(alignment, (0.5, 7), (0.6, 6.8))
    assert start == pytest.approx(0.8)
    assert stop == pytest.approx(7)
    assert bar_phase(a, 0.875) == pytest.approx(0.5)
    assert bar_phase(b, 2.85) == pytest.approx(1.6041666667)
    plotted = trace(alignment, a, b, (start, stop))
    assert plotted["delta"][0] is None and plotted["delta"][-1] is None
    assert plotted["delta"][plotted["seconds"].index(start)] is not None
    assert np.isfinite(plotted["match"]).all()
    shifted = {"ticks": [0, 12, 48, 84], "seconds": [-0.1, 1.1, 3.1, 5.5]}
    covered = audio_coverage(a, shifted, 4.3)
    assert covered == pytest.approx((0.5625, 5.5))
    with pytest.raises(ValueError, match="no paired time"):
        headroom(alignment, (3, 5), (0, 1))


@pytest.mark.parametrize("damage", ["duplicate", "not-a-vector", "over-one", "nan"])
def test_warp_disallows_ambiguous_clocks(damage):
    a = _alignment()
    left, sim = a.left.copy(), a.similarity.copy()
    if damage == "duplicate":
        left[1] = left[0]
    elif damage == "not-a-vector":
        left = np.array(2.0)
    elif damage == "over-one":
        sim[0] = 1.1
    else:
        sim[1] = float("nan")
    with pytest.raises(ValueError):
        Alignment(left, a.right, sim, a.offset_baseline).validate()


def test_released_sync_verification_does_not_inspect_historical_inputs(tmp_path):
    a = _alignment()
    np.savez(tmp_path / "alignment.npz", **vars(a))
    (tmp_path / "clocks.json").write_text("{}")
    (tmp_path / "decisions.json").write_text(
        json.dumps(
            {
                "warp": {
                    "knots": len(a.left),
                    "seconds": [8.0, 7.0],
                    "mean_similarity": float(a.similarity.mean()),
                },
                "joint": {"disputes": [{"seconds": [2, 3]}]},
            }
        )
    )
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"inputs": {"nonexistent/private/take.wav": "0" * 64}}))
    files = ("alignment.npz", "clocks.json", "decisions.json")
    seal = {
        "format": 1,
        "freeze": file_sha256(freeze),
        "outputs": {f"some/release/{name}": file_sha256(tmp_path / name) for name in files},
    }
    (tmp_path / "seal.json").write_text(json.dumps(seal))
    _, windows, _ = _sync(tmp_path)
    assert windows == [{"start": 2, "stop": 3}]
    (tmp_path / "decisions.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        _sync(tmp_path)


def test_node_playback_mapping_includes_readback_clock_and_inverse():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is unavailable")
    source = Path("symphony/duo_desk/assets/desk.js").resolve()
    script = """
const assert = require("node:assert/strict");
const {nativeTime, masterTime, mediaTime, fromMediaTime, measure, supportLevel} = require(process.argv[1]);
const data = {
  alignment: {left: [0,2,4,8], right: [0,1.5,4.2,7]},
  sides: {
    b: {
      clock: {ticks: [0,12,48,84], seconds: [.6,1.4,3.8,6.8], barTicks: [0,12,48,84]},
      readbackClock: {ticks: [0,12,48,84], seconds: [.7,1.65,4.5,7]}
    }
  }
};
assert.equal(nativeTime(data, "b", 3), 2.85);
assert.ok(Math.abs(masterTime(data, "b", 2.85) - 3) < 1e-10);
assert.ok(Math.abs(mediaTime(data, "b", "readback", 3) - 3.371875) < 1e-10);
assert.ok(Math.abs(fromMediaTime(data, "b", "readback", 3.371875) - 3) < 1e-10);
assert.equal(measure(data.sides.b.clock, 0).place, "before");
assert.equal(measure(data.sides.b.clock, 1.4).index, 1);
assert.equal(measure(data.sides.b.clock, 6.8).place, "after");
assert.equal(supportLevel(.72, .66), "mixed");
assert.equal(supportLevel(.82, .54), "stronger");
assert.equal(supportLevel(.57, .41), "weaker");
"""
    subprocess.run([node, "-e", script, str(source)], check=True)


def _test_site(path):
    site = path / "desk"
    site.mkdir()
    a, b = _clocks()
    alignment = _alignment()
    page = site / "page.png"
    page.write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACklEQVR4nGNgAAAAAgAB48oaiwAAAABJRU5ErkJggg=="
        )
    )
    sides = {}
    for side, clock, render in (("a", a, [0.62, 1.55, 4.4, 7.1]), ("b", b, [0.7, 1.65, 4.5, 7])):
        tracks = {}
        t = np.arange(8 * 16000) / 16000
        for mode, frequency in (("recording", 330), ("readback", 510)):
            file = site / f"{side}-{mode}.wav"
            soundfile.write(file, 0.025 * np.sin(2 * np.pi * frequency * t), 16000)
            tracks[mode] = {"url": file.name, "sampleRate": 16000, "duration": 8.0}
        sides[side] = {
            "clock": clock,
            "readbackClock": {"ticks": clock["ticks"], "seconds": render},
            "media": tracks,
            "measures": [{"number": i, "meter": [3, 8]} for i in range(3)],
            "pages": [{"url": page.name, "pixels": [1, 1], "anchors": []}],
            "mapping": [{"page": 0, "kind": "range"}] * 3,
            "desk": "index.html",
            "deskKey": "study",
            "pdf": "conductor.pdf",
            "musicxml": "score.musicxml",
            "credit": {
                "label": side.upper(),
                "performers": "Synthetic",
                "credit": "Local",
                "source": "https://example.invalid/",
                "sourceLabel": "Credit",
            },
        }
    data = {
        "alignment": {"left": alignment.left.tolist(), "right": alignment.right.tolist()},
        "sides": sides,
        "windows": {"recording": [0, 8], "readback": [0.8, 7], "written": [0.8, 7]},
        "plot": trace(alignment, a, b, (0.8, 7)),
        "review": [{"start": 2, "stop": 4}],
    }
    write_site(site, data)
    return site / "index.html"


def test_browser_switches_originals_and_readbacks_offline(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    index = _test_site(tmp_path)
    with playwright.sync_playwright() as runtime:
        executable = Path(runtime.chromium.executable_path)
        if not executable.is_file():
            pytest.skip("No installed local Chromium")
        with runtime.chromium.launch(
            executable_path=str(executable), args=["--no-sandbox", "--disable-gpu"]
        ) as browser:
            page = browser.new_page(viewport={"width": 1280, "height": 900}, offline=True)
            errors, urls = [], []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.on("request", lambda request: urls.append(request.url))
            page.goto(index.as_uri() + "#t=3")

            def wait(expression):
                deadline = monotonic() + 6
                while monotonic() < deadline:
                    if page.evaluate(expression):
                        return
                    page.wait_for_timeout(20)
                pytest.fail("The offline browser did not reach " + expression)

            wait("() => Math.abs(document.querySelector('audio').currentTime-3)<.02")
            page.locator("#take-b").click()
            wait("() => Math.abs(document.querySelector('audio').currentTime-2.85)<.02")
            assert page.locator("#bar-b").input_value() == "1"
            page.get_by_label("Audio source").select_option("readback")
            wait("() => Math.abs(document.querySelector('audio').currentTime-3.371875)<.02")
            page.locator("#bar-loop-b").click()
            assert page.locator("#loop").get_attribute("aria-pressed") == "true"
            wait("() => Math.abs(document.querySelector('audio').currentTime-1.65)<.02")
            page.get_by_role("button", name="Play", exact=True).click()
            wait("() => !document.querySelector('audio').paused")
            page.evaluate("() => {document.querySelector('audio').currentTime=4.57;}")
            wait("() => document.querySelector('audio').currentTime<2.1")
            page.get_by_role("button", name="Pause", exact=True).click()
            page.set_viewport_size({"width": 390, "height": 850})
            assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
            assert errors == []
            assert all(url.startswith("file:") for url in urls)
