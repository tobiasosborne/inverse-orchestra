import base64
import hashlib
import io
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile
from scipy.signal import resample_poly

from symphony.andante_example.build import OUTPUT, build
from symphony.andante_example.example import (
    BASS,
    EDITION_PROOFS,
    EXCERPT_STARTS,
    GRADES,
    RATE,
    SOURCE,
    BassNote,
    Selection,
    align_scores,
    bass_audition,
    bass_notes,
    choose_window,
    level_match,
    read_window,
)
from symphony.score import Attack, Bar, Chair, Score, Written


def scores():
    bars = tuple(Bar(start, start + 36, 3, 8, -6, "minor") for start in range(0, 288, 36))
    clock = tuple((tick, 0.125 + tick / 48) for tick in range(0, 289, 12))
    rows = []
    for revised in (False, True):
        notes = []
        attacks = []
        for bar in bars:
            for phase in (0, 4, 8) if revised else (0, 6, 9):
                tick = bar.start + phase
                start = 0.125 + tick / 48
                notes.append(
                    Written(
                        len(attacks),
                        tick,
                        tick + (4 if revised else 3),
                        spelling=("D", 1, 2) if revised else None,
                    )
                )
                attacks.append(Attack(start, start + 0.05, 39, Chair(BASS), 55, 0.8, 0.8))
        used_bars = tuple(replace(bar, fifths=5) for bar in bars) if revised else bars
        rows.append(Score(used_bars, clock, tuple(attacks), tuple(notes)))
    return tuple(rows)


def marks(values):
    return {str(key): {"matched": value} for key, value in values.items()}


def test_select_complete_windows_and_record_tie():
    before = marks(dict.fromkeys(range(1, 9), 2))
    after = marks(dict.fromkeys(range(1, 9), 3))
    assert choose_window(before, after, 8) == Selection(1, 12, 18, (1, 2, 3), 3)
    del after["1"]
    after["8"]["matched"] = 20
    assert choose_window(before, after, 8) == Selection(3, 12, 35, (3,), 2)
    del before["4"]
    with pytest.raises(ValueError, match="No complete"):
        choose_window(before, after, 8)


def test_matching_clock_but_different_keys_and_triplet_spelling():
    left, right = scores()
    selection = Selection(2, 0, 10, (2,), 1)
    cuts = align_scores(left, right, selection)
    assert cuts == tuple(0.875 + 0.75 * step for step in range(7))
    before = bass_notes(left, 2)
    after = bass_notes(right, 2)
    assert [row.phase for row in before[:3]] == [0, 6, 9]
    assert [row.phase for row in after[:3]] == [0, 4, 8]
    assert {row.spelling for row in before} == {"E♭2"}
    assert {row.spelling for row in after} == {"D♯2"}
    assert {row.pitch for row in before + after} == {39}
    assert {row.bar for row in before + after} == set(range(2, 8))
    assert [row.stop - row.start for row in after[:3]] == pytest.approx([4 / 48] * 3)
    shifted = replace(right, clock=tuple((tick, time + 0.001) for tick, time in right.clock))
    with pytest.raises(ValueError, match="same meter, bar boundaries and score clock"):
        align_scores(left, shifted, selection)


@pytest.mark.parametrize("rate", [24_000, 44_100, 192_000])
def test_crop_matches_full_reference_resampling_on_shared_grid(tmp_path, rate):
    t = np.arange(rate * 2) / rate
    signal = np.column_stack(
        (0.07 * np.sin(2 * np.pi * 193 * t), 0.19 * np.cos(2 * np.pi * 611 * t))
    )
    signal[rate // 2, :] += [0.34, -0.22]
    path = tmp_path / "source.wav"
    soundfile.write(path, signal, rate, subtype="FLOAT")
    divisor = np.gcd(RATE, rate)
    reference = resample_poly(signal.astype("float32"), RATE // divisor, rate // divisor, axis=0)
    lo, hi = 11997, 26987
    assert np.allclose(read_window(path, lo, hi), reference[lo:hi], atol=2e-6)
    with pytest.raises(ValueError, match="extends beyond"):
        read_window(path, lo, 99999)


def test_spelling_only_change_preserves_signal_and_duration_controls_envelope():
    note = BassNote(0.05, 0.27, 39, "E♭2", 3, 1, 0)
    count = RATE
    reference = bass_audition((note,), count)
    alternate = bass_audition((replace(note, spelling="D♯2"),), count)
    assert np.array_equal(reference, alternate)
    shortened = bass_audition((replace(note, stop=0.11),), count)
    assert not np.array_equal(reference, shortened)
    assert np.max(np.abs(reference[round(0.02 * RATE) : round(0.045 * RATE)])) == 0
    assert np.max(np.abs(reference[round(0.28 * RATE) :])) == 0
    assert np.max(np.abs(shortened[round(0.12 * RATE) :])) == 0


def test_level_match_shared_rms_without_clipping():
    source = np.sin(np.arange(8000))[:, None] * np.ones((1, 2))
    waves, target = level_match({"a": source, "b": source * 0.0002, "c": source * 4})
    assert all(wave[0, 0] == 0 and wave[-1, 0] == 0 for wave in waves.values())
    assert all(np.max(np.abs(wave)) <= 0.9200001 for wave in waves.values())
    assert all(np.sqrt(np.mean(wave**2)) == pytest.approx(target) for wave in waves.values())
    with pytest.raises(ValueError, match="no usable signal"):
        level_match({"a": np.zeros_like(source)})


def write(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def json_file(root, relative, document):
    return write(root, relative, json.dumps(document, sort_keys=True).encode())


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_wave(root, relative, rate, f, amplitude):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(7 * rate) / rate
    sine = np.column_stack((np.sin(2 * np.pi * f * t), np.sin(2 * np.pi * (f + 32) * t)))
    soundfile.write(path, amplitude * sine, rate, subtype="PCM_24")
    return path


@pytest.fixture
def releases(tmp_path):
    root = tmp_path / "release with spaces"
    write_wave(root, SOURCE, 192000, 181, 0.09)
    aggregate = {"readings": {}}
    for label, score, matched in zip(("original", "both"), scores(), (3, 5), strict=True):
        prefix = f"{EDITION_PROOFS}/{label}"
        ledger = f"{EXCERPT_STARTS}/predictions/{label}/ledger.json"
        path = root / ledger
        score.save(path)
        score_hash = hash_file(path)
        aggregate["readings"][label] = {
            "bars": 8,
            "notes": len(score.notes),
            "first_meter": [3, 8],
            "sample": {"desk": {"by_bar": marks(dict.fromkeys(range(1, 9), matched))}},
        }
        wave = write_wave(root, f"{prefix}/readback/ensemble.wav", RATE, 100 + 12 * matched, 0.25)
        report = json_file(
            root,
            f"{prefix}/readback/report.json",
            {
                "score_sha256": score_hash,
                "samples": soundfile.info(wave).frames,
                "sha256": hash_file(wave),
            },
        )
        freeze = json_file(
            root,
            f"{prefix}/readback/freeze.json",
            {
                "inputs": {ledger: score_hash},
                "settings": {"origin_seconds": 0, "phrase_timing": False, "mode": "readback"},
            },
        )
        json_file(
            root,
            f"{prefix}/readback/seal.json",
            {
                "freeze": hash_file(freeze),
                "outputs": {
                    relative.relative_to(root).as_posix(): hash_file(relative)
                    for relative in (wave, report)
                },
            },
        )
        pdf = write(
            root, f"{prefix}/edition/conductor.pdf", b"%PDF-1.4 fixture ed. " + label.encode()
        )
        json_file(
            root,
            f"{prefix}/edition/audit.json",
            {
                "score_sha256": score_hash,
                "files_sha256": {"conductor.pdf": hash_file(pdf)},
            },
        )
    json_file(root, GRADES, aggregate)
    return root


def payload(path):
    html = path.read_text(encoding="utf-8")
    match = re.search(r'<script id="example-data" type="application/json">(.*?)</script>', html)
    assert match
    return json.loads(match[1])


def test_release_provenance_and_self_contained_output(releases):
    path = build(releases)
    record = payload(path)
    assert record["selection"] == {
        "first": 1,
        "original": 18,
        "revised": 30,
        "ties": [1, 2, 3],
        "windows": 3,
    }
    assert record["cuts"] == [0, 0.75, 1.5, 2.25, 3.0, 3.75, 4.5]
    assert set(record["wave"]) == {"concert", "original", "both", "bass-original", "bass-both"}
    measurements = {}
    for key, encoded in record["wave"].items():
        wave, rate = soundfile.read(io.BytesIO(base64.b64decode(encoded)))
        assert (wave.shape, rate) == ((108_000, 2), RATE)
        assert np.max(np.abs(wave)) < 0.93
        measurements[key] = np.sqrt(np.mean(wave**2))
    for key in ("concert", "original", "both"):
        assert measurements[key] == pytest.approx(record["rms"], abs=3e-5)
    assert measurements["bass-original"] == pytest.approx(measurements["bass-both"], abs=3e-5)
    html = path.read_text(encoding="utf-8")
    assert "Starting bars 1, 2, 3 tied for first" in html
    assert "earliest window is shown" in html
    assert len(list(path.parent.iterdir())) == 1
    assert build(releases).read_bytes() == path.read_bytes()
    wave = releases / EDITION_PROOFS / "original/readback/ensemble.wav"
    with wave.open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="Readback seal digest mismatch"):
        build(releases)
    assert path.read_text(encoding="utf-8") == html


def test_offline_browser_transport_and_moving_clock(releases):
    sync = pytest.importorskip("playwright.sync_api")
    browser_path = build(releases)
    with sync.sync_playwright() as runtime:
        try:
            browser = runtime.chromium.launch(args=["--disable-gpu", "--renderer-process-limit=1"])
        except sync.Error as err:
            if "Executable doesn't exist" in str(err):
                pytest.skip("local Playwright Chromium is unavailable")
            raise
        for width, height in [(1440, 920), (390, 844)]:
            check_browser(browser, browser_path, width, height)
        browser.close()


def check_browser(browser, path: Path, width: int, height: int):
    page = browser.new_page(viewport={"width": width, "height": height}, offline=True)
    requests, errors = [], []
    page.on("request", lambda request: requests.append(request.url))
    page.on("pageerror", errors.append)
    page.on(
        "console", lambda message: errors.append(message.text) if message.type == "error" else None
    )
    page.goto(path.as_uri())
    assert page.evaluate('() => typeof context === "undefined"')
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    assert page.locator(".note").count() == 36
    page.get_by_role("button", name="Play", exact=True).click()
    page.wait_for_function("() => active && position() > .06")
    for letter, key in [("b", "original"), ("c", "both"), ("a", "concert")]:
        before = page.evaluate("() => position()")
        page.keyboard.press(letter)
        assert page.evaluate("() => mode") == key
        after = page.evaluate("() => position()")
        assert 0 <= after - before < 0.2
        assert page.evaluate("() => active.source.buffer === buffers[mode]")
    page.keyboard.press("s")
    assert page.get_by_label("Synthetic double bass only").is_checked()
    assert page.evaluate('() => active.source.buffer === buffers["bass-original"]')
    page.keyboard.press("c")
    assert page.evaluate('() => active.source.buffer === buffers["bass-both"]')
    assert page.evaluate(
        "() => active.source.buffer.getChannelData(0).some(sample => sample !== 0)"
    )
    page.get_by_role("button", name="Seek to bar 4").click()
    assert page.evaluate("() => position()") == pytest.approx(2.25, abs=0.2)
    page.get_by_role("button", name="Pause", exact=True).click()
    assert page.evaluate("() => active === null")
    page.get_by_role("slider", name="Playback position").focus()
    page.keyboard.press("Home")
    assert page.evaluate("() => position()") == 0
    page.get_by_role("slider", name="Volume").focus()
    page.keyboard.press("Home")
    assert page.get_by_role("slider", name="Volume").input_value() == "0"
    page.get_by_role("button", name="Loop").click()
    assert page.get_by_role("button", name="Loop").get_attribute("aria-pressed") == "true"
    page.get_by_role("button", name="Play", exact=True).click()
    assert page.evaluate("() => active.source.loop")
    page.wait_for_function("() => master.gain.value < .05")
    page.evaluate("() => seekTo(data.duration - .08)")
    page.wait_for_function("() => active && position() < .18")
    assert not errors
    assert requests == [path.as_uri()]
    page.close()


def test_refuse_to_replace_unrelated_html(releases):
    path = write(releases, OUTPUT, b"Existing private notes")
    with pytest.raises(ValueError, match="outside the Andante example"):
        build(releases)
    assert path.read_bytes() == b"Existing private notes"
