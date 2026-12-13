"""Exercise the acquisition and grading gates with generated assets only."""

import copy
import hashlib
import io
import json
import tarfile
from dataclasses import asdict

import mido
import numpy as np
import pytest
import soundfile as sf

from experiments.provenance import file_sha256
from scripts import live_acquire as acquire
from scripts.live_grade import grade_run
from symphony.score import Attack, Chair

HEADER = "start_time,end_time,instrument,note,start_beat,end_beat,note_value\n"
XML = """<score-partwise version="4.0"><part-list><score-part id="X"><part-name>Flute</part-name>
</score-part></part-list><part id="X"><measure number="1"><attributes><divisions>24</divisions>
<time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>24</duration></note>
</measure></part></score-partwise>"""


def _midi():
    score = mido.MidiFile(type=1, ticks_per_beat=480)
    lead = score.add_track()
    lead.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    line = score.add_track()
    line.extend(
        (
            mido.Message("program_change", program=73),
            mido.Message("note_on", note=60, velocity=77),
            mido.Message("note_off", note=60, time=480),
        )
    )
    result = io.BytesIO()
    score.save(file=result)
    return result.getvalue()


@pytest.fixture
def generated(tmp_path, monkeypatch):
    # Copy only catalogue metadata, then replace every payload descriptor
    # with a synthetic one before any acquisition function is called.
    panel = copy.deepcopy(acquire.inventory())
    sources, requests, members = {}, [], {}
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        raw = _midi()
        for i, row in enumerate(panel["recordings"], 1):
            info = tarfile.TarInfo(f"synthetic/score{row['id']}.mid")
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
            members[row["id"]] = info.name
            wav = io.BytesIO()
            sf.write(wav, np.full(8000, 0.003 * i), 44100, format="WAV", subtype="PCM_16")
            a = row["audio"]
            payload = wav.getvalue()
            a.update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            sources[acquire._mirror(panel, a["path"])] = payload
            t = row["labels"]
            payload = (HEADER + "441,4410,74,60,0,1,Quarter\n").encode()
            git = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload, usedforsecurity=False)
            t.update(bytes=len(payload), git_blob=git.hexdigest())
            sources[acquire._mirror(panel, t["path"])] = payload
    raw_archive = archive.getvalue()
    spec = panel["reference_midi_archive"]
    spec.update(
        bytes=len(raw_archive), md5=hashlib.md5(raw_archive, usedforsecurity=False).hexdigest()
    )
    sources[spec["url"]] = raw_archive

    def reply(url, **opts):
        requests.append(url)
        return io.BytesIO(sources[url])

    monkeypatch.setattr(acquire, "urlopen", reply)
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "scripts").mkdir()
    for path in acquire.GRADE_SOURCES:
        (tmp_path / path).write_text("# synthetic fixture source\n")
    (tmp_path / acquire.INVENTORY).write_text(json.dumps(panel))
    (tmp_path / acquire.PROTOCOL).write_text("Synthetic control\n")
    (tmp_path / "model.npz").write_bytes(b"frozen fixture")
    return panel, requests, members


def _predictions(frozen, panel, *, wrong_shared=False):
    started = False
    for row in panel["recordings"]:
        for mode in acquire.MODES:
            folder = frozen.directory / "predictions" / row["audio"]["sha256"] / mode
            folder.mkdir(parents=True)
            attack = folder / "attacks.json"
            attack.write_text(json.dumps([asdict(Attack(0.01, 0.1, 60, Chair(0), 64, 0.5, 0.5))]))
            digest = file_sha256(attack)
            for arm in acquire.ARMS:
                value = {"attacks_sha256": digest}
                if wrong_shared and not started:
                    value["attacks_sha256"] = "0" * 64
                if row["id"] == "2075" and mode == "ungrouped" and arm == "ranked":
                    value["failure"] = "known synthetic failure"
                else:
                    file = arm + ".musicxml"
                    (folder / file).write_text(XML)
                    value.update(musicxml=file, part_map={"X": [0, 1]})
                (folder / f"{arm}.json").write_text(json.dumps(value))
                started = True


def test_acquire_and_grade_only_when_all_modes_are_sealed(tmp_path, generated):
    panel, requests, members = generated
    run = acquire.freeze(tmp_path, "runs/live", ["model.npz"], {"test": "synthetic control"})
    assert requests == []
    with pytest.raises(ValueError, match="Record digest does not match"):
        acquire.acquire_audio(tmp_path, run.directory, "f" * 64)
    assert requests == []
    values = acquire.acquire_audio(tmp_path, run.directory, run.freeze_digest)
    assert len(requests) == 9 and all(url.endswith(".wav") for url in requests)
    assert all(value is None for value in values["ungrouped"].values())
    assert values["ungrouped"] == values["withheld"]
    assert list(values["supplied"].values()) == [[0, 1, 2, 3, 4]] * 9
    assert {p.name for p in (run.directory / "inputs" / "audio").iterdir()} == {
        f"{key}.wav" for key in values["supplied"]
    }
    with pytest.raises(ValueError, match="No prediction seal"):
        acquire.acquire_references(tmp_path, run.directory, "0" * 64)
    assert len(requests) == 9
    _predictions(run, panel)
    seal = run.seal()
    archive = acquire.acquire_references(tmp_path, run.directory, seal)
    assert sum(url.endswith(".csv") for url in requests) == 9
    assert requests[-1] == panel["reference_midi_archive"]["url"]
    assert set(acquire.midi_members(archive)) == set(members.values())
    result = grade_run(
        tmp_path,
        run.directory,
        seal,
        run.directory / "grading" / "fixture.json",
        midi_members=members,
    )
    assert result["primary_mode"] == "ungrouped"
    assert result["summary"]["ungrouped"]["pooled"]["elapsed_pitch_span"]["correct"] == 8
    assert (
        result["summary"]["ungrouped"]["original"]["pooled"]["elapsed_pitch_span"]["correct"] == 9
    )
    assert (
        result["summary"]["ungrouped"]["pooled"]["nominal_absolute_midi_pitch_span"]["correct"] == 8
    )
    assert result["summary"]["withheld"]["pooled"]["elapsed_section_span"]["correct"] == 9
    assert (
        result["per_recording"]["ungrouped"]["ranked"]["2075"]["failure"]
        == "known synthetic failure"
    )
    assert (
        result["per_recording"]["ungrouped"]["ranked"]["2075"]["elapsed_pitch_span"]["reference"]
        == 1
    )
    assert len(requests) == 19


def test_semantic_attack_mismatch_blocks_any_reference_request(tmp_path, generated):
    panel, requests, _ = generated
    run = acquire.freeze(tmp_path, "runs/live", ["model.npz"])
    acquire.acquire_audio(tmp_path, run.directory, run.freeze_digest)
    _predictions(run, panel, wrong_shared=True)
    seal = run.seal()
    with pytest.raises(ValueError, match="different acoustic attack ledger"):
        acquire.acquire_references(tmp_path, run.directory, seal)
    assert len(requests) == 9
    assert not (run.directory / "grading").exists()


def test_changed_frozen_model_blocks_audio_before_network(tmp_path, generated):
    _, requests, _ = generated
    run = acquire.freeze(tmp_path, "runs/live", ["model.npz"])
    (tmp_path / "model.npz").write_bytes(b"changed after freeze")
    with pytest.raises(ValueError, match="File digest does not match"):
        acquire.acquire_audio(tmp_path, run.directory, run.freeze_digest)
    assert requests == []


def test_interrupted_run_can_only_be_closed_with_failures(tmp_path, generated):
    from scripts.live_round import process

    _, requests, _ = generated
    run = acquire.freeze(tmp_path, "runs/live", ["model.npz"], {"device": "cpu"})
    acquire.acquire_audio(tmp_path, run.directory, run.freeze_digest)
    with pytest.raises(ValueError, match="started"):
        process(tmp_path, run.directory, run.freeze_digest, partial=True)
    (run.directory / "started.json").write_text(json.dumps({"freeze": run.freeze_digest}))
    with pytest.raises(FileExistsError, match="first"):
        process(tmp_path, run.directory, run.freeze_digest)
    seal = process(tmp_path, run.directory, run.freeze_digest, partial=True)
    records = acquire.prediction_records(tmp_path, run.directory, seal)
    assert (
        sum(
            "failure" in arm
            for item in records.values()
            for reading in item.values()
            for arm in reading.values()
        )
        == 54
    )
    with pytest.raises(FileExistsError):
        process(tmp_path, run.directory, run.freeze_digest, partial=True)
    assert len(requests) == 9
