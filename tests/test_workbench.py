import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pytest
import soundfile

from symphony.__main__ import main
from symphony.engraving import audit_publication, score_hash
from symphony.score import Attack, Bar, Chair, Score, Written
from symphony.workbench import checks, project, reading


@pytest.fixture
def miniature(tmp_path):
    source = tmp_path / "source & sealed title #1.wav"
    time = np.arange(6000) / 12000
    soundfile.write(source, np.sin(2 * np.pi * 440 * time) * 0.03, 12000)
    chair = Chair(2)
    score = Score(
        (Bar(0, 96, 4, 4),),
        ((0, 0.1), (96, 2.1)),
        (Attack(0.1, 0.6, 60, chair, 73, 0.9, 0.8), Attack(0.6, 1.1, 62, chair, 75, 0.9, 0.8)),
        (Written(0, 0, 24), Written(1, 24, 48)),
    )
    return source, score


def test_doctor_is_actionable_without_python_packages_or_model_files(tmp_path):
    clean = tmp_path / "only-source"
    clean.mkdir()
    symphony = clean / "symphony"
    symphony.mkdir()
    repo = Path(__file__).resolve().parents[1]
    shutil.copyfile(repo / "symphony" / "__init__.py", symphony / "__init__.py")
    shutil.copyfile(repo / "symphony" / "__main__.py", symphony / "__main__.py")
    shutil.copytree(
        repo / "symphony" / "workbench",
        symphony / "workbench",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    outside = tmp_path / "caller"
    outside.mkdir()
    result = subprocess.run(
        [sys.executable, "-S", "-m", "symphony", "doctor", "--export-only"],
        cwd=outside,
        env={**os.environ, "PYTHONPATH": str(clean)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Missing Audio and inference packages" in result.stdout
    assert "scripts/models.sha256" in result.stdout
    assert "runs/sections/fit/model.json" in result.stdout
    assert "docs/workbench.md" in result.stdout
    assert "LilyPond" not in result.stdout
    assert not (clean / "runs").exists()


def test_doctor_detects_a_corrupt_local_checkpoint(tmp_path):
    (tmp_path / "weights").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "weights" / "example").write_bytes(b"unequal")
    (tmp_path / "scripts" / "models.sha256").write_text("0" * 64 + "  weights/example\n")
    complete = tuple(checks.prediction_checks("orchestra", "cpu", root=tmp_path, verify=True))
    result = next(item for item in complete if item.label == "Checkpoint fingerprints")
    assert result.missing == ("weights/example",)


def test_detector_only_receives_an_anonymous_copy(miniature, tmp_path, monkeypatch):
    source, score = miniature
    root = tmp_path / "isolated-source-tree"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DETTATO_WEIGHTS", "/outside/weights")
    monkeypatch.setattr(reading, "reader_assets", lambda *_: ())
    observed = []

    def fake_detector(audio, key, work, device, workers):
        assert audio.parent == work
        assert audio.name == "recording.wav"
        assert key == hashlib.sha256(source.read_bytes()).hexdigest()
        assert audio.read_bytes() == source.read_bytes()
        assert os.environ["DETTATO_WEIGHTS"] == str(root / "weights")
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert (device, workers) == ("cpu", 2)
        observed.append(audio)
        return score, {"example": True}, {"reading": "integrated"}

    monkeypatch.setattr(reading, "_orchestra", fake_detector)
    draft, _, receipt = reading.read_recording(
        source, root=root, profile="orchestra", device="cpu", workers=2
    )
    assert Path.cwd() == tmp_path
    assert draft == score
    assert receipt["audio_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert source.name not in json.dumps(receipt)
    assert not observed[0].exists()
    assert os.environ["DETTATO_WEIGHTS"] == "/outside/weights"


def _mock_reader(monkeypatch, score):
    calls = []

    def fake_reader(source, **options):
        assert {"title", "composer", "out", "ledger", "reference"}.isdisjoint(options)
        calls.append((source, options))
        return (
            score,
            {"placement": {"uncertain": False}},
            {
                "audio_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "reading": "integrated" if options["profile"] == "orchestra" else "chamber",
            },
        )

    monkeypatch.setattr(reading, "read_recording", fake_reader)
    return calls


def test_export_and_reissue_keep_the_same_first_prediction(miniature, tmp_path, monkeypatch):
    source, score = miniature
    calls = _mock_reader(monkeypatch, score)
    monkeypatch.setattr("symphony.__main__.prediction_checks", lambda *_: ())
    parent = tmp_path / "external caller"
    parent.mkdir()
    monkeypatch.chdir(parent)
    first = Path("my draft")
    assert (
        main(
            [
                "transcribe",
                str(source),
                "--profile",
                "chamber",
                "--player",
                "clarinet",
                "--player",
                "clarinet",
                "--title",
                "Test title",
                "--out",
                str(first),
                "--export-only",
            ]
        )
        == 0
    )
    assert len(calls) == 1
    assert calls[0][1]["players"] == ["clarinet", "clarinet"]
    ledger = first / "prediction" / "ledger.json"
    before = ledger.read_bytes()
    digest = hashlib.sha256(before).hexdigest()
    assert digest == score_hash(score)
    receipt = json.loads((first / "prediction" / "receipt.json").read_bytes())
    assert digest == receipt["ledger_sha256"]
    assert "Test title" not in json.dumps(receipt)
    assert source.name not in json.dumps(receipt)
    exported = first / "exports"
    assert audit_publication(score, exported / "edition")["score_sha256"] == digest
    assert {p.name for p in exported.iterdir()} == {"edition", "report.json"}
    assert (
        ET.parse(exported / "edition" / "concert.musicxml").findtext("work/work-title")
        == "Test title"
    )
    second = parent / "reissued export"
    assert (
        main(
            [
                "publish",
                str(first),
                "--out",
                str(second),
                "--expect-ledger",
                digest,
                "--export-only",
                "--title",
                "A different cover",
            ]
        )
        == 0
    )
    assert len(calls) == 1 and ledger.read_bytes() == before
    assert (
        ET.parse(second / "edition" / "concert.musicxml").findtext("work/work-title")
        == "A different cover"
    )
    with pytest.raises(ValueError, match="fingerprint"):
        project.first_prediction(first, expected="0" * 64)
    ledger.write_bytes(before + b"\n")
    with pytest.raises(ValueError, match="fingerprint"):
        project.first_prediction(first)


def test_engraver_failure_leaves_a_retryable_ledger(miniature, tmp_path, monkeypatch, capsys):
    from symphony import engraving

    source, score = miniature
    calls = _mock_reader(monkeypatch, score)
    monkeypatch.setattr("symphony.__main__.prediction_checks", lambda *_: ())
    monkeypatch.setattr("symphony.__main__.publication_checks", lambda *_: ())
    original = engraving.publish

    def failure(*args, **kwargs):
        assert (root / "prediction" / "receipt.json").is_file()
        raise RuntimeError("Synthetic LilyPond failure")

    monkeypatch.setattr(engraving, "publish", failure)
    root = tmp_path / "retry this study"
    with pytest.raises(SystemExit) as result:
        main(["transcribe", str(source), "--out", str(root)])
    assert result.value.code == 1
    output = capsys.readouterr()
    assert "SHA-256 " + score_hash(score) in output.out
    assert "Synthetic LilyPond failure" in output.err
    assert "python -m symphony publish" in output.err
    assert not (root / "study").exists()
    assert not any(root.glob(".study-*"))
    assert project.first_prediction(root).digest == score_hash(score)
    monkeypatch.setattr(engraving, "publish", original)
    assert main(["publish", str(root), "--export-only"]) == 0
    assert len(calls) == 1


def test_reader_failure_preserves_failed_attempt_without_claiming_a_prediction(
    miniature, tmp_path, monkeypatch
):
    source, _ = miniature
    destination = tmp_path / "failed project"

    def failure(*args, **kwargs):
        raise ValueError("No complete score clock")

    monkeypatch.setattr(reading, "read_recording", failure)
    with pytest.raises(ValueError, match="No complete"):
        project.create_prediction(source, destination, profile="orchestra", device="cpu", workers=2)
    failure = json.loads((destination / "failure.json").read_bytes())
    assert failure["phase"] == "prediction"
    assert not (destination / "prediction").exists()
    with pytest.raises(FileExistsError):
        project.create_prediction(source, destination, profile="orchestra", device="cpu", workers=2)


def test_full_issue_keeps_local_links_after_publication_rename(miniature, tmp_path, monkeypatch):
    pytest.importorskip("lilypond")
    if not shutil.which("pdftotext") or not shutil.which("pdftocairo"):
        pytest.skip("Poppler is unavailable")
    from experiments.provenance import file_sha256
    from scripts import symphony_perform
    from symphony.performance import PerformanceConfig

    source, score = miniature
    calls = _mock_reader(monkeypatch, score)
    dest = tmp_path / "study folder"

    def render(ledger, destination, *, workers, preset):
        assert ledger.parent == dest / "prediction"
        assert preset == "chamber"
        config = PerformanceConfig(preset=preset)
        destination.mkdir()
        wave = destination / "mix.wav"
        t = np.arange(3 * config.sample_rate) / config.sample_rate
        samples = np.stack(
            (0.1 * np.sin(2 * np.pi * 440 * t), 0.06 * np.sin(2 * np.pi * 450 * t)), axis=1
        )
        soundfile.write(wave, samples, config.sample_rate)
        manifest = destination / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "version": config.version,
                    "mode": "readback",
                    "sample_rate": config.sample_rate,
                    "score_sha256": score_hash(score),
                    "config": config.to_dict(),
                    "config_sha256": config.digest(),
                    "window_start_s": 0.0,
                    "window_end_s": 3.0,
                }
            )
        )
        report = {
            "ledger": file_sha256(ledger),
            "mode": "readback",
            "seconds": 3.0,
            "attacks": len(score.notes),
            "desks": len(score.chairs),
            "files": {"mix.wav": file_sha256(wave), "manifest.json": file_sha256(manifest)},
        }
        (destination / "report.json").write_text(json.dumps(report))
        return report

    monkeypatch.setattr(symphony_perform, "perform", render)
    project.create_prediction(source, dest, profile="chamber", device="cpu", workers=2)
    study = dest / "study"
    report = project.publish_study(dest, study, title="Local desktop test", workers=1)
    index = study / "desk" / "index.html"
    embedded = re.search(
        r'<script id="desk-data" type="application/json">(.*?)</script>',
        index.read_text(encoding="utf-8"),
    ).group(1)
    move = json.loads(embedded)["movements"][0]
    assert (
        index.parent / unquote(move["tracks"][0]["url"])
    ).resolve() == study / "readback" / "mix.wav"
    assert (
        index.parent / unquote(move["links"][0]["url"])
    ).resolve() == study / "edition" / "conductor.pdf"
    assert move["verifiedEdition"]
    assert project.first_prediction(dest).digest == report["ledger_sha256"]
    assert project.first_prediction(dest).ledger.is_file()
    assert len(calls) == 1


@pytest.mark.parametrize("record", ["oops", "# ignored?", "", "f" * 64 + "  ../outside"])
def test_doctor_explains_malformed_manifests(tmp_path, record):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/models.sha256").write_text(record + "\n")
    results = checks.prediction_checks("orchestra", "cpu", root=tmp_path, verify=True)
    diagnostic = next(v for v in results if v.label == "Pinned acoustic checkpoints")
    assert "models.sha256" in diagnostic.missing[0]
    assert "Restore" in diagnostic.help


def test_runtime_restores_process_state_on_failure():
    import random

    import torch

    previous = random.getstate()
    threads = torch.get_num_threads()
    old = torch.backends.cudnn.deterministic
    with pytest.raises(RuntimeError, match="fixture"), reading._runtime(1, "cpu"):
        random.seed(911)
        torch.backends.cudnn.deterministic = not old
        raise RuntimeError("fixture")
    assert torch.get_num_threads() == threads
    assert torch.backends.cudnn.deterministic == old
    assert random.getstate() == previous


def test_revise_from_first_prediction_replays_without_input_and_writes_delta(
    miniature, tmp_path, monkeypatch
):
    source, score = miniature
    calls = _mock_reader(monkeypatch, score)
    monkeypatch.setattr("symphony.__main__.prediction_checks", lambda *_: ())
    monkeypatch.setattr("symphony.__main__.publication_checks", lambda *_: ())
    initial = tmp_path / "project"
    outcome = tmp_path / "proof"
    assert main(["transcribe", str(source), "--out", str(initial), "--export-only"]) == 0
    before = project.first_prediction(initial)
    source.unlink()
    args = [
        "revise",
        str(initial),
        "--out",
        str(outcome),
        "--unit",
        "shorter",
        "--rhythm",
        "phase-lengths",
        "--export-only",
        "--expect-ledger",
        before.digest,
    ]
    assert main(args) == 0
    assert len(calls) == 1 and project.first_prediction(initial) == before
    change = json.loads((outcome / "changes.json").read_bytes())
    proof = Score.load(outcome / "candidate.json")
    assert change["source"] == before.digest and change["candidate"] == score_hash(proof)
    assert proof.attacks == score.attacks and proof.bars[0].meter == (4, 8)
    assert proof.clock[-1][1] == score.clock[-1][1]
    assert change["changed_events"] == len(change["events"]) == 2
    assert audit_publication(proof, outcome / "edition")["score_sha256"] == change["candidate"]
    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(SystemExit):
        main(
            [
                "revise",
                str(initial),
                "--out",
                str(initial / "prediction" / "other"),
                "--unit",
                "longer",
                "--export-only",
            ]
        )
    assert project.first_prediction(initial) == before


def test_revise_fails_for_unknown_methods_or_unpinned_model(miniature, tmp_path):
    from symphony.workbench.revisions import WEIGHTS, Revision, revise

    _, score = miniature
    with pytest.raises(ValueError):
        Revision()
    with pytest.raises(ValueError):
        Revision(unit="anything")
    with pytest.raises(ValueError, match="Missing"):
        revise(score, Revision(spelling="keys"), root=tmp_path)
    path = tmp_path / WEIGHTS
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    with pytest.raises(ValueError, match="checkpoint"):
        revise(score, Revision(spelling="both"), root=tmp_path)


def test_receipt_distinguishes_uncommitted_source_without_leaking_names(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    git("init", "-q")
    module = tmp_path / "symphony" / "fixture.py"
    module.parent.mkdir()
    module.write_text("test = True\n")
    git("add", "symphony/fixture.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    head = git("rev-parse", "HEAD")
    assert project._source_state(tmp_path) == {"revision": head, "source_dirty": False}
    assert project._source_state(module.parent) == {"revision": None, "source_dirty": None}
    module.write_text("test = False\n")
    assert project._source_state(tmp_path) == {"revision": head, "source_dirty": True}


def test_external_digest_rejects_rewritten_local_receipt(miniature, tmp_path, monkeypatch):
    source, score = miniature
    _mock_reader(monkeypatch, score)
    root = tmp_path / "sealed"
    pred = project.create_prediction(source, root, profile="orchestra", device="cpu", workers=1)
    receipt = root / "prediction" / "receipt.json"
    changed = Score.load(pred.ledger)
    changed = replace(
        changed, attacks=(replace(changed.attacks[0], pitch=63), *changed.attacks[1:])
    )
    pred.ledger.unlink()
    changed.save(pred.ledger)
    values = json.loads(receipt.read_bytes())
    values["ledger_sha256"] = score_hash(changed)
    receipt.write_text(json.dumps(values))
    assert project.first_prediction(root).digest == score_hash(changed)
    with pytest.raises(ValueError, match="fingerprint"):
        project.first_prediction(root, expected=pred.digest)
