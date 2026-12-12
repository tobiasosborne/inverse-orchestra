import json

import pytest

from scripts.chamber_transcribe import main, parse, publish_draft
from symphony.engraving import audit_publication
from symphony.score import Attack, Bar, Chair, Score, Written


def test_anonymous_default_and_repeated_player_arguments():
    assert parse(["a.wav", "--out", "folder"]).player is None
    opts = parse(
        [
            "a.wav",
            "--out",
            "folder",
            "--player",
            "violin",
            "--player",
            "violin",
            "--player",
            "double-bass",
        ]
    )
    assert opts.player == ["violin", "violin", "double-bass"]


def test_local_study_draft_reopens_and_refuses_overwrite(tmp_path):
    a = Attack(0.0, 0.36, 74, Chair(2), 65, 0.9, 0.8)
    s = Score((Bar(0, 96, 4, 4),), ((0, 0.0), (96, 2.0)), (a,), (Written(0, 0, 24),))
    destination = tmp_path / "take"
    card = publish_draft(s, {"source": "fixture"}, destination, pdf=False, playback=False)
    assert card["parts"] == {"S02D01": "Clarinet I"}
    assert json.loads((destination / "report.json").read_text()) == card
    assert (destination / "edition" / "parts" / "S02D01.musicxml").is_file()
    restored = Score.load(destination / "ledger.json")
    audit_publication(
        restored, destination / "edition", expected_audit_sha256=card["publication_sha256"]
    )
    with pytest.raises(FileExistsError):
        main(["missing.wav", "--out", str(destination)])


def test_chamber_study_uses_a_single_player_per_line(tmp_path, monkeypatch):
    from scripts import chamber_transcribe

    def audition(ledger, path, *, workers, preset):
        assert preset == "chamber" and workers == 2
        return {"players": len(Score.load(ledger).chairs)}

    s = Score(
        (Bar(0, 96, 4, 4),),
        ((0, 0.0), (96, 2.0)),
        (Attack(0.0, 0.39, 75, Chair(8), 65, 0.9, 0.9),),
        (Written(0, 0, 24),),
    )
    monkeypatch.setattr(chamber_transcribe, "perform", audition)
    report = publish_draft(s, {}, tmp_path / "take", workers=2, pdf=False)
    assert report["playback"]["players"] == 1
