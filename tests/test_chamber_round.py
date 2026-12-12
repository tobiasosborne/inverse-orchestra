import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.chamber.trajectory import chairs
from scripts import chamber_grade
from scripts import chamber_round as runner
from symphony.chamber import INVENTORIES, READINGS
from symphony.score import Attack


def test_preserve_audio_identity_beside_inferred_rosters(monkeypatch, tmp_path):
    key = "e" * 64
    calls = []
    event = Attack(0.0, 0.25, 69, chairs([8])[0], 79, 0.9, 0.9)

    class Reader:
        def anonymous(self, d, *, use_portfolio):
            calls.append("audio")
            return (event,), [((8,), 0.75)]

        def proposals(self, d, members):
            calls.append("assisted")
            yield from (
                (method, (event,)) for method in INVENTORIES if not method.startswith("audio")
            )

    bank = SimpleNamespace(path=lambda k: tmp_path / "cache", key=lambda a: key)
    (tmp_path / "cache").write_bytes(b"fixture")
    monkeypatch.setattr(runner, "Listening", lambda: SimpleNamespace(bank=bank))
    monkeypatch.setattr(
        runner, "observe", lambda *a: {"notes": np.ones((1, 3)), "env": np.ones(100)}
    )
    monkeypatch.setattr(runner, "load", lambda *a: Reader())
    monkeypatch.setattr(runner, "notation", lambda *a: ({}, {k: {} for k in READINGS}))
    out = tmp_path / "predictions" / key
    assert runner.predict((key, [8], None, "d" * 64, out, None))[2] == 0
    record = json.loads((out / "attempt.json").read_text())
    assert record["audio"] == key
    assert record["inventories"]["audio"][0][0] == [8]
    assert calls == ["audio", "audio", "assisted"]
    with pytest.raises(FileExistsError):
        runner.predict((key, [8], None, "d" * 64, out, None))


def test_a_failed_waveform_still_accounts_for_every_arm(tmp_path):
    dest = tmp_path / "predictions" / ("c" * 64)
    runner.predict((dest.name, [8], None, "d" * 64, dest, "unsupported"))
    record = json.loads((dest / "attempt.json").read_text())
    assert set(record["scores"]) == set(READINGS)
    assert set(record["failures"]) >= set(INVENTORIES)
    assert json.loads((dest / "events.json").read_text()) == {}


def test_cannot_release_answers_with_a_different_seal(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="archived"):
        chamber_grade.check_panel(runner.RESULT, "e" * 64, False)
    with pytest.raises(ValueError, match="GPU"):
        runner.run(runner.RESULT, False, "cpu", 1)
