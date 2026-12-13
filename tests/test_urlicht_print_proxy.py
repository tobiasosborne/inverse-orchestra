import hashlib

import mido
import pytest

from scripts.urlicht_check import compare, meter_comparison, midi_track
from scripts.urlicht_print import validate


def reference():
    return {
        "format": "urlicht-print/1",
        "complete": True,
        "bars": [
            {"bar": 1, "meter": [4, 4], "length": "1"},
            {"bar": 2, "meter": [3, 4], "length": "3"},
        ],
        "notes": [
            {
                "bar": 1,
                "offset": "0",
                "duration": "1",
                "pitch": 60,
                "step": "C",
                "alter": 0,
                "octave": 4,
            },
            {
                "bar": 2,
                "offset": "0",
                "duration": "2",
                "pitch": 62,
                "step": "D",
                "alter": 0,
                "octave": 4,
            },
        ],
        "rests": [{"bar": 2, "offset": "2", "duration": "1"}],
        "unresolved": [],
    }


def example_midi(path, duplicate=False):
    midi = mido.MidiFile(ticks_per_beat=480)
    t = mido.MidiTrack()
    t.name = "solo"
    t.append(mido.MetaMessage("lyrics", text="should never be included", time=0))
    t.append(mido.Message("note_on", note=60, velocity=70, time=960))
    t.append(mido.Message("note_off", note=60, time=480))
    t.append(mido.Message("note_on", note=62, velocity=70, time=0))
    t.append(mido.Message("note_on", note=62, velocity=0, time=960))
    midi.tracks.append(t)
    if duplicate:
        t2 = mido.MidiTrack()
        t2.name = "solo"
        midi.tracks.append(t2)
    midi.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_first_attack_translation_is_separate_and_exact(tmp_path):
    path = tmp_path / "synth.mid"
    sha = example_midi(path)
    notes, meta = midi_track(path, sha, "solo")
    sample = reference()
    result = compare(sample, validate(sample), notes)
    assert result["raw"]["exact_span"]["matched"] == 0
    assert result["first_attack_offset_diagnostic"]["midi_minus_print_quarters"] == "2"
    assert result["first_attack_offset_diagnostic"]["exact_span"]["matched"] == 2
    assert result["paired_attack_order"]["equal_duration"] == 2
    assert meta["ticks_per_quarter"] == 480
    assert "should never be included" not in str((meta, result))


def test_rejects_digest_mismatch_and_ambiguous_named_track(tmp_path):
    path = tmp_path / "synth.mid"
    sha = example_midi(path, duplicate=True)
    with pytest.raises(ValueError, match="digest mismatch"):
        midi_track(path, "0" * 64, "solo")
    with pytest.raises(ValueError, match="uniquely named"):
        midi_track(path, sha, "solo")


def test_rejects_asynchronous_midi(tmp_path):
    path = tmp_path / "asynchronous.mid"
    midi = mido.MidiFile(type=2, ticks_per_beat=480)
    track = mido.MidiTrack()
    track.name = "solo"
    midi.tracks.append(track)
    midi.save(path)
    with pytest.raises(ValueError, match="shared timeline"):
        midi_track(path, hashlib.sha256(path.read_bytes()).hexdigest(), "solo")


def test_meter_diagnostic_distinguishes_literal_and_equal_extent():
    sample = reference()
    valid = validate(sample)
    metadata = {
        "time_signatures": [
            {"quarter": "0", "numerator": 4, "denominator": 4},
            {"quarter": "3", "numerator": 6, "denominator": 8},
        ]
    }
    result = meter_comparison(sample, valid, metadata, 2)
    assert result["counts"] == {"literal_match": 1, "different_signature_equal_nominal_extent": 1}
    assert result["midbar_declarations"] == []
    metadata["time_signatures"].append({"quarter": "3", "numerator": 4, "denominator": 4})
    result = meter_comparison(sample, valid, metadata, 2)
    assert result["counts"]["unknown_or_conflicting"] == 1
    metadata["time_signatures"].append({"quarter": "7/2", "numerator": 4, "denominator": 4})
    assert meter_comparison(sample, valid, metadata, 2)["midbar_declarations"] == ["7/2"]
