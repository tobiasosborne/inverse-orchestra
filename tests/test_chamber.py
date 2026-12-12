import hashlib

import pytest

from scripts import chamber_data as data


def test_catalogue_groups_all_rearrangements_and_masks_track_order():
    dev, test = [data.panels()[k] for k in ("dev", "test")]
    assert len(dev) == 10 and len(test) == 24
    assert len({r["work"] for r in test}) == 17
    assert not {r["work"] for r in dev} & {r["work"] for r in test}
    for r in dev + test:
        assert data.roster(r) == data.roster({**r, "instruments": list(reversed(r["instruments"]))})
        assert len(r["files"]) == len(data.roster(r)) + 2
        assert all(
            data.url(f).startswith("https://huggingface.co/datasets/Eredis02/URMP/resolve/")
            for f in r["files"]
        )


def test_audio_fetch_never_opens_references(tmp_path, monkeypatch):
    called = []

    def waveform(row, acquire):
        called.append(row["id"])
        return tmp_path / "clip.wav"

    monkeypatch.setattr(data, "waveform", waveform)
    monkeypatch.setattr(data, "reference_files", lambda *a: pytest.fail("Unexpected label request"))
    monkeypatch.setattr(data, "ROOT", tmp_path)
    assert data.fetch("audio") == 34
    assert len(called) == len(set(called)) == 34
    for role in ("dev", "test"):
        assert not any(
            n in (tmp_path / (role + ".json")).read_text()
            for n in ["Jupiter", "Fugue", "Dance", "March"]
        )


def test_labels_are_pinned_to_git_objects(tmp_path):
    p = tmp_path / "ref.txt"
    p.write_bytes(b"abc")
    expected = {"bytes": 3, "git_blob": hashlib.sha1(b"blob 3\0abc").hexdigest()}
    assert data.validate(p, expected) == p
    p.write_bytes(b"abd")
    with pytest.raises(ValueError, match="Digest"):
        data.validate(p, expected)
    with pytest.raises(ValueError):
        data.url({"path": "../other.wav"})
