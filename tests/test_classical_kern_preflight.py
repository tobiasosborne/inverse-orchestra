"""Synthetic spine paths only; no target or third-party score is opened."""

import pytest

from scripts.classical_kern_preflight import inspect


def test_spine_splits_chords_repeats_and_termination_are_counted():
    sample = "!! synthetic score\n**kern\t**kern\n*Iviolin\t*Iflute\n*M2/4\t*M2/4\n=1\t=1\n4c 4e\t4g\n*^\t*\n4d\t4f\t.\n*v\t*v\t*\n=2:|\t=2:|\n4c[\t4r\n4c]\t4qg\n*-\t*-"
    f = inspect(sample)["features"]
    assert f["initial_spines"] == 2 and f["initial_kern_spines"] == 2
    assert f["split_paths"] == 1 and f["join_paths"] == 1
    assert f["multinote_fields"] == 1 and f["repeat_barline_fields"] == 2
    assert f["grace_fields"] == 1 and f["tie_fields"] == 2


def test_rejects_malformed_or_unterminated_paths():
    with pytest.raises(ValueError, match="spine count"):
        inspect("**kern\t**kern\n4c\n*-\t*-\n")
    with pytest.raises(ValueError, match="join"):
        inspect("**kern\t**kern\n*v\t*\n")
    with pytest.raises(ValueError, match="termination"):
        inspect("**kern\n4c\n")


def test_git_blob_digest_includes_object_header(tmp_path):
    import hashlib

    from scripts.classical_kern_preflight import git_blob_digest

    data = b"synthetic fixture\n"
    path = tmp_path / "fixture.krn"
    path.write_bytes(data)
    size, value = git_blob_digest(path)
    expected = hashlib.sha1(
        b"blob " + str(len(data)).encode() + b"\0" + data, usedforsecurity=False
    ).hexdigest()
    assert size == len(data) and value == expected
    assert value != hashlib.sha1(data, usedforsecurity=False).hexdigest()


def test_added_spine_requires_explicit_type():
    good = "**kern\n*+\n*\t**kern\n4c\t4e\n*-\t*-\n"
    assert inspect(good)["features"]["add_paths"] == 1
    bad = "**kern\n*+\n4c\t4e\n*-\t*-\n"
    with pytest.raises(ValueError, match="exclusive interpretation"):
        inspect(bad)
