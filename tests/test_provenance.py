from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np
import pytest

from experiments.provenance import (
    begin_run,
    file_manifest,
    file_sha256,
    manifest_digest,
    verify_run,
)
from experiments.provenance.cache import AudioCache


def make_file(root: Path, name: str, data: bytes = b"contents") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_manifest_is_portable_and_cannot_escape_root(tmp_path):
    a = make_file(tmp_path, "one/a")
    b = make_file(tmp_path, "one/b")
    copytree(tmp_path / "one", tmp_path / "two")
    first = file_manifest(tmp_path / "one", [b, "a", a])
    second = file_manifest(tmp_path / "two", ["a", "b"])
    assert list(first) == ["a", "b"]
    assert first == second
    assert manifest_digest(first) == manifest_digest(dict(reversed(list(second.items()))))
    with pytest.raises(ValueError, match="inside the root"):
        file_manifest(tmp_path / "two", ["../one/a"])
    (tmp_path / "two" / "link").symlink_to(a)
    with pytest.raises(ValueError, match="without symlinks"):
        file_manifest(tmp_path / "two", ["link"])


def test_missing_outputs_and_reruns_are_rejected(tmp_path):
    audio = make_file(tmp_path, "audio.wav")
    outputs = ["run/predictions/a.xml", "run/predictions/b.xml"]
    kwargs = {"inputs": [audio], "outputs": outputs, "output_dirs": ["run/predictions"]}
    run = begin_run(tmp_path, "run", **kwargs)
    with pytest.raises(FileExistsError):
        begin_run(tmp_path, "run", **kwargs)
    with pytest.raises(ValueError, match="No prediction seal"):
        verify_run(tmp_path, "run", "0" * 64)
    first = make_file(tmp_path, outputs[0])
    with pytest.raises(ValueError, match="Missing or empty prediction"):
        run.seal()
    second = make_file(tmp_path, outputs[1], b"")
    with pytest.raises(ValueError, match="Missing or empty prediction"):
        run.seal()
    second.write_bytes(b"second")
    seal = run.seal()
    assert verify_run(tmp_path, "run", seal) == {
        outputs[0]: file_sha256(first),
        outputs[1]: file_sha256(second),
    }
    with pytest.raises(FileExistsError):
        run.seal()
    with pytest.raises(FileExistsError):
        begin_run(tmp_path, "run", **kwargs)


@pytest.mark.parametrize(
    ("changed", "error"),
    [
        ("audio.wav", "File digest does not match"),
        ("run/predictions/a.xml", "Predictions differ"),
        ("run/predictions/nested/b.xml", "Predictions differ"),
        ("run/freeze.json", "Record digest does not match"),
        ("run/seal.json", "Record digest does not match"),
    ],
)
def test_grading_refuses_changed_files(tmp_path, changed, error):
    audio = make_file(tmp_path, "audio.wav")
    run = begin_run(tmp_path, "run", inputs=[audio], output_dirs=["run/predictions"])
    make_file(tmp_path, "run/predictions/a.xml")
    seal = run.seal()
    make_file(tmp_path, changed, b"changed")
    with pytest.raises(ValueError, match=error):
        verify_run(tmp_path, "run", seal)


def test_seal_refuses_changed_inputs_and_wrong_run(tmp_path):
    audio = make_file(tmp_path, "audio.wav")
    run = begin_run(tmp_path, "run", inputs=[audio], output_dirs=["run/predictions"])
    make_file(tmp_path, "run/predictions/a.xml")
    make_file(tmp_path, "audio.wav", b"changed")
    with pytest.raises(ValueError, match="File digest does not match"):
        run.seal()
    make_file(tmp_path, "audio.wav")
    seal = run.seal()
    copytree(tmp_path / "run", tmp_path / "wrong")
    with pytest.raises(ValueError, match="different run directory"):
        verify_run(tmp_path, "wrong", seal)


def test_only_one_concurrent_first_run_and_seal_wins(tmp_path):
    audio = make_file(tmp_path, "audio.wav")
    output = "run/prediction.xml"

    def start():
        return begin_run(tmp_path, "run", inputs=[audio], outputs=[output])

    def race(executor, op):
        results = []
        for result in [executor.submit(op), executor.submit(op)]:
            try:
                results.append(result.result())
            except FileExistsError:
                pass
        assert len(results) == 1
        return results[0]

    with ThreadPoolExecutor(2) as executor:
        run = race(executor, start)
        make_file(tmp_path, output)
        seal = race(executor, run.seal)
    assert list(verify_run(tmp_path, "run", seal)) == [output]


@pytest.mark.parametrize("changed", ["source.py", "weights.npz", "schema", "settings"])
def test_cache_misses_after_pipeline_changes(tmp_path, changed):
    audio = make_file(tmp_path, "audio.wav")
    source = make_file(tmp_path, "source.py")
    weights = make_file(tmp_path, "weights.npz")
    args = {"source": [source], "weights": [weights], "schema": "v1", "settings": {"rate": 22050}}
    first = AudioCache(tmp_path, "cache", **args)
    first_key = first.key(audio)
    first.store(first_key, {"values": np.arange(5)})
    np.testing.assert_array_equal(first.load(first_key)["values"], np.arange(5))
    if changed == "schema":
        args["schema"] = "v2"
    elif changed == "settings":
        args["settings"]["rate"] = 44100
    else:
        make_file(tmp_path, changed, b"changed")
    second = AudioCache(tmp_path, "cache", **args)
    second_key = second.key(audio)
    assert first_key.audio_sha256 == second_key.audio_sha256
    assert first_key.sha256 != second_key.sha256
    assert second.load(second_key) is None
    with pytest.raises(ValueError, match="different producer bundle"):
        second.load(first_key)


def test_cache_refuses_same_audio_from_another_producer_or_without_provenance(tmp_path):
    audio = make_file(tmp_path, "audio.wav")
    other = make_file(tmp_path, "other.wav")
    source = make_file(tmp_path, "source.py")
    first = AudioCache(tmp_path, "cache", source=[source], weights=[], schema="v1")
    second = AudioCache(tmp_path, "cache", source=[source], weights=[], schema="v2")
    first_key = first.key(audio)
    second_key = second.key(audio)
    assert first.key(other) == first_key
    old_path = first.store(first_key, {"values": [42]})
    with pytest.raises(FileExistsError):
        first.store(first_key, {"values": [43]})
    new_path = second.path(second_key)
    copyfile(old_path, new_path)
    with pytest.raises(ValueError, match="Cache provenance does not match"):
        second.load(second_key)
    np.savez_compressed(new_path, values=[42], audio_sha256=first_key.audio_sha256)
    with pytest.raises(ValueError, match="Cache provenance does not match"):
        second.load(second_key)


def test_cache_checks_payload_as_well_as_recording_and_producer(tmp_path):
    audio = make_file(tmp_path, "audio.wav")
    source = make_file(tmp_path, "source.py")
    cache = AudioCache(tmp_path, "observations", source=[source], weights=[], schema="v1")
    key = cache.key(audio)
    path = cache.store(key, {"spectrum": np.arange(12)})
    assert cache.load(key)["spectrum"].shape == (12,)
    with np.load(path) as f:
        arrays = dict(f)
    arrays["spectrum"] = arrays["spectrum"].reshape(3, 4)
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="contents changed"):
        cache.load(key)
    source.write_text("changed")
    with pytest.raises(ValueError, match="Producer changed"):
        cache.key(audio)


def test_archived_reader_requires_original_bytes_for_assets_and_published_code(tmp_path):
    import subprocess

    from experiments.provenance.history import verify_history

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    git("init", "-q")
    module = make_file(tmp_path, "scripts/source.py", b"old")
    inputs = make_file(tmp_path, "input.wav", b"sound")
    git("add", "scripts/source.py", "input.wav")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    head = git("rev-parse", "HEAD")
    file = tmp_path / "run" / "ledger.json"
    frozen = begin_run(
        tmp_path, "run", inputs=[module, inputs], outputs=[file], settings={"git": head}
    )
    file.write_text("score")
    digest = frozen.seal()
    module.write_text("new")
    with pytest.raises(ValueError):
        verify_run(tmp_path, "run", digest)
    assert list(verify_history(tmp_path, tmp_path / "run", digest)) == ["run/ledger.json"]
    inputs.write_bytes(b"other")
    with pytest.raises(ValueError, match="Original input"):
        verify_history(tmp_path, tmp_path / "run", digest)
    inputs.write_bytes(b"sound")
    file.write_text("changed")
    with pytest.raises(ValueError, match="Changed first"):
        verify_history(tmp_path, tmp_path / "run", digest)


def test_hash_only_study_can_use_the_exact_git_source_but_no_other_commit(tmp_path):
    import subprocess

    from experiments.provenance.history import verify_history

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    git("init", "-q")
    module = make_file(tmp_path, "symphony/score.py", b"old")
    inputs = make_file(tmp_path, "input.wav", b"sound")
    git("add", "symphony/score.py", "input.wav")

    def save():
        git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qam",
            "fixture",
        )
        return git("rev-parse", "HEAD")

    source = save()
    studies = {}
    for name, settings in (("hashes", {}), ("named", {"revision": source})):
        record = begin_run(
            tmp_path, name, inputs=[module, inputs], outputs=[f"{name}/answer"], settings=settings
        )
        (tmp_path / name / "answer").write_text("ok")
        studies[name] = record.seal()
    module.write_text("changed")
    second = save()
    for name, pin in studies.items():
        assert len(verify_history(tmp_path, tmp_path / name, pin, revision=source)) == 1
        with pytest.raises(ValueError):
            verify_history(tmp_path, tmp_path / name, pin, revision=second)
    with pytest.raises(ValueError):
        verify_history(tmp_path, tmp_path / "hashes", studies["hashes"])
    assert verify_history(tmp_path, tmp_path / "named", studies["named"])
    inputs.write_bytes(b"new")
    with pytest.raises(ValueError, match="Original input"):
        verify_history(tmp_path, tmp_path / "hashes", studies["hashes"], revision=source)
