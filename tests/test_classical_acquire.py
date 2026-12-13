"""Synthetic local recording only; no target network resource is contacted."""

import hashlib
import io
import json
import shutil
import subprocess

import pytest

from scripts.classical_acquire import acquire, download
from scripts.classical_gate import freeze


def test_download_checks_size_and_source_digest(tmp_path, monkeypatch):
    body = b"unrelated synthetic bytes"
    monkeypatch.setattr(
        "scripts.classical_acquire.urlopen", lambda *_args, **_kwargs: io.BytesIO(body)
    )
    dest = tmp_path / "source"
    sha1 = hashlib.sha1(body, usedforsecurity=False).hexdigest()
    download("https://example.invalid/source", dest, len(body), sha1)
    assert dest.read_bytes() == body
    with pytest.raises(ValueError, match="catalogued"):
        download("https://example.invalid/source", tmp_path / "bad", len(body), "0" * 40)
    with pytest.raises(ValueError, match="HTTPS"):
        download("http://example.invalid/source", tmp_path / "insecure", len(body), sha1)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required for PCM anonymization")
def test_acquire_strips_metadata_and_does_not_overwrite(tmp_path, monkeypatch):
    for folder in ("src", "runs/classical/private", "outputs/classical"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    (tmp_path / "src/model.py").write_text("pass\n")
    model = freeze(
        tmp_path,
        {
            "inputs": ["src/model.py"],
            "variants": {"primary": "outputs/classical/primary"},
            "settings": {
                "information_budget": "audio-only",
                "device": "cpu",
                "workers": 1,
                "primary_variant": "primary",
                "revision": "synthetic-fixture",
            },
        },
        "runs/classical/model.json",
    )
    original = tmp_path / "fixture.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.1",
            "-metadata",
            "title=SECRET FIXTURE TITLE",
            "-c:a",
            "pcm_s16le",
            str(original),
        ],
        check=True,
    )
    body = original.read_bytes()
    assert b"SECRET FIXTURE TITLE" in body
    source = tmp_path / "runs/classical/private/source.json"
    source.write_text(
        json.dumps(
            {
                "recording": {
                    "direct_url": "https://example.invalid/source",
                    "bytes": len(body),
                    "imslp_sha1": hashlib.sha1(body, usedforsecurity=False).hexdigest(),
                }
            }
        )
    )
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(
        "scripts.classical_acquire.urlopen", lambda *_args, **_kwargs: io.BytesIO(body)
    )
    result = acquire(
        tmp_path,
        "runs/classical/private/source.json",
        source_sha,
        "runs/classical/model.json",
        model,
    )
    wave = tmp_path / "runs/classical/input/audio.wav"
    assert hashlib.sha256(wave.read_bytes()).hexdigest() == result["audio_sha256"]
    assert (
        result["acquisition_sha256"]
        == hashlib.sha256(
            (tmp_path / "runs/classical/private/acquisition.json").read_bytes()
        ).hexdigest()
    )
    assert b"SECRET FIXTURE TITLE" not in wave.read_bytes()
    assert sorted(p.name for p in wave.parent.iterdir()) == ["audio.wav"]
    with pytest.raises(FileExistsError):
        acquire(
            tmp_path,
            "runs/classical/private/source.json",
            source_sha,
            "runs/classical/model.json",
            model,
        )
