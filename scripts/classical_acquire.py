"""Acquire one preselected recording only after an independently hashed model freeze.

The private source manifest and original compressed audio never enter the
inference input directory. No score, MIDI, annotations, or stems are fetched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from experiments.provenance import file_sha256
from scripts.classical_gate import local, record_write, verify_freeze

MAX_SOURCE_BYTES = 128 * 1024 * 1024


def download(url, output, expected_bytes, expected_sha1):
    if urlparse(url).scheme != "https":
        raise ValueError("The recording URL must use HTTPS")
    if not isinstance(expected_bytes, int) or not 0 < expected_bytes <= MAX_SOURCE_BYTES:
        raise ValueError("Invalid source byte length")
    digest = hashlib.sha1(usedforsecurity=False)
    count = 0
    request = Request(url, headers={"User-Agent": "classical-evaluation/1.0"})
    with urlopen(request, timeout=60) as response, Path(output).open("xb") as dest:
        while block := response.read(1024 * 1024):
            count += len(block)
            if count > expected_bytes:
                raise ValueError("Source exceeds the pinned catalogue size")
            digest.update(block)
            dest.write(block)
    if count != expected_bytes or digest.hexdigest() != expected_sha1.lower():
        raise ValueError("Source bytes do not match the catalogued SHA-1 and length")


def decode(source, dest):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for anonymous PCM decoding")
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-map_metadata",
        "-1",
        "-vn",
        "-c:a",
        "pcm_s24le",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-f",
        "wav",
        str(dest),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0]


def acquire(root, source_path, source_digest, freeze_path, freeze_digest):
    root = Path(root).resolve(strict=True)
    verify_freeze(root, freeze_path, freeze_digest)
    source = local(root, source_path)
    if not source.is_relative_to(root / "runs/classical/private"):
        raise ValueError("Source metadata must remain in the private bundle")
    if file_sha256(source) != source_digest.lower():
        raise ValueError("Private source manifest changed")
    record = json.loads(source.read_text())["recording"]
    private = root / "runs/classical/private"
    inputs = root / "runs/classical/input"
    raw_dest, audio_dest, receipt = (
        private / "audio-source.mp3",
        inputs / "audio.wav",
        private / "acquisition.json",
    )
    if any(p.exists() for p in (raw_dest, audio_dest, receipt)):
        raise FileExistsError("Preserve the first acquisition")
    if (private / "reference").exists() and any((private / "reference").rglob("*")):
        raise ValueError("Reference material is present before prediction")
    inputs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".acquire-", dir=private) as temporary:
        tmp = Path(temporary)
        raw, wav = tmp / "source.mp3", tmp / "audio.wav"
        download(record["direct_url"], raw, record["bytes"], record["imslp_sha1"])
        decoder = decode(raw, wav)
        verify_freeze(root, freeze_path, freeze_digest)
        source_hash, wave_hash = file_sha256(raw), file_sha256(wav)
        # Hard links are exclusive and leave no title-bearing filename in the
        # inference directory. The private receipt is not passed to inference.
        os.link(raw, raw_dest)
        created_audio = False
        try:
            os.link(wav, audio_dest)
            created_audio = True
            info = {
                "format": "classical-acquisition/1",
                "source_manifest_path": source_path,
                "source_manifest_sha256": source_digest,
                "model_freeze_sha256": freeze_digest,
                "original_sha256": source_hash,
                "anonymous_audio_sha256": wave_hash,
                "source_bytes": record["bytes"],
                "source_sha1": record["imslp_sha1"],
                "decoder": decoder,
                "decode": "first audio stream; no metadata; PCM 24-bit WAV; native rate/channels",
            }
            receipt_hash = record_write(receipt, info)
        except BaseException:
            if created_audio:
                audio_dest.unlink(missing_ok=True)
            raw_dest.unlink(missing_ok=True)
            raise
    return {"audio_sha256": wave_hash, "acquisition_sha256": receipt_hash}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--source-sha256", required=True)
    p.add_argument("--freeze", required=True)
    p.add_argument("--freeze-sha256", required=True)
    a = p.parse_args()
    result = acquire(Path.cwd(), a.source, a.source_sha256, a.freeze, a.freeze_sha256)
    print("Anonymous PCM input SHA-256:", result["audio_sha256"])
    print("Private acquisition receipt SHA-256:", result["acquisition_sha256"])


if __name__ == "__main__":
    main()
