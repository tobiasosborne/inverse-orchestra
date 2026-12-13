"""Issue one predeclared anonymous prediction or preserve its failure record."""

import traceback
from pathlib import Path

from experiments.provenance import file_sha256
from scripts.classical_gate import local, record_write, verify_freeze
from symphony.transcribe import edition


def issue(root, freeze_path, freeze_digest, audio_path, audio_digest, variant, build_score):
    """Call ``build_score()`` without score metadata, export, and write attempt.json.

    ``build_score`` is the already frozen inference pipeline. It must take only
    the anonymous audio and explicitly frozen model resources in its closure.
    Caller runs every predeclared variant before invoking the seal command.
    """
    root = Path(root).resolve(strict=True)
    frozen = verify_freeze(root, freeze_path, freeze_digest)
    if variant not in frozen["variants"]:
        raise ValueError("Prediction variant was not declared in the model freeze")
    audio = local(root, audio_path)
    if (
        not audio.is_relative_to(root / "runs/classical/input")
        or file_sha256(audio) != audio_digest.lower()
    ):
        raise ValueError("Anonymous audio path or digest mismatch")
    reference = root / "runs/classical/private/reference"
    if reference.exists() and any(p.is_file() for p in reference.rglob("*")):
        raise ValueError("Reference material is present before prediction")
    dest = local(root, frozen["variants"][variant])
    dest.mkdir(parents=True, exist_ok=False)
    try:
        score = build_score()
        report = edition(score, dest)
        verify_freeze(root, freeze_path, freeze_digest)
        if file_sha256(audio) != audio_digest.lower():
            raise ValueError("Anonymous audio changed during prediction")
        attempt = {**report, "audio": audio_digest.lower(), "method": variant}
    except Exception as exc:  # noqa: BLE001 - retaining a failed first attempt is required
        attempt = {
            "audio": audio_digest.lower(),
            "method": variant,
            "failure": repr(exc),
            "trace": traceback.format_exc(),
        }
    digest = record_write(dest / "attempt.json", attempt)
    return {
        "status": "failure" if "failure" in attempt else "success",
        "attempt_path": (dest / "attempt.json").relative_to(root).as_posix(),
        "attempt_sha256": digest,
    }
