"""Freeze an anonymous audio-only test and seal its complete first predictions.

This tool contains no repertoire information and does not fetch a recording or
reference. The operator must independently retain the printed record digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from experiments.provenance import _atomic_file, file_sha256

FREEZE_FORMAT = "classical-model-freeze/1"
SEAL_FORMAT = "classical-first-predictions/1"
REQUIRED_EDITION = {"concert.musicxml", "ledger.json", "score.mid", "notes.csv"}


def local(root, value):
    root = Path(root).resolve(strict=True)
    rel = Path(value)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"Expected a relative workspace path: {value}")
    path = root / rel
    if path.resolve(strict=False) != path:
        raise ValueError(f"Symlink or noncanonical path is not allowed: {value}")
    return path


def record_write(path, data):
    encoded = (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    with _atomic_file(Path(path)) as f:
        f.write(encoded)
    return hashlib.sha256(encoded).hexdigest()


def record_read(path, digest, expected_format):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest.lower():
        raise ValueError("Record digest does not match the independently retained digest")
    data = json.loads(raw)
    if data.get("format") != expected_format:
        raise ValueError("Unexpected record format")
    return data


def package_versions():
    result = {}
    for name in (
        "numpy",
        "scipy",
        "torch",
        "torchaudio",
        "dettato",
        "scikit-learn",
        "joblib",
        "mido",
        "pypdf",
        "beat-this",
        "soundfile",
        "soxr",
    ):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def guard_settings(value):
    """Only explicit inference parameters may travel with the anonymous input."""
    common = {"information_budget", "device", "workers", "primary_variant", "revision"}
    additional = {"readings", "window_seconds", "tuning", "seed", "runtime", "randomness"}
    if not isinstance(value, dict) or set(value) - common - additional:
        raise ValueError("Unexpected target metadata in the model settings")
    if set(value) & additional:
        if (
            set(value) != common | additional
            or value["tuning"] != "neutral"
            or value["window_seconds"] != 36
        ):
            raise ValueError("Unexpected movement settings")
        if value["seed"] != 401 or value["randomness"] != "fixed-seeds-cuda-best-effort":
            raise ValueError("Expected the frozen seed policy")
        if not isinstance(value["readings"], dict):
            raise ValueError("Expected declared readings")
        choices = {
            "hearing": {"joint", "retimed", "alternative"},
            "pulse": {"integrated", "earlier", "local"},
            "scale": {"original", "shorter", "longer", "regroup"},
            "treatment": {"legacy", "raw", "phrase"},
        }
        for params in value["readings"].values():
            if set(params) != set(choices) or any(v not in choices[k] for k, v in params.items()):
                raise ValueError("Unexpected target metadata in a reading")
        if set(value["runtime"]) != {
            "environment_sha256",
            "python_sha256",
            "files",
            "accelerator",
            "driver",
            "cuda",
        }:
            raise ValueError("Unexpected runtime metadata")


def require_committed(root, paths):
    code = [s for s in paths if Path(s).suffix in (".py", ".sh", ".cpp", ".h")]
    if not code:
        return
    try:
        subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", *code],
            stderr=subprocess.PIPE,
        )
        subprocess.check_output(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", *code])
    except subprocess.CalledProcessError as e:
        raise ValueError("Commit every declared source before the freeze") from e


def freeze(root, plan, output):
    """Snapshot declared inference files and settings before target acquisition."""
    root = Path(root).resolve(strict=True)
    input_dir = root / "runs/classical/input"
    private = root / "runs/classical/private"
    if input_dir.exists() and any(p.is_file() for p in input_dir.rglob("*")):
        raise ValueError("Target input is already present before model freeze")
    if any((private / name).exists() for name in ("audio-source.mp3", "acquisition.json")):
        raise ValueError("Target acquisition is already present before model freeze")
    reference = private / "reference"
    if reference.exists() and any(p.is_file() for p in reference.rglob("*")):
        raise ValueError("Reference files are present before model freeze")
    settings = plan.get("settings")
    if not isinstance(settings, dict) or settings.get("information_budget") != "audio-only":
        raise ValueError("Explicit audio-only settings are required")
    guard_settings(settings)
    if (
        settings.get("device") not in ("cpu", "cuda")
        or type(settings.get("workers")) is not int
        or settings["workers"] < 1
    ):
        raise ValueError("Specify cpu or cuda and a positive worker count")
    paths = plan.get("inputs")
    variants = plan.get("variants")
    if not isinstance(paths, list) or not paths or len(set(paths)) != len(paths):
        raise ValueError("Declare unique inference files and weights")
    if not isinstance(variants, dict) or not variants:
        raise ValueError("Predeclare prediction variants and directories")
    if settings.get("primary_variant") not in variants:
        raise ValueError("Declare one primary variant in the frozen settings")
    if not isinstance(settings.get("revision"), str) or not settings["revision"].strip():
        raise ValueError("Record the model code revision")
    git_head = None
    if (root / ".git").exists():
        git_head = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        if settings["revision"] != git_head:
            raise ValueError("Declared revision differs from the current Git commit")
    if git_head is not None:
        require_committed(root, paths)
    if "readings" in settings and set(settings["readings"]) != set(variants):
        raise ValueError("Undeclared comparison")
    manifest = {}
    for name in paths:
        path = local(root, name)
        if path.is_relative_to(root / "runs/classical/private"):
            raise ValueError("Private source metadata must not be an inference input")
        manifest[name] = file_sha256(path)
    dirs = {}
    for variant, name in variants.items():
        if not isinstance(variant, str) or not variant or not isinstance(name, str):
            raise ValueError("Invalid variant")
        path = local(root, name)
        if (
            not path.is_relative_to(root / "outputs/classical")
            or path == root / "outputs/classical"
        ):
            raise ValueError("Prediction directories must be under outputs/classical")
        if path.exists():
            raise FileExistsError("First prediction directory already exists")
        if any(
            path == x or path.is_relative_to(x) or x.is_relative_to(path) for x in dirs.values()
        ):
            raise ValueError("Prediction directories must be disjoint")
        dirs[variant] = path
    if any(local(root, output).is_relative_to(p) for p in dirs.values()):
        raise ValueError("The model freeze must stay outside the prediction folders")
    frozen = {
        "format": FREEZE_FORMAT,
        "inputs": manifest,
        "variants": dict(variants),
        "settings": settings,
        "git_head_at_freeze": git_head,
        "python": platform.python_version(),
        "packages": package_versions(),
    }
    return record_write(local(root, output), frozen)


def verify_freeze(root, path, digest):
    root = Path(root).resolve(strict=True)
    data = record_read(local(root, path), digest, FREEZE_FORMAT)
    for name, want in data["inputs"].items():
        if file_sha256(local(root, name)) != want:
            raise ValueError(f"Frozen inference file changed: {name}")
    if data["python"] != platform.python_version() or data["packages"] != package_versions():
        raise ValueError("Frozen Python or package versions changed")
    return data


def _variant_files(root, directory, variant, audio_digest):
    folder = local(root, directory)
    if not folder.is_dir():
        raise ValueError(f"Missing prediction directory: {directory}")
    attempt = folder / "attempt.json"
    if attempt.is_symlink():
        raise ValueError("Prediction symlinks are not allowed")
    data = json.loads(attempt.read_text())
    if data.get("audio") != audio_digest or data.get("method") != variant:
        raise ValueError("Attempt does not name the sealed audio and declared variant")
    failure = data.get("failure")
    if failure:
        if not isinstance(failure, str):
            raise ValueError("Failure reason must be text")
    else:
        claimed = data.get("digests")
        if not isinstance(claimed, dict) or not REQUIRED_EDITION <= set(claimed):
            raise ValueError("A successful prediction needs all edition artifacts and digests")
        for name in REQUIRED_EDITION:
            if (folder / name).is_symlink():
                raise ValueError("Prediction symlinks are not allowed")
            if file_sha256(folder / name) != claimed[name]:
                raise ValueError(f"Prediction artifact digest mismatch: {name}")
    members = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("Prediction symlinks are not allowed")
        if path.is_file():
            if path.stat().st_size == 0:
                raise ValueError("Empty prediction file")
            members[path.relative_to(root).as_posix()] = file_sha256(path)
    if not members:
        raise ValueError("Empty prediction directory")
    return {"status": "failure" if failure else "success", "files": members}


def verify_acquisition(
    root, receipt_path, receipt_digest, source_digest, freeze_digest, audio_digest
):
    root = Path(root).resolve(strict=True)
    private = root / "runs/classical/private"
    receipt_file = local(root, receipt_path)
    if not receipt_file.is_relative_to(private):
        raise ValueError("Acquisition receipt must remain private")
    receipt = record_read(receipt_file, receipt_digest, "classical-acquisition/1")
    if (
        receipt["source_manifest_sha256"] != source_digest.lower()
        or receipt["model_freeze_sha256"] != freeze_digest
        or receipt["anonymous_audio_sha256"] != audio_digest.lower()
    ):
        raise ValueError("Acquisition is not bound to the selected source, frozen model, and audio")
    source = local(root, receipt["source_manifest_path"])
    if not source.is_relative_to(private) or file_sha256(source) != source_digest.lower():
        raise ValueError("Selected source manifest changed")
    raw = private / "audio-source.mp3"
    if file_sha256(raw) != receipt["original_sha256"]:
        raise ValueError("Original acquired recording changed")
    return receipt


def seal(
    root,
    freeze_path,
    freeze_digest,
    audio_path,
    audio_digest,
    output,
    *,
    acquisition_path,
    acquisition_digest,
    source_digest,
):
    """Seal all predeclared predictions, including failure records, exactly once."""
    root = Path(root).resolve(strict=True)
    frozen = verify_freeze(root, freeze_path, freeze_digest)
    audio = local(root, audio_path)
    if not audio.is_relative_to(root / "runs/classical/input"):
        raise ValueError("Only the anonymous input audio may be sealed")
    if file_sha256(audio) != audio_digest.lower():
        raise ValueError("Anonymous audio digest mismatch")
    verify_acquisition(
        root, acquisition_path, acquisition_digest, source_digest, freeze_digest, audio_digest
    )
    forbidden = root / "runs/classical/private/reference"
    if forbidden.exists() and any(p.is_file() for p in forbidden.rglob("*")):
        raise ValueError("Reference files are present before the first prediction seal")
    if any(local(root, output).is_relative_to(local(root, p)) for p in frozen["variants"].values()):
        raise ValueError("Seal outside the prediction directories")
    variants = {
        name: _variant_files(root, folder, name, audio_digest.lower())
        for name, folder in frozen["variants"].items()
    }
    verify_freeze(root, freeze_path, freeze_digest)
    if file_sha256(audio) != audio_digest.lower():
        raise ValueError("Audio changed during sealing")
    record = {
        "format": SEAL_FORMAT,
        "freeze_path": freeze_path,
        "freeze_sha256": freeze_digest,
        "audio_path": audio_path,
        "audio_sha256": audio_digest.lower(),
        "acquisition_path": acquisition_path,
        "acquisition_sha256": acquisition_digest,
        "source_manifest_sha256": source_digest.lower(),
        "variants": variants,
    }
    return record_write(local(root, output), record)


def verify_seal(root, path, digest):
    root = Path(root).resolve(strict=True)
    data = record_read(local(root, path), digest, SEAL_FORMAT)
    frozen = verify_freeze(root, data["freeze_path"], data["freeze_sha256"])
    if file_sha256(local(root, data["audio_path"])) != data["audio_sha256"]:
        raise ValueError("Sealed audio changed")
    verify_acquisition(
        root,
        data["acquisition_path"],
        data["acquisition_sha256"],
        data["source_manifest_sha256"],
        data["freeze_sha256"],
        data["audio_sha256"],
    )
    current = {
        name: _variant_files(root, folder, name, data["audio_sha256"])
        for name, folder in frozen["variants"].items()
    }
    if current != data["variants"]:
        raise ValueError("Sealed predictions changed")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--plan", required=True)
    f.add_argument("--output", required=True)
    s = sub.add_parser("seal")
    s.add_argument("--freeze", required=True)
    s.add_argument("--freeze-sha256", required=True)
    s.add_argument("--audio", required=True)
    s.add_argument("--audio-sha256", required=True)
    s.add_argument("--acquisition", required=True)
    s.add_argument("--acquisition-sha256", required=True)
    s.add_argument("--source-sha256", required=True)
    s.add_argument("--output", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--seal", required=True)
    v.add_argument("--seal-sha256", required=True)
    a = p.parse_args()
    root = Path.cwd()
    if a.command == "freeze":
        plan = json.loads(local(root, a.plan).read_text())
        print("Model freeze SHA-256:", freeze(root, plan, a.output))
    elif a.command == "seal":
        print(
            "First prediction seal SHA-256:",
            seal(
                root,
                a.freeze,
                a.freeze_sha256,
                a.audio,
                a.audio_sha256,
                a.output,
                acquisition_path=a.acquisition,
                acquisition_digest=a.acquisition_sha256,
                source_digest=a.source_sha256,
            ),
        )
    else:
        verify_seal(root, a.seal, a.seal_sha256)
        print("First prediction seal verifies")


if __name__ == "__main__":
    main()
