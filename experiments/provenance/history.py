"""Audit predictions after source evolution without waiving any byte checks."""

import hashlib
import re
import subprocess
from pathlib import Path

from . import _outputs, _read_record, _root_path, file_sha256


def verify_history(
    root: Path, directory: Path, seal_digest: str, *, revision: str | None = None
) -> dict[str, str]:
    """Accept an exact source blob from the sealed Git commit for an old run.

    For earlier protocols which recorded hashes but omitted the commit,
    the caller may supply an independently published full commit identifier.
    This only locates candidate source bytes. Each file must still have the
    individual digest from the original frozen input list.

    Never substitute an alternative audio file, weight, external artifact or
    prediction. No code from the recorded revision is imported or executed.
    """
    root = root.resolve(strict=True)
    directory = _root_path(root, directory)
    path = directory.relative_to(root).as_posix()
    seal = _read_record(_root_path(root, directory / "seal.json"), seal_digest)
    spec = _read_record(_root_path(root, directory / "freeze.json"), seal["freeze"])
    if seal["run"] != path or spec["run"] != path:
        raise ValueError("Mismatched run directory")
    cfg = spec.get("settings", {})
    named = cfg.get("git") or cfg.get("revision")
    if named and revision and named != revision:
        raise ValueError("A supplied revision cannot replace the recorded commit")
    revision = named or revision
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Expected a complete recorded commit hash")
    for item, digest in spec["inputs"].items():
        file = _root_path(root, item)
        if file.is_file() and file_sha256(file) == digest:
            continue
        if not (
            file.suffix == ".py"
            and Path(item).parts[0]
            in {
                "scripts",
                "symphony",
                "experiments",
                "orchestra",
                "edition",
                "strings",
                "joint",
                "inverse",
            }
        ):
            raise ValueError(f"Original input changed: {item}")
        blob = subprocess.check_output(["git", "cat-file", "blob", revision + ":" + item], cwd=root)
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"Recorded revision does not reproduce {item}")
    actual = _outputs(root, spec["outputs"], spec["output_dirs"])
    if actual != seal["outputs"]:
        raise ValueError("Changed first predictions")
    return actual
