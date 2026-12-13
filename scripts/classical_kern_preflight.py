"""Inspect generic Humdrum spine structure after a valid first-prediction seal.

This is not a score converter or evidence that a symbolic edition is correct.
Only aggregate feature counts are emitted. No external files are downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from experiments.provenance import file_sha256
from scripts.classical_gate import local, verify_seal

PATH_OPS = {"*^", "*v", "*x", "*+", "*-"}


def git_blob_digest(path):
    """Git's SHA-1 over the blob header and bytes, not a raw-file SHA-1."""
    path = Path(path)
    size = path.stat().st_size
    result = hashlib.sha1(usedforsecurity=False)
    result.update(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            result.update(block)
    return size, result.hexdigest()


def inspect(text):
    """Validate tab counts and spine-path structure without guessing voices."""
    kinds = None
    features = Counter()
    terminated = False
    for number, line in enumerate(text.splitlines(), 1):
        if not line or line.startswith("!!"):
            continue
        row = line.split("\t")
        if kinds is None:
            if not all(token.startswith("**") for token in row):
                raise ValueError(f"Line {number}: expected exclusive spine interpretations")
            kinds = list(row)
            features["initial_spines"] = len(row)
            features["initial_kern_spines"] = sum(x == "**kern" for x in row)
            continue
        if terminated:
            raise ValueError(f"Line {number}: data after all spines terminated")
        if len(row) != len(kinds):
            raise ValueError(f"Line {number}: spine count mismatch")
        if any(x in PATH_OPS for x in row):
            if any(not x.startswith("*") for x in row):
                raise ValueError(f"Line {number}: mixed path and data")
            swaps = [i for i, token in enumerate(row) if token == "*x"]
            if len(swaps) not in (0, 2):
                raise ValueError(f"Line {number}: unsupported exchange")
            if swaps:
                kinds[swaps[0]], kinds[swaps[1]] = kinds[swaps[1]], kinds[swaps[0]]
                features["exchange_paths"] += 1
            new, i = [], 0
            while i < len(row):
                token = row[i]
                if token == "*^":
                    new.extend([kinds[i], kinds[i]])
                    features["split_paths"] += 1
                elif token == "*+":
                    new.extend([kinds[i], None])
                    features["add_paths"] += 1
                elif token == "*-":
                    features["terminated_spines"] += 1
                elif token == "*v":
                    j = i
                    while j < len(row) and row[j] == "*v":
                        j += 1
                    if j - i < 2 or len(set(kinds[i:j])) != 1:
                        raise ValueError(f"Line {number}: invalid or mixed-type join")
                    new.append(kinds[i])
                    features["join_paths"] += 1
                    i = j - 1
                else:
                    new.append(kinds[i])
                i += 1
            kinds = new
            terminated = not kinds
            continue
        for i, token in enumerate(row):
            if kinds[i] is None and not token.startswith(("*", "!")):
                raise ValueError(f"Line {number}: added spine has no exclusive interpretation")
            if token.startswith("**"):
                kinds[i] = token
            elif token.startswith("*M") and "/" in token:
                features["meter_interpretations"] += 1
            elif token.startswith("*I"):
                features["instrument_interpretations"] += 1
            elif token.startswith(("*Tr", "*ITr")):
                features["transposition_interpretations"] += 1
            elif token.startswith("="):
                features["barline_fields"] += 1
                if ":|" in token or "|:" in token or token.count(":"):
                    features["repeat_barline_fields"] += 1
            elif (
                kinds[i] == "**kern" and token and token[0] not in ("*", "!", "=") and token != "."
            ):
                features["kern_data_fields"] += 1
                features["multinote_fields"] += " " in token
                features["grace_fields"] += "q" in token or "Q" in token
                features["rest_fields"] += "r" in token
                features["tie_fields"] += any(c in token for c in "[]_")
    if kinds is None or not terminated:
        raise ValueError("Missing spine header or final spine termination")
    return {
        "format": "classical-kern-preflight/1",
        "features": dict(sorted(features.items())),
        "limitations": [
            "No note, rhythm, pitch, staff, repeat or transposition correctness is certified",
            "Post-seal conversion and independent printed-score review remain required",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", required=True)
    p.add_argument("--seal-sha256", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--reference-sha256", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--git-blob-sha1", help="expected Git blob ID, if supplied by catalogue")
    p.add_argument("--git-size", type=int, help="expected byte size for that Git blob")
    a = p.parse_args()
    if bool(a.git_blob_sha1) != (a.git_size is not None):
        raise ValueError("Git blob ID and size must be supplied together")
    root = Path.cwd().resolve()
    verify_seal(root, a.seal, a.seal_sha256)
    reference = local(root, a.reference)
    if not reference.is_relative_to(root / "runs/classical/private/reference"):
        raise ValueError("Reference must remain in the private grading bundle")
    output = local(root, a.output)
    if not output.is_relative_to(root / "outputs/classical"):
        raise ValueError("Preflight output must stay local")
    if output.exists():
        raise FileExistsError("Preserve earlier preflight")
    if file_sha256(reference) != a.reference_sha256.lower():
        raise ValueError("Reference digest mismatch")
    blob_id = None
    if a.git_blob_sha1:
        size, blob_id = git_blob_digest(reference)
        if size != a.git_size or blob_id != a.git_blob_sha1.lower():
            raise ValueError("Reference differs from the pinned Git blob")
    report = inspect(reference.read_text())
    report.update(
        seal_sha256=a.seal_sha256, reference_sha256=a.reference_sha256, git_blob_sha1=blob_id
    )
    with output.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
