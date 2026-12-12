"""Bundle player editions separately from input audio, experiments and scores."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from edition.check import audit

from .strings_grade import evaluate
from .strings_round import BASE, FREEZE, SPEC, inputs, sha, verify


def pack(out, paths):
    with ZipFile(out, "w", ZIP_DEFLATED) as z:
        records = []
        for key, p in sorted(paths.items()):
            z.write(p, key)
            records.append(hashlib.sha256(p.read_bytes()).hexdigest() + "  " + key)
        z.writestr("SHA256SUMS", "\n".join(records) + "\n")
    with ZipFile(out) as z:
        assert z.testzip() is None
    print(out, out.stat().st_size)


def main():
    verify()
    for folder, label in [(FREEZE, "initial"), (BASE / "revised", "revised")]:
        result = evaluate(folder)
        assert result == json.loads((BASE / (label + ".json")).read_text())
        audit(folder)
    players = {}
    for role, book in [
        ("development", "01-Mozart"),
        ("performance", "02-Mozart-Second-Performance"),
        ("transfer", "03-Beethoven"),
    ]:
        folder = BASE / "revised" / role / "roster"
        for f in folder.rglob("*"):
            if f.suffix not in {".pdf", ".musicxml", ".mid", ".ly"} or f.name.startswith(
                "Transposed-score"
            ):
                continue
            players[book + "/" + str(f.relative_to(folder))] = f
        for label in ("audio", "roster"):
            assert sha(folder / "Concert-score.musicxml") == sha(
                folder.parent / label / "Concert-score.musicxml"
            )
    players["Listening-room.html"] = BASE / "Listen.html"
    players["Readme.txt"] = Path("benchmarks/playing.txt")
    pack(BASE.parent / "String-Quartet-Editions.zip", players)
    research = {}
    for pattern in [
        "docs/research/strings.md",
        "benchmarks/*",
        "LICENSE",
        "requirements.txt",
        "pyproject.toml",
        "orchestra/*.py",
        "strings/*.py",
        "edition/*.py",
        "scripts/strings*.py",
        "scripts/strings_listen.html",
        "scripts/listening.py",
        "scripts/fetch.py",
        "scripts/models.sha256",
        "tests/test_strings.py",
        "runs/schema/*.xsd",
        "runs/strings/acoustic/*.npz",
        "outputs/strings/*.md",
        "outputs/strings/*.json",
        "outputs/strings/Playing.txt",
        "outputs/strings/grading/*.krn",
        "outputs/strings/frozen/**/*",
        "outputs/strings/revised/**/*",
    ]:
        for p in Path(".").glob(pattern):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".log", ".flac"):
                research[str(p)] = p
    for item in SPEC["clips"]:
        wav = inputs(item)
        research[str(wav)] = wav
    pack(BASE.parent / "String-Quartet-Research.zip", research)


if __name__ == "__main__":
    main()
