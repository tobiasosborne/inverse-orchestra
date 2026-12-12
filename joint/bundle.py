"""Portable experiment and optional full audio archive."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from .observations import OUT


def main():
    files = [
        Path(p)
        for p in (
            "docs/research/joint.md",
            "LICENSE",
            "pyproject.toml",
            "requirements.txt",
            "weights/sections.npz",
            "runs/inverse/instruments.npz",
            "outputs/test.json",
            "outputs/dev.json",
        )
    ]
    for directory in ("joint", "orchestra", "scripts", "tests", "inverse", "experiments"):
        files.extend(p for p in Path(directory).iterdir() if p.is_file())
    files.extend(
        p
        for p in OUT.rglob("*")
        if p.is_file()
        and p.suffix not in (".flac", ".zip", ".log")
        and (p.parent.name != "lilypond" or p.suffix == ".ly")
    )
    audio = sorted((OUT / "mahler").glob("*/performance.flac"))
    assert len(audio) == 5
    for name, paths, compression in [
        ("Joint-score-lab.zip", files, ZIP_DEFLATED),
        ("Score-replay-FLAC.zip", audio, ZIP_STORED),
    ]:
        with ZipFile(OUT / name, "w", compression=compression) as z:
            for p in sorted(set(paths)):
                z.write(p, Path("Score-search") / p)
        with ZipFile(OUT / name) as z:
            assert z.testzip() is None
            print(name, len(z.namelist()), (OUT / name).stat().st_size, flush=True)


if __name__ == "__main__":
    main()
