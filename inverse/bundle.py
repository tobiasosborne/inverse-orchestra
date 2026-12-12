"""Portable artifacts. No source recordings, sample banks or reference scores."""

import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

OUT = Path("outputs/resynthesis")


def checkpoint():
    # Keep oscillator phasors in native precision so the replay test is meaningful.
    paths = []
    for i in "12345":
        folder = OUT / i
        paths.extend(
            folder / name
            for name in (
                "performance.npz",
                "loop.json",
                "master.json",
                "concert.json",
                "pursuit.json",
            )
        )
        paths.extend(folder.rglob("*.npy"))
    return paths


def source():
    paths = [
        Path(p)
        for p in (
            "docs/research/inverse.md",
            "docs/research/simulation.md",
            "README.md",
            "LICENSE",
            "pyproject.toml",
            "requirements.txt",
            "weights/sections.npz",
            "runs/inverse/instruments.npz",
        )
    ]
    for directory in ("inverse", "experiments", "orchestra", "scripts", "tests"):
        paths.extend(p for p in Path(directory).iterdir() if p.is_file())
    paths.extend(OUT.rglob("*.json"))
    return paths


def package(name, paths, compression):
    with ZipFile(OUT / name, "w", compression=compression) as handle:
        for path in sorted(set(paths)):
            handle.write(path, Path("Inverse-studio") / path)
    with ZipFile(OUT / name) as handle:
        assert handle.testzip() is None
        print(name, len(handle.namelist()), (OUT / name).stat().st_size, flush=True)


if __name__ == "__main__":
    if "controls" in sys.argv:
        package("Performance-controls.zip", checkpoint(), ZIP_STORED)
    if "code" in sys.argv:
        package("Inverse-studio.zip", source(), ZIP_DEFLATED)
    if "album" in sys.argv:
        package(
            "Mahler-II-FLAC.zip",
            [OUT / "album.m3u8", *OUT.glob("*/reconstruction.flac")],
            ZIP_STORED,
        )
