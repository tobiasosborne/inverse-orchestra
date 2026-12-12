"""Portable research package with the local adaptation weights and outputs."""

import zipfile
from pathlib import Path


def main():
    dst = Path("outputs/Mahler-2-research.zip")
    include = [
        Path(p)
        for p in (
            "LICENSE",
            "README.md",
            "docs/research/mahler.md",
            "pyproject.toml",
            "requirements.txt",
            "weights/sections.npz",
        )
    ]
    for folder in ("orchestra", "scripts", "tests"):
        include.extend(p for p in Path(folder).glob("*") if p.is_file())
    include.extend(
        p
        for p in Path("outputs").rglob("*")
        if p.is_file()
        and p.suffix not in (".log", ".zip")
        and (p.parent.name != "lilypond" or p.suffix == ".ly")
    )
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(include):
            z.write(path, Path("Mahler-2") / path)
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None
        print(len(z.namelist()), "files,", dst.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
