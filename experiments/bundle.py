"""Pack only the code, small adaptation weights, diagnostics and study outputs."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    dst = Path("outputs/Orchestral-ML-study.zip")
    include = [
        Path(p)
        for p in (
            "docs/research/simulation.md",
            "README.md",
            "requirements.txt",
            "LICENSE",
            "pyproject.toml",
            "weights/sections.npz",
        )
    ]
    for folder in ("orchestra", "scripts", "experiments", "tests"):
        include.extend(p for p in Path(folder).glob("*") if p.is_file())
    include.extend(
        p
        for p in Path("outputs").rglob("*")
        if p.is_file()
        and p.suffix in (".pdf", ".musicxml", ".mid", ".csv", ".json", ".html", ".ly")
        and (p.parent.name != "lilypond" or p.suffix == ".ly")
    )
    with ZipFile(dst, "w", compression=ZIP_DEFLATED) as z:
        for path in sorted(include):
            z.write(path, Path("Orchestral-ML") / path)
    with ZipFile(dst) as z:
        assert z.testzip() is None
        print(len(z.namelist()), "files", dst.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
