"""Make a local, two-recording listening page from a verified comparison."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.provenance import file_sha256, verify_run
from symphony.score import Score
from symphony.study_library.catalog import (
    DESK_PATH,
    FESTIVAL_DESK,
    MOVEMENT_KEYS,
    ReleaseFiles,
    desk_movements,
)
from symphony.study_library.comparison import edition, render

from .count_disputes import study

FIRST = Path("outputs/count-disputes/first")
SEAL = "96049576882bf068d13f341be9785c9e941d82159f69e0a68684fcc40acb3ee1"


def build(directory, seal, out):
    root = Path.cwd()
    if (
        out.suffix != ".html"
        or out.is_symlink()
        or out.resolve().is_relative_to(directory.resolve())
    ):
        raise ValueError("Choose a separate HTML file outside the sealed predictions")
    if out.exists():
        raise FileExistsError(out)
    outputs = verify_run(root, directory, seal)
    files = ReleaseFiles(root, out.parent)
    desks = [desk_movements(files, desk) for desk in (DESK_PATH, FESTIVAL_DESK)]
    if any(tuple(m["key"] for m in desk) != MOVEMENT_KEYS for desk in desks):
        raise ValueError("Expected five ordered movements in each study desk")
    entries = []
    for n, wav, partner, ledger, other in study():
        path = directory / f"{n}.json"
        if outputs.get(path.resolve().relative_to(root).as_posix()) != file_sha256(path):
            raise ValueError(f"Missing sealed comparison for movement {n}")
        report = json.loads(path.read_bytes())
        takes = [
            edition(files, str(n), i, desks[i][n - 1], str(recording), Score.load(source), report)
            for i, (recording, source) in enumerate(((wav, ledger), (partner, other)))
        ]
        entries.append(
            {
                "key": str(n),
                "title": desks[0][n - 1]["title"],
                "takes": takes,
                **{k: report[k] for k in ("blocks", "stable", "changes", "coverage", "accepted")},
            }
        )
    html = render(entries, seal)
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, mode="w", encoding="utf-8") as f:
        f.write(html)
        f.flush()
        os.link(f.name, out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison", type=Path, default=FIRST)
    p.add_argument("--seal", default=SEAL, help="Independently retained comparison SHA-256")
    p.add_argument("--out", type=Path, default=FIRST.parent / "index.html")
    args = p.parse_args()
    print(build(args.comparison, args.seal, args.out))
