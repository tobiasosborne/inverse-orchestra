"""Audit a frozen study, optionally locating earlier Python sources in Git."""

import argparse
from pathlib import Path

from experiments.provenance import verify_run
from experiments.provenance.history import verify_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("seal", help="Independently retained SHA-256 of seal.json")
    parser.add_argument(
        "--archived",
        action="store_true",
        help="Check old Python sources by their recorded Git revision",
    )
    parser.add_argument(
        "--revision", help="Full original Git hash for an archive missing its revision"
    )
    a = parser.parse_args()
    if a.archived or a.revision:
        files = verify_history(Path.cwd(), a.directory, a.seal, revision=a.revision)
    else:
        files = verify_run(Path.cwd(), a.directory, a.seal)
    print("Verified", a.directory, len(files), "outputs", a.seal)


if __name__ == "__main__":
    main()
