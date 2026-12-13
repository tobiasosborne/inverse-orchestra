"""Build the private Amsterdam Andante triplet listening example."""

import argparse
from pathlib import Path

from symphony.andante_example.build import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Override the local comparison HTML path")
    args = parser.parse_args()
    try:
        print(build(destination=args.out))
    except (OSError, ValueError, RuntimeError, KeyError) as err:
        parser.exit(1, f"Andante example: {err}\n")


if __name__ == "__main__":
    main()
