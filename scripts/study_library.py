"""Refresh the Inverse Orchestra listening library from local releases."""

import argparse
from pathlib import Path

from symphony.study_library import build_library


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Override the library HTML destination")
    args = parser.parse_args(argv)
    try:
        index = build_library(destination=args.out)
    except (OSError, ValueError, RuntimeError, KeyError) as err:
        parser.exit(1, f"Study library: {err}\n")
    print(index)


if __name__ == "__main__":
    main()
