"""Build the released Mahler Andante editions' local paired listening desk."""

import argparse
from pathlib import Path

from symphony.duo_desk import build_andante
from symphony.duo_desk.build import DESTINATION


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DESTINATION, help="New or empty destination")
    args = parser.parse_args(argv)
    try:
        print(build_andante(args.out))
    except (ValueError, OSError, RuntimeError) as err:
        parser.exit(1, str(err) + "\n")


if __name__ == "__main__":
    main()
