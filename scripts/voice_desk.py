"""Build an offline mixer for the two released wordless Urlicht studies."""

import argparse
from pathlib import Path

from symphony.voice_desk import build_urlicht
from symphony.voice_desk.build import DESTINATION


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DESTINATION, help="New or empty destination")
    args = parser.parse_args(argv)
    try:
        print(build_urlicht(args.out))
    except (ValueError, OSError, RuntimeError) as err:
        parser.exit(1, str(err) + "\n")


if __name__ == "__main__":
    main()
