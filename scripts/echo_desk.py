"""Build the released Haydn movement's offline repeat comparison desk."""

import argparse
import subprocess
from pathlib import Path

from symphony.echo_desk import build_haydn
from symphony.echo_desk.build import DESTINATION


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DESTINATION, help="New or empty destination")
    args = parser.parse_args(argv)
    try:
        index = build_haydn(args.out)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as err:
        parser.exit(1, str(err) + "\n")
    print(index)


if __name__ == "__main__":
    main()
