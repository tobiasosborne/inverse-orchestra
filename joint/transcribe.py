"""Audio-only score search, inference audit and engraving for a recording."""

import argparse
from pathlib import Path

from .engine import process
from .observations import TMP, cache
from .publish import engrave
from .score import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--title")
    parser.add_argument(
        "--features", type=Path, help="Optional matching cache from orchestra.listen"
    )
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--passes", type=int, default=1)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("Need at least one waveform pass")
    from orchestra.listen import Listener, sha

    f = args.features or (TMP / "acoustic" / (sha(args.audio) + ".npz"))
    build()
    if not f.exists():
        if args.features:
            parser.error("Acoustic cache not found")
        Listener().extract(args.audio, f)
    cache(args.audio, f)
    process((args.audio, f, args.output, True, 2, args.passes))
    engrave(
        args.output,
        args.title or args.audio.stem,
        "Joint score and performance inference",
        "Experimental draft in concert pitch",
        args.workers,
    )


if __name__ == "__main__":
    main()
