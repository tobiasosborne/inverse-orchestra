"""Publish or re-audit a saved symphonic transcription."""

import argparse
import json
import re
from pathlib import Path

from symphony.engraving import Transposition, audit_publication, publish
from symphony.score import Chair, Score


def _instrument(value):
    match = re.fullmatch(r"S(\d+)D(\d+)=(-?\d+),(-?\d+),(-?\d+)(?:,(.*))?", value)
    if match is None:
        raise argparse.ArgumentTypeError("Use CHAIR=DIATONIC,CHROMATIC,OCTAVES[,LABEL]")
    section, desk, dia, chrom, octave, label = match.groups()
    try:
        return Chair(int(section), int(desk)), Transposition(
            label or "", int(dia), int(chrom), int(octave)
        )
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    build = action.add_parser(
        "publish", help="Export the edition and independently audit its files"
    )
    audit = action.add_parser("audit", help="Re-open an edition and verify its contents and hashes")
    for subcommand in (build, audit):
        subcommand.add_argument("score", type=Path, help="Frozen symphony.score.Score JSON")
        subcommand.add_argument("directory", type=Path, help="Edition directory")
    build.add_argument("--title", default="Untitled")
    build.add_argument("--subtitle", default="")
    build.add_argument("--composer", default="")
    build.add_argument("--workers", type=int, default=2, choices=range(1, 7))
    build.add_argument(
        "--timeout", type=float, default=600, help="Seconds allowed per LilyPond file"
    )
    build.add_argument(
        "--rehearsal-interval", type=int, default=16, help="Bars between marks, 0 to omit"
    )
    build.add_argument("--no-pdf", action="store_true", help="Publish MusicXML and MIDI only")
    build.add_argument(
        "--no-sources", action="store_true", help="Omit generated LilyPond sources and logs"
    )
    build.add_argument(
        "--no-condense", action="store_true", help="Show every chair in every score system"
    )
    build.add_argument(
        "--part-musicxml", action="store_true", help="Also write editable individual parts"
    )
    build.add_argument(
        "--transpose",
        action="append",
        type=_instrument,
        default=[],
        metavar="CHAIR=DIATONIC,CHROMATIC,OCTAVES[,LABEL]",
        help="Override the written-to-sounding interval for one player",
    )
    args = parser.parse_args(argv)
    try:
        score = Score.load(args.score)
        if args.action == "audit":
            report = audit_publication(score, args.directory)
        else:
            overrides = dict(args.transpose)
            if len(overrides) != len(args.transpose):
                raise ValueError("Each chair can have one transposition override")
            report = publish(
                score,
                args.directory,
                title=args.title,
                subtitle=args.subtitle,
                composer=args.composer,
                workers=args.workers,
                timeout=args.timeout,
                rehearsal_interval=args.rehearsal_interval,
                part_musicxml=args.part_musicxml,
                pdf=not args.no_pdf,
                keep_sources=not args.no_sources,
                condense=not args.no_condense,
                transpositions=overrides,
            )
    except (ValueError, OSError, RuntimeError) as err:
        parser.exit(1, f"{err}\n")
    print(
        json.dumps(
            {
                "directory": str(args.directory),
                "score_sha256": report["score_sha256"],
                "written_attacks": report["written_attacks"],
                "measures": report["measures"],
                "files": len(report["files_sha256"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
