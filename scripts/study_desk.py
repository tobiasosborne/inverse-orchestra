"""Build a local, server-free conductor study desk from draft scores and readbacks."""

import argparse
import json
import subprocess
from pathlib import Path

from symphony.study import MovementInput, build_desk


def _receipt(path):
    if path is not None and path.name == "mix.wav":
        folder = path.parent
        if (folder / "report.json").is_file() and (folder / "manifest.json").is_file():
            return folder
    return None


def _series(args):
    from scripts.symphony_editions import TITLES, ledgers

    scores = ledgers(args.panel)
    book = args.review / "edition.json"
    receipts = (
        json.loads(book.read_bytes())["movements"] if book.is_file() else [{} for _ in scores]
    )
    result = []
    for i, (score, full_title, receipt) in enumerate(zip(scores, TITLES, receipts, strict=True), 1):
        symbol, title = full_title.split(". ", 1)
        edition = args.review / str(i)
        readback = args.readback / str(i)
        hearing = args.hearing_root / str(i) / "mix.wav" if args.hearing_root else None
        result.append(
            MovementInput(
                str(i),
                score,
                edition / "conductor.pdf",
                readback / "mix.wav",
                title=title,
                symbol=symbol,
                edition_audit=edition / "audit.json",
                edition_audit_sha256=receipt.get("manifest"),
                readback_receipt=readback,
                hearing=hearing,
                hearing_receipt=_receipt(hearing),
            )
        )
    return result


def _single(args):
    audit = args.edition_audit
    if audit is None and (args.pdf.parent / "audit.json").is_file():
        audit = args.pdf.parent / "audit.json"
    readback = None if args.readback_origin is not None else _receipt(args.wav)
    hearing = None if args.hearing_origin is not None else _receipt(args.hearing)
    if args.hearing is None and args.hearing_origin is not None:
        raise ValueError("--hearing-origin needs a --hearing WAV")
    return [
        MovementInput(
            "study",
            args.score,
            args.pdf,
            args.wav,
            title=args.title,
            edition_audit=audit,
            edition_audit_sha256=args.edition_audit_sha256,
            readback_receipt=readback,
            readback_origin=args.readback_origin,
            hearing=args.hearing,
            hearing_receipt=hearing,
            hearing_origin=args.hearing_origin,
            original=args.original,
        )
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    series = mode.add_parser("series", help="Build the five-movement review desk")
    series.add_argument("--out", type=Path, default=Path("outputs/study-desk"))
    series.add_argument("--review", type=Path, default=Path("outputs/symphony/review"))
    series.add_argument("--readback", type=Path, default=Path("outputs/symphony/readback"))
    series.add_argument("--panel", type=Path, default=Path("benchmarks/symphony-editions.json"))
    series.add_argument(
        "--hearing-root",
        type=Path,
        help="Optional directory containing 1/mix.wav through 5/mix.wav",
    )
    single = mode.add_parser(
        "single", help="Build a desk for an anonymous score and its local files"
    )
    single.add_argument("score", type=Path)
    single.add_argument("pdf", type=Path)
    single.add_argument("wav", type=Path)
    single.add_argument("--out", type=Path, default=Path("outputs/study-desk/single"))
    single.add_argument("--title", default="", help="Display title for the movement")
    single.add_argument(
        "--edition-audit", type=Path, help="Verified edition audit.json, if supplied separately"
    )
    single.add_argument(
        "--edition-audit-sha256", help="Expected SHA-256 of the supplied edition audit"
    )
    single.add_argument(
        "--readback-origin", type=float, help="Draft-clock seconds represented by WAV time zero"
    )
    single.add_argument("--hearing", type=Path, help="Optional hearing-mode WAV")
    single.add_argument(
        "--hearing-origin",
        type=float,
        help="Draft-clock seconds represented by the hearing WAV time zero",
    )
    single.add_argument(
        "--original",
        type=Path,
        help="Optional link to a local recording you are authorized to hear",
    )
    for command in (series, single):
        command.add_argument("--work", help="Override the work title on the index")
        command.add_argument("--workers", type=int, default=4, choices=range(1, 5))
        command.add_argument(
            "--page-size", type=int, default=2400, help="Maximum raster page dimension in pixels"
        )
    args = parser.parse_args(argv)
    try:
        inputs = _series(args) if args.mode == "series" else _single(args)
        index = build_desk(
            inputs, args.out, title=args.work, workers=args.workers, scale=args.page_size
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, str(exc) + "\n")
    print(index)


if __name__ == "__main__":
    main()
