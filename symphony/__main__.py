"""Turn a local recording into a sealed score and an offline study desk."""

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

from .workbench.checks import prediction_checks, publication_checks, validate
from .workbench.project import (
    create_prediction,
    first_prediction,
    publish_study,
    require_fresh,
    save_credits,
)
from .workbench.revisions import PITCH_NAMES, RHYTHMS, UNITS, Revision


def _sha256(text):
    if not re.fullmatch(r"[a-fA-F0-9]{64}", text):
        raise argparse.ArgumentTypeError("Expected a 64-digit SHA-256")
    return text.lower()


def _profile(parser):
    parser.add_argument("--profile", choices=("orchestra", "chamber"), default="orchestra")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", type=Path, help="Local chamber model, with --model-sha256")
    parser.add_argument(
        "--model-sha256", type=_sha256, help="Trusted digest of the supplied chamber model"
    )


def _presentation(parser):
    parser.add_argument("--title", help="Display title added while publishing")
    parser.add_argument("--composer", help="Composer credit added while publishing")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    parser.add_argument("--export-only", action="store_true", help="Create MusicXML and MIDI only")


def _parser():
    parser = argparse.ArgumentParser(prog="python -m symphony", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check the local environment and fitted assets")
    _profile(doctor)
    doctor.add_argument(
        "--export-only", action="store_true", help="Check only for the reader, MusicXML and MIDI"
    )
    transcribe = commands.add_parser(
        "transcribe", help="Read one anonymous recording, then publish the draft"
    )
    transcribe.add_argument("audio", type=Path, help="Local audio recording")
    transcribe.add_argument("--out", type=Path, required=True, help="Fresh project directory")
    _profile(transcribe)
    transcribe.add_argument(
        "--player", action="append", default=[], help="Chamber instrument, repeated once per player"
    )
    _presentation(transcribe)
    presentation = commands.add_parser(
        "publish", help="Publish a sealed prediction without rerunning inference"
    )
    presentation.add_argument("project", type=Path)
    presentation.add_argument("--out", type=Path, help="Fresh presentation directory")
    presentation.add_argument(
        "--expect-ledger", type=_sha256, help="Independently retained first ledger digest"
    )
    _presentation(presentation)
    revision = commands.add_parser("revise", help="Publish another notation from a frozen hearing")
    revision.add_argument("project", type=Path)
    revision.add_argument(
        "--out", type=Path, required=True, help="Fresh alternative study directory"
    )
    revision.add_argument("--expect-ledger", type=_sha256, help="First ledger digest")
    revision.add_argument(
        "--unit", choices=UNITS, default="original", help="Rescale or regroup musical time"
    )
    revision.add_argument(
        "--rhythm", choices=RHYTHMS, default="original", help="Edit local rhythms"
    )
    revision.add_argument(
        "--spelling",
        choices=PITCH_NAMES,
        default="original",
        help="Fit key signatures or pitch spellings",
    )
    _presentation(revision)
    return parser


def _model(args):
    if (args.model is None) != (args.model_sha256 is None):
        raise ValueError("Supply both --model and --model-sha256 for a custom chamber reader")
    if args.model is not None and args.profile != "chamber":
        raise ValueError("--model is a chamber-profile option")
    return args.model.resolve() if args.model is not None else None


def _doctor(args):
    model = _model(args)
    report = [
        *prediction_checks(args.profile, args.device, model, verify=True),
        *publication_checks(args.export_only),
    ]
    print(f"{args.profile.capitalize()} profile on {args.device.upper()}")
    for item in report:
        if item.missing:
            print(f"  Missing {item.label}: {', '.join(item.missing)}")
            print(f"    {item.help}")
        else:
            print(f"  Ready   {item.label}")
    if any(item.missing for item in report):
        print("See docs/workbench.md for local setup.")
        return 1
    print("Ready for a local study.")
    return 0


def _issue(args, project, destination, expected):
    variant = Revision(args.unit, args.rhythm, args.spelling) if args.command == "revise" else None
    try:
        validate(publication_checks(args.export_only))
        result = publish_study(
            project,
            destination,
            title=args.title,
            composer=args.composer,
            workers=args.workers,
            export_only=args.export_only,
            expected=expected,
            revision=variant,
        )
    except Exception as err:
        command = ["python", "-m", "symphony", "publish", str(project), "--expect-ledger", expected]
        if variant:
            command[3] = "revise"
            command.extend(
                ("--unit", args.unit, "--rhythm", args.rhythm, "--spelling", args.spelling)
            )
        if args.export_only:
            command.append("--export-only")
        default = project / ("exports" if args.export_only else "study")
        if variant or Path(destination) != default:
            command.extend(("--out", str(destination)))
        for flag, value in (
            ("--title", args.title),
            ("--composer", args.composer),
            ("--workers", str(args.workers)),
        ):
            if value is not None:
                command.extend((flag, value))
        raise RuntimeError(
            f"Presentation failed: {err}\nFirst prediction remains sealed. Retry with {shlex.join(command)}"
        ) from err
    if variant:
        print(f"Alternative with {result['changed_events']} event edits")
        print(f"Changes   {destination / 'changes.json'}")
    print(f"MusicXML  {destination / 'edition' / 'concert.musicxml'}")
    print(f"MIDI      {destination / 'edition' / 'score.mid'}")
    if not args.export_only:
        print(f"Conductor {destination / 'edition' / 'conductor.pdf'}")
        print(f"Readback  {destination / 'readback' / 'mix.wav'}")
        print(f"Desk      {destination / 'desk' / 'index.html'}")
    return 0


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            return _doctor(args)
        if args.command == "transcribe":
            project = args.out.absolute()
            require_fresh(project)
            if args.player and args.profile != "chamber":
                raise ValueError("--player is a chamber-profile option")
            model = _model(args)
            validate(prediction_checks(args.profile, args.device, model))
            print(f"Reading the {args.profile} profile on {args.device.upper()}.", flush=True)
            prediction = create_prediction(
                args.audio,
                project,
                profile=args.profile,
                device=args.device,
                workers=args.workers,
                players=args.player,
                model=model,
                model_digest=args.model_sha256,
            )
            print(f"First prediction {prediction.ledger}", flush=True)
            print(f"SHA-256 {prediction.digest}", flush=True)
            save_credits(project, args.title, args.composer or "")
            return _issue(
                args,
                project,
                project / ("exports" if args.export_only else "study"),
                prediction.digest,
            )
        project = args.project.resolve()
        prediction = first_prediction(project, expected=args.expect_ledger)
        if args.expect_ledger is None:
            print(
                "Checked project-local hashes only. For independent verification, supply --expect-ledger.",
                file=sys.stderr,
            )
        destination = (
            args.out.absolute()
            if args.out
            else project / ("exports" if args.export_only else "study")
        )
        return _issue(args, project, destination, prediction.digest)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except ImportError as err:
        parser.exit(1, f"{err}\nRun python -m symphony doctor to check the local environment.\n")
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as err:
        parser.exit(1, str(err) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
