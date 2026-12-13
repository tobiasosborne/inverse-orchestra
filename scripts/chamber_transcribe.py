"""One recording to a chamber study score, playable parts and fresh stereo readback."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.chamber.inventory import VOCABULARY
from experiments.chamber.listening import PASSES, Listening
from experiments.chamber.model import load
from experiments.provenance import file_sha256
from orchestra.parts import PARTS
from symphony.chamber import DIGEST, MODEL, infer, observe
from symphony.engraving import audit_publication, publish
from symphony.expression import infer_expression
from symphony.score import Score

from .duet_data import dump
from .symphony_perform import perform

PLAYERS = {PARTS[i].name.lower().replace(" ", "-"): i for i in VOCABULARY}


def estimate(path, model, digest, players, device):
    listener = Listening()
    classifier = load(model, digest)
    h = file_sha256(path)
    cached = all(listener.views.path(v, h).exists() for v in PASSES)
    inbox = Path("runs/chamber")
    inbox.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=inbox.resolve()) as tmp:
        source = Path(tmp) / ("recording" + path.suffix.lower())
        shutil.copyfile(path, source)
        if file_sha256(source) != h:
            raise ValueError("Source changed during reading")
        if not cached:
            from orchestra.listen import Listener

            subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
            listener.views.observe(source, Listener(device))
        measurements = observe(listener, source, h)
        table = listener.bank.path(listener.bank.key(source))
    roster = sorted(PLAYERS[name] for name in players) if players else None
    score, report = infer(measurements, classifier, roster)
    if file_sha256(path) != h:
        raise ValueError("Source changed during inference")
    report.update(
        audio_sha256=h,
        model_sha256=digest,
        observations_sha256=file_sha256(table),
        source="cached" if cached else "fresh",
        supplied_instruments=roster,
    )
    return score, report


def publish_draft(
    score,
    report,
    dest,
    *,
    title="Chamber study",
    composer="",
    pdf=True,
    playback=True,
    marks=False,
    workers=4,
):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError("Choose a new folder for the study score")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".chamber-", dir=dest.parent) as tmp:
        root = Path(tmp)
        ledger = root / "ledger.json"
        score.save(ledger)
        recorded = Score.load(ledger)
        if score != recorded:
            raise ValueError("Score serialization changed the transcription")
        plan = infer_expression(score) if marks else None
        edition_dir = root / "edition"
        publish(
            recorded,
            edition_dir,
            title=title,
            composer=composer,
            subtitle="Automatic study draft",
            workers=workers,
            part_musicxml=True,
            score_paper="a4",
            condense=False,
            pdf=pdf,
            expression=plan,
        )
        digest = file_sha256(edition_dir / "audit.json")
        audit = audit_publication(recorded, edition_dir, expected_audit_sha256=digest)
        if audit["score_sha256"] != file_sha256(ledger):
            raise ValueError("The edition and ledger have different sources")
        card = {
            "analysis": report,
            "ledger_sha256": audit["score_sha256"],
            "publication_sha256": digest,
            "written_attacks": len(score.notes),
            "measures": len(score.bars),
            "parts": {c.code: c.label for c in score.chairs},
        }
        if playback:
            card["playback"] = perform(ledger, root / "readback", workers=workers, preset="chamber")
        dump(root / "report.json", card)
        root.rename(dest)
    return card


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("--out", type=Path, required=True, help="Fresh directory for all outputs")
    p.add_argument(
        "--player",
        choices=sorted(PLAYERS),
        action="append",
        help="Repeat once per player, including duplicate instruments. Omit for audio alone.",
    )
    p.add_argument("--title", default="Chamber study", help="Added after transcription")
    p.add_argument("--composer", default="")
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--digest", default=DIGEST, help="SHA-256 of your locally fitted reader")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument(
        "--no-pdf", action="store_true", help="Keep editable scores and MIDI without LilyPond"
    )
    p.add_argument("--no-playback", action="store_true", help="Skip rendering the stereo WAV")
    p.add_argument(
        "--expression", action="store_true", help="Include editorial dynamics and hairpins"
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if args.out.exists():
        raise FileExistsError(f"Destination exists: {args.out}")
    score, report = estimate(args.audio, args.model, args.digest, args.player, args.device)
    card = publish_draft(
        score,
        report,
        args.out,
        title=args.title,
        composer=args.composer,
        pdf=not args.no_pdf,
        playback=not args.no_playback,
        marks=args.expression,
        workers=args.workers,
    )
    print(
        json.dumps({k: v for k, v in card.items() if k not in ("analysis", "playback")}, indent=2)
    )
    print("Review the meter alternatives and unplaced attacks in", args.out / "report.json")


if __name__ == "__main__":
    main()
