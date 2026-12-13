"""Transcribe a local orchestral movement and separately publish any sealed reading."""

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.provenance.history import verify_history
from experiments.sections.views import VIEWS, Views
from symphony.engraving import audit_publication, publish
from symphony.expression import infer_expression
from symphony.movement import PRIMARY, READINGS
from symphony.score import Score
from symphony.transcribe import edition

from .movement_read import analyze, dump, sources, write_audit
from .symphony_perform import perform


def transcribe(audio, out, *, device="cuda", workers=4, all_readings=False):
    """The input audio and all model files must live inside the local research tree."""
    cache = Views()
    key = file_sha256(audio)
    choices = tuple(READINGS) if all_readings else (PRIMARY,)
    root = out / "predictions"
    paths = [cache.path(view, key) for view in VIEWS]
    manifest = begin_run(
        Path.cwd(),
        out,
        inputs=[audio, *sources(), Path(__file__), *(f for f in paths if f.is_file())],
        outputs=[
            out / "evidence.json.gz",
            out / "unit-priors.json",
            *(root / name / "attempt.json" for name in choices),
        ],
        output_dirs=[root],
        settings={
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "audio": key,
            "workers": workers,
            "device": device,
            "cached_views": sum(f.is_file() for f in paths),
            "readings": {k: asdict(READINGS[k]) for k in choices},
            "primary": PRIMARY,
        },
    )
    print("Freeze", manifest.freeze_digest, flush=True)
    reader = analyze(audio, cache, device=device, workers=workers)
    write_audit(reader.evidence.audit, out / "evidence.json.gz")
    dump(out / "unit-priors.json", reader.conventions())
    for name in choices:
        folder = root / name
        folder.mkdir(parents=True)
        try:
            draft = reader.draft(name)
            dump(folder / "analysis.json", draft.report)
            written = edition(draft.score, folder)
            print(name, written["proposed"], written["written"], written["bars"], flush=True)
        except Exception as exc:  # noqa: BLE001 - keep failed hypotheses in this study
            written = {"failure": repr(exc)}
            print(name, written["failure"], flush=True)
        dump(folder / "attempt.json", written | {"method": name, "audio": key})
    seal = manifest.seal()
    verify_run(Path.cwd(), out, seal)
    print("Movement seal", seal, flush=True)
    return seal


def load_reading(folder, seal, method):
    verify_history(Path.cwd(), folder, seal)
    settings = json.loads((folder / "freeze.json").read_text())["settings"]
    if method not in settings["readings"]:
        raise ValueError("No such reading in this study")
    directory = folder / "predictions" / method
    card = json.loads((directory / "attempt.json").read_text())
    path = directory / "ledger.json"
    if (
        card.get("failure")
        or card["audio"] != settings["audio"]
        or card["method"] != method
        or file_sha256(path) != card["digests"]["ledger.json"]
    ):
        raise ValueError("No successful sealed reading")
    return path, settings


def build(
    path,
    out,
    *,
    title="Orchestral study",
    subtitle="Automatic study draft",
    composer="",
    marks=False,
    workers=4,
    pdf=True,
    playback=True,
):
    """Only the saved score enters this presentation stage."""
    if out.exists():
        raise FileExistsError(out)
    score = Score.load(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".movement-", dir=out.parent) as tmp:
        stage = Path(tmp)
        edition_dir = stage / "edition"
        plan = infer_expression(score) if marks else None
        publish(
            score,
            edition_dir,
            title=title,
            subtitle=subtitle,
            composer=composer,
            part_musicxml=True,
            workers=workers,
            timeout=1200,
            pdf=pdf,
            expression=plan,
        )
        digest = file_sha256(edition_dir / "audit.json")
        receipt = audit_publication(score, edition_dir, expected_audit_sha256=digest)
        ledger = file_sha256(path)
        if receipt["score_sha256"] != ledger:
            raise ValueError("Source ledger changed")
        score.save(stage / "ledger.json")
        report = {
            "ledger": ledger,
            "edition": digest,
            "written_attacks": len(score.notes),
            "bars": len(score.bars),
            "parts": len(score.chairs),
            "warnings": {
                k: r["warnings"] for k, r in receipt["audits"].items() if r.get("warnings")
            },
        }
        if playback:
            report["readback"] = perform(stage / "ledger.json", stage / "readback", workers=workers)
        dump(stage / "report.json", report)
        stage.rename(out)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="step", required=True)
    predict = cmd.add_parser("read")
    predict.add_argument("audio", type=Path)
    predict.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    predict.add_argument("--all-readings", action="store_true")
    presentation = cmd.add_parser("publish")
    presentation.add_argument("run", type=Path)
    presentation.add_argument("seal")
    presentation.add_argument("--reading", choices=tuple(READINGS), default=PRIMARY)
    presentation.add_argument("--title", default="Orchestral study")
    presentation.add_argument("--subtitle", default="Automatic study draft")
    presentation.add_argument("--composer", default="")
    presentation.add_argument("--expression", action="store_true")
    presentation.add_argument("--no-pdf", action="store_true")
    presentation.add_argument("--no-playback", action="store_true")
    for mode in (predict, presentation):
        mode.add_argument("--out", type=Path, required=True)
        mode.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    a = p.parse_args()
    if a.step == "read":
        transcribe(a.audio, a.out, device=a.device, workers=a.workers, all_readings=a.all_readings)
    else:
        path, _ = load_reading(a.run, a.seal, a.reading)
        data = build(
            path,
            a.out,
            title=a.title,
            subtitle=a.subtitle,
            composer=a.composer,
            marks=a.expression,
            workers=a.workers,
            pdf=not a.no_pdf,
            playback=not a.no_playback,
        )
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
