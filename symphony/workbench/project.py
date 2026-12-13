"""Keep a first prediction intact while publishing reversible presentations."""

import json
import os
import shutil
import subprocess
from contextlib import chdir
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from . import serialized
from .checks import ROOT

FORMAT = "inverse-orchestra/workbench-prediction-1"
PUBLICATION_FORMAT = "inverse-orchestra/workbench-study-1"


@dataclass(frozen=True)
class Prediction:
    ledger: Path
    digest: str
    profile: str


def _write(path, payload):
    from experiments.provenance import _atomic_file

    text = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
        default=lambda v: v.item(),
    )
    with _atomic_file(path) as output:
        output.write((text + "\n").encode())


def _load(path):
    return json.loads(path.read_bytes())


def _source_state(root):
    """Distinguish a known checkout from an edited tree without recording local names."""
    git = shutil.which("git")
    unknown = {"revision": None, "source_dirty": None}
    if git is None:
        return unknown

    def output(*args):
        return subprocess.run([git, *args], cwd=root, capture_output=True, check=False)

    top = output("rev-parse", "--show-toplevel")
    if top.returncode or Path(os.fsdecode(top.stdout.strip())).resolve() != Path(root).resolve():
        return unknown
    head = output("rev-parse", "HEAD")
    if head.returncode:
        return unknown
    changed = output(
        "status",
        "--porcelain=v1",
        "--untracked-files=normal",
        "--",
        "symphony",
        "experiments",
        "orchestra",
        "scripts",
        "joint",
        "strings",
        "edition",
        "inverse",
        "requirements.txt",
        "requirements-test.txt",
        "pyproject.toml",
        "Makefile",
    )
    return {
        "revision": head.stdout.decode("ascii").strip(),
        "source_dirty": None if changed.returncode else bool(changed.stdout),
    }


def require_fresh(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Choose a fresh output directory: {path}")


@serialized
def create_prediction(
    source,
    project,
    *,
    profile,
    device,
    workers,
    players=(),
    model=None,
    model_digest=None,
    root=ROOT,
):
    """Run one reader and seal the ledger independently of presentation."""
    from experiments.provenance import file_sha256
    from symphony.score import Score

    from .reading import read_recording

    source, project = Path(source).resolve(strict=True), Path(project).absolute()
    if not source.is_file():
        raise ValueError(f"Expected a local recording file: {source}")
    require_fresh(project)
    project.mkdir(parents=True)
    destination = project / "prediction"
    version = _source_state(root)
    try:
        with TemporaryDirectory(prefix=".prediction-", dir=project) as name:
            stage = Path(name)
            score, report, evidence = read_recording(
                source,
                root=root,
                profile=profile,
                device=device,
                workers=workers,
                players=players,
                model=model,
                model_digest=model_digest,
            )
            ledger = stage / "ledger.json"
            score.save(ledger)
            digest = file_sha256(ledger)
            if Score.load(ledger) != score:
                raise ValueError("The first prediction did not round-trip")
            _write(stage / "analysis.json", report)
            _write(
                stage / "receipt.json",
                {
                    "format": FORMAT,
                    "profile": profile,
                    **version,
                    "inference": evidence,
                    "ledger_sha256": digest,
                    "analysis_sha256": file_sha256(stage / "analysis.json"),
                    "measures": len(score.bars),
                    "written_attacks": len(score.notes),
                    "parts": len(score.chairs),
                },
            )
            require_fresh(destination)
            stage.rename(destination)
    except (Exception, KeyboardInterrupt) as err:
        _write(
            project / "failure.json",
            {"phase": "prediction", "error": str(err) or type(err).__name__},
        )
        raise
    return first_prediction(project, expected=digest)


def first_prediction(project, *, expected=None):
    """Check the sealed source before opening it for a new presentation."""
    from experiments.provenance import file_sha256
    from symphony.score import Score

    root = Path(project).resolve() / "prediction"
    names = {"ledger.json", "receipt.json", "analysis.json"}
    if not root.is_dir():
        raise ValueError(f"No sealed first prediction in {root.parent}")
    if (
        root.is_symlink()
        or {p.name for p in root.iterdir()} != names
        or any(not p.is_file() or p.is_symlink() for p in root.iterdir())
    ):
        raise ValueError("Unexpected files in the first prediction directory")
    receipt = _load(root / "receipt.json")
    if receipt.get("format") != FORMAT or receipt.get("profile") not in ("orchestra", "chamber"):
        raise ValueError("Unknown first prediction receipt")
    ledger = root / "ledger.json"
    digest = file_sha256(ledger)
    if (
        digest != receipt.get("ledger_sha256")
        or (expected is not None and digest != expected)
        or file_sha256(root / "analysis.json") != receipt.get("analysis_sha256")
    ):
        raise ValueError("First prediction fingerprint changed")
    score = Score.load(ledger)
    if (len(score.bars), len(score.notes), len(score.chairs)) != (
        receipt.get("measures"),
        receipt.get("written_attacks"),
        receipt.get("parts"),
    ):
        raise ValueError("First prediction receipt disagrees with the ledger")
    return Prediction(ledger, digest, receipt["profile"])


def save_credits(project, title, composer):
    """Record display defaults outside the immutable prediction."""
    _write(Path(project) / "presentation.json", {"title": title, "composer": composer})


@serialized
def publish_study(
    project,
    out,
    *,
    title=None,
    composer=None,
    workers=2,
    export_only=False,
    expected=None,
    revision=None,
    root=ROOT,
):
    """Typeset and render one sealed prediction into a fresh output directory."""
    from experiments.provenance import file_sha256
    from symphony.engraving import audit_publication, publish
    from symphony.score import Score

    project = Path(project).resolve()
    prediction = first_prediction(project, expected=expected)
    ledger = prediction.ledger
    destination = Path(out).absolute()
    require_fresh(destination)
    if destination.resolve().is_relative_to(ledger.parent):
        raise ValueError("Place presentations outside the sealed prediction directory")
    score = Score.load(ledger)
    defaults = (
        _load(project / "presentation.json") if (project / "presentation.json").is_file() else {}
    )
    title = (
        title
        if title is not None
        else (
            defaults.get("title")
            or ("Chamber study" if prediction.profile == "chamber" else "Orchestral study")
        )
    )
    composer = composer if composer is not None else defaults.get("composer", "")
    chamber = prediction.profile == "chamber"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".study-", dir=destination.parent) as name:
        stage = Path(name)
        edition = stage / "edition"
        digest = prediction.digest
        if revision is not None:
            from .revisions import revise

            score, changes = revise(score, revision, root=root)
            ledger = stage / "candidate.json"
            score.save(ledger)
            if Score.load(ledger) != score:
                raise ValueError("Alternative score did not round-trip")
            digest = file_sha256(ledger)
            changes.update(source=prediction.digest, candidate=digest, **_source_state(root))
            _write(stage / "changes.json", changes)
        with chdir(root):
            publish(
                score,
                edition,
                title=title,
                composer=composer,
                subtitle="Automatic study draft" if revision is None else "Editorial alternative",
                pdf=not export_only,
                part_musicxml=True,
                score_paper="a4" if chamber else "a3",
                condense=not chamber,
                workers=workers,
                timeout=1200,
            )
            edition_digest = file_sha256(edition / "audit.json")
            report = audit_publication(score, edition, expected_audit_sha256=edition_digest)
            if report["score_sha256"] != digest:
                raise ValueError("The edition does not match its ledger")
            publication = {
                "format": PUBLICATION_FORMAT,
                "profile": prediction.profile,
                "ledger_sha256": digest,
                "edition_audit_sha256": edition_digest,
                "export_only": export_only,
            }
            if revision is not None:
                publication.update(
                    source_ledger_sha256=prediction.digest,
                    changes_sha256=file_sha256(stage / "changes.json"),
                    status="editorial alternative",
                    changed_events=changes["changed_events"],
                )
            if not export_only:
                from scripts.symphony_perform import perform
                from symphony.study import MovementInput, build_desk

                readback = stage / "readback"
                rendered = perform(
                    ledger, readback, workers=workers, preset="chamber" if chamber else "orchestra"
                )
                desk = build_desk(
                    [
                        MovementInput(
                            "study",
                            ledger,
                            edition / "conductor.pdf",
                            readback / "mix.wav",
                            title=title,
                            edition_audit=edition / "audit.json",
                            edition_audit_sha256=edition_digest,
                            readback_receipt=readback,
                        )
                    ],
                    stage / "desk",
                    workers=min(workers, 4),
                )
                publication.update(readback=rendered, desk=desk.relative_to(stage).as_posix())
        first_prediction(project, expected=prediction.digest)
        _write(stage / "report.json", publication)
        require_fresh(destination)
        stage.rename(destination)
    return publication
