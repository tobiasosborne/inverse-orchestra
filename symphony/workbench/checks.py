"""Small preflight checks that work before the research environment is installed."""

import importlib.metadata
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHAMBER_MODEL = Path("runs/chamber/fit/reader.npz")
BANK = Path("runs/library/bank.npz")
_WEIGHT_LOCK = Path("scripts/models.sha256")
_ORCHESTRA_FITS = tuple(
    map(
        Path,
        (
            "weights/sections.npz",
            "runs/provenance/sections-bsed-01-10/training.json",
            "runs/provenance/sections-bsed-01-10/refit.npz",
            "runs/sections/fit/model.json",
            "runs/sections/fit/classifiers.joblib",
            "runs/polyphony/fit/model.json",
            "runs/polyphony/fit/prior.npz",
            "runs/polyphony/fit/bank.npz",
            "runs/polyphony/fit/acoustic.npz",
            "runs/polyphony/fit/detector.npz",
            "runs/polyphony/fit/timing.joblib",
        ),
    )
)
_LISTENER_PACKAGES = (
    "numpy",
    "scipy",
    "soundfile",
    "soxr",
    "torch",
    "torchaudio",
    "dettato",
    "beat-this",
)
_ENVIRONMENT = "Use Python 3.12 and the research environment in docs/getting-started.md."


@dataclass(frozen=True)
class Check:
    label: str
    missing: tuple[str, ...] = ()
    help: str = ""


def _packages(label, names):
    missing = []
    for name in names:
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    return Check(label, tuple(missing), _ENVIRONMENT)


def _files(label, root, names, help):
    missing = tuple(str(path) for path in names if not (root / path).is_file())
    return Check(label, missing, help)


def _commands(label, names, help):
    return Check(label, tuple(name for name in names if shutil.which(name) is None), help)


def _checkpoints(root):
    manifest = root / _WEIGHT_LOCK
    if not manifest.is_file():
        return ()
    entries = {}
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if not match:
            raise ValueError(f"{_WEIGHT_LOCK} line {number} is not a SHA-256 checksum record")
        path = Path(match[2])
        if (
            path.is_absolute()
            or ".." in path.parts
            or not path.is_relative_to("weights")
            or path in entries
        ):
            raise ValueError(
                f"{_WEIGHT_LOCK} line {number} has a duplicate or invalid checkpoint path"
            )
        entries[path] = match[1].lower()
    if not entries:
        raise ValueError(f"{_WEIGHT_LOCK} has no checkpoints")
    return tuple((digest, path) for path, digest in entries.items())


def detector_weights(root):
    """Return all required pretrained paths from the pinned acoustic manifest."""
    return tuple(path for _, path in _checkpoints(root))


def verify_checkpoints(root):
    from experiments.provenance import file_sha256

    return tuple(
        str(path) for digest, path in _checkpoints(root) if file_sha256(root / path) != digest
    )


def reader_assets(profile, root, model=None):
    shared = (_WEIGHT_LOCK, *detector_weights(root))
    specific = _ORCHESTRA_FITS if profile == "orchestra" else (model or CHAMBER_MODEL, BANK)
    return tuple(dict.fromkeys((*shared, *specific)))


def prediction_checks(profile, device, model=None, *, root=ROOT, verify=False):
    yield Check(
        "Python",
        () if sys.version_info >= (3, 12) else ("Python 3.12 or newer",),
        _ENVIRONMENT,
    )
    packages = _LISTENER_PACKAGES + (("joblib", "scikit-learn") if profile == "orchestra" else ())
    environment = _packages("Audio and inference packages", packages)
    yield environment
    try:
        checkpoints = _files(
            "Pinned acoustic checkpoints",
            root,
            (_WEIGHT_LOCK, *detector_weights(root)),
            "See the local checkpoint setup in docs/workbench.md.",
        )
    except (ValueError, OSError) as exc:
        # The downstream acoustic cache and sha256sum both expect the
        # repository's ordinary two-column list, without annotations.
        checkpoints = Check(
            "Pinned acoustic checkpoints",
            (str(exc),),
            "Restore the plain checksum list from scripts/models.sha256.",
        )
    yield checkpoints
    if verify and not checkpoints.missing:
        yield Check(
            "Checkpoint fingerprints",
            verify_checkpoints(root),
            "Restore the local checkpoints pinned in scripts/models.sha256.",
        )
    if profile == "orchestra":
        yield _commands(
            "Checkpoint verifier", ("sha256sum",), "Install the system coreutils package."
        )
        yield _files(
            "Integrated orchestral fits",
            root,
            _ORCHESTRA_FITS,
            "Prepare the trusted local section and polyphony fits described in docs/workbench.md.",
        )
    else:
        yield _files(
            "Chamber reader and instrument bank",
            root,
            (model or CHAMBER_MODEL, BANK),
            "See the local fit recipe in docs/research/chamber.md.",
        )
    if device == "cuda" and not environment.missing:
        try:
            import torch

            available = torch.cuda.is_available()
            message = "A CUDA-enabled PyTorch build and a visible GPU"
        except (ImportError, OSError, RuntimeError) as err:
            available, message = False, str(err)
        yield Check(
            "CUDA",
            () if available else (message,),
            "Use --device cpu or repair the CUDA environment.",
        )


def publication_checks(export_only, *, root=ROOT):
    yield _packages("Editable score and MIDI packages", ("numpy", "mido", "pypdf"))
    if export_only:
        return
    lily = _packages("LilyPond wheel", ("lilypond",))
    yield lily
    if not lily.missing:
        try:
            import lilypond

            executable = Path(lilypond.executable())
            missing = () if executable.is_file() else (str(executable),)
        except (ImportError, OSError, RuntimeError) as err:
            missing = (str(err),)
        yield Check(
            "LilyPond executable", missing, "Repair the repository's LilyPond wheel installation."
        )
    yield _packages("Readback audio packages", ("scipy", "soundfile", "soxr"))
    yield _files(
        "Orchestral timbre bank",
        root,
        (BANK,),
        "Build the local bank with scripts.library_fit. See docs/workbench.md.",
    )
    yield _commands(
        "Offline desk tools",
        ("pdftotext", "pdftocairo"),
        "Install Poppler utilities (poppler-utils on Debian and Ubuntu).",
    )


def validate(checks):
    failures = [item for item in checks if item.missing]
    if failures:
        detail = "\n".join(
            f"{item.label}: {', '.join(item.missing)}. {item.help}" for item in failures
        )
        raise ValueError(detail)
