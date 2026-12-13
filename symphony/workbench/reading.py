"""Use the integrated and chamber readers with a private anonymous waveform."""

import os
import random
import shutil
from contextlib import chdir, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile

from experiments.provenance import file_sha256
from experiments.sections.views import VIEWS, Views

from . import serialized
from .checks import ROOT, reader_assets, verify_checkpoints


class _ReadOnlyViews(Views):
    def observe(self, wav, listener):
        raise ValueError("A shared acoustic cache changed during reading")


def _views(key, passes, scratch):
    shared = _ReadOnlyViews(views=passes)
    if all(shared.path(view, key).is_file() for view in passes):
        return shared, "verified shared views"
    return Views(directory=scratch / "views", views=passes), "fresh views"


@contextmanager
def _offline(root, workers):
    """Direct the existing listener to the checked local weights."""
    updates = {
        "DETTATO_WEIGHTS": str(root / "weights"),
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": str(workers),
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    previous = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def player_roster(names):
    from scripts.chamber_transcribe import PLAYERS

    labels = [str(name).strip().lower().replace(" ", "-") for name in names]
    unknown = sorted(set(labels) - PLAYERS.keys())
    if unknown:
        raise ValueError(
            f"Unknown chamber player {', '.join(unknown)}. Choose from {', '.join(sorted(PLAYERS))}."
        )
    return sorted(PLAYERS[name] for name in labels) if labels else None


def _orchestra(audio, key, work, device, workers):
    from scripts.movement_read import analyze
    from symphony.movement import PRIMARY

    cache, source = _views(key, VIEWS, work)
    movement = analyze(audio, cache, device=device, workers=workers)
    draft = movement.draft(PRIMARY)
    return (
        draft.score,
        draft.report,
        {
            "reading": PRIMARY,
            "source": source,
            "acoustic": {
                name: movement.evidence.audit[name]
                for name in ("models", "cache", "runtime", "coverage", "tuning")
            },
        },
    )


def _chamber(audio, key, work, device, workers, roster, model, model_digest):
    import torch

    from experiments.chamber.listening import PASSES, Listening
    from experiments.chamber.model import load
    from orchestra.listen import Listener
    from symphony.chamber import DIGEST, MODEL, infer, observe

    classifier = load(model or MODEL, model_digest or DIGEST)
    listener = Listening(directory=work / "measurements")
    listener.views, source = _views(key, PASSES, work)
    if source == "fresh views" and listener.views.observe(audio, Listener(device)) != key:
        raise ValueError("The anonymous waveform changed during acoustic extraction")
    torch.set_num_threads(workers)
    measurements = observe(listener, audio, key)
    cache = listener.bank.path(listener.bank.key(audio))
    score, report = infer(measurements, classifier, roster)
    return (
        score,
        report,
        {
            "reading": "chamber",
            "source": source,
            "observations_sha256": file_sha256(cache),
            "model_sha256": model_digest or DIGEST,
            "supplied_instruments": roster,
        },
    )


@contextmanager
def _runtime(workers, device):
    import numpy as np
    import torch

    threads = torch.get_num_threads()
    benchmark = torch.backends.cudnn.benchmark
    deterministic = torch.backends.cudnn.deterministic
    random_state = random.getstate()
    np_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=None if device == "cuda" else []):
            torch.set_num_threads(workers)
            yield
    finally:
        torch.set_num_threads(threads)
        torch.backends.cudnn.benchmark = benchmark
        torch.backends.cudnn.deterministic = deterministic
        random.setstate(random_state)
        np.random.set_state(np_state)


@serialized
def read_recording(
    source, *, profile, device, workers, players=(), model=None, model_digest=None, root=ROOT
):
    """Run one current reader and return only the draft and its model evidence.

    The historical APIs run from the repository root. This adapter does not take
    title, credits, target score, or a work identifier.
    """
    root = Path(root).resolve(strict=True)
    source = Path(source).resolve(strict=True)
    if model is not None:
        model = Path(model).resolve(strict=True)
    if profile not in ("orchestra", "chamber"):
        raise ValueError("Expected chamber or orchestra")
    roster = player_roster(players) if profile == "chamber" else None
    if profile != "chamber" and (players or model is not None or model_digest is not None):
        raise ValueError("A supplied roster or reader is a chamber-profile option")
    if (model is None) != (model_digest is None):
        raise ValueError("Supply both the chamber model and its trusted SHA-256")
    key = file_sha256(source)
    assets = reader_assets(profile, root, model)
    inputs = {
        "supplied-chamber-model" if path.is_absolute() else path.as_posix(): file_sha256(
            root / path
        )
        for path in assets
    }
    scratch = root / "runs" / "workbench"
    scratch.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix="audio-", dir=scratch) as name,
        chdir(root),
        _offline(root, workers),
        _runtime(workers, device),
    ):
        work = Path(name)
        audio = work / ("recording" + (source.suffix.lower() or ".wav"))
        shutil.copyfile(source, audio)
        if file_sha256(audio) != key:
            raise ValueError("The input changed while making the anonymous copy")
        try:
            info = soundfile.info(audio)
        except RuntimeError as err:
            raise ValueError(
                "Cannot decode the audio. Supply a PCM WAV or FLAC recording."
            ) from err
        if info.duration < 0.2:
            raise ValueError("Supply at least 0.2 seconds of audio")
        # Fail before a loader gets a chance to use an unverified local checkpoint.
        if profile == "chamber" and (changed := verify_checkpoints(root)):
            raise ValueError("Acoustic checkpoint fingerprint changed: " + ", ".join(changed))
        if profile == "orchestra":
            score, report, evidence = _orchestra(audio, key, work, device, workers)
        else:
            score, report, evidence = _chamber(
                audio, key, work, device, workers, roster, model, model_digest
            )
        if file_sha256(audio) != key or file_sha256(source) != key:
            raise ValueError("The input changed during inference")
        if any(
            file_sha256(root / path)
            != inputs["supplied-chamber-model" if path.is_absolute() else path.as_posix()]
            for path in assets
        ):
            raise ValueError("A fitted input changed during inference")
        evidence.update(
            audio_sha256=key,
            duration_seconds=info.duration,
            channels=info.channels,
            sample_rate=info.samplerate,
            device=device,
            workers=workers,
            model_files=inputs,
        )
    return score, report, evidence
