"""Play a supplied concert-pitch Standard MIDI File with the Visiting orchestra."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.provenance import file_manifest
from experiments.visiting.model import RATE
from symphony.midi_performance import example_midi, read_midi, render
from symphony.midi_performance.render import PROFILES, ROOT


def _sources():
    paths = ["scripts/play_midi.py", "symphony/score.py", "orchestra/parts.py"]
    for folder in ("symphony/midi_performance", "symphony/performance"):
        paths.extend((ROOT / folder).glob("*.py"))
    for package, names in (
        ("library", ("features", "play")),
        ("colours", ("modal", "play")),
        ("cantabile", ("events", "oscillator", "phrase", "play", "voice")),
        ("visiting", ("model", "play")),
    ):
        paths.extend(f"experiments/{package}/{name}.py" for name in names)
    return file_manifest(ROOT, paths)


def _wav(y):
    """Check floating headroom and the decoded 24-bit payload before publishing."""
    if not np.isfinite(y).all() or np.max(np.abs(y)) >= 1:
        raise ValueError("Invalid signal or clipping")
    buf = BytesIO()
    sf.write(buf, y, RATE, format="WAV", subtype="PCM_24")
    buf.seek(0)
    wave, sr = sf.read(buf, dtype="float32", always_2d=True)
    if sr != RATE or wave.shape != y.shape or np.max(np.abs(wave - y)) > 2e-7:
        raise ValueError("WAV readback disagrees with rendered signal")
    peak = float(np.max(np.abs(wave)))
    if not 0 < peak < 1:
        raise ValueError("Silent or clipped WAV")
    return buf.getvalue(), peak


def _json(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def play(source, out, *, profile="neutral", backend="library", parts=()):
    """Render a file to a new directory. None selects the bundled original example."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output directory. {out} already exists")
    inputs = _sources()
    example = example_midi() if source is None else None
    score = read_midi(example if source is None else source, parts=parts)
    y, report = render(score, profile=profile, backend=backend)
    payload, peak = _wav(y)
    if _sources() != inputs:
        raise ValueError("Playback code changed during rendering")
    files = {"ensemble.wav": payload, "events.json": _json(report.pop("events"))}
    if example is not None:
        files["the-tern.mid"] = example
    receipt = {
        "format": "inverse-orchestra/midi-playback-1",
        **report,
        "peak": peak,
        "input_sha256": score.source_sha256,
        "midi_format": score.format,
        "ppq": score.ppq,
        "seconds": score.seconds,
        "messages": score.messages,
        "ignored": score.ignored,
        "overrides": score.overrides,
        "source_files": inputs,
        "software": {
            "python": platform.python_version(),
            "libsndfile": sf.__libsndfile_version__,
            **{name: version(name) for name in ("numpy", "scipy", "soundfile", "mido")},
        },
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    files["receipt.json"] = _json(receipt)
    out.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        with (out / name).open("xb") as target:
            target.write(data)
    return receipt


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("midi", nargs="?", type=Path, help="SMF type 0 or 1, concert pitches")
    source.add_argument("--example", action="store_true", help="generate and play The Tern")
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory for WAV and receipts"
    )
    parser.add_argument("--profile", choices=["neutral", *PROFILES], default="neutral")
    parser.add_argument(
        "--backend",
        choices=("library", "procedural"),
        default="library",
        help="pinned local banks (default) or bank-free approximate voices",
    )
    parser.add_argument(
        "--part",
        action="append",
        default=[],
        metavar="TRACK[:CHANNEL]=PART",
        help="override a track (0-based) or channel (1-based), e.g. 2:1=Viola",
    )
    options = parser.parse_args(args)
    try:
        record = play(
            options.midi,
            options.out,
            profile=options.profile,
            backend=options.backend,
            parts=options.part,
        )
    except (OSError, ValueError, sf.LibsndfileError) as exc:
        parser.error(str(exc))
    print(
        f"{record['notes']} attacks, {record['samples'] / RATE:.3f} s including tail, "
        f"peak {record['peak']:.4f}, profile {record['profile']}"
    )
    for key in ("voices", "ignored", "fallbacks"):
        if record[key]:
            print(key, json.dumps(record[key], sort_keys=True))
    print(record["sha256"]["ensemble.wav"], options.out / "ensemble.wav")


if __name__ == "__main__":
    main()
