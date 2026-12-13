"""One hidden oboe pitch in an original chamber score. No recordings or weights needed."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.fft import rfft

from symphony.engraving import audit_publication, publish, score_hash
from symphony.performance import OrchestraRenderer, PerformanceConfig, RoomConfig
from symphony.score import Score

from .visiting_piece import SEATS, TITLE, arrangement, compose


def describe(audio):
    """Signed pressure and three short-time Fourier magnitude estimates per ear."""
    if audio.ndim != 2 or audio.shape[1] != 2 or not np.isfinite(audio).all() or len(audio) < 2:
        raise ValueError("Expected a finite stereo excerpt")
    x = np.asarray(audio, dtype=np.float64)
    observations = [x]
    for size in (512, 2048, 8192):
        centered = np.pad(x, ((size // 2, size // 2), (0, 0)))
        frames = np.lib.stride_tricks.sliding_window_view(centered, size, axis=0)[:: size // 4]
        observations.append(abs(rfft(frames * np.hanning(size), axis=-1)))
    return observations


def loss(target, render):
    """Compare equal-gain waveforms on exactly the same sampling grid."""
    error = []
    for a, b in zip(target, render, strict=True):
        if a.shape != b.shape:
            raise ValueError("Unequal comparison windows")
        error.append(float(np.sum((a - b) ** 2) / max(float(np.sum(a**2)), 1.0e-15)))
    temporal = error[0]
    spectral = float(np.mean(error[1:]))
    return {"wave": temporal, "spectrum": spectral, "joint": 0.5 * (temporal + spectral)}


def pitch(score, index, value):
    before = score.attacks[index]
    if not before.chair.part.low <= value <= before.chair.part.high:
        raise ValueError("Pitch outside the nominated instrument")
    attacks = list(score.attacks)
    attacks[index] = replace(before, pitch=value)
    notes = tuple(replace(n, spelling=None) if n.attack == index else n for n in score.notes)
    return replace(score, attacks=tuple(attacks), notes=notes)


def choose(masked, index, targets, synthesize):
    """Search the instrument range without consulting the complete original score."""
    table = []
    part = masked.attacks[index].chair.part
    observations = {name: describe(y) for name, y in targets.items()}
    for value in range(part.low, part.high + 1):
        try:
            candidate = pitch(masked, index, value)
        except ValueError:
            # An onset on a key that is already sounding on this desk cannot form a new voice.
            continue
        model = describe(synthesize(candidate))
        table.append({"pitch": value, **{k: loss(v, model) for k, v in observations.items()}})
    if not table:
        raise ValueError("No feasible pitch")
    choices = {}
    for name in targets:
        choices[name] = {}
        for metric in ("wave", "spectrum", "joint"):
            best = min(table, key=lambda row: (row[name][metric], row["pitch"]))
            choices[name][metric] = best["pitch"]
    return choices, table


def run(output, *, pdf=False, workers=2):
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    output.parent.mkdir(exist_ok=True, parents=True)
    truth, session = compose()
    options = arrangement(truth, session)
    # Choose the first written oboe entry by time. No pitch, register or mix criterion.
    note = min((n for n, a in truth.rows() if a.chair == SEATS["Oboe"]), key=lambda n: n.start)
    index = note.attack
    sr = 24000
    first = max(0, round((truth.time(note.start) - 0.25) * sr))
    end = round((truth.time(note.stop) + 0.40) * sr)
    masked = pitch(truth, index, SEATS["Oboe"].part.low)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "demonstration"
        stage.mkdir()
        config = PerformanceConfig(
            seed=options["seed"],
            preset=options["preset"],
            desks=options["desks"],
            sample_rate=sr,
            max_workers=workers,
            cache_dir=str(Path(tmp) / "blocks"),
            block_seconds=2.0,
        )
        renderer = OrchestraRenderer(config)
        sound = renderer.render(truth).mix

        # The audition is normalized only after comparing raw stereo samples.
        def excerpt(version, cfg=None):
            return renderer.render_window(version, first / sr, end / sr, config_override=cfg).mix

        other = replace(
            config,
            seed=config.seed + 137,
            room=RoomConfig(
                wet=0.19, early_level=0.15, rt60_low_s=1.6, rt60_mid_s=1.38, rt60_high_s=0.95
            ),
        )
        targets = {"matched": sound[first:end], "changed": excerpt(truth, other)}
        settings = replace(config, max_workers=1)
        choices, costs = choose(masked, index, targets, lambda s: excerpt(s, settings))
        recovered = pitch(masked, index, choices["matched"]["joint"])
        recovered.save(stage / "ledger.json")
        masked.save(stage / "masked.json")
        grade = truth.attacks[index].pitch
        if score_hash(recovered) != score_hash(truth) or Score.load(stage / "ledger.json") != truth:
            raise ValueError(f"Exact virtual-player control missed the masked pitch {grade}")
        study = {
            "title": TITLE,
            "attack": index,
            "answer": grade,
            "choices": choices,
            "losses": costs,
            "players": "procedural",
            "sample_rate": sr,
            "window_samples": [first, end],
            "timing": "written clock with simulated human timing",
            "score_sha256": score_hash(recovered),
        }
        (stage / "loss.json").write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")
        waves = {
            "piece": sound,
            "target": targets["matched"],
            "changed": targets["changed"],
            "initial": excerpt(masked, settings),
            "recovered": excerpt(recovered, settings),
        }
        gain = 0.88 / max(float(abs(v).max()) for v in waves.values())
        for name, y in waves.items():
            sf.write(stage / (name + ".wav"), y * gain, sr, subtype="PCM_24")
        publish(
            recovered,
            stage / "edition",
            title=TITLE,
            composer="Inverse Orchestra",
            subtitle="Procedural playback study",
            workers=workers,
            part_musicxml=True,
            pdf=pdf,
        )
        audit_publication(recovered, stage / "edition")
        if output.exists():
            raise FileExistsError("Destination appeared during rendering")
        stage.rename(output)
    print("Omitted pitch", grade, "from", len(truth.notes), "written notes")
    print("Best pitches", choices)
    print("Listening files, score, parts and loss table", output)
    return study


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/miniature"))
    p.add_argument(
        "--pdf",
        action="store_true",
        help="Also engrave a full score and individual players with LilyPond",
    )
    p.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    a = p.parse_args()
    run(a.out, pdf=a.pdf, workers=a.workers)
