"""Re-perform a book of inferred orchestral ledgers with no access to the concert audio."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from symphony.performance import OrchestraRenderer, PerformanceConfig
from symphony.score import Score

from .duet_data import dump, sha

BANK = Path("runs/library/bank.npz")
PANEL = Path("benchmarks/symphony-editions.json")


def perform(ledger, destination, bank=BANK, workers=6, *, preset="orchestra"):
    score = Score.load(ledger)
    card = destination / "report.json"
    if card.exists():
        report = json.loads(card.read_text())
        recorded = {name: sha(destination / name) for name in ("mix.wav", "manifest.json")}
        if (
            report["ledger"] != sha(ledger)
            or report["bank"] != sha(bank)
            or report.get("preset", "orchestra") != preset
            or recorded != report["files"]
            or json.loads((destination / "manifest.json").read_text())["config"]["preset"] != preset
        ):
            raise ValueError(f"Existing performance has changed: {destination}")
        return report
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Choose a fresh output folder")
    player = OrchestraRenderer(
        PerformanceConfig(bank_path=str(bank), mode="readback", preset=preset, max_workers=workers)
    )
    result = player.render(
        score,
        output_dir=destination,
        write_wav=True,
        return_audio=True,
        return_chair_stems=False,
        normalize_peak=0.89,
    )
    if not np.isfinite(result.mix).all() or abs(result.mix).max() > 0.891:
        raise ValueError("Invalid performance")
    path = destination / "mix.wav"
    with sf.SoundFile(path) as file:
        if (
            file.samplerate != result.sample_rate
            or file.frames != len(result.mix)
            or file.channels != 2
        ):
            raise ValueError("Written audio has the wrong format")
        peak = 0.0
        for block in file.blocks(blocksize=file.samplerate, dtype="float32"):
            peak = max(peak, float(abs(block).max()))
        if abs(peak - 0.89) > 1.0e-5:
            raise ValueError("Unexpected peak")
    report = {
        "ledger": sha(ledger),
        "bank": sha(bank),
        "mode": result.manifest.mode,
        "preset": preset,
        "players": result.manifest.n_players,
        "files": {name: sha(destination / name) for name in ("mix.wav", "manifest.json")},
        "attacks": len(score.notes),
        "desks": len(score.chairs),
        "fallback": list(result.manifest.fallback_chairs),
        "seconds": len(result.mix) / result.sample_rate,
        "runtime": result.manifest.stats.wall_seconds,
    }
    dump(card, report)
    return report


def run(panel, source, output, workers):
    record = json.loads(panel.read_text())
    reports = []
    for row in record["series"]:
        directory = source / row["directory"] / "predictions" / row["audio"] / record["candidate"]
        ledger = directory / "ledger.json"
        if sha(ledger) != row["ledger"]:
            raise ValueError("Changed score")
        report = perform(ledger, output / str(row["movement"]), BANK, workers)
        if report["attacks"] != row["attacks"]:
            raise ValueError("Wrong note count")
        reports.append(report)
        print(row["movement"], report["files"]["mix.wav"], report["runtime"], flush=True)
    dump(output / "readback.json", {"panel": sha(panel), "results": reports})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, default=PANEL)
    p.add_argument("--source", type=Path, default=Path("outputs/symphony"))
    p.add_argument("--out", type=Path, default=Path("outputs/symphony/readback"))
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = p.parse_args()
    run(args.panel, args.source, args.out, args.workers)
