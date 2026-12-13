"""Render a verified ledger with the learned orchestra and optional wordless singers."""

import argparse
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from experiments.cantabile import Cantabile, Line
from experiments.cantabile.play import DEFAULT
from experiments.choir_read import ROLES
from experiments.colours import Colours, blocks
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.soloist.play import SR, render, stem_level
from symphony.chorus import CHOIR
from symphony.performance import PerformanceConfig, RenderToggles
from symphony.score import Score
from symphony.solo import VOCAL

from .colours_render import BANK, BANK_SEAL, stream, validated_bank
from .duet_data import dump


def chorus_lines(score):
    """Use only the delivered rhythm, assigned pitches and written event levels."""
    singing = {c for c in score.chairs if c.section in VOCAL}
    if not singing or singing - set(CHOIR):
        raise ValueError("Expected the four named vocal desks or a subset")
    return [
        Line.from_score(role, score, c, vowels="a")
        for c, role in zip(CHOIR, ROLES, strict=True)
        if c in singing
    ]


def balance(backing, voices):
    if (
        backing.shape != voices.shape
        or voices.ndim != 2
        or voices.shape[1] != 2
        or not np.isfinite(voices).all()
        or not np.isfinite(backing).all()
    ):
        raise ValueError("Unmatched or invalid stereo stems")
    ratio = stem_level(backing) / stem_level(voices)
    singers = voices * ratio
    together = backing + singers
    gain = 0.89 / max(float(np.max(abs(x))) for x in (backing, singers, together))
    return {"ensemble": together * gain, "choir": singers * gain, "orchestra": backing * gain}, {
        "ratio": float(ratio),
        "common_gain": gain,
    }


def perform(score, ensemble, method, folder):
    """Do not open any performance audio, prior concert settings or cached note observations."""
    cfg = PerformanceConfig(
        mode="readback",
        max_workers=1,
        seed=785,
        bank_path=str(BANK / "pitched.npz"),
        toggles=RenderToggles(phrase_timing=False),
    )
    if method == "orchestra":
        return stream(blocks(score, ensemble, cfg), folder / "ensemble.wav", SR)
    if method == "solo":
        stems, report = render(score, Cantabile(), ensemble, "readback")
    elif method == "satb":
        orchestra = replace(score, notes=tuple(n for n, a in score.rows() if a.part not in VOCAL))
        with TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / "backing.wav"
            performance = stream(blocks(orchestra, ensemble, cfg), path, SR)
            backing, sr = sf.read(path, dtype="float32", always_2d=True)
        if sr != SR:
            raise ValueError("Mismatched sampling rate")
        lines = chorus_lines(score)
        voice = Cantabile().choir(
            lines, counts=4, seconds=len(backing) / sr, seed=867, room=cfg.room
        )
        stems, report = balance(backing, voice)
        report.update(
            singers=4 * len(lines),
            voice_notes=sum(len(s.tones) for s in lines),
            voices=performance["voices"],
        )
    else:
        raise ValueError("Unknown group")
    for label, y in stems.items():
        if not np.isfinite(y).all() or abs(y).max() > 0.901:
            raise ValueError("Invalid concert mix")
        sf.write(folder / (label + ".wav"), y, SR, subtype="PCM_24")
    return report


def verify_stems(paths):
    with sf.SoundFile(paths[0]) as full:
        if full.samplerate != SR or full.channels != 2 or full.frames == 0:
            raise ValueError("Incomplete concert")
        peak = 0.0
        for samples in full.blocks(blocksize=SR):
            peak = max(peak, float(abs(samples).max()))
        if peak <= 0 or peak > 0.901:
            raise ValueError("Invalid level")
        duration = full.frames / SR
    if len(paths) > 1:
        with (
            sf.SoundFile(paths[0]) as full,
            sf.SoundFile(paths[1]) as a,
            sf.SoundFile(paths[2]) as b,
        ):
            for x in (a, b):
                if (x.frames, x.samplerate, x.channels) != (full.frames, full.samplerate, 2):
                    raise ValueError("Incorrect stem format")
            for z in full.blocks(blocksize=SR):
                if np.max(abs(z - a.read(len(z)) - b.read(len(z)))) > 1.0e-6:
                    raise ValueError("Stems do not recover their performance")
    return {"peak": peak, "seconds": duration, "sha256": file_sha256(paths[0])}


def issue(ledger, method, folder):
    started = time.monotonic()
    files = [
        Path(__file__),
        ledger,
        *validated_bank(BANK, BANK_SEAL),
        "scripts/colours_render.py",
        "scripts/duet_data.py",
        "symphony/score.py",
        "symphony/chorus.py",
        "symphony/solo.py",
        "orchestra/parts.py",
        "experiments/choir_read/__init__.py",
        *(
            path
            for module in (
                "experiments/colours",
                "experiments/cantabile",
                "experiments/library",
                "experiments/soloist",
                "symphony/performance",
            )
            for path in Path(module).glob("*.py")
        ),
    ]
    paths = [folder / "ensemble.wav"]
    if method != "orchestra":
        files.append(DEFAULT)
        paths.extend(
            [folder / "orchestra.wav", folder / ("choir.wav" if method == "satb" else "solo.wav")]
        )
    receipt = folder / "report.json"
    job = begin_run(
        Path.cwd(),
        folder,
        inputs=files,
        outputs=[*paths, receipt],
        settings={
            "mode": "readback",
            "method": method,
            "phrase_timing": False,
            "origin_seconds": 0,
            "sources": "written notes and IR velocities",
        },
    )
    score = Score.load(ledger)
    result = perform(score, Colours(), method, folder)
    result.update(verify_stems(paths))
    result.update(
        score_sha256=file_sha256(ledger),
        method=method,
        written=len(score.notes),
        wall_seconds=time.monotonic() - started,
    )
    dump(receipt, result)
    signature = job.seal()
    verify_run(Path.cwd(), folder, signature)
    print(
        "Performance",
        folder,
        result["seconds"],
        "wall",
        result["wall_seconds"],
        "seal",
        signature,
        flush=True,
    )
    return signature


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--festival", type=int, choices=range(1, 6))
    source.add_argument("--ledger", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--method", choices=("orchestra", "solo", "satb"), default="orchestra")
    a = p.parse_args()
    if a.festival:
        from .festival_book import ROOT, selection

        issue(
            selection(a.festival),
            {4: "solo", 5: "satb"}.get(a.festival, "orchestra"),
            a.out or ROOT / "readback" / str(a.festival),
        )
    elif not a.out:
        p.error("Supply --out for an individual score")
    else:
        issue(a.ledger, a.method, a.out)
