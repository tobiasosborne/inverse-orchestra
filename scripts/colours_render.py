"""Re-perform a full score with measured percussion and a verified local timbre bank."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from experiments.colours import Colours, blocks
from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.performance import PerformanceConfig
from symphony.score import Score

from .duet_data import dump

BANK = Path("runs/colours/bank")
BANK_SEAL = "7647732f2baf0fafcd1e26578c8f74b77e76562ca1dbb4309ae0bd80e10521e8"


def validated_bank(folder, seal):
    """Playback needs the fitted bank, never the source material used to build it."""
    path = folder / "seal.json"
    if file_sha256(path) != seal:
        raise ValueError("Unrecognised bank seal")
    info = json.loads(path.read_bytes())
    expected = [folder / p for p in ("drums.npz", "pitched.npz")]
    if info["outputs"] != {str(p): file_sha256(p) for p in expected}:
        raise ValueError("The pitched or percussion bank has changed")
    return [path, *expected]


def stream(chunks, dest, sample_rate, peak=0.89):
    """Normalize once after mixing all players, in bounded memory."""
    count = 0
    maximum = 0.0
    decisions = Counter()
    with (
        TemporaryDirectory(dir=dest.parent) as tmp,
        sf.SoundFile(Path(tmp) / "raw.wav", "w+", sample_rate, 2, subtype="FLOAT") as raw,
    ):
        for chunk in chunks:
            y = chunk.audio
            if chunk.start != count or y.shape != (len(y), 2) or not np.isfinite(y).all():
                raise ValueError("Incomplete or corrupt stereo stream")
            maximum = max(maximum, float(np.max(np.abs(y))))
            count += len(y)
            raw.write(y)
            decisions.update((d["chair"], d["voice"]) for d in chunk.decisions)
        if maximum <= 0 or not decisions:
            raise ValueError("Empty performance")
        gain = peak / maximum
        raw.seek(0)
        with sf.SoundFile(dest, "x", sample_rate, 2, subtype="PCM_24") as out:
            for piece in raw.blocks(blocksize=sample_rate, dtype="float32"):
                out.write(piece * gain)
    with sf.SoundFile(dest) as f:
        if f.frames != count or f.samplerate != sample_rate or f.channels != 2:
            raise ValueError("Invalid concert WAV")
        check = max(float(abs(b).max()) for b in f.blocks(blocksize=sample_rate))
        if abs(check - peak) > 1e-5:
            raise ValueError("Clipping or level error")
    return {
        "seconds": count / sample_rate,
        "samples": count,
        "gain": gain,
        "peak": check,
        "sha256": file_sha256(dest),
        "voices": [
            {"chair": c, "timbre": v, "player_events": n} for (c, v), n in sorted(decisions.items())
        ],
    }


def render(ledger, out, mode, *, bank=BANK, seal=BANK_SEAL):
    start = time.monotonic()
    files = validated_bank(bank, seal)
    config = PerformanceConfig(mode=mode, max_workers=1, bank_path=str(bank / "pitched.npz"))
    target = out / "mix.wav"
    report = out / "performance.json"
    code = [
        path
        for p in ("symphony/performance", "experiments/colours", "experiments/library")
        for path in sorted(Path(p).glob("*.py"))
    ]
    record = begin_run(
        Path.cwd(),
        out,
        inputs=[
            ledger,
            *files,
            *code,
            Path(__file__),
            "symphony/score.py",
            "orchestra/parts.py",
            "scripts/duet_data.py",
        ],
        outputs=[target, report],
        settings={"bank": seal, "config": config.to_dict(), "rolls": "single strikes only"},
    )
    score = Score.load(ledger)
    model = Colours(bank, sample_rate=config.sample_rate, a4_hz=config.a4_hz)
    receipt = stream(blocks(score, model, config), target, config.sample_rate)
    if {r["chair"] for r in receipt["voices"]} != {c.code for c in score.chairs}:
        raise ValueError("Incomplete performance roster")
    receipt.update(
        ledger_sha256=file_sha256(ledger), mode=mode, wall_seconds=time.monotonic() - start
    )
    dump(report, receipt)
    result = record.seal()
    verify_run(Path.cwd(), out, result)
    print("Performance seal", result)
    print("Seconds", round(receipt["seconds"], 2), "runtime", round(receipt["wall_seconds"], 2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("readback", "performance"), default="readback")
    p.add_argument("--bank", type=Path, default=BANK)
    p.add_argument("--seal", default=BANK_SEAL)
    args = p.parse_args()
    render(args.ledger, args.out, args.mode, bank=args.bank, seal=args.seal)
