"""Matched synthetic interventions. Secondary players are generated independently."""

import argparse
import json
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt
from scipy.special import expit

from experiments.beating import NAMES, measure
from experiments.provenance import begin_run, verify_run

from .duet_data import dump

RATE = 16000
FRAMES = int(0.9 * RATE)
T = np.arange(FRAMES) / RATE
EFFECTS = (
    "clean",
    "same_timbre",
    "vibrato",
    "tremolo",
    "noise",
    "room",
    "chorus",
    "speaker",
    "upper_octave",
    "lower_octave",
    "unlisted_upper_octave",
    "unlisted_lower_octave",
    "ensemble",
    "clone",
)


def unit(x):
    return x / np.sqrt((x * x).mean() + 1e-12)


def voice(rng, pitch, duration, cents, *, start=0.1, vibrato=0.0):
    """Additive partials follow the same continuously integrated pitch curve."""
    hz = 440 * np.exp2((pitch - 69) / 12)
    lfo = np.sin(2 * np.pi * rng.uniform(4.5, 7.0) * T + rng.uniform(-np.pi, np.pi))
    delta = np.interp(T, np.linspace(0, T[-1], 11), rng.normal(0, 1.3, 11))
    phase = np.cumsum(2 * np.pi * hz * np.exp2((cents + delta + vibrato * lfo) / 1200) / RATE)
    h = np.arange(1, min(15, int(7000 / hz)) + 1)
    bright = np.exp(-0.5 * ((h * hz - rng.uniform(700, 3000)) / 500) ** 2)
    amplitude = (
        (1 + 1.6 * bright) * np.exp(rng.normal(0, 0.35, len(h))) / h ** rng.uniform(0.55, 1.4)
    )
    t = T - start
    env = np.clip(t / rng.uniform(0.012, 0.036), 0, 1) * np.clip((duration - t) / 0.03, 0, 1)
    env *= np.exp(-rng.uniform(0.05, 1.4) * t)
    signal = np.sin(h[:, None] * phase + rng.uniform(0, 2 * np.pi, (len(h), 1)))
    return unit((amplitude @ signal) * env)


def scene(seed, effect):
    """Two equal-RMS target conditions with identical pitch, onset and distractors."""
    rng = np.random.default_rng(seed)
    pitch = int(rng.integers(43, 82))
    duration = rng.uniform(0.115, 0.62)
    tuning = rng.uniform(-8, 8)
    gap = rng.choice((-1, 1)) * rng.uniform(4, 36)
    amount = rng.uniform(0.3, 1)
    depth = rng.uniform(18, 42) if effect == "vibrato" else rng.uniform(0, 6)
    offset = rng.uniform(0.1, 0.135)
    first, second = rng.integers(1 << 32, size=2)
    if effect == "same_timbre":
        second = first
    a = voice(np.random.default_rng(first), pitch, duration, tuning, vibrato=depth)
    b = voice(
        np.random.default_rng(second), pitch, duration, tuning + gap, start=offset, vibrato=depth
    )
    x = np.array([a, unit(a + amount * b)])
    if effect == "clone":
        # Synchronous copies are indistinguishable once level matched.
        x[1] = 0.5 * (a + a)
    notes = [[0.1, 0.1 + duration, pitch]]
    if effect == "tremolo":
        x *= 1 + 0.45 * np.cos(2 * np.pi * rng.uniform(4, 10) * T)
    elif effect == "noise":
        noise = sosfilt(butter(2, 2400, fs=RATE, output="sos"), rng.normal(size=FRAMES))
        x += rng.uniform(0.08, 0.35) * unit(noise)
    elif effect == "room":
        tail = rng.normal(size=FRAMES) * np.exp(-6.9 * T / rng.uniform(0.35, 1.6)) * (T > 0.012)
        tail *= rng.uniform(0.35, 0.8) / np.linalg.norm(tail)
        tail[0] = 1
        tail[round(0.023 * RATE)] = 0.42
        x = fftconvolve(x, tail[None, :], axes=-1)[:, :FRAMES]
    elif effect == "chorus":
        delay = 0.017 + 0.0011 * np.cos(2 * np.pi * rng.uniform(0.7, 1.8) * T)
        x += 0.62 * np.array([np.interp(T - delay, T, v) for v in x])
    elif effect == "speaker":
        # Band-limited loudspeaker with a saturating transfer function.
        sos = butter(
            2,
            [rng.uniform(90, 250), rng.uniform(2400, 5200)],
            btype="bandpass",
            fs=RATE,
            output="sos",
        )
        x = sosfilt(sos, np.tanh(0.65 * x))
    elif effect.endswith("octave") or effect == "ensemble":
        shifts = {"upper_octave": [12], "lower_octave": [-12], "ensemble": [-7, 4, 9]}[
            effect.removeprefix("unlisted_")
        ]
        for offset in shifts:
            x += rng.uniform(0.4, 0.9) * voice(
                rng, pitch + offset, duration, -tuning + 7, vibrato=10
            )
            if not effect.startswith("unlisted_"):
                notes.append([0.1, 0.1 + duration, pitch + offset])
    return np.array([0.10 * unit(v) for v in x], np.float32), np.array(notes), abs(gap)


SEEDS = range(9917, 9981)


def generate(effect):
    audio, notes, indices, gaps = [], [], [], []
    for seed in SEEDS:
        pair, events, gap = scene(seed, effect)
        gaps.append(gap)
        for x in pair:
            indices.append(len(notes))
            t = len(audio) * FRAMES / RATE
            notes.extend(events + [t, t, 0])
            audio.append(x)
    with TemporaryDirectory(dir="runs/beating") as tmp:
        path = Path(tmp) / "signal.wav"
        sf.write(path, np.concatenate(audio), RATE, subtype="FLOAT")
        rows = measure(path, notes)[indices].reshape(len(SEEDS), 2, -1)
    return rows, np.array(gaps), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def compare(model, features):
    w = np.asarray(model["weights"])
    probabilities = expit(features @ w[:-1] + w[-1])
    decision = probabilities >= model["threshold"]
    change = probabilities[:, 1] - probabilities[:, 0]
    return {
        "single_called": int(decision[:, 0].sum()),
        "double_called": int(decision[:, 1].sum()),
        "higher": int((change > 1e-4).sum()),
        "lower": int((change < -1e-4).sum()),
        "max_change": np.max(abs(change)),
        "mean_score": probabilities.mean(axis=0).tolist(),
        "means": {key: features[:, :, i].mean(axis=0).tolist() for i, key in enumerate(NAMES)},
    }


def run(root, seal, out, workers):
    verify_run(Path.cwd(), root, seal)
    model = json.loads((root / "model.json").read_text())
    if tuple(model["columns"]) != NAMES:
        raise ValueError("Incompatible model")
    inputs = [
        root / "model.json",
        root / "seal.json",
        Path(__file__),
        *Path("experiments/beating").glob("*.py"),
    ]
    spec = begin_run(
        Path.cwd(),
        out,
        inputs=inputs,
        outputs=[out / k for k in ("scores.json", "features.npz", "resources.json")],
        settings={
            "effects": EFFECTS,
            "seeds": list(SEEDS),
            "workers": workers,
            "model_seal": seal,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    start = time.monotonic()
    Path("runs/beating").mkdir(exist_ok=True, parents=True)
    stats = {}
    features = {}
    peak = 0
    with ProcessPoolExecutor(workers) as pool:
        for effect, (x, gap, rss) in zip(EFFECTS, pool.map(generate, EFFECTS), strict=True):
            peak = max(peak, rss)
            stats[effect] = compare(model, x)
            if effect == "clean":
                stats["small_gap"] = compare(model, x[gap < 10])
                stats["large_gap"] = compare(model, x[gap >= 10])
            features[effect] = x
            s = stats[effect]
            print(
                effect,
                s["higher"],
                s["lower"],
                s["single_called"],
                s["double_called"],
                np.round(s["mean_score"], 3),
                flush=True,
            )
    np.savez_compressed(out / "features.npz", **features)
    dump(out / "scores.json", stats)
    dump(out / "resources.json", {"seconds": time.monotonic() - start, "peak_worker_kib": peak})
    digest = spec.seal()
    verify_run(Path.cwd(), out, digest)
    print("Synthetic seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = p.parse_args()
    run(args.calibration, args.seal, args.out, args.workers)
