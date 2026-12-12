"""Generate local, level-matched comparisons of isolated oboe resyntheses."""

import argparse
import base64
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.adaptation import digest, dump
from experiments.oboe import RATE, Profile
from experiments.recording import separate
from experiments.solo import (
    analyze,
    decode,
    level_match,
    loss,
    pitch,
    player_controls,
    refine,
    render,
    sparse,
)

from .oboe import ANON, ROOT, SONGS


def listening_page(audio, dest, *, raw=True):
    html = Path(__file__).with_name("solo.html").read_text()
    labels = {
        "TARGET": "recording" if raw else "processed recording",
        "NAME": "Original" if raw else "Reference",
        "OPTION": "Fourier approximation of this recording" if raw else "Unprocessed recording",
        "CONTROL": (
            "The Fourier control retains 256 complex bins per frame."
            if raw
            else "The reference attenuates brief spikes and estimated background before fitting. "
            "Choose the unprocessed recording to hear the effect of this step alone."
        ),
    }
    for key, value in labels.items():
        html = html.replace(f"@@{key}@@", value)
    pcm = np.rint(audio * 32767).astype("<i2")
    encoded = base64.b64encode(pcm.tobytes()).decode("ascii")
    dest.write_text(html.replace("@@PCM@@", encoded).replace("@@RATE@@", str(RATE)))


def run(*, raw=False):
    out = ROOT if raw else ROOT / "performance"
    out.mkdir(parents=True, exist_ok=True)
    source = SONGS / ANON / "tracks_normalized/01_ob.wav"
    x, r = sf.read(source, frames=8 * RATE)
    if r != RATE or x.ndim != 1 or len(x) != 8 * RATE:
        raise ValueError("Expected 8 seconds of mono oboe")
    with np.load(ROOT / "player.npz") as w:
        model = Profile("smooth", w["correction"], Profile("smooth", w["iowa"]))
    recorded = x
    if not raw:
        separated = separate(recorded, r)
        x = separated.performance
    hz = pitch(x)
    initial = analyze(x, hz)
    controls = player_controls(model, hz, initial)
    player = render(hz, controls, len(x))
    c, harmonic, history = refine(x, hz, initial)
    report = {
        "input_sha256": digest(source),
        "frames": len(hz),
        "samples": len(x),
        "steps": history,
        "player": loss(x, player),
        "harmonic": loss(x, harmonic),
    }
    state = {"frequencies": hz, "player": controls, "harmonics": c}
    if raw:
        for k in (16, 64, 256):
            idx, values = sparse(x, k)
            codec = decode(idx, values, len(x))
            report[f"fft{k}"] = loss(x, codec)
        state.update(indices=idx, values=values)
        comparison = codec
        names = ("original", "player", "harmonics", "sparse")
    else:
        report["capture"] = {
            "bursts_samples": separated.bursts,
            "quiet_frames": separated.quiet_frames,
            "residual_fraction": float(
                separated.residual @ separated.residual / (recorded @ recorded)
            ),
        }
        report["raw_diagnostic"] = {
            "player": loss(recorded, player),
            "harmonic": loss(recorded, harmonic),
        }
        comparison = recorded
        names = ("reference", "player", "harmonics", "original")
    np.savez_compressed(out / "controls.npz", **state)
    with np.load(out / "controls.npz") as replay:
        for name, y in (("player", player), ("harmonics", harmonic)):
            np.testing.assert_array_equal(render(replay["frequencies"], replay[name], len(x)), y)
        if raw:
            np.testing.assert_array_equal(
                decode(replay["indices"], replay["values"], len(x)), codec
            )
    matched = level_match([x, player, harmonic, comparison])
    for name, y in zip(names, matched, strict=True):
        sf.write(out / f"{name}.wav", y, RATE, subtype="PCM_24")
    dump(out / "reconstruction.json", report)
    for name, metrics in report.items():
        if isinstance(metrics, dict):
            print(name, metrics)
    listening_page(matched, out / "listen.html", raw=raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", action="store_true", help="Reproduce the original raw waveform and Fourier study"
    )
    run(raw=parser.parse_args().raw)
