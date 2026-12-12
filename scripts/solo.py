"""Generate local, level-matched comparisons of isolated oboe resyntheses."""

import base64
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.adaptation import digest, dump
from experiments.oboe import RATE, Profile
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


def listening_page(audio, dest):
    html = Path(__file__).with_name("solo.html").read_text()
    pcm = np.rint(audio * 32767).astype("<i2")
    encoded = base64.b64encode(pcm.tobytes()).decode("ascii")
    dest.write_text(html.replace("@@PCM@@", encoded).replace("@@RATE@@", str(RATE)))


def main():
    source = SONGS / ANON / "tracks_normalized/01_ob.wav"
    x, r = sf.read(source, frames=8 * RATE)
    if r != RATE or x.ndim != 1 or len(x) != 8 * RATE:
        raise ValueError("Expected 8 seconds of mono oboe")
    with np.load(ROOT / "player.npz") as w:
        model = Profile("smooth", w["correction"], Profile("smooth", w["iowa"]))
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
    for k in (16, 64, 256):
        idx, values = sparse(x, k)
        codec = decode(idx, values, len(x))
        report[f"fft{k}"] = loss(x, codec)
    np.savez_compressed(
        ROOT / "controls.npz",
        frequencies=hz,
        player=controls,
        harmonics=c,
        indices=idx,
        values=values,
    )
    with np.load(ROOT / "controls.npz") as replay:
        for name, y in (("player", player), ("harmonics", harmonic)):
            np.testing.assert_array_equal(render(replay["frequencies"], replay[name], len(x)), y)
        np.testing.assert_array_equal(decode(replay["indices"], replay["values"], len(x)), codec)
    matched = level_match([x, player, harmonic, codec])
    for name, y in zip(("original", "player", "harmonics", "sparse"), matched, strict=True):
        sf.write(ROOT / f"{name}.wav", y, RATE, subtype="PCM_24")
    dump(ROOT / "reconstruction.json", report)
    for name, metrics in report.items():
        if isinstance(metrics, dict):
            print(name, metrics)
    listening_page(matched, ROOT / "listen.html")


if __name__ == "__main__":
    main()
