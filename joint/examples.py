"""Audible one-site substitutions, without any further optimization."""

import base64
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from orchestra.parts import PARTS
from scripts.mahler import SUBTITLES

from .audio import replay
from .edits import alter
from .observations import OUT, TMP


def describe(row, unit):
    a, b, k, p = map(int, row[:4])
    label = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"][p % 12] + str(
        p // 12 - 1
    )
    return {"name": PARTS[k].name, "pitch": label, "duration": round((b - a) / 12 * 4 / unit, 3)}


def encode(x, sr):
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            "2",
            "-i",
            "-",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "160k",
            "-f",
            "mp3",
            "-",
        ],
        input=x.astype("f").tobytes(),
    )
    return base64.b64encode(data).decode()


def example(i):
    folder = OUT / "mahler" / i
    z = dict(np.load(folder / "posterior.npz"))
    a, b = z["before"], z["chosen"]
    r = z["rows"]
    eligible = np.flatnonzero((a >= 0) & (b >= 0) & np.any(r[a, :4] != r[b, :4], axis=1))
    idx = min(eligible, key=lambda j: z["changes"][j, 0])
    old, new = r[a[idx]], r[b[idx]]
    start = max(0.0, new[7] - 2.0)
    flac = folder / "performance.flac"
    sr = sf.info(flac).samplerate
    count = sr * 10
    lo = min(round(start * sr), sf.info(flac).frames - count)
    hi = lo + count

    def solo(row):
        def patch(controls):
            controls["amplitudes"][controls["site_ids"] != idx] = 0
            if row is not None:
                alter(controls, idx, row=row)

        wave, _ = replay(folder / "performance.npz", patch)
        return wave[lo:hi].copy()

    q = solo(new)
    p = solo(old)
    gain = json.loads((folder / "search.json").read_text())["playback_gain"]
    mix = sf.read(flac, dtype="float32", start=lo, frames=count)[0] / gain
    alt = mix - q + p
    x = sf.read(f"data/mahler/{i}.mp3", dtype="float32", start=lo, frames=count)[0]
    clips = [mix, alt, q, p, x]
    master = 0.8 / max(float(abs(w).max()) for w in clips)
    data = [encode(master * v, sr) for v in clips]
    assert np.max(abs(mix - alt)) > 1.0e-5
    draws = np.load(folder / "draws.npz")["samples"][:, idx]

    def support(row):
        return int(np.sum((draws >= 0) & np.all(r[draws, :4] == row[:4], axis=1)))

    info = {
        "movement": SUBTITLES[int(i) - 1],
        "index": int(idx),
        "start": lo / sr,
        "bar": int(np.searchsorted(z["bars"], new[0], side="right")),
        "seconds": float(new[7]),
        "gate": float(new[9]),
        "duration": float(new[8] - new[7]),
        "selected": describe(new, int(z["denominator"])),
        "other": describe(old, int(z["denominator"])),
        "votes": [support(new), support(old)],
        "total": len(draws),
        "audio_change": float(z["changes"][idx, 0]),
        "energy_change": float(z["changes"][idx, 1]),
    }
    print(info, flush=True)
    return dict(**info, audio=data)


def main():
    import sys

    for i in sys.argv[1:] or "41235":
        if i == "--pack":
            continue
        (TMP / f"eg{i}.json").write_text(json.dumps(example(i)))
    cases = [json.loads((TMP / f"eg{i}.json").read_text()) for i in "12345"]
    (OUT / "example-edits.json").write_text(
        json.dumps([{k: v for k, v in c.items() if k != "audio"} for c in cases], indent=2)
    )
    text = Path("joint/player.html").read_text().replace("/*STUDIES*/", json.dumps(cases))
    (OUT / "Hear-the-edits.html").write_text(text)


if __name__ == "__main__":
    main()
