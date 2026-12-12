"""Write an offline, synchronized, four-stem player. Only local outputs contain audio."""

import base64
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .wind_gestures import OUT, RATE


def page(out):
    tracks = []
    plots = []
    length = None
    for name in ("baseline", "breath", "attack", "action"):
        path = out / (name + ".wav")
        x, sr = sf.read(path)
        if (
            sr != RATE
            or x.ndim != 2
            or x.shape[1] != 2
            or (length is not None and length != len(x))
        ):
            raise ValueError("Mismatched stereo rendering")
        length = len(x)
        if name != "baseline":
            peaks = np.array([np.max(abs(section)) for section in np.array_split(x, 700)])
            plots.append(np.rint(14 * np.sqrt(peaks / max(1e-8, peaks.max()))).astype(int).tolist())
        encoded = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "192k" if name == "baseline" else "112k",
                "-f",
                "mp3",
                "-",
            ]
        )
        tracks.append(base64.b64encode(encoded).decode("ascii"))
    src = Path(__file__).with_name("gestures.html").read_text()
    html = (
        src.replace("@@MEDIA@@", json.dumps(tracks))
        .replace("@@PLOTS@@", json.dumps(plots))
        .replace("@@DURATION@@", str(length / RATE))
    )
    (out / "listen.html").write_text(html)


if __name__ == "__main__":
    page(OUT)
