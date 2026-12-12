"""Generate an offline, synchronized, label-blind comparison of the three players."""

import base64
import json
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

from .transition_fit import RESULT
from .transition_play import DEST
from .transition_predict import ARMS


def media(folder, arms=ARMS):
    tracks = []
    with tempfile.TemporaryDirectory() as working:
        length = None
        for name in ("piano", *(k + "-solo" for k in arms)):
            wav = folder / (name + ".wav")
            info = sf.info(wav)
            if info.channels != 2 or info.samplerate != 44100 or length not in (info.frames, None):
                raise ValueError("Unaligned comparison")
            length = info.frames
            # A seekable MP3 output carries delay/padding metadata.
            out = Path(working) / (name + ".mp3")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(wav),
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    "160k",
                    str(out),
                ],
                check=True,
            )
            tracks.append(base64.b64encode(out.read_bytes()).decode("ascii"))
    return tracks, length / 44100


def page(folder, target=None):
    tracks, seconds = media(folder)
    report = json.loads((folder / "report.json").read_text())
    state = {
        "audio": tracks,
        "seconds": seconds,
        "melody": report["melody"],
        "joins": [j for j, _, _ in report["joins"]],
    }
    if target and target.exists():
        state["study"] = json.loads(target.read_text())["aggregate"]["all"]
    generate(folder, state)


def generate(folder, state):
    page = Path(__file__).with_name("transitions.html").read_text()
    (folder / "listen.html").write_text(
        page.replace("@@DATA@@", json.dumps(state, separators=(",", ":")))
    )


if __name__ == "__main__":
    page(DEST, RESULT / "test" / "results.json")
