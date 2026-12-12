"""Small transfer test on three public catalogue previews. Never mix preview audio into renders."""

import json
import subprocess
from pathlib import Path

import soundfile as sf

from .analysis import CACHE

IDS = (579146160, 579149036, 1275600554)
ROOT = Path("data/transfer")
WORK = CACHE / "transfer"


def fetch():
    ROOT.mkdir(exist_ok=True, parents=True)
    records = []
    for track in IDS:
        meta = json.loads(
            subprocess.check_output(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    f"https://itunes.apple.com/lookup?id={track}&country=US",
                ]
            )
        )["results"][0]
        if meta["artistName"] != "Metallica" or meta["trackId"] != track:
            raise ValueError(track)
        content = subprocess.check_output(["curl", "-fsSL", "--retry", "2", meta["previewUrl"]])
        path = ROOT / f"{track}.wav"
        # Use the first 30 s of the provider's excerpt.
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                "pipe:0",
                "-t",
                "30",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "pcm_f32le",
                path,
            ],
            input=content,
            check=True,
        )
        records.append(
            {
                "id": track,
                "name": meta["trackName"],
                "album": meta["collectionName"],
                "source": meta["trackViewUrl"],
                "seconds": sf.info(path).duration,
            }
        )
        print(records[-1], flush=True)
    (ROOT / "records.json").write_text(json.dumps(records, indent=2))


def listen():
    from orchestra.listen import Listener

    WORK.mkdir(exist_ok=True, parents=True)
    listener = Listener()
    for i in IDS:
        listener.extract(ROOT / f"{i}.wav", WORK / f"{i}.npz")


if __name__ == "__main__":
    fetch()
    listen()
