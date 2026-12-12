"""Build a self-contained, synchronized old/new violin audition and diagnostic charts."""

import base64
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .bow_phrase import OUT


def media(folder):
    tracks = []
    length = None
    for name in ("piano", "old-solo", "new-solo"):
        wav = folder / (name + ".wav")
        info = sf.info(wav)
        if info.channels != 2 or info.samplerate != 44100 or length not in (info.frames, None):
            raise ValueError("Unaligned violin comparison")
        length = info.frames
        encoded = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(wav),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "160k",
                "-f",
                "mp3",
                "-",
            ]
        )
        tracks.append(base64.b64encode(encoded).decode("ascii"))
    return tracks, length / 44100


def experiment_results():
    quartet = Path("outputs/clock/round-1/results.json")
    duo = Path("outputs/duet/round-1/results.json")
    if not (quartet.is_file() and duo.is_file()):
        return None
    clock = json.loads(quartet.read_text())["all"]["methods"]
    pair = json.loads(duo.read_text())["overall"]
    return {
        "quartet": [
            100 * clock[m]["written_part"]["macro"] for m in ("baseline", "clock", "linked")
        ],
        "duet": [100 * pair[m]["player"]["mean"] for m in ("grouped", "direct", "fusion")],
        "unison": [pair[m]["unisons"]["correct"] for m in ("grouped", "direct", "fusion")],
        "written": 100 * pair["notation"]["written"]["mean"],
    }


def main():
    directory = OUT / "comparison"
    tracks, seconds = media(directory)
    with (OUT / "evaluation.json").open() as f:
        metrics = json.load(f)["means"]
    song = json.loads(Path("outputs/duet/night-ferry/night-ferry.json").read_text())
    phrase = [
        [
            row["part"],
            row["pitch"],
            round(row["start"], 3),
            round(row["hold"], 3),
            round(row["velocity"]),
        ]
        for row in song["events"]
    ]
    if not np.isclose(song["seconds"], seconds):
        raise ValueError("Performance times disagree")
    page = Path(__file__).with_name("bow.html").read_text()
    state = {
        "tracks": tracks,
        "seconds": seconds,
        "events": phrase,
        "metrics": metrics,
        "study": experiment_results(),
    }
    (directory / "listen.html").write_text(
        page.replace("@@DATA@@", json.dumps(state, separators=(",", ":")))
    )


if __name__ == "__main__":
    main()
