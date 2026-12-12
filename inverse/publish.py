"""Listening masters with common headroom and movement navigation."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

from scripts.mahler import SUBTITLES

from .analysis import OUT

CREDIT = "Synthetic reconstruction from the DuPage Symphony Orchestra with soloists and chorus, conducted by Barbara Schubert. Wheaton, 22 May 2004. Recorded by Eric Pancer."
TITLE = "Mahler II • Synthetic reconstruction"


def publish():
    folders = [OUT / str(i) for i in range(1, 6)]
    items = [json.loads((d / "master.json").read_text()) for d in folders]

    def peak(folder):
        with sf.SoundFile(folder / "console.wav") as audio:
            return max(
                float(np.max(abs(b))) for b in audio.blocks(blocksize=1_048_576, dtype="float32")
            )

    gain = 0.84 / max(peak(folder) for folder in folders)

    def encode(i):
        d = folders[i]
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                d / "console.wav",
                "-filter:a",
                f"volume={gain:.12f}",
                "-sample_fmt",
                "s32",
                "-c:a",
                "flac",
                "-compression_level",
                "5",
                "-metadata",
                "album=" + TITLE,
                "-metadata",
                "title=" + SUBTITLES[i],
                "-metadata",
                "comment=" + CREDIT,
                "-metadata",
                f"track={i + 1}",
                "-metadata",
                "artist=Virtual orchestra",
                d / "reconstruction.flac",
            ],
            check=True,
        )

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(encode, range(5)))
    playlist = ["#EXTM3U"]
    text = [";FFMETADATA1", f"title={TITLE}", "artist=Virtual orchestra", f"comment={CREDIT}"]
    elapsed = 0
    for i, m in enumerate(items):
        assert m["rate"] == 48000
        text.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/48000",
                f"START={elapsed}",
                f"END={elapsed + m['frames']}",
                f"title={SUBTITLES[i]}",
            ]
        )
        elapsed += m["frames"]
        playlist.extend(
            [f"#EXTINF:{m['frames'] / 48000:.3f},{SUBTITLES[i]}", f"{i + 1}/reconstruction.flac"]
        )
    (OUT / "album.m3u8").write_text("\n".join(playlist) + "\n")
    (OUT / "chapters.txt").write_text("\n".join(text) + "\n")
    (OUT / "album.ffconcat").write_text(
        "ffconcat version 1.0\n" + "".join(f"file '{i}/reconstruction.flac'\n" for i in range(1, 6))
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            OUT / "album.ffconcat",
            "-f",
            "ffmetadata",
            "-i",
            OUT / "chapters.txt",
            "-map",
            "0:a",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "224k",
            "-id3v2_version",
            "3",
            OUT / "Mahler-II-synthetic.mp3",
        ],
        check=True,
    )
    (OUT / "listening.json").write_text(
        json.dumps({"gain": gain, "frames": elapsed, "rate": 48000, "credit": CREDIT}, indent=2)
    )
    print("gain", gain, "seconds", elapsed / 48000, flush=True)


if __name__ == "__main__":
    publish()
