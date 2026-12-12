"""Pack a portable offline audition desk using only virtual stems for the mix."""

import base64
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .analysis import CACHE, OUT
from .desk import Console
from .mix import target
from .tracks import ROOT, SESSIONS
from .wave import DEVICE, tensor

INDEX = ["mahler-I", "mahler-IV", "mahler-V", "579146160", "579149036", "1275600554"]
LABELS = {"mahler-I": "I · Allegro maestoso", "mahler-IV": "IV · Urlicht", "mahler-V": "V · Finale"}
AUDIO = CACHE / "studio-clips"


def encode(x):
    proc = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            "48000",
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
        input=np.ascontiguousarray(x.T, dtype="float32").tobytes(),
        capture_output=True,
        check=True,
    )
    return base64.b64encode(proc.stdout).decode()


@torch.no_grad()
def session(folder, lookup):
    key = folder.name
    meta = json.loads((folder / "tracks.json").read_text())
    x = tensor(np.load(folder / "performance.npy"))
    cfg = json.loads((folder / "performance-settings.json").read_text())
    scores = json.loads((folder / "performance-experiment.json").read_text())
    desk = Console(meta["names"], DEVICE, cfg)
    stems = desk(x, stems=True).cpu().numpy()
    labels = meta["names"] + ["Room", "Echo"]
    # Drop only truly silent returns, leaving the dry post-fader channels.
    active = [j for j in range(len(stems)) if np.max(abs(stems[j])) > 1.0e-7]
    stems = stems[active]
    labels = [labels[j] for j in active]
    modes = {
        "Notes": sf.read(folder / "notes.wav", dtype="float32")[0].T,
        "Pre-desk": x.sum(0).cpu().numpy(),
    }
    if meta["mode"] == "orchestra":
        i, t = meta["source"].split("-")
        start = round(float(t) * 48000)
        modes["Album synth"] = sf.read(
            OUT / i / "console.wav", start=start, frames=x.shape[-1], dtype="float32"
        )[0].T
        modes["Concert"] = target(meta).cpu().numpy()
        name = LABELS[key]
        sub = "Gustav Mahler   /   Symphony No. 2"
        origin = f"Track {i} at {int(t) // 60}:{int(t) % 60:02}"
        url = "https://archive.org/details/dupageso-2004-05-22"
    else:
        song = lookup[key]
        name = song["name"]
        sub = "Metallica   /   " + song["album"].split(" (")[0]
        origin = "Preview study"
        url = song["source"]
    volume = 0.77 / max(
        float(np.max(abs(stems))),
        float(np.max(abs(stems.sum(0)))),
        *(float(np.max(abs(y))) for y in modes.values()),
    )
    clip_list = [*modes.values(), *stems]
    with ThreadPoolExecutor(5) as pool:
        data = list(pool.map(encode, [a * volume for a in clip_list]))
    # Display values based on the unencoded fitted mix.
    mono = stems.sum(0)
    wave = np.array([np.max(abs(a)) for a in np.array_split(mono, 480, axis=1)])
    return {
        "name": name,
        "sub": sub,
        "origin": origin,
        "url": url,
        "id": key,
        "names": labels,
        "duration": meta["length"] / 48000,
        "waveform": (wave / wave.max()).round(4).tolist(),
        "modes": list(modes.keys()),
        "gain": volume,
        "settings": cfg,
        "loss": {k: v["test"][0] for k, v in scores.items()},
        "audio": data,
    }


def build():
    torch.set_num_threads(3)
    AUDIO.mkdir(exist_ok=True, parents=True)
    lookup = {str(v["id"]): v for v in json.loads((ROOT / "records.json").read_text())}
    for key in INDEX:
        data = session(SESSIONS / key, lookup)
        (AUDIO / f"{key}.json").write_text(json.dumps(data))
        print(key, data["names"], flush=True)


def pack():
    data = ",".join((AUDIO / f"{key}.json").read_text() for key in INDEX)
    code = Path("inverse/desk.html").read_text().replace("/*STUDIES*/", data)
    (OUT / "Listening-desk.html").write_text(code)


if __name__ == "__main__":
    import sys

    if "--pack" not in sys.argv:
        build()
    if "--assets" not in sys.argv:
        pack()
