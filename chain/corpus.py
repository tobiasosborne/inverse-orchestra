"""One compact format for every training recording.

    python -m chain.corpus build        # from the archives under CHAIN_SOURCE
    python -m chain.corpus list

Each clip is mono 24 kHz with pitch, level, voicing and notes measured by chain.analysis.
Players in HELD_OUT never reach pretraining. See README.md for where the archives come from.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .analysis import loudness, segment, track_f0
from .signal import FPS, HOP, SR, Notes, Signal

HOME = Path(os.environ.get("CHAIN_CORPUS", "data/chain/corpus"))
SOURCES = [
    Path(p)
    for p in os.environ.get(
        "CHAIN_SOURCE", "data/chain/source:/mnt/inverse-orchestra/source"
    ).split(":")
]
# One person, every instrument they play. The bench adapts to these.
HELD_OUT = ("cb01", "cb05", "aalto-oboe", "aalto-violin")
BRICKS = {
    "tp": "trumpet", "fh": "flugelhorn", "fho": "horn", "bar": "baritone horn", "tb": "trombone",
    "tba": "tuba", "as": "alto sax", "bs": "baritone sax", "cl": "clarinet", "bcl": "bass clarinet",
    "fl": "flute", "ob": "oboe", "eh": "english horn",
}  # fmt: skip


@dataclass
class Clip:
    id: str
    player: str
    instrument: str
    source: str
    piece: str
    audio: np.ndarray  # int16
    f0: np.ndarray
    loudness: np.ndarray
    voicing: np.ndarray
    notes: np.ndarray  # onset, offset, pitch, level

    @property
    def seconds(self):
        return len(self.audio) / SR

    def signal(self, start=0.0, seconds=None, player=None):
        """Controls and notes for a window, plus its audio as (1, 1, samples)."""
        a = round(start * FPS)
        n = len(self.f0) - a if seconds is None else round(seconds * FPS)
        if a < 0 or a + n > len(self.f0):
            raise ValueError("Window lies outside the clip")
        rows = self.notes[(self.notes[:, 1] > a / FPS) & (self.notes[:, 0] < (a + n) / FPS)]
        if not len(rows):
            rows = np.array([[0, 0, 60, -80]], np.float32)
        cols = torch.tensor(rows.T.copy())[:, None]
        notes = Notes(
            cols[0] - a / FPS, cols[1] - a / FPS, cols[2], cols[3], (cols[3] > -79).float()
        )

        def take(x):
            return torch.tensor(x[a : a + n].astype(np.float32))[None]

        audio = torch.tensor(self.audio[a * HOP : (a + n) * HOP].astype(np.float32) / 32768)
        s = Signal(
            notes=notes,
            f0=take(self.f0),
            loudness=take(self.loudness),
            voicing=take(self.voicing),
            player=None if player is None else torch.tensor([player]),
            extra={"frames": n},
        )
        return s, audio[None, None]


def peak_level(x, sr):
    """Level in dB that the loudest twentieth of the playing exceeds."""
    n = sr // 50
    power = np.square(x[: len(x) // n * n].reshape(-1, n)).mean(1)
    return 10 * np.log10(np.percentile(power, 95) + 1e-12)


def measure(x, sr, notes=None, gain_db=None):
    """Resample to 24 kHz mono, bring loud passages to -18 dB, and measure the controls.

    Give gain_db when several clips were recorded at one fixed gain, so soft stays soft.
    """
    from math import gcd

    from scipy.signal import resample_poly

    x = x.mean(1) if x.ndim == 2 else x
    g = gcd(SR, sr)
    x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    x = x[: len(x) // HOP * HOP]
    where = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.tensor(x, device=where)
    gain = 10 ** ((-18 - peak_level(x, SR) if gain_db is None else gain_db) / 20)
    gain = min(gain, 0.97 / max(1e-6, np.abs(x).max()))
    t = t * gain
    level = loudness(t[None])[0].cpu().numpy()
    f0, voicing = track_f0(t)
    found = segment(f0, voicing, level)
    if notes is not None:  # trust annotated times where the annotated pitch is what we hear
        midi = 69 + 12 * np.log2(f0 / 440)
        rows = []
        for on, off, pitch in notes:
            a, b = round(on * FPS), min(len(f0), round(off * FPS))
            if b - a < 5:
                continue
            rows.append((on, off, pitch, np.percentile(level[a:b], 75), np.median(midi[a:b])))
        rows = np.array(rows, np.float32).reshape(-1, 5)
        if len(rows) and np.mean(np.abs(rows[:, 2] - rows[:, 4]) < 0.7) > 0.9:
            found = rows[:, [0, 1, 4, 3]]
    return {
        "audio": (t.cpu().numpy() * 32767).astype(np.int16),
        "f0": f0.astype(np.float32),
        "loudness": level.astype(np.float32),
        "voicing": voicing.astype(np.float32),
        "notes": found.astype(np.float32),
    }


def _find(*names):
    for root in SOURCES:
        for name in names:
            if (root / name).exists():
                return root / name
    return None


def bricks():
    """ChoraleBricks 1.0.1, CC BY 4.0: eleven wind players, isolated."""
    import soundfile as sf

    root = _find("cb/01_AudioAndAnnotations")
    if root is None:
        return
    text = (root / "metadata_tracks.csv").read_text(encoding="utf-8-sig")
    for r in csv.DictReader(text.splitlines(), delimiter=";"):
        who = f"cb{int(r['performer'].split('_')[1]):02d}"
        song = root / r["song_id"]
        x, sr = sf.read(song / "tracks" / r["path_audio"], dtype="float32")
        rows = []
        for line in (song / "annotations" / r["path_notes"]).read_text().splitlines()[1:]:
            v = line.split(",")
            if len(v) >= 3 and v[0]:
                rows.append(
                    (float(v[0]), float(v[0]) + float(v[2]), 69 + 12 * np.log2(float(v[1]) / 440))
                )
        instrument = BRICKS[r["instrument"]]
        piece = r["song_id"].split("_")[1]
        yield f"{who}-{instrument}", instrument, f"{piece}-{r['voice']}", x, sr, rows


def aalto():
    """PHENICX-Anechoic, CC BY-NC-SA 3.0: an orchestra recorded one player at a time without a room."""
    import soundfile as sf

    root = _find("PHENICX-Anechoic")
    for f in sorted((root / "audio").glob("*/*.wav")) if root else ():
        instrument = f.stem.rstrip("0123456789")
        x, sr = sf.read(f, dtype="float32")
        name = {"doublebass": "double bass"}.get(instrument, instrument)
        yield f"aalto-{name}", name, f"{f.parent.name}-{f.stem}", x, sr, None


def tinysol():
    """TinySOL, CC BY 4.0: single notes. Joined per instrument and dynamic with short rests."""
    import soundfile as sf

    path = _find("TinySOL.tar.gz") or Path("runs/library/external/TinySOL.tar.gz")
    if not path.exists():
        return
    groups = {}
    with tarfile.open(path) as tar:
        for m in tar:
            if not m.name.endswith(".wav"):
                continue
            family, dynamic = Path(m.name).parts[-3], Path(m.name).stem.split("-")[3]
            instrument = Path(m.name).parts[-3].replace("_", " ").lower()
            if "accordion" in family.lower():
                continue
            x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
            x = x[: 4 * sr] if x.ndim == 1 else x[: 4 * sr, 0]
            x[-sr // 50 :] *= np.linspace(1, 0, sr // 50)
            groups.setdefault((instrument, dynamic, sr), []).append(
                np.append(x, np.zeros(sr // 4, np.float32))
            )
    for (instrument, dynamic, sr), xs in sorted(groups.items()):
        yield f"sol-{instrument}", instrument, dynamic, np.concatenate(xs), sr, None


READERS = {"choralebricks": bricks, "aalto": aalto, "tinysol": tinysol}
FIXED_GAIN = ("aalto", "tinysol")  # one gain per player across all their clips


def build(*only):
    index = json.loads((HOME / "index.json").read_text()) if (HOME / "index.json").exists() else {}
    for source, reader in READERS.items():
        if only and source not in only:
            continue
        rows, gains = reader(), {}
        if source in FIXED_GAIN:
            rows = list(rows)
            for player, _, _, x, sr, _ in rows:
                gains[player] = min(gains.get(player, 99.0), -18 - peak_level(x, sr))
        for player, instrument, piece, x, sr, notes in rows:
            key = f"{player}/{piece}".replace(" ", "_")
            d = measure(x, sr, notes, gains.get(player))
            path = HOME / f"{key}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **d)
            index[key] = {
                "player": player, "instrument": instrument, "source": source, "piece": piece,
                "seconds": round(len(d["audio"]) / SR, 2),
                "active": round(float(d["voicing"].mean() * len(d["audio"]) / SR), 2),
                "notes": len(d["notes"]),
            }  # fmt: skip
            print(key, index[key]["seconds"], index[key]["active"], index[key]["notes"], flush=True)
        HOME.joinpath("index.json").write_text(json.dumps(index, indent=1, sort_keys=True))


def held_out(player):
    return any(player == h or player.startswith(h + "-") for h in HELD_OUT)


def read(key):
    meta = json.loads((HOME / "index.json").read_text())[key]
    with np.load(HOME / f"{key}.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return Clip(key, meta["player"], meta["instrument"], meta["source"], meta["piece"], **arrays)


class Corpus:
    """Pretraining material in memory. Held-out players are refused, not just skipped by default."""

    def __init__(self, sources=None, instruments=None, limit=None):
        index = json.loads((HOME / "index.json").read_text())
        keys = [
            k
            for k, m in index.items()
            if not held_out(m["player"])
            and (sources is None or m["source"] in sources)
            and (instruments is None or m["instrument"] in instruments)
            and m["active"] > 2
        ]
        self.clips = [read(k) for k in sorted(keys)[:limit]]
        self.players = sorted({c.player for c in self.clips})
        active = np.array([index[c.id]["active"] for c in self.clips])
        per = {p: sum(a for a, c in zip(active, self.clips) if c.player == p) for p in self.players}
        # Between equal time per player and equal time per second recorded.
        weight = np.array([a / per[c.player] ** 0.5 for a, c in zip(active, self.clips)])
        self.weight = weight / weight.sum()
        self.cover = [np.append(0, np.cumsum(c.voicing)) for c in self.clips]

    def window(self, rng, seconds=2.0, activity=0.5):
        n = round(seconds * FPS)
        while True:
            i = rng.choice(len(self.clips), p=self.weight)
            clip, cover = self.clips[i], self.cover[i]
            if len(clip.f0) <= n:
                continue
            a = rng.integers(0, len(clip.f0) - n)
            if cover[a + n] - cover[a] >= activity * n:
                return clip.signal(a / FPS, seconds, self.players.index(clip.player))

    def batch(self, rng, size=16, seconds=2.0, device="cpu"):
        from .fit import stack

        pairs = [self.window(rng, seconds) for _ in range(size)]
        return stack([s for s, _ in pairs]).to(device), torch.cat([x for _, x in pairs]).to(device)


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build(*sys.argv[2:])
    else:
        table = {}
        for m in json.loads((HOME / "index.json").read_text()).values():
            row = table.setdefault(m["player"], [m["source"], 0, 0.0, 0.0])
            row[1] += 1
            row[2] += m["seconds"]
            row[3] += m["active"]
        for who, (source, clips, seconds, active) in sorted(table.items()):
            mark = "held out" if held_out(who) else ""
            print(
                f"{who:24}{source:16}{clips:4} clips {seconds / 60:6.1f} min, {active / 60:6.1f} sounding  {mark}"
            )
