"""Listen from each channel and at two playback speeds on one absolute time axis."""

import shutil
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import soxr

from experiments.provenance import file_sha256
from experiments.provenance.cache import AudioCache, CacheKey

RATE = 16000
WINDOW = 120
MARGIN = 10
SEAM = 0.12
KEYS = ("meta", "prob", "hidden", "emb", "shape", "repair")


@dataclass(frozen=True)
class View:
    name: str
    channel: int | None = None
    semitones: int = 0


PRIMARY = View("mix")
STEREO = (View("left", 0), View("right", 1))
SHIFTS = (View("down", semitones=-2), View("up", semitones=2))
VIEWS = (PRIMARY, *STEREO, *SHIFTS)


def map_back(raw, steps, origin, begin, end, seconds):
    """The detector has already inverted the playback rate for seconds only."""
    a = raw["meta"].copy()
    a[:, :2] += origin
    a[:, 2] -= steps
    keep = (a[:, 0] >= begin) & (a[:, 0] < end) & (a[:, 2] >= 21) & (a[:, 2] <= 108)
    a[:, 1] = np.minimum(a[:, 1], seconds)
    keep &= a[:, 1] > a[:, 0]
    return {k: (a if k == "meta" else raw[k])[keep] for k in KEYS}


def stitch(rows):
    """Match the two detector views of each seam once per pitch and onset.

    Preserve unmatched attacks near the boundary and resolve a duplicate
    across the two overlapping views by confidence. Never suppress two
    attacks from the same observation.
    """
    out = {k: np.concatenate([r[k] for r in rows]) for k in KEYS}
    starts, _, pitches = out["meta"][:, :3].T
    keep = np.ones(len(starts), bool)
    ends = np.r_[0, np.cumsum([len(r["meta"]) for r in rows])]
    for i in range(1, len(rows)):
        at = i * WINDOW
        left = np.arange(ends[i - 1], ends[i])
        right = np.arange(ends[i], ends[i + 1])
        left = left[starts[left] >= at - SEAM - 0.065]
        right = right[starts[right] <= at + SEAM + 0.065]
        pairs = sorted(
            (abs(float(starts[a] - starts[b])), a, b)
            for a in left
            for b in right
            if pitches[a] == pitches[b] and abs(starts[a] - starts[b]) <= 0.065
        )
        matched = set()
        for _, a, b in pairs:
            if a in matched or b in matched:
                continue
            matched.update((a, b))
            weak = min((a, b), key=lambda j: (out["repair"][j], out["meta"][j, 4]))
            keep[weak] = False
    order = np.flatnonzero(keep)
    order = order[np.argsort(starts[order], kind="stable")]
    return {k: v[order] for k, v in out.items()}


def alternate(listener, path, main, view):
    if view == PRIMARY:
        raise ValueError("The mixture establishes the reference clock")
    rows = []
    empty = {k: main[k][:0] for k in KEYS}
    # One tuning estimate from the whole mixture. The only other changes are a
    # channel selection or an exact semitone interval in acoustic coordinates.
    playback = 2 ** (view.semitones / 12) * float(main["tuning"][-1])
    with sf.SoundFile(path) as file:
        rate = file.samplerate
        seconds = len(file) / rate
        for start in range(0, len(file), WINDOW * rate):
            end = min(start + WINDOW * rate, len(file))
            lead = max(0, start - rate * MARGIN)
            last = min(len(file), end + rate * MARGIN)
            file.seek(lead)
            raw = file.read(last - lead, dtype="float32", always_2d=True)
            if view.channel is not None and (
                raw.shape[1] < 2 or np.array_equal(raw[:, 0], raw[:, 1])
            ):
                # Mono and duplicated mono supply no independent stereo evidence.
                rows.append(empty)
                continue
            signal = raw.mean(1) if view.channel is None else raw[:, view.channel]
            y = soxr.resample(signal, rate, RATE)
            # Include silence on both sides to avoid deleting attacks at sample zero.
            audio = np.pad(y, (RATE, RATE))
            found = listener.pitched(audio, (playback,))
            rows.append(
                map_back(
                    found,
                    view.semitones,
                    lead / rate - 1,
                    max(0, start / rate - SEAM),
                    min(seconds, end / rate + SEAM),
                    seconds,
                )
                if found
                else empty
            )
    out = stitch(rows) if rows else empty
    return {
        **out,
        "sha256": main["sha256"],
        "instruments": main["instruments"],
        "seconds": main["seconds"],
        "tuning": main["tuning"],
    }


class Views:
    """Immutable acoustic evidence bound to each waveform, model bundle and version."""

    def __init__(self, root=Path("."), directory=Path("runs/sections/acoustic"), views=VIEWS):
        self.banks = {}
        model_list = Path("scripts/models.sha256")
        weights = [
            s.split(maxsplit=1)[1] for s in (root / model_list).read_text().splitlines() if s
        ]
        software = {k: version(k) for k in ("torch", "soxr", "soundfile", "dettato", "beat-this")}
        for view in views:
            self.banks[view] = AudioCache(
                root,
                directory,
                source=["orchestra/listen.py", Path(__file__), model_list],
                weights=weights,
                schema="instrument-views/2",
                settings={
                    **software,
                    "view": view.name,
                    "channel": view.channel,
                    "semitones": view.semitones,
                },
            )

    def key(self, view, sha256):
        return CacheKey(sha256, self.banks[view].bundle_sha256)

    def path(self, view, sha256):
        return self.banks[view].path(self.key(view, sha256))

    def load(self, view, sha256):
        arrays = self.banks[view].load(self.key(view, sha256))
        if arrays is None:
            raise FileNotFoundError(self.path(view, sha256))
        if str(arrays["sha256"]) != sha256:
            raise ValueError("Acoustic evidence belongs to another recording")
        return arrays

    def observe(self, wav, listener):
        primary = self.banks[PRIMARY]
        key = primary.key(wav)
        # Decode a private byte snapshot. A concurrent path replacement
        # can never pair audio B with audio A's content address.
        with TemporaryDirectory() as work:
            snapshot = Path(work) / ("take" + Path(wav).suffix)
            shutil.copyfile(wav, snapshot)
            if file_sha256(snapshot) != key.audio_sha256:
                raise ValueError("Audio changed before inference")
            main = primary.load(key)
            pending = []
            if main is None:
                tmp = Path(work) / "notes.npz"
                listener.extract(snapshot, tmp)
                with np.load(tmp) as z:
                    main = dict(z)
                pending.append((primary, key, main))
            if str(main["sha256"]) != key.audio_sha256:
                raise ValueError("Mismatched cache record")
            for view, bank in self.banks.items():
                dest = self.key(view, key.audio_sha256)
                if view != PRIMARY and bank.load(dest) is None:
                    pending.append((bank, dest, alternate(listener, snapshot, main, view)))
            if file_sha256(snapshot) != key.audio_sha256 or primary.key(wav) != key:
                raise ValueError("Audio changed during inference")
            for bank, dest, arrays in pending:
                bank.store(dest, arrays)
        return key.audio_sha256
