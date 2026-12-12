"""Listen from each channel and at two playback speeds on one absolute time axis."""

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import soxr

from experiments.provenance.cache import AudioCache, CacheKey

RATE = 16000
WINDOW = 120
MARGIN = 10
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


def alternate(listener, path, main, view):
    if view == PRIMARY:
        raise ValueError("The mixture establishes the reference clock")
    rows = []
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
            signal = (
                raw.mean(1) if view.channel is None else raw[:, min(view.channel, raw.shape[1] - 1)]
            )
            y = soxr.resample(signal, rate, RATE)
            # Include silence on both sides to avoid deleting attacks at sample zero.
            audio = np.pad(y, (RATE, RATE))
            found = listener.pitched(audio, (playback,))
            if found:
                rows.append(
                    map_back(
                        found, view.semitones, lead / rate - 1, start / rate, end / rate, seconds
                    )
                )
    out = {k: np.concatenate([r[k] for r in rows]) if rows else main[k][:0] for k in KEYS}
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
                schema="instrument-views/1",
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
        main = primary.load(key)
        if main is None:
            with TemporaryDirectory() as work:
                tmp = Path(work) / "notes.npz"
                listener.extract(wav, tmp)
                with np.load(tmp) as z:
                    main = dict(z)
            if str(main["sha256"]) != key.audio_sha256:
                raise ValueError("Audio changed during inference")
            primary.store(key, main)
        if str(main["sha256"]) != key.audio_sha256:
            raise ValueError("Mismatched cache record")
        for view, bank in self.banks.items():
            dest = self.key(view, key.audio_sha256)
            if view != PRIMARY and not bank.path(dest).exists():
                bank.store(dest, alternate(listener, wav, main, view))
        if primary.key(wav) != key:
            raise ValueError("Changed audio")
        return key.audio_sha256
