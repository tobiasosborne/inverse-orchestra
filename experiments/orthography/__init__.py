"""Re-estimate printed key signatures. Note suggestions are a separate sidecar."""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from orchestra.parts import PERC
from symphony.engraving.pitch import STEPS, spell_concert
from symphony.score import Score

from .decode import infer, supported
from .evidence import Evidence
from .spelling import decode

FORMAT = "inverse-orchestra/orthography-1"


@dataclass(frozen=True)
class Model:
    profile: np.ndarray
    spelling: np.ndarray


def load(path, digest):
    """Read the local, data-only fitted model and check both sets of coefficients."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected orthography checkpoint")
    data = json.loads(raw)
    if data["format"] != FORMAT:
        raise ValueError("Unknown spelling model")
    model = Model(np.array(data["profile"], float), np.array(data["spelling"], float))
    for weights, shape in ((model.profile, (9, 12)), (model.spelling, (99,))):
        if weights.shape != shape or not np.isfinite(weights).all():
            raise ValueError("Invalid spelling coefficients")
        weights.setflags(write=False)
    return model


def rekey(score: Score, model: Model | None = None) -> Score:
    """Replace only bar fifths and mode. Retain the supplied reading if too sparse."""
    data = Evidence.from_score(score)
    if not supported(data):
        return score
    keys, modes = infer(data, None if model is None else model.profile)
    bars = tuple(
        replace(b, fifths=int(k), mode="minor" if mode else "major")
        for b, k, mode in zip(score.bars, keys, modes, strict=True)
    )
    return replace(score, bars=bars)


def propose(score: Score, model: Model):
    """Suggest (step, alteration, octave) per Score.notes entry, None for drums.

    Uses the supplied key path. This operation never alters the score or
    the existing MusicXML, MIDI and LilyPond writers.
    """
    data = Evidence.from_score(score)
    result = [None] * len(score.notes)
    if not len(data.notes):
        return tuple(result)
    keys = np.array([b.fifths for b in score.bars])
    modes = np.array([int(b.mode == "minor") for b in score.bars])
    steps, acc = decode(data, keys, modes, model.spelling)
    indices = [i for i, (_, a) in enumerate(score.rows()) if a.part != PERC]
    for i, step, alter in zip(indices, steps, acc, strict=True):
        pitch = score.attacks[score.notes[i].attack].pitch
        octave = (pitch - int(alter)) // 12 - 1
        if not 0 <= octave <= 9:
            bar, _ = score.locate(score.notes[i].start)
            result[i] = spell_concert(pitch, score.bars[bar].fifths, score.bars[bar].mode)
        else:
            result[i] = (STEPS[step], int(alter), octave)
    return tuple(result)
