"""Pitch-conditioned, normalized templates from the public procedural instruments."""

import numpy as np

from orchestra.parts import PARTS

from .acoustic import HARMONICS


def templates():
    # Only training needs the playback backends. Persist this small table in the listener.
    from experiments.cantabile import Cantabile
    from experiments.colours.modal import MODES, Drums
    from experiments.library import Library, Note, Player
    from experiments.library.features import hz

    wind = Library("runs/colours/bank/pitched.npz")
    voice = Cantabile()
    drums = Drums("runs/colours/bank/drums.npz")
    table = np.zeros((128, len(PARTS), 5, len(HARMONICS)), np.float32)
    for k, item in enumerate(PARTS):
        for pitch in range(item.low, item.high + 1):
            if item.name in wind.instruments:
                for j, v in enumerate((48, 78, 108)):
                    _, energy = wind.template(item.name, pitch, v)
                    table[pitch, k, j, : min(14, len(energy))] = np.sqrt(energy[:14])
                for j in (3, 4):
                    plucked = k in (8, 9, 10, 11) and j == 4
                    _, energy = wind.template(
                        item.name, pitch, 76, phase="attack", pizzicato=plucked
                    )
                    table[pitch, k, j, : min(14, len(energy))] = np.sqrt(energy[:14])
            if k in (12, 13):
                for j, vowel in enumerate("aeiou"):
                    _, energy = voice.template("A" if k == 12 else "T", pitch, vowel)
                    table[pitch, k, j, : min(14, len(energy))] = np.sqrt(energy[:14])
            if k == 7:
                profile = drums.response(Note("probe", pitch, 0.0, 1.0), Player("Timpani"))
                ratios = profile.frequencies / hz(pitch)
                match = np.exp(
                    -0.5 * ((ratios[:, None] - HARMONICS[None]) / (0.025 * HARMONICS[None])) ** 2
                )
                pressure = 10 ** (profile.amplitude_db[:5, :MODES] / 20)
                table[pitch, k] = pressure @ match
            if k in (19, 20):
                table[pitch, k, :, :14] = np.arange(1, 15) ** -1.6
    return table / np.maximum(np.linalg.norm(table, axis=3, keepdims=True), 1e-8)


def compare(meta, harmonic, table):
    observed = np.expm1(harmonic[:, :68].reshape(-1, 4, 17)) / 30.0
    template = table[meta[:, 2].astype(int)]
    errors = []
    for i in (0, 1, 2):
        x = observed[:, i]
        cosine = np.einsum("nkch,nh->nkc", template, x)
        score = cosine.max(2)
        errors.append(score)
    # Include log contrasts, less dominated by a single partial.
    smooth = np.log1p(40 * template)
    x = np.log1p(40 * observed[:, 2])
    similarity = np.einsum("nkvh,nh->nkv", smooth, x)
    similarity /= np.maximum(
        1e-7, np.linalg.norm(smooth, axis=-1) * np.linalg.norm(x, axis=1)[:, None, None]
    )
    errors.append(similarity.max(2))
    return np.column_stack(errors)
