"""Reconsider low-string assignments from anonymous sounding attacks and audio."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from experiments.provenance import file_sha256
from symphony.score import Attack, Chair

from .candidates import LOW, Inventory, inventory
from .line import select
from .model import load, matrix
from .wave import measure

__all__ = ["load", "revise"]


@dataclass(frozen=True)
class Evidence:
    attacks: tuple[Attack, ...]
    rows: Inventory
    wave: np.ndarray


def observe(audio_path, attacks, views=()):
    attacks = tuple(attacks)
    rows = inventory(attacks, views)
    return Evidence(attacks, rows, measure(audio_path, rows.meta, attacks))


def ordering(a):
    return a.start, a.pitch, a.chair


def decode(evidence, model, variant="full", *, edit="both"):
    """Read each line once and return the revised attacks plus an audit of edits."""
    if edit not in ("both", "add", "remove"):
        raise ValueError("Unknown edit mode")
    d = evidence.rows
    arm = "full" if variant in ("sparse", "shuffled") else variant
    wave = evidence.wave
    if variant == "shuffled":
        rng = np.random.default_rng(2655)
        permutation = np.arange(len(wave))
        bands = d.meta[:, 2] // 6
        for band in np.unique(bands):
            ix = np.flatnonzero(bands == band)
            permutation[ix] = rng.permutation(ix)
        wave = wave[permutation]
    x = matrix(d, wave, arm)
    kept = set()
    additions = []
    record = []
    for k, section in enumerate(LOW):
        posterior = model[arm][k].predict(x)
        chosen, affinity = select(d, k, posterior, variant)
        for i in chosen:
            owner = d.owners[i, k]
            if owner >= 0:
                kept.add(int(owner))
                continue
            if edit == "remove":
                continue
            t, b, p = d.meta[i]
            if edit == "add" and any(
                abs(a.start - t) < 0.067 and a.part == section and a.pitch == p
                for a in evidence.attacks
            ):
                continue
            index = int(d.anchor[i])
            anchor = evidence.attacks[index] if index >= 0 else None
            same = anchor and anchor.pitch == p
            origin = "observed" if same else "octave" if anchor else "alternate"
            event = Attack(
                float(t),
                float(b),
                int(p),
                Chair(section),
                anchor.velocity if anchor else 70,
                float(posterior[i]),
                float(affinity[i]),
                anchor.source if same else -1,
            )
            additions.append(event)
            record.append(
                {
                    "section": section,
                    "start": float(t),
                    "pitch": int(p),
                    "anchor": index,
                    "origin": origin,
                    "probability": float(posterior[i]),
                    "support": float(affinity[i]),
                }
            )
    # Do not silently merge already identified players at a unison.
    unisons = Counter((a.part, a.pitch, a.start) for a in evidence.attacks)
    removed = []
    output = list(additions)
    for j, a in enumerate(evidence.attacks):
        if (
            edit != "add"
            and a.part in LOW
            and j not in kept
            and unisons[a.part, a.pitch, a.start] == 1
        ):
            removed.append(j)
        else:
            output.append(a)
    return tuple(sorted(output, key=ordering)), {"added": record, "removed": removed}


def revise(audio_path, attacks, model, *, views=None):
    """Retain non-string attacks and any accepted original notes exactly.

    Supply verified acoustic blocks in experiments.sections.views.VIEWS order
    for the full reading. Omitting them selects a separately fitted control.
    """
    if views is None:
        return decode(observe(audio_path, attacks), model, "standalone")[0]
    from experiments.sections.views import VIEWS, Views

    key = file_sha256(audio_path)
    blocks = tuple(views.load(v, key) for v in VIEWS) if isinstance(views, Views) else tuple(views)
    if len(blocks) != len(VIEWS) or any(str(block["sha256"]) != key for block in blocks):
        raise ValueError("Supply the five acoustic views of the same recording")
    return decode(observe(audio_path, attacks, blocks), model)[0]
