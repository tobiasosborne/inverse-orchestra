"""Fit a dry voice and make all predictions without access to the transfer media."""

import json

import numpy as np

from .features import VERSION
from .profile import ARMS, fit, local_weights


def folds(p, d):
    for k in range(12):
        yield f"class_{k:02}", p % 12 == k
    yield "low", p < p.min() + 6
    yield "high", p > p.max() - 6
    for level, name in enumerate(("pp", "mf", "ff"), -1):
        yield name, d == level


def held_predictions(notes):
    """Rows are grouped by instrument before this function. Do not retain evaluation shapes."""
    p, d, a = notes.pitch, notes.dynamic, notes.shape
    result = {}
    for key, test in folds(p, d):
        if not test.any() or test.all():
            raise ValueError(f"Unpopulated split {key}")
        train = (p[~test], d[~test], a[~test])
        result[key + "_rows"] = np.flatnonzero(test)
        result[key] = np.array(
            [fit(*train, arm).predict(p[test], d[test]) for arm in ARMS], dtype=np.float32
        )
    return result


def responses(notes, pluck=False):
    """Compile the spectral model and measured expressive controls to a playback grid."""
    p, d = notes.pitch, notes.dynamic
    qp = np.repeat(np.arange(128), 5)
    qd = np.tile(np.linspace(-1, 1, 5), 128)
    spectra = {}
    for arm in ("combined",) if pluck else ARMS:
        model = fit(p, d, notes.shape, arm)
        y = model.predict(qp, qd)
        spectra[arm] = y.reshape(128, 5, *y.shape[1:]).astype(np.float32)
    weights = local_weights(p, d, qp, qd, 4.0, 0.53)
    # Downweight extremes before averaging. A late crescendo should not delay
    # every attack, nor should a long trailing breath determine every release.
    clipped = np.clip(
        notes.controls, [0.01, 0.04, -45, 4, 0, 0, -85, 0], [0.22, 0.40, 45, 8, 40, 2.0, 0, 90]
    )
    control = weights @ clipped
    control[:, 0] = np.clip(control[:, 0] * 1.25, 0.022, 0.19)
    control[:, 1] = np.clip(control[:, 1] * 0.85, 0.065, 0.26)
    control[:, 5] *= 0.48
    mid = np.median(clipped[d == 0, 6])
    control[:, 6] = 0.55 * np.clip(control[:, 6] - mid, -16, 12) + 3.2 * qd
    if pluck:
        control[:, 0] = 0.008
        control[:, 7] = control[:, 7].clip(16, 70)
    air = np.einsum("mn,npb->mpb", weights, np.clip(notes.noise, 0, 0.16))
    air[:, 0] *= 0.73
    air[:, 1] *= 0.52
    return spectra, air.reshape(128, 5, 2, -1), control.reshape(128, 5, -1)


def compile_bank(path, voices):
    """Each entry is a voice name, its provenance and the response arrays."""
    names, sources, shapes, noise, controls = zip(*voices, strict=True)
    metadata = {
        "version": VERSION,
        "voices": list(names),
        "sources": dict(zip(names, sources, strict=True)),
    }
    np.savez_compressed(
        path,
        metadata=json.dumps(metadata, sort_keys=True),
        shape=np.asarray(shapes, dtype=np.float32),
        noise=np.asarray(noise, dtype=np.float32),
        controls=np.asarray(controls, dtype=np.float32),
    )
