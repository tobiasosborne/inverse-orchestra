"""Decode acoustics with fixed thresholds. No filenames or reference data enter a decision."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.singing import FPS, HOP, PITCH_MIN

from . import VERSION
from .decode import choose, distinct, event_rows, signals, trace
from .model import KEYS
from .read import Evidence, Reader

PRIMARY = "fused"


def unwrap(rows):
    if rows.ndim == 2:
        return Evidence.unpack(rows)
    b, d, n = rows.shape
    if d != 4 * (KEYS + 1) + KEYS + 5:
        raise ValueError("Incompatible voice evidence")
    i = 4 * (KEYS + 1)
    return Evidence(
        rows[:, :i].reshape(b, 4, KEYS + 1, n), rows[:, i : i + KEYS], rows[:, i + KEYS :]
    )


def noteset(lines):
    """Collapse same-pitch doublings while preserving concert pitch and time."""
    if lines.ndim != 2 or not np.isfinite(lines).all():
        raise ValueError("Invalid pitch tracks")
    result = np.zeros((KEYS, lines.shape[-1]), bool)
    _, t = np.nonzero(lines)
    pitch = lines[lines != 0].astype(int) - PITCH_MIN
    if np.any((pitch < 0) | (pitch >= KEYS)):
        raise ValueError("Out-of-range voice")
    result[pitch, t] = True
    return result


def same_budget(raw, guide):
    """Select the strongest raw voice votes with the same number of cells.

    This control may move the notes in time, subject to the same four-slot cap.
    Do not turn zero votes into pitches just to fill the budget.
    """
    if guide.shape != raw.shape or guide.ndim != 2:
        raise ValueError("Expected one clip")
    where = np.flatnonzero(raw)
    rank = np.argsort(-raw.ravel()[where], kind="stable")
    selected = np.zeros_like(guide, bool)
    selected.ravel()[where[rank[: int(guide.sum())]]] = True
    return selected


def options(network, nominal, panel, register):
    data = signals(network, panel, register)
    data["nominal"] = signals(nominal, panel, register)["fused"]
    data["raw"] = data["votes"]
    return {k: distinct(z, smooth=k != "raw") for k, z in data.items()}


def decisions(scores, cuts):
    answer = {k: choose(z, cuts[k], smooth=k != "raw") for k, z in scores.items()}
    for name, mult in (("wide", 0.67), ("strict", 1.33)):
        answer[name] = choose(scores[PRIMARY], mult * cuts[PRIMARY])
    return answer


def dynamics(x, n):
    """Approximate playback dynamics from mixture level, not isolated singer pressure."""
    signal = np.pad(x[: n * HOP], (0, max(0, n * HOP - len(x))))
    rms = np.sqrt(np.mean(signal.reshape(n, HOP) ** 2, axis=1))
    averaged = gaussian_filter1d(rms, 0.12 * FPS, mode="nearest")
    ref = max(1e-6, np.quantile(averaged, 0.96))
    return np.clip(94 + 20 * np.log10(averaged / ref + 0.001), 36, 103)


def render(result, network, score, levels):
    pitches = trace(result, network.roles)
    if not np.array_equal(noteset(pitches), result):
        raise ValueError("Pitch set changed while assigning lines")
    notes = event_rows(pitches, score, levels)
    return pitches, notes


def open_config(path, digest):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Changed SATB calibration")
    doc = json.loads(raw)
    if doc["version"] != VERSION or doc["primary"] != PRIMARY:
        raise ValueError("Wrong SATB reader")
    return doc


def reader(config, device):
    return Reader([(Path(k), v) for k, v in sorted(config["weights"].items())], device)


def transcribe(model, audio, sr, parts, register, solo, cuts):
    """Return all pitch-set controls plus four independent time streams for audition."""
    from experiments.lied.audio import prepare

    wave, n = prepare(audio, sr)
    total = 0.0
    for i, view in enumerate(model.listen(audio, sr), 1):
        if i == 1:
            central = view
        total = total + view.pack()
    combined = Evidence.unpack(total / i)
    scores = options(combined, central, parts, register)
    selected = decisions(scores, cuts)
    lines, notes = render(selected[PRIMARY], combined, scores[PRIMARY], dynamics(wave, n))
    if len(notes):
        notes[:, 1] = np.minimum(notes[:, 1], len(audio) / sr)
    selected["equal_votes"] = same_budget(scores["raw"], selected[PRIMARY])
    selected["solo"] = noteset(solo[None, :])
    selected["any_voice"] = scores["raw"] > 0
    selected["any_pitch"] = parts[0] > 0
    return {**selected, "lines": lines, "events": notes}
