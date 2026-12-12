"""Ask whether one pitch standard and a local player estimate explain the detected tones."""

import numpy as np
from scipy.special import softmax

from experiments.quartet.clock import attacks


def calibrated_pitch(d, center=13.0, spread=22.0, tonal_weight=0.45):
    """Resolve the semitone ambiguity of the global tuning estimate.

    Adjacent reference standards imply the same sounding frequencies and
    different written pitches. Favor common string registers and open strings only
    near a boundary. This choice is intrinsically ambiguous on some recordings.
    """
    ix = attacks(d)
    m = d["meta"][ix]
    cents = float(d["tuning"][0])
    shifts = np.array([-1, 0, 1])
    residual = cents - 100 * shifts
    pitch = m[:, 2].astype(int)[:, None] + shifts
    likelihood = -0.5 * ((residual - center) / spread) ** 2
    roots = np.array([36, 43, 48, 50, 55, 57, 62, 69, 76])
    # Open strings carry overtones even when the fundamental is quiet.
    near = np.isin(pitch, roots)
    weights = np.sqrt(np.minimum(m[:, 1] - m[:, 0], 1)) * d["repair"][ix]
    weights /= max(weights.sum(), 1.0e-7)
    register = np.sum(weights[:, None] * (near - 6.0 * (pitch < 36)), axis=0)
    # Prefer diatonic material requiring fewer accidentals. Tonality is
    # inferred independently for each possible pitch standard.
    key = np.arange(-6, 7)
    inside = np.isin((pitch[:, :, None] - 7 * key) % 12, [0, 2, 4, 5, 7, 9, 11])
    coverage = np.sum(inside * weights[:, None, None], axis=0)
    fit = np.max(coverage - 0.015 * abs(key), axis=1)
    support = likelihood + tonal_weight * (13 * register + 32 * fit)
    return int(shifts[support.argmax()]), softmax(support)


def transpose(d, shift):
    if not shift:
        return d
    if shift not in (-1, 1):
        raise ValueError("Only adjacent tuning interpretations are admissible")
    result = dict(d)
    for k in ("meta", "base"):
        if k in d:
            result[k] = np.array(d[k], copy=True)
            result[k][:, 2] += shift
    if "tuning" in d:
        result["tuning"] = d["tuning"].copy()
        result["tuning"][0] -= 100 * shift
    return result


def self_support(features, mask, posterior):
    """Leave a temporal neighborhood out when estimating a chair's identity."""
    z = features.astype(float)
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
    affinity = z @ z.T
    sigma = max(0.014, float(np.quantile(1 - affinity, 0.5)) * 0.22)
    similarity = np.exp(np.minimum(0, (affinity - 1) / sigma)) * mask
    anchors = posterior**2
    mass = similarity @ anchors
    baseline = mask @ anchors
    # Include uniform background so an absent chair is neutral rather than
    # impossible, and a single supporting tone cannot settle a long passage.
    ratio = (mass + 0.03) / (baseline + 0.2)
    return np.log(ratio) - np.log(
        (mass.sum(1, keepdims=True) + 0.12) / (baseline.sum(1, keepdims=True) + 0.8)
    )


def adapt(d, posterior, amount=0.35):
    """Use other high-confidence notes in this recording to refine assignment."""
    idx = attacks(d)
    a, _, p = d["meta"][idx, :3].T.astype(float)
    if posterior.shape != (len(idx), 4):
        raise ValueError("Expected one probability per desk per attack")
    if amount == 0:
        return posterior
    dt = abs(a[:, None] - a)
    distance = abs(p[:, None] - p)
    mask = np.exp(-distance / 6) * (dt >= 0.23)
    state = self_support(d["emb"][idx], mask, posterior)
    hidden = self_support(d["hidden"][idx], mask, posterior)
    evidence = 0.5 * (state + hidden)
    return softmax(np.log(1.0e-6 + posterior) + amount * evidence.clip(-2, 2), axis=1)
