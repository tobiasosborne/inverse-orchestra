"""Frame evidence for one sounding note from multiple instrumental readings."""

import numpy as np
from scipy.ndimage import maximum_filter1d

from experiments.lied.network import KEYS
from experiments.singing import FPS, PITCH_MIN


def panels(blocks, frames):
    """Average over available perspectives, with at most one vote per pitch and view."""
    if frames <= 0 or not blocks:
        raise ValueError("Missing timeline or acoustic evidence")
    names = tuple(blocks[0]["instruments"])
    idx = names.index("voice")
    full = np.zeros((4, KEYS, frames), np.float32)
    count = 0
    for d in blocks:
        if not len(d["meta"]):
            continue
        if d["prob"].shape != (len(d["meta"]), len(names)):
            raise ValueError("Unexpected instrument vocabulary")
        item = np.zeros_like(full)
        for (start, end, pitch), strength, voice in zip(
            d["meta"][:, :3], d["repair"], d["prob"][:, idx], strict=True
        ):
            i = int(pitch) - PITCH_MIN
            if not 0 <= i < KEYS:
                continue
            t0 = max(0, round(float(start) * FPS))
            t1 = min(frames, max(t0 + 1, round(float(end) * FPS)))
            if t0 >= t1:
                continue
            weight = float(strength) ** 0.5 if strength > 0 else 0.18
            for lane, prior in ((0, weight), (1, weight * float(voice))):
                view = item[lane, i, t0:t1]
                np.maximum(view, prior, out=view)
            item[2, i, t0] = max(item[2, i, t0], weight)
            item[3, i, t0] = max(item[3, i, t0], weight * float(voice))
        item[2:] = maximum_filter1d(item[2:], 3, axis=-1, mode="constant")
        full += item
        count += 1
    return full / max(1, count)
