"""Cross pitch standard and local desk adaptation with a separate pulse decision."""

import numpy as np

from experiments.quartet.council import add_edge
from experiments.quartet.events import assemble, estimate, staff_features
from experiments.quartet.links import predict_links

from .calibration import adapt, calibrated_pitch, transpose
from .rhythm import readings, select, support

ARMS = ("linked", "calibration", "rhythm", "both")
SETTINGS = {
    "center": 12.0,
    "spread": 22.0,
    "tonal_weight": 0.45,
    "amount": 0.35,
    "blend": 0.55,
    "bonus": 2.5,
}


def clocks(d, decoder, ranker):
    paths, base, accent, free = readings(d, decoder, ranker)
    agreement = support(paths, free)
    first = paths[np.argsort(-base)[0]]
    second = select(
        paths, base, accent, agreement, blend=SETTINGS["blend"], bonus=SETTINGS["bonus"]
    )
    return first, second


def calibrated(d, edge, decoder, path, amount=None):
    shift, probs = calibrated_pitch(
        d, **{k: SETTINGS[k] for k in ("center", "spread", "tonal_weight")}
    )
    data = transpose(add_edge(d, edge), shift)
    initial = decoder.original.staff.predict_proba(staff_features(data))
    posterior = adapt(data, initial, SETTINGS["amount"] if amount is None else amount)
    links = predict_links(decoder.link, data)
    parts, _, triplets = estimate(data, path, posterior, decoder.values, links, 0.8)
    score, ledger = assemble(path, parts, triplets)
    details = {
        "shift": shift,
        "posterior": probs.tolist(),
        "desk_changes": int((posterior.argmax(1) != initial.argmax(1)).sum()),
    }
    return score, ledger, details


def decode(arm, d, edge, decoder, paths):
    if arm not in ARMS:
        raise ValueError("Unknown combination")
    path = paths[int(arm in ("rhythm", "both"))]
    if arm in ("calibration", "both"):
        score, ledger, info = calibrated(d, edge, decoder, path)
    else:
        score, ledger = decoder.decode(d, path, edge)
        info = {}
    return score, ledger, path, info
