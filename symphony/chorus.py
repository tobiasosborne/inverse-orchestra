"""Place four observed vocal lines against an unchanged orchestral score."""

from dataclasses import replace

import numpy as np

from .score import Attack, Chair, Score
from .solo import VOCAL, _place

ROLES = ("Soprano", "Alto", "Tenor", "Bass")
CHOIR = (Chair(12, 1), Chair(12, 2), Chair(13, 1), Chair(13, 2))


def replace_chorus(score, events, *, tolerance=0.135):
    """Replace the generic voice estimates. Account for every discarded or unplaced event.

    Input rows contain start, stop, MIDI pitch, role in SATB order, confidence,
    start and end velocity. Each role is monophonic. Unison across roles is
    legal. End velocity is preserved in the provenance, outside notation.
    """
    data = np.asarray(events, float)
    if (
        data.ndim != 2
        or data.shape[1] != 7
        or not np.isfinite(data).all()
        or not 0 < tolerance <= 0.5
    ):
        raise ValueError("Invalid SATB observations")
    if len(data) == 0:
        raise ValueError("No choral observations")
    if not np.array_equal(data[:, [2, 3, 5, 6]], np.rint(data[:, [2, 3, 5, 6]])):
        raise ValueError("Pitches, roles and velocities must be integers")
    if np.any((data[:, 3] < 0) | (data[:, 3] > 3)) or np.any(
        (data[:, 5:] < 1) | (data[:, 5:] > 127)
    ):
        raise ValueError("Invalid role or intensity")
    singing = []
    written = []
    report = {}
    for role, chair in enumerate(CHOIR):
        ids = np.flatnonzero(data[:, 3] == role)
        line = []
        for i in ids:
            a, b, p, _, confidence, v, _ = data[i]
            if line and a < line[-1].end:
                raise ValueError("Overlapping observations in one choral part")
            line.append(
                Attack(float(a), float(b), int(p), chair, int(v), float(confidence), 1.0, int(i))
            )
        notes = _place(score, tuple(line), tolerance) if line else []
        report[ROLES[role]] = {"chair": chair.code, "heard": len(line), "written": len(notes)}
        written.extend(replace(n, attack=n.attack + len(singing)) for n in notes)
        singing.extend(line)
    placed = {singing[n.attack].source for n in written}
    if not placed:
        raise ValueError("No vocal note lies inside the supplied clock")
    choir = Score(
        score.bars,
        score.clock,
        tuple(singing),
        tuple(sorted(written, key=lambda n: (n.start, n.attack))),
    )
    choir.validate_evidence(tolerance)
    keep = [i for i, a in enumerate(score.attacks) if a.part not in VOCAL]
    cross = {i: j for j, i in enumerate(keep)}
    prior = tuple(score.attacks[i] for i in keep)
    background = [replace(n, attack=cross[n.attack]) for n in score.notes if n.attack in cross]
    combined = [*background, *(replace(n, attack=n.attack + len(keep)) for n in written)]
    result = Score(
        score.bars,
        score.clock,
        prior + choir.attacks,
        tuple(sorted(combined, key=lambda n: (n.start, n.attack))),
    )
    detail = {
        "roles": report,
        "original_orchestral_indices": keep,
        "replaced": [i for i, a in enumerate(score.attacks) if a.part in VOCAL],
        "first_new_index": len(keep),
        "unplaced_rows": sorted(set(range(len(events))) - placed),
        "end_velocity_by_row": data[:, 6].astype(int).tolist(),
        "tolerance_seconds": tolerance,
    }
    return choir, result, detail
