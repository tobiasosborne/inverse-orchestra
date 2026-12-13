"""Choose additional strokes within earlier notes, preserving earlier onsets."""

import numpy as np
from scipy.special import expit

from .observe import FPS, WIDTHS, observe

ARMS = ("single", "full", "timing", "broad", "magnitude", "displaced", "loose", "strict")


def posterior(model, x):
    """Evaluate small numeric trees without unpickling executable objects."""
    out = np.full(len(x), float(model["bias"]))
    for tree in model["trees"]:
        values = np.asarray(tree, dtype=float)
        if values.ndim != 2 or values.shape[1] != 5 or not np.isfinite(values).all():
            raise ValueError("Malformed numeric tree")
        column, threshold, left, right, value = values.T
        col = column.astype(int)
        ix = np.zeros(len(x), dtype=int)
        ids = np.arange(len(x))
        for _ in range(len(values)):
            active = left[ix] != 0
            if not active.any():
                break
            j = ix[active]
            ix[active] = np.where(x[ids[active], col[j]] <= threshold[j], left[j], right[j])
        else:
            raise ValueError("Cyclic tree")
        out += value[ix]
    return expit(out)


def choose(rows, grid, score, *, cutoff=0.0, budget=None):
    """Select strongest distinct attacks, spaced by at least 90 ms in a voice."""
    if (
        len(grid) != len(score)
        or not np.isfinite(score).all()
        or not np.all((0 <= score) & (score <= 1))
    ):
        raise ValueError("Invalid stroke scores")
    occupied = set()
    result = []
    for j in np.argsort(-score, kind="stable"):
        if score[j] < cutoff or len(result) == budget:
            break
        i, t = grid[j]
        section = tuple(rows[i, 2:4])
        if (section, t) in occupied:
            continue
        result.append((i, t, score[j]))
        occupied.update((section, u) for u in range(t - 8, t + 9))
    return sorted(result)


def split(rows, selected):
    """Chain the added notes between a parent's attack and its original end."""
    out = rows.copy()
    extra = []
    last = {}
    for i, frame, prob in reversed(selected):
        t = frame / FPS
        end = last.get(i, rows[i, 1])
        if not rows[i, 0] < t < end:
            raise ValueError("Split does not lie in the note")
        extra.append([t, end, *rows[i, 2:4], -len(extra) - 1, prob])
        last[i] = t
        out[i, 1] = t
    if not extra:
        return out
    all_notes = np.vstack([out, extra])
    return all_notes[np.lexsort((all_notes[:, 3], all_notes[:, 2], all_notes[:, 0]))]


def motions(classifiers, rows, wave):
    grid, x = observe(rows, wave)
    wrong, shifted = observe(rows, wave, displaced=True)
    if not np.array_equal(grid, wrong) or not np.array_equal(
        x[:, : WIDTHS["timing"]], shifted[:, : WIDTHS["timing"]]
    ):
        raise ValueError("The displaced control changed the parent notes")
    if len(grid) == 0:
        return {k: rows.copy() for k in ARMS}
    scores = {name: posterior(classifiers[name], x[:, :w]) for name, w in WIDTHS.items()}
    scores["displaced"] = posterior(classifiers["full"], shifted)
    result = {"single": rows}
    for cutoff, arm in ((0.45, "full"), (0.20, "loose"), (0.70, "strict")):
        result[arm] = split(rows, choose(rows, grid, scores["full"], cutoff=cutoff))
    budget = len(result["full"]) - len(rows)
    for name, p in scores.items():
        if name != "full":
            result[name] = split(rows, choose(rows, grid, p, budget=budget))
    return result
