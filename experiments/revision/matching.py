"""Fixed-cardinality timing controls, without looking up any expected note."""

from collections import Counter

import numpy as np

from .editor import GAP, independent


def _best(candidates, values, spans, count):
    """Weighted interval scheduling with an exact number of changes."""
    order = sorted(candidates, key=lambda i: spans[i][1])
    end = np.array([spans[i][1] + GAP for i in order])
    prev = np.searchsorted(end, [spans[i][0] for i in order], side="right")
    scores = np.full((len(order) + 1, count + 1), -np.inf)
    scores[:, 0] = 0
    for j, k in enumerate(order):
        scores[j + 1, 1:] = np.maximum(scores[j, 1:], values[k] + scores[prev[j], :-1])
    if not np.isfinite(scores[-1, count]):
        raise ValueError("No matching nonoverlapping control budget")
    selected = []
    j = len(order)
    while count:
        if scores[j, count] > scores[j - 1, count]:
            selected.append(order[j - 1])
            count -= 1
            j = prev[j - 1]
        else:
            j -= 1
    return selected


def match(attacks, edits, reference, values):
    """Replace one edit class at a time, keeping other classes feasible."""
    budgets = Counter(edits[i].kind for i in reference)
    selected = set(reference)
    spans = [e.span(attacks) for e in edits]
    for kinds in (sorted(budgets), sorted(budgets, reverse=True)):
        for kind in kinds:
            other = {i for i in selected if edits[i].kind != kind}
            candidates = [
                i
                for i, e in enumerate(edits)
                if e.kind == kind and all(independent(spans[i], spans[j]) for j in other)
            ]
            selected = other | set(_best(candidates, values, spans, budgets[kind]))
    if Counter(edits[i].kind for i in selected) != budgets:
        raise ValueError("Control budget changed")
    return tuple(sorted(selected))
