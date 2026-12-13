"""One-to-one timing oracles under explicit per-row and per-section capacities."""

from collections import defaultdict, deque

import numpy as np


def neighbors(reference, times, pitches, tolerance=0.1, alternatives=None):
    """Return each candidate ID once, even when several of its views match."""
    if tolerance < 0 or len(times) != len(pitches):
        raise ValueError("Invalid candidate geometry")
    grouped = defaultdict(list)
    for i, (t, p) in enumerate(zip(times, pitches, strict=True)):
        grouped[int(p)].append((t, i))
        if alternatives is not None:
            grouped[int(p)].extend((u, i) for u in alternatives[i] if u >= 0)
    result = []
    for a, _, p, *_ in reference:
        distances = sorted(
            (abs(a - t), j) for t, j in grouped[int(p)] if abs(a - t) <= tolerance + 1e-8
        )
        result.append(tuple(dict.fromkeys(i for _, i in distances)))
    return result


def match(parts, choices, permitted, capacity=None, initial=None, order=None):
    """Maximum flow from reference events through (candidate, section) to candidate.

    Each source/section pair has capacity one, independent of how many other
    sections that source may voice. A path through a full source may release
    any occupant, while a full pair can release only its own occupant.
    An existing feasible assignment is retained or rerouted without losing hits.
    """
    n = len(parts)
    m, s = permitted.shape
    assigned = np.full(n, -1, int) if initial is None else np.array(initial, int, copy=True)
    capacity = np.full(m, s, int) if capacity is None else np.asarray(capacity, int)
    if (
        len(choices) != n
        or assigned.shape != (n,)
        or capacity.shape != (m,)
        or np.any(capacity < 0)
    ):
        raise ValueError("Invalid assignment geometry")
    if np.any(np.asarray(parts) < 0) or np.any(np.asarray(parts) >= s):
        raise ValueError("Unknown reference section")
    owners = [{} for _ in range(m)]
    for j in np.flatnonzero(assigned >= 0):
        i, k = assigned[j], parts[j]
        if (
            i not in choices[j]
            or not permitted[i, k]
            or k in owners[i]
            or len(owners[i]) >= capacity[i]
        ):
            raise ValueError("Infeasible initial matching")
        owners[i][k] = j
    sequence = range(n) if order is None else order
    if order is not None and sorted(order) != list(range(n)):
        raise ValueError("Invalid traversal")
    for start in sequence:
        if assigned[start] >= 0:
            continue
        parent = {start: -1}
        queue = deque([start])
        while queue:
            row = queue.popleft()
            k = parts[row]
            for i in choices[row]:
                if not permitted[i, k] or assigned[row] == i:
                    continue
                if k in owners[i]:
                    displaced = (owners[i][k],)
                elif len(owners[i]) >= capacity[i]:
                    displaced = owners[i].values()
                else:
                    # Augment backward. A rerouted event frees exactly the slot
                    # from which the previous event reached it.
                    while row != -1:
                        old = assigned[row]
                        role = parts[row]
                        if old >= 0:
                            del owners[old][role]
                        if role in owners[i] or len(owners[i]) >= capacity[i]:
                            raise AssertionError("Invalid residual path")
                        owners[i][role] = row
                        assigned[row] = i
                        i = old
                        row = parent[row]
                    queue.clear()
                    break
                for other in displaced:
                    if other not in parent:
                        parent[other] = row
                        queue.append(other)
    return assigned


def coincidences(ref, tolerance=0.001):
    """Classify each reference event, independent of both predictions."""
    result = np.zeros(len(ref), np.int8)
    for pitch in np.unique(ref[:, 2]):
        ids = np.flatnonzero(ref[:, 2] == pitch)
        delta = abs(ref[ids, 0, None] - ref[ids, 0])
        near = (delta <= tolerance + 1e-8) & ~np.eye(len(ids), dtype=bool)
        same = ref[ids, 3, None] == ref[ids, 3]
        result[ids] = (near & same).any(1) + 2 * (near & ~same).any(1)
    return result
