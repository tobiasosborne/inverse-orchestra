"""Find chromatically shifted statements and check disputed boundaries against audio."""

import numpy as np

from .audio import Tone
from .rhythm import rhythm


def quantize_end(n, ticks, seconds):
    q = np.interp(n.b, seconds, ticks)
    # Use the onset clock for releases close to a real attack. Decays
    # shorten a written note more often than they lengthen it.
    delta = ticks - q
    options = ticks > n.x
    idx = np.argmin(np.where(options, abs(delta) * np.where(delta > 0, 0.78, 1), np.inf))
    if abs(delta[idx]) <= 3.5 or q <= n.x + 1:
        return int(ticks[idx])
    return max(n.x + 3, round(q / 3) * 3)


def statements(notes, ticks):
    """Look for long matching runs of full pitch sets including sustains."""
    sets = [{n.p for n in notes if n.x <= t < n.y} for t in ticks[:-1]]
    best = None
    for lag in range(6, len(sets) - 5):
        hypotheses = {}
        for i, (left, right) in enumerate(zip(sets, sets[lag:])):
            for p in left:
                for q in right:
                    shift = q - p
                    if abs(shift) > 12:
                        continue
                    hypotheses.setdefault(shift, np.zeros(len(sets) - lag))[i] += 1
        for shift, match in hypotheses.items():
            total = np.array([max(len(a), len(b)) for a, b in zip(sets, sets[lag:])])
            score = match.sum()
            ratio = score / max(1, total.sum())
            if ratio < 0.72 or score < 14 or np.count_nonzero(match) < 6:
                continue
            val = score * ratio**2
            if best is None or val > best[0]:
                best = (val, lag, shift, ratio)
    if best is None:
        return {}, None
    _, lag, shift, ratio = best
    links = {}
    for i in range(len(sets) - lag):
        j = i + lag
        if not sets[i] or not sets[j]:
            continue
        if not {p + shift for p in sets[i]} & sets[j]:
            continue
        links.setdefault(int(ticks[i]), []).append((int(ticks[j]), shift))
        links.setdefault(int(ticks[j]), []).append((int(ticks[i]), -shift))
    return links, {"shift": shift, "lag": lag, "overlap": round(float(ratio), 4)}


def extract(d, spec):
    m = d["meta"]
    strong = []
    weak = []
    for j, (a, b, p, *rest) in enumerate(m):
        n = Tone(j, float(a), float(b), int(p), float(d["repair"][j]), float(m[j, 4]))
        if n.b - n.a < 0.075:
            continue
        (strong if n.strength else weak).append(n)
    if len(strong) < 4:
        raise ValueError("Too few notes")
    from .revisit import prepare

    strong, ornaments, initial = prepare(strong, weak, spec)
    grid, info, ticks, seconds = rhythm(strong, d)
    info["ornaments"] = [{"onset": n.a, "end": n.b, "pitch": n.p, "row": n.row} for n in ornaments]
    notes = []
    for n in sorted(strong, key=lambda n: (n.x, -n.strength)):
        n.y = quantize_end(n, ticks, seconds)
        # Separately timed peaks may support an audible unison.
        if any(other.p == n.p and n.x == other.x and abs(n.a - other.a) < 0.018 for other in notes):
            continue
        notes.append(n)
    links, match = statements(notes, ticks)
    edits = initial

    def parallel(t, p):
        for other, shift in links.get(t, []):
            for q in notes:
                if q.p == p + shift and q.x < other < q.y:
                    return q

    def changed(n, q, action):
        edits.append(
            {
                "rule": action,
                "row": n.row,
                "second_row": q.row if q else None,
                "midi_pitch": n.p,
                "onset_seconds": n.a,
            }
        )

    # Two short pieces of a sustained pitch with continuous harmonics,
    # no strong second attack and no second attack in the parallel phrase.
    for n in list(notes):
        if n.attack > 0.51 or n.strength > 0.93:
            continue
        prev = next((x for x in notes if x.p == n.p and x.y == n.x and abs(x.b - n.a) < 0.14), None)
        if prev and parallel(n.x, n.p) and spec.continuous(n.p, n.a) > 0.46:
            changed(n, prev, "joined continuous harmonics")
            prev.b = n.b
            prev.y = n.y
            notes.remove(n)
    for n in weak:
        i = np.argmin(abs(seconds - n.a))
        if i >= len(ticks) - 1 or abs(seconds[i] - n.a) > 0.12 or n.attack < 0.15:
            continue
        n.x = int(ticks[i])
        n.y = quantize_end(n, ticks, seconds)
        if any(x.p == n.p and x.x <= n.x < x.y for x in notes):
            continue
        prev = next((x for x in notes if x.p == n.p and x.y == n.x and abs(x.b - n.a) < 0.12), None)
        if prev and parallel(n.x, n.p) and spec.continuous(n.p, n.a) > 0.48:
            changed(n, prev, "extended through weak continuation")
            prev.b = n.b
            prev.y = n.y
    # For unreliable early releases compare note lengths in parallel
    # statements. Never cross a new attack on the same pitch.
    for n in notes:
        for tick, shift in links.get(n.x, []):
            q = next((q for q in notes if q.p == n.p + shift and q.x == tick), None)
            if not q:
                continue
            target = n.x + (q.y - q.x)
            if (
                n.y < target <= n.y + 6
                and target <= ticks[-1]
                and not any(x.p == n.p and n.y <= x.x < target for x in notes)
            ):
                at = np.interp(target, ticks, seconds)
                if abs(n.b - at) < 0.7 * info["pulse_seconds"]:
                    changed(n, q, "matched release in repeated figure")
                    n.y = target
    from .revisit import bow_changes, shared_boundaries

    bow_changes(notes, weak, ticks, seconds, grid, spec, info, edits)
    shared_boundaries(notes, ticks, seconds, spec, info, edits)
    for n in notes:
        n.description = spec.features(n, notes)
    info.update(recurrence=match, boundary_edits=edits)
    return sorted(notes, key=lambda n: (n.x, -n.p)), grid, info
