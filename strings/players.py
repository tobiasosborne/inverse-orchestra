"""Find persistent, possibly silent, individual players in a set of pitches."""

from collections import Counter
from itertools import combinations, combinations_with_replacement, groupby, permutations
from math import exp, log

import numpy as np

from orchestra.chorale_parts import CATALOG, STRING_DESKS
from orchestra.evidence import Event
from orchestra.notation import MAJOR, MINOR, Chord, Score
from orchestra.parts import PARTS

FAMILIES = ("Violin", "Viola", "Cello")
CENTERS = (73, 60, 48)
BASIC = (8, 9, 10)


def label_ids(families):
    counts = Counter(families)
    result = []
    prev = Counter()
    for f in families:
        result.append(
            BASIC[f]
            if counts[f] == 1
            else STRING_DESKS[FAMILIES[f], ("I", "II", "III", "IV")[prev[f]]]
        )
        prev[f] += 1
    return result


def line_prior(n, f, probs):
    inst = PARTS[BASIC[f]]
    outside = max(inst.low - n.p, n.p - inst.high, 0)
    return (
        -log(float(probs[n.row, f]) + 0.055) + 0.5 * ((n.p - CENTERS[f]) / 10) ** 2 + 2.7 * outside
    )


def roster(notes, probs, players):
    if players is not None:
        if not 1 <= len(players) <= 4:
            raise ValueError("This solver supports one to four bowed strings")
        return tuple(sorted(FAMILIES.index(v.strip().capitalize()) for v in players)), []
    # Infer the number of desks from the sustained upper tail of the
    # polyphony, then compare possible ensembles at exposed full chords.
    groups = []
    for t in sorted({n.x for n in notes}):
        groups.append(sorted([n for n in notes if n.x <= t < n.y], key=lambda n: -n.p))
    width = min(4, int(np.quantile(list(map(len, groups)), 0.90, method="higher")))
    fullest = [g for g in groups if len(g) == width]
    if not fullest:
        raise ValueError("No compatible polyphony for a small ensemble")
    costs = []
    for fs in combinations_with_replacement(range(len(FAMILIES)), width):
        energy = 0.0
        for group in fullest:
            energy += sum(line_prior(n, f, probs) for n, f in zip(group, fs))
        # Prefer diversity only with comparable measured timbre evidence.
        energy = energy / len(fullest) + sum(
            max(0, fs.count(f) - 1) * penalty for f, penalty in enumerate((0.20, 0.60, 0.95))
        )
        costs.append((energy, fs))
    costs.sort()
    return costs[0][1], [
        {"ensemble": [FAMILIES[f] for f in fs], "cost": cost} for cost, fs in costs[:5]
    ]


def signatures(notes, assignments, width):
    result = []
    for k in range(width):
        training = [notes[j] for j, v in assignments.items() if v == k]
        if not training:
            result.append(None)
            continue
        samples = [n.description for n in training]
        masked = np.array([np.where(a["mask"], a["overtones"], np.nan) for a in samples])
        profile = np.array(
            [
                np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0
                for col in masked.T
            ]
        )
        result.append(
            {
                "overtones": profile,
                "examples": len(samples),
                "register": float(np.median([n.p for n in training])),
                **{
                    key: float(np.median([a[key] for a in samples]))
                    for key in ("cents", "spread", "vibrato", "attack_ratio")
                },
            }
        )
    return result


def timbre_cost(n, model):
    if model is None:
        return 0.0
    a = n.description
    mask = a["mask"] & (model["overtones"] > 0)
    spectral = 0.0
    if mask.sum() >= 3:
        z = model["overtones"][mask]
        x = a["overtones"][mask]
        spectral = 1 - float(x @ z / (np.linalg.norm(z) * np.linalg.norm(x) + 1e-8))
    # Soft evidence only. These change with register, bow speed and room.
    deltas = sum(
        min(2, abs(a[key] - model[key]) / scale)
        for key, scale in [("spread", 18), ("cents", 22), ("attack_ratio", 0.4)]
    )
    if a["vibrato"] and model["vibrato"]:
        deltas += min(2, abs(a["vibrato"] - model["vibrato"]) / 2)
    return min(1.0, model["examples"] / 6) * (
        3 * spectral + 0.09 * deltas + 0.13 * abs(n.p - model["register"]) / 7
    )


def track(notes, fs, probs, models, limit=96, *, acoustic_cost=None):
    """Beam Viterbi. State remembers the latest attack even during a rest.

    The choice of voice for any onset can depend on the *next* attack.
    Sustains forbid conflicting assignments except for small release errors.
    """
    width = len(fs)
    prior = np.array(
        [
            [line_prior(n, f, probs) * 0.7 + timbre_cost(n, model) for f, model in zip(fs, models)]
            for n in notes
        ]
    )
    if acoustic_cost is not None:
        if acoustic_cost.shape != prior.shape or not np.isfinite(acoustic_cost).all():
            raise ValueError("Invalid per-note player costs")
        prior += acoustic_cost
    # Small tessitura bias differentiates the two nominal violin chairs.
    for i, f in enumerate(fs):
        same = [j for j, z in enumerate(fs) if z == f]
        if len(same) > 1:
            role = same.index(i) - (len(same) - 1) / 2
            prior[:, i] += [0.065 * role * (n.p - CENTERS[f]) for n in notes]
    beam = {(-1,) * width: 0.0}
    layers = []
    for t, idx in groupby(range(len(notes)), lambda j: notes[j].x):
        batch = list(idx)
        opts = []
        for keep in combinations(batch, min(width, len(batch))):
            skip = sum(3 * notes[j].strength + notes[j].attack for j in batch if j not in keep)
            for slots in permutations(range(width), len(keep)):
                pairs = list(zip(keep, slots))
                opts.append((pairs, skip + sum(prior[j, k] for j, k in pairs)))
        best = {}
        for old, value in beam.items():
            for pairs, unary in opts:
                cost = value + unary
                state = list(old)
                for j, k in pairs:
                    last = old[k]
                    if last != -1:
                        prev, n = notes[last], notes[j]
                        overlap = prev.y - t
                        if overlap > 0:
                            cost += 4 + 0.8 * overlap
                        gap = max(0, -overlap)
                        leap = abs(prev.p - n.p)
                        cost += exp(-gap / 18) * (0.1 * leap + 0.009 * leap**2 + 0.48 * (gap > 0))
                    state[k] = j
                # Allow genuine crossings with a penalty. A sustained
                # desk never changes identity just because the pitch rank changed.
                active = [notes[j] for j in state if j != -1 and notes[j].y > t]
                for h, u in enumerate(active):
                    for v in active[h + 1 :]:
                        if u.p < v.p:
                            cost += 0.93 + 0.055 * (v.p - u.p)
                state = tuple(state)
                if state not in best or cost < best[state][0]:
                    best[state] = (cost, old, pairs)
        candidates = sorted(best, key=lambda s: best[s][0])[:limit]
        layers.append({s: best[s][1:] for s in candidates})
        beam = {s: best[s][0] for s in candidates}
    state = min(beam, key=beam.get)
    assignments = {}
    for layer in reversed(layers):
        state, pairs = layer[state]
        assignments.update(pairs)
    return assignments


def key_fit(lines):
    ns = [n for line in lines for n in line]
    hist = np.bincount(
        [n.p % 12 for n in ns], weights=[(n.y - n.x) ** 0.55 for n in ns], minlength=12
    )
    z = (hist - hist.mean()) / max(hist.std(), 1e-6)
    first = min(ns, key=lambda n: (n.x, n.p)).p % 12
    last = min(ns, key=lambda n: (-n.y, n.p)).p % 12
    fits = []
    for fifths in range(-6, 7):
        for mode, profile, rel in (("major", MAJOR, 0), ("minor", MINOR, 9)):
            tonic = (7 * fifths + rel) % 12
            score = z @ np.roll((profile - profile.mean()) / profile.std(), tonic)
            score += (
                2.6 * (tonic == first)
                + 1.2 * (tonic == last)
                + 0.9 * ((tonic + 7) % 12 == last)
                - 0.18 * abs(fifths)
            )
            fits.append((float(score), fifths, mode))
    return max(fits)[1:]


def assign(notes, grid, info, d, players=None):
    cols = [list(d["instruments"]).index(s.lower()) for s in FAMILIES]
    probs = d["prob"][:, cols]
    fs, ranking = roster(notes, probs, players)
    ids = label_ids(fs)
    assignments = track(notes, fs, probs, [None] * len(fs))
    first = assignments.copy()
    for _ in range(3):
        models = signatures(notes, assignments, len(ids))
        updated = track(notes, fs, probs, models)
        if updated == assignments:
            break
        assignments = updated
    models = signatures(notes, assignments, len(ids))
    lines = [[n for j, n in enumerate(notes) if assignments.get(j) == i] for i in range(len(ids))]
    from .revisit import fine_timing

    fine_timing(lines, info)
    info.update(
        roster_candidates=ranking,
        players_supplied=players is not None,
        player_models=models,
        adaptation_changes=sum(first.get(j) != k for j, k in assignments.items()),
        discarded=[n.row for j, n in enumerate(notes) if j not in assignments],
    )
    return assemble(lines, ids, grid, info), assignments


def assemble(lines, ids, grid, info):
    """Write monophonic parts from a finished assignment without fitting timbre."""
    key, mode = key_fit(lines)
    staff = {}
    audit = []
    for i, (k, line) in enumerate(zip(ids, lines)):
        chords = []
        for j, n in enumerate(line):
            stop = n.y
            if j + 1 < len(line):
                following = line[j + 1]
                if n.b >= following.a - 0.45 * info["pulse_seconds"] or stop > following.x:
                    stop = following.x
            if stop <= n.x:
                raise ValueError("Coincident notes on one monophonic staff")
            note = Event(n.a, n.b, n.p, k, n.strength, n.attack)
            chords.append(Chord(n.x, stop, (note,)))
            audit.append(
                {
                    "part": CATALOG[k].name,
                    "tick": n.x,
                    "stop": stop,
                    "pitch": n.p,
                    "onset": n.a,
                    "release": n.b,
                    "row": n.row,
                    "detector": n.strength,
                    "attack": n.attack,
                }
            )
        staff[k] = chords
    info.update(
        parts=[CATALOG[k].name for k in ids],
        fifths=key,
        mode=mode,
        attacks=audit,
        ensemble="strings",
    )
    return Score(grid, staff, key, mode, {})
