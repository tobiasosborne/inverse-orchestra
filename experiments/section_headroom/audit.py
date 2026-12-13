"""Capacity-constrained diagnostics, called only after the proposal seal."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from experiments.sections.detect import select
from orchestra.grade import counts
from orchestra.parts import NTRAIN, PARTS

from .matching import coincidences, match, neighbors
from .propose import BUDGETS, METHODS

ARMS = ("single", "three")
THRESHOLDS = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
CLASSES = ("alone", "within", "across", "both")


def flow_value(parts, adjacent, allowed, capacity):
    """Independent integral max-flow check on the fixed-slot relabeling bound."""
    n, m = len(parts), len(capacity)
    pairs = {}
    edges = []
    sink = 1 + n + m
    for j, k in enumerate(parts):
        edges.append((0, 1 + j, 1))
        for i in adjacent[j]:
            if allowed[i, k] and capacity[i]:
                index = pairs.setdefault((i, k), sink + 1 + len(pairs))
                edges.append((1 + j, index, 1))
    edges.extend((slot, 1 + n + i, 1) for (i, _), slot in pairs.items())
    edges.extend((1 + n + i, sink, int(c)) for i, c in enumerate(capacity) if c)
    if not edges:
        return 0
    i, j, c = map(np.asarray, zip(*edges, strict=True))
    order = sink + 1 + len(pairs)
    return int(maximum_flow(csr_matrix((c, (i, j)), shape=(order, order)), 0, sink).flow_value)


def actual(meta, rows):
    """Every emitted hit must trace to one original physical proposal."""
    where = rows[:, 4].astype(int)
    section = rows[:, 3].astype(int)
    valid = np.zeros((len(meta), len(PARTS)), bool)
    valid[where, section] = True
    if (
        not np.array_equal(rows[:, :3], meta[where, :3])
        or valid.sum() != len(rows)
        or np.any(where < 0)
        or np.any(section < 0)
    ):
        raise ValueError("Malformed emission or changed source")
    return valid


def interval(parts, adjacent, allowed, group, maximum):
    """Tight number of group hits among all maximum-cardinality solutions.

    Saturate one population first. Augmentation can reroute those hits but
    never lose them. Reversing the priority maximizes the complement.
    """
    totals = []
    for mask in (group, ~group):
        x = match(parts, adjacent, allowed, order=np.argsort(mask, kind="stable"))
        if int(sum(x >= 0)) != maximum:
            raise ValueError("A traversal lost a possible hit")
        totals.append(int(sum(x[group] >= 0)))
    return totals


def diagnose(ref, data):
    if not len(ref) or np.any((ref[:, 3] < 0) | (ref[:, 3] >= NTRAIN)):
        raise ValueError("Unexpected panel inventory")
    parts = ref[:, 3].astype(int)
    pool = data["meta"]
    choices = neighbors(ref, pool[:, 0], pool[:, 2])
    ranges = np.column_stack([(pool[:, 2] >= p.low) & (pool[:, 2] <= p.high) for p in PARTS])
    all_pairs = np.ones_like(ranges)
    same = np.array(list(map(bool, choices)))
    flags = {"total": np.ones(len(ref), bool), "near": same}
    permissions = {}
    limits = {}
    metrics = {}
    for arm in ARMS:
        issued = data[arm]
        emitted = actual(pool, issued)
        if (emitted & ~ranges).any():
            raise ValueError("A published event violates the range rule")
        # Keep the identities of matched targets while expanding each oracle.
        hits = match(parts, choices, emitted)
        slots = emitted.sum(axis=1)
        retag = match(parts, choices, ranges, slots, hits)
        if sum(retag >= 0) != flow_value(parts, choices, ranges, slots):
            raise ValueError("Max-flow disagrees with reassignment")
        limits[arm] = int(sum(retag >= 0))
        active = ranges & emitted.any(axis=1, keepdims=True)
        voiced = match(parts, choices, active, initial=retag)
        legal = match(parts, choices, ranges, initial=voiced)
        any_range = match(parts, choices, all_pairs, initial=legal)
        flags[arm] = hits >= 0
        flags[arm + "_active"] = voiced >= 0
        permissions[arm] = emitted
        permissions[arm + "_active"] = active
        if arm == "single":
            flags["legal"] = legal >= 0
            flags["pool"] = any_range >= 0
        else:
            for a, b in (("legal", legal), ("pool", any_range)):
                if not np.array_equal(
                    np.bincount(parts[flags[a]], minlength=NTRAIN),
                    np.bincount(parts[b >= 0], minlength=NTRAIN),
                ):
                    raise ValueError("Same pooled inventory must have same section maxima")
        metrics[arm] = counts(ref, issued).tolist()
        if metrics[arm][0] != sum(hits >= 0):
            raise ValueError("Published endpoint mismatch")
        if not np.all((any_range < 0) | same):
            raise AssertionError("Spurious match")
        score = data[arm + "_scores"]
        feasible = ranges[:, :NTRAIN]
        order = np.argsort(-np.where(feasible, score, -np.inf), axis=1, kind="stable")
        rank = np.argsort(order, axis=1)
        for k in (1, 2, 3, 4):
            flags[arm + f"_rank{k}"] = match(parts, choices, feasible & (rank < k)) >= 0
        extra = issued[issued[:, 3] >= NTRAIN, :4]
        for threshold in THRESHOLDS:
            label = arm + f"_cut{round(100 * threshold)}"
            permitted = feasible & (score >= threshold)
            flags[label] = match(parts, choices, permitted) >= 0
            decisions = list(select(pool, score, threshold))
            events = np.array([(*pool[i], k) for i, k in decisions], float).reshape(-1, 4)
            measured = np.vstack([events, extra])
            metrics[label] = counts(ref, measured).tolist()
            if threshold == 0.25 and (
                set(decisions) != set(zip(*np.nonzero(emitted[:, :NTRAIN]), strict=True))
                or metrics[label] != metrics[arm]
            ):
                raise ValueError("Cannot reproduce published threshold")
    permissions["pool"] = all_pairs
    # A proposal may use a different measured time, still once within a section.
    raw = data["raw"]
    ids = data["membership"]
    alternatives = np.where(ids >= 0, raw[ids.clip(min=0), 0], -1.0)
    alt = neighbors(ref, pool[:, 0], pool[:, 2], alternatives=alternatives)
    flags["member"] = match(parts, alt, all_pairs) >= 0
    flags["near_member"] = np.array(list(map(bool, alt)))
    flags["one_section_total"] = match(parts, choices, all_pairs, np.ones(len(pool), int)) >= 0
    for name, keep in (
        ("mono_repaired", (raw[:, 2] == 0) & (raw[:, 3] > 0)),
        ("mono_all", raw[:, 2] == 0),
        ("five_repaired", raw[:, 3] > 0),
        ("five_all", np.ones(len(raw), bool)),
    ):
        points = np.unique(raw[keep, :2], axis=0)
        edges = neighbors(ref, points[:, 0], points[:, 1])
        flags[name] = match(parts, edges, np.ones((len(points), NTRAIN), bool)) >= 0
        if name == "five_all":
            flags["near_raw"] = np.array(list(map(bool, edges)))
    for tol in (0.05, 0.15, 0.25):
        edges = neighbors(ref, pool[:, 0], pool[:, 2], tol)
        flags[f"pool{round(1000 * tol)}"] = match(parts, edges, all_pairs) >= 0
        flags[f"near{round(1000 * tol)}"] = np.array(list(map(bool, edges)))
    # Cross-check all independent section maxima with the published matcher.
    for k in np.unique(parts):
        group = parts == k
        for name, permitted in permissions.items():
            direct = counts(ref[group], pool[permitted[:, k]], section=False)
            if int(flags[name][group].sum()) != direct[0]:
                raise ValueError("Published matcher disagrees on a section")
    info = {}
    opp = data["proposals"]
    if len(opp) and any(neighbors(opp, pool[:, 0], pool[:, 2])):
        raise ValueError("A proposed pitch is already locally supported")
    union = np.vstack([pool, opp[:, :3]])
    edges = neighbors(ref, union[:, 0], union[:, 2])
    flags["extended"] = match(parts, edges, np.ones((len(union), NTRAIN), bool)) >= 0
    old_by_part = np.bincount(parts[flags["three"]], minlength=NTRAIN)
    for name in (
        "proposals",
        "sham",
        *(f"{mode}_{round(rate * 100)}" for rate in BUDGETS for mode in METHODS),
    ):
        add = data[name]
        est = np.vstack([data["three"][:, :4], add[:, :4]])
        result = counts(ref, est)
        net = int(result[0] - metrics["three"][0])
        if not 0 <= net <= len(add):
            raise ValueError("Adding hypotheses lost a hit")
        by_part = np.zeros((NTRAIN, 2), int)
        for k in np.unique(add[:, 3]).astype(int):
            by_part[k, 0] = int(sum(add[:, 3] == k))
            by_part[k, 1] = int(counts(ref[parts == k], est[est[:, 3] == k])[0]) - old_by_part[k]
        if by_part[:, 1].sum() != net:
            raise ValueError("Section gains disagree")
        info[name] = {
            "by_part": by_part.tolist(),
            "n": len(add),
            "hits": net,
            "section": result.tolist(),
            "pitch": counts(ref, est, section=False).tolist(),
            "absent_hits": int(counts(ref[~same], add)[0]),
        }
    stats = {}
    for name, mask in flags.items():
        stats[name] = np.bincount(parts[mask], minlength=NTRAIN).tolist()
    groups = {}
    for tol in (0.001, 0.050):
        codes = coincidences(ref, tol)
        for i, tag in enumerate(CLASSES):
            subset = codes == i
            label = f"{tag}_{round(1000 * tol)}"
            result = {"total": int(sum(subset)), "near": int(sum(same & subset))}
            for name, allowed in permissions.items():
                result[name] = (
                    interval(parts, choices, allowed, subset, int(flags[name].sum()))
                    if subset.any()
                    else [0, 0]
                )
            groups[label] = result
    return {
        "by_section": stats,
        "fixed_slots": limits,
        "doublings": groups,
        "metrics": metrics,
        "transfers": info,
        "pool_size": len(pool),
        "raw_size": len(raw),
    }
