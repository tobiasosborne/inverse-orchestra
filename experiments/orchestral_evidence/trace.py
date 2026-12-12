"""Reconcile raw view rows, section scores and accepted attacks without changing a score."""

from collections import Counter

import numpy as np

from experiments.polyphony import pool
from experiments.polyphony.select import distinct
from experiments.sections import pool as legacy
from experiments.sections.context import scores
from orchestra.parts import NTRAIN, PARTS, PERC


class Trace:
    """Raw row IDs refer to the five verified input blocks, before any windowing."""

    def __init__(self, blocks, mono=False):
        self.times = [d["meta"][:, 0] for d in blocks]
        self.seen = [np.zeros(len(b["meta"]), np.int32) for b in blocks]
        self.hidden = {1, 2} if mono else set()
        self.rows = []
        self.absorbed = []

    def add(self, blocks, left, right, margin, weights, *, joint=False):
        active = [(k, d) for k, d in enumerate(blocks) if k not in self.hidden and len(d["meta"])]
        if not active:
            return
        origin = np.concatenate([np.arange(len(d["meta"])) for _, d in active])
        view = np.concatenate([np.full(len(d["meta"]), k, int) for k, d in active])
        raw = np.concatenate([d["meta"] for _, d in active])
        confidence = np.concatenate(
            [0.03 + 0.68 * scores(d, weights)[0] + 0.29 * d["repair"] for _, d in active]
        )
        strength = np.where(view == 0, 1.3, 1.0) * confidence
        t, _, pitch = raw[:, :3].T
        if joint:
            t, pitch = t.astype(float), pitch.astype(float)
            index = legacy.clusters(t, pitch, strength, view, len(blocks))
        else:
            index = pool.clusters(t, pitch, strength, view)
        w = legacy.gather(strength, index)
        w /= w.sum(axis=1, keepdims=True)
        meta = np.einsum("ij,ij...->i...", w, legacy.gather(raw, index))
        order = (
            np.argsort(meta[:, 0], kind="stable")
            if joint
            else np.lexsort((meta[:, 2].round(), meta[:, 0]))
        )
        ids = order[(meta[order, 0] >= left) & (meta[order, 0] < right)]
        # Views are sorted by time. Convert tile-local input positions to
        # global positions using the first row retained in each channel.
        offsets = np.array([np.searchsorted(v, left - margin) for v in self.times])
        origin += offsets[view]
        main = index[ids]
        absolute = np.where(main >= 0, origin[main], -1)
        for k, seen in enumerate(self.seen):
            np.add.at(seen, absolute[absolute[:, k] >= 0, k], 1)
        if joint:
            # The pinned grouping consumes every raw neighbor within 55 ms,
            # even if another row supplies this same channel's winning vote.
            selected = index[index >= 0]
            omitted = np.setdiff1d(np.arange(len(raw)), selected)
            rank = np.empty(len(raw), int)
            rank[np.argsort(-strength, kind="stable")] = np.arange(len(raw))
            pivots = index[
                np.arange(len(index)), np.where(index >= 0, rank[index], len(raw)).argmin(axis=1)
            ]
            number = {int(k): len(self.rows) + i for i, k in enumerate(ids)}
            for lost in omitted:
                eligible = np.flatnonzero(
                    (pitch[pivots] == pitch[lost]) & (abs(t[pivots] - t[lost]) <= 0.055)
                )
                owner = eligible[np.argmin(rank[pivots[eligible]])]
                if int(owner) in number:
                    winner = index[owner, view[lost]]
                    if winner < 0:
                        raise ValueError("Unexplained loss of a channel vote")
                    self.absorbed.append(
                        [
                            number[int(owner)],
                            int(view[lost]),
                            int(origin[lost]),
                            int(origin[winner]),
                            float(t[lost] - t[winner]),
                        ]
                    )
                    self.seen[view[lost]][origin[lost]] += 1
        self.rows.extend(
            zip(
                meta[ids, 0].tolist(),
                meta[ids, 2].round().astype(int).tolist(),
                absolute.tolist(),
                strict=True,
            )
        )

    def verify(self, meta):
        if len(meta) != len(self.rows) or any(
            abs(row[0] - t) > 1e-8 or row[2] != p
            for row, (t, p, _) in zip(meta, self.rows, strict=True)
        ):
            raise ValueError("The audit could not reproduce proposal order")

    def coverage(self):
        consumed = Counter(r[1] for r in self.absorbed)
        return [
            {
                "input": len(seen),
                "votes": int(seen.sum()) - consumed[k],
                "same_view_loss": consumed[k],
                "mono_excluded": k in self.hidden,
                "unaccounted": [] if k in self.hidden else np.flatnonzero(seen == 0).tolist(),
                "multiple_owners": np.flatnonzero(seen > 1).tolist(),
            }
            for k, seen in enumerate(self.seen)
        ]


def decisions(trace, evidence, attacks, *, joint):
    """Explain every scored cell and name the stronger proposal behind each veto."""
    trace.verify(evidence.meta)
    base = evidence.scores("joint") if joint else evidence.scores
    extra = evidence.prior[:, NTRAIN:] * evidence.support[:, None]
    values = np.column_stack([base, extra])
    chosen = Counter((a.source, a.part) for a in attacks if a.part != PERC)
    accepted = {}
    for i, k in chosen:
        a, _, p = evidence.meta[i, :3]
        accepted.setdefault((k, p), []).append((float(a), i))
    counts = Counter()
    blocked = []
    rows = []
    for i, (_, pitch, views) in enumerate(trace.rows):
        start, end = evidence.meta[i, :2]
        status = []
        for k, part in enumerate(PARTS):
            threshold = (0.25 if joint else 0.24) if k < NTRAIN else 0.36
            if k == PERC:
                flag = "P"
            elif not part.low <= pitch <= part.high:
                flag = "R"
            elif values[i, k] < threshold:
                flag = "L"
            elif (i, k) in chosen:
                flag = "D" if chosen[i, k] > 1 else "A"
            else:
                possible = [
                    j
                    for a, j in accepted.get((k, pitch), ())
                    if abs(start - a) < 0.067
                    and values[j, k] >= values[i, k]
                    and (joint or not distinct(evidence.meta, evidence.present, i, j))
                ]
                if not possible:
                    raise ValueError("No preceding accepted neighbor for suppressed attack")
                j = min(possible, key=lambda j: (-values[j, k], j))
                flag = "N"
                blocked.append([i, k, j, float(start - evidence.meta[j, 0])])
            status.append(flag)
            counts[flag] += 1
        rows.append(
            {
                "start": float(start),
                "end": float(end),
                "pitch": pitch,
                "views": views,
                "support": float(evidence.support[i]),
                "scores": values[i].tolist(),
                "outcomes": "".join(status),
            }
        )
    return {
        "proposals": rows,
        "outcomes": dict(counts),
        "suppressed": blocked,
        "same_view_loss": trace.absorbed,
        "raw": trace.coverage(),
    }


def drum_groups(hits, pitched, drums):
    """Give the raw rows behind each independent percussion decision."""
    starts = np.array([v.start for v in pitched])
    result = []
    for p in np.unique(hits[:, 1]):
        ids = np.flatnonzero(hits[:, 1] == p)
        for group in np.split(ids, np.flatnonzero(np.diff(hits[ids, 0]) > 0.172) + 1):
            t = hits[group[0], 0]
            confidence = float(hits[group, 2].max())
            if np.searchsorted(starts, t + 1) - np.searchsorted(starts, t - 1) < 3:
                reason = "insufficient context"
            elif 41 <= p <= 53 and confidence >= 0.65:
                reason = "timpani route"
            elif confidence < 0.845:
                reason = "below threshold"
            else:
                reason = "selected"
            result.append(
                {
                    "start": float(t),
                    "pitch": int(p),
                    "rows": group.tolist(),
                    "score": confidence,
                    "reason": reason,
                }
            )
    if Counter((r["start"], r["pitch"]) for r in result if r["reason"] == "selected") != Counter(
        (a.start, a.pitch) for a in drums
    ):
        raise ValueError("Percussion trace mismatch")
    return result


def event_records(attacks, evidence, *, joint):
    result = []
    for attack in attacks:
        k, i = attack.part, attack.source
        row = {
            "source": i,
            "start": attack.start,
            "end": attack.end,
            "pitch": attack.pitch,
            "section": k,
            "desk": attack.chair.desk,
            "velocity": attack.velocity,
            "confidence": attack.confidence,
            "affinity": attack.affinity,
        }
        if k == PERC:
            row["reason"] = "primary percussion"
        elif k >= NTRAIN:
            row["reason"] = "additional family"
        elif joint:
            row["reason"] = "joint"
            row["components"] = [
                float(x)
                for x in (
                    evidence.boosted[i, k],
                    evidence.forest[i, k],
                    evidence.prior[i, k] * evidence.support[i],
                )
            ]
        else:
            row["reason"] = (
                "second chair"
                if attack.chair.desk > 1
                else "trombone fallback"
                if k == 6
                else "graph"
            )
            row["second_score"] = float(evidence.together[i, k])
        result.append(row)
    return result


def transfer(original, adjusted, offers):
    """Independently identify the offer behind each change, checking the actual output."""
    from dataclasses import replace

    groups = {(a.pitch, a.start) for a in original if a.part < NTRAIN}
    starts = offers.meta[:, 0]
    links = []
    for pitch, t in groups:
        lo, hi = (
            np.searchsorted(starts, t - 0.035),
            np.searchsorted(starts, t + 0.035, side="right"),
        )
        links.extend(
            (abs(t - starts[j]), -offers.support[j], pitch, t, j)
            for j in range(lo, hi)
            if offers.meta[j, 2] == pitch
        )
    taken = set()
    owner = {}
    eligible = {(p, t) for _, _, p, t, _ in links}
    for _, _, p, t, j in sorted(links):
        if j not in taken and (p, t) not in owner:
            taken.add(j)
            owner[p, t] = j
    counts = Counter()
    rows = []
    for i, (before, after) in enumerate(zip(original, adjusted, strict=True)):
        pair = before.pitch, before.start
        j = owner.get(pair) if before.part < NTRAIN else None
        row = {"joint_event": i, "offer": int(j) if j is not None else None, "end": after.end}
        expected = before.end
        if before.part >= NTRAIN:
            reason = "outside model"
        elif j is None:
            reason = "competing onset" if pair in eligible else "no nearby proposal"
        else:
            reason = "hold ratio"
            scale = float(
                (offers.ends[j, before.part] - offers.starts[j])
                / (offers.meta[j, 1] - offers.meta[j, 0])
            )
            expected = before.start + (before.end - before.start) * scale
            row.update(ratio=scale, delta_s=float(offers.meta[j, 0] - before.start))
        if replace(before, end=expected) != after:
            raise ValueError("Retimed event changed outside the calibrated hold")
        counts[reason] += 1
        counts["changed"] += int(abs(before.end - after.end) > 1e-8)
        row["reason"] = reason
        rows.append(row)
    return rows, {
        "eligible_groups": len(groups),
        "matched_groups": len(owner),
        "retimed": dict(counts),
    }
