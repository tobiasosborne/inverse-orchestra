"""Audio-only refinements developed after the first benchmark was scored."""

import itertools
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from .audio import SR
from .rhythm import cluster


def pickup_context(data, spec, cache, digest):
    """If the signal was already active at sample zero, test preceding silence."""
    first = float(data["meta"][data["repair"] > 0, 0].min())
    env = data["env"]
    if first < 0.25 or env[: round(first * 50)].mean() < 0.1 * np.median(env):
        return data
    file = Path(cache) / (digest + "-edge.npz")
    if not file.exists():
        from orchestra.listen import Listener, retune

        track = np.pad(spec.samples, (SR, SR))
        more = Listener().pitched(track, retune.ratio(track))
        more["meta"][:, :2] -= 1
        np.savez_compressed(file, **more, sha256=digest)
    with np.load(file) as more:
        if str(more["sha256"]) != digest:
            raise ValueError("Incompatible cached edge analysis")
        extra = (
            (more["meta"][:, 0] < first - 0.15)
            & (more["repair"] > 0.7)
            & (more["meta"][:, 1] > 0.10)
        )
        data = dict(data)
        for k in ["meta", "repair", "prob", "shape", "emb", "hidden"]:
            data[k] = np.concatenate([data[k], more[k][extra]])
    return data


def prepare(strong, weak, spec):
    changes = []
    # Within-pitch suppression requires a substantial overlap in time.
    # Preserve two convincing separate attacks, including unisons.
    kept = []
    for n in sorted(strong, key=lambda x: -(x.strength + 0.25 * x.attack)):
        conflict = next(
            (
                m
                for m in kept
                if m.p == n.p
                and min(m.b, n.b) - max(m.a, n.a) > 0.67 * min(m.b - m.a, n.b - n.a)
                and (abs(n.a - m.a) < 0.12 or n.strength < 0.75)
                and n.strength < 0.94
            ),
            None,
        )
        if conflict:
            changes.append({"rule": "nested detection", "row": n.row, "retained": conflict.row})
        else:
            kept.append(n)
    kept.sort(key=lambda x: x.a)
    ends = np.array([np.median([q.a for q in g]) for g in cluster(kept, 0.16)])
    base = np.median(np.diff(ends))
    quick = [n for n in kept if n.b - n.a < 0.32 * base]
    ornaments = []
    for group in cluster(quick, base * 0.79):
        if len(group) < 3 or group[-1].a - group[0].a < 0.2 * base:
            continue
        for n in group:
            kept.remove(n)
            ornaments.append(n)
            changes.append({"rule": "separate ornament", "row": n.row})
    for n in list(kept):
        if n.b - n.a > 0.40 * base:
            continue
        # A very brief semitone slide can be split into a spurious note
        # when only a high partial is apparent over the other strings.
        neighbor = next(
            (
                x
                for x in kept
                if abs(n.p - x.p) == 1 and abs(x.a - n.b) < 0.08 and x.b - x.a > 2 * (n.b - n.a)
            ),
            None,
        )
        if neighbor is None:
            continue
        line = spec.lane(n.p)[2][(spec.t >= n.a) & (spec.t < n.b)].mean(0)
        if line[0] < line[2:].max() * 0.22 and line[1] < line[2:].max() * 0.22:
            changes.append(
                {"rule": "unsupported passing peak", "row": n.row, "retained": neighbor.row}
            )
            kept.remove(n)
    # Give a rapid ornament and its principal note the same metrical
    # position. Retain the actual times in the waveform analysis.
    for group in cluster(ornaments, base * 0.79):
        host = [
            n
            for n in kept
            if group[0].a <= n.a <= group[-1].a + 0.24 * base and n.b - n.a > 0.5 * base
        ]
        if not host:
            continue
        anchor = min(n.a for n in host)
        for n in host:
            n.anchor = anchor
    return kept, ornaments, changes


def pedal_breaks(groups):
    bass = np.array([min(n.p for n in g) for g in groups])
    starts = np.r_[0, np.flatnonzero(np.diff(bass)) + 1]
    lengths = np.diff(np.r_[starts, len(bass)])
    return starts[lengths >= 5], lengths[lengths >= 5]


def clock_groups(groups, times, seed, d):
    """Find a reliable pulse train from regular local maxima in the beat channel."""
    b, _down = d["beat"]
    ix = find_peaks(b, distance=max(4, round(50 * seed * 0.65)), height=0.4)[0]
    pts = ix / 50.0
    if len(pts) < 8:
        return None
    periods = np.diff(pts)
    if np.mean(abs(periods / seed - 1) < 0.25) < 0.78:
        return None
    if 0.68 * seed < pts[0] - times[0] < 1.32 * seed:
        pts = np.r_[times[0], pts]
    if abs(pts[0] - times[0]) > 0.2 * seed:
        return None
    # Prefer the start of an attack cluster when notes are rolled.
    spacing = np.median(np.diff(pts))
    k = np.arange(len(pts))
    t = np.interp(times, pts, k)
    beyond = times > pts[-1]
    t[beyond] = k[-1] + (times[beyond] - pts[-1]) / spacing
    return t, pts


def meter_cues(groups, times, seed, d):
    """Detect rhythmic structure lost by treating all local beat peaks equally."""
    begins, widths = pedal_breaks(groups)
    ostinato = widths.sum() >= len(groups) * 0.50 and len(begins) >= 2
    beat = clock_groups(groups, times, seed, d)
    return (begins if ostinato else []), beat


def bow_changes(notes, weak, ticks, seconds, grid, spec, info, edits):
    """Distinguish a real coordinated bow change from one held note."""
    from dataclasses import replace

    from orchestra.pulse import Q

    for n in list(notes):
        if n.y - n.x < 2 * Q:
            continue
        for t in grid.bars[1:-1]:
            if not n.x < t < n.y:
                continue
            t = int(t)
            if t - n.x != n.y - t:
                continue
            sec = float(np.interp(t, ticks, seconds))
            together = [q for q in notes if q.x == t]
            preceding = [q for q in notes if q.y == t]
            support = any(a.p == b.p and a.x == n.x for a in preceding for b in together)
            hint = any(q.p == n.p and abs(q.a - sec) < 0.14 for q in weak)
            # If a line usually rearticulates at every bar, a trough in the
            # fundamental is evidence for an otherwise masked bass attack.
            f = spec.lane(n.p)[2][:, 0]
            pulse = info["pulse_seconds"]

            def rms(lo, hi, f=f, sec=sec, pulse=pulse):
                y = f[(spec.t >= sec + lo * pulse) & (spec.t < sec + hi * pulse)]
                return float(np.mean(y)) if len(y) else 0

            depth = rms(-0.015, 0.1) / max(1e-8, np.sqrt(rms(-0.24, -0.1) * rms(0.22, 0.38)))
            bass = all(n.p < q.p for q in notes if q is not n and n.x <= q.x < n.y)
            regular = sum(
                1 for q in notes if q.p <= n.p + 7 and q.x in grid.bars and q.y - q.x == t - n.x
            )
            if (support and hint and spec.continuous(n.p, sec) < 0.78) or (
                bass and regular >= 2 and depth < 0.68
            ):
                after = replace(n, x=t, a=sec)
                n.y = t
                n.b = sec
                notes.append(after)
                edits.append(
                    {
                        "rule": "coordinated bow change",
                        "row": n.row,
                        "tick": t,
                        "trough": float(depth),
                    }
                )
                break


def shared_boundaries(notes, ticks, seconds, spec, info, edits):
    """Where two players converge, recover which voice stayed at the pitch."""
    for earlier in notes:
        for later in notes:
            if later.p != earlier.p or not earlier.x < later.x < earlier.y < later.y:
                continue
            if later.attack > 0.22:
                continue
            # A quiet, superimposed onset belonging to a moving inner part.
            # Continue the original pitch up to the nearest well-supported
            # attack while its fundamental is still present.
            amp = spec.lane(earlier.p)[2][:, 0]
            base = np.median(amp[(spec.t >= earlier.a) & (spec.t <= earlier.b)])
            actual = earlier.y
            for t, sec in zip(ticks, seconds):
                if t <= actual or (t - earlier.y) > 12:
                    continue
                since = spec.t > np.interp(actual, ticks, seconds)
                zone = amp[since & (spec.t < sec)]
                if not len(zone) or np.median(zone) < base * 0.4:
                    break
                actual = int(t)
            if actual > later.y:
                edits.append(
                    {
                        "rule": "moving through sustained pitch",
                        "rows": [earlier.row, later.row],
                        "until": actual,
                    }
                )
                later.y, earlier.y = earlier.y, actual
                later.b, earlier.b = earlier.b, float(np.interp(actual, ticks, seconds))


def fine_timing(lines, info):
    """Resolve uneven subdivisions at half a sixteenth, using release evidence."""
    for line in lines:
        for left, right in itertools.pairwise(line):
            if right.x - left.x != 3 or right.y - right.x != 3 or left.x % 6:
                continue
            if abs(left.b - right.a) > 0.14:
                continue
            total = right.b - left.a
            ratio = (right.a - left.a) / total
            if 0.67 < ratio < 0.87:
                right.x = left.y = left.x + 4.5
                info["boundary_edits"].append(
                    {"row": right.row, "rule": "dotted pair", "to": right.x}
                )


def decorate(score, info, spec):
    """Attach brief runs to the closest playable principal note on each line."""
    from orchestra.chorale_parts import CATALOG
    from orchestra.engrave import spell

    ornaments = info.get("ornaments", [])
    info["graces"] = []
    if not ornaments:
        return
    blocks = []
    for o in sorted(ornaments, key=lambda x: x["onset"]):
        if not blocks or o["onset"] - blocks[-1][-1]["end"] > 0.13:
            blocks.append([])
        blocks[-1].append(o)
    scale = {(7 * score.key + j) % 12 for j in (0, 2, 4, 5, 7, 9, 11)}
    for group in blocks:
        begin = min(o["onset"] for o in group)
        end = max(o["end"] for o in group)
        hosts = {
            k: c for k, c, n in score.rows() if abs(n.start - end) < 0.16 and n.end - end > 0.21
        }
        if not hosts:
            continue
        parts = {}
        for o in group:
            k = min(hosts, key=lambda k: abs(hosts[k].notes[0].pitch - o["pitch"]))
            if abs(hosts[k].notes[0].pitch - o["pitch"]) <= 5:
                parts.setdefault(k, []).append(o["pitch"])
        # If both players begin a parallel scalar turn and one disappears
        # under an existing sustained note, seek an acoustic confirmation.
        for k, seq in parts.items():
            c = hosts[k]
            p = c.notes[0].pitch
            if len(seq) == 2 and seq[-1] == p and abs(seq[0] - p) <= 2:
                side = int(np.sign(p - seq[0]))
                partner = any(
                    len(v) == 3
                    and v[1] == hosts[j].notes[0].pitch
                    and (v[1] - v[0]) * side > 0
                    and (v[2] - v[1]) * side > 0
                    for j, v in parts.items()
                )
                if side and partner:
                    neighbor = next(
                        p + side * i for i in range(1, 4) if (p + side * i) % 12 in scale
                    )
                    amp = spec.lane(neighbor)[2]
                    part = amp[(spec.t >= end - (end - begin) / 3) & (spec.t < end)]
                    early = amp[(spec.t >= begin) & (spec.t < begin + (end - begin) / 3)]
                    sounding = any(
                        v.pitch == neighbor and v.start < begin and v.end > begin
                        for _, _, v in score.rows()
                    )
                    if (
                        sounding
                        and len(early)
                        and len(part)
                        and np.max(part[:, :4].mean(0) / (early[:, :4].mean(0) + 1e-8)) > 1.3
                    ):
                        seq.append(neighbor)
                        info["boundary_edits"].append(
                            {
                                "rule": "inferred parallel grace",
                                "part": CATALOG[k].name,
                                "to": neighbor,
                                "tick": c.a,
                            }
                        )
            for index, q in enumerate(seq):
                step, alt, octave = spell(q, score.key)
                info["graces"].append(
                    {
                        "part": CATALOG[k].name,
                        "staff": k,
                        "tick": c.a,
                        "order": index,
                        "pitch": q,
                        "step": step,
                        "alter": alt,
                        "octave": octave,
                    }
                )
