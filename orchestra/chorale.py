"""Decode a homophonic ensemble from a mixed waveform, optionally with an unordered roster."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from .chorale_parts import CATALOG, category
from .evidence import Event
from .notation import MAJOR, MINOR, Chord, Score
from .parts import PARTS
from .pulse import FPS, Grid, Q


@dataclass
class Slice:
    time: float
    strong: tuple[int, ...]  # Candidate indices, one per distinct pitch
    duplicates: dict[int, int]
    weak: tuple[int, ...]


def attacks(meta, repair, window=0.15):
    """Keep simultaneous same-pitch evidence until the part-writing decision."""
    strong = np.flatnonzero(repair > 0)
    if not len(strong):
        raise ValueError("No pitched attacks")
    groups = []
    for i in strong[np.argsort(meta[strong, 0])]:
        if not groups or meta[i, 0] - meta[groups[-1][0], 0] > window:
            groups.append([])
        groups[-1].append(int(i))
    out = []
    for group in groups:
        t = float(np.median(meta[group, 0]))
        main, more = {}, {}
        for j in sorted(group, key=lambda x: -repair[x]):
            p = int(meta[j, 2])
            if p in main:
                more.setdefault(main[p], j)
            else:
                main[p] = j
        weak = np.flatnonzero((repair == 0) & (abs(meta[:, 0] - t) < window / 2))
        out.append(
            Slice(
                t,
                tuple(main.values()),
                more,
                tuple(int(j) for j in weak if int(meta[j, 2]) not in main),
            )
        )
    return out


def rhythm(slices, beat):
    """Fit one tactus and bar phase. An eighth is the shortest subdivision."""
    times = np.array([s.time for s in slices])
    if len(times) < 3:
        raise ValueError("Need several attacks to infer the pulse")
    gaps = np.diff(times)
    peaks = find_peaks(beat[0], height=0, distance=round(FPS * 0.28))[0] / FPS
    # In a chorale the typical chord change lasts about one beat. Combine
    # its estimate with the beat track when they support the same tactus.
    pulse = np.median(gaps)
    evidence = np.diff(peaks)
    near = evidence[abs(evidence / pulse - 1) < 0.3]
    if len(near) >= 3:
        pulse = (pulse + np.median(near)) / 2
    steps = np.maximum(1, np.rint(2 * gaps / pulse)).astype(int)
    ticks = np.r_[0, steps.cumsum()] * (Q // 2)
    positions = np.arange(ticks[-1] // Q + 1)
    frame = np.rint(FPS * np.interp(positions * Q, ticks, times)).astype(int)
    # Downbeat logits are log odds. The common non-downbeat term cancels.
    ix = np.clip(frame[:, None] + np.arange(-4, 5), 0, len(beat[1]) - 1)
    accent = beat[1, ix].max(axis=1)
    fits = [
        (float(accent[phase::size].sum()), size, phase)
        for size in range(2, 7)
        for phase in range(size)
        if phase < len(positions)
    ]
    _, meter, pickup = max(fits)
    review = {
        "onsets_seconds": times.tolist(),
        "onsets_ticks": ticks.tolist(),
        "beat_times_seconds": (frame / FPS).tolist(),
        "downbeat_logits": accent.tolist(),
        "meter_candidates": [
            {"beats": m, "pickup": ph, "score": sc} for sc, m, ph in sorted(fits, reverse=True)
        ],
    }
    return ticks, float(pulse), meter, pickup, review


def estimate_width(meta, slices, pulse):
    """Count pitches still sounding after each onset, including held notes."""
    sounding = {}
    counts = []
    for s in slices:
        sounding = {p: end for p, end in sounding.items() if end > s.time + 0.2 * pulse}
        for j in s.strong:
            sounding[int(meta[j, 2])] = meta[j, 1]
        counts.append(len(sounding))
    width = Counter(counts).most_common(1)[0][0]
    if not 1 <= width <= 6:
        raise ValueError(f"{width} simultaneous lines outside small-ensemble model")
    return width


def align_entry(slices, meta, pulse, width):
    """Allow an anticipatory attack when the other lines enter during its sustain."""
    a, b = slices[:2]
    rows = (*a.strong, *b.strong)
    if (
        len(rows) == width
        and len({meta[j, 2] for j in rows}) == width
        and b.time - a.time < pulse / 2
        and all(meta[j, 1] > b.time + 0.2 * pulse for j in a.strong)
    ):
        entry = Slice(
            float(np.median(meta[list(rows), 0])),
            rows,
            a.duplicates | b.duplicates,
            a.weak + b.weak,
        )
        return [entry, *slices[2:]]
    return slices


def alternatives(prev, s, meta, repair, pulse, width):
    """Propose voicings with every player continuing, attacking or doubling.

    A row repeated in the same column at the next slice means a held note.
    Two slots may use the same new row when a unison collapsed to one peak.
    """
    new = {int(meta[i, 2]) for i in s.strong}
    held = [i for i in prev if meta[i, 1] > s.time + 0.2 * pulse and int(meta[i, 2]) not in new]
    core = [*s.strong, *held]
    # Extra slots can be filled from subthreshold peaks or unison hypotheses.
    options = [(i, 1.0 - np.log(max(0.01, float(meta[i, 4])))) for i in s.weak]
    options.extend((s.duplicates.get(i, i), 0.5 if i in s.duplicates else 3.0) for i in s.strong)
    if len(core) >= width:
        for keep in combinations(core, width):
            dropped = (Counter(core) - Counter(keep)).elements()
            loss = sum(4 * repair[j] if j in s.strong else 3 for j in dropped)
            yield keep, loss
        return
    need = width - len(core)
    # A short release can precede a written continuation. Allow these only
    # when the other evidence cannot supply enough active voices.
    if len(options) < need:
        options.extend((j, 5.0) for j in prev if j not in held and int(meta[j, 2]) not in new)
    for extra in combinations(options, need):
        yield (*core, *(j for j, _ in extra)), sum(cost for _, cost in extra)


def follow(slices, meta, repair, pulse, width):
    """Viterbi over ordered monophonic lines, penalizing large melodic leaps."""
    costs, back = {(): 0.0}, []
    for t, s in enumerate(slices):
        # Judge release overlap against the local subdivision, so a held bass
        # can survive a short passing note just before its own release.
        local = min(pulse, slices[t + 1].time - s.time) if t + 1 < len(slices) else pulse
        best, parent = {}, {}
        # If every ordinary assignment crosses voices, accept a shorter
        # measured overlap before rejecting a still-sounding player. This
        # cannot introduce a new pitch or reassign a sustained row.
        for overlap in (local, 0.0):
            for old, cost in costs.items():
                for rows, penalty in alternatives(old, s, meta, repair, overlap, width):
                    state = tuple(sorted(rows, key=lambda i: -meta[i, 2]))
                    # A continuing row must stay on the same desk.
                    if any(i in old and old[v] != i for v, i in enumerate(state)):
                        continue
                    motion = sum(
                        ((float(meta[i, 2]) - float(meta[j, 2])) / 5) ** 2
                        for i, j in zip(old, state)
                    )
                    total = cost + penalty + motion
                    if total < best.get(state, np.inf):
                        best[state], parent[state] = total, old
            if best:
                break
        if not best:
            raise ValueError(f"No supported full voicing at {s.time:.3f}s")
        costs = best
        back.append(parent)
    path = []
    end = min(costs, key=costs.get)
    for parent in reversed(back):
        path.append(end)
        end = parent[end]
    return np.array(path[::-1])


def roster_ids(names):
    by_name = {p.name.casefold(): i for i, p in enumerate(CATALOG)}
    by_name["french horn"] = by_name["horn"]
    try:
        roster = sorted(by_name[n.strip().casefold()] for n in names)
    except KeyError as exc:
        raise ValueError(f"Unknown instrument {exc.args[0]}") from exc
    if not 1 <= len(roster) <= 6 or len(set(roster)) != len(roster):
        raise ValueError("This decoder supports one to six distinct instrumental lines")
    return roster


def identify(path, meta, probs, instruments, roster=None):
    """Select a distinct instrumental colour per line from acoustic posteriors."""
    cols = {name: i for i, name in enumerate(instruments)}
    channels = {}
    for k, part in enumerate(PARTS if roster is None else CATALOG):
        name = category(part.name)
        if name in cols and (roster is None or k in roster):
            channels[k] = cols[name]
    if len(channels) < path.shape[1]:
        raise ValueError("The classifier lacks one or more requested instruments")
    rows = []
    for line in path.T:
        ids = np.unique(line)
        ps = meta[ids, 2]
        means = probs[ids].mean(axis=0)
        rows.append(
            [
                np.log(means[c] + 1e-8)
                - 5 * np.mean((ps < CATALOG[k].low) | (ps > CATALOG[k].high))
                for k, c in channels.items()
            ]
        )
    _, indices = linear_sum_assignment(rows, maximize=True)
    return [list(channels)[j] for j in indices]


def key_signature(pitches, durations):
    """Correlate the duration histogram with key profiles, favouring the final bass."""
    hist = np.bincount(
        (pitches.astype(int) % 12).ravel(),
        weights=np.repeat(durations, pitches.shape[1]),
        minlength=12,
    )
    z = (hist - hist.mean()) / max(hist.std(), 1e-6)
    fits = []
    for fifths in range(-6, 7):
        for mode, profile, relative in [("major", MAJOR, 0), ("minor", MINOR, 9)]:
            tonic = (7 * fifths + relative) % 12
            fit = z @ np.roll((profile - profile.mean()) / profile.std(), tonic)
            fit += 2 * (tonic == pitches[-1, -1] % 12) - 0.05 * abs(fifths)
            fits.append((fit, fifths, mode))
    return max(fits)[1:]


def decode(d, players=None, *, audio=None, bank=None):
    meta, repair = d["meta"], d["repair"]
    slices = attacks(meta, repair)
    ticks, pulse, meter, pickup, review = rhythm(slices, d["beat"])
    roster = roster_ids(players) if players is not None else None
    width = len(roster) if roster is not None else estimate_width(meta, slices, pulse)
    aligned = align_entry(slices, meta, pulse, width)
    if aligned is not slices:
        slices = aligned
        ticks, pulse, meter, pickup, review = rhythm(slices, d["beat"])
    path = follow(slices, meta, repair, pulse, width)
    labels = identify(path, meta, d["prob"], d["instruments"], roster)
    evidence = None
    if bank:
        from .chorale_timbre import classify

        candidates = None if roster is None else [CATALOG[k].name for k in roster]
        evidence = classify(audio, path, d, bank, candidates)
        evidence["network_assignment"] = [CATALOG[k].name for k in labels]
        ids = {part.name: i for i, part in enumerate(CATALOG)}
        if not all(name in ids for name in evidence["combined"]):
            raise ValueError(f"Unsupported score instrumentation {evidence['combined']}")
        labels = [ids[name] for name in evidence["combined"]]
    onset = np.array([s.time for s in slices])
    last = float(np.median(meta[path[-1], 1]))
    release_beats = (last - onset[-1]) / pulse
    # Editorial convention. A long terminal hold gets a fermata. Balance a
    # pickup by reserving its length as silence at the end if space allows.
    fermata = bool(release_beats >= 2.5)
    bar = meter * Q
    remaining = bar - (int(ticks[-1]) - pickup * Q) % bar
    length = max(Q // 2, round(2 * release_beats) * (Q // 2))
    if fermata:
        length = remaining - pickup * Q if remaining > pickup * Q else remaining
    stop = int(ticks[-1]) + length
    bars = np.arange(pickup * Q, stop + bar, bar)
    if pickup:
        bars = np.r_[0, bars]
    grid_times = np.interp(
        np.arange(0, bars[-1] + 1, Q),
        np.r_[ticks, stop, bars[-1] + bar],
        np.r_[onset, last, last + pulse * (bars[-1] + bar - stop) / Q],
    )
    grid = Grid(grid_times, bars, set())
    key, mode = key_signature(meta[path, 2], np.diff(np.r_[ticks, stop]))
    parts = {k: [] for k in labels}
    audit = []
    for t, (s, state) in enumerate(zip(slices, path)):
        for v, (j, k) in enumerate(zip(state, labels)):
            if t and path[t - 1, v] == j:
                continue
            start, end, p = meta[j, :3]
            event = Event(float(start), float(end), int(p), k, float(repair[j]), float(meta[j, 4]))
            line = parts[k]
            if line:
                line[-1].b = int(ticks[t])
            line.append(Chord(int(ticks[t]), stop, (event,)))
            source = (
                "second peak"
                if j in s.duplicates.values()
                else "weak peak"
                if j in s.weak
                else "shared peak"
                if j in state[:v]
                else "main"
            )
            audit.append(
                {
                    "part": CATALOG[k].name,
                    "pitch": int(p),
                    "tick": int(ticks[t]),
                    "row": int(j),
                    "onset": float(start),
                    "release": float(end),
                    "source": source,
                }
            )
    info = {
        "meter": meter,
        "pickup": pickup,
        "ticks_per_quarter": Q,
        "pulse_seconds": pulse,
        "fifths": key,
        "mode": mode,
        "parts": [CATALOG[k].name for k in labels],
        "terminal_beats": float(release_beats),
        "fermata": fermata,
        "slices": len(slices),
        "attacks": audit,
    }
    review["ending"] = {
        "measured_quarters": float(release_beats),
        "written_ticks": length,
        "silence_ticks": int(bars[-1]) - stop,
        "fermata": fermata,
        "rule": "Balance the pickup under a long terminal hold"
        if fermata
        else "Round the measured release to the nearest eighth",
    }
    info["notation_evidence"] = review
    if roster is not None:
        info["supplied_instruments"] = [CATALOG[k].name for k in roster]
    if evidence is not None:
        info["timbre"] = evidence
    return Score(grid, parts, key, mode, {}), info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("runs/chorale/acoustic"))
    parser.add_argument(
        "--players", nargs="+", help="Unordered, distinct instrument names, one per line"
    )
    parser.add_argument(
        "--bank", type=Path, help="Optional wind timbre model from scripts.chorale_bank"
    )
    args = parser.parse_args()
    digest = hashlib.sha256(args.audio.read_bytes()).hexdigest()
    features = args.cache / (digest + ".npz")
    if not features.exists():
        from .listen import Listener

        Listener().extract(args.audio, features)
    with np.load(features) as data:
        if str(data["sha256"]) != digest:
            raise ValueError("Feature cache and waveform disagree")
        score, info = decode(dict(data), args.players, audio=args.audio, bank=args.bank)
    from .chorale_print import publish

    args.output.mkdir(parents=True, exist_ok=True)
    info["sha256"] = digest
    (args.output / "decisions.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        {
            k: v if k != "attacks" else len(v)
            for k, v in info.items()
            if k not in ("timbre", "notation_evidence")
        },
        flush=True,
    )
    publish(score, info, args.output)


if __name__ == "__main__":
    main()
