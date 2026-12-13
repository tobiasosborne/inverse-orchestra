"""Re-check pitch links and expose the two written ledgers for a return."""

from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction

from symphony.engraving import spell_concert
from symphony.score import PPQ

_TOLERANCE = Fraction(1, 24)


def _note(score, number, written, attack):
    bar = score.bars[number]
    offset = written.start - bar.start
    duration = written.stop - written.start
    letter, alter, octave = spell_concert(attack.pitch, bar.fifths, bar.mode)
    accidental = "♯" * max(0, alter) + "♭" * max(0, -alter)
    size = bar.stop - bar.start
    return {
        "id": written.attack,
        "pitch": attack.pitch,
        "name": f"{letter}{accidental}{octave}",
        "code": attack.chair.code,
        "desk": attack.chair.label,
        "voice": written.voice,
        "offset": offset,
        "length": duration,
        "onsetText": str(Fraction(offset, PPQ)),
        "durationText": str(Fraction(duration, PPQ)),
        "phase": float(Fraction(offset, size)),
        "extent": float(min(1, Fraction(offset + duration, size))),
        "size": size,
        "writtenTick": written.start,
        "acousticOnset": attack.start,
        "support": round(attack.confidence, 3),
        "affinity": round(attack.affinity, 3),
        "detached": written.detached,
    }


def notation_events(score):
    """Index the written attacks, which can differ from raw detector proposals."""
    starts = [bar.start for bar in score.bars]
    by_id = {}
    by_bar = defaultdict(set)
    for written, attack in score.rows():
        i = bisect_right(starts, written.start) - 1
        by_id[written.attack] = _note(score, i, written, attack)
        by_bar[i].add(written.attack)
    return by_id, by_bar


def editorial_changes(first, second):
    """Describe written differences after pitch/phase pairing has finished."""
    labels = (
        ("code", "Desk"),
        ("offset", "Onset"),
        ("length", "Duration"),
        ("voice", "Voice"),
        ("detached", "Staccato"),
        ("name", "Spelling"),
    )
    return [label for field, label in labels if first[field] != second[field]]


def _ids(values):
    ids = list(values)
    if any(type(index) is not int for index in ids) or len(ids) != len(set(ids)):
        raise ValueError("An aligner attack ID must be an integer used once")
    return set(ids)


def _bar(score, pair, ordinal, comparison, events, by_bar):
    a, b = pair.first + ordinal, pair.other + ordinal
    confirmed = pair.common[ordinal]
    if (comparison["left"], comparison["right"]) != (a, b) or comparison[
        "confirmed"
    ] is not confirmed:
        raise ValueError("An alignment row disagrees with its hypothesis")
    matches = tuple(comparison["matches"])
    residual_a = tuple(comparison["only_left"])
    residual_b = tuple(comparison["only_right"])
    if (
        _ids([*(x for x, _ in matches), *residual_a]) != by_bar[a]
        or _ids([*(y for _, y in matches), *residual_b]) != by_bar[b]
    ):
        raise ValueError("Alignment does not partition the two written bars")

    rows = []
    stats = Counter()
    for u, v in matches:
        first, second = events[u], events[v]
        delta = abs(
            Fraction(first["offset"], first["size"]) - Fraction(second["offset"], second["size"])
        )
        if first["pitch"] != second["pitch"] or delta > _TOLERANCE:
            raise ValueError("A pitch or bar-phase link disagrees with the original attacks")
        if confirmed:
            changes = editorial_changes(first, second)
            stats["matched"] += 1
            stats["exact"] += not any(label in changes for label in ("Desk", "Onset", "Duration"))
            stats["changed"] += bool(changes)
            rows.append(
                {
                    "a": first,
                    "b": second,
                    "changes": changes,
                    "kind": "changed" if changes else "shared",
                }
            )

    if confirmed:
        stats.update(onlyA=len(residual_a), onlyB=len(residual_b))
        rows.extend({"a": events[u], "b": None, "changes": [], "kind": "onlyA"} for u in residual_a)
        rows.extend({"a": None, "b": events[v], "changes": [], "kind": "onlyB"} for v in residual_b)
    else:
        # A low-support position retains both independent ledgers intact.
        rows.extend(
            {"a": events[u], "b": None, "changes": [], "kind": "provisional"} for u in by_bar[a]
        )
        rows.extend(
            {"a": None, "b": events[v], "changes": [], "kind": "provisional"} for v in by_bar[b]
        )
    rows.sort(
        key=lambda row: (
            min(note["phase"] for note in (row["a"], row["b"]) if note is not None),
            (row["a"] or row["b"])["pitch"],
            (row["a"] or row["b"])["id"],
        )
    )
    first_label = 0 if score.bars[0].short else 1
    return {
        "a": a,
        "b": b,
        "aNumber": a + first_label,
        "bNumber": b + first_label,
        "confirmed": confirmed,
        "aCount": len(by_bar[a]),
        "bCount": len(by_bar[b]),
        "stats": {key: stats[key] for key in ("matched", "exact", "changed", "onlyA", "onlyB")},
        "rows": rows,
    }


def compare_returns(score, pairs, aligner):
    """Use a supplied alignment and independently verify every returned ID."""
    events, by_bar = notation_events(score)
    output = []
    for pair in pairs:
        if (
            pair.first < 0
            or pair.other < pair.first + pair.length
            or pair.other + pair.length > len(score.bars)
            or pair.length <= 0
            or len(pair.common) != pair.length
        ):
            raise ValueError("Repeat hypothesis is outside the written draft")
        supplied = tuple(aligner(score, pair))
        if len(supplied) != pair.length:
            raise ValueError("Aligner did not return every proposed bar pair")
        bars = [_bar(score, pair, i, row, events, by_bar) for i, row in enumerate(supplied)]
        counts = Counter()
        for bar in bars:
            counts.update(bar["stats"])
        output.append(
            {
                "first": pair.first,
                "other": pair.other,
                "length": pair.length,
                "supported": sum(bool(item) for item in pair.common),
                "stats": dict(counts),
                "bars": bars,
            }
        )
    return output
