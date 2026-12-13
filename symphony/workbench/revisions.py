"""A named editorial alternative from one frozen hearing, with a reversible event diff."""

from dataclasses import asdict, dataclass
from pathlib import Path

UNITS = ("original", "shorter", "longer", "regroup")
RHYTHMS = ("original", "triplets", "lengths", "phase", "phase-lengths")
PITCH_NAMES = ("original", "keys", "letters", "both")
WEIGHTS = Path("runs/orthography/model/model.json")
SHA256 = "0fe16d2638207f7ce675073ec3f17192b67ab76e81abbe180c353bc177105a41"


@dataclass(frozen=True)
class Revision:
    unit: str = "original"
    rhythm: str = "original"
    spelling: str = "original"

    def __post_init__(self):
        if self.unit not in UNITS or self.rhythm not in RHYTHMS or self.spelling not in PITCH_NAMES:
            raise ValueError("Unrecognized revision policy")
        if self.unit == self.rhythm == self.spelling == "original":
            raise ValueError("Select --unit, --rhythm or --spelling to issue an alternative")


def _unit(score, choice):
    """Reuse the inferred tempo map, retaining acoustic identities and desks."""
    import numpy as np

    from experiments.chamber.length import interpret
    from experiments.conductor import Clock
    from experiments.values import revise
    from symphony.movement import revalue
    from symphony.placement import place
    from symphony.score import PPQ

    if len(score.bars) > 1 and score.bars[-1].short:
        raise ValueError("Rescaling a score with a clipped final bar is unsupported")
    ticks, seconds = np.array(score.clock).T
    edges = np.array([0, *[b.stop for b in score.bars]]) / PPQ
    clock = Clock(
        seconds,
        ticks / PPQ,
        edges,
        tuple(b.meter for b in score.bars),
        float(edges[1]) if score.bars[0].short else 0.0,
        source="sealed score",
    )
    other = revalue(clock, choice)
    candidate, placement = place(score.attacks, other, keep_desks=True, separate_releases=True)
    return interpret(revise(candidate, move=False)), placement


def _spans(score):
    from orchestra.parts import PERC
    from symphony.engraving.pitch import spell_concert

    result = {}
    for n, a in score.rows():
        index, offset = score.locate(n.start)
        key = score.bars[index]
        name = (
            None if a.part == PERC else n.spelling or spell_concert(a.pitch, key.fifths, key.mode)
        )
        result[n.attack] = {
            "bar": index + 1,
            "offset": offset,
            "ticks": n.stop - n.start,
            "voice": n.voice,
            "detached": n.detached,
            "concert_spelling": name,
        }
    return result


def compare(original, changed):
    if changed.attacks != original.attacks or len(original.bars) != len(changed.bars):
        raise ValueError("An alternative changed the hearing or bar count")
    changes = []
    a, b = _spans(original), _spans(changed)
    for i in sorted(a.keys() | b.keys()):
        if a.get(i) != b.get(i):
            event = original.attacks[i]
            changes.append(
                {
                    "attack": i,
                    "desk": event.chair.code,
                    "pitch": event.pitch,
                    "before": a.get(i),
                    "after": b.get(i),
                }
            )
    return {
        "events": changes,
        "changed_events": len(changes),
        "newly_written": sorted(b.keys() - a.keys()),
        "newly_unwritten": sorted(a.keys() - b.keys()),
        "bars": [
            {"index": i + 1, "before": asdict(left), "after": asdict(right)}
            for i, (left, right) in enumerate(zip(original.bars, changed.bars, strict=True))
            if left != right
        ],
    }


def revise(original, policy, *, root):
    """Use only the original decision ledger and independently pinned model."""
    if not isinstance(policy, Revision):
        raise TypeError("Expected a revision policy")
    candidate = original
    details = {"format": "inverse-orchestra/editorial-revision-1", "policy": asdict(policy)}
    if policy.unit != "original":
        candidate, details["placement"] = _unit(original, policy.unit)
    if policy.rhythm == "triplets":
        from experiments.subdivision import revise as triplets

        candidate, details["rhythm"] = triplets(candidate)
    elif policy.rhythm == "lengths":
        from experiments.values import revise as lengths

        candidate = lengths(candidate, move=False)
    elif policy.rhythm in ("phase", "phase-lengths"):
        from experiments.phase_grid import revise as phrasing

        candidate, details["rhythm"] = phrasing(
            candidate, duration=policy.rhythm == "phase-lengths"
        )
    if policy.spelling != "original":
        from experiments.orthography import load, propose, rekey

        path = Path(root) / WEIGHTS
        if not path.is_file():
            raise ValueError(f"Missing {path}. See docs/research/orthography.md for the local fit.")
        model = load(path, SHA256)
        if policy.spelling in ("keys", "both"):
            candidate = rekey(candidate, model)
        if policy.spelling in ("letters", "both"):
            candidate = candidate.with_spellings(propose(candidate, model))
        details["spelling_model"] = SHA256
    diff = compare(original, candidate)
    if policy.unit == "original" and (
        diff["newly_written"] or diff["newly_unwritten"] or candidate.clock != original.clock
    ):
        raise ValueError("A local edit altered the clock or attack inventory")
    before = set(original.alignment(0.135)["outside"])
    after = set(candidate.alignment(0.135)["outside"])
    if after - before:
        raise ValueError("A local edit introduced an unsupported onset")
    details.update(diff)
    details["outside_tolerance"] = sorted(after)
    return candidate, details
