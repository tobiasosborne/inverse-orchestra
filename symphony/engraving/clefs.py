"""Use familiar alternate clefs for sustained register changes in print."""

from .pitch import STEPS, part_clef

_STAFF = {"bass": (18, 26), "tenor": (22, 30), "alto": (24, 32), "treble": (30, 38)}
_ALTERNATES = {
    "Bassoon": ("tenor",),
    "Horn": ("bass",),
    "Trombone": ("tenor",),
    "Viola": ("treble",),
    "Cello": ("tenor", "treble"),
    "Double bass": ("tenor",),
}


def _ledger_cost(positions, clef):
    low, high = _STAFF[clef]
    ledgers = (max(low - position, position - high, 0) // 2 for position in positions)
    return sum(max(count * count - 1, 0) for count in ledgers)


def clef_changes(layout, chair, interval):
    """Choose clefs at barlines with a switching cost and a conventional default."""
    default = part_clef(chair)
    alterations = _ALTERNATES.get(chair.part.name, ()) if chair else ()
    if not alterations:
        return {0: default}
    clefs = (default, *alterations)
    costs = {clef: (0 if clef == default else 8) for clef in clefs}
    history = []
    for i, bar in enumerate(layout.score.bars):
        positions = []
        heads = False
        for chords in layout.voices(chair, i).values():
            for chord in chords:
                start = layout.score.locate(chord.start)[0]
                key = layout.score.bars[start]
                heads |= chord.start >= bar.start
                for tone in chord.tones:
                    step, _, octave = interval.spell(
                        tone.attack.pitch, key.fifths, key.mode, spelling=tone.note.spelling
                    )
                    positions.append(octave * 7 + STEPS.index(step))
        transitions = {}
        candidate_costs = {}
        for clef in clefs:
            previous = min(
                clefs if heads else (clef,),
                key=lambda prior: (costs[prior] + 22 * (prior != clef), prior != clef),
            )
            switch = 22 * (previous != clef)
            editorial = 2 if positions and clef != default else 0
            candidate_costs[clef] = (
                costs[previous] + switch + editorial + _ledger_cost(positions, clef)
            )
            transitions[clef] = previous
        history.append(transitions)
        costs = candidate_costs
    clef = min(clefs, key=costs.get)
    changes = {}
    for i in range(len(history) - 1, -1, -1):
        previous = history[i][clef]
        if i == 0 or clef != previous:
            changes[i] = clef
        clef = previous
    return changes
