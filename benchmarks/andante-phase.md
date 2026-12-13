# Is there a lag between musicians and the inferred pulse?

This is follow-up **development** after [inspecting the bass and
triplet errors](../docs/research/subdivision.md). In one recording
evenly spaced attacks were offset from the assigned beats. In both
recordings an older length treatment recovered more printed values.
No score coordinates, instrumentation, staff choices, note sequences
or error maps may enter the correction.

Keep all selected attacks, identities, bar times and total measures
unchanged. Estimate a continuous, shared delay trajectory that helps
the [local rhythm reader](../experiments/subdivision/) decide how to
group each desk. Always put the final notes back against their original
clock and reject any new position farther than 135 ms from the measured
attack. A different duration pass may change the inferred detached
articulation or the voice needed to print an overlap.

Compare `phase-length` with `base` for the two [earlier editions](corroboration-andante.md)
on their already selected large-count, shorter-unit time maps. Compare
pitch, desk, bar, signature, onset and duration first. Report the full
strict grade adding spelling, including every failure, and the loss
at each stage. The first automatic clock remains in the panel. Keep
the shorter single-concert control separate.

The [runner](../scripts/andante_phase.py) also isolates the length pass,
the local subdivision search, and the delay search. It compares using
all desks in one grid, removing smoothing, and borrowing the phase
within a beat from a matched performance. Displacing that partner by
five seconds is an additional control. Compare both independent and
combined attack selection, with a special check keeping surviving desk
identities. The measured time map is saved in this experiment. Nothing
changes the original sealed results, and no alternative chosen after
grading becomes a new primary.
