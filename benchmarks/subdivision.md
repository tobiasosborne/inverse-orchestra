# A different subdivision on every desk

**Development, informed by a failure on exposed material.** The
[previous score samples](corroboration-andante.md) revealed a repeated
bass figure. Many of its pitches are in the right measure but on a
binary grid. The [standard reader](../symphony/quantize.py) allows the
ternary alternative only in a 24-tick cell. Its 3/8 bars get a 36-tick
cell. This diagnosis prompted the experiment. No location, part, pitch,
pattern or count from a source score may be supplied to the reader.

Keep the detected attacks, staff, bar times, clock knots, meter, key and
selection of written notes fixed in every comparison. Infer subdivisions
from performance times within each staff. Where a ternary run is supported,
allow different placements and matching lengths on that staff. Preserve
the original score as a separate arm. Report edits, failed exports and
scores on all covered notes, including missing sections.

The main outcome is exact written F1 in each of the **two known Andante
recordings** comparing `desk` with `original` at the frozen single-concert
`shorter` clock. This explicit alternative uses a previously identified
choice of printed unit. Also report the automatic native clock before
and after, and changes with the paired clock, prior-only lengths,
combined acoustic evidence and retained desk assignments. Treat the
36-measure sample as unrepresentative. The double bass alone contributes
108 of 342 notes. Report counts for all other parts separately.

Controls share a grid between desks, remove the cost of switching
division, or move only onsets with durations retained when possible.
A separate control uses the previous ten-quarter window method with
its own duration reader. Count failures explicitly.

Also check collateral effects on the [existing audio-only chamber and
live ledgers](../docs/research/gatescore.md). Compare elapsed pitch and
section onset, then add literal duration for the 34 URMP recordings.
Use the named duration and pitch-only onset for the nine Cambini
recordings. These are development diagnostics with their original clocks.
Do not declare promotion based on any single work or choose a replacement
by trying different strengths on the sample.
