# Additional verification before the Amsterdam choral grade

The [concert plan](festival.md) names role confusion and failures.
The first frozen choral grader compares pitch sets and raises on a
missing estimate. It does not evaluate section identity. Keep it
unchanged. The [companion evaluator](../scripts/festival_voices.py)
runs the frozen grader on a successful prediction, checks its results
against the union of the four sampled parts, and additionally measures
the following on the same waveform-to-MIDI alignment.

- Micro F1 matching the vocal section as well as the pitch, each
  section's individual pitch F1 and exact set coverage of voiced frames.
- Surplus calls in unvoiced frames, target pitches over the four-slot
  capacity and events collapsed by merging unisons.
- A sealed failure attempt scores zero for all four methods. Missing
  or damaged sealed artifacts are integrity errors.

This supplement was written after the source download and before the
first Amsterdam finale inference. No new observation from that movement
informed the grading rule. The singer worker has no reference files
mounted. Its fixed module also contains the original host grading
function and MIDI identifier. The four-line assumption and selection
of the finale are supplied by the experiment. No movement-blind claim
is made.

## Development replay

Before the new concert run, the isolated worker reproduced each of the
six stored arrays, including 1,179 event rows and three pitch-set
controls, on the previously exposed DuPage recording. The input was
mounted with its MP3 suffix after a failed development container
probe. The new source is an untagged PCM waveform. Both the original
pitch evaluator and the new role diagnostic reproduced the archived
DuPage totals of 64.70% for pitch and 39.70% for pitch with section.
The four live readings are narrower than the earlier full set of
development ablations.

| Development receipt | SHA-256 |
| --- | --- |
| Isolated vocal forecast | `247b12e9a2c1f42746b774d3db33b48ed49b18602788db3b5583063baaf20b31` |
| Original pitch grade | `88ffb29038e2ba7a9ca49058886ca3381d0ee810ceec6336494bc54695d65dde` |
| Replayed pitch grade | `5ef5d51e92764bd7e757611234ebbb68efedf42a6b45baa716cca0af4480308d` |
| Role diagnostic | `32ea719a17fcbf6f2a70b258ac0d6f8fa7a0679a882aede04ff60fb36b690c78` |
