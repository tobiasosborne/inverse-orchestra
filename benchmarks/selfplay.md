# Can the orchestra teach the listener a new piece?

## Scope

This is synthetic development, with one distinct evaluation composition.
The author of the protocol previously wrote and rendered *A Lantern
in the Reeds*. Its score, sound and instrumentation are therefore
familiar to the developer. The new listener and its fitted weights
must receive no examples of that work before the first sealed
forecast. No artist recording, annotated concert, published music by
another composer, previous grade or historical performance profile
is an input. Use existing fitted synthesis banks and detector weights
locally under their original terms. No network access is required.

The question is transfer within a family of simulated players.
Successful transfer cannot establish that the calibration improves
a live concert, separates real singers or recovers a written score.

## Split by original composition

Use locally composed pieces, authored separately from the evaluation
work. The following SHA-256 values pin the score generators.

| Use | Source | SHA-256 |
| --- | --- | --- |
| Fit | The Turning Stair, `scripts/library_listen.py` | `13c68d21f1f9d27609a08bed002bdc087014bfc798e0a4f46d837bcc62f33fda` |
| Fit | Aubade in D minor, `scripts/colours_listen.py` | `662a0a3011caacc51ca44483aea00d839d7c372eeaa40d70e9ba3ca1d2bc02ad` |
| Fit | Still Water, First Light, `scripts/cantabile_listen.py` | `70c5f490c38782e6a354e859cbfb11b6e3180fb0cbd59b3b4a3467097059c7f1` |
| Fit / development | Calls / Crossing Light, `experiments/acoustics/music.py` | `a30333721cb3ce50ca95ab58aafa3277ddf34cc0218c68cbfe0ef86d9386be89` |
| Evaluation | A Lantern in the Reeds, `scripts/visiting_piece.py` | `0417efa5927ba9a586ab95d92c5e3c0fcd398b8028cdd0ad462f55ab6b23fd38` |

For teaching only, allow alternate playable orchestrations, section
substitutions, transpositions and different player seeds. Use one
synthesized solo line at a time. The exercise with choir can give
its choral lines to instruments. Use a further independently
composed development exercise if needed to check voices and colors.
Keep all orchestration variants of a theme together. No fitting on
development examples. Tune cutoffs and compare alternatives there.

## Two synthetic rooms

Render each teaching score and the fixed evaluation score from the
musical events and analytic controls. Use the same dry performance
for a given score across both rooms. Keep pitch, dynamics, velocities
and singer instructions fixed across rooms. Use the neutral ensemble
of the visiting renderer, its 24 kHz stereo output, and only the
following new room and recorder settings. The unlisted recording
filters are neutral.

| Code | Decay in s | Late gain | Side gain | Bass dB | Air dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Near | 1.05 | 0.21 | 1.20 | −1.5 | +2 |
| Far | 2.65 | 0.85 | 0.53 | +2 | −3 |

Use a fresh evaluation player seed of 46071. The original theme,
score events, desk instructions, vowels and clock must remain fixed.
Normalize each recording with one constant gain. Use no real stems,
impulse responses or residuals. Retain all artifacts locally.

## Release order and controls

1. Publish this protocol before fitting. Only synthesize and listen
   to fitting and development works at this stage.
2. Commit the listener code, model hashes, selection rules and
   command settings before generating the new evaluation recordings.
   Use separate processes for rendering, anonymous listening and
   grading. Pass a single anonymized waveform to each listening
   process. Do not provide its room, name, actual duration curve,
   score, beat map, score boundaries, known attacks, lineup, player
   seeds or the companion waveform. File hashes may identify a cache
   or output only. No timing or pitch proposals from the generator
   enter the listener. All controls run on every recording.
3. Save and seal all first predictions with source, model and input
   hashes. Publish their seal before opening the generated answers
   in grading. Preserve all failures. Later experiments are development.

The fixed baseline is the ordinary single-recording five-view
section listener, joint method at 0.25 with its additional families
and original drum handling, as in `experiments.orchestral_evidence`.
Its section receipt SHA-256 is
`38c22fdf8232729b1d0ff833d05ba1975810351ad64086a28487ec2fde4ebb58`.
Use the frozen acoustic weights manifest `scripts/models.sha256`
with SHA-256 `815de5fd2e46d8e424f6b6f0d303f94eaca197c9a4a826b930b32677090ce286`.
Use all pitched labels from `orchestra.parts`. Do not suppress
unanticipated sections because of the known target lineup.

The primary adapted method learns on both rooms. Also fit separate
models on only the Near and only the Far examples. Compare their
matched and mismatched results **at grading only**. They never select
a model using recording identity at inference. Include a control that
changes section assignments with the original predicted event inventory
fixed, and a calibration control that omits new waveform evidence.
Compare the original decision threshold and a development-adjusted
one. Pin final settings and any other controls before the test.

## Assessment

The primary result is section F1 at 100 ms. Require exact concert MIDI
pitch, correct section, and a one-to-one maximum-cardinality onset
match. Both unisons and repeated notes count as separate attacks.
Pool counts within each take, then average the two F1 scores with
equal weight. Report counts, precision, recall and both room results.
Also measure section F1 at 50 ms, pitch and onset F1 ignoring section
with one-to-one matches, and 100 ms section matches additionally
requiring release agreement within the greater of 50 ms or 20% of
the reference duration. Use the actual input score events as labels
with no alignment search. These labels denote performed commands,
not measured pressure peaks or per-player jitter. Every section counts,
including missed voices and instruments. Report individual sections
and false positives outside the score. The two mixes share one score
and one dry performance. They are not independent test works.
