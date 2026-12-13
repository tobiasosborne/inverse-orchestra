# Which inner lines can another performance confirm?

On eight Beethoven excerpts the reader found the correct section,
pitch and attack more often with **two recordings than one**, and
more often again with four. Mean F1 was 55.02%, 56.14% and 57.08%.
Hearing a second rendition helped in all eight excerpts. A copy of
the original recording made no difference.

**Development study.** These excerpts come from an already graded
panel, several from the same symphony. The [protocol](../../benchmarks/corroboration.md)
precedes the new forecasts. It does not undo earlier exposure.
The task also supplies the grouping of renditions by excerpt and
requires extra audio and compute. The [one-recording goal](../../ROADMAP.md)
remains unchanged.

## From performances to votes

We first [compare the two waveforms](bridge.md) without a score or
detected notes. The temporal map, relative transposition and support
weights are fixed at that point. The ordinary section listener then
generates its pooled candidates separately for each recording.

For a proposed attack at time *t* in the target, look for the
corresponding pitch in each companion within 160 ms of the mapped
time. [Matching](../../experiments/corroboration/pairs.py) maximizes
the number of available matches and then minimizes total squared lag
for each pitch. One attack in the companion cannot support two
repetitions in the target. An aligned note may support more than
one section at a single onset. The reader never invents an attack
time found only in the companion.

The [adjustment](../../experiments/corroboration/model.py) adds a
small linear term to the log odds of each section at the local onset.
Inputs include the companion's strongest and proposed section
probabilities, agreement within the local pitch, onset distance
and local listener evidence. Multiply the entire adjustment by the
absolute alignment weight and average over distinct companions.
Even an absent attack in an otherwise reliable passage can provide
a negative vote. With zero weight the unchanged scores reach the
same selector. New parts outside the twelve learned classes use the
same original prior. A section cannot double itself at one proposal.
The original 67 ms same-key suppression still applies.

The [training routine](../../scripts/corroboration_oof.py) made
40 sets of section probabilities on 01–10. Five outer folds each
excluded two excerpts with all their renditions. Inside each fold
a further two were hidden from the first stage while making training
examples for the second. Fifteen first-stage fits and five second-stage
fits took about 70 seconds on CPU. The final [adjustments](../../scripts/corroboration_fit.py)
fit seven coefficients for the local control and eighteen coefficients
for the paired method. Each was fitted separately for one and three
partners. Local assembly, recording alignment and attack selection
are identical across the main comparison.

## What changed on BSED

We [recorded](../../benchmarks/corroboration-first.json) 480 predictions
on 40 recordings before [grading](../../scripts/corroboration_grade.py).
Results below use 13–20, with 32 recordings, 14,153 target proposals and
12,260 reference events. Of 96 directed
pairings, 94 passed globally. Only part of a passing
alignment may be used. The four takes contribute equally inside each
excerpt and the eight excerpts contribute equally to each F1 percentage.

| Condition | Section 100 ms | Section 50 ms | Pitch 100 ms | Pitch 50 ms | Section and release |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 55.02 | 49.14 | 66.97 | 59.84 | 29.27 |
| Local adjustment, full weight | 54.68 | 48.77 | 66.37 | 59.27 | 28.82 |
| Local, one alignment | 54.56 | 48.64 | 66.44 | 59.35 | 28.87 |
| One partner | 56.14 | 50.01 | 67.82 | 60.40 | 29.61 |
| Local, three alignments | 54.56 | 48.65 | 66.30 | 59.23 | 28.86 |
| **Three partners** | **57.08** | **50.79** | **68.48** | **61.10** | **30.12** |
| One partner, displaced 5 s | 52.50 | 46.87 | 64.80 | 58.00 | 28.88 |
| One partner, section labels rotated | 46.12 | 40.99 | 66.36 | 59.58 | 24.87 |
| One partner, global gate alone | 56.46 | 50.64 | 67.76 | 60.68 | 29.50 |
| Same recording copied | 55.02 | 49.14 | 66.97 | 59.84 | 29.27 |
| Other work | 55.02 | 49.14 | 66.97 | 59.84 | 29.27 |
| Force the other work through | 48.72 | 43.71 | 60.48 | 54.54 | 27.40 |

All matches are one-to-one. The release column adds agreement on end
time within 50 ms or 20% of reference duration, whichever is larger,
to the 100 ms section test. The additional recordings change which
proposals survive, keeping their original sounding ends. The wrong-work
test uses pairs of excerpts selected by similar duration. The
synchronizer rejected all 40 wrong-work queries. Repeating the same
file hash checks only the duplicate guard. A re-encoded copy can
bypass it. The time and section permutations supply stronger tests
of specificity. A local fit trained under confidence weighting and
tested at full weight is a stress test. The training listener used
nested folds, whereas the deployed listener uses the full training
panel, so calibration can also drift. Removing local gating
helped moderately here, but the [missing-passage control](bridge.md)
shows why blindly trusting the whole path can be dangerous.

The mean gain against single was **2.06 points** with three companions
(95% paired excerpt bootstrap 1.31 to 2.75) and 1.11 with one (0.76
to 1.47). Against the matching local adjustment, three companions
gained 2.52 points (1.59 to 3.48). These 20,000 draws describe variation
within this panel. The historical calibration excerpts 11–12 gave
38.00%, 39.34% and 40.04% in the same one, two and four recording order.

| Excerpt | Single | One partner | Three partners |
| --- | ---: | ---: | ---: |
| 13 | 74.23 | 74.67 | 76.98 |
| 14 | 34.53 | 34.97 | 34.80 |
| 15 | 65.43 | 67.17 | 68.73 |
| 16 | 49.51 | 50.21 | 51.24 |
| 17 | 54.32 | 55.95 | 57.44 |
| 18 | 61.84 | 63.35 | 64.68 |
| 19 | 50.41 | 51.94 | 51.97 |
| 20 | 49.90 | 50.84 | 50.79 |

### Pooled counts and individual sections

With one partner the number of matches rose from 6,490 of 11,714
proposals to 6,858 of 12,577. Precision fell from 55.40% to 54.53%.
With three, 2,018 additions and 1,368 removals gave **426 more net
matches**, 6,916 of 12,364. Precision reached 55.94% and recall 56.41%.
The resulting pooled F1 of 56.17% differs from the equal-excerpt result.

| Section | Reference | Single | One partner | Three partners |
| --- | ---: | ---: | ---: | ---: |
| Flute | 504 | 49.95 | 50.34 | 50.05 |
| Oboe | 640 | 40.74 | 43.28 | 43.93 |
| Clarinet | 1,108 | 50.71 | 53.43 | 53.96 |
| Bassoon | 1,092 | 39.07 | 39.79 | 40.39 |
| Horn | 784 | 34.80 | 35.79 | 35.99 |
| Trumpet | 384 | 22.27 | 28.46 | 29.76 |
| Trombone | 8 | 0.00 | 0.00 | 0.00 |
| Timpani | 184 | 47.27 | 50.51 | 51.68 |
| Violin | 3,440 | 67.91 | 68.32 | 69.49 |
| Viola | 2,184 | 46.46 | 47.62 | 48.31 |
| Cello | 1,164 | 57.03 | 58.06 | 60.25 |
| Double bass | 768 | 68.84 | 71.45 | 72.19 |

The few spurious vocal assignments count in the total. No voice
appears in the reference. Trombone remains unmeasured in practice
with just eight reference events.

## Does that help a Mahler score?

In the [conditional follow-up](../../benchmarks/corroboration-andante.md)
the paired listener edged ahead in both 36-measure samples. But in
Amsterdam a **deliberately displaced** partner scored higher still.
Both samples cover the same 342 printed attacks, concentrated in 148
staff-and-measure cells. Both performances and the choice of a shorter
written unit were already known to us.

Each control and comparison received the frozen [large-dispute time
map](performances.md) at half the original written values. The DuPage
map remained unchanged. In Amsterdam the repair had removed twelve
excess bars. The native-unit comparison uses each first clock without
any of these changes. We [verified](../../scripts/corroboration_movement.py)
that each single control reproduced its archived score exactly. The new
time comparison between performances admitted 87.71% of 13,176 path
points. Its two routes differed by 20 ms at the median and by up to
1.56 seconds locally.

The [grade](../../scripts/andante_reading_grade.py) compares literal
bar, signature, pitch, part, offset, spelling and duration after
joining ties. The onset column counts matches before checking
signature, length and spelling. The next column shows exact hits /
predicted attacks inside the reviewed cells. F1 is in percent.

| Hearing | DuPage onsets | Exact / in scope | F1 | Amsterdam onsets | Exact / in scope | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single on original clock | 44 | 0 / 218 | 0 | 95 | 0 / 310 | 0 |
| Paired on original clock | 53 | 0 / 246 | 0 | 95 | 0 / 302 | 0 |
| Single | 107 | 57 / 218 | 20.36 | 170 | 93 / 341 | 27.23 |
| **Paired** | **119** | **64 / 246** | **21.77** | **171** | **97 / 336** | **28.61** |
| Local adjustment | 112 | 52 / 235 | 18.02 | 170 | 91 / 352 | 26.22 |
| Displaced 5 s | 94 | 45 / 197 | 16.70 | 164 | 96 / 316 | 29.18 |
| Global gate alone | 121 | 55 / 288 | 17.46 | 165 | 95 / 327 | 28.40 |
| Keep surviving desk assignments | 119 | 70 / 246 | 23.81 | 171 | 99 / 336 | 29.20 |
| Single with quartet length prior | 107 | 59 / 218 | 21.07 | 170 | 110 / 341 | 32.21 |
| Paired with quartet length prior | 119 | 68 / 246 | 23.13 | 171 | 108 / 336 | 31.86 |

In Amsterdam the wrong-time control loses a true exact hit relative
to the pair but writes twenty fewer in-scope attacks. That lifts F1.
It also loses seven correct onsets. These outcomes do not show that
accurate pairing is responsible for a printed-score gain there. In
DuPage, the paired case improves cello matches from 12 to 27 but
Violin I falls from 23 to 15. Preserving known desks recovers seven
of those eight Violin I matches. On the full MIDI proxy unique pitch
onset F1 rises from 50.48% to 52.48% for DuPage and 60.05% to 60.61%
for Amsterdam. This reference has only proxy status.

The [quartet prior](gatescore.md) was chosen for inspection after its
earlier results. Using the original pulse counts with shorter written
values, Amsterdam scored 22.09% single and 23.60% paired. For DuPage
that comparison coincides with the unchanged large-dispute clock.
The two automatic printed units still miss every exact match. The
additional audio cannot settle that notational convention.

## Verification

The BSED files, local section estimators, [alignment controls](bridge.md)
and [paired time runs](performances.md) must already be present. The
fit and prediction scripts pin their upstream artifacts. Keep the
original configured input paths when testing one stage. A new complete
chain with different local paths requires recording its new receipt
digests and paths separately.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
python -m pytest -q tests/test_corroboration.py
python -m scripts.corroboration_oof --out runs/corroboration/oof
python -m scripts.corroboration_fit --out runs/corroboration/fit
python -m scripts.corroboration_predict --out outputs/corroboration/first
python -m scripts.corroboration_grade outputs/corroboration/first "$BEETHOVEN_SEAL" --out outputs/corroboration/grade
python -m scripts.corroboration_movement --out outputs/corroboration/andante
python -m scripts.andante_reading_grade outputs/corroboration/andante/left "$LEFT_SEAL" --out outputs/corroboration/andante/left-grade
python -m scripts.andante_reading_grade outputs/corroboration/andante/right "$RIGHT_SEAL" --out outputs/corroboration/andante/right-grade
```

Use the independently retained digests printed at each stage. The
[training pins](../../benchmarks/corroboration.md), [Beethoven
forecasts](../../benchmarks/corroboration-first.json) and [24
movement editions](../../benchmarks/corroboration-movement-first.json)
record the first chain. Original grade seals follow.

| Run | SHA-256 |
| --- | --- |
| Beethoven | `5776e04852809a1316afd29c9eb454e75a980301f1d1c3ab90f2a5ad334ace49` |
| DuPage | `9e36be662e8d1ec3dcb57813dd6d884984fd3e60d1ece6711423b2c422d3f0d4` |
| Amsterdam | `022b6a00942c55794d9054baf93740024c5edde606c9dd5ab99b3fd6a1fb3db0` |
