# Recovering the written pulse of a duet

**Post-test development.** On the eight previously graded violin and piano excerpts, changing how we count beats and bars raised exact written-note F1 from 2.80% to 39.92%. We reused the sealed audio detections. In 12 of 24 mixtures the two exported parts had the correct sequence of measure lengths and meters. A complete grid still leaves mistakes in the notes and durations.

The [original blind result](duet.md) stands. We inspected alignments, scores and failure cases for the dry development and test excerpts while designing these rules. Only the small automatic comparison of pulse settings described below holds out performances. A fresh panel is required to estimate transfer. All three conditions of a piece share a performance, and every piece features the same two musicians.

## What changed

One inserted bar can move every later note to the wrong measure. An individual beat detector can therefore score well in seconds while the written score fails. The decoder uses three kinds of evidence to limit that error.

1. The [pulse tracker](../../experiments/metre/pulse.py) estimates a typical beat period from the autocorrelation of note attacks, acoustic beat probabilities and bar accents. It adds votes at multiples of each candidate period. A dynamic program then tracks local period, time and phase in three- and four-pulse cycles. A penalty for drifting from the global period helps it keep counting when the acoustic model starts marking only alternate beats. Explicit tempo resets allow changes at boundaries.
2. Bass attacks and the return of the piano after a long solo support a downbeat. The third pulse of a four-beat cycle can carry a secondary accent. An isolated opening attack can occupy a single stretched pickup. When the piano leaves and returns on two strong chords and the soloist accelerates into the return, the reader can interpret a long pause and pickup as one stretched measure.
3. The [written interpretation](../../experiments/metre/score.py) checks for recurring halves, thirds, quarters and sixths of the pulse. It measures the magnitude of the mean complex phase of note attacks at each subdivision. For example, four evenly spaced attacks per pulse can make the fourth harmonic strong while the second cancels. This supports a half-note pulse. Triplet subdivisions can support compound time. The existing duet routines place notes on the resulting grid, choose hands, estimate durations and export.

The callable `experiments.metre.score.arrange(d, events)` returns a duet `Draft`. It reads `d["beat"]` (beat and downbeat logits at 50 Hz), optional `d["base"]` native detections for a missed entrance, and rows of onset seconds, offset seconds, MIDI pitch and player (0 piano, 1 violin). It has no score, identity, room or cross-recording input. It requires no additional weights.

## Measurement

The [written protocol](../../benchmarks/duet-notation.md) joins ties and requires exact player, pitch, measure index, within-measure onset and duration in quarter notes. The onset column omits duration. Beat and downbeat F1 use a 70 ms tolerance. We average the three rooms per performance, then the performances equally. Meter and grid are counts of mixtures. The study validates the MusicXML schema, independently compares the score with its event ledger, and checks MIDI timing against that ledger. No export failed.

| Exposed panel | Written F1 | Onset F1 | Beat F1 | Downbeat F1 | Initial meter | Complete grid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, 8 test works | 2.80 | 8.54 | 78.69 | 59.53 | 3/24 | 0/24 |
| Fixed reader | 39.92 | 59.69 | 81.95 | 72.80 | 21/24 | 12/24 |
| Development-selected settings | 39.84 | 59.83 | 81.91 | 72.69 | 21/24 | 13/24 |
| Original, 4 development works | 49.16 | 65.45 | 94.05 | 88.82 | 9/12 | 6/12 |
| Fixed reader | 54.45 | 76.72 | 95.34 | 94.80 | 12/12 | 9/12 |
| Leave-one-performance-out settings | 54.47 | 76.64 | 95.24 | 94.41 | 12/12 | 9/12 |

The automatic comparison uses three choices for the pulse cost, bar cost, tempo smoothing and period penalty. For each development fold, the other three dry development excerpts choose one setting by mean exact written F1. The held-out performance uses this setting for all three rooms. The four dry development excerpts together select the flexible setting for the entire exposed test panel. Neither the controls nor the test grades participate in automatic selection. The decoder design itself used post-test diagnostics, so this procedure checks sensitivity to those four parameters only.

On the eight test performances the fixed reader improved seven. A paired bootstrap over performances gives a descriptive gain of 37.12 percentage points with a 95% interval of +24.19 to +47.54 (20,000 draws, seed 6251). This interval cannot correct for having seen the material. The fixed reader scored 41.31% in dry, 44.79% in studio and 33.65% in hall. Requiring the correct piano hand reduces the overall 39.92% to 36.27%, and also requiring spelling gives 34.70%.

| Exact written F1 by excerpt | 04 | 05 | 09 | 10 | 14 | 15 | 19 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1.92 | 1.06 | 0.74 | 4.15 | 2.89 | 3.59 | 3.24 | 4.78 |
| Fixed reader | 41.18 | 0.79 | 47.54 | 52.76 | 28.96 | 54.84 | 34.22 | 59.04 |

## Where the gain comes from

Each control removes one feature of the fixed reader. The differences overlap and cannot be added.

| Control | Development written F1 | Exposed test written F1 |
| --- | ---: | ---: |
| Fixed reader | 54.45 | 39.92 |
| Remove the global period penalty, retaining the candidate range | 41.78 | 29.33 |
| Remove the piano re-entry bonus and stretched cadence rule | 54.45 | 38.27 |
| Always count the recovered pulses as quarters in groups of three or four | 42.58 | 26.92 |

The unit decision matters especially in excerpts 09 and 20. Both fall below 2% when every inferred pulse is taken as a quarter note. The phrase cues help mainly on 04 and 19. The global period penalty sometimes hurts. Excerpt 15 reaches 64.66% without it and 54.84% with it. Its reference contains meter changes that the fixed-meter reader cannot express.

Excerpt 05 remains a clear failure. Dense repeated attacks and an ambiguous pulse produce 3/4 in every mix against a 2/2 score. The hall mix of 19 produces 33 measures against 65, even with the opening meter correct. A useful next experiment would keep competing pulse rates alive until the ends of multiple phrases. Recovering a single tempo for the recording can hide a factor-of-two ambiguity. The gap between onset and exact written F1 also calls for better duration inference when voices in the same hand overlap.

## Reproduction

Complete the [original KRAISLER run](duet.md) through grading in the research environment. The [study script](../../scripts/metre_study.py) verifies the first prediction files and written digests, then writes a separate development report and local scores under `outputs/metre/`. It requires the already released reference files for grading. It does not retrain the player models.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.metre_study
python -m pytest -q tests/test_metre.py
```

| Artifact | SHA-256 |
| --- | --- |
| Preserved test event seal | `d7c43cb9c14be8c00d33d684cb5fa0a0676c35a2d2be20b4de0f2ce6acd4d08b` |
| Preserved test written seal | `52b472b9a6902d5fcfbaff495ca393a7da8e27692494443f165b7d0521d853da` |
| Development report including controls | `9a78b20caa97a4b0a886f0c15e6bbb1c9267c0c20598e34a999c368b43ee70e1` |

[KRAISLER v1.0](https://doi.org/10.5281/zenodo.21082251) is by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae Won and Juhan Nam ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The recordings, annotations, generated scores and fitted models stay local.
