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

## External clock transfer on MusicNet

**The larger gain on KRAISLER did not consistently transfer.** The new reader improved absolute score-onset F1 on six of eight Beethoven sonatas. The work-weighted mean rose from 15.00% to 17.96%. The paired 95% bootstrap interval for the +2.96 point difference was −12.59 to +17.55 points. Pooling individual notes reversed the sign. These results leave the direction of transfer uncertain.

This separate check uses the [existing MusicNet panel](external-duet.md) and its [fixed first 40 seconds per recording](../../benchmarks/external-duet.md). The project had already opened these annotations for the earlier audio-event study. We froze the new reader on KRAISLER, locked the score-coordinate protocol, and saved all 44 written predictions before inspecting the MusicNet label values for this study. Both readers used the same previously sealed Fusion events and acoustic features for each recording. Neither used a reference offset, recording-specific scale correction, or another take. All 44 scores passed the schema, event ledger and MIDI checks.

The 22 recordings cover 19 movements of eight sonatas. We average recordings within a movement, movements within a sonata, and sonatas equally. The paired intervals use the same bootstrap scheme as above with the sonata as the sampling unit.

| Transfer measure (%) | Original | Fixed reader |
| --- | ---: | ---: |
| Absolute score-onset F1, sonatas weighted equally | 15.00 | 17.96 |
| Absolute score-onset F1, recordings weighted equally | 16.49 | 19.62 |
| Absolute score-onset F1, pooled attacks | 19.83 | 19.12 |
| Also requiring the named duration, sonatas weighted equally | 8.36 | 9.94 |
| Clock within an eighth of a quarter at labeled attacks | 8.73 | 14.76 |
| Elapsed score time within an eighth of a quarter over four-second spans | 32.24 | 39.87 |

| Sonata | Original onset F1 | Fixed onset F1 | Change (points) |
| --- | ---: | ---: | ---: |
| Op. 12 No. 1 | 2.42 | 6.27 | +3.85 |
| Op. 12 No. 2 | 0.86 | 1.29 | +0.43 |
| Op. 12 No. 3 | 43.41 | 1.84 | −41.57 |
| Op. 23 | 6.25 | 6.51 | +0.26 |
| Op. 30 No. 2 | 7.20 | 9.22 | +2.02 |
| Op. 30 No. 3 | 13.71 | 34.02 | +20.31 |
| Op. 47 | 10.26 | 49.41 | +39.15 |
| Op. 96 | 35.85 | 35.09 | −0.76 |

### Limits of the external labels

MusicNet provides score coordinates and aligned sample times. Its CSV files lack printed bar numbers. We read the exported MusicXML, merge ties and sum the actual lengths of all preceding bars, including the pickup. A primary match needs the player, MIDI pitch and absolute quarter-note onset to agree one-to-one with the supplied `start_beat`. We allow a decimal storage tolerance of 0.005 quarter around each representable multiple of 1/24 quarter. Twenty off-grid labels remain in the denominator of 8,708 attacks. The original reader matched 1,700 of 8,435 estimates. The new reader matched 1,640 of 8,444. An absolute onset can coincide even when the predicted meter is wrong, particularly for repeating pitches. This endpoint cannot establish bar or meter accuracy.

The additional duration score compares against the nominal length of `note_value`. Sixteen unsupported or unknown values remain in the denominator. The field `end_beat` contains a length that often differs from the nominal value. The median ratio of this length to the named duration is 0.50 in recordings 2463 and 2466 and 1.96 in 2627. We leave all three in the panel without rescaling and treat duration agreement as a diagnostic only.

The clock check interpolates between predicted pulses at the labeled physical attack times and extrapolates with the adjacent period at the ends. Nine recordings have a nonzero first `start_beat`. An unobserved initial rest can move the entire absolute clock. To examine local stability separately, we added an elapsed-time diagnostic after inspecting the schema. For each distinct attack time it uses the next annotated attack at least four seconds later and compares the two elapsed quarter counts. For example, on recording 2571, 94.4% of local spans match while none of the absolute clock positions does.

After the [external event experiment](external-duet.md), run these commands from the repository root. The [inference script](../../scripts/metre_external.py) refuses to replace an existing output tree. The [grader](../../scripts/metre_external_grade.py) verifies the files and reference hashes, then writes a separate report under `outputs/metre/musicnet/`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.metre_external
python -m scripts.metre_external_grade
```

| MusicNet artifact | SHA-256 |
| --- | --- |
| Frozen inputs and protocol | `40b13a56624215eae2c4058ec24332bbbf1b97cc1f03b46d4f6da7b9932ca270` |
| Written prediction seal | `6464aa34e26db2dc40f3f2de0426168443dc58cb2430999fc8134b78ad951e3f` |
| Transfer report | `34e596681a215902d3ec577639d200bc92917dfa24a080702ed2312dda2f1cdb` |

[MusicNet v1](https://doi.org/10.5281/zenodo.5120004) is by John Thickstun, Zaid Harchaoui and Sham M. Kakade ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The pretrained acoustic models' exposure to this collection is unknown.

The sealed MusicNet XML files are intermediate measurements. Their writer inherited a KRAISLER rights line that does not apply to these excerpts. Keep those internal files with the original seal. Use the MusicNet attribution above for the source recordings. The [standalone reader](duet-cross.md) strips benchmark-specific credits from new, unlabelled drafts.
