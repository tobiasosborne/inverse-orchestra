# The chamber transfer trial

**The first reading recovered many performed notes but seldom recovered the written score.** Across 24 unfamiliar recordings of 17 works, audio alone reached 85.54% F1 for pitch, instrument and onset within 100 ms. Requiring the actual nominal MIDI bar, time signature, exact position and duration gave **4.55%**. Fifteen recordings scored zero under the latter rule. Giving the system the roster and allowing a second player on the same pitch raised those results to 91.90% and 5.31%.

The [primary hypothesis](../../benchmarks/chamber-decision.md) failed. The recording-specific profile did not reliably outperform either the shared bank or a profile from other recordings. Keep line tracking. Treat the fitted profiles and extra unisons as experimental options.

## Design

We used [URMP](../../benchmarks/chamber-transfer.md), coordinated recordings of individual musicians combined into mono mixtures. There is no live orchestral room in this test. The [pinned pretrained detector](https://huggingface.co/kobimusic/dettato/blob/a0d1e354d282c4ed458b83b287065587979b053e/README.md) includes URMP solo recordings in synthetic training mixtures. It provides no per-take exclusion list for this panel. The split holds out works from our own fit, and overlap in the underlying performed material remains possible. We developed on ten other recordings. The reader received no score or timing information. The two roster-free readings ran before the sorted list of instruments was passed to the other methods.

The [frozen study](../../benchmarks/chamber-decision.md) made 16 predictions per recording. All 384 attempts produced MusicXML, MIDI and independently checked ledgers in 845 seconds on a workstation with one RTX 3090 and six CPU export workers. This includes 733 seconds of initial observation for approximately 2,926 seconds of music. The [first seal](../../benchmarks/chamber-seal.json) was published in `8258c15` before the grader obtained any test annotations or score files. All 105 reference files are local. A [published filename inconsistency](chamber-reference.md#post-seal-metadata-correction) blocked the first grading attempt. The original freeze is retained. The corrected grader uses the original predictions.

All means below first average takes of a work, then give the 17 work abbreviations equal weight. The 95% intervals resample paired work differences with 20,000 draws and seed 6251. The panels share some players. The intervals are exploratory and do not adjust for multiple comparisons.

## Acoustic and written results

F1 percentages. The first three columns use exact pitch with a 100 ms tolerance. Section adds instrument, desk also requires the recorded player index. Elapsed span requires exact onset and duration from score tick zero and correct section. Nominal span instead requires ordinal bar, literal meter, rational onset within the bar, duration and section. These comparisons join ties in the delivered XML.

| Reading | Pitch | Section | Desk | Elapsed span | Nominal span |
| --- | ---: | ---: | ---: | ---: | ---: |
| Audio alone | 95.01 | 85.54 | 77.97 | 12.70 | 4.55 |
| Audio alone without portfolio in roster choice | 95.02 | 85.58 | 76.59 | 12.89 | 4.56 |
| Roster, direct labels | 94.35 | 85.79 | 69.92 | 11.07 | 4.96 |
| Roster, common acceptance mask | 94.79 | 86.24 | 70.27 | 11.21 | 5.02 |
| Line tracking | 94.79 | 91.43 | 85.98 | 13.06 | 5.26 |
| Shared bank | 94.79 | 91.58 | 86.02 | 13.06 | 5.29 |
| Recording-specific fit | 94.79 | 91.63 | 86.21 | 12.83 | 5.29 |
| Other recordings | 94.79 | 92.29 | 86.70 | 13.57 | 5.32 |
| Fit rotated among desks | 94.79 | 77.47 | 62.69 | 12.12 | 4.70 |
| Opening fit | 94.79 | 92.07 | 86.87 | 13.49 | 5.32 |
| Including the portfolio in the line search | 94.79 | 91.97 | 86.49 | 13.20 | 5.30 |
| Allow a second player | 95.03 | 91.90 | 86.52 | 12.89 | 5.31 |

The strong pitch proposals come largely from the pretrained detector. At fixed pitch proposals, the [line search](../../experiments/chamber/trajectory.py) improved section F1 by 5.19 percentage points over independent assignment, interval +2.54 to +8.32. The audio-only system recovered 17 of 24 rosters exactly. The mixed classifier changed just two inventory decisions and left that total unchanged. The two audio-only estimates differ little despite the improvement on development.

- The fitted profile changed section F1 relative to shared by +0.05 points, interval −0.48 to +0.45. Relative to profiles from other recordings the change was −0.65, interval −2.17 to +0.16. Deliberately rotating corrections harmed accuracy, but this also switches instruments. It cannot establish that the model recognizes particular players.
- The full fit uses the same recording it predicts, excluding local anchors within 1.5 seconds. For a separate comparison the opening 35% supplied the profile and we graded the last half. That change against shared was +0.60 points, interval −0.26 to +1.85. Other-recording profiles reached 92.15% there, compared with 92.01% for the opening fit.
- With a roster, extra unison decisions improved section F1 by 0.27 points, interval −0.04 to +0.76. The phrase-duration rule gained 0.07 points on exact nominal spans, interval −0.18 to +0.31. On development, the same duration change had gained 7.01 points.
- With the general conductor clock, exact nominal spans reached 4.41% with the shared bank and 4.31% with the recording-specific fit. With the new chamber clock they both rounded to 5.29%. The difference on the page was negligible.
- Treating the incorrect filename suffix on recording 15 as authoritative instead would lower recording-specific section F1 from 91.63% to 90.50%, and audio-only section F1 from 85.54% to 84.41%. The primary conclusion is unchanged.

## Why this happened

The independent grader verified all 81 player tracks. There were 18,030 performed annotations and 18,102 MIDI notes. All MIDI durations were positive and unambiguous. Only 15,024 spans could be represented exactly at 24 ticks per quarter. Five recordings from four works had corroborating evidence for bar phase, covering 4,903 attacks. The audio-only nominal span grade on that subset was 13.31%. Neither the MIDI gate nor a nominal first bar guarantees the original printed notation.

A [post-release analysis](../../scripts/chamber_diagnose.py) keeps every prediction fixed. It changes what is compared, then tests two explicitly reference-informed transformations. None replaces the sealed result.

| Position requirement, with pitch and instrument | Audio onset | Audio span | Given roster with unisons, onset | Given roster with unisons, span |
| --- | ---: | ---: | ---: | ---: |
| Exact nominal bar, signature and position | 10.07 | 4.55 | 11.18 | 5.31 |
| Same bar and position in quarters, ignore signature | 30.29 | 12.96 | 31.31 | 13.13 |
| Same bar, compare fractions of the nominal measure | 40.57 | 22.43 | 42.52 | 23.59 |
| Exact elapsed quarter position, no bar requirement | 25.31 | 12.70 | 26.03 | 12.89 |
| Elapsed time with one fitted rate per recording | 41.24 | 21.76 | 44.13 | 23.57 |
| Also fit one constant phase offset | 56.08 | 33.97 | 59.36 | 35.99 |

For the last two rows, find ordered pitch matches that are forced between played annotations and MIDI. Match corresponding observed attacks at the same pitch within 100 ms. Use the median ratio across pairs half a sequence apart and choose the nearest rate from a short list. Use the modal rational phase difference. Evaluate the resulting transform against the entire reference. This uses the answers to diagnose global clock errors. It cannot rescue local drift.

In Fugue recording 28 the reader printed 4/4 against 2/2. Ignoring bars, the roster-assisted onset grade was 93.11%. In recording 29 a further two-quarter offset brought it down to 2.33%. The post hoc phase adjustment restored 91.90%. Across the three Rondeau recordings the system printed 3/4 against 3/2. Doubling the written positions accounted for 2,917 of 3,026 linked onsets. The hand preference for 4/4 and the pulse-rate prior worked much better on development than on new notation. The [unit study](denomination.md) explains why some conventions are intrinsically ambiguous.

## Where the system failed

Work labels follow the catalogue. Both roster-assisted columns below include extra unisons.

| Work | Audio section | Roster section | Audio nominal span | Roster nominal span |
| --- | ---: | ---: | ---: | ---: |
| Allegro | 96.4 | 96.4 | 0.0 | 0.0 |
| Chorale | 95.5 | 95.5 | 0.0 | 0.0 |
| Elise | 87.7 | 87.7 | 0.0 | 0.0 |
| Fugue | 95.6 | 95.6 | 0.0 | 0.0 |
| GString | 96.1 | 96.1 | 1.1 | 1.1 |
| Jesus | 68.8 | 96.4 | 0.9 | 4.0 |
| K515 | 78.9 | 78.9 | 0.1 | 0.1 |
| Maria | 71.3 | 93.4 | 0.0 | 0.0 |
| Miserere | 97.8 | 97.8 | 2.5 | 2.5 |
| Pavane | 92.6 | 92.6 | 50.6 | 50.6 |
| Pirates | 66.5 | 58.0 | 0.0 | 0.0 |
| Rejouissance | 96.3 | 96.3 | 1.6 | 1.6 |
| Rondeau | 70.9 | 94.3 | 0.0 | 0.0 |
| Sonata | 98.9 | 98.9 | 0.0 | 0.0 |
| Spring | 73.7 | 95.4 | 1.2 | 1.2 |
| Surprise | 94.3 | 94.3 | 0.0 | 0.0 |
| Waltz | 73.0 | 94.8 | 19.4 | 29.2 |

## Reproduction

A replay cannot restore blind status. Prepare the [local models](chamber.md#build-the-local-models) and use a fresh experiment directory in a matching checkout. The command for the test requires the original trained weight digest and CUDA. The archived 24 recordings were first processed at revision `7784a4e`. Later software can yield different hashes. Use `scripts.chamber_round.verify` with `archived=True` and the saved seal on the original experiment. The grader checks all predicted files and the declared inventory before opening the references.

```bash
python -m scripts.chamber_data audio
python -m scripts.chamber_round --workers 6
python -m scripts.chamber_grade outputs/chamber/first "$PREDICTION_SEAL" outputs/chamber/verified-grade
python -m scripts.chamber_diagnose
```

The grader requires the prediction digest already recorded in the [seal file](../../benchmarks/chamber-seal.json). On a clean-room replication, independently preserve and register the new seal in a separate local checkout before grading. The diagnostic command also checks the specific archived grade. The first failed grade directory contains only its input manifest. Later analyses of these performances are development work.

| Checkpoint | SHA-256 |
| --- | --- |
| Prediction seal | `3dc5c9703cbfd0731542e4f6eb3c025109a3eed3fae86476c85c4ed030471a2a` |
| Verified grade seal | `2053b282927c8dc68847420419a9efb56087cbc57281d45a33fdac745e815a0b` |
| Grade summary | `0237934696152b7491349328408c710f5cdbf61c01a80e696585ecec9eca8bcf` |
| Post-release diagnostics | `8c530d13a34833a51b2c6ac31a385bf843e3e9cd75f9905c0e21feb8c717ad5d` |
