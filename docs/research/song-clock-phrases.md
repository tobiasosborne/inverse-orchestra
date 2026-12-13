# Counting a returning phrase in one performance

**Grouping the same pulses into longer measures recovered some printed notes.** The new Amsterdam reading matched 8 of 129 vocal notes exactly, for 6.02% F1. DuPage matched 4, for 3.79% F1. The [first automatic readings](song-clock.md) had zero exact hits. Removing the prevailing-meter rule and the treatment of secondary accents returned both scores to zero. Removing phrase recurrence left the exact hit counts unchanged.

**Absolute timing remained poor.** The number of matching pitch onsets at the correct elapsed quarter position fell from 11 to 10 in Amsterdam and from 3 to 2 in DuPage. Both new readings produced 70 measures against 69 in print. They still fell short of the printed 263 quarters by 23 and 6 quarters respectively. A nearly correct number of bars can conceal a large counting error.

These are two performances of one previously studied work, evaluated after the [follow-up forecasts](../../benchmarks/song-clock-phrases.json) were sealed. Earlier aggregate outcomes informed this study. No control replaces the specified automatic reading.

## Concert results

The [independent grader](../../scripts/solo_print_grade.py) compared each exported vocal line against the original `initial` print transcription. Except for the last column, all entries are counts. “Shapes” counts matching signature and measure length at the same bar index among the 69 reference bars. “Printed” is the number of exported vocal attacks.

- **Elapsed** requires pitch and exact elapsed quarter position. **Span** adds duration.
- **Bar** requires pitch, absolute bar index and rational offset within the bar. **With shape** adds the bar's signature and length.
- **Exact** adds written note duration and spelling, including step, alteration and octave, to the bar match with shape. Exact F1 is twice the hit count divided by the sum of printed and reference note counts, as a percentage.

| Performance | Reading | Bars | Quarters | Shapes | Printed | Elapsed | Span | Bar | With shape | Exact | Exact F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amsterdam | **Automatic** | 70 | 240 | 39 | 137 | 10 | 3 | 28 | 21 | 8 | 6.02 |
| Amsterdam | No recurrence | 72 | 239 | 37 | 138 | 7 | 3 | 26 | 21 | 8 | 5.99 |
| Amsterdam | No meter prior or secondary accents | 84 | 240 | 26 | 137 | 10 | 3 | 3 | 0 | 0 | 0.00 |
| Amsterdam | Strong persistence | 67 | 239 | 36 | 137 | 10 | 3 | 13 | 11 | 4 | 3.01 |
| Amsterdam | Rough pulses | 73 | 239 | 37 | 138 | 5 | 2 | 13 | 7 | 3 | 2.25 |
| Amsterdam | One signature | 61 | 241 | 45 | 137 | 10 | 3 | 6 | 6 | 2 | 1.50 |
| DuPage | **Automatic** | 70 | 257 | 41 | 82 | 2 | 0 | 13 | 8 | 4 | 3.79 |
| DuPage | No recurrence | 70 | 257 | 41 | 82 | 2 | 0 | 13 | 8 | 4 | 3.79 |
| DuPage | No meter prior or secondary accents | 92 | 257 | 19 | 82 | 2 | 0 | 1 | 0 | 0 | 0.00 |
| DuPage | Strong persistence | 64 | 257 | 40 | 82 | 2 | 0 | 2 | 1 | 0 | 0.00 |
| DuPage | Rough pulses | 71 | 255 | 40 | 82 | 3 | 0 | 5 | 4 | 2 | 1.90 |
| DuPage | One signature | 65 | 258 | 48 | 82 | 2 | 0 | 5 | 4 | 0 | 0.00 |

The automatic bar-onset scores are 21.05% and 12.32% F1. The elapsed-onset scores are 7.52% and 1.90%. The acoustic pitch sequences were unchanged, with 114 matches among 138 Amsterdam attacks and 69 among 82 DuPage attacks when ignoring timing. The Amsterdam automatic print placed 137 attacks, giving 113 ordered pitch matches. The acoustic ledger retained all 138. All 82 DuPage attacks reached print. The one-note difference in the Amsterdam denominator explains the small exact F1 difference between the automatic and no-recurrence readings.

### How a bar can be right when elapsed time is wrong

Elapsed time in quarters adds the lengths of **all preceding bars** to the offset within the current bar. As a simple example, let the first bar last three quarters in print and four quarters in the estimate. A note one quarter into bar two then starts four quarters from the beginning in print and five quarters from the beginning in the estimate. If the second bar has the right shape and the note has the right pitch, spelling and duration, that note can still match exactly in bar coordinates.

At least 18 of Amsterdam's 28 bar-onset matches and 11 of DuPage's 13 could not also match elapsed onset. Even among the exact notes, at least five in Amsterdam and all four in DuPage could not match the elapsed span. These are lower bounds from the totals. The independent aggregate grades do not identify which reference bars caused the drift.

### Where the predicted clocks differ

Both readings chose quarters and a prevailing count of four. Amsterdam opened with a one-quarter pickup marked 4/4. DuPage opened with a four-quarter pickup marked 5/4. They changed signature 20 and 22 times respectively. These are properties of the estimates.

**Grouping.** The automatic reading and all three grouping controls used identical pulse times and quarter positions through the last detected pulse in each take. In Amsterdam the automatic reader grouped 14 pairs of two-quarter bars into four-quarter bars. This accounts for all 14 fewer bars relative to the arm with no meter prior or secondary accents. For instance, the automatic measure from 2.44 to 9.30 seconds contains an accent at 5.84 seconds that the other reading made a barline. In DuPage, 20 such pairs merged, including 28.08–32.46 seconds with an internal accent at 30.32 seconds. Other boundary changes brought the net reduction to 22 bars.

The single-signature arm agreed with more bar shapes than the automatic reader in both takes but recovered only two exact Amsterdam notes and none in DuPage. Increasing the persistence penalties also lost matches. The evidence supports a moderate grouping preference on this pair of performances. The control removes the prevailing-meter and secondary-accent terms together, so their individual contributions remain uncertain.

**Counting.** The table shows every landmark interval whose integer count differed across the rough pulses, local timing search and final recurrence search. Times are seconds from each recording's own start. These are changes in predicted counts, with no claim that any specific edit matches the reference.

| Performance | Interval in seconds | Rough | Local only | With recurrence |
| --- | ---: | ---: | ---: | ---: |
| Amsterdam | 33.40–35.48 | 1 | 2 | 2 |
| Amsterdam | 49.80–54.62 | 4 | 4 | 5 |
| Amsterdam | 84.54–89.00 | 4 | 4 | 3 |
| Amsterdam | 165.44–170.88 | 5 | 4 | 6 |
| Amsterdam | 186.04–191.28 | 6 | 6 | 5 |
| DuPage | 59.92–66.80 | 2 | 3 | 3 |
| DuPage | 162.68–165.62 | 2 | 3 | 3 |

Amsterdam accepted six sung matches and one harmonic pair. The joint solution changed four local counts, adding one pulse overall. Compared with the local solution, three more pitch onsets matched elapsed time and two more matched their bar position, with the same number of exact hits. DuPage accepted no returns. Its two local count increases had conditional margins of just 0.01 and 0.26. The review rule flagged seven of 70 Amsterdam intervals and three of 74 DuPage intervals.

## Inputs and controls

The only performance inputs are 50 Hz beat and downbeat logits, the mixture amplitude envelope and predicted attacks. Each attack supplies onset, release, concert pitch, velocity, confidence and a singer flag. The [adapter](../../scripts/song_clock_inputs.py) uses the combined Amsterdam observations and replaces the earlier two DuPage voice categories with the independently estimated line. It reads no existing note placements or bars.

During development we surveyed the Amsterdam acoustic features, including tempo and landmark spacing, and examined the previous Amsterdam clock against the estimated vocal attacks. There was no corresponding second-take survey. Aggregate grades from both first readings motivated the design. This program received no source score, reference melody, printed timing map, grade, title or recording identifier. A fresh process read each observation bundle independently. There was no alignment or information exchange between takes.

| Arm | Change from the automatic reading |
| --- | --- |
| `no_recurrence` | Omit return constraints and exchange of accent evidence. Keep local duration and cadence tests. |
| `no_persistence` | Remove the prevailing-meter prior and the extra reward for half-bar accents. Keep the ordinary adjacent signature-change cost. |
| `persistent` | Increase the prevailing-meter penalty from 0.12 to 0.40 and the adjacent signature-change cost from 1.25 to 2.60. |
| `rough` | Use the initial physical pulses before local refinement or recurrence. Keep the new division and meter rules. |
| `uniform` | Use the selected pulse times and unit with a single signature and phase. The ending can extend to complete the final bar. |

The automatic reader disables the half-bar and prevailing-meter terms in compound time. Both `rough` and `no_recurrence` repeat unit selection on their own grids.

## What changed

The [first reader](song-clock.md) counted too few written quarters in each performance and grouped them into too many short measures. A one-signature control agreed with more of the printed bar shapes. We knew these aggregate outcomes and the total written length before this follow-up. Neither a target length nor a preferred answer for either performance enters the program.

The new [phrase counter](../../experiments/song_clock/phrases/) tests a specific musical idea. A transposed return of the same phrase can provide an independent count through a local hesitation. A singer may begin off the beat and the orchestra may accent the middle of a bar. Those three events need separate tests.

1. **Find arrivals.** Start with a tempo trajectory from the [original detector](../../experiments/song_clock/tempo.py). Pull very ambiguous periods toward the median for that take. A rough pulse tracker gives a little weight to grouping by three or four. The [landmark search](../../experiments/song_clock/phrases/anchors.py) retains strong arrivals, using the singer, low pitches, chord changes, attack density, level and beat evidence. Initial and final pulse times stay fixed. Interior counts can change.
2. **Propose counts.** Between two landmarks, [fit several grids](../../experiments/song_clock/phrases/links.py). Include the rough grid and versions that add or remove a pulse. A local search can move internal beats with the endpoints fixed. Compare timing, sung durations, detector agreement, and abrupt changes of speed. A final held beat receives extra support if voice and other notes clear together, there is little motion through the hold and nearby accents typically recur at the shorter count. Retain one grid per candidate count.
3. **Find returns within this take.** The [matcher](../../experiments/song_clock/phrases/recurrence.py) compares changing pitch-class profiles in the accompaniment, bass and predicted voice. It allows transposition and requires reciprocal matches. A second search compares five- and seven-note sung contours and relative onset spacings. Its endpoints retain their fractional beat positions. When the rough counts disagree strongly, the number of distinct accompanying attacks can disqualify an apparent return. For example, an augmented melody can take twice as many beats over a steady accompaniment.
4. **Count jointly.** Without returns, dynamic programming maximizes local evidence plus continuity at interval joins. For each accepted pair the [joint search](../../experiments/song_clock/phrases/chain.py) adds a soft cost for unequal elapsed pulse counts. Each candidate grid contributes its interpolated span inside each matched passage. The absolute difference has a tolerance of 0.22 pulse for sung contours and zero for exact landmark pairs. The penalty beyond tolerance is ten times the similarity weight per pulse. If the unconstrained optimum incurs a penalty, a mixed-integer solver chooses one grid per interval with adjacent transition costs and linear bounds on each absolute discrepancy. The independent chain is the fallback if the solver cannot certify an optimum within its node limit. This optimization covers the proposed grids only.
5. **Choose the unit and grouping.** The ordinary unit is a written quarter. Choose a dotted quarter if accompaniment attacks mark both inner thirds in over 36% of pulses and this fraction exceeds half-beat coverage by more than 12 points. This limited vocabulary can mistake sustained triplets for compound time. The [meter search](../../experiments/song_clock/phrases/meter.py) estimates the prevailing count from recurring accents at lags of one and two bars. It tries two through six beats, including partial openings. A recurring accent halfway through a longer bar can stay internal. Matching passages exchange weak accent evidence when their counts agree.

## Synthetic evidence

The [simulator](../../scripts/song_clock_phrase_synthetic.py) makes pitched events and approximate detector curves. It creates no waveform. In the new cases the singer is delayed by 30 ms on average, with 25 ms standard deviation. Releases shorten the projected spans, random events drop out, and the detector can miss beats or mark a secondary accent as a downbeat. These simulations expose count errors under controlled conditions. They do not model an entire orchestra or a real pitch detector.

We explored seeds 0–7 during development, including the augmentation failure that motivated the accompaniment check. The [sealed evaluation](../../scripts/song_clock_phrase_evaluate.py) used 12 different seeds, 40–51, in each of 21 conditions. Twelve conditions come from the [first simulator](../../scripts/song_clock_synthetic.py). Nine come from a second generator with three occurrences of a five-bar phrase separated by other music, including one case with the repetitions removed. Cases with the same seed share structure. The percentage columns below are unweighted means across cases.

- **Pulse position** measures the fraction of true pulses mapped within ⅛ quarter of the correct elapsed score position.
- **Sung position** uses that threshold at the simulated singer's performed attacks, including attacks hidden from the estimator. This covers 240 of 252 cases.
- **Downbeat F1** matches full boundaries one-to-one within 160 ms, regardless of bar number.
- **Indexed bar F1** requires the same ordinal bar, same signature and a start within 160 ms, including partial openings.

| Reading | Pulse position | Sung position | Downbeat F1 | Indexed bar F1 | Right number of bars / 252 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Automatic** | **86.30** | **79.88** | **96.89** | **78.22** | 173 |
| No recurrence | 84.65 | 78.14 | 96.59 | 76.32 | 166 |
| No prevailing meter or secondary accents | 86.30 | 79.88 | 96.36 | 79.23 | 176 |
| Strong persistence | 86.31 | 79.89 | 93.41 | 67.52 | 143 |
| Rough pulses | 82.75 | 75.69 | 96.27 | 76.50 | 167 |
| One signature | 86.29 | 79.87 | 64.91 | 40.61 | 95 |
| No accompaniment check, synthetic only | 82.92 | 76.65 | 96.71 | 75.68 | 163 |
| No nearby cadence vote, synthetic only | 85.58 | 79.23 | 96.89 | 78.11 | 174 |

The recurrence term raised pulse coverage in 11 cases, lowered it in one and left 240 unchanged. The mean paired gain was 1.65 percentage points. Resampling the 12 seed groups together across conditions gave a 95% percentile interval of 0.44–3.00 points over 10,000 resamples with seed 2026. This describes variation among these seeds only.

**The gains depend on repeated material.** The nine new conditions improved from 91.21% to 95.36% pulse coverage with recurrence. Across the 12 original conditions recurrence slightly reduced pulse coverage from 79.73% to 79.51%. The meter prior also had mixed effects. In the secondary-accent condition, indexed bar F1 improved from 50.00% to 91.67%. Across the original 12 conditions it fell from 68.66% to 63.35%.

| Condition | Rough pulse | No recurrence pulse | Automatic pulse | Automatic sung | Downbeat F1 | Indexed bar F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transposed return | 100.00 | 100.00 | 100.00 | 99.83 | 100.00 | 100.00 |
| Return with a hold | 63.25 | 85.27 | 92.64 | 92.38 | 100.00 | 99.33 |
| Return with dropped events | 100.00 | 95.60 | 100.00 | 99.62 | 100.00 | 100.00 |
| Return with one added beat | 100.00 | 100.00 | 100.00 | 99.53 | 99.67 | 99.33 |
| Secondary accents | 100.00 | 100.00 | 100.00 | 99.85 | 97.62 | 91.67 |
| Unrelated replacement phrases | 100.00 | 100.00 | 100.00 | 99.73 | 100.00 | 100.00 |
| Faster return | 58.30 | 58.42 | 73.03 | 72.48 | 99.67 | 97.33 |
| Hold with changed accompaniment | 66.58 | 81.60 | 92.56 | 92.59 | 99.67 | 99.00 |
| Doubled melodic values | 100.00 | 100.00 | 100.00 | 99.43 | 99.86 | 95.62 |
| Steady | 100.00 | 100.00 | 100.00 | 97.38 | 100.00 | 100.00 |
| Rubato | 100.00 | 100.00 | 100.00 | 85.85 | 100.00 | 100.00 |
| Changing meter | 100.00 | 98.80 | 98.80 | 84.00 | 97.10 | 69.74 |
| Fermatas | 17.51 | 22.60 | 22.60 | 21.22 | 96.07 | 56.10 |
| Tempo reset | 41.83 | 41.98 | 41.98 | 35.27 | 93.61 | 54.78 |
| Pickup | 100.00 | 100.00 | 100.00 | 84.26 | 95.82 | 51.89 |
| Sparse accompaniment | 28.52 | 31.68 | 31.68 | 30.27 | 85.81 | 29.89 |
| Misleading pulse accents | 96.44 | 96.61 | 96.61 | 82.79 | 89.90 | 44.15 |
| Instrumental | 87.50 | 87.42 | 87.42 | — | 96.02 | 56.20 |
| Displaced chord changes | 90.57 | 90.59 | 90.59 | 82.13 | 87.82 | 36.57 |
| Missing singer events | 94.72 | 94.72 | 92.09 | 76.53 | 96.30 | 64.30 |
| Compound meter | 92.57 | 92.34 | 92.34 | 62.49 | 99.85 | 96.63 |

### Where the model failed

- **Melodic augmentation.** Without checking accompaniment attacks, an identical contour sung in longer written notes induced destructive count corrections. Pulse coverage fell from 100.00% to 34.62%. The check preserved the longer values on all 12 examples, where the accompaniment was particularly clear.
- **False recurrence.** With missing singer events at seed 44, a harmonic match reduced the disagreement between two spans from two pulses to zero. That dropped pulse coverage from 100.00% to 68.47%. In the unrelated replacement condition the method accepted five matches across 12 examples. None changed the count.
- **Fermatas without a useful return.** The nearby cadence vote raised pulse coverage here from 17.58% to 22.60%. The worst case, seed 40, scored 12.05%. Across these cases, 96.07% physical downbeat F1 concealed poor elapsed timing.

### Comparison with the first reader

We also reran these fixed settings on the 48 previously evaluated synthetic cases at seeds 20–23. Those results were already known during development. The comparison uses the same simulated attacks and detector curves.

| Method | Pulse position | Sung position | Downbeat F1 | Indexed bar F1 |
| --- | ---: | ---: | ---: | ---: |
| First reader | 76.97 | 63.45 | 95.29 | 63.61 |
| Phrase reader | 80.25 | 70.68 | 94.13 | 59.16 |

The four compound examples drove the overall gain in pulse coverage. Their score rose from 1.35% to 97.30%. Across the other 44 examples pulse coverage fell from 83.84% to 78.70%, with severe losses on tempo resets and fermatas. The new reader can exploit repeated phrases, but the evidence does not justify replacing the earlier tracker in general.

## Using the diagnostics

```python
from experiments.song_clock.phrases import analyze

reading, controls = analyze(d, attacks)
clock = reading.clock
review = [r for r in reading.diagnostics["intervals"] if r["review"]]
relations = reading.diagnostics["relations"]
```

Pass a dictionary with `beat` and `env` plus either predicted `Attack` objects or rows of onset seconds, release seconds, MIDI pitch and a binary singer flag. Optional fifth and sixth fields supply velocity and confidence. Part 12 designates the singer for `Attack` input. The first return value is one reading. The second contains five fixed controls. Their scores are not comparable probabilities.

Each interval records the rough count, the count chosen without recurrence, the final count, alternative local scores and a conditional margin. That margin is the objective loss if this count alone changes, with all other choices fixed. The review flag marks any count edit or margin below one. Within a fixed pulse sequence `edge_mass` gives the normalized mass for one meter edge. A high value cannot certify the absolute position. The solver used the independent chain in 216 cases and the integer program in 36. No case required a solver fallback.

Across 6,478 landmark intervals the reference clock showed 147 differences larger than half a physical pulse between the chosen count and the elapsed length. Of the 75 intervals flagged for review, 28 had such an error, giving 37.33% precision and only 19.05% recall. This test includes errors in landmark placement. Sparse accompaniment, fermatas and resets accounted for 122 of 147 errors. The review list misses too many failures to certify any unflagged passage.

## Reproducing the study

The [reader](../../experiments/song_clock/phrases/), [simulation](../../scripts/song_clock_phrase_evaluate.py), [forecast runner](../../scripts/song_clock_phrase_blind.py) and [tests](../../tests/test_song_clock_phrases.py) were fixed at revision `15eb756`. The two simulations need no recordings or trained parameters. The forecast needs the original local audio observation bundles. Use fresh output directories. The [edition runner](../../scripts/song_clock_print.py) additionally needs the sealed forecast named in the published manifest and the original local grading materials.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m pytest -q tests/test_song_clock_phrases.py
python -m scripts.song_clock_phrase_evaluate
python -m scripts.song_clock_phrase_evaluate --standard-only --start 20 --count 4 \
  --out outputs/song-clock/phrases/matched
python -m scripts.song_clock_phrase_blind
python -m scripts.song_clock_print --phrases --clock outputs/song-clock/phrases/first \
  --out outputs/song-clock/phrases/editions
```

The independent forecast processes took 14.19 seconds in total on CPU. The runner verified unchanged attack hashes, checked every clock's JSON round trip and sealed 12 clocks and two reports before grading. The tests include exhaustive comparisons on small count graphs, a transposed off-beat melody, augmentation and synthetic MusicXML and MIDI export audits. The [edition and grade receipts](../../benchmarks/song-clock-phrase-editions.json) cover all 12 concert readings.

| Artifact | SHA256 |
| --- | --- |
| 252-case simulation freeze | `975f6e15baa716396aeeb6631e11f698e7ccacc5157ef7718b2f5476648e47ff` |
| 252-case simulation seal | `b1e925158fd66e5ebe0879bc4ceaa6b4bd8c5f32081672ac2bd4926925c1e69d` |
| 48-case comparison freeze | `c0b8accdc3e02e06e896c2aa945bc695aaee10e8d8d99af9b2a266a6b06c7c65` |
| 48-case comparison seal | `32323d0afab60693ed54965cef5f2d44b5f05eb2f65477a6ce709c37d005d78c` |
| Forecast freeze | `7485c5cdc620f82e813410891e41490b3cc1494f189cff9b0c5118ec9848a79c` |
| Forecast seal | `f2f43d44174641bb67911d9f7dc066d82bdd5c97e11c27e0795061952405091f` |
| Amsterdam automatic clock | `7d6c294d6532b4cba30f762dcc3fc146975bddc0277626264624f9e4e1aafc6f` |
| DuPage automatic clock | `79f278350a9d0c641b55b754ecb406dff0f2e04ca89c247711291465b9fb085a` |
