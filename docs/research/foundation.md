# Recovering the orchestral bass line

**Keep the original detector for now.** Across the 32 historical takes the revision raised pooled low-string attack F1 from **61.67% to 64.22%**. It did so by pruning notes. The new reader recovered **four** previously missed double-bass attacks and lost **33** that were right. Cello precision improved, but the original ensemble had 103 more correct pitch matches.

A candidate at the right pitch and time existed for **726 of 768** bass attacks. The revised reader selected only 594 correctly. A follow-up should test how to rank those alternatives without dropping already detected bass attacks.

## Decision before historical grading

This is development on the exposed Beethoven Symphony Excerpts Dataset. Fit on passages 01–10, choose settings on 11–12 and compare frozen alternatives on all 32 historical takes of 13–20. No labels, work identity, catalogue-specific ranges or clock enter the [reader](../../experiments/foundation/).

The primary comparison is **full versus joint** on pooled section-aware cello and double-bass attack F1 within 100 ms. Keep correct one-to-one counts, precision and recall, symphony-balanced scores, the 50 ms and release tests and the cost to the entire ensemble, with and without section identity. Count changes to other sections as failures.

Recompute [joint](../../experiments/orchestral_evidence/listen.py) from all five acoustic views and check every event against the [first sealed BSED ledger](../../benchmarks/symphony-first-seals.json) before revision. Desk assignment within each section occurred after detection. Check against the same desk-neutral identity. All 80 comparisons passed. Save ten readings for every take, including an octave-copy control, a refit excluding octave proposals and explicit partner evidence, a refit without new waveform features, shuffled waveform rows, a WAV-and-attacks-only fit, an unprotected path, additions alone and removals alone.

All predictions and edit records were preserved **before** grading the historical split. The base checkout was `f40e3aab708c74a966ea10a8c1aa5af8906c022d` plus the study sources recorded by hash.

| Record | SHA-256 |
| --- | --- |
| Passage-withheld training inputs | `d0b17002270b40bb0e47a2fc0c30dad240e9a2bfdec59780cb67ccaa882643ce` |
| Fitted model arrays | `2ae14f77f2ba804db315317a61e27f26e9222e9619d4edca83ba4d2f509ef04b` |
| Training seal | `945c24ef73b3e3b4d6bd557a2ff8abdb0bb978e785de53341bda3edcb628a48b` |
| Prediction input freeze | `3bd6bde8573d3e8c3811e677551a81f1c29bf94d7fa19e69793decba7f65d77c` |
| First prediction seal | `77b14a3fcbf3b6df4aa3abbf02cc016d354b1498a8f386a9c97b357bfcf51ce7` |

## First check the octave

On the first take of each **training** passage, compare the sounding-pitch MusicXML at literal written pitches, after applying its declared transposition, and after an independent 12-semitone downward shift on the double-bass staff. Match onset within the excerpt in 24 ticks per quarter and exact MIDI pitch against the aligned measure fields. All **170** double-bass events match after either correction. **Zero** match literally. The performance annotations already give sounding pitch. Applying another octave shift to them would be wrong.

Passage 07 has seven joined double-bass attacks in MusicXML and 22 in the annotations, including 16 attacks marked as a trill. Keep all annotated attacks in grading. The [grader](../../scripts/foundation_grade.py) restricts the octave check to the training split.

## From a detected pitch to a low-string line

1. **Find candidates.** Keep every joint attack. [Pool](../../experiments/foundation/candidates.py) additional proposals from the mixture, distinct stereo channels and two speed changes. Allow a pitch an octave above, an octave below or two octaves below an original observation. A generated pitch cannot generate another one. Keep the specific attack, desk and source for each accepted original.
2. **Check for a lower source.** If the cello plays exactly an octave higher, its harmonic series falls on the even harmonics of the bass. The [waveform reader](../../experiments/foundation/wave.py) also checks odd harmonics from the third upward, in case the fundamental is weak. Measure 14 partials in 100 ms and 239 ms windows, averaging power across channels. Compare attack growth, phase advance, sustained energy, spectral shoulders and adjacent semitone hypotheses. Discount partials another active pitch could already explain. This can leave very little evidence in a dense chord.
3. **Learn role support.** [Withhold](../../scripts/foundation_oof.py) two adjacent training passages and all their takes at a time from the first-stage priors and section classifiers. Generate attacks for the omitted recordings and train the low-string reader on those realistic mistakes. Within each section, match reference onsets and candidate rows one-to-one at the same pitch within 100 ms, preferring closer and better-supported rows. [Fit](../../scripts/foundation_fit.py) separate 64-tree classifiers for the two roles. Verify the exported arrays against the fitted estimators.
4. **Follow each line.** The [sequence search](../../experiments/foundation/line.py) combines classifier support with the original assignment, direct instrument votes, register and evidence from the other member of the octave. Prefer nearby pitches and a new attack close to the preceding release. Penalize overlap. Separate rapid reattacks can win. Restore supported chord members, exposed low cello entries and strong original notes after searching. Retain the other sections exactly.

We explored detector embeddings, complementary harmonic measurements, separate insertion and deletion fits, multiple continuity weights, threshold sweeps and different protections on 01–12. Those comparisons informed the final settings. The training figures below rerun the original in-sample joint reader. They are optimistic. The two development passages come from a single symphony.

## What reached the output

All results below are percentages. [Evaluation](../evaluation.md) here concerns acoustic attacks. Match pitch and onset within the stated tolerance, one-to-one, preserving multiplicity at a unison. Section scores also require the correct section. The release test adds an end-time tolerance of the larger of 50 ms or 20% of the reference duration. Exclude the separate unpitched track. No score clock or alignment is fitted to grade a prediction.

| Split | Cello F1, original → full | Bass F1, original → full | Combined F1, original → full | Correct combined attacks |
| --- | ---: | ---: | ---: | ---: |
| 01–10 training | 79.38 → 79.54 | 76.54 → 79.63 | 78.28 → 79.57 | 1,562 → 1,537 |
| 11–12 development | 53.92 → 61.33 | 54.24 → 61.54 | 54.02 → 61.40 | 198 → 206 |
| 13–20 historical | 57.03 → 61.29 | 68.84 → 68.59 | 61.67 → 64.22 | 1,422 → 1,384 |

**Historical precision, recall and F1.** Each cell lists these three numbers in order. Work means pool counts within each symphony first, then weight the four symphonies equally. All count triples for each of the 80 recordings and each arm are in the local grade report.

| Scope and tolerance | Original pooled | Full pooled | Original work mean | Full work mean |
| --- | ---: | ---: | ---: | ---: |
| Cello, 100 ms | 48.78 / 68.64 / 57.03 | 55.87 / 67.87 / 61.29 | 48.38 / 69.35 / 56.79 | 54.82 / 68.86 / 60.28 |
| Bass, 100 ms | 59.79 / 81.12 / 68.84 | 61.62 / 77.34 / 68.59 | 57.92 / 82.67 / 65.92 | 60.48 / 79.98 / 66.12 |
| Low sections, 100 ms | 53.06 / 73.60 / 61.67 | 58.20 / 71.64 / 64.22 | 52.34 / 73.40 / 60.68 | 56.72 / 71.94 / 62.76 |
| Low pitches, 100 ms | 57.01 / 79.09 / 66.26 | 62.70 / 77.17 / 69.19 | 56.37 / 79.76 / 65.57 | 61.30 / 78.44 / 68.08 |
| All sections, 100 ms | 55.40 / 52.94 / 54.14 | 56.54 / 52.63 / 54.51 | 54.72 / 52.58 / 53.52 | 55.99 / 52.32 / 53.96 |
| All pitches, 100 ms | 68.89 / 65.82 / 67.32 | 69.81 / 64.98 / 67.31 | 68.85 / 66.40 / 67.45 | 69.93 / 65.52 / 67.48 |
| Low sections, 50 ms | 47.99 / 66.56 / 55.77 | 52.57 / 64.70 / 58.00 | 47.22 / 66.16 / 54.74 | 51.13 / 64.73 / 56.55 |
| Low pitches, 50 ms | 51.87 / 71.95 / 60.28 | 56.90 / 70.03 / 62.78 | 51.17 / 72.36 / 59.52 | 55.52 / 70.92 / 61.63 |
| All sections, 50 ms | 50.31 / 48.07 / 49.16 | 51.32 / 47.77 / 49.48 | 49.40 / 47.47 / 48.32 | 50.55 / 47.23 / 48.72 |
| All pitches, 50 ms | 62.76 / 59.97 / 61.33 | 63.59 / 59.19 / 61.31 | 62.33 / 60.12 / 61.07 | 63.32 / 59.30 / 61.10 |
| Low sections with release | 25.86 / 35.87 / 30.05 | 28.64 / 35.25 / 31.60 | 25.94 / 36.50 / 30.10 | 28.13 / 36.04 / 31.24 |
| All sections with release | 28.44 / 27.17 / 27.79 | 29.08 / 27.07 / 28.04 | 29.16 / 28.16 / 28.58 | 29.92 / 28.10 / 28.90 |

The combined result improved in 24 recordings, tied in one and regressed in seven. The gain averaged +2.08 percentage points across symphonies, with a descriptive 95% resampling interval from −1.54 to +4.26 points. We resampled paired symphony differences 20,000 times with seed 6251. Only four works contribute. Bass alone improved in eight recordings, tied in eight and regressed in 16.

### Failures by passage

| Passage | Low-section F1 | Cello F1 | Bass F1 | Entire ensemble section F1 |
| --- | ---: | ---: | ---: | ---: |
| 13 | 73.65 → 76.55 | 70.16 → 73.48 | 79.48 → 81.65 | 74.21 → 74.84 |
| 14 | 18.02 → 10.78 | 11.94 → 7.87 | 27.27 → 20.00 | 34.69 → 34.06 |
| 15 | 73.06 → 77.67 | 68.11 → 75.05 | 83.94 → 83.02 | 68.13 → 70.82 |
| 16 | 59.11 → 61.08 | 53.40 → 57.93 | 65.18 → 64.12 | 49.52 → 49.69 |
| 17 | 66.02 → 67.82 | 58.88 → 63.52 | 73.79 → 72.24 | 54.46 → 54.56 |
| 18 | 62.95 → 69.47 | 54.34 → 64.04 | 72.57 → 75.00 | 61.84 → 62.79 |
| 19 | 46.32 → 51.49 | 45.99 → 53.47 | 47.01 → 47.76 | 50.44 → 51.83 |
| 20 | 44.44 → 44.64 | 47.06 → 47.17 | 0.00 → 0.00 | 49.89 → 49.89 |

In passage 14, four correct cello attacks among 31 predictions became five among 91. Passage 17 lost twelve correct bass attacks while gaining one. Passage 20 contains no bass references and both readers proposed six.

### Controls

Each entry is pooled 100 ms F1 on 13–20. The [predeclared full reading](../../scripts/foundation_predict.py) remains the primary result.

| Reading | Low sections | Cello | Bass | All sections | All pitches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint | 61.67 | 57.03 | 68.84 | 54.14 | 67.32 |
| Copy each eligible cello one octave down | 53.55 | 57.03 | 49.85 | 52.61 | 65.58 |
| Direct candidates, no explicit octave transfer | 63.86 | 59.76 | 70.47 | 54.35 | 67.20 |
| Refit without new waveform features | 63.80 | 60.41 | 68.91 | 54.44 | 67.32 |
| Shuffle waveform rows within six-semitone bands | 64.10 | 61.06 | 68.63 | 54.49 | 67.31 |
| WAV and joint attacks alone | 64.17 | 61.28 | 68.35 | 54.48 | 67.48 |
| Sequence search without protected notes | 61.01 | 56.90 | 67.47 | 53.79 | 66.64 |
| Only add notes | 60.65 | 56.15 | 67.78 | 53.99 | 67.04 |
| Only remove notes | 65.47 | 62.50 | 69.78 | 54.66 | 67.57 |
| Full | 64.22 | 61.29 | 68.59 | 54.51 | 67.31 |

The removal control scored highest on the combined endpoint while finding 67 fewer correct attacks than joint. Correctly paired waveform features beat shuffled features by only about 0.13 points. These results give little evidence for deploying the new acoustic ranking or unconditionally adding notes. The complete ensemble went from 11,714 to 11,412 predictions against 12,260 references. Correct section matches fell from 6,490 to 6,452. Ignoring section, matches fell from 8,070 to 7,967. No unrelated attack changed.

## Which notes were missing?

The [availability check](../../scripts/foundation_audit.py) matches each role independently to all permitted pitch proposals within 100 ms. These are upper bounds, ignoring false positives and line conflicts.

| Available observations | Cello matches / 1,164 | Bass matches / 768 |
| --- | ---: | ---: |
| Original assignments | 799 | 623 |
| Allow another section at the same pitch | 941 | 654 |
| Include rejected view candidates | 1,069 | 688 |
| Also offer octave candidates | 1,104 | 726 |

For individual gains and losses, first maximize the number of matches, then minimize total onset error. The bass reader removed 119 original proposals and added 41. It gained one reference through another section, one through an alternate view and two through octave proposals. It lost 33 matches. The cello lost 32 and gained 23. Of 675 annotated bass attacks paired with a cello an octave up, 539 were correct before revision and 511 afterwards. For same-pitch cello and bass the count stayed at 56 of 60. For bass events of at most 200 ms, matches fell from 107 to 97 of 136. When a wind or timpani shared the pitch, bass matches stayed at 18 of 31. These diagnostics overlap.

**Hiding an audible note is easier than finding a natural omission.** In a [post-grading intervention](../../scripts/foundation_occlusion.py) confined to development 11–12, withhold every third original bass assignment, rotating through all three masks. The model stays fixed. Keep the WAV and the acoustic views intact. Only newly supplied bass notes can recover an omitted reference that the original detector had matched.

| Intervention | Full | No new waveform fields | WAV and remaining attacks | Octave copy |
| --- | ---: | ---: | ---: | ---: |
| Remove bass assignment | 51 / 103 | 54 / 100 | 40 / 104 | 62 / 692 |
| Also remove every label at that exact onset and pitch | 49 / 102 | 53 / 101 | 39 / 104 | 62 / 664 |

Cells show recoveries from 64 targets, followed by the number of new bass proposals across all three runs. An unrelated addition can recur in several runs. The recovery count alone exaggerates the appeal of octave copying.

## Experimental API and reproduction

```python
from experiments.foundation import load, revise
from experiments.sections.views import Views

model = load("runs/foundation/fitted/forest.npz", digest)
revised = revise(wav, attacks, model, views=Views())
standalone = revise(wav, attacks, model)
```

Use the fitted model SHA-256 as `digest`. Supply a cache or the five verified blocks in `VIEWS` order for the full reading. Omitting them selects a separately fitted control. Both calls return time-ordered `Attack` tuples. The numerical arrays require no estimator deserialization. Keep the original tuple and review changes before quantization.

Use the historical BSED audio, annotations, five-view caches, [polyphony priors](polyphony.md) and original sealed joint ledgers. Run from the repository root with fresh destinations. Replace `OOF`, `MODEL` and `SEAL` below with the digests printed by your run. The seals include local paths, timings and source revisions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m pytest -q tests/test_foundation*.py
python -m scripts.foundation_oof runs/foundation/oof
OOF=d0b17002270b40bb0e47a2fc0c30dad240e9a2bfdec59780cb67ccaa882643ce
python -m scripts.foundation_fit runs/foundation/oof "$OOF" runs/foundation/fitted
MODEL=2ae14f77f2ba804db315317a61e27f26e9222e9619d4edca83ba4d2f509ef04b
F=runs/foundation/fitted/forest.npz
python -m scripts.foundation_predict "$F" "$MODEL" outputs/foundation/first --workers 4
SEAL=77b14a3fcbf3b6df4aa3abbf02cc016d354b1498a8f386a9c97b357bfcf51ce7
python -m scripts.foundation_grade outputs/foundation/first "$SEAL" outputs/foundation/first-grade.json
python -m scripts.foundation_audit outputs/foundation/first "$SEAL" outputs/foundation/availability.json
python -m scripts.foundation_occlusion outputs/foundation/first "$SEAL" "$F" outputs/foundation/occlusion
python -m scripts.foundation_stress "$F" "$MODEL"
```

CPU times through the respective outputs were 43.95 s for generating training inputs, 23.09 s for fitting on five workers and 42.00 s for the 80 comparisons on four workers. Peak worker RSS stayed below 627 MiB. The [five-minute synthetic smoke test](../../scripts/foundation_stress.py) ran the standalone API on 3,600 attacks in 9.87 s with 222 MiB peak process RSS. It checks scaling and preservation of other players. No GPU or new acoustic detection was required. Agent cost was unavailable.

A three-worker replay reproduced the fitted model, all 160 prediction and edit files byte for byte, and the same grades apart from the run seal. The [forecast and first seal](https://github.com/tobiasosborne/inverse-orchestra/commit/0fa6bfbf7c8b3b937b924c412bc0842f9b905702) were committed before historical grading.

| Record | SHA-256 |
| --- | --- |
| First grade | `d87408d7789beaa8ea386a080a7658a4c736724714aeb34bc123063927819e9c` |
| Availability audit | `7fe0c099b9845adcd6723a70b7e3400a150d9b6b5decdd899eb1c62e9cb5b018` |
| Occlusion prediction seal | `8d28958f1ff8c0a650b56acd07084a13bd4e1798b2585a6e64c48c0e1f9fd2fc` |
| Replay prediction seal | `8bc2ec53d3848fa0935565a7abeb587f3c05bc6acc041084a8474df69a85c3f2` |
| Both prediction folders, digest of the basename-to-hash map | `fbcb854d60329a42d0f855ae54e46f85b640c073c4379980e13c086c1bed3a2e` |
