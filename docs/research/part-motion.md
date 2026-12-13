# Following a line through an orchestra

**Keep the single-recording listener.** A second pass recovered 320 net additional matches across the 32 recordings but issued 1,334 net additional notes. Section-and-onset F1 fell from 55.02% to 54.60%. Reassigning only the sections, with every pitch and time fixed, changed 27 labels and gained zero net matches.

This is [development on BSED 13–20](../../benchmarks/part-motion.md). The design followed a diagnosis of the same examples. For instance, 75 of 384 trumpet attacks matched in the three-partner study. As many as 295 could have matched if an oracle were allowed to add a trumpet to pitches already emitted, keeping one slot for that section per proposal. That opportunity does not mean the sound contains 295 independently distinguishable trumpet attacks.

Those trumpet figures describe the **assisted** inventory only. On
one recording the original reader scored 53 of the same 384 trumpet
events. The fixed-count arms below keep this single-recording inventory.

## Which notes should carry information?

The [section audit](section-headroom.md) defines the assignment ceilings,
including the effects of fixed multiplicity and suppression of close repeats.

Start from [the earlier single-recording probabilities](corroboration.md). That model already considers immediate neighbors. We asked if there was enough new information to change its decisions in three ways.

1. **Acoustic recalibration.** Learn an adjustment based on a section's odds, support for the pitch, strength of its rivals, position in the instrument's register and estimated sounding duration.
2. **Line continuity.** Search forward and backward across at most four attacks in a possible melodic line. A candidate gains support from a neighbor in the same section. Close pitches and little overlap are favored. The score for the best path on each side joins the evidence for other notes in the chord and repetitions of the same pitch.
3. **Recurring material.** Represent the surrounding 1.8 seconds on each side of an attack by relative pitch and timing. Exclude the current chord. Retrieve similar contexts at least 2.2 seconds away and within an octave, permitting transposition. Look for corresponding agreements at the very same pitch, and for groupings of sections on distant notes.

The [feature code](../../experiments/part_motion/links.py) is limited to 2,048 proposals per excerpt. It builds dense comparisons within a recording. The [fit](../../experiments/part_motion/fit.py) uses 121,680 in-range proposal and section pairs, with 9,167 positive assignments. All forty acoustic tables are out-of-fold on excerpts 01–10. Match each training reference at most once to a proposal for that section and pitch, preferring small timing errors and strong pitches. The same 20 coefficients apply to every instrument, with a quadratic penalty of 150 and bounded adjustments at prediction time. The [reader](../../experiments/part_motion/predict.py) retains the 0.25 threshold, section ranges and 67 ms suppression rule. Additional families stay frozen.

## Results

All figures compare delivered events in seconds. No bar placement or duration credit enters section F1. The F1 columns average over four recordings per excerpt and then over eight excerpts. Predictions and hits are pooled at 100 ms. The two fixed-count controls also preserve the pitch multiset at each proposal and lock potentially conflicting repetitions.

| Method | Predictions | Hits | Section 100 ms | Section 50 ms | Pitch 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single recording | 11,714 | 6,490 | 55.02% | 49.14% | 66.97% |
| Recalibration | 12,663 | 6,716 | 54.78% | 48.84% | 66.38% |
| Add line context | 12,632 | 6,712 | 54.81% | 48.94% | 66.34% |
| Add recurrence instead | 13,131 | 6,818 | 54.54% | 48.52% | 66.14% |
| **Both contexts** | **13,048** | **6,810** | **54.60%** | **48.65%** | **66.13%** |
| Omit the motif comparisons | 12,654 | 6,715 | 54.69% | 48.65% | 66.40% |
| Omit the four-step paths | 13,102 | 6,817 | 54.55% | 48.59% | 66.11% |
| Displace context by a third of the rows | 12,921 | 6,762 | 54.57% | 48.72% | 66.14% |
| Fixed count, both contexts | 11,714 | 6,490 | 55.02% | 49.13% | 66.97% |
| Fixed count, recalibration | 11,714 | 6,488 | 55.01% | 49.12% | 66.97% |
| Three additional performances | 12,364 | 6,916 | 57.08% | 50.79% | 68.48% |
| Also apply the single-recording adjustment | 13,390 | 7,169 | 56.81% | 50.47% | 67.82% |

The primary change was −0.42 points, positive on four of eight excerpts, with a descriptive paired interval of −1.28 to +0.42. The difference from displaced context was only +0.03 points, interval −0.14 to +0.19. Displacement preserves the marginal feature distributions and can leave similar textures in place. The bootstrap used 20,000 draws and seed 1843. These intervals describe previously studied passages.

Horn matches rose from 226 to 272 and trumpet from 53 to 72, at costs of 129 and 38 net extra predictions respectively. Flute went from 250 to 237 despite 15 more predictions. Neither version issued a trombone note. The large gap between the oracle and actual relabeling points to a limitation of this linear correction. A rule that changes very few section rankings cannot exploit the available slots. None of these comparisons demonstrates that the extra labels would improve a written score.

## Reproduce

With the original five-view out-of-fold files and retained section-headroom tables in place, use fresh directories. The scripts verify the earlier training source against its archived Git blobs, require exact reproduction of both baseline inventories and recheck all their historical grades. The later panel is excluded from fitting. The controls and predictions were [recorded](../../benchmarks/part-motion-first.json) before this comparison with the answers.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.part_motion_fit --out runs/part-motion/another
python -m scripts.part_motion_predict FIT_SEAL --fit runs/part-motion/another \
  --out outputs/part-motion/another
python -m scripts.part_motion_grade FORECAST_SEAL --forecast outputs/part-motion/another \
  --out outputs/part-motion/another-grade
```

Substitute the two digests printed by the preceding steps. The first grade seal is `72b6c978348f6ad2c5b6a36cc7e6938b12576834f51d39e0f84bef07f4e26e03`.
