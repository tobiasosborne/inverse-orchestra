# Is that one sustain or several strokes?

**All 32 net additional matches came from one excerpt.** The primary model found 32 more section attacks from 105 additions on 32 previously examined Beethoven recordings. Moving the acoustic measurements to the wrong times yielded 37. We are keeping the original reader.

The [coverage study](section-headroom.md) suggested that 1,008 of 1,588 attacks absent from the candidate pool had an earlier same-pitch proposal still sounding. That figure is an existence count in the unfiltered pool. Our experiment tests a narrower intervention. It requires an earlier attack already accepted by the **single-recording** reader in the same section at that pitch. That first decision may itself be wrong.

[Prior decisions](../../benchmarks/renewal.md) · [Frozen predictions](../../benchmarks/renewal-first.json) · [Section correction on the same passages](part-motion.md)

## Listening for a new stroke

The [analyzer](../../experiments/renewal/observe.py) offers a possible new attack every 10 ms inside each accepted pitched note in the twelve trained sections. Start more than 100 ms after the attack and stay at least 40 ms before release. Cut the search short when there is another accepted attack on the same pitch in that section, leaving over 100 ms of separation there too. No pitch, section or original onset may move.

An attack can coincide with other players restarting, a burst of broadband energy, a sudden increase of energy on the pitch's own harmonics, or a discontinuity in a previously steady phase. The reader measures these separately.

- Nine timing and note fields include the activity of other detected attacks and the location within the hold.
- An 80 ms Hann spectrum at 12 kHz measures broadband flux. At the proposed pitch, measure up to twelve harmonics below 5.4 kHz and compare them to frequency bins on either side. The Beethoven mixtures in this panel are already tuned to A440.
- To test phase, multiply the complex partial measured 30 ms before and after the current sample by the squared conjugate at the center. A constant frequency offset cancels in the resulting phase. Vibrato, competing players, room reflections and interference can also break continuity.
- Look for energy changes at equal lags on both sides, testing intervals from 90 to 320 ms with support two intervals away. These cues need not follow the notated beat.

Training used the same out-of-fold recordings of excerpts 01–10 as the line experiment. Of 441,570 offered frames, 5,003 were within 40 ms of a reference attack that had no retained same-pitch, same-section detection within 100 ms. Neighboring labels overlap. Four boosted classifiers each use 85 trees of at most 12 leaves. The [trainer](../../experiments/renewal/learn.py) exports numeric splits, verifies the probabilities on a training subsample and fixes all four classifiers before forecasting.

The [reader](../../experiments/renewal/read.py) takes the strongest scores first, keeps new attacks at least 90 ms apart on each section and pitch, and splits the earlier sounding gate at each new onset. A cutoff of 0.45 sets the primary count. The other models and the circular 2.37-second displacement control use that same number of additions per performance. No control fell short. This makes them ranking controls, conditional on the primary model's choice of how many strokes to add. In particular the displacement control still has the correct note and timing fields.

Training labels are windows. One missed onset can supervise up to
nine frames. A single observed attack can exclude two nearby reference
attacks from training. The separate one-to-one grade below counts both
references and gives the observed attack at most one hit.

## The full comparison

The [grader](../../scripts/renewal_grade.py) rematches each complete inventory one to one by section, pitch and time. New hits in the table are net changes in matches within 100 ms. Counts are pooled. F1 percentages average the four recordings per excerpt and then the eight excerpts. The last column also requires a release within 50 ms or 20% of the reference length, whichever is larger.

| Reading | Additions | Net hits | Section 100 ms | Without excerpt 14 | Section 50 ms | With release |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 55.02% | 57.95% | 49.14% | 29.27% |
| Timing and note only | 105 | 26 | 55.07% | 57.84% | 49.16% | 29.20% |
| Also broadband | 105 | 32 | 55.12% | 57.86% | 49.19% | 29.24% |
| Also harmonic magnitudes | 105 | 31 | 55.11% | 57.83% | 49.18% | 29.17% |
| **Full, including phase** | **105** | **32** | **55.11%** | **57.83%** | **49.20%** | **29.18%** |
| Full at displaced acoustic times | 105 | 37 | 55.15% | 57.84% | 49.19% | 29.31% |
| Exploratory cutoff 0.20 | 442 | 123 | 55.15% | 57.42% | 49.20% | 28.93% |
| Exploratory cutoff 0.70 | 5 | 3 | 55.04% | 57.94% | 49.15% | 29.27% |

The primary change was +0.09 points, with a descriptive paired interval from −0.19 to +0.53 points over 20,000 resamples of the eight reused excerpts. Only one excerpt improved. Within excerpt 14, 39 additions gave 32 more hits. Elsewhere, 66 additions gave none. The 96 new violin strokes accounted for 31 net matches and a single viola addition for the other. The full method shortened 40 original gates.

The displaced control got 36 hits on excerpt 14 and one elsewhere. That result is consistent with the repetition density and the inherited time grid doing most of the work. Neither the primary comparison nor the phase ablation justifies a new default. The partially successful projection onto an instrumental line says nothing about whether a printed score would use separate notes, measured tremolo or an unmeasured tremolo sign.

A better evaluation needs several independent passages of regular measured repetitions, interrupted repetitions, unmeasured tremolos and genuine long notes. Preserve the spacing and density controls. A target that distinguishes how many attacks to play from how to write them is especially important here.

## Reproduce

With the original five-view training files and section-headroom tables present, use the local research environment and fresh folders. The scripts use the published input digests.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.renewal_fit --workers 6 --out runs/renewal/another
python -m scripts.renewal_predict FIT_SEAL --fit runs/renewal/another \
  --workers 6 --out outputs/renewal/another
python -m scripts.renewal_grade FORECAST_SEAL --forecast outputs/renewal/another \
  --out outputs/renewal/another-grade
```

Use the digests printed at each step. The initial grade seal is `443339631f5d13b4860e54aa3a62103a2a78608c0fde264ad7cdc0f62851d99f`. [Tests](../../tests/test_renewal.py) include a constant detuning versus a true phase reset, independent simultaneous sections, displaced waveform evidence, spacing and the numeric tree reader.
