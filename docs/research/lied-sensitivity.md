# Winterreise singer-reader sensitivity

The adapted reader retains a substantial pitch advantage away from exact piano unisons. Its work-balanced pitch F1 is **72.72%** after removing those vocal frames, compared with **54.40%** for smoothing and **37.05%** for the original reader. This post hoc audit uses the seven previously released songs and the [sealed first forecasts](../../benchmarks/lied-forecast.md). It reproduced all published counts for all 140 forecasts. The same two recording conditions recur across songs. Results describe this cycle and remain development evidence.

## When the piano plays the same pitch

At each 25 Hz frame, the reference singing pitch is the nominal pitch from the audio-note alignment. The three recall groups use the simultaneously annotated piano keys. An exact-key match takes precedence. The second group requires at least one key exactly seven or twelve semitones away in either direction. The remaining group includes other accompaniment and frames with no active piano key. The 36,699 voiced frames comprise 17,292 exact unisons, 10,883 octave or fifth frames and 8,524 other frames.

The non-unison pitch F1 excludes only exact-unison vocal frames from both sides of the calculation. All 23,823 nonsinging frames remain eligible. The adapted reader still has 1,883 detections on annotated piano-only frames and another 95 on frames with neither instrument annotated. In this restricted task it matches 15,625 of 19,407 voiced frames with 20,808 predictions. Each table entry averages song scores after pooling its two performances.

| Reader | Unison recall | Octave or fifth recall | Other recall | Non-unison pitch F1 |
| --- | ---: | ---: | ---: | ---: |
| Original | 40.36 | 32.73 | 35.68 | 37.05 |
| Recalibrated | 46.65 | 36.41 | 39.52 | 36.61 |
| Smoothed | 64.67 | 56.78 | 57.34 | 54.40 |
| Adapted frame winner | 87.34 | 82.05 | 70.38 | 71.47 |
| Path without attacks | 84.95 | 80.28 | 67.61 | 71.48 |
| First model alone | 87.49 | 77.03 | 68.97 | 69.68 |
| Single from scratch | 83.76 | 75.52 | 65.93 | 69.05 |
| Single without CTC | 83.39 | 79.32 | 69.41 | 72.42 |
| Single without piano loss | 84.17 | 77.89 | 70.91 | 71.78 |
| Adapted ensemble | 86.64 | 81.24 | 70.58 | 72.72 |

The piano-line sham chooses the highest active annotated keyboard key. It scores 12.19% pitch F1, or 15.43% when restricted to the adapted reader's fixed voice-activity gate. This supplies two annotation-driven controls and uses no vocal labels to select the sham pitch. The highest key is only one possible piano line. A stronger ideal control can choose any active annotated piano key and emit it only when that key is correct. Its ceiling is 61.35% pitch F1 under the same song weighting. A correct piano copy can occur only on an exact-unison frame, so the oracle emits exactly those frames. This rules out literal copying of simultaneous annotated piano pitches as a complete explanation. It leaves possible contributions from piano harmonics, ringing releases and timing errors in the annotations.

## Paired changes across songs

Both renditions contribute counts to one score per composition. The bootstrap draws seven songs with replacement 20,000 times, with seed 6251. The table shows the adapted ensemble minus each comparison in percentage points, with the paired 95% percentile interval in brackets. The intervals are descriptive. They reuse one cycle with the same performers throughout.

| Comparison | Pitch F1 | Onset F1 at 120 ms | Onset F1 at 50 ms | Onset and release F1 |
| --- | ---: | ---: | ---: | ---: |
| Original | +40.54 [+37.58, +43.23] | +37.57 [+32.82, +42.35] | +32.05 [+27.91, +36.30] | +36.30 [+30.97, +41.40] |
| Recalibrated | +38.83 [+35.91, +41.48] | +39.40 [+34.89, +43.89] | +32.87 [+28.97, +36.72] | +36.39 [+30.40, +41.68] |
| Smoothed | +20.52 [+16.31, +24.39] | +36.45 [+35.15, +38.07] | +34.53 [+30.68, +38.01] | +31.73 [+29.28, +34.02] |
| Adapted frame winner | +0.72 [-0.01, +1.61] | +7.97 [+5.45, +10.57] | +11.44 [+8.98, +13.83] | +9.92 [+4.44, +14.73] |
| Path without attacks | +1.50 [+0.37, +3.21] | +8.91 [+5.87, +12.27] | +10.63 [+8.10, +13.10] | +12.92 [+6.35, +18.16] |
| First model alone | +1.48 [+0.76, +2.15] | +3.81 [+2.77, +4.73] | +6.36 [+5.04, +7.90] | +4.59 [+3.52, +5.66] |
| Single from scratch | +3.65 [+2.04, +4.94] | +3.96 [+1.87, +5.99] | +5.27 [+3.07, +7.30] | +4.35 [+0.95, +7.35] |
| Single without CTC | +1.92 [+0.99, +2.72] | +2.30 [+0.37, +4.11] | +1.58 [-0.03, +3.22] | +1.94 [-1.56, +4.99] |
| Single without piano loss | +1.37 [+0.66, +2.06] | +1.47 [-0.08, +2.89] | -0.30 [-1.23, +0.74] | +1.60 [-1.22, +4.71] |

The non-unison pitch gain is +35.68 points over the original reader [29.84, 41.13] and +18.32 over smoothing [14.60, 22.02]. Pitch gain over the adapted frame winner is small, with an interval spanning zero. The attack-aware path improves the 120 ms result by 8.91 points over the otherwise identical path without attacks [5.87, 12.27]. Removing the auxiliary piano loss gives a slightly higher 50 ms F1 than the ensemble, with a paired interval spanning zero. These comparisons separate the improvement over older readers from the smaller effects of individual design choices.

Against the matched first single model, removing the piano loss gives +6.66 points of 50 ms onset F1 [4.77, 8.78]. Removing CTC gives +4.78 [3.96, 6.00]. Both single-fit contrasts leave much smaller changes in full pitch F1. The individual models retain their original development-selected checkpoints.

The individual pitch F1 differences use the same sign as the interval table.

| Comparison | 03 | 06 | 07 | 11 | 15 | 22 | 23 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +45.45 | +38.70 | +42.73 | +37.22 | +43.14 | +42.94 | +33.61 |
| Recalibrated | +43.11 | +37.66 | +41.65 | +36.23 | +42.47 | +39.22 | +31.47 |
| Smoothed | +23.64 | +20.19 | +20.86 | +16.53 | +23.80 | +28.62 | +9.97 |
| Adapted frame winner | +0.78 | +0.15 | +0.94 | +1.07 | -0.49 | +2.98 | -0.39 |
| Path without attacks | +0.47 | +0.52 | +1.99 | +1.02 | +0.19 | +6.28 | +0.07 |
| First model alone | +2.37 | +1.10 | +1.86 | +2.08 | +0.01 | +2.63 | +0.28 |
| Single from scratch | +3.33 | +3.83 | +5.27 | +4.84 | +3.18 | +5.82 | -0.68 |
| Single without CTC | +3.19 | +2.29 | +2.93 | +2.24 | -0.11 | +2.52 | +0.39 |
| Single without piano loss | +1.49 | +2.17 | +2.75 | +1.09 | +0.11 | +1.89 | +0.06 |

## Timing sensitivity of the labels

Translate annotation onsets and releases by the stated amount while preserving each interval's length and the forecast time grid. A positive shift moves the annotation later. Either shift both instruments together or shift the voice alone. Scores use the original recording support and retain every reference note in the event denominator. The unshifted score remains primary. Moving the piano labels changes only diagnostics that use the piano.

| Label shift (ms) | Original pitch F1 | Smoothed pitch F1 | Adapted pitch F1 | Adapted onset 120 | Adapted onset 50 | Adapted non-unison F1, shared | Adapted non-unison F1, voice only |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -120 | 41.18 | 62.31 | 76.12 | 45.01 | 11.54 | 67.05 | 63.15 |
| -80 | 41.90 | 63.00 | 79.10 | 63.12 | 18.31 | 69.85 | 67.29 |
| -40 | 42.21 | 62.90 | 81.51 | 68.80 | 35.72 | 72.02 | 71.04 |
| 0 | 42.02 | 62.04 | 82.56 | 68.60 | 50.55 | 72.72 | 72.72 |
| 40 | 40.54 | 60.48 | 81.12 | 65.53 | 42.01 | 71.25 | 70.25 |
| 80 | 38.31 | 58.49 | 78.40 | 60.60 | 19.85 | 68.56 | 66.13 |
| 120 | 36.29 | 56.20 | 75.33 | 46.98 | 7.81 | 65.57 | 62.02 |

Every tested shift leaves an adapted pitch advantage over smoothing. The gain ranges from 13.81 to 20.64 points. The lowest paired interval endpoint is +10.53 points. By contrast, the adapted 50 ms onset result falls to 7.81–11.54% at the two 120 ms shifts. The pitch result survives these coherent timing errors more readily than the boundary result. The shifts probe systematic timing errors. They provide no estimate of real note-by-note annotation uncertainty.

## Transfer between the two recorded renditions

Each saved single-performer model received gradient updates from its own singer on 13 fitting songs. The sealed training histories selected epoch 18 for HU33 and epoch 15 for SC06 using all eight development recordings, including the opposite singer. The published silence bias of 0.75 was also chosen across both singers. The comparison below therefore measures transfer to a performer outside parameter training. The opposite performer still informed checkpoint selection and the published gate. The original detector and smoothed detector columns come from the sealed forecasts. No operating point was selected during this analysis.

| Evaluation | Original | Smoothed | One-singer fit, same performer, bias 0.75 | One-singer fit, opposite performer, bias 0.75 | Opposite performer, bias 0.45 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HU33 | 44.46 | 67.73 | 82.76 | 80.98 | 80.80 |
| SC06 | 39.23 | 55.65 | 78.68 | 73.99 | 74.14 |
| Both renditions | 42.02 | 62.04 | 80.76 | 77.78 | 77.75 |

At the published gate, the opposite-performer fit gains 15.73 points over smoothing [11.35, 20.08] and loses 2.98 points against the matched performer fit [−3.90, −2.19]. Its onset and release F1 is 40.01%, compared with 44.02% for the matched fit and 48.00% for the adapted ensemble. The historic training-time silence bias of 0.45 changes little in the pitch comparison. The pianist, singer, era and recording change together. Two renditions support this paired comparison, with limited evidence for a new singer or recording condition.

### Final checkpoints with fitting data from one performer

A separate fit for each donor uses the same warm start, seed, batch size, loss and cosine learning-rate schedule as the historical single-performer fits. Each optimizer reads only its donor's 13 fitting songs. It performs 19 updates per epoch, saves the epoch 26 parameters and omits validation entirely. Forecasts use the fixed historical silence bias of 0.45. This removes direct use of the opposite performer in checkpoint selection and gate calibration for these fits. The architecture and experiment were developed after exposure to the corpus, so this remains a post hoc test.

Training both models took 58.9 s. Peak PyTorch reserved memory was 2,285,895,680 bytes per fit under a 3,600,000,000-byte cap. The fit seal is `6d3a8df335efc205013dbe2a11d49b850e80505df76ff0cc0b961b1985595b4d`. The stage that predicts the held recordings uses CPU and consumes waveform samples alone. The following grade uses the published labels and the fixed original-reader forecasts.

| Evaluation | Same-performer pitch F1 | Opposite-performer pitch F1 | Opposite non-unison pitch F1 | Opposite onset 120 | Opposite onset and release |
| --- | ---: | ---: | ---: | ---: | ---: |
| HU33 | 82.42 | 79.84 | 67.54 | 63.91 | 41.71 |
| SC06 | 76.55 | 70.44 | 60.63 | 55.29 | 35.53 |
| Both renditions | 79.57 | 75.64 | 64.44 | 59.69 | 38.66 |

Across both renditions, the opposite-performer fit gains 13.60 pitch F1 points over smoothing [9.43, 17.56] and 33.62 over the original reader [30.69, 36.24]. Outside exact piano unisons it gains 10.04 points over smoothing [3.87, 14.82]. The opposite-performer fit trails the matched fit by 3.92 pitch points [3.21, 4.58]. The historic opposite fit at the same gate scored 77.75%, a 2.11-point gap [1.00, 3.17]. The final-epoch training loss traces differ from the historical runs. This last comparison includes retraining variability and cannot isolate the effect of removing validation. The gains over the detector controls survive in both transfer directions. They still represent two specific performer and recording conditions.

## Reproduction and audit

Run from the repository root with the published local artifacts. Use fresh destinations for each command. Retain the digests printed by each forecast and fit before invoking the next stage. The first-forecast analysis uses the published forecast, answer and grade digests. The extra fits and forecasts stay in `runs/lied-sensitivity/`, with grade reports in `outputs/lied-sensitivity/`.

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python -m scripts.lied_sensitivity --output outputs/lied-sensitivity/reproduced-sensitivity.json
python -m scripts.lied_crossvoice predict --run runs/lied-sensitivity/reproduced-historic
python -m scripts.lied_crossvoice grade --run runs/lied-sensitivity/reproduced-historic --digest "$HISTORIC_FORECAST" --report outputs/lied-sensitivity/reproduced-historic.json
python -m scripts.lied_crossvoice fit-fixed --device cuda --run runs/lied-sensitivity/reproduced-fit
python -m scripts.lied_crossvoice predict --fixed-fit runs/lied-sensitivity/reproduced-fit --fixed-digest "$FIXED_FIT" --run runs/lied-sensitivity/reproduced-fixed
python -m scripts.lied_crossvoice grade --run runs/lied-sensitivity/reproduced-fixed --digest "$FIXED_FORECAST" --report outputs/lied-sensitivity/reproduced-fixed.json
python -m pytest -q tests/test_lied_sensitivity.py tests/test_lied.py tests/test_lied_listen.py
```

The reports retain per-recording counts, all paired measures and individual song deltas. They also retain the score of every reader and paired pitch and onset changes at every tested label shift. A second CPU execution reproduced the historic cross-rendition forecasts byte for byte.

| Local artifact | SHA-256 |
| --- | --- |
| `outputs/lied-sensitivity/sensitivity-complete.json` | `2a688bfc3558175be2198839c3d05b9ee9ab87e8afe2f967ae029a6160b8f0dc` |
| `runs/lied-sensitivity/crossvoice-replay/seal.json` | `26badea48347c62c4241bafcdb6907203f97edebadc11edc176f1aa8ff8fceca` |
| `outputs/lied-sensitivity/crossvoice-complete.json` | `13abd9c622af0c31a14be279f50dc6eda74b9d64d551839f768a1b6f46f44eb9` |
| `runs/lied-sensitivity/fixed26-fit/seal.json` | `6d3a8df335efc205013dbe2a11d49b850e80505df76ff0cc0b961b1985595b4d` |
| `runs/lied-sensitivity/fixed26/seal.json` | `03032ece21a16b879e63fdf1a98fc8e04e1c80475f74ec860fdbfc2e7c1b711a` |
| `outputs/lied-sensitivity/fixed26.json` | `30228c410c1d8ac0bca1722241f701c4605a4f98d6cbab74a8c7739bc244d5cf` |
