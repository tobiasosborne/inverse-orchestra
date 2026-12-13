# Do independent partial phases predict unheard samples?

**Yes for pitch discrimination. The evidence for changing the written score is weak.** A harmonic model fitted on the two sides of a gap predicted 24 ms of actual sound. Searching a fixed pitch grid with signed error gave 22.54% average precision for sounding pitches. Scoring the very same predictions by magnitude gave 14.85%. A separately fitted phase-blind model got 11.88%. Signed error beat both magnitude methods on all nine works.

The advantage narrowed when proposing edits to a strong chamber estimate. Across two separate experiments with 40 and 54 insertions, the calibrated signed reader and the detector chose 87 of the same 94 notes. The signed reader gained three pitch matches over the detector in the early passages and tied it in the later passages. Neither result supports switching the published default.

These are ten **already exposed** URMP development recordings, nine compositions, with both arrangements of the same work grouped. The [previous study](revision.md) gave signed samples just 8% weight, used one phase per note, estimated the sound in the interval it judged and let the existing note keep its better rendering. The present test removes all four restrictions. It preserves those older predictions and reproduces their late detector-only edit budget and selections exactly.

## What the estimator can hear

The [reader](../../experiments/phase_fit/__init__.py) takes two 40 ms arrays. It receives no target samples while fitting. These measurements use the original 48 kHz mono samples with no resampling, filtering or window overlap across a boundary. On the fixed grid, each 156 ms cell has the following layout in milliseconds.

| Prediction | First fit | Second fit | Withheld target | Other sound |
|---|---|---|---|---|
| Interpolation | 44–84 | 116–156 | 88–112 | Unused |
| Past only | 0–40 | 44–84 | 88–112 | Unused |

There is a 4 ms guard on either side of the target. Times, pitch hypotheses, tuning search, profile and background are identical for the two scoring rules applied to a given fit. The estimator returns compact controls, with no sample fragments or target residual.

1. For each offered pitch try 17 offsets from −48 to +48 cents and five linear frequency slopes corresponding to −32, −16, 0, +16 or +32 cents over 72 ms. The stationary comparison uses the same offsets at zero slope. All rivals get the same harmonic count, up to eight, restricted by the highest proposed frequency.
2. On each flank, approximate a chirp by its tangent at the window center. Sample a tapered Fourier transform at each predicted harmonic frequency. Rotate the projections to a common time origin and average them, retaining a **separate complex coefficient for every harmonic**. Shrink weak partials and apply a small fixed penalty to extreme tunings and slopes. Choose the grid entry with highest weighted partial energy on these fit blocks alone.
3. For the independent magnitude fit, interpolate the magnitudes of the flank transforms and average without phase alignment. Use the same frequency grid, priors, number of partials and opportunities. Subtract background power in this path and complex components in the coherent path. The implementations differ in arithmetic cost. The number of trials is identical.
4. Predict the held block with the fitted chirps. A proposal receives exactly one rendering, as does each rival. The omission consists of the common background alone. It is silence on the fixed grid. Let gain be the error of the omission minus the error with this candidate, divided by target energy in the same representation. Over several blocks, pool numerators and denominators before division.

**Signed** is literal squared error over the 1,152 held samples, with 100% weight. **Complex** uses the squared difference of the full complex Fourier transforms with a Hann taper. Parseval makes this a taper-weighted signed error. **Magnitude** discards phase only when comparing those same spectra. **Phase-blind** uses the separate magnitude fit and compares observed magnitude with the square root of the predicted power summed over partials under independent uniform phases. A further control analytically averages signed error over randomly rotated candidate phases, preserving their levels and the fitted background. With zero expected cross term, that control can never improve signed error over omission.

## A detector-free test on real audio

Every 400 ms from each recording midpoint, we offered all 69 MIDI pitches from 28 through 96 at a fixed location. This branch had no proposed notes, instrument list, player profiles, detector embeddings or timing labels. None of its target samples participated in any flank fit. The timing control rotated predictions by 38.2% of the sequence of cells within the same recording.

[Grading](../../scripts/phase_fit_grade.py) used two populations. Average precision (AP) pools all 88,596 pitch and time pairs, with 3,482 pitches annotated as sounding at target center. Top 1 asks whether the strongest response is a sounding pitch in each of 1,197 nonempty cells out of 1,284. For forced comparisons we required the reference note to last across the whole 156 ms cell and the rival to be absent throughout. The 2,519 eligible pitch instances gave 5,013 semitone and 4,059 octave comparisons, counting both directions where possible. Ties receive half credit. Long notes can appear in several cells.

| Scoring rule | AP | Top 1 | Semitone | Octave | Stable pitches passing | Absent semitones passing | Absent octaves passing |
|---|---:|---:|---:|---:|---:|---:|---:|
| Signed | 22.54 | 60.40 | 90.90 | 75.49 | 88.45 | 15.46 | 75.76 |
| Complex | 20.82 | 55.97 | 89.53 | 72.55 | 87.34 | 19.99 | 75.26 |
| Magnitude | 14.85 | 56.14 | 87.37 | 74.38 | 99.17 | 98.80 | 95.07 |
| Phase-blind | 11.88 | 50.88 | 84.30 | 71.99 | 99.21 | 98.90 | 95.25 |
| Signed, no drift | 21.63 | 56.81 | 90.13 | 73.64 | 87.34 | 17.69 | 74.94 |
| Signed, past only | 17.88 | 46.87 | 85.18 | 66.67 | 78.13 | 13.86 | 65.09 |
| Phase-blind, past only | 10.24 | 46.78 | 81.09 | 70.81 | 97.86 | 97.57 | 93.59 |
| Signed, wrong time | 5.67 | 13.37 | 48.93 | 48.46 | 17.43 | 12.83 | 11.80 |

The table pools cells, while the intervals below weight works equally.
Several cells may describe the same sustained note, and the same pitch
can supply rivals in both directions. All entries are percentages.
Passing means a gain of at least 0.01 in that loss, a common energy test without calibration to a shared false-alarm rate. Adjacent pitches can overlap heavily in a short magnitude spectrum. Octave rivals can explain many of the same harmonics even with phase. A positive gain from silence alone is a poor criterion for adding a note.

For uncertainty, average recordings of each work before averaging works equally. Resample those nine paired work differences 20,000 times with seed 6251. The signed AP advantage over phase-blind was +10.03 percentage points (95% interval +7.77 to +12.78), and over magnitude +7.04 (+4.96 to +9.38). Allowing drift gained +1.22 (+0.84 to +1.65) over stationary signed. The advantage over phase-blind for semitones was +5.23 (+1.99 to +8.50), but only +1.92 (−1.99 to +4.93) for octaves. These intervals describe this small panel with many related comparisons.

## Conditional tests with other players sounding

The [event reader](../../experiments/phase_fit/events.py) fits a chair's tuning and partial amplitude prior on the distant first 35% for late proposals, or last 35% for early proposals. Only the distant excerpt is resampled to estimate this prior. Up to five overlapping voices are modeled sequentially on each pair of flanks. Every rival receives the same remaining background. The reader scores up to three disjoint supports distributed across a proposal. Very short proposals include some surrounding audio.

The five-voice limit means even the intact estimate may omit real
neighbors in dense passages. A test near a file edge can get no onset
comparison. Here the disjointness applies to each acoustic comparison. The upstream detector heard the whole file, and different events may share wall-clock windows. The [chamber baseline](chamber.md) assumes the anonymous instrument inventory. Its pretrained detector has prior exposure to URMP solos, and these composition folds do not remove that history. Only the fixed grid excludes detector conditioning entirely.

The [calibration labels](../../scripts/revision_train.py) use one-to-one
matching of individual pitch attacks with native rows favored in a tie.
An edit's final value depends on how the entire set of accepted notes
matches after the change. Optimizing those two quantities can give
different rankings.

### When the right answer is available

We retained all previously proposed masked notes and alternatives. After sealing predictions, the old grading rule kept 409 positives with the same pitch and section within 100 ms and discarded alternatives matching a true event in the proposed section. Each accuracy below compares two hypotheses on the identical background. For the separate false-addition test we restored the real note to the background and tested 775 semitone or octave decoys against the intact estimate.

| Scoring rule | Semitone | Octave | Section | True restorations passing | Intact decoys passing | Area under ROC curve |
|---|---:|---:|---:|---:|---:|---:|
| Signed | 379/399 | 324/376 | 177/306 | 85.57% | 10.97% | 90.69% |
| Complex | 376/399 | 318/376 | 168/306 | 85.57% | 14.19% | 89.45% |
| Magnitude | 359/399 | 324/376 | 174/306 | 86.55% | 15.74% | 91.63% |
| Phase-blind | 361/399 | 335/376 | 183/306 | 88.26% | 13.94% | 92.95% |

For the 409 correct restorations, median signed error divided by target energy fell from 0.508 for the background to 0.198 with the pitch. The median paired reduction was 0.187. Wrong-time fits won only 192/399 semitones. Signed scoring helps with nearby pitches, yet the phase-blind fit had better omission discrimination by area under the ROC curve. The previous long-interval in-sample model won 398/399 semitones and 362/376 octaves on this same conditional set. Its longer observation and different loss make that a point of reference, with no equal-budget superiority claim.

### Natural opportunities

Among the earlier 117 possible insertions, 45 could independently increase the one-to-one pitch match count. Signed gain ranked them with 54.98% AP, compared with 52.35% complex, 48.31% magnitude, 43.83% phase-blind, 44.35% without neighbors, 48.49% with shifted timing, 59.04% for the existing detector and line prior, and 62.79% for the earlier in-sample synthesis benefit. The signed minus phase-blind difference has a work-resampled interval from −1.6 to +24.9 points. With only 12 helpful pitch substitutions among 1,504 rivals, signed gain had 4.36% AP and its ten highest ranks would lose six matches in aggregate when graded independently. We did not apply those switches.

## Fixed-budget score revisions

We froze the new acoustic table independently of the supervised chamber decisions. It uses the [same raw trajectory](../../experiments/revision/detection.py) for all observations. Each logistic fit trained exclusively on **late passages of eight other works**. The first halves provide additional passages left untouched by the earlier edits. The roster-assisted original enters only when applying edits. The detector has 54 earlier features. Each acoustic comparison adds the gain of that pitch, the strongest semitone and octave gains and the two margins, compressed by the inverse hyperbolic sine after division by 0.02. The joint fit includes both signed and phase-blind features. All coefficients and standardization use training rows only.

The [edit experiment](../../scripts/phase_fit_edit.py) ranks unused observations in each recording and takes the nearest integer to 20%. There were 193 early and 279 late opportunities, of which 77 and 97 could individually add a pitch hit. Every reader inserted 40 early or 54 late notes. Each side starts from the untouched original score, with no clock changes. The first two metrics below are one-to-one F1 within 100 ms in the affected half. The final two use the **whole exported MusicXML** and exact nominal MIDI bar, time signature, rational offset, concert pitch and section, also requiring exact duration for spans. These are work means in percent. The [evaluation limits](chamber-reference.md) apply.

| Passage and ranking | Pitch | Section | Written onset | Written span |
|---|---:|---:|---:|---:|
| Early, original | 94.823 | 91.979 | 86.431 | 56.234 |
| Early, detector | 94.817 | 91.915 | 86.323 | 56.081 |
| Early, signed | 94.894 | 91.935 | 86.302 | 56.070 |
| Early, phase-blind | 94.874 | 91.915 | 86.312 | 56.070 |
| Early, joint | 94.921 | 91.935 | 86.302 | 56.097 |
| Late, original | 93.896 | 91.759 | 86.431 | 56.234 |
| Late, detector | 94.004 | 91.795 | 86.439 | 56.237 |
| Late, signed | 94.004 | 91.795 | 86.463 | 56.261 |
| Late, phase-blind | 94.013 | 91.776 | 86.430 | 56.240 |
| Late, joint | 94.032 | 91.795 | 86.439 | 56.240 |

Signed and detector selections overlapped on 36/40 early and 51/54 late insertions. The early signed model gained 24 pitch hits over the original, the detector 21. Late, both gained 28. Written span counts for signed went from 2,777 to 2,777 early and 2,792 late. For the detector the counts were 2,778 and 2,791. Adding a 1% removal budget (27 early and 26 late) left signed pitch F1 at 94.666% and 93.880%, both below the unedited reader. All 152 distinct new editions passed ledger, CSV, MIDI and MusicXML checks.

## API and reproduction

```python
from experiments.phase_fit import Plan, Source, fit

plan = Plan(rate=48000)
left, right, withheld = plan.split(samples)  # 112 ms of native mono
forecast = fit(left, right, [Source(60), Source(61)], [Source(55)], plan=plan)
loss = forecast.evaluate(withheld)
signed_gains = loss.gain("signed")  # one entry for each candidate
estimates = forecast.waveforms()  # background, then each proposed addition
```

[Tests](../../tests/test_phase_fit.py) check physical data separation, chirps, phase invariance of the independent fit, Parseval, scale, rival order and energy pooling. For the full run, start in a checkout with fresh phase-fit output directories. It needs the same development recordings, cached listening passes, raw tables, candidate bank and sealed scores as the [previous study](revision.md), plus its development annotations for training and grading. Retain the printed digests before subsequent stages. No downloads or accelerators are needed.

```sh
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_phase_fit.py
phase_receipt() {
    sha256sum "$1/seal.json" | cut -d' ' -f1
}
python -m scripts.phase_fit_measure grid
python -m scripts.phase_fit_measure controlled
python -m scripts.phase_fit_measure raw
python -m scripts.phase_fit_edit train "$(phase_receipt runs/phase-fit/raw)"
python -m scripts.phase_fit_edit write "$(phase_receipt runs/phase-fit/folds)"
python -m scripts.phase_fit_grade \
    --grid-seal "$(phase_receipt runs/phase-fit/grid)" \
    --fixed-seal "$(phase_receipt runs/phase-fit/controlled)" \
    --raw-seal "$(phase_receipt runs/phase-fit/raw)" \
    --edit-seal "$(phase_receipt outputs/phase-fit/edits)"
```

The [three measurements](../../scripts/phase_fit_measure.py) took about 65, 11 and 89 seconds on five CPU workers. Fitting, exporting and grading took about 3, 18 and 13 seconds. Local predictions and diagnostics used roughly 110 MiB. All six SHA-256 seals below were verified against independently logged digests covering 689 outputs and 57 declared source dependencies.

| Stage | SHA-256 of seal.json |
|---|---|
| Detector-free grid | `7fe6b3ee51b63e9270a7a9d6b7d074851ec4da6101e20867f95a98afddae3916` |
| Controlled comparisons | `7074dd4c25a97869bcc3d89d89288afbeda25e626a96a9a93e352e0cd0864f47` |
| Raw features | `7cf60b8ad5929b91cda365bcea5692e8be5325bfde76e809991f4141604c0e7f` |
| Work-excluded models | `67056c367063554aea0f3cba5356e7ad0d1b6a03382e5ed4f037045f118531c5` |
| Written predictions | `5a063539b2240615e4f28ce253ca9fc3cbc4e9b3866881902c5b3e43f6efdc44` |
| Grade | `3f4ed8ca54485c69c703f043ec75f4dbcca05f64312738a55bc7091c72c24da7` |

## Follow-up after the first grade

The next comparisons were designed after seeing the results above. They use the same exposed recordings and leave the first predictions intact.

### Octaves and repeated attacks

Many false octave rivals passed the original energy test. Also, 120 of 174 potentially useful insertions across both halves had a previous same-pitch attack still sounding or ending within the preceding 150 ms. To test whether the signal supports a **new attack**, the [follow-up](../../scripts/phase_fit_onset.py) uses disjoint 112 ms supports before and after each proposed onset. Their nearest edges lie 4 ms from the proposed boundary. Each predicts a 24 ms block centered 60 ms from that boundary.

- Silence just the odd harmonics of the fitted candidate without refitting. Compare this with the full prediction to measure the contribution beyond its even harmonics. This difference should be small for a hypothetical low note whose second harmonic explains the actual higher pitch.
- Preserve the estimated post-onset background. Extrapolate the candidate's earlier frequency, drift and complex coefficients by 120 ms and compare it with a fresh post-onset model on the same held block. Exclude same-pitch voices from both nuisance fits. A worse continuation can reflect vibrato, release or foreground changes as well as a fresh attack.
- Fit the same detector with 15 added features covering the post-onset pitch and its rivals, harmonic contributions, and before/after differences. Compare with controls that omit either group of added measurements, use a magnitude score, or shift the entire pair to another location in the same half. The primary comparison still includes all raw opportunities. A secondary fit trains and ranks only the supplementary peaks, keeping each recording's total edit count unchanged.

On the first detector-free grid, an odd-harmonic gain of at least 0.01 admitted **47.94%** of absent octave rivals, down from 75.76% for the full signed gain. The rate fell on all nine works. Stable-pitch retention fell from 88.45% to 84.08%. AP slipped from 22.54% to 22.16% and octave forced-choice accuracy from 75.49% to 74.80%. Fewer false accepts at this cutoff did not imply better ranking.

The table reports AP for individually useful insertions and the resulting work-mean F1 percentages. The same 40 early and 54 late changes were allowed per method, with separate editions for each half. All models continue to train on late events of the other works only.

| Passage and evidence | Insertion AP | Pitch | Section | Written onset | Written span |
|---|---:|---:|---:|---:|---:|
| Early, detector | 64.25 | 94.817 | 91.915 | 86.323 | 56.081 |
| Early, signed post-onset only | 67.56 | 94.951 | 91.964 | 86.318 | 56.046 |
| Early, signed with harmonic and onset contrasts | 64.77 | 94.903 | 91.974 | 86.333 | 56.084 |
| Early, phase-blind | 64.70 | 94.895 | 91.935 | 86.323 | 56.029 |
| Early, shifted pair | 63.69 | 94.771 | 91.868 | 86.347 | 56.105 |
| Late, detector | 53.24 | 94.004 | 91.795 | 86.439 | 56.237 |
| Late, signed post-onset only | 54.07 | 93.892 | 91.724 | 86.401 | 56.263 |
| Late, signed with harmonic and onset contrasts | 53.14 | 93.859 | 91.678 | 86.376 | 56.225 |
| Late, phase-blind | 54.08 | 93.927 | 91.679 | 86.351 | 56.175 |
| Late, shifted pair | 54.10 | 93.967 | 91.757 | 86.439 | 56.253 |

The new signed rule shared 32/40 early and 43/54 late insertions with the matched detector. It gained three early pitch hits and lost two late hits relative to that detector, with the same number of written spans early and one fewer late. The supplementary-only fits had 180 early and 235 late opportunities. Signed and detector-only rankings tied on pitch F1 in both halves. Their APs were 68.40% versus 69.64% early and 42.62% versus 44.95% late. **We found no consistent gain from the new onset or harmonic evidence on actual score revisions.**

### How far can phase predict?

A 24 ms magnitude spectrum has limited frequency resolution. To check whether that choice favored signed error, we ran a [new detector-free test](../../scripts/phase_fit_horizon.py) on the first halves. Each 400 ms pair contains two separate slots. A seeded draw assigns one the original 24 ms gap with 4 ms guards, and the other a 96 ms gap with 4 ms guards. All estimates use two 40 ms flanks. There were 1,277 pairs. No held sample from any slot entered a fit in this comparison.

For the wider gap, we kept the fitted parameters **identical** while scoring the central 24 ms, 48 ms and finally the full 96 ms. Only these three rows have identical target centers. The table shows pooled AP in percent over the same 69-pitch search.

| Central target scored | Guard from scored samples to fit | Signed | Complex | Magnitude | Phase-blind |
|---|---:|---:|---:|---:|---:|
| Original 24 ms | 4 ms | 22.69 | 20.81 | 14.20 | 11.16 |
| 24 ms of 96 ms | 40 ms | 14.79 | 12.09 | 10.32 | 9.55 |
| 48 ms of 96 ms | 28 ms | 18.29 | 14.72 | 13.35 | 11.98 |
| 96 ms of 96 ms | 4 ms | 19.80 | 18.11 | 19.62 | 17.11 |

Signed error again beat the same-waveform magnitude score on every work in the short-gap replication, by +8.21 AP points on average (+5.56 to +10.91). With all 96 ms scored, the work-mean difference was −1.38 (−4.54 to +1.15). The work-mean difference from the independent magnitude fit was +0.63 (−2.65 to +3.48). Pooled AP and work means weight recordings differently.

The forced comparison here requires the pitch to cover the full 184 ms support, even for the short test. On the wide slots, 2,175 stable pitches supplied 4,313 semitone and 3,582 octave comparisons. Over 96 ms, signed scoring won 82.68% of semitone and 66.00% of octave choices. Magnitude on the same estimates won 91.61% and 77.86%. **The advantage is specific to short-range pitch ranking.** As the judged interval widens, frequency resolution improves and local phase predictions become less reliable. The results leave both mechanisms in play.

### Reproducing the follow-up

With the first study's local artifacts and the same environment, each of these stages writes a fresh receipt. The onset grader verifies the original detector selections. The grid calculation also checks that the original forecasts can be reproduced before changing the partials.

```sh
python -m pytest -q tests/test_phase_fit*.py
phase_onset() {
    python -m scripts.phase_fit_onset "$@" \
        --grid-seal "$(phase_receipt runs/phase-fit/grid)" \
        --raw-seal "$(phase_receipt runs/phase-fit/raw)" \
        --first-grade "$(phase_receipt outputs/phase-fit/grade)"
}
phase_onset measure
phase_onset train --seal "$(phase_receipt runs/phase-fit/onset/features)"
phase_onset write --seal "$(phase_receipt runs/phase-fit/onset/folds)"
phase_onset grade --seal "$(phase_receipt outputs/phase-fit/onset)"
python -m scripts.phase_fit_horizon
python -m scripts.phase_fit_horizon --grade "$(phase_receipt outputs/phase-fit/horizon)"
```

| Follow-up | SHA-256 of seal.json |
|---|---|
| Before and after onset | `e626c2aea3ff801c98c5ee444ebc4f78d5dac7266d175716ecd59b8eb4c2a963` |
| Omitted-work fits | `59254b5be4268f4554bd6bfb674a00e8a0e8239d56f6777b589d91362245f339` |
| Written predictions | `6aad4e463c9db8d2998862d678feaaf425f305f72ec90dabe5fe1a8eabf9a69f` |
| Onset grade | `0219511562267fdb94b8689e8062628b86fcfdf125eb46ed251ebd2c2efd9ce8` |
| First-half nested windows | `cfe1f5ece7701b9c3b58bb1b575837f28d59540e30bcd879d323139b35ac2b5b` |
| Nested-window grade | `b372f5cbe03c543ec5e68813823ca97723a12ec29518aa3aa8fd4ae0125fcad4` |

Five CPU workers took about 94 seconds to measure onset evidence and 32 seconds to fit, write and grade 114 additional editions. The interval study took 133 seconds to predict and 3 seconds to grade. Rechecking all twelve receipts covered 1,207 outputs, 59 declared source dependencies and 266 MusicXML and MIDI pairs across both studies. The two local phase-fit trees together used about 194 MiB.
