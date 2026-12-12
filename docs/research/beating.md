# Hearing two players on one pitch

**Development study on ten mono URMP mixes.** Adding waveform measurements to the existing acoustic summaries raised pooled average precision for same-pitch unisons from **8.90% to 31.69%**. When the question was whether a detected attack still needed another player, average precision rose from **7.90% to 26.63%**. Every work containing a unison improved on both ranking tasks.

The useful output is evidence for a desk allocator. Adding every second note selected by the acoustic model would make many mistakes. At thresholds selected on other works it proposed 180 extra players, of which 62 were needed. The experiment establishes neither the identity of that second player nor an improvement in written score accuracy.

## Measure a mixture

```python
import numpy as np
from experiments.beating import NAMES, measure

# One row per proposed attack, in seconds and concert MIDI pitch.
notes = np.array([[0.08, 0.63, 60], [0.09, 0.55, 72], [0.72, 1.04, 64]])
x = measure("mix.wav", notes)
secondary = x[:, NAMES.index("residual_fraction")]
```

Pass all proposals from one recording before filtering them by confidence or by desk vacancy. A candidate an octave higher can account for energy in the even partials of the lower pitch. Removing it changes the evidence.

[The reader](../../experiments/beating/) returns 32 finite float32 measurements per row, in input order. It reads audio in tiles and downmixes to mono, using the strongest channel if the mix nearly cancels. It analyzes up to 640 ms after each onset with a minimum 46 ms window. Extremely short notes can therefore include sound after the release. Silence and pitches whose fundamentals exceed the 4.9 kHz analysis band get zero rows. No roster, learned weights, reference or recording identifier is required.

### Three acoustic tests

1. **Do the harmonics move together?** Extract complex baseband signals for up to 14 partials at 500 samples per second. Correct the phase rotation remaining between the carrier and its nearest Fourier bin. Estimate a shared fundamental-frequency trajectory from the phase increments, reducing the weight of partials near a phase slip. Remove that motion before testing phase stability. Neighboring partials of a single oscillator should still agree after accounting for their harmonic numbers.
2. **Do the levels pulse at related rates?** For two steady fundamentals separated by Δ Hz, the amplitude of harmonic *h* can beat at *h*Δ Hz. Subtract the common envelope, look for modulation at those related rates and compare with a single tremolo rate across harmonics.
3. **Is there a second harmonic series?** Search ±54 cents in 2-cent steps. Fit the strongest series and subtract its predicted Fourier leakage using the analysis window. Evaluate a second series 6–54 cents away, allowing for the overlap between the two sinusoids. Repeat on the pitch-corrected signal and in three shorter windows. After compensating shared loudness changes, select a second frequency on odd harmonics and measure its support on even ones, then reverse roles. The result can remain ambiguous when a pitch has very few audible partials.

For a controlled 330 Hz tone with 35-cent vibrato the second-line gain dropped from 0.110 to 0.002 after compensating pitch motion. With two steady sources 18 cents apart, the corrected gain was 0.278 and the estimated separation was 18 cents. The [waveform tests](../../tests/test_beating.py) also cover octave interference, stereo cancellation, tile edges, silence and invalid inputs.

## Development only

Use the ten [development mixtures](../../scripts/chamber_data.py) listed in the local `runs/chamber/dev.json` and their cached [Listening](../../experiments/chamber/listening.py) proposals. The acoustic reader saw the mixture and proposed attacks. The [grader](../../scripts/beating_grade.py) used performance annotations to construct two distinct targets.

- **Unison.** Group equal-pitch attacks in time order. Every member must overlap, start within 75 ms of the earliest entry and belong to a different desk. A repeated attack on the same desk starts a new group. Match groups and observations one-to-one, maximizing matches and then minimizing mean absolute onset error. Require a candidate within 75 ms of every member. A three-player group counts once. Of 237 annotated unison groups, 232 had a matched candidate. There were 5,074 matches to any group among 5,436 candidates. Keep unmatched candidates as negatives.
- **Missing player.** First match individual attacks one-to-one at the same pitch within 75 ms. Match residual attacks once to already matched candidates, requiring distinct desks, overlapping references and all three onsets within 75 ms. A pair already covered by two observations needs no addition. This yielded 190 candidates.

Hold out a whole work at a time across nine works, keeping both arrangements of *Nocturne* together. Give each training work equal total weight in a standardized logistic regression with L2 coefficient 25. For the operating threshold, hold out each remaining work in turn inside that training set. Maximize F1 on those inner predictions. The outer labels enter neither fit nor threshold. All ten mixes informed exploratory feature design. These grouped results are development evidence. No other URMP audio or labels were used.

### Which evidence mattered?

The local control uses columns 1–7, 12–16 and 24–27 of `d["local"]`, counting from zero. For the calibrated rows below, independently subtract each column's median within the recording and divide by its standard deviation with a floor of 0.000002. This uses all proposals without labels. The shuffle moves entire waveform rows between candidates in the same recording and quartile bins of pitch and log duration, keeping the local features in place. Seed 921 controls the permutation.

| Inputs | Unison AP | Unison F1 | Missing AP | Missing F1 |
| --- | ---: | ---: | ---: | ---: |
| Pitch and log length | 4.33 | 10.43 | 3.88 | 8.26 |
| Local, uncalibrated | 5.17 | 11.75 | 4.67 | 10.65 |
| Waveform, uncalibrated | 23.30 | 24.76 | 21.53 | 26.99 |
| Both, uncalibrated | 26.32 | 31.83 | 23.18 | 29.93 |
| Local | 8.90 | 16.88 | 7.90 | 16.08 |
| Waveform | 27.32 | 33.85 | 24.02 | 31.88 |
| Local plus motion, envelope and harmonic shape | 28.63 | 30.81 | 24.68 | 30.46 |
| Local plus line fits | 27.24 | 35.00 | 23.43 | 33.12 |
| Local plus shuffled waveform | 9.17 | 16.00 | 7.93 | 13.39 |
| Both | **31.69** | 34.01 | **26.63** | 33.51 |

All entries are pooled percentages. AP is average precision over the ranked candidates. With both inputs the model identified 75 of the 232 available unisons in 209 calls. The line-only addition made 288 calls with 91 correct, giving slightly higher unison F1. Both waveform subsets use common pitch compensation.

| Work | Unisons / candidates | Local AP | Combined AP | Correct / called |
| --- | ---: | ---: | ---: | ---: |
| Arioso | 72 / 1,026 | 18.7 | 50.8 | 35 / 73 |
| Dance | 4 / 477 | 1.1 | 28.5 | 1 / 1 |
| Entertainer | 12 / 459 | 23.6 | 61.1 | 11 / 34 |
| Hark | 11 / 203 | 35.5 | 76.5 | 6 / 9 |
| Jerusalem | 15 / 737 | 7.0 | 13.5 | 4 / 42 |
| Jupiter | 0 / 145 | — | — | 0 / 6 |
| King | 72 / 791 | 15.1 | 23.7 | 5 / 15 |
| Nocturne | 30 / 639 | 7.3 | 51.7 | 12 / 26 |
| Slavonic | 16 / 959 | 9.5 | 15.0 | 1 / 3 |

Across eight works with positives, mean unison AP rose from 14.74% to 40.08%. Resampling paired AP changes by work 20,000 times with seed 6251 gave a descriptive 95% interval of +14.70 to +35.57 percentage points. The folds share training data. *Jupiter* contributes false alarms to the pooled results. *King* and *Arioso* account for 144 of 232 positive candidates, yet their recalls differ sharply.

## What fools it?

The [synthetic controls](../../scripts/beating_controls.py) use a separate waveform-only classifier fitted on all ten development recordings. Its threshold of 0.1785 maximized F1 on the uncalibrated waveform model's development predictions. All controls use original harmonic signals and 64 matched pairs per condition. Match the mixture RMS and keep the first player's pitch, onset, duration, nuisance effect and background fixed. Add an independent player 4–36 cents away, up to 35 ms later. No synthetic examples entered the fit.

| Condition | False alarms / 64 singles | Detections / 64 doubles | Double ranked higher / 64 |
| --- | ---: | ---: | ---: |
| Clean | 0 | 55 | 64 |
| Same timbre | 0 | 62 | 64 |
| 18–42 cent vibrato | 0 | 27 | 64 |
| Tremolo | 0 | 47 | 64 |
| Colored noise | 0 | 55 | 64 |
| Simulated room | 3 | 57 | 63 |
| Chorus | 58 | 63 | 29 |
| Band-limited saturating loudspeaker | 0 | 57 | 64 |
| Upper octave supplied | 0 | 53 | 64 |
| Same audio, upper octave omitted | 36 | 61 | 57 |
| Lower octave supplied | 0 | 43 | 64 |
| Same audio, lower octave omitted | 4 | 53 | 64 |
| Three additional pitches supplied | 0 | 33 | 64 |

A delayed copy with a moving delay produced credible competing pitch trajectories. Two phase-identical copies at matched level were indistinguishable from one, with score differences below a millionth in all 64 duplicate controls. In clean pairs, the detector found 9 of 15 doubles separated by under 10 cents and 46 of 49 separated by at least 10 cents.

In a [second check on real mixes](../../scripts/beating_sensitivity.py), change only the held-out waveform measurements. Retain the original label assignments, local features, fitted coefficients and thresholds. To hide overlaps, partition notes into non-overlapping lists before measurement. Shifting every candidate moves onset and release together and clips the onset at recording boundaries.

| Measurement | Waveform unison AP | Combined unison AP | Combined missing AP |
| --- | ---: | ---: | ---: |
| Original | 27.32 | 31.69 | 26.63 |
| 25 ms earlier | 26.25 | 30.47 | 25.85 |
| 25 ms later | 26.55 | 30.68 | 25.85 |
| All lengths set to 200 ms | 17.83 | 26.53 | 21.40 |
| Hide competing pitches | 18.92 | 27.48 | 21.74 |

## Reproduce

Use the original development caches and fresh destinations. Keep each printed seal and substitute it below. The local sealed runs used the indicated values. Paths, source revisions and timings are part of the seals.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_beating*.py
python -m scripts.beating_observe runs/beating/r3
OBS=836d819aee44c14099ae6445d4bb2cd853feb2e05d4237065a3fb6f1d87b9b69
python -m scripts.beating_grade runs/beating/r3 "$OBS" outputs/beating/calibrate
FIT=a83246e6ac945d74e79028ec9090532613d79f36a28d4bfd5bd26b1891e06255
python -m scripts.beating_controls outputs/beating/calibrate "$FIT" outputs/beating/controls
python -m scripts.beating_sensitivity runs/beating/r3 "$OBS" outputs/beating/calibrate "$FIT" outputs/beating/sensitivity
```

The first 23-column exploratory feature seal was `010c06967db9860bd748655f3a0bc70733c66230f94be77f98a6dabdfe7ac7aa`. Those columns are unchanged across the ten mixes in the 32-column reader. The final feature, calibration and control stages used bases `633cbdf`, `5377543` and `7f53503` respectively plus the study files, all recorded by hash. Synthetic seal `ca357a0c6d79e31bf6572a5279e9bb82a0d57705294af5615182ad7ba9a8124d`. Sensitivity seal `2d68f1eae7edd527ad3d783b3595fba3d2f2c8c602dd57eb4c733cac554bdf62`.

Five CPU workers took 5.85 s for feature extraction including reading proposal caches, 4.86 s for calibration, 7.07 s for synthetic controls and 31.29 s for the sensitivity check. Peak worker RSS was under 127 MiB. No GPU work or new note detection was needed. Agent cost was unavailable.

A second run on four CPU workers reproduced all 17 data files byte for byte, covering all ten feature matrices, predictions, coefficients, scores and synthetic features. The SHA-256 digests of the calibration, synthetic and sensitivity `scores.json` files are `8d58c2238334fa1a2bcb2c987d57bc05569c18560e39da593eb63e44a8a10dc9`, `37c0d1fa622897ad0c89756f4142b4c90d1cbcd9e81b93411e79eafb02251b0b` and `2be1a3cc4cf19ad502dba46e4f5ff43e292b1f9ac94598769a9ae5e787cd52f8`.
