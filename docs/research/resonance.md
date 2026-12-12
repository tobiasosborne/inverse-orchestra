# Which instrument owns a peak?

**The measured orchestra improved section onset F1 from 49.61% to 51.00%
on the historical Beethoven panel.** A matched classifier using detector
context alone reached 50.43%. The additional correct attacks did not improve
the written edition. Absolute written section F1 went from 9.94% to 9.91%.
Keep the existing score decoder and test the waveform evidence with a better
clock and a separate model of doublings.

[Protocol](../../benchmarks/resonance.md) · [Frozen choices](../../benchmarks/resonance-decision.md)
· [Follow-up checks](../../benchmarks/resonance-transfer.md) · [Instrument bank](library.md)
· [Written grading](beethoven-written.md)

## Listen to several pitches together

Suppose a cello plays A2 while a horn plays A3. The second partial of the
cello coincides with the first of the horn. Attributing the entire peak to
either player would bias the comparison. The [analyzer](../../experiments/resonance/observe.py)
fits the concurrent pitches together, subtracts the other pitches and adds
back the candidate being tested. It then asks which instrument spectra can
explain the remaining peaks, and how much a second spectrum could add.

The mixture is resampled to 16 kHz. Every 20 ms, a 128 ms Hann window feeds
a 4,096-point Fourier transform. Sparse Gaussian kernels collect up to 20
harmonics below 7.4 kHz. A seven-step nonnegative fit uses magnitudes raised
to the power .62 and one gain per active pitch. Its dictionary averages
plausible instruments with a weak harmonic prior. This is a local approximation
to separating pitches. Unison instruments share the same fitted gain.

The features compare attack and sustain at three dynamics. They include
the contribution of a second timbre after fitting a first, peak width,
movement of spectral centroids, left–right energy balance, complex stereo
coherence and changes in phase across frames. Pooling starts before the
attack and ends within the first 515 ms. Two players on one pitch can have
different section scores. The decoder still emits at most two sections per
pitched proposal and cannot distinguish two desks in one section.

## Reuse the evidence

```python
import numpy as np
from experiments.resonance import Calibration, describe, predict

notes = np.array([[0.10, 0.90, 45], [0.20, 1.10, 57]])
e = describe("local/orchestra.wav", notes, calibration=Calibration())
scores = predict(e)
```

The public interface needs a mono or stereo waveform, candidate rows and
the locally fitted bank and readout. Columns are start seconds, end seconds
and concert MIDI pitch rounded to the nearest semitone. Start times must lie
inside the recording. End times can include an overhanging release. Order
and repeated pitches are preserved. Spectral processing uses 12-second tiles,
with margins for context. The returned arrays occupy about 1,224 bytes per
row. No work name, score or detector probabilities enter this example.

| Array | Shape | Meaning |
| --- | --- | --- |
| `e.notes` | N × 3 | Timings and rounded pitch |
| `e.body` | N × 108 | 28 summaries, then four 20-partial vectors for raw, isolated, attack and onset contrast |
| `e.section` | N × 12 × 16 | Per-section similarities at pp, mf and ff during attack, sustain and raw sustain, then the best sustain, four contrasts and two pair scores |
| `scores` | N × 12 | Independent probabilities conditional on an attack, in [PARTS](../../orchestra/parts.py) order through double bass |

Pass `calibration=Calibration()` for the neutral model used in the primary
comparison. Omitting that argument estimates a recording profile.
`describe` uses `runs/library/bank.npz` and `predict` defaults to
`runs/resonance/models/wave.npz`. To combine with detector evidence use
`predict(e, "runs/resonance/models/fusion.npz", detector=d)` where
`d = Detector(real, section, timbre)` from `experiments.resonance`.
The detector supplies attack strengths of length N, section probabilities
with at least 12 columns, and N × 12 raw instrument probabilities in
[readout order](../../experiments/resonance/readout.py). Keep the original
trombone and timpani scores in the combined models. There are no positive
trombone examples in training and no measured timpani voice.

## What reached the recording and the page

The [Beethoven Symphony Excerpt Dataset](https://zenodo.org/records/20344500)
by Berendes, Saha, Maman, Arifi-Müller and Müller is prior development
material. Train on 40 recordings of passages 01–10. To train the second
classifier, hold out all four takes of two passages at a time from the first
fit. This supplies detector scores from a model that has not seen the
corresponding passage. Only training annotations enter either fit. All seven
readouts share architecture, optimizer, four seeds and 16 epochs. Features
absent from a control occupy zero-filled slots.

On eight development recordings of 11–12, the original decoder reached
33.30% section onset F1, the matched detector control 33.90% and the neutral
combination 34.96%. We chose that combination before evaluating the 32
historical recordings. A guard declines a proposed leading-section change
unless its lead over the runner-up grows by at least .10. A separate
threshold controls whether to add a second section.

**Historical panel.** F1 matches section, pitch and onset within 100 ms
one-to-one. The same candidate times, detector attack scores, acceptance
threshold .36, doubling threshold .44 and suppression rules apply throughout.
The pitch and waveform rows replace only the first 12 section scores.
Top-1 accepts any correct section on 7,615 matched proposals. Sustained
restricts this to the 2,578 proposed holds of at least 350 ms. Both scores
two correct sections among the leading two choices on 1,446 multi-section
targets, before applying the secondary threshold. All entries are percentages.

| Section evidence | Precision | Recall | F1 | Top-1 | Sustained | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 61.26 | 41.68 | 49.61 | 71.16 | 74.20 | 33.47 |
| Pitch and duration | 50.37 | 32.72 | 39.67 | 56.74 | 53.18 | 25.31 |
| Pitch, duration and waveform | 55.44 | 39.76 | 46.31 | 65.70 | 67.18 | 27.04 |
| Detector context | 59.61 | 43.70 | 50.43 | 72.03 | 73.55 | 34.99 |
| Context and ten raw harmonics | 58.70 | 43.55 | 50.00 | 71.48 | 73.47 | 35.55 |
| Context and body | 59.84 | 43.86 | 50.62 | 72.61 | 74.75 | 34.09 |
| Context and template matches | 59.78 | 44.06 | 50.73 | 72.57 | 74.59 | 35.13 |
| Context, body and templates | 59.81 | 44.45 | 51.00 | 73.12 | 75.37 | 33.13 |
| Same with guard | 59.80 | 43.49 | 50.36 | 71.82 | 74.63 | 33.13 |

Neutral fusion recovered 5,450 of 12,260 reference attacks from 9,112
predictions. The original recovered 5,110 from 8,342. Pitch-only F1 slipped
from 66.19% to 65.99%. Among 1,185 changes of leading section, 510 corrected
an error and 361 lost a correct label. The guard made 298 changes with 135
wins and 85 losses. It reduced the risk per change but discarded useful ones.
At a .20 doubling threshold the original and fusion scored 50.63% and 50.62%.
At .36 they scored 50.09% and 51.30%. The advantage depends on which
doublings are accepted.

| Passage | Original F1 | Context F1 | Fusion F1 | Original written | Fusion written |
| --- | ---: | ---: | ---: | ---: | ---: |
| 13 | 73.44 | 72.78 | 73.37 | 14.69 | 14.18 |
| 14 | 30.73 | 31.29 | 31.35 | 0 | 0 |
| 15 | 65.61 | 61.72 | 65.86 | 29.15 | 28.83 |
| 16 | 42.90 | 44.98 | 44.96 | 6.33 | 6.55 |
| 17 | 47.48 | 48.46 | 48.07 | 22.24 | 22.24 |
| 18 | 63.48 | 62.97 | 64.05 | 1.03 | 1.22 |
| 19 | 42.09 | 47.07 | 48.00 | 0.70 | 0.67 |
| 20 | 44.60 | 42.41 | 43.35 | 0 | 0 |

Six passages improved over the original. The 95% paired bootstrap interval
for the pooled acoustic F1 change was +0.33 to +2.88 percentage points
against the original and +0.03 to +1.43 against detector context. Against
the body-only and template-only additions both intervals included zero.
Resampling groups all four takes. Eight exposed passages warrant caution.

In the [written follow-up](../../scripts/resonance_written.py), we engraved
the three saved choices without changing the existing rhythm reader.
All 96 MusicXML and MIDI pairs matched their source event ledgers after
re-reading. The strict metric keeps the absolute bar, meter, position,
duration, section and pitch. Fusion recovered 1,058 of 12,248 from 9,102
written events, up from 1,023 of 8,332. The extra predictions reduced F1 to
9.91% from 9.94%. Detector context alone reached 9.98%. Ignoring absolute
bar, fusion increased F1 from 15.19% to 15.54%. Desk F1 rose from 4.04% to
4.07%. Passage 19 had the largest acoustic gain and still had less than 1%
of exact written events by F1.

## Does calibrating the recording help?

The first third, capped at eight seconds, estimates a tuning offset, peak
spread, broad spectral colour and stereo balance. The mismatch uses the
same computation on an unrelated training performance. The second-half
test excludes the initial interval. The [paired follow-up](../../scripts/resonance_transfer.py)
repeated the measurement on the same performances without the dataset's
440 Hz correction. It kept the corrected detector observations, so this
combination has access to two versions of the same recording. Their durations
agreed exactly. Estimated tuning offsets ranged from −39.5 to +35.8 cents.

| Calibration | 440 Hz F1 | Later half | Original tuning F1 | Later half |
| --- | ---: | ---: | ---: | ---: |
| Neutral | 51.00 | 54.27 | 50.95 | 54.92 |
| Correct recording | 51.13 | 54.58 | 51.22 | 54.76 |
| Mismatched | 51.11 | 54.33 | 51.19 | 54.63 |
| Tuning only | — | — | 51.09 | 54.63 |
| All except tuning | — | — | 51.02 | 54.97 |

The proper fit beat both controls in the later half at 440 Hz and trailed
neutral on the original-tuning audio. On the latter condition waveform-only
top-1 was 66.53% with the correct fit, 65.90% neutral and 65.27% mismatched.
With detector context, mismatch edged out the correct fit on top-1.
There is too little consistent evidence to prefer recording-specific
calibration in the combined model.

## Reproduce

Follow the [orchestral setup](../getting-started.md#prepare-the-orchestral-models)
and run [the library fit](library.md#listen-and-replay). Use the same
80 real BSED caches and local section weights. All new scripts run on CPU.
Use BSED under its noncommercial terms. Recordings, labels, models and
generated scores stay local.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.resonance_oof
python -m scripts.resonance_data
python -m scripts.resonance_fit
set -o pipefail
python -m scripts.resonance_predict dev | tee runs/resonance/dev.log
python -m scripts.resonance_grade runs/resonance/dev "$(awk '/^seal /{print $2}' runs/resonance/dev.log)"
python -m scripts.resonance_predict test | tee runs/resonance/test.log
SEAL=$(awk '/^seal /{print $2}' runs/resonance/test.log)
python -m scripts.resonance_grade runs/resonance/test "$SEAL"
python -m scripts.resonance_written runs/resonance/test "$SEAL"
python -m scripts.resonance_transfer runs/resonance/test "$SEAL" | tee runs/resonance/transfer.log
python -m scripts.resonance_grade runs/resonance/transfer "$(awk '/^seal /{print $2}' runs/resonance/transfer.log)"
```

Retain each printed seal independently. Predictors reserve fresh run
directories and hash their declared inputs and outputs. The historical
seal at `932ba2e` was
`afa5badaf252120671c63750bac02768c6b12bc52add91e88142c222fe77033d`.
Adding the follow-up scripts changes the input manifest. The combined
readout SHA-256 was
`4a1062d41f16e2d82669e50eb135454f23765423c62b606b48160d2e2ff9c79b`.
Per-take reports are in `outputs/resonance/` and the written report in
`runs/resonance/written/grade.json`.

A separate run of that revision, with only training annotation files and
no development or historical grading references, rebuilt all seven model
files byte for byte and reproduced the complete historical prediction seal.
It took 139 seconds with four workers, starting from the same bank, original
acoustic caches and section weights. In the first run, training the
out-of-passage detector priors took 54 s, computing observations 11 s,
fitting seven readouts 44 s, the historical predictions 11 s and grading
22 s. The historical prediction run used six CPU workers and peaked at
197 MiB per process. No GPU was used for these stages.
