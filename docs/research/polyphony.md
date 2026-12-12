# Listening for repeated notes and doubling

**Keep the original joint detector.** The new detector raised section onset
F1 from 36.79% to 40.14% on the eight development recordings, then fell
from 54.14% to 52.54% on the 32 historical recordings. Both development
passages improved. All eight historical passages regressed. Calibrating the
timing improved the release metric, and training with downmixes helped when
both channel views were unavailable. Neither result establishes a better
written score.

## First results

[Study protocol](#scope-and-predeclared-comparison) · [Grouping](#how-a-proposed-attack-is-built)
· [Public API](#public-api) · [Reproduction](#reproduce)

The original joint detector found 6,490 correct attacks in 11,714 predictions
against 12,260 annotated notes. The new detector found 5,953 in 10,401
predictions. Precision rose from 55.40% to 57.23% while recall fell from
52.94% to 48.56%. The paired 95% bootstrap interval for the difference
in section F1 was −2.57 to −0.46 percentage points. The new model made
1,313 fewer predictions, losing 537 correct matches.

The table reports pooled F1 in percent on the historical passages. Section
requires concert pitch, onset within 100 ms and section. Fine narrows this
to 50 ms. Release additionally checks the end at the original 100 ms onset
tolerance. Pitch ignores the section. Pairs tests simultaneous *different*
sections on one pitch. Copies tests two staves of *one* section. Rapid
tests successive same-pitch, same-section attacks.

| Reading | Section | Fine | Release | Pitch | Pairs | Copies | Rapid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original joint | 54.14 | 49.16 | 27.79 | 67.32 | 15.23 | 0.00 | 3.36 |
| Original with desks | 54.07 | 49.12 | 27.68 | 67.09 | 15.23 | 13.77 | 3.36 |
| Original with looser thresholds | 53.27 | 48.33 | 26.89 | 65.47 | 14.61 | 13.60 | 4.16 |
| Tree control | 53.49 | 49.66 | 30.20 | 66.42 | 13.41 | 6.88 | 3.08 |
| Trees with waveform features | 54.06 | 50.20 | 30.70 | 66.47 | 13.56 | 5.71 | 3.23 |
| Detector graph | 52.00 | 48.54 | 29.51 | 64.07 | 12.61 | 1.83 | 4.23 |
| Waveform graph | 52.79 | 49.14 | 30.00 | 64.93 | 12.64 | 3.88 | 3.85 |
| New detector without timing adjustment | 52.55 | 48.07 | 26.65 | 64.24 | 12.60 | 2.99 | 3.11 |
| Without same-section copies | 52.67 | 49.15 | 29.91 | 64.48 | 12.57 | 0.00 | 4.10 |
| Lower copy threshold | 52.20 | 48.69 | 29.58 | 63.89 | 12.57 | 8.41 | 4.10 |
| Suppress every close neighbor | 52.54 | 49.03 | 29.81 | 64.32 | 12.57 | 2.99 | 4.10 |
| **New detector, fixed settings** | **52.54** | **49.03** | **29.81** | **64.32** | **12.57** | **2.99** | **4.10** |

The best tree variant came close to joint at 100 ms and had a better
release score. The fixed graph combination beat its detector-only control
by 0.54 points, with paired interval +0.13 to +1.24. Across both classifier
families, adding waveform evidence helped relative to the matched
classification control. Changing the classifier family mattered more.

| Passage | Original joint | New detector | Waveform graph | Without copies |
| --- | ---: | ---: | ---: | ---: |
| 13 | 74.21 | 72.14 | 71.81 | 72.12 |
| 14 | 34.69 | 34.25 | 34.27 | 34.27 |
| 15 | 68.13 | 66.77 | 69.37 | 67.87 |
| 16 | 49.52 | 46.50 | 46.77 | 46.55 |
| 17 | 54.46 | 52.02 | 51.83 | 52.05 |
| 18 | 61.84 | 61.56 | 62.11 | 61.93 |
| 19 | 50.44 | 48.02 | 48.63 | 47.85 |
| 20 | 49.89 | 45.54 | 45.59 | 46.68 |

### Where the model lost players

The new detector recovered only 8 of 449 same-section doubles with 87
predicted duplicates. At a .20 threshold that rose to 33 correct from 336
predictions. The original desks variant found 44 from 190. Across distinct
sections the new model recovered 360 of 2,138 simultaneous pairs, down from
512. The gap cannot be closed simply by lowering the copy threshold.

Rapid-pair F1 improved mainly because the model proposed fewer false pairs.
It recovered 33 of 1,349 from 260 predictions, versus 32 from 553 for
joint. Requiring unconditional suppression within 67 ms changed one rapid
pair prediction and added no correct matches. Preserving close observations
solves a grouping problem, but very few genuine repetitions survive to the
final score threshold.

### Mono and timing controls

| Training | Channel condition at inference | Development | Historical |
| --- | --- | ---: | ---: |
| Original joint | Native | 36.79 | 54.14 |
| Original joint | Mono | 35.23 | 51.91 |
| Graph with native views only | Automatic | 40.35 | 51.84 |
| Graph with native views only | Mono | 38.04 | 41.80 |
| Graph with downmix training | Automatic | 40.14 | 52.54 |
| Graph with downmix training | Mono | 40.15 | 51.86 |

In forced mono, training with downmixes helped on every historical passage.
It brought the new detector close to the original mono performance.
The comparison uses the cached mixture and pitch-shifted observations,
with both channel observations removed and waveform analysis on their mono
mix. It cannot establish transfer to a different mono recording.

The timing correction moved 50 ms F1 from 48.07% to 49.03%, release F1
from 26.65% to 29.81% and 100 ms F1 from 52.55% to 52.54%. To test the
hold estimator separately on new material, keep the old attack inventory
and transfer only duration ratios, as shown below.

## Scope and predeclared comparison

The question is whether several observations of an orchestra can recover more
individual attacks while keeping rapid repetitions distinct from unisons.
Use the [Beethoven Symphony Excerpt Dataset](https://zenodo.org/records/20344500)
by Berendes, Saha, Maman, Arifi-Müller and Müller under its noncommercial
terms. All recordings, annotations, fitted models, predictions and generated
outputs stay local. The historical Beethoven panel has already influenced the
project. This entire study is **development**, including its final comparison.

- Use the existing five acoustic views of the 440 Hz recordings. Group all
  four takes of each passage. Train on 01–10, choose settings using grouped
  training predictions and development passages 11–12, then seal all variants
  before reading alignment labels from 13–20.
- Compare the original `joint` operating point (.25) to `v2`. Preserve the
  original same-section duplication option as `desks`, with .30 required for
  the second copy. Also test a looser original threshold .20 with duplication.
  All arms retain the original fallback for additional pitched families.
  Exclude unpitched percussion.
- The new detector combines the detector-only and waveform-informed graph
  classifiers with weights .65 and .35. Accept section scores at .24 and require
  .40 joint support to emit a second chair in the same section. Compare no
  copies and a .20 threshold separately. Keep the first detector's trombone
  evidence because no trombone labels occur among the training examples.
- Compare automatic channel selection, mono deployment with and without
  mono training, the individual classifiers, tree controls, removal of timing
  calibration and unconditional suppression of very close attacks.
- Primary metric is pooled one-to-one section, concert pitch and onset F1 at
  100 ms. Resample eight groups of four performances for 20,000 paired
  bootstrap draws. Report 95% percentile intervals. They describe a small,
  reused panel. Report pitch F1, 50 ms section F1 and a release test which
  also requires an end within 50 ms or 20% of reference duration, whichever
  is larger.
- A same-section double means two distinct staves at exactly one pitch and
  annotated onset. Cross-section doublings are unordered pairs at one pitch
  and onset. Match both types one-to-one within 100 ms. For rapid repeats,
  collapse simultaneous copies, then take consecutive onsets on the same
  pitch and section 24–160 ms apart. Both onsets of a predicted pair must be
  within 50 ms of their reference counterparts. Match pairs one-to-one.
  The two performances of a duplicated line can be acoustically inseparable.
  Chair labels indicate multiplicity, without establishing the identities
  of individual players.

## How a proposed attack is built

The five [views](../../experiments/sections/views.py) are the mixture, its
two channels and two playback rates corresponding to shifts of ±2 semitones.
They already share one concert pitch and time axis. Each view retains detections
at low confidence. A strong attack anchors a group. For every other view the
[matcher](../../experiments/polyphony/pool.py) accepts at most one observation
within 55 ms. Only selected observations are consumed. A second strike in the
anchor's own view can start another group.

A synthetic case exposed a problem with the first draft. Given strikes at
0.500 and 0.540 s in one view, the first could claim another view's 0.548 s
observation. The revised matcher checks for a closer available anchor in the
original view. It reserves the observation if the competing match improves
the strength-adjusted distance by more than 6 ms. With this fix the automatic
development score fell from 40.65% to 40.14%. We retained the correction and
refitted every affected learner before evaluating the historical passages.

The [training matcher](../../experiments/polyphony/match.py) has a separate
job. For each pitch, assign distinct reference onsets to distinct proposals.
It minimizes a squared onset cost plus a penalty for weak proposals and permits
unmatched references. Two events 160 ms apart can both be eligible for a
proposal midway between them. They cannot both train that proposal. Only
exactly coincident annotations can vote together. A repeated row from the
same staff cannot teach a second chair.

The [graph classifier](../../experiments/polyphony/graph.py) shares a
section decision rule across all valid pitches. It exchanges tentative
activity with up to 16 neighbors through five weighted connections. These
describe a preceding line, a following line, a chord, a repeated pitch and
a timbrally similar neighbor. A separate output estimates the chance of a
second chair given a positive section label. The joint probability is the
product of the two scores.

One four-seed ensemble uses detector features. Another sees the same features
plus the [partial analysis](resonance.md), stereo and phase cues and local
changes in harmonic magnitudes measured with 32 ms windows. The separate
[timing regressions](../../experiments/polyphony/timing.py) estimate onset
bias and a log duration correction for each proposed section. An attack can
move by up to 45 ms. The two corrections on a repeated pitch cannot consume
more than 80% of the original gap. The predicted hold averages the original
hold and the corrected estimate. All timed variants share these regressions,
including the detector-only classification control.

A final [selection pass](../../experiments/polyphony/select.py) resolves
duplicates per section and pitch. Within 67 ms, a second strike requires
at least 24 ms between starts and between releases, no more than 22 ms
overlap and a common view supporting two distinct attacks. Different
instruments may share the same pitch. Each can emit at most two chairs.
The instrument slots follow [the existing twelve labels](../../orchestra/parts.py).

### Training without seeing the passage

The initial section model is refit on eight passages to supply features for
the remaining two, rotating through all ten training passages. A second,
[nested calculation](../../scripts/polyphony_nested.py) checks thresholds.
For each held pair of passages, it fits graph classifiers on the other
eight. The graph training observations themselves come from first-level
models fitted on six passages. The outer pair never contributes to either
fit. This diagnostic uses two seeds per graph and the original attack times.

The revised five-view grouping yielded 15,576 training proposals. Strict
assignment identified 569 same-section doubles. The earlier nearest-proposal
rule called 684 doubles on the same rows. The difference includes both
the onset constraint and exclusion of repeated labels from the same staff.
On the final nested training pass with unadjusted timing, the .35 waveform
weight and .24 threshold gave 55.06% section F1 without same-section copies,
54.95% at .40 and 54.70% at .20.

Pooled development F1 favored additional copies. The grouped training
check was less favorable. The .40 threshold is a compromise for testing a
second chair. We also tried adding detector-missed notes an octave or two
from an existing attack. An exploratory classifier found only two correct
section assignments among thirteen additions at a .25 threshold on development
audio. That proposal source is absent from the packaged detector.

## Public API

```python
from pathlib import Path
from experiments.polyphony import detect, events, load, propose
from experiments.provenance import file_sha256
from experiments.sections.views import VIEWS, Views

wav = Path("local/orchestra.wav")
cache = Views()
key = file_sha256(wav)
blocks = [cache.load(view, key) for view in VIEWS]
model = load("0792f5ff5ce3057835ca570b733edbe2c6a6c7cb4513d05dacd8fa61c0023c49")
attacks = detect(blocks, model, audio_path=wav, additional=True)
offers = propose(blocks, model, audio_path=wav)
without_copies = events(offers, blocks[0]["env"], additional=True, duplicate=None)
```

The example requires [cached observations](../../scripts/sections_audio.py)
of this recording and the local fit identified by its receipt. Use the
digest of your own trusted fit. The timing regressors are joblib objects.
Never load an untrusted file or a digest obtained from the same untrusted
source. Only the files in `runs/polyphony/fit/` are needed in addition to
the acoustic inputs, code and runtime. Inference reads no annotation tables.
The mixture alone, mixture plus both shifts, or all five views can be supplied.

`detect` returns a tuple of [Attack](../../symphony/score.py) objects in
concert pitch with absolute start and end times in seconds. Same-proposal
doublings have a common source index. `additional=True` retains pitched
families outside the twelve learned sections. Unpitched percussion remains
a separate pass. `propose` exposes the intermediate rows for alternative
decoders.

| Field | Shape | Meaning |
| --- | --- | --- |
| `meta` | N × 12 | Pooled observations. First three columns are raw start, end and concert MIDI pitch. |
| `starts`, `ends` | N and N × 12 | Calibrated onset and section-dependent release, in seconds |
| `present` | N × 5 | Views that contributed, in the order above |
| `support`, `prior` | N and N × 21 | First-stage attack support and section evidence |
| `scores`, `together` | N × 12 each | Independent scores for a first and second chair |
| `mono` | Boolean | Whether channel-specific evidence was suppressed |

A missing channel, a negligible second channel or waveform correlation of
at least .995 triggers mono processing. The model then uses the mixture
and available rate shifts, and the spectral analysis also uses a mono
waveform. Force this condition with `mono=True`. The two training copies
of a recording use all views and downmix only. The matched stereo-only
control repeats the full observation twice, keeping the update budget fixed.

### Keep the original attack inventory

The [optional duration probe](../../experiments/polyphony/fixed.py) was
added after grading. On an independent recording, use the same waveform
and observations as for the original detector.

```python
from experiments.polyphony.fixed import retime_holds

adjusted = retime_holds(v1_attacks, offers)
```

The timing regressors need the new detector's features, so the old attack
rows alone are insufficient. Match distinct old onsets to the nearest
available raw proposal on the same pitch within 35 ms, one-to-one. At a
unison each section uses its corresponding release estimate. Multiply the
original hold by the calibrated-to-raw duration ratio. Only the end time
changes. Unmatched attacks and additional families pass through. The
helper preserves the original attack order, section, desk, pitch, onset,
velocity, confidence, affinity and source. A synthetic regression verifies
these invariants. The historical table contains no result for this probe.

## Reproduce

Use the [orchestral setup](../getting-started.md#prepare-the-orchestral-models)
and [fit the instrument bank](library.md#listen-and-replay). The benchmark
also needs the [verified section prior](provenance.md) and five-view
control. On a new installation run `python -m scripts.provenance_sections`,
then `python -m scripts.sections_audio --bsed` and
`python -m scripts.sections_fit --section-record HASH`, replacing `HASH`
with the printed training-record digest. Retain the printed prediction
loader digest as `CONTROL`. Existing verified caches and fits can be reused.

From a repository root without a previous polyphony run, execute

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.polyphony_train --diagnostics
```

Omit `--diagnostics` for the deployable detector alone. With diagnostics,
the [trainer](../../scripts/polyphony_train.py) also fits the tree and
stereo-only controls and the nested training comparison. Retain the printed
digests independently. Use the pack receipt for `MODEL` and the run seals
of the other stages for `STEREO`, `TREES`, `OBS` (prepare) and `NESTED`.
They are also recorded locally in `runs/polyphony/stages.json`.
Use the following commands with your trusted local digests.

```bash
python -m scripts.polyphony_diagnostics "$OBS" "$NESTED"
python -m scripts.polyphony_round dev "$MODEL" "$STEREO" "$TREES" --control "$CONTROL"
python -m scripts.polyphony_grade runs/polyphony/dev "$DEV_SEAL"
python -m scripts.polyphony_round test "$MODEL" "$STEREO" "$TREES" --control "$CONTROL"
python -m scripts.polyphony_grade runs/polyphony/test "$TEST_SEAL"
```

Use the two seals printed by the [prediction script](../../scripts/polyphony_round.py)
for `DEV_SEAL` and `TEST_SEAL` respectively. The [grader](../../scripts/polyphony_grade.py)
checks the declared inputs and all prediction hashes before opening references.
The round directories refuse replacement. Per-recording and per-passage
results are in `outputs/polyphony/`. Keep the model files and raw event
ledgers outside Git.

### Resources and verification

The detector and decisions were committed in `7f53503` before the historical
run. The 32 historical predictions were made from a copy of that revision with
waveforms, cached views and verified local models, without score or alignment
files. The public detector independently reproduced every primary attack
array. Both the isolated directory and the original workspace verified the
seal before the historical grade. These SHA-256 digests identify the run.

| Artifact | Digest |
| --- | --- |
| Local model receipt | `0792f5ff5ce3057835ca570b733edbe2c6a6c7cb4513d05dacd8fa61c0023c49` |
| Development prediction seal | `5ceded59e628dd7bce1be8c03ad69e0b413fce5505a5f23521e7edc95ce2f502` |
| Historical input manifest | `bd5da6ed34c3d20e26de20b26766a8c7ef8cc9e41cf3170366d86ae95ee2bad0` |
| Historical prediction seal | `394c815226f8a4c36e9084c960e1f453b7b345ba002157c10488e70b6ac83d0f` |

These runs used CPU only, starting from the existing views. The deployable
fit took 175 s, including out-of-fold preparation. Adding the matched controls
and nested training analysis brought this to 686 s. The historical run took
134 s wall time for staging inputs, 16 variants, independent API replay and
seal verification with two prediction workers. The independent calls to the
primary API alone took 51.7 s in total for 773.7 s of music. The run peaked
at approximately 1 GiB per process. These timings exclude the upstream
detector and its acoustic cache generation. Source changes, including the
optional duration probe, change new input manifests.

## Limits of this comparison

The reported graph computes context within 36-second blocks at inference and
uses whole takes in training. A continuation across a block edge can therefore
be missing from a decision. A dense chord can crowd melodic connections out
of the list of nearest neighbors. The waveform model assumes concert tuning
at 440 Hz. The mono conditions use the same recordings with channels
withheld. Historical transfers with a different bandwidth, pitch or noise
floor require a separate check.

Each section can emit at most two staves on a pitch, and trombone can supply
one. Different sections are tested independently. The exact simultaneous
reference grouping above is sensitive to small differences between annotated
starts. These limits, the minimum separation criteria and the exclusion of
unpitched events restrict what the experiment says about orchestral forces.
