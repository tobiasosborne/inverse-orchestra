# The Turning Stair

**Twelve orchestral instruments can now play a new score from a 2.75 MB
parameter file.** The same bank exposes the partial frequencies and energies
used to compare a note with a recording. Across 2,078 Iowa tones, learning
resonances and dynamics lowered held-pitch error from 4.33 to 3.59 dB against
the best of three baselines. On a new collection the improvement was smaller,
and all four bowed string instruments regressed. The first test of instrument
identification also regressed. Keep the existing transcription defaults.

## Listen and replay

Use the [CPU environment](../../README.md#try-a-one-note-experiment), curl and
libsndfile. From the repository root, the first two commands below download
the training files, save the predictions and perform a new miniature.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.library_fit --workers 6
python -m scripts.library_listen
python -m scripts.library_render outputs/library/ensemble.json
cmp outputs/library/ensemble.wav outputs/library/replay.wav
```

Open `outputs/library/listen.html` offline. Follow the first violin, oboe and
horn as the melody changes hands. Choose a section or a single player, click
a note to jump, or switch off the hall. Listen to the plucked low strings in
bars 1–8 and the bowed line in bars 9–16. In a blind pair A and B have a
random order. Reveal the order when ready. The page collects no votes.
There are **no human preference results**.

[The score](../../scripts/library_listen.py) has 181 events for 13 chairs,
including two violins. Three takes use identical notes, seating, tuning
reference and hall. The motion control removes the pitch sweep, vibrato,
drift and correlated fluctuations while retaining the envelopes and noise.
The substitution changes the first violin's brightness, attack and vibrato.
All 12 other dry parts stayed bit-identical. Full mixes were RMS-matched
separately. The 24-bit WAVs are the replay references. The page uses 16-bit
copies of the generated dry parts and mixes them in the browser.

Edit the concert-pitch events or player settings in a copy of
`ensemble.json` and render with `python -m scripts.library_render my-score.json -o my-take.wav`.
Remove the saved `gain` to rescale peaks after substantial edits. Only the
JSON, bank and runtime code are needed at playback. The room is a synthetic
stereo impulse response, shared across the instruments.

## Use the bank in an experiment

```python
from experiments.library import Library, Note, Player

bank = Library("runs/library/bank.npz", sample_rate=24000, a4_hz=440)
player = Player("Viola", detune_cents=3, vibrato_cents=18, seed=7)
note = Note("inside desk", 60.25, 0.1, 0.8, 76, "legato", end_velocity=94)
frequencies, energies = bank.template("Viola", note.pitch, note.velocity, player=player)
distances = bank.support("Viola", note.pitch)
controls = bank.trajectory(note, player)
tone = bank.tone(note, player)
stems = bank.render([note], {note.chair: player}, seconds=1.5)
```

- `bank.instruments` follows the sounding-pitch names in
  [orchestra.parts](../../orchestra/parts.py). Pitch is fractional concert MIDI,
  onset and hold are seconds, and velocity is 1–127. The available articulations
  are normal, legato, short, accent and pizzicato. Pizzicato selects a separate
  measured voice on strings. Other articulations modify the performance.
- `template` returns unpadded Hz and unit-sum energy. Take square roots for
  linear amplitudes. Select `phase="attack"` or the default sustain and optionally
  `pizzicato=True`. The rendering band has at most 48 partials below both
  10.6 kHz and 0.46 times the sample rate. Queries outside the recorded range
  extrapolate. `support` gives the distance in semitones to real observations
  at velocities 44, 80 and 116. `metadata()` includes the source digests.
- `trajectory` supplies the low-cost controls at roughly 10 ms intervals.
  `time_s` is relative to the attack, `f0_hz` carries motion,
  `amplitudes[t, h-1]` is the peak sine amplitude of harmonic h, and
  `noise_rms[t, b]` describes seven filtered noise bands. These controls can
  be compared before evaluating individual waveform samples.
- `tone` returns mono float32 including release. `render` returns a stem per
  chair and keeps the requested horizon, trimming any later release. The
  [player](../../experiments/library/play.py) separates attack and release
  scales, motion, noise, tuning, spectral tilt and partial corrections from
  the instrument model. A chair, onset and seed select reproducible random
  streams. The demonstration uses explicit, expressive string vibrato settings.

## First predictions and independent grading

[Protocol](../../benchmarks/library.md) · [SHA-256 manifest](../../benchmarks/library-sources.json)
· [Fitter](../../scripts/library_fit.py) · [Grader](../../scripts/library_grade.py)

```bash
python -m scripts.library_grade --workers 6
python -m scripts.library_identity --workers 6
```

The first command verifies the saved source and prediction hashes, then
downloads and grades the transfer panels. The second runs a **development**
comparison after that test. The complete results in `outputs/library/grade.json`
include each split, phase, instrument, model and the TinySOL confusion matrices.
To reproduce in an existing checkout, use a fresh `--output runs/library/repeat`
for the fit and `--run runs/library/repeat --output outputs/library/repeat.json`
for the grader.

### New pitches, registers and dynamics

The [analysis](../../experiments/library/analysis.py) estimates the fundamental
per short frame, then extracts attack and middle harmonic shapes and energy
between harmonics. The [model](../../experiments/library/profile.py) fits
two log-amplitude surfaces by ridge regression. Each partial has a broad
and narrow pitch response. All partials share resonances in absolute Hz.
Dynamic terms affect both. A separate local fit supplies envelope, motion
and noise controls. The compiled playback bank interpolates five velocities
at each semitone. It retains neither source audio nor frame phases.

Sustain error below is mean absolute dB error over the first 32 available
partials below 10.6 kHz. Normalize amplitudes to unit length and floor at
−60 dB. Average notes within instruments, then weight instruments equally.
All repetitions, octaves and dynamics of one pitch class are withheld
together. Low and high withhold six semitones each. Other rows withhold a
full dynamic. These are separate fits on the same development collection.

| Held out | Notes | Mean | Nearest | Local | No resonances | No dynamics | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pitch class | 2,078 | 9.836 | 4.421 | 4.328 | 4.075 | 5.876 | 3.590 |
| Low | 211 | 10.975 | 6.280 | 6.025 | 7.236 | 6.380 | 4.663 |
| High | 215 | 14.597 | 6.066 | 6.272 | 10.981 | 6.850 | 5.557 |
| pp | 689 | 13.959 | 7.240 | 7.531 | 5.971 | 8.771 | 5.896 |
| mf | 701 | 9.484 | 6.972 | 5.242 | 5.108 | 5.057 | 5.112 |
| ff | 688 | 9.071 | 6.899 | 6.672 | 6.656 | 8.079 | 6.733 |

Combined beat local on every pitch class and 11 of 12 instruments in the
pooled class test. Its attack error was 3.890 vs 4.252 dB. Squared distance
between unit amplitude vectors, which emphasizes loud partials, fell from
.0848 to .0767 on sustain. The ff extrapolation failed on both measures.
The combined squared error there was .1745 vs .1300 local and .1197 nearest.

### Other musicians and recording conditions

| External panel | Metric | Mean | Nearest | Local | No resonances | No dynamics | Combined |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Older Iowa strings | Sustain dB | 8.113 | 8.522 | 6.934 | 7.259 | 7.268 | 7.308 |
| TinySOL | Sustain dB | 10.705 | 6.736 | 6.331 | 6.502 | 7.722 | 6.120 |
| TinySOL | Attack dB | 10.188 | 6.772 | 6.002 | 6.397 | 6.881 | 6.098 |
| TinySOL | Sustain squared | .3663 | .2151 | .1722 | .1968 | .2155 | .1890 |
| TinySOL | Identity % | 17.32 | 36.62 | 35.91 | 33.61 | 36.24 | 35.01 |

On 388 detected mf segments from the older Iowa players, local won against
combined on all four instruments. Cello was hardest for combined relative to
local, 7.95 vs 7.22 dB. Some older scale labels disagree with the actual
pitch sequence. For example, the C4–G♭4 cello file gave unreliable fundamental
estimates. We kept the first segmentation. These numbers include label and
boundary errors and cannot isolate a change of player from the instrument,
microphone or recording session.

TinySOL contributed 1,522 unaltered single notes on 12 instruments. The
spectral test supplies pitch and dynamic. The separate recognition test
supplies only the isolated spectrum and pitch, comparing all 12 candidates at
mf by squared distance. No range veto or register prior was used.

| TinySOL instrument | Notes | Local dB | Combined dB | Combined identity % |
| --- | ---: | ---: | ---: | ---: |
| Violin | 218 | 6.292 | 7.213 | 40.83 |
| Viola | 224 | 4.941 | 5.584 | 28.12 |
| Cello | 238 | 7.598 | 8.584 | 31.09 |
| Double bass | 214 | 6.457 | 7.187 | 28.04 |
| Flute | 73 | 3.975 | 3.816 | 21.92 |
| Oboe | 75 | 4.381 | 4.764 | 36.00 |
| Clarinet | 86 | 5.661 | 4.795 | 22.09 |
| Bassoon | 91 | 4.621 | 4.852 | 60.44 |
| Horn | 117 | 8.197 | 5.657 | 24.79 |
| Trumpet | 53 | 7.663 | 7.049 | 32.08 |
| Trombone | 80 | 6.995 | 5.045 | 47.50 |
| Tuba | 53 | 9.195 | 8.892 | 47.17 |

All four brass instruments improved on log error and all bowed strings
regressed. Combined sustain dB across published TinySOL folds 0–4 was
6.184, 6.458, 5.964, 5.779 and 6.233. Corresponding identity accuracy
was 36.80%, 27.82%, 38.34%, 41.78% and 31.11%. Even the best fixed rule
gets most instruments wrong. These are isolated notes with known pitch.
No result here measures a score, a mixture or perceptual realism.

### Development after grading

Of 214 bass notes, the first combined rule called 70 flute. Of 117 horns,
it called 67 tuba. The [diagnostic](../../scripts/library_identity.py) keeps
all first predictions and changes the comparison. Divide squared distance
by .04 and dB error by 1.2. The mixed cost averages the scaled terms.
Marginalize the five possible velocities by taking the negative logarithm
of the mean exponential of negative cost. Optionally add the squared
distance outside the measured pitch range in units of four semitones.

| Combined model | Fixed mf | Fixed with range | Marginal | Marginal with range |
| --- | ---: | ---: | ---: | ---: |
| Squared distance | 35.01% | 42.72% | 39.30% | 43.71% |
| dB | 32.25% | 35.18% | 41.07% | 44.69% |
| Mixed | 39.35% | 44.75% | 46.71% | 50.37% |

These exploratory comparisons used the same TinySOL notes. Local scored
49.15% with the final mixed rule. Combined improved bass to 53.27% and
horn to 52.14%, but trumpet fell to 22.64% and tuba to 39.62%. Treat both
panels as development now. The next test should hold chamber proposals fixed
and compare local and combined templates under the same dynamic search.
Measure written staff assignment and count swaps on unisons and crossings.

## Source and audit trail

Lawrence Fritts' [University of Iowa Musical Instrument Samples](https://theremin.music.uiowa.edu/MIS.html)
provide these training performances. Counts include string positions. The
1,197 additional pizzicato segments train separate listening voices only.
Their pitch estimates and onset selection are approximate.

| Instrument and source | Musician | Concert MIDI | pp / mf / ff |
| --- | --- | --- | --- |
| [Violin](https://theremin.music.uiowa.edu/MISviolin2012.html) | Leonid Iogansen | 55–100 | 103 / 97 / 89 |
| [Viola](https://theremin.music.uiowa.edu/MISviola2012.html) | Manuel Tabora | 48–93 | 100 / 98 / 100 |
| [Cello](https://theremin.music.uiowa.edu/MIScello2012.html) | Yoo-Jung Chang | 36–81 | 99 / 100 / 85 |
| [Double bass](https://theremin.music.uiowa.edu/MISdoublebass2012.html) | Mike White | 24–67 | 103 / 107 / 105 |
| [Flute](https://theremin.music.uiowa.edu/MISflute.html) | Sonja Feig | 59–97 | 37 / 39 / 38 |
| [Oboe](https://theremin.music.uiowa.edu/MISoboe.html) | Kira Wharton | 58–92 | 34 / 35 / 35 |
| [Clarinet](https://theremin.music.uiowa.edu/MISBbclarinet.html) | Christine Bellomy | 50–96 | 46 / 47 / 46 |
| [Bassoon](https://theremin.music.uiowa.edu/MISbassoon.html) | Max Wharton | 34–74 | 41 / 41 / 40 |
| [Horn](https://theremin.music.uiowa.edu/MISFrenchhorn.html) | Jessica Wiskus | 34–77 | 20 / 32 / 44 |
| [Trumpet](https://theremin.music.uiowa.edu/MISBbtrumpet.html) | Aren Van Houzen | 52–87 | 36 / 35 / 36 |
| [Trombone](https://theremin.music.uiowa.edu/MIStenortrombone.html) | Unnamed | 40–72 | 33 / 33 / 33 |
| [Tuba](https://theremin.music.uiowa.edu/MIStuba.html) | David Spies | 24–60 | 37 / 37 / 37 |

The training audit corrected several mislabeled violin and viola spans.
Partial spacing on the 2012 viola, including open strings, was about 44.1/96
of the expected fundamental. We interpreted its 44.1 kHz headers as 96 kHz.
A waveform correlation check found four violin fragments duplicated across
dynamics and twelve repeated cello tones. We removed the copies before
making folds. The horn archive lacks some pp and mf registers. The [previous
oboe study](oboe.md) used the same Iowa oboist with a different measurement
protocol. Source times, detected pitches and exclusions stay local.

The earlier Iowa transfer sessions feature [Josue Jean-Francois](https://theremin.music.uiowa.edu/MISviolin.html),
[Charletta Taylor](https://theremin.music.uiowa.edu/MISviola.html),
[Jean Montes](https://theremin.music.uiowa.edu/MIScello.html) and
[Alison Mann](https://theremin.music.uiowa.edu/MISdoublebass.html).
[TinySOL v6.0](https://zenodo.org/records/3685367) by Carmine-Emanuele Cella,
Daniele Ghisi, Vincent Lostanlen, Fabien Lévy, Joshua Fineberg and Yan Maresz
is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We used only natural clips, resampled for analysis. Training, grading and
listening files stay local.

The protocol was committed in `1a0f0c8`. The first run used working sources
on `6f6b041`. Every frozen source digest matches `6909b57`. The offline page
is in `0562c5b`. Six CPU workers on an AMD Threadripper 3970X took 22.0 s
for the fit and 19.2 s for grading with cached downloads. Peak individual
process RSS was 257 and 231 MiB respectively. Rendering and verifying all
three takes took another 36.3 s on one CPU process at 441 MiB peak. No GPU.
Combined download size was about 2.04 GB. A four-worker rerun reproduced
the bank, every prediction file and all grades exactly.

| Artifact | First SHA-256 |
| --- | --- |
| Prediction manifest content, including fitted bank and audits | `05fb1445fc9c2612a4e7d96f54c7cef91ae716b2261da865fc441d483bf865a7` |
| Bank | `0ca933de932a6b015d229fae4b06bf5dea806741aa330d1e5777aafbd9e14684` |
| Ensemble WAV | `078520b3838bd5c4801dc6f96a8d09f7fffb6c0cfeadb9356a37e236fc95f3ea` |
