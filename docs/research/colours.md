# Aubade in D minor

**Fitting single timpani strokes lowered the spectral error of held
notes and scheduled rolls.** Mean body-spectrum distance fell from
0.510 to 0.138 on five withheld pitches. Every pitch average improved.
These were interpolation tests, with measured neighbours just one to
three semitones away. The model also improved this distance for 30
hits and ten rolls from a second set in the same library. Independence
of the percussionist, drum and room between sets is unverified.
The metric cannot tell us whether the rolls have the right rhythm or
loudness, or whether a listener would prefer them.

The [adapter](../../experiments/colours/play.py) also plays bass drum, snare
drum, clash cymbals, harp and an experimental piccolo. The harp gains were
concentrated in the low register. Piccolo results depended strongly on
pitch. These are development measurements of isolated sounds. There are
no human preference results or claims about score recovery.

## Listen

Use the project's CPU environment with curl and libsndfile. From the
repository root, build the [original Iowa bank](library.md) once if
`runs/library/bank.npz` is missing. Keep any existing bank and run intact.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
# Only on an installation without the original library
python -m scripts.library_fit --workers 5

python -m scripts.colours_fit
python -m scripts.colours_listen
```

Open `outputs/colours/aubade/listen.html` offline. A and B have a random
order. Press space to play, then A or B to switch on the same clock.
Select a dry solo to hear the attacks more clearly. The four entrance
buttons jump to these passages in the [original score](../../scripts/colours_listen.py).

| Bar | Listen for |
| --- | --- |
| 1 | Three timpani strokes, then a roll an octave above the first stroke |
| 3 | Harp arpeggios over a descending bass and an answering viola |
| 7 | Piccolo melody over the harp |
| 11 | A faster figure for bass drum, snare and cymbals before the tune returns |

The comparison uses identical score events, roll patterns, conductor,
seating, seed, room and an unchanged dry viola. Each pair is independently
matched in whole-track RMS. The ensemble has an RMS of 0.085 for each
take and peaks of 0.692 and 0.584. Matching average power does not ensure
equal perceived loudness. The page carries 16-bit copies of the generated
signals and makes no network requests. The two stereo WAVs are 24-bit,
24 kHz and 35.10 seconds long.

Both `concert.musicxml` and `score.mid` passed the project's export audits
with all 186 attacks and eight chairs across 18 bars of 6/8. The score
represents each roll as a single held note. Its six explicit rates live
in `performance.json` alongside the render settings. The score, rates
and bank recreate the performance. MIDI and MusicXML alone omit the
roll strokes. The companion files are `score.json` and `report.json`.

## Play an event or a score

```python
from experiments.colours import Colours, blocks
from experiments.library import Note, Player
from symphony.performance import PerformanceConfig

bank = Colours("runs/colours/bank", sample_rate=24000, a4_hz=440)
player = Player("Timpani", seed=21, detune_cents=2, release_scale=1.15)
note = Note("kettle", 45, 0.0, 1.4, 65, end_velocity=99)
profile = bank.drums.response(note, player)
stroke = bank.tone(note, player)
roll = bank.tone(note, player, roll_hz=11.0)
pluck = bank.tone(Note("harp", 57, 0.0, 1.1, 84), Player("Harp"))
```

`tone` returns mono float32 including release. The onset in seconds selects
a reproducible gesture and provides the origin for the strokes. The
returned array begins at the note, without initial padding. Pitch is
concert MIDI, hold is in seconds and velocities run from 1 to 127.
Set `variant="fallback"` for the procedural control. A roll accepts 4–24
strokes per second and a hold of at least 80 ms. It follows the start
and end velocities with alternating stick weights and small seeded
timing and gain deviations. Rolls do not retrieve a recorded pattern.

```python
import json
from pathlib import Path
import soundfile as sf
from symphony.score import Score

folder = Path("outputs/colours/aubade")
score = Score.load(folder / "score.json")
session = json.loads((folder / "performance.json").read_text())
cfg = PerformanceConfig.from_dict(session["performance"])
rates = {(c, t, p): hz for c, t, p, hz in session["rolls"]}
with sf.SoundFile(folder / "unmatched.wav", "x", cfg.sample_rate, 2, subtype="FLOAT") as out:
    for block in blocks(score, bank, cfg, rolls=rates):
        out.write(block.audio)
```

- The [streaming adapter](../../experiments/colours/performance.py) takes an
  existing `Score` and `PerformanceConfig`. It reuses the conductor, roster,
  event planner and stereo mixer. Each block contains a sample index
  `start`, stereo `audio[frame, channel]`, mono `dry[player_id]` and
  `decisions` listing scheduled events and the voices used. It plans the
  score up front and retains active note tails between blocks. Use a
  sufficient final tail for the room and any extended releases.
- `rolls` maps (chair code, absolute written tick, concert MIDI pitch)
  to strokes per second. Unmatched requests fail. With no entries each
  percussion note is one stroke. `fallback=True` uses the existing
  procedural voices for the additions, with the same roll scheduler.
- For one planned event use `bank.event(event, player_spec, cfg, roll_hz=...)`.
  It returns the first sample index, dry mono audio and a voice resolution.
  The explicit bank controls routing. This single-process adapter does
  not use the stock engine's worker pool, disk cache, bank selection or
  strict fallback policy. Its tuning and sample rate must match the config.
- The ordinary harmonic engine can load
  `PerformanceConfig(bank_path="runs/colours/bank/pitched.npz")`.
  This adds `Harp`, `Harp bass` and `Piccolo`. Both harp staves refer to
  the same type of instrument. Use the adapter for modal percussion.
  The 16 original harmonic grids remained bit-identical.
- The `Timpani` player uses concert pitch. The `Percussion` player maps
  MIDI 35/36 to bass drum, 38/40 to snare and 49/57 to clash cymbals.
  Other percussion numbers pass through the existing backend. Direct
  names `Bass drum`, `Snare` and `Clash cymbals` also work in `tone`.
  Each unpitched voice has one set of frequency centers across the keys.

## What the two banks retain

The [fitter](../../experiments/colours/learn.py) uses 97 measured timpani
hits at two dynamic levels over 14 pitches, 13 other percussion hits, 33
concert harp plucks and seven piccolo notes. It resamples to 24 kHz,
averages channels, filters low-frequency handling noise and finds the
first active 2 ms frame. The compact parameters contain no recordings,
source waveforms, carrier phases or impulse responses.

**Damped modes.** Each drum learns a distribution of strong peaks. The
timpani model expresses them relative to the nominal pitch, corrected at
training time by a nearby measured peak when available. Other percussion
uses absolute Hz. Each hit contributes a level, 24 peak locations, and
eight observations of power split between those resonances and 14
residual noise bands. Interpolation over pitch and velocity pools those
measurements. Late envelopes must decay, and the synthesized noise comes
from new independent filtered streams.

`bank.drums.response` gives 24 nominal frequencies in Hz, a relative
`amplitude_db[8, 38]` grid in dB RMS and a separate `level_db`.
[The eight time knots](../../experiments/colours/modal.py) are at 12, 35,
90, 210, 450, 850, 1550 and 2600 ms. As one example, for A2 at velocity
80 the 110 Hz and 164.6 Hz components have levels of −7.4 and −12.6 dB
at 90 ms. At 850 ms they are nearly equal at −20.7 and −21.0 dB. Rounding
the second peak to an integer harmonic loses that ringing component.
Each new strike gets independent phases, a short raised-cosine onset and
a smooth damper release. Timpani add a brief pitch bend. Use the
38–57 MIDI range and 44–116 velocity range for interpolation. Beyond
the grid, the nearest profile supplies the shape and the specified
timpani frequency still follows the requested pitch.

**Harmonic voices.** The harp and piccolo use the original library's
48-partial and seven-noise-band format. The harp has a 6 ms excitation,
a quiet residual and a fitted register-dependent decay rate. The
piccolo pools short and sustained examples at one dynamic. Its playing
level outside that dynamic is an assumption. The fitted pitch spans
are 28–101 for concert harp and 79–106 for piccolo. Extrapolation beyond
that support has limited evidence.

## Frozen development comparison

[Prior protocol](../../benchmarks/colours.md) ·
[Manifest](../../benchmarks/colours-sources.json) ·
[Prediction](../../scripts/colours_predict.py) ·
[Grading](../../scripts/colours_grade.py)

The 189 held files remained undecoded until 127 distinct commands and
395 dry synthetic signals were sealed. Several recordings share a
prediction because the performer supplied multiple takes. The
[metric](../../experiments/colours/score.py) trims leading silence and
compares unit-length vectors of RMS magnitude in semitone bands with
Gaussian smoothing. Body and attack errors are squared distances.
The attack covers the first 70 ms. The body spans 80–380 ms for ordinary
notes and 150–1600 ms for rolls. Decay is the mean absolute deviation
in dB between four intervals measured relative to the first 100 ms,
with a floor of −50 dB. The intervals are 120–250, 300–500, 600–1000
and 1100–1600 ms. These measures give little information about exact
phase, loudness, roll pulse spacing or listener preference.

Values show the procedural fallback followed by the measured bank.
Lower is better. Wins count recordings with a strictly smaller body
error. Each row gives the simple recording mean.

| Held material | n | Body | Wins | Attack | Decay in dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Timpani 2, five pitches | 40 | .5101 → .1384 | 37 | .5360 → .1768 | 11.43 → 3.18 |
| Timpani 2, middle dynamic | 23 | .6771 → .2074 | 20 | .4796 → .1813 | 9.74 → 3.23 |
| Timpani 1, all hits | 30 | .6598 → .1601 | 30 | .4015 → .2137 | 10.90 → 3.26 |
| Timpani 1, real rolls | 10 | .4238 → .1237 | 10 | .3424 → .2313 | 5.31 → 2.85 |
| Bass drum, second take | 4 | .5367 → .0452 | 4 | .5024 → .1340 | 14.67 → 1.30 |
| Snare, second take | 5 | 1.5611 → .1584 | 5 | 1.3301 → .1314 | 21.40 → 3.14 |
| Clash cymbals, second take | 4 | 1.8343 → .1090 | 4 | 1.2271 → .1526 | 3.88 → 1.68 |
| Concert harp, six pitches | 12 | .4742 → .0938 | 7 | .4163 → .1780 | 11.40 → 4.31 |
| Folk harp, different instrument | 58 | .4301 → .2699 | 32 | .3896 → .2974 | 9.66 → 4.21 |
| Piccolo, sustained | 1 | .0319 → .0349 | 0 | .0404 → .0532 | 2.14 → 2.07 |
| Piccolo, short | 2 | — | — | .0089 → .0072 | — |

The five held timpani pitch averages at MIDI 40, 44, 48, 52 and 56
were .8045 → .1631, .4708 → .1708, .4493 → .1480, .3525 → .0690
and .2788 → .0745. Weighting pitches equally gives .4712 → .1251.
The second timpani set spans five pitch centers, with two rolls per
pitch. The scheduler used `11.5 + 0.15 * (pitch - 48)` Hz in both arms
without observing the original pulse timing. Roll attacks improved on
six of ten recordings.

| Timpani controls | Held pitch body | Second set hits | Second set rolls | Held pitch decay in dB |
| --- | ---: | ---: | ---: | ---: |
| Measured model | .1384 | .1601 | .1237 | 3.18 |
| Round modes to integer harmonics | .2401 | .4415 | .2354 | 3.13 |
| Fix timbre at velocity 80, preserve level | .1853 | .2133 | .1314 | 4.66 |
| Use one 11.5 dB/s slope from 35 ms | .2082 | .2025 | .1584 | 11.33 |

The full model beats the three controls on body error for 34, 23 and
34 of the 40 pitch tests. Fixing timbre has no effect on a command
already at velocity 80. The rounded model has a slightly better mean
decay score. Fixed decay also slightly improves mean attack distance
(.1680 against .1768).

The concert harp's two lowest withheld pitches account for most of its
mean gain. At MIDI 35 and 48 body errors fell from 1.623 and 1.125 to
.090 and .327. At MIDI 59 and 72 they increased. Median body error
increased from .0340 to .0546 across concert harp notes and from .1226
to .1388 on the folk harp. The external harp's attack score improved
on only 24 of 58 recordings. The strongest evidence is for bass-register
spectra and the overall rate of decay.

## Separate piccolo check for noncommercial research

The first set supplied one sustained test. In response, a
[second protocol](../../benchmarks/colours-piccolo.md) fixed a check on
96 ordinary isolated piccolo notes across 33 pitches from another
studio. All 33 pairs were synthesized at the published A4 = 442 Hz
before evaluating the recordings, using the same two frozen models.
No level, timing annotation, measured pitch or rating was used.

Mean body error fell from .1337 to .1240 and the median from .0567 to
.0356. The fitted voice won on 63 of 96 notes and 22 of 33 pitch averages.
Mean attack error changed from .1434 to .1409 and decay from 3.49 to
3.42 dB. An exploratory look by pitch found wins at every pitch from
74–88, losses at every pitch from 89–96 and mixed results above. This
supports keeping the piccolo experimental. The register pattern has
not been tested independently.

The [UPF Good-sounds v1.1 dataset](https://zenodo.org/records/4588740)
is a separate source under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
© 2016 Music Technology Group, Universitat Pompeu Fabra. Credit to Oriol
Romani Picas, Hector Parra Rodriguez, Giuseppe Bandiera, Dara Dabiri and
Xavier Serra. See the [authors' project page](https://www.upf.edu/web/mtg/good-sounds)
and [the full ISMIR 2016 paper](https://archives.ismir.net/ismir2016/paper/000199.pdf)
by Giuseppe Bandiera, Oriol Romani Picas, Hiroshi Tokuda, Wataru Hariya,
Koji Oishi and Xavier Serra. The frozen protocol used the shorter
credit listed by the dataset project. This optional,
local evaluation reads metadata and the ZIP index plus 28.4 MB of
selected Neumann recordings via byte ranges. It uses no phone duplicates.
The recordings were resampled, filtered, onset-trimmed and compared
locally. No audio or parameters from them enter the fitted banks, demo
or any public repository artifact. No commercial rights are assumed.

## Provenance of the instrument models

The [Versilian Community Sample Library](https://versilian-studios.com/vcsl/)
by Versilian Studios LLC provided Timpani 1 and 2, Concert Harp, Folk
Harp, Bass Drum 1, Modern Snare Drum 1 with snares on, and ordinary
Clash Cymbals 1 crashes. See its [pinned CC0 release](https://github.com/sgossner/VCSL/blob/c1ea7bcc3c7309650ab0da9d15c9cd1fbc4a4c7e/LICENSE)
and [SFZ pitch maps](https://github.com/sgossner/VCSL/tree/dfcf4a4918771eee884b96ad4493de82ef84daf6).
The piccolo comes from [VSCO 2 Community Edition](https://versilian-studios.com/vsco-community/),
recorded by Sam Gossner and Simon Dalzell, with sample cutting by
Elan Hickler of Soundemote. See its [pinned CC0 release](https://github.com/sgossner/VSCO-2-CE/blob/440300901dfe9275fd84e0b7763af1f8443ae62e/LICENSE).
Both releases use [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
The existing [Iowa instrument bank](library.md) retains its own provenance.

The manifest lists 383 distinct SHA-256 values including 34 tuning probes
and ten excluded hits. The Timpani 2 all-samples patch organizes drum
settings by key index, so we inferred nominal pitches from middle-layer
probes and discarded two ambiguous settings. One setting, 8A, has a
third v2 take in place of a second v3 take. We kept the published label.
The two loudest cymbal files in this selection have take numbers 2 and 3.
Only training and evaluation files are fetched by the scripts.
Multiple takes, mic positions and studio conditions can be correlated.
The Timpani 1 and 2 sets have different names, with no verified
independence of the human player. No held instrument benchmark or
musical reference entered the fit.

## Reproduce the grading

The first command below reads the fit seal, verifies its inputs and
generates all predictions. The next verifies that seal before opening
the held recordings. Fitting downloads approximately 205 MB of isolated
notes beyond the existing bank. Grading adds 293 MB. The optional
noncommercial piccolo check adds approximately 39 MB.

```bash
fit=$(sha256sum runs/colours/bank/seal.json | cut -d ' ' -f1)
python -m scripts.colours_predict "$fit" --workers 5
prediction=$(sha256sum runs/colours/challenge/seal.json | cut -d ' ' -f1)
python -m scripts.colours_grade "$prediction"

# Optional local research panel, CC BY-NC 4.0
python -m scripts.colours_piccolo predict "$prediction"
piccolo=$(sha256sum runs/colours/piccolo/challenge/seal.json | cut -d ' ' -f1)
python -m scripts.colours_piccolo grade "$piccolo"

python -m pytest -q tests/test_colours*.py
```

These commands reserve fresh prediction folders. For a repeat use
`--bank runs/colours/repeat` when fitting, predicting or listening and
`--run runs/colours/second` when predicting and grading. Read the
corresponding new seals and pass a fresh `--output` to the grader and
listener. For the optional check also supply `--first runs/colours/second`
and a separate new `--run`. Compare the first-run digests against the
values below before trusting an existing local run.

The original CPU run used Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1,
soxr 1.2.0 and soundfile 0.14.0. With cached inputs the fit took
4.11 s, five-worker prediction took 16.62 s and grading took 6.67 s.
The optional piccolo check took another 5.59 s. Rendering both
performances plus a replay, checking exports and writing the page
took 19.48 s with one worker. The modal file is 127,765 bytes and the
augmented harmonic file is 3,110,607 bytes.

A refit and prediction rerun with three prediction workers reproduced
both parameter files and all 127 prediction archives bit for bit. A
separate folder with only runtime source, the listening script and
the two banks reproduced all eight demonstration files byte for byte.
Using 0.507 and 20 s blocks produced identical dry parts with a maximum
stereo discrepancy of 2.98 × 10⁻⁸. All 372 scheduled note waveforms
across the two takes began at zero, including every percussion attack.
Chromium played and switched the embedded tracks on both desktop and
phone layouts. These checks cover playback and determinism, without
establishing perceived realism.

| First artifact | SHA-256 |
| --- | --- |
| Source manifest | `341198774a534d7a104011f24da281a5dee9b5ad88e7479445ee63798a0794af` |
| Original bank | `0ca933de932a6b015d229fae4b06bf5dea806741aa330d1e5777aafbd9e14684` |
| Fit seal | `7647732f2baf0fafcd1e26578c8f74b77e76562ca1dbb4309ae0bd80e10521e8` |
| Pitched bank | `1b0ed1a909057fc23cbe22afc87a051189d62827ee82abc5be084bcabad810e3` |
| Modal bank | `9cb021c97bb67bd44f5d666b042585257fc50be51e1e84850c8fc3ea0fac5dc1` |
| First prediction seal | `001150dfd1bad1cfdcedc31b1475aa9e3dcc14b2fbaa5dfb93c7bd08dd0da225` |
| `outputs/colours/grade.json` | `3e3e0caf84eede2800060108e144fd22e3ccb5a989e0fac3b5cf6cfa424174d9` |
| Piccolo prediction seal | `a77d991be31526de912fbb1ca96db1dc30faf806251ffb4a7d2da42b12c7f6f0` |
| `outputs/colours/piccolo.json` | `597db06b40ae20f87758db3c257f4c9804f8b62431721e866e6e570463ef9cfb` |
| `aubade/fallback.wav` | `1542a0f4787044c6e4d1070ae40a5702208d8458b197d3e8c6a0933e73102fae` |
| `aubade/measured.wav` | `499facfe06285496d9e0721da1685e48ce482186650541c7ef67efd1c7ea9d21` |
| `aubade/listen.html` | `204aa2c319bd3c31474fe26c9e2a76318f3d97ef148534de8ed2a85f31e7d438` |


## Full movement playback

The [streaming command](../../scripts/colours_render.py) plays an existing
score through the pitched and percussion banks. It verifies both banks,
keeps the tails across block boundaries, then applies one peak adjustment
to the whole stereo recording. Set the bank seal to the digest returned
by the local fitting run. The performance mode uses the acoustic timing
for each selected note. Readback follows the written timing in the score.

```bash
bank_seal=$(sha256sum runs/colours/bank/seal.json | cut -d' ' -f1)
python -m scripts.colours_render outputs/classical/integrated/ledger.json \
  --seal "$bank_seal" --mode performance --out outputs/colours/finale
```

With the [first Haydn prediction](../../benchmarks/classical-seal.json)
the player scheduled 28,355 individual player events from 9,100 written
attacks, including 69 estimated timpani strokes. The playback took 128
seconds on one CPU worker for 340 seconds of audio. The player supplies
no implicit rolls and this timing comparison says nothing about the
accuracy of the percussion transcription.
