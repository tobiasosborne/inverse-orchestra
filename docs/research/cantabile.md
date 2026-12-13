# Still Water, First Light

**A 292 kB instrument now sings a continuous wordless solo line or
individual parts of an SATB choir.** On five held-out singers, mean
harmonic-level error fell from 8.76 dB for the orchestra’s generic
voice and 5.66 dB for hand-set vowels to 4.54 dB for the fitted model.
Four of five singers improved over the hand-set vowels. The tenor’s
mean worsened. Ordinary sustained tones benefited from modeled vibrato,
while deliberately straight singing needs a much smaller depth.

[Prior protocol](../../benchmarks/cantabile.md) ·
[Model decisions](../../benchmarks/cantabile-decision.md) ·
[First forecasts](../../benchmarks/cantabile-forecast.md)

## Listen

Use the repository CPU environment, curl and libsndfile. From the
repository root, on a fresh setup, fetch only the training exercises,
fit the bank and render the [original miniature](../../scripts/cantabile_listen.py).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.cantabile_data
python -m scripts.cantabile_fit
python -m scripts.cantabile_listen
```

Open `outputs/cantabile/first-light/listen.html` offline in a browser
with FLAC decoding. The 51.52 s piece is in D minor, in 6/8. Select a
part name to isolate that voice or section. Space starts and pauses.
Keys 1–3 change the soloist and Q switches choir size on the same
clock. The page carries eleven 16-bit stereo stems generated locally.
It includes no recordings from the source library.

| Passage | Try this |
| --- | --- |
| Bar 1 | Isolate the alto soloist. Switch between legato and a fresh attack on every note. Compare the measured vowels with the hand-set resonances. |
| Bar 5 | Return to all parts. The bass enters first, followed by tenor, alto and soprano on successive eighth notes. |
| Bar 9 | The choir takes up the soloist’s opening figure in imitation. Compare four singers with eighteen. |
| Bar 17 | The soloist rejoins the full ensemble for the crest. Follow the soprano and the softening of the vowels into the final D major chord. |

The full choir has five sopranos, five altos, four tenors and four
basses in addition to the soloist. The quartet condition puts one
singer on each choral line with no ensemble timing spread. Each
condition uses the same score and room. Match the RMS of the solo
alternatives to the connected line and the quartet to the choir.
The four mixed recordings have whole-track RMS between 0.0799 and
0.0803. These level controls cannot establish a listening preference.

The folder contains `ensemble.wav`, `quartet.wav`, `detached.wav`,
`fixed.wav` and the separate `dry-alto.wav`, all 24-bit at 24 kHz.
Both `concert.musicxml` and `score.mid` passed the project’s readback
with 191 attacks, five parts, 24 measures and 144 tempo marks. Voice I
carries the solo, Voice II and III the upper parts, and Low voices I
and II the lower parts. The conventional exports omit the vowel
gestures, breathing and individual singer settings. Keep `score.json`
and `session.json` together for exact replay.

```bash
python -m scripts.cantabile_listen --replay outputs/cantabile/first-light
cmp outputs/cantabile/first-light/{ensemble,replay}.wav
```

The same WAV was rebuilt byte for byte in a separate folder containing
only the runtime source, fitted bank and two JSON files. No original
audio, fitting code or challenge output was present. A user-specified
time horizon trims the release and room tail, so allow extra time
when rendering another line.

## Put another line through the instrument

```python
from experiments.cantabile import Cantabile, Line, Player, Tone

bank = Cantabile(sample_rate=24000, a4_hz=440)
line = Line(
    "A",
    (
        Tone(0.30, 1.30, 57, "u", velocity=56, end_velocity=80, end_vowel="o"),
        Tone(1.30, 2.15, 62, "a", velocity=82, legato=True),
        Tone(2.15, 2.85, 62, "e", velocity=74),
        Tone(3.21, 4.90, 60, "o", velocity=72, end_velocity=48, breath=True),
    ),
)
player = Player(vibrato_depth=0.78, tract_shift=-0.25, tilt_db_octave=-0.2)
solo = bank.solo(line, seconds=5.5, player=player, seed=23)
frequencies, energies = bank.template("A", 62, "a", 82, player=player)
controls = list(bank.phrases(line, player=player, seed=23))
```

- A [Tone](../../experiments/cantabile/events.py) has start and end
  times in seconds, fractional concert MIDI pitch and one of the
  vowels `a e i o u`. Velocity is 1–127. Optional end values create a
  pressure ramp or vowel change. Keep one ordered, monophonic part
  per line. A new attack at the same pitch makes an audible pressure
  dip while retaining oscillator phase in legato.
- An incoming `legato=None` connects across gaps up to 60 ms.
  `True` permits up to 240 ms and `False` rearticulates.
  `breath=True` starts a new phrase and may shorten the preceding
  note to leave room for an intake of air. Long rests admit a breath.
  The automatic solo setting does not impose a maximum phrase length.
- `Player` separates detuning in cents, tract displacement in
  semitones, brightness tilt in dB per octave and scales for attack,
  glide, vibrato depth and rate, breath noise and overall movement.
  Try `Player(vibrato_depth=0.15)` for a nearly straight tone.
- `solo` returns mono float32 aligned to the requested clock, including
  initial silence. The player’s inhale may precede the note. `phrases`
  exposes relative control times, absolute start, F0, velocity, vowel
  weights, gain and breath intervals. `template` returns nominal
  harmonic frequencies in Hz and unit-sum power without the noise
  component. The bank verifies its SHA-256 before loading.
- Supply sample rates between 12 and 96 kHz and A4 between 400 and
  480 Hz. The oscillator uses up to 128 partials and tapers over the
  last tenth of its band below the smaller of 10 kHz and 44% of the
  sample rate. Pitch inputs from 24 to 96 are accepted. The response
  test spans 33–84. Many of the extremes are extrapolations.

The [Lied reader](lied.md) returns note rows of onset, release, pitch
and confidence. Use `Line.from_notes("A", result.notes, vowels="aoeu",
velocity=76)` to sing them with cycling vowels. Columns after pitch
are ignored. A scalar or a sequence of velocities is accepted.
`Line.from_score("A", score, chair, "ao")` uses the written note
intervals on the score’s clock. `Line.from_midi("A", path, "ao",
channel=0)` reads a monophonic channel including tempo changes.

```python
lines = [
    Line.from_notes(role, [(0.3, 1.5, p), (1.5, 3.2, q)], vowels="oa")
    for role, p, q in zip("SATB", (69, 65, 62, 50), (70, 65, 62, 46))
]
stereo = bank.choir(lines, counts={"S": 5, "A": 5, "T": 4, "B": 4}, seconds=6.0, seed=520)
```

`choir` returns stereo float32. A scalar count applies to every
line. Use `room=False` for direct stereo, or pass the existing
`RoomConfig`. The choir retains one dry waveform per singer until
the stereo rendering is complete. For longer works, budget memory
accordingly. Audio arrays are unmastered. Check levels before integer
export.

## How a voice moves

**Source and tract.** The [oscillator](../../experiments/cantabile/oscillator.py)
uses the derivative of an opening half-cosine and a quicker cosine
return to supply glottal phase. This is a simplified source model in
the tradition of [Rosenberg’s pulse-shape study](https://www.fon.hum.uva.nl/david/ma_ssp/2007/rosenberg_JASA_1971.pdf).
Three opening fractions follow playing level. Each pulse is registered
at closure. The measured pressure spectrum is divided by a smooth
source tilt in log units. An even real cepstrum gives a minimum-phase
filter for the remaining response. The split is a synthesis choice.
Audio spectra alone cannot identify a unique anatomical tract.

At 200 control frames per second, the renderer builds band-limited
cycles and interpolates them in time and phase. A single integrated
fundamental drives a continuous phrase. The vibrato cycle continues
through note boundaries, an approach also described by
[Ternström and Sundberg](https://www.isca-archive.org/interspeech_2007/ternstrom07_interspeech.html).
New filtered noise supplies aspiration and inhalations. No captured
waveform, carrier phase or individual pitch sequence is stored in
the bank.

**Vowels.** The [fit](../../experiments/cantabile/learn.py) normalizes
each measured frame’s harmonic power. Each exercise contributes as a
unit and the fit balances the number of examples per singer, vowel
and dynamic. One smoothed estimate follows harmonic number with pitch.
A second pools nearby physical frequencies as fundamentals move.
The model blends them according to their coverage and uses broad
resonance priors in sparsely supported regions. It stores two pooled
response families, upper and lower, with five vowels, three dynamics
and half-semitone sampling. S, A, T and B apply small fixed tract
shifts within those families.

The hand-set control uses five broad resonances. Its starting points
were informed by the [Csound formant tables](https://csound.com/manual/misc/formants/).
At high pitches the first can follow the fundamental, motivated by
[Henrich and colleagues’ resonance measurements](https://pubmed.ncbi.nlm.nih.gov/21361458/).
These are approximate engineering priors. The same pressure oscillator
and playing gestures let the comparison isolate spectral shape.

**Motion and sections.** The vibrato measurements distinguish rate
and extent, as in [Sundberg’s review](https://www.speech.kth.se/qpsr/1994/1994_35_2-3_045-068.pdf).
The model pools rates, depths and a rough onset estimate from
sustained regions. The [phrase planner](../../experiments/cantabile/phrase.py)
adds a shaped rise in depth, small correlated drift, anticipatory
vowel changes, a pitch glide and a gentle settling after leaps. These
transition timings are hand-set. Choir members vary in tract length,
tilt, pitch, vibrato, onset, glide and breath level. Each has a separate
breath schedule. Long continuous holds permit a brief pressure
interruption and intake of air. The [stage](../../experiments/cantabile/room.py)
uses the existing distance filtering, interaural delays, reflections
and shared hall. Isolation of a section leaves its seating and
gestures intact.

## The held singer comparison

The source is [VocalSet v1.1](https://zenodo.org/records/1203819),
Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo,
Northwestern University, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See their [ISMIR paper](https://interactiveaudiolab.github.io/assets/papers/wilkins_seetharaman_ismir18.pdf).
We selected isolated vowel exercises, resampled, high-pass filtered,
analyzed and averaged their spectra and pitch movement. We followed
the release’s technique-classification split of 15 training and five
held singers. The anonymous README and split files fix the roles.
A singer identifier is used for splitting, balancing and assessment.
No performer-specific voice is selectable. The listening example uses
new note events, oscillators and room acoustics.

A pilot reserved f3 and m2 from the training population. On those 20
sustained development files the full waveform comparison gave 8.35 dB
generic, 5.73 dB hand-set and 3.93 dB learned. This informed pitch
tracking, the role offsets and the additional light vibrato control.
The final fit used 151,811 stable spectral frames over 739 recordings.
The central 98% of observed training pitches covered MIDI 56.54–78.52
for the upper family and 45.93–66.77 for the lower family.

### Method and coverage

Render 3,120 commands in seven conditions before opening the test
recordings. Each command specifies role, integer MIDI pitch, vowel
and dynamic. A response comes from the actual generated sound. The
first grid retains each waveform hash, relative harmonic levels,
pitch modulation and coverage. The [grader](../../scripts/cantabile_grade.py)
can retrieve cells only. No command receives the target singer’s
measured F0 contour, level, phase, room or timing.

The [analysis](../../experiments/cantabile/analysis.py) estimates F0
in 10 ms steps. Take voiced interiors and reject glides. Compute
harmonic energy every 40 ms with a 64 ms window. The long exercises
can contain several pitches. The nominal pitch used for scoring is
the nearest semitone to a smoothed center. At least four stable
measurements are required per pitch in a recording. The pitch tracker
uses a local lag search for synthetic commands of known pitch.
The target search is blind to pitch. Pitch and register here are
estimates from the signal, with no verified score.

Take median harmonic levels within each pitch group. Normalize their
total power and floor levels at −45 dB. Compare up to 16 harmonics
below 8.5 kHz. Average absolute dB differences over harmonics, then
pitches in a file, then files within a singer and finally singers.
See the [fixed settings](../../benchmarks/cantabile-decision.md) for
all tolerances and missing-case rules. Lower is better. The result
measures relative steady timbre. It leaves out absolute dynamics,
breath quality, transitions, room response and listener judgments.

All 250 held files contributed. There were 56,272 usable spectral
frames and 2,159 pitch groups. No training and held files had identical
audio hashes. No held file or predicted spectrum needed the missing
penalty. The 899 upper-family pitch groups spanned 59–82, and the
1,260 lower-family groups 45–76. Only 32 upper and 29 lower groups
fell outside the corresponding central training ranges. There is
little support for claims about the extreme registers.

### Primary and secondary outcomes

| Real exercises | Files | Groups | Generic | Hand-set | Pooled vowels | Middle timbre | Still | Light | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long pp and forte | 50 | 157 | 8.76 | 5.66 | 6.53 | 5.08 | 4.55 | 4.56 | **4.54** |
| Slow scales | 100 | 1,256 | 8.53 | 6.30 | 6.67 | 5.11 | 4.79 | 4.79 | 4.78 |
| Messa | 25 | 86 | 8.76 | 5.51 | 6.62 | 4.62 | 4.63 | 4.63 | 4.62 |
| Vibrato scales | 25 | 317 | 8.46 | 7.35 | 7.38 | 5.75 | 5.75 | 5.75 | 5.75 |
| Straight tones and scales | 50 | 343 | 8.97 | 6.32 | 7.53 | 5.29 | 5.30 | 5.30 | 5.29 |

On the primary files, the full model improved over the generic voice
50 times, the hand-set vowels 40 times, pooled vowels 47 times and
fixed middle timbre 35 times. The vowel and dynamic effects were
substantially larger than the harmonic-balance effect of disabling
vibrato. Middle timbre and full coincide at velocity 78 by design.
Messa is evaluated at a single nominal level, so the comparison
says nothing about reproducing the swell’s trajectory.

| Primary singer | Role | Generic | Hand-set | Full | Full wins over hand-set, out of 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| f2 | S | 10.53 | 4.94 | 3.86 | 9 |
| f8 | A | 8.21 | 4.73 | 3.52 | 9 |
| m3 | T | 8.79 | 5.56 | 5.90 | 3 |
| m5 | B | 7.54 | 5.96 | 4.32 | 9 |
| m10 | B | 8.74 | 7.13 | 5.10 | 10 |

The fitted instrument reduced mean error on both pp (4.90 to 3.97 dB)
and forte (6.42 to 5.11 dB) relative to the hand-set vowels. Under the
same criterion, choosing the closest vowel among the five predictions
recovered 39/50 vowel labels for the full model and 30/50 for hand-set
resonances. The per-vowel counts for a, e, i, o and u were 8, 8, 9, 6
and 8 out of ten. This is classification by spectral agreement.
Recognition by human listeners remains untested.

### Vibrato

For a stable region of at least one second, detrend the pitch and
measure the peak-equivalent deviation in cents from 4–8 Hz power.
Estimate rate from the spectral peak in that band. The table gives
mean absolute errors. Ordinary tones had 134 usable stretches and
deliberately straight long tones 74. Compare rates only when observed
depth is at least 12 cents and synthesized depth at least 10 cents.
Rate denominators differ, particularly for light vibrato.

| Playing condition | Ordinary depth, cents | Ordinary rate, Hz | Straight depth, cents | Straight rate, Hz |
| --- | ---: | ---: | ---: | ---: |
| Generic | 54.93 | 0.426 (133) | 8.08 | 0.461 (26) |
| Full | 20.90 | 0.385 (133) | 56.19 | 0.285 (26) |
| Light | 57.55 | 0.367 (43) | 8.25 | 0.409 (4) |
| Still | 67.64 | — | 12.27 | — |

The default motion is too wide for a request to sing straight.
Lowering depth helped substantially but did not beat the generic
voice on that subset. With only five independent held performers,
the differences among individuals matter more than the large number
of within-file frames might suggest.

## Reproduce the comparison

The [training download](../../scripts/cantabile_data.py) uses verified
byte ranges of the versioned archive. The ZIP directory has its own
pin. Each member is checked against its CRC and sealed by SHA-256.
We did not download the entire archive or independently recompute its
complete MD5. Training WAVs occupy about 725 MB, held WAVs about
270 MB, with compressed source slices retained locally. Keep all data,
parameters, research logs and generated music outside Git.

After fitting in a clean checkout, use the commands below. The default
bank digest pins the first fit. For a fresh verified fit with a different
digest, pass `--digest` to the listening script or pass the digest as
the second argument to `Cantabile`.

```bash
fit=$(sha256sum runs/cantabile/bank/seal.json | cut -d ' ' -f1)
python -m scripts.cantabile_predict "$fit" --out runs/cantabile/challenge
forecast=$(sha256sum runs/cantabile/challenge/seal.json | cut -d ' ' -f1)
echo "$forecast"
```

Preserve and independently verify the prediction seal before requesting
the five held singers. The grader verifies the original forecast, releases
the held recordings and writes all per-file and per-pitch results to
`outputs/cantabile/grade.json`.

```bash
python -m scripts.cantabile_grade "$forecast" --run runs/cantabile/challenge
python -m pytest -q tests/test_cantabile*.py
```

The [initial protocol](../../benchmarks/cantabile.md) was published at
`08c073c9d24f2cef16758c2eab7a070d685fd8e8`. A score-import test exposed
a field-name error in `Line.from_score` during the first grid computation.
That separate adapter does not participate in rendering the grid.
The first run and its sources are preserved locally. After correcting
`Written.end` to `Written.stop`, a second run reproduced every byte of
the grid and coverage files. Commit `5c67897b4a3af0daf056a7fecc5937ee958a3d89`
published the verified seal before release of any held recording.

With cached training data the five-worker CPU fit took 12.85 s and
produced a 291,693-byte file. Two workers reproduced the bank exactly.
The verified 21,840-signal grid took 140.86 s. The first held download
and grading took 89.75 s. An independent aggregation of the measured
spectra reproduced all 1,750 file-level errors and all nearest-vowel
decisions. Regenerating 672 signals across 96 commands also reproduced
their waveform digests exactly.

The complete audition took 19.31 s on one CPU worker. A standalone replay
with the same software took 7.80 s. The eleven embedded tracks passed
sample-level readback to within 1.6 × 10⁻⁵ after 16-bit encoding. The
isolated choral stems reproduced their full mix within 3 × 10⁻⁶.
Playback, seeking, rearticulation, part isolation and choir-size
switching were exercised in Chromium at desktop and phone widths.

| First records | SHA-256 |
| --- | --- |
| Training seal | `d1595471e11e51fffb2ba7b6fd0e01df0ee92986061447762904e54f87dbbf7f` |
| Fitted voice | `ce168a9b956f5c22a0c665b5d38c302d4af989ad555a1abce20ac95e04ea5bdb` |
| Fit seal | `4444974807005c7d0aee139341cdd3340be6de49caf559c9279760435e34410a` |
| Response grid | `db3201faa869b4098af9d41ce58654581b998609577a70275955fad0e5171fa5` |
| Verified grid seal | `5a82c9ede1bd035a11d250f258775dfcd3a4dbdf8f044f0d0f0a67fa77efda03` |
| Held recording seal | `ee29860c78238f657e6aacf1ac27349f4976f29cf255be3c7f130912c6041e78` |
| Grade | `0ee2edd32baba07788144f3e72125ea99cc2567b981f47f3ff43ffc7c0d98f45` |
| Ensemble WAV | `c5a4b6b9c4d5a57f4bd2fcaec069cff11dc5134025699307bc857a2b7b62dfd4` |
| Listening page | `73049b8aa3b1122eaf7806c8207ff813aaed6d8420219239d5951113fa58a90d` |
