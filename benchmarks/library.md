# A playable orchestra from isolated notes

## Decision and information budget

Can a pitch- and dynamics-dependent source and resonance model predict the sound of
an unrecorded note, and does it distinguish instruments in a different
collection? Compare models of the **same** real notes. Success on the first
question requires lower mean sustain harmonic error in dB than the mean, nearest
and local models on withheld pitch classes. For transfer, ask separately whether
the combined model beats these three on the TinySOL dB metric and on instrument
identification given pitch. Report failures, especially out of range. Keep
the existing transcription defaults. Correct isolated-note identification
alone cannot validate an orchestral score reader.

The model gets an instrument name, concert MIDI pitch and nominal dynamic to
predict a spectrum. No target pitch deviation, level, player, string choice,
timing or audio is supplied at prediction. The identification exercise gets an
isolated spectrum and a known concert pitch, without a dynamic or instrument.
The analyst can check source quality, scale segmentation, pitch labels and
missing notes on the fit material. These are grouped cross-validation tests
on development material. The two transfer panels remain sealed until predictions
are frozen. Acquisition and hashing of unopened files are allowed. No music
scores, chamber test metadata or Mahler material are involved.

## Sources

- Learn on Lawrence Fritts' [University of Iowa Musical Instrument Samples](https://theremin.music.uiowa.edu/MIS.html).
  Use the 2012 mono 16/44.1 bowed string archives for violin, viola, cello and
  double bass. Include every string position. Use the original scales for
  flute with vibrato, oboe, B-flat clarinet, bassoon, horn, B-flat trumpet
  without vibrato, tenor trombone and tuba. The three dynamic anchors are pp,
  mf and ff. Use concert pitches, including for transposing instruments.
  The [oboe](oboe.md) was a prior development set. Other Iowa performances
  may have appeared in earlier work. Fit separate pizzicato voices on the
  2012 plucked archives for listening only. Never pool them into the bowed test.
- External panel one uses **all** available original pre-2012 Iowa mf arco
  scale files across the four strings. The musicians differ from the 2012
  set. Recording chain and instrument may also change.
- External panel two uses [TinySOL v6.0](https://zenodo.org/records/3685367)
  by Carmine-Emanuele Cella, Daniele Ghisi, Vincent Lostanlen, Fabien Lévy,
  Joshua Fineberg and Yan Maresz ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
  The source archive MD5 is `36030a7fe389da86c3419e5ee48e3b7f`, the metadata
  MD5 is `a86c9bb115f69e61f2f25872e397fc4a`. Use all five published folds
  for evaluation only. Keep the 12 matching instruments, excluding accordion
  and saxophone. Include the C trumpet against our B-flat instrument and bass
  tuba against tuba. Keep natural audio only (final filename tag `N`),
  excluding digital pitch corrections and resampling. Retain all takes and
  string positions. Use the supplied concert pitch. Map pp, p, mf, f and ff
  to velocity 44, 62, 80, 98 and 116 respectively. Report fold results in
  addition to the full panel. No TinySOL training or model selection.

## Folds and controls

For each instrument fit on the complement of each test below. No repetition,
string or phase of a held note can enter its fit.

1. Withhold each pitch class in all octaves and dynamics in turn. Concatenate
   the 12 out-of-fold predictions before computing the instrument mean.
2. Withhold the bottom six and top six semitones of the observed range in
   separate fits. Include missing pitch positions in the six-semitone width.
3. Withhold each complete dynamic in turn.
4. For the transfer panels train on all primary Iowa notes and precompute
   predictions over a full concert pitch and dynamic grid, including pitches
   outside each observed range. Never adjust the grid using the panels.

Predict both attack and sustain, from the same training rows for every arm.

| Model | Evidence |
| --- | --- |
| Mean | One log amplitude per partial |
| Nearest | Nearest recorded pitch and dynamic, one dynamic step worth three semitones |
| Local | Gaussian smoothing in pitch and dynamic, compressed amplitudes |
| No resonance | Partial-specific smooth pitch and dynamic response only |
| No dynamics | Pitch response plus resonances at absolute frequencies |
| Combined | Pitch and dynamic response plus resonances at absolute frequencies |

Save the first predictions, source and model digests before grading. Log
settings, code hashes, missing files, drop counts and resource use. If a
parsing repair is needed after opening a transfer panel, document it and
keep the frozen predictions. A model change informed by these results is
development and needs another holdout.

## Grading

- For each note and phase, compare the first 32 harmonic magnitudes below
  10.6 kHz. Normalize each compared vector to unit Euclidean norm. Average
  the absolute error of `20 log10(amplitude)`, floored at −60 dB. Also report
  the sum of squared amplitude differences between unit vectors, emphasizing
  strong partials. Lower is better. Average harmonics within notes for dB,
  notes within instruments, then instruments equally. Report attack and
  sustain separately. The primary metric is sustain dB error.
- Test instrument recognition on TinySOL with all 12 instruments eligible
  for every pitch. Use the closest sustain template by squared distance
  of unit amplitude vectors, with **mf fixed for every candidate**. No range
  veto, training frequency prior or target dynamic. Report top-1 accuracy
  macro-averaged by instrument, per-instrument results and confusions.
  This test assumes one isolated, pitched tone. It does not measure source
  separation, onset detection or transcription.
- Listening is separate. Render an original phrase, matched controls and a
  player substitution from frozen parameters. Verify identical replay and
  unchanged dry parts. No recorded sample, target phase or measured target
  gestures are allowed at playback. A preference claim needs human trials.
