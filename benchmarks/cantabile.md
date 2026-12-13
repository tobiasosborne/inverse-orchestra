# A wordless solo line and four sections

## Material and separation

Use [VocalSet v1.1](https://zenodo.org/records/1203819), Julia Wilkins,
Prem Seetharaman, Alison Wahl and Bryan Pardo, Northwestern University.
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use only
vowels, with no lyric material. Credit the source and document the
analysis and synthesis. Keep all recordings, fitted parameters, audio,
generated scores and local experimental outputs outside Git.

The published MD5 of `VocalSet11.zip` is
`0c09396242f946e7111ad7d8fc649b81`. The SHA-256 of its central directory
including the ZIP terminator, byte offsets 2076682133 to 2077243579
with exclusive upper bound, is
`e156fbb55169d8a21ac6e2346a51e0ecf4de3d2074469b24f3a6c325e77ddd44`.
The release index and the anonymous README and technique split files
were read before this protocol. No recordings have been opened.
Acquire selected entries by HTTP ranges, verify ZIP CRCs against this
index, and seal the local files by SHA-256.

Use the published technique-classification split, keeping all takes of a
performer together. The keys below are archive codes. Use them only
for grouping, selecting a broad role from the anonymous README, and
assessment. Never condition synthesis on the identity of a singer.

| Group | Singers |
| --- | --- |
| Training | f1, f3, f4, f5, f6, f7, f9, m1, m2, m4, m6, m7, m8, m9, m11 |
| Held until forecasts are sealed | f2, f8, m3, m5, m10 |

Use ordinary named WAV files with explicit final `_a`, `_e`, `_i`, `_o`,
or `_u` vowel tags. Take long tones in pp, forte, straight and messa,
and scales in slow piano, slow forte, straight and vibrato. Omit
numbered duplicates and missing vowel tags. This gives 739 recordings
in training and 250 held. Some training exercises are missing for f4.
For internal development, reserve f3 and m2 from any pilot fits before
refitting on all 15 training singers.

Pool upper voices across sopranos, mezzo-sopranos and countertenor,
and lower voices across tenors, baritones and basses. A voice role may
affect the synthetic tract length or gestures. Assign the held roles
S, A, T, B, B in the order above. No single-performer model will be
exported. No source phases, samples, exact pitch contours or impulse
responses belong in the playback model.

## Evaluation

Make the first forecasts before releasing the held recordings. Generate
a grid of note commands covering every integer MIDI pitch from 33 to 84,
each vowel and role, with the nominal playing levels specified in the
final settings. Seal the playback parameters, forecasts, implementation
and exact scoring choices before opening test audio. The grader may
estimate nominal pitch from a recording to select a cell of the
already frozen grid. It cannot change a prediction or pass a measured
pitch trajectory, dynamics, duration, room, phase or timbre into the
renderer. There is no independent note ledger for these files.

**Primary check.** Predict the steady harmonic balance of the five
unseen singers on every long pp and forte exercise, 50 files in all.
Align the harmonics to the local fundamental and score normalized
amplitude error in dB, with a stated floor, partial limit and voiced
support rule. Use equal weight per recording within singer, then equal
weight per singer. Lower is better. Report coverage and failures,
including any tracks that cannot be measured. Report slow scales as
a separate register test, and other techniques separately. Check
vibrato depth and rate on usable long, stable regions with an explicit
straight-tone control. A good spectral score alone cannot establish
the realism of a transition, breathing pattern, choir or performance.

Compare the new instrument with the existing generic performance
`Voice`, a fixed source-filter model with vowel-specific resonances,
the measured model with pooled vowels, and a model that keeps the
middle dynamic timbre at soft and loud levels. Test on a new original
piece with matched vocal lines, an explicit legato control, independent
section timing, note-event readback and a source-free replay. No
listener preference claim will be made without human trials.
