# The sound after a stroke

## Prior decisions

Can an orchestra learned from isolated **single hits** predict a different
pitch, a different level and a second collection of real timpani? Can the
same drum sustain a convincing roll made from new strokes? Test the current
procedural performance fallback against newly measured instruments. Fit
from public, isolated notes only. Use no music benchmark, target passage,
mixture annotation or previously held evaluation material for training.
Do not place samples, fitted banks or rendered audio in Git.

Use the CC0 releases of [VCSL](https://versilian-studios.com/vcsl/) and
[VSCO 2 Community Edition](https://versilian-studios.com/vsco-community/),
both by Versilian Studios. The former incorporates some of the latter's
recordings. Do not mix the two sources for the same instrument. The
evaluation is by recording set. A different named set does not establish
a different human player, mallet or room.

## Splits

- **Timpani.** Use VCSL Timpani 2. Its full patch assigns chromatic keys
  in file order irrespective of actual tuning. Estimate a nominal pitch
  for each drum setting by inspecting only the middle hit, round robin 1.
  These 34 pitch probes are excluded from both fitting and evaluation. Use
  broad modal spacing and chromatic order as well as loudest peaks. Omit
  1A and 7F, which have unclear pitch. Withhold every remaining performance
  of nominal MIDI 40, 44, 48, 52 and 56. This is the primary pitch test.
  For other pitches, fit both repetitions of velocities v2 and v5. Hold
  out all middle-dynamic v3 second repetitions. Nominal MIDI velocities
  are 44, 80 and 116 for the three layers. These are development tests.
- **Second timpani set.** Reserve all 30 hits and ten real rolls from
  VCSL Timpani 1 until after the first predictions are frozen. Use the
  published pitch centers and layer order. Do not supply their measured
  tuning, attack time, room, phase, waveform or roll timing to the model.
  The roll baseline repeats procedural fallback strikes at the same times.
- **Harp.** Fit VCSL Concert Harp except entire pitches 35, 48, 59, 72,
  86 and 98. Reserve all 58 Folk Harp recordings as a separate transfer
  test. Use MIDI velocities 62 and 104 for the low and high layers.
  Transfer here includes a change of instrument type.
- **Piccolo.** VSCO 2 CE has only five sustained and five short notes.
  The pitch labels sound an octave higher than written. Withhold G5
  and A#5 by filename, including both articulations. Supply middle
  velocity throughout. Treat this as a feasibility check only.
- **Additional percussion.** Use VCSL Bass Drum 1, Modern Snare Drum 1
  with snares on, and ordinary hits of Clash Cymbals 1. Within each
  velocity keep the first file for fitting, the second for evaluation.

## Measurement

Reserve held recordings as opaque, hash-checked files until the model and
all predictions, including the fallback and controls, are saved. No parameters
can be selected using those grades without recording a new development study.

Compare waveforms synthesized from the same nominal pitch, duration and
velocity. Use unit-length spectra of RMS band magnitudes with semitone-spaced
centers and smooth overlap. Rate the attack separately from the note body.
The primary outcome is mean squared distance between the unit body vectors,
lower is better. Compare relative decay in dB using subsequent time windows
against the first 100 ms. Report counts and failures. Analyze short piccolo
notes at the attack only. Inspect the effect of removing inharmonicity,
dynamic response and measured decay separately on the timpani.

Use a new miniature to compare the sound in context. Keep the notes, roll
pulses, clock, seating and hall fixed, and match overall level for audition.
Verify repeatability from the small parameter files without opening any
source audio. A listening preference requires actual human trials.
