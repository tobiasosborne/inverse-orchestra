# Cantabile model and waveform decisions

Retain the [prior protocol](cantabile.md) and its VocalSet v1.1 singer
split. The training seal is
`d1595471e11e51fffb2ba7b6fd0e01df0ee92986061447762904e54f87dbbf7f`.
The first pilot used the 639 files from the 13 training singers other
than f3 and m2. These two singers supplied the development comparison.
The pitch tracking and role offsets were refined on development data.
The definitive fit uses all 739 files from the 15 declared training
singers. No held audio has been released.

| Training artifact | SHA-256 |
| --- | --- |
| `runs/cantabile/bank/voice.npz` | `ce168a9b956f5c22a0c665b5d38c302d4af989ad555a1abce20ac95e04ea5bdb` |
| `runs/cantabile/bank/seal.json` | `4444974807005c7d0aee139341cdd3340be6de49caf559c9279760435e34410a` |

## Fixed commands

Render all 3,120 combinations of role S/A/T/B, pitches 33 through 84
in concert MIDI, vowels a/e/i/o/u and velocities 48, 78 and 108.
Use 24 kHz, A4 = 440 Hz, a 2.2 s dry hold and seed 731. Retain the
SHA-256 of every generated little-endian float32 waveform as well as
its measured response. The grader may only select among these responses.
The primary comparison uses the full model against the fixed vowel
resonances. Include all controls even when they win.

| Condition | Change |
| --- | --- |
| generic | The performance engine’s generic Voice fallback at the commanded pitch and velocity |
| fixed | Hand-set vowel resonances and a pressure spectrum with dynamic tilt. Keep the new carrier, breath and pitch gestures |
| pooled | Average the fitted log-amplitude surfaces over all five vowels |
| middle | Keep measured timbre at velocity 78. Preserve the requested level and movement |
| still | Disable vibrato, pitch settling and small fluctuations |
| light | Multiply vibrato depth by 0.15 for a deliberately straight tone |
| full | All measured timbre and movement controls, no player-specific offsets |

Use pp and slow piano at 48, forte and slow forte at 108, and
straight, vibrato and messa at 78. A single level for messa omits its
intended swell. Long exercises may include several pitches.

## Measurement

Measure the sound produced by each renderer over 0.18–2.10 s. Use a
60 ms, normalized, window-corrected autocorrelation at 12 kHz in 10 ms
steps. On a synthetic command, constrain the lag search to within 2.6
semitones of that command. Hold no such label for a recording. This
removes octave selection errors observed on some synthetic controls in
development. Accept active frames with autocorrelation at least 0.47,
RMS above 5.5% of the 95th-percentile RMS, and plausible range. Use
local median pitch and pitch variation to exclude jumps and outliers.
Use the same [analysis functions](../experiments/cantabile/analysis.py)
for fitting and measurement.

Measure harmonic power every 40 ms with a 64 ms Hann window. Integrate
within the smaller of 0.46 times the local fundamental and 25 Hz plus
1.9% of the harmonic frequency. Take the median level of each harmonic
over stable frames. For real recordings, group by nearest MIDI pitch
using a smoothed pitch center. Require at least four stable measurements
per pitch. Compare the first 16 harmonics or as many as fit below 8.5 kHz.
Normalize their total power to one and floor levels at −45 dB. Use mean
absolute dB difference across harmonics, then mean across measured
pitches in each file. A missing prediction or an entirely unmeasurable
file incurs 45 dB error. Report those cases. Average files within singer
and give each singer equal weight. The dominant criterion is the
50 long pp/forte exercises from the five unheard singers. Secondary
panels cover slow scales, messa, vibrato scales and straight exercises.

As a diagnostic, choose the vowel giving the lowest harmonic error for
each primary file at its observed pitches and nominal level. Compare full
and fixed responses. This is classification by fit to templates. It is
not a test of listener recognition. Report exact waveform duplicates
across the train/test boundary if any occur.

On long tones, measure periodic pitch movement over stretches of at least
one second with stable pitch centers and at least 75% usable frames.
Compute peak-equivalent modulation in cents from detrended power
between 4 and 8 Hz and rate from the spectral peak in that interval.
Report mean absolute differences over available stretches. Only compare
rates when observed depth is at least 12 cents and synthesized depth
at least 10 cents, with denominators reported. Separate the pp/forte
panel from deliberately straight long tones. There is no measured
vibrato target for the choir, nor a reference for the original piece.
