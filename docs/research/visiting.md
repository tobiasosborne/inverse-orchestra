# A visiting orchestra

## Decisions before the held passages

The [protocol](../../benchmarks/visiting.md) at
`e0b21fcc0b4eec02eb19a75aa69ecac58d6c0f7e` fixes the four sources,
calibration intervals, guarded development and reserved intervals,
and the primary outcome. All four earlier acoustic transcriptions had
access to their **whole input recordings**. Only this study’s new
profile fitting is separated from the reserved pressure measurements.
The test concerns sound rendering with a fixed, imperfect performance
ledger. It cannot establish independent transcription accuracy.

The [fitter](../../scripts/visiting_fit.py) used 120 s of Amsterdam
and 144 s of DuPage at the start of *Urlicht*. Development used only
the two specified middle regions. The formal development comparison
uses their five complete 12 s blocks. Pilot work also compared complete
development spans. There are two ensembles and recording chains, with
no separation of the real venue, microphones, performers or source
formats. A fitted decay time is a choice within a synthetic hall model.

### Portable settings

Each JSON profile is under 1 kB and contains only 22 numeric controls.
The schema rejects extra data. No stored notes, waveforms, impulse
responses, time curves, phase observations or spectral residuals
participate in playing another score.

1. Estimate a circular tuning offset from spectral peaks. Use coarse
   pitch-modulation estimates from sustained, tentatively sung
   intervals. Keep a single bounded rate and depth multiplier for
   the generic [Cantabile alto](cantabile.md). The fit has no words,
   singer identity, vowel sequence or performer-specific voice model.
2. Synthesize the recovered instrumental attacks with
   [Colours](colours.md), a fixed player seed and the performance
   engine. Use the same rounded vowel for all recovered solo notes.
   Group direct stereo output into upper strings, lower strings,
   woodwinds, brass, solo and other instruments. The calibration and
   measurement renders use the solo preset, one player per estimated
   desk. Each measured passage has four seconds of synthetic preroll.
3. Fit relative gain and a 1240 Hz shelf for each group, plus four
   broad recording filters at 185, 480, 1760 and 3980 Hz. The robust
   surrogate combines group powers, with 200 ms analysis frames
   averaged in fours. It penalizes squared control magnitudes. Limit
   relative gains to ±5 dB and shelf contrasts to ±4 dB. The unused
   sixth group retains neutral settings.
4. Choose one synthetic room from five paired settings of midband
   decay in seconds and late amplitude. The pairs are (0.95, 0.20),
   (1.35, 0.46), (1.75, 0.36), (2.15, 0.62) and (2.80, 0.90).
   Rank actual waveform errors on the opening, adding the primary
   loss to 0.25 times the color error, 0.20 times the dynamics error
   and 0.18 times the texture error. Refit the balance in that hall
   with 0.6 times the initial regularization. Fit the stereo side
   gain separately, preserving the mid channel. Use the full
   waveforms, including phase interference, in evaluation.
5. The same fitter with neutral players and fixed section gains
   and tilts produces the independent studio-only control. Refit
   section and recording settings on alternating 12 s opening
   intervals as a stability check, retaining the chosen gestures and
   room. No split-specific controls are applied at playback.

The [primary system](../../experiments/visiting/variants.py) is
`full`. Compare it with neutral, shared and opposite profiles. Shared
means the arithmetic mean of corresponding controls. Apply the recorder
alone, the studio alone, a separately fitted studio and the ensemble
alone. Cross the studio of one with the players of the other in both
directions. Separately omit the hall, revert to the neutral hall,
disable recording equalization, reset section balance and tilt, and
reset the aggregate performance gestures. All fifteen conditions use
the same absolute note timings. The variants are fixed even if the
primary system loses.

### Diagnostics

Alongside the primary mono quarter-octave dB error, report the
150–4800 Hz color error after normalizing each frame’s in-band energy.
Measure dynamics by the mean absolute deviation between independently
normalized 75–9600 Hz energy contours in dB. Texture measures the
absolute difference in their standard deviations after removing a
seven-frame moving average. Stereo error compares side-to-mid ratios
in dB. Tuning compares circular pitch offsets in cents. These are
diagnostics, with no phase alignment or listener preference implied.

For additional context, estimate median modulation rate and depth in
each *Urlicht* mix from accepted, fully contained vocal proposals.
Counts can differ sharply when other instruments obscure the candidate.
These values describe motion detected in the mixture. Keep the counts
and do not score them as isolated-vocal ground truth.

### Development and hashes

The paired development mean was 11.206 dB for neutral settings, 10.456
for shared settings, 11.253 for the opposite profile, 10.471 for a
separate studio-only fit and 10.113 for the full system. Amsterdam
favored the shared profile over the specific one, 9.460 versus 9.683.
DuPage favored the specific one, 10.543 versus 11.452. Trial gain
expansion worsened development loss on both recordings. A further
per-section dynamics experiment brought little benefit, so neither
is in the final model. Repeating the fit with the stability diagnostics
reproduced the four portable settings files exactly.

| Artifact | SHA-256 |
| --- | --- |
| Fit seal | `07b632a9daac1c59e62546b83b6660eeb6202ec5821ef43711b83bcc7876b7fa` |
| Amsterdam profile | `bd80b953d5ca2683c1f406f5818ae600bf527d9cc66f785161e9ec3bab446807` |
| DuPage profile | `ec6f7d02749da3a6f9838e4acec0a3e53d9a6789295a5364bdfae3d8d9120eec` |
| Amsterdam studio-only fit | `abfb383c6c6553489fe7343622f889dc5bbf7cf03fdbf265941c13f6460bc557` |
| DuPage studio-only fit | `e6aba172e2e9309819ddab21941053ebec21e773fd3dd7f64fd3eb5c87ae05b5` |
| Development waveform seal | `d97d14f6b044c20e52ded19657692043670e22ecb4d21a2083c9e7a7c71ae391` |
| Development grade | `e33ae7dcaf8933a27406ddbdb34d578e56727d54021e3b0e0b15053f51f4b824` |

## Forecast release

Before measuring any reserved interval, commit
`d7c3da6791f77334b96904a38ba03e60ffa2e269` fixed the fit, code and
decisions. The [forecast process](../../scripts/visiting_predict.py)
then synthesized all 15 conditions for each of the 25 reserved blocks.
The audit checked every stereo array for its 288,000-sample length,
finite and non-silent output and its little-endian float32 SHA-256.
All 375 waveforms passed. Retain the complete first forecasts and
grade every condition.

| Local record | SHA-256 |
| --- | --- |
| `outputs/visiting/first/freeze.json` | `c7d7dcf424f5c9b02e44f4eda1bdf773cab30ec01899096dcc708d0e383a15c1` |
| `outputs/visiting/first/waves.json` | `8c80de5c744598e7a1f5ce83da1851f6c6b1b676d7e9edea826f3d75276d4f96` |
| `outputs/visiting/first/seal.json` | `1dff34c39db72cda9f67a47d74537f180bb597c1d91f1219929ab14172d01cb8` |
