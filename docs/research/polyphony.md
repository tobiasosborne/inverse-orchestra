# Listening for repeated notes and doubling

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
