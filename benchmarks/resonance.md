# Which instrument owns a peak?

The [Beethoven Symphony Excerpt Dataset](https://zenodo.org/records/20344500)
by Berendes, Saha, Maman, Arifi-Müller and Müller is exposed development
material. Use the same real 440 Hz waveforms and original Dettato candidate
arrays as the historical section decoder. Train on excerpts 01–10, choose
settings on 11–12 and hold 13–20 apart until all variants are frozen.
Group four takes of the same passage together. Keep the recordings, fitted
weights and predictions local.

## Question

Can a measured [instrument library](../docs/research/library.md) add evidence
for a section, including a second simultaneous section on the same pitch?
A harmonic shared with another sounding pitch is weak evidence. Test whether
subtracting a local estimate of the other notes and observing the motion and
stereo properties of the remaining peaks helps. Compare each addition to
using the same detector scores without that information.

## Controls

1. Preserve all original candidate times, pitches and attack scores.
   Keep the decoder's original timing and de-duplication rules. Compare
   original section scores to a pitch and duration prior, a waveform-only
   classifier and a learned combination. The detector-only combination
   receives the same detector context and training budget. Learn combinations
   from detector scores fitted with the corresponding training passages
   excluded. Use the same deployed first-level fit for every evaluation take.
2. Compare neutral calibration with a model of tuning, spectral colour,
   channel balance and width from the beginning of the recording. Mismatch
   substitutes the same estimate from a different training recording, assigned
   by a fixed rotation. No calibration uses a reference, inferred section label
   or passage identifier. Report full recordings and attacks from the second
   half, outside the initial calibration interval.
3. Measure what a change of secondary threshold buys separately from changing
   the evidence. Include a conservative alternative that can defer to the
   original decoder. Do not equate pitch-only matches with section recovery.

## Metrics and release

- Primary measure is pooled section onset F1, one-to-one at 100 ms and exact
  concert MIDI pitch. Count doublings separately. Also report pitch onset F1,
  changes in precision and recall and paired differences by passage.
- For candidate top-1, assign each annotation to one nearby proposal as in
  `orchestra.train.targets` and count a hit when any supported section is
  top-ranked. Record single-section and multi-section candidate counts.
  For multi-section targets, measure how often two distinct true sections are
  among the first two choices. This diagnostic ignores detection errors.
- Score the historical panel only after preserving an immutable manifest of
  sources, observed waveforms, detector caches, fitted parameters and first
  predictions for all named variants. No reference labels, score timings,
  work identifiers or lookup of test-specific parameters enter inference.
  Report calibration only as supported if correct beats both shared and
  mismatched on the disjoint diagnostic. A candidate for the production
  decoder needs fresh written-score evidence.
