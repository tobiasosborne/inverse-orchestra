# Frozen choices for the historical Beethoven panel

Follow the [measurement protocol](resonance.md). This is an exposed corpus.
The two development passages favored the neutral calibration in combination
with detector context. They disagreed about relabeling the leading section
and indicated that the first model discarded rare trombone and timpani hits.

- Primary variant is `fusion_shared`. Keep the original .36 attack and .44
  secondary section thresholds. Compare section onset F1 with `original`,
  the matched `control` using detector context only, and the simpler
  `plain_shared` adding ten unmasked harmonic magnitudes. Also report
  the separate body and template variants. Keep the highest original
  section beyond the first twelve eligible under the existing decoding rules.
- In every detector combination, retain the original trombone and timpani
  scores. The fit has no trombone positives and the measured library has
  no timpani. Pure pitch and waveform predictions receive neither fallback.
- The guard keeps the original scores on any proposed change of leading
  section unless the lead over the runner-up grows by at least .10. Compare
  this variant separately. Also record top-1 for proposed durations of
  at least 350 ms. Compare two correct choices among multi-section targets.
- Doubling thresholds .20, .28, .36 and .55 are diagnostics. Compare them
  on the same attacks for all methods. Keep the primary threshold fixed.
- Use the first third of each recording, capped at eight seconds, to estimate
  a profile. Mismatch rotates the sorted list of training profiles by 19 places
  and takes one per target recording in sequence. Compare neutral, self and
  mismatch among all attacks and among onsets in the second half.
- Compute 95% paired percentile intervals on differences in pooled section
  F1 using 20,000 bootstrap samples of the eight passages. Four performances
  of one excerpt form a unit. The limited number of passages and repeated use
  of BSED make these intervals descriptive.
