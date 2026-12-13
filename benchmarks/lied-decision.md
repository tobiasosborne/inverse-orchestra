# Winterreise operating points

Retain the [prior protocol](lied.md), including the exact split by song
and its frame and note criteria. The [machine-readable lock](lied-decision.json)
pins the learning set, all fitted models, the playback manifest and all
cuts. Developer inspection of the learning and development partitions
informed these choices. Test recordings and annotations stay closed
until their respective releases.

## Sources and access

Use the versioned [Schubert Winterreise Dataset](https://zenodo.org/records/10839767)
archive identified in the protocol. The ZIP central directory starting
at byte 517123998 and ending at exclusive byte 517380038 has SHA-256
`04e6fbef76ad713326f99a2125476eee64eff7cfd96a2478c9b2129eb97719e8`.
Read only requested entries using HTTP byte ranges. Verify each member
against that pinned index with the ZIP reader and seal the exact local
files with SHA-256. A digest of the complete archive has not been
computed locally. Keep all data, fitted parameters and audio outside Git.

The two recordings are Gerhard Hüsch and Hanns-Udo Müller (HU33), and
Randall Scarlata and Jeremy Denk (SC06), the latter published by the
Isabella Stewart Gardner Museum, Boston. See the [dataset paper](https://doi.org/10.1145/3429743)
and [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Do not
redistribute modified recordings. The starting models also carry the
[separate source conditions](singing.md) of the noncommercial singing
study. Keep their use here local and noncommercial.

Interpret the audio-note CSV field `instrument` literally. Treat
`pitch` as concert MIDI and `start` and `end` as seconds. Apply no clock,
pitch, key or tuning adjustment from any reference. If an annotated
voice overlaps a simultaneous piano note at the same pitch, report
the fraction of those vocal frames recovered as an additional diagnostic.
Compute the corresponding fraction on the remaining vocal frames.

## Models

Train for 26 epochs with batches of sixteen randomly sampled 8 s
passages from the thirteen training songs. Use the same time and pitch
transform for waveform and targets. Draw transpositions from −4 to +6
semitones inclusive with an additional ±17 cents of continuous variation.
Vary noise and spectral tilt. Use only anonymous signal samples to
compute features. A long and short harmonic spectrum and a measure of
attack strength supplement the original reader's pitch-time features.
Predict voice presence and nominal pitch, a vocal attack distribution
and keyboard activity. Train with frame supervision, a local attack
target, connectionist temporal classification (CTC) on the sung note
sequence, and a binary loss on piano notes.

Initialize the three feature encoders from the existing 158, 241 and
763 fits respectively, with training seeds 743, 353 and 882. Select one
epoch per fit by development pitch F1 plus 0.17 times onset F1 and 0.10
times onset-and-offset F1. The epoch selection decoder uses silence bias
0.45. No development data enter gradient updates. Hold fixed the selected
parameters of each model. Average posterior probabilities with equal
weight, using 8 s windows overlapping by 4 s with reduced weight at
their edges. The last window ends at the recording boundary.

**The primary system is `adapted`.** Decode the highest-scoring path
through silence and pitched holds of at least three frames. The score
combines frame log probabilities and the evidence for an attack
at a transition. A sufficiently likely new attack can begin another
note of the current pitch. The full model's silence bias maximizes
the development criterion above minus 0.35 times the excess piano-only
false alarm rate above 0.07. The grid was 0, 0.30, 0.45, 0.60, 0.75,
0.90, 1.20 and 1.50. Select 0.75. The other fixed settings are a pitch
entry cost capped at 6, an attack log-ratio multiplier of 4 and cut of
0.12, an exit cost of 4 and five-frame peak neighborhoods.

## Simultaneous controls

| Name | One forecast per waveform |
| --- | --- |
| `original` | Unchanged three-reader ensemble and threshold 0.70 |
| `calibrated` | Same frame output and development threshold 0.25 |
| `smooth` | Confidence-weighted nominal pitch vote using Gaussian widths of 0.72 semitones and six frames, smoothed activity threshold 0.45 |
| `frames` | Adapted frame winner at activity threshold 0.5 |
| `path` | Adapted path without onset bonuses or repeated attacks |
| `single` | First adapted model with the primary decoder |
| `noctc` | First model training run repeated without CTC |
| `nopiano` | First model training run repeated without piano supervision |
| `cold` | Same reader architecture trained from scratch |
| `adapted` | Full ensemble and primary decoder |

Select the two original-reader recalibrations by development macro pitch
F1 with thresholds from 0.05 to 0.95 in steps of 0.05. Smoothed widths
in frames were 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9 and 10. For the
four frame methods first score the indicated frame track, then apply
a three-frame median filter to the gated pitch, round to semitones,
group, and discard one-frame runs for scoring notes. Other methods
use the same path decoder as the primary. Keep two additional fits on
one performer at a time for development diagnostics only. Use both
performances in all Winterreise training for the test methods.

After committing the code and decisions, fetch the fourteen sealed-off
audio files. Run all methods on all fourteen, using a fresh process
and SHA-256 names only. Check frame counts, valid note intervals,
method inventory, digests and agreement of path outputs before releasing
annotations. Use 32-bit inference on the shared CUDA device. Publish the
forecast seal before access to test labels. There is one first forecast
per method. Every comparison to the labels is retained even if an
ablation wins.

The planned listening example uses song 17 from development. It begins
with repetitions at the same pitch. Render new wordless tones from the
inferred notes. Any reference-driven accompaniment or annotation display
must be visibly identified and separate from inference.
