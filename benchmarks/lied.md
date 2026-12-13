# Singing over a real accompaniment

## Question and material

Can a dominant singing voice be separated from an accompanying piano,
including places where they play the same notes? Can we recover the
singer's attacks and stable pitches on unheard songs?

Use the two complete audio performances and their semi-automatic
audio-note annotations in [Schubert Winterreise Dataset v2.1](https://zenodo.org/records/10839767),
DOI 10.5281/zenodo.10839767. The published MD5 of
`Schubert_Winterreise_Dataset_v2-1.zip` is
`591c377c6d3db522fd159b8b70180978`. Use the versioned Zenodo source,
retain checksums and verify archive entries. If using a local full ZIP,
verify the published checksum and save its SHA-256. Keep unreleased
entries opaque. Ignore lyrics, MIDI, sheet music, harmony, measure
positions, structure, key and all other reference material.

Credit to Christof Weiß, Frank Zalkow, Vlora Arifi-Müller, Meinard Müller,
Hendrik Vincent Koops, Anja Volk and Harald G. Grohganz. See
[Schubert Winterreise Dataset: A Multimodal Scenario for Music Analysis](https://doi.org/10.1145/3429743).
The dataset is published under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
The performance by baritone Randall Scarlata and pianist Jeremy Denk
(SC06) was published by the Isabella Stewart Gardner Museum, Boston,
under the same license. Respect the deposit's instruction against
redistributing modified audio. Keep all recordings and derivatives local.
The listening example will use fresh synthesis from inferred notes.

## Split by composition

Use song numbers 1 through 24 in ascending order of the SHA-256 digest
of the UTF-8 string `lied-2026-{n:02}`, with n as two decimal digits.
Take 13 for fitting, four for selection and the last seven for testing.
Use both renditions within each split.

| Use | Songs | Recordings |
| --- | --- | ---: |
| Fit | 01, 02, 04, 05, 08, 10, 12, 13, 14, 19, 20, 21, 24 | 26 |
| Development | 09, 16, 17, 18 | 8 |
| Test | 03, 06, 07, 11, 15, 22, 23 | 14 |

The two recording conditions and performers recur across splits. This
tests new compositions within a single cycle. It cannot establish
transfer to new singers, new recording settings or orchestral backing.

## Release order

1. Publish this protocol before acquiring target material. Use only fit
   and development recordings and their audio-note labels during model
   development. Keep development songs out of parameter training.
2. Select all model settings, operating points, decoders, controls and
   label interpretation using those splits alone. Publish the exact
   code revision, fitted weight hashes and decisions before opening any
   test recording. Preserve a checksum manifest of the inputs.
3. Extract only test audio. The inference API receives anonymous audio
   samples and sample rate. Hashes may identify a cache or output.
   No file name, work, performance, order, roster, score, key, time
   annotation or external timing hint may condition a prediction.
   Process each recording independently from beginning to end.
4. Save all methods' first predictions, with fixed commands and hashes
   of input bytes, code and weights. Publish the prediction seal
   before opening any test annotations. Keep original results and
   failures permanently. Treat all changes after release as development.

## Controls and outcomes

Use the original [singing ensemble](singing-decision.md) as the fixed
control. Its three weight digests and thresholds are pinned by
`runs/singing/cuts/calibration.json`, SHA-256
`de2e752b5e073185ed3d0f9d025f3dbed1d81eb4a7b41d9a58352a345a607be8`.
Keep its original 0.70 cut, 16 kHz mono input, 8 s overlapping windows,
mean posterior and refinement method. Also compare against development
recalibration of the original ensemble. Provide an explicit note decoder
for those frame predictions, since the original reader outputs regions.
Test the effect of adapting to piano and voice separately from the
effect of postprocessing. Use one primary adapted system throughout.

**Primary metric.** At t = i/25 seconds, count all instants from zero up
to the exact audio duration. Use half-open annotated sounding intervals
and the annotated vocal MIDI pitch, including nominal held pitches
through vibrato. If two vocal notes overlap, the latest onset wins
with lower pitch breaking a tie. Count a detected voice within 50 cents
of the reference as correct with no octave forgiveness or clock
adjustment. A wrong pitch counts as both a false positive and a missed
frame. Pitch F1 equals twice the correct count divided by the sum of
reference and predicted voiced counts. Pool counts over both
performances of a composition before averaging F1 over all seven
test compositions. Report all supports, per-song paired changes, and
any failures. An empty prediction yields zero recall and F1.

**Secondary diagnostics.** Report voice activity F1, wrong-voice rate
on annotated piano-only frames, conditional pitch accuracy where both
sides are voiced, and results by performance. Count piano overlap from
annotations only during evaluation. Score notes by maximum-cardinality
one-to-one matching of exact concert MIDI pitch and onsets within
120 ms. Also report a stricter 50 ms onset result and a separate result
requiring the 120 ms onset plus an offset within the larger of 160 ms
and 20% of the reference duration. Use every labeled vocal note and
count repeated attacks separately. Average note F1 in the same manner
as the primary result. Report reference and predicted note counts.
Labels were produced semi-automatically. These scores assess agreement
with those labels rather than verified instantaneous F0 or phonetic
boundaries. Keep subjective listening observations separate.
