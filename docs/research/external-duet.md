# Does duet recognition transfer to other recordings?

**The advantage reversed.** On MusicNet violin and piano, the fixed KRAISLER Fusion detector scored **69.34%** player-aware attack F1 against **71.13%** for native grouping. Fusion gained on two of eight sonatas and lost on six. The paired difference was **−1.80 percentage points** with a 95% bootstrap interval of **[−3.21, −0.38]**. The earlier [KRAISLER study](duet.md) had found a 1.49-point gain. These results favor native grouping for this collection.

## The transfer test

We tested the [duet detector](duet.md) on every recording catalogued as `Accompanied Violin` in [MusicNet v1](https://doi.org/10.5281/zenodo.5120004) by John Thickstun, Zaid Harchaoui and Sham M. Kakade ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The first 40 seconds from sample zero give 14 minutes 40 seconds across 22 recordings, 19 distinct movements and eight Beethoven sonatas. None of the eight KRAISLER training excerpts had a Beethoven credit. The development excerpt of Beethoven Op. 24 is absent here.

The [protocol](../../benchmarks/external-duet.md) fixed the panel, inference and primary comparison before decoding. The models trained on KRAISLER received one anonymous mono waveform and the violin–piano roster. The detector saw no catalogue metadata. We froze code, audio and model digests, then sealed all four sets of estimates before fetching any reference CSV. We made no timing adjustment against the annotations. A preflight check on one KRAISLER training mixture reproduced all four previous event arrays exactly.

This tests transfer of our classifiers and separator across collections. Twenty-one recordings belong to MusicNet's nominal training set and one to its test set. The pretrained detectors' exposure is unknown. All eight works share one composer. The sample covers openings, including any silence, and misses later sections. MusicNet labels come from scores aligned to audio by dynamic time warping. The [authors](https://zenodo.org/records/5120004) estimate 4% annotation error across the collection. The error rate on these excerpts is unknown. A release match measures agreement with an aligned score duration. Physical key or bow releases can differ.

## Reading the numbers

All F1 values are percentages. A match requires the correct MIDI pitch and instrument and an onset within 100 ms. Matching is one-to-one. Pitch alone drops the instrument requirement. The stricter onset column uses 50 ms. Release also requires an end within the larger of 50 ms and 20% of annotated duration. Both reference and prediction releases are clipped to 40 seconds. An attack exactly at 40 seconds is excluded. Unison recall counts same-pitch reference pairs within 100 ms for which the full matching found both players. It does not penalize false positives.

For each metric, average recordings of the same movement first, then movements within a sonata, then the eight sonatas equally. Confidence intervals resample paired sonatas 20,000 times with seed 6251. These intervals describe variation among eight works in this sample.

| System | Player | Pitch only | Piano | Violin | Player at 50 ms | With release | Unisons recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native grouping | 71.13 | 71.89 | 73.18 | 57.31 | 56.54 | 41.04 | 10 / 74 |
| Separated stems | 55.19 | 56.68 | 65.84 | 32.72 | 43.82 | 30.11 | 41 / 74 |
| Learned mixture | 70.74 | 71.01 | 73.27 | 60.25 | 54.98 | 21.98 | 16 / 74 |
| Fusion | 69.34 | 69.90 | 72.23 | 57.98 | 54.41 | 20.29 | 22 / 74 |

Fusion lost to the learned mixture-only model on all eight works, by 1.41 points on average [−2.65, −0.47]. The standalone separated stems had particularly low violin F1. They supplied 6,408 estimated violin attacks against 2,122 annotations, with only 1,602 matches. In the opening of 2571, the reference contains no violin attacks. Grouping and learned mixture also estimated none. Fusion estimated one and separated stems estimated 31. As in the original grader, an empty target with no predictions gives zero instrument F1. This convention affects the violin column.

## Player-aware attacks by sonata

| Sonata | Recordings | Native | Separated | Learned mixture | Fusion | Fusion minus native (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Op. 12 No. 1 | 1 | 80.51 | 53.77 | 81.33 | 76.00 | -4.51 |
| Op. 12 No. 2 | 1 | 2.40 | 1.73 | 2.40 | 2.16 | -0.25 |
| Op. 12 No. 3 | 2 | 84.45 | 66.32 | 83.48 | 82.02 | -2.42 |
| Op. 23 | 3 | 68.06 | 49.47 | 68.25 | 68.14 | +0.08 |
| Op. 30 No. 2 | 4 | 77.99 | 58.17 | 75.99 | 73.89 | -4.09 |
| Op. 30 No. 3 | 5 | 91.30 | 71.23 | 91.18 | 90.48 | -0.82 |
| Op. 47 | 2 | 76.82 | 73.98 | 78.17 | 78.15 | +1.33 |
| Op. 96 | 4 | 87.54 | 66.85 | 85.15 | 83.86 | -3.68 |

## Sensitivity to weighting

All 22 inputs and references were available. All 88 predictions succeeded. The 8,708 annotated attacks include 6,586 piano and 2,122 violin events, with no nonpositive durations. Busy passages carry more weight in the pooled counts. The last column instead weights each recording equally. Both give the same system ranking for the primary endpoint.

| System | Predicted | Matched | Precision | Recall | Pooled F1 | Equal recordings F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native grouping | 8358 | 6618 | 79.18 | 76.00 | 77.56 | 77.65 |
| Separated stems | 14195 | 6572 | 46.30 | 75.47 | 57.39 | 60.19 |
| Learned mixture | 8433 | 6582 | 78.05 | 75.59 | 76.80 | 76.91 |
| Fusion | 8452 | 6478 | 76.64 | 74.39 | 75.50 | 75.69 |

The worst regression was recording 2626, from 85.31% native to 78.74% Fusion. The largest gain was 2398, from 78.34% to 82.88%. Two much larger failures affected every system. On 2420, the only excerpt of Op. 12 No. 2, native grouping scored 2.40% and Fusion 2.16%. On 2466 the scores were 8.11% and 8.17%. The other recording of this movement, 2463, scored 94.55% and 94.23%. Both difficult recordings stay in every aggregate.

## What went wrong

These [diagnostics](../../scripts/external_duet_audit.py) were chosen after grading. They leave the original scores untouched.

- **Absolute pitch.** On both 2420 and 2466 the reference gives a lone MIDI 64 (329.6 Hz at A440) between 250 and 400 ms. A Hann-windowed spectrum of that raw audio, zero-padded to 1 Hz bins, peaks at 349 and 350 Hz respectively in the 1–1,600 Hz band. This is near MIDI 65. The observation flags a possible discrepancy of one semitone. It cannot establish the cause or the extent of the mismatch. We left the audio, predictions and reference pitches as received.
- **Unisons.** Fusion recovered both players' attacks for 22 annotated pairs, compared with 10 for grouping. But it proposed far more simultaneous pairs. Applying the same 100 ms rule on both sides, only 15 of 277 proposed Fusion pairs mapped to the same annotated pair. Grouping matched 5 of 19. Two estimates may each match their target yet be more than 100 ms apart from one another. Counting both recovered attacks alone conceals overprediction.
- **Duration.** Fusion estimates lasted about half as long as the annotations on correctly matched piano attacks. The median of each estimated duration divided by its annotated duration was 0.52 for Fusion, 0.54 for learned mixture, 0.96 for separated stems and 0.97 for grouping. KRAISLER trains against piano key-up times. MusicNet marks aligned score durations. These targets can diverge considerably. The drop is visible even in the learned mixture control.

The next experiment should test whether the original mixture estimate can reject unsupported doublings and keep an independent estimate of sounding duration. Any further changes based on these results count as development. Independent evaluation of such changes needs a fresh panel. This test evaluated performed events only. It gives no accuracy estimate for engraved notation.

## Reproduce

Use the [research environment](../getting-started.md). Follow the [KRAISLER recipe](duet.md#reproduce) through both `scripts.duet_fit` commands to build the fixed models locally. Only the training partition is needed in those preparation steps. Run from a fresh workspace for the external study.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.external_duet prepare
python -m scripts.external_duet predict
python -m scripts.external_duet verify
python -m scripts.external_duet_grade
python -m scripts.external_duet_audit
```

[Preparation and inference](../../scripts/external_duet.py) check the official catalogue and a digest over the 22 WAV prefixes from the [pinned mirror](https://huggingface.co/datasets/DreamyWanderer/MusicNet/tree/15078b3037afe83bdcacb9cea14232e4debffd2b). The anonymous 44.1 kHz float WAVs retain the original samples. Cache files live under `runs/external-duet/`. Predictions, seals and per-recording counts live under `outputs/external-duet/round-1/`. The [grader](../../scripts/external_duet_grade.py) verifies the seal before downloading references, records their digests and rejects changes on repeated grading. Do not commit any of these artifacts. The following SHA-256 values identify the original run. Timings and fitted weights may differ on other machines.

The four-arm pass took 172.5 seconds on one RTX 3090 for 880 seconds of audio, excluding downloads, initial and final manifest verification, and grading. Replaying all cached acoustic evidence reproduced all 88 event arrays exactly. A second grading produced the same results digest.

| Artifact | SHA-256 |
| --- | --- |
| Separator | `416fec95c4c4b44b18b60ff08f774e20193ffd6a4ee23f2f5b4b5574a33e1877` |
| Learned mixture | `fc334b25c685969448d34312a3528b713de1ad26e0417cf810f8d63ec7b1d357` |
| Fusion | `5503b7745a68f2861c6f45308f6dbee834d7ccd9732dee7603eba103734fa48d` |
| Frozen protocol, source, model and input manifest | `5e735c967e39a32d1975827c3cb9e826151481b75b060128768f5ab77cdde4c6` |
| Prediction seal | `b92899044a71ff54e26b7620a87d3597ee78e9a2209e1ce6d6e75631eae485a1` |
| Results including reference and grader digests | `0b2446be073d3298b9d4c623a409d720731928f9e888ae0a37aabf00aa50328a` |
