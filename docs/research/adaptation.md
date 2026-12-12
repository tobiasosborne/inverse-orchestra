# Does a fitted player help with the next passage?

**Round 1 decision. Keep the shared model.** Estimating 17 values per chair reduced the error of predicted harmonic levels on all ten completed recordings. It changed 31 of 931 staff assignments, including 23 changes between violin desks. Only one more exact written note was gained on Ravel and two were lost on Beethoven Op. 59 No. 2. The other nine results tied, including a failed prediction.

## Frozen comparison

The [protocol and sources](../../benchmarks/adaptation.md) and [input manifest](../../benchmarks/adaptation.json) were committed before test inference. Eleven works from QuartSet provide one calibration passage and one earlier test passage each. The two previously studied quartets were excluded. Different archive labels do not establish different performers. This is a within-recording transfer test. We cannot exclude exposure of the pretrained acoustic front end to the recordings.

The primary condition supplies an unordered roster. All five variants see identical note candidates and timing. The shared synthesizer supplies a family shape. Tilt estimates one spectral slope per player. Same also fits 16 regularized harmonic offsets. Other substitutes the fit of another work. Shuffled swaps the fitted players in pairs. Calibration uses predicted assignments. Each variant is frozen before test inference.

F1 values below are percentages averaged over 11 works. Exact writing requires MIDI pitch, staff, bar number, rational bar offset and tied duration. Pitch and family require one-to-one MusicNet onset matches within 100 ms. Family merges the violins. Each MusicNet prefix was aligned by waveform alone with correlation ≥ 0.99924. No one-second calibration window reached 0.98 normalized correlation against its corresponding test clip. MusicNet annotations are approximate and the editions can differ.

| Model | Written | Pooled correct | Pitch | Family | Changed staff | Violin swaps | Audio-only written |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 2.892 | 22 | 57.635 | 50.001 | 0 | 0 | 2.892 |
| Tilt | 3.030 | 23 | 57.635 | 49.966 | 12 | 4 | 3.030 |
| Same | 2.576 | 21 | 57.635 | 50.392 | 31 | 23 | 3.030 |
| Other | 2.526 | 20 | 57.635 | 49.857 | 49 | 27 | 2.526 |
| Shuffled | 3.030 | 23 | 57.635 | 50.355 | 32 | 17 | 3.030 |

Pooled written F1 was 2.23% for shared and 2.13% for same, with 1,045 reference notes. For same minus shared, the mean change was −0.316 percentage points. The paired 95% percentile bootstrap interval was [−1.364, +0.416] points using 10,000 resamples of whole works and seed 20261212. Against other, the change was +0.050 [−0.682, +0.833] with one win and one loss. Against shuffled or tilt it was −0.455 [−1.364, 0.000] with one loss and ten ties. The audio-only string specialist tied both tilt and shuffled. The promotion rule failed.

| Work | Reference | Predicted | Shared | Tilt | Same | Other | Shuffled | Shared pitch F1 | Staff changes with same |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mozart K. 387 | 125 | 117 | 0 | 0 | 0 | 0 | 0 | 64.5% | 3 |
| Mozart K. 421 | 123 | 115 | 0 | 0 | 0 | 0 | 0 | 73.4% | 0 |
| Mozart K. 464 | 93 | 72 | 0 | 0 | 0 | 0 | 0 | 75.5% | 1 |
| Dvořák Op. 96 | 161 | 160 | 0 | 0 | 0 | 0 | 0 | 65.8% | 4 |
| Haydn Op. 64 No. 5 | 140 | 129 | 6 | 6 | 6 | 6 | 6 | 62.7% | 0 |
| Ravel | 52 | 79 | 13 | 14 | 14 | 12 | 14 | 58.8% | 1 |
| Beethoven Op. 132 | 84 | 59 | 0 | 0 | 0 | 0 | 0 | 70.3% | 6 |
| Beethoven Op. 127 | 80 | 79 | 0 | 0 | 0 | 0 | 0 | 56.6% | 0 |
| Beethoven Op. 59 No. 2 | 47 | 33 | 3 | 3 | 1 | 2 | 3 | 49.3% | 16 |
| Beethoven Op. 130 | 90 | 88 | 0 | 0 | 0 | 0 | 0 | 57.1% | 0 |
| Beethoven Op. 18 No. 2 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0% | 0 |

## What limits the experiment

Ignoring player identity left 51 exact matches (6.752% macro F1). Shared assigned 22 of those correctly and same assigned 21. No complete bar grid matched. For Mozart K. 421 the estimated pulse produced 12 quarter notes where the edition has 24. For Beethoven Op. 127 it produced 15 in place of 30. Allowing a different meter or doubling the tempo after grading would invalidate the comparison. The next transcription experiment should retain several competing pulse and bar interpretations through the player search. No grace matched among six reference and five predicted graces for shared or same.

Reference pitches are grouped separately for each player. Of 687 notes at previously written pitches, shared recovered 7 exactly and same recovered 8. On the 165 new pitches within calibration range each recovered 1. Beyond that range shared recovered 14 of 193 and same recovered 12. Both recovered 10 of 574 notes in new simultaneously sounding pitch-class sets and 0 of 170 under new key signatures. These last two tests overlap the first three. Only two pairs change signature. Timing errors dominate, so this says little about an instrument's ability to synthesize an unfamiliar pitch.

## Sound and resources

These are unweighted work means on the ten completed roster predictions. All errors are lower when the result is closer. Profile error measures exposed harmonics after removing median log level and clipping residuals to ±18 dB. It depends on the proposed notes and assignments. Wave and spectrum columns are squared residual energies divided by the corresponding target energy. The spectrum uses 1,024-sample STFT magnitudes at 16 kHz. Dry playback uses fixed velocity and phase without level matching. Its scale mismatch can make it worse than silence. Phase playback borrows carrier phase and amplitude from the test mixture.

| Model | Profile dB | Dry wave | Dry spectrum | Phase wave | Phase spectrum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 6.206 | 8.896 | 6.287 | .3134 | .2801 |
| Tilt | 5.305 | 8.906 | 6.021 | .3020 | .2693 |
| Same | 4.895 | 8.982 | 6.020 | .3320 | .2991 |
| Other | 5.508 | 8.999 | 6.192 | .3169 | .2844 |
| Shuffled | 5.326 | 8.946 | 6.117 | .3165 | .2839 |

One RTX 3090 took 35.1 s for calibration features, 9.7 s for cached calibration and 190.4 s for first-pass prediction across both modes and five arms. Peaks were 2,628,676 KiB host RSS and 3,582,895,104 bytes allocated on the GPU. Downloads and grading are separate.

A −1.8 ms pickup on Beethoven Op. 18 No. 2 failed the dry renderer's onset check. The first-pass score is zero in every arm. Before opening any labels we repeated this case with negative onsets clamped in a copy used for reconstruction only. All pre-existing candidate and score files matched exactly. Including the recovery leaves written staff F1 unchanged and moves mean pitch F1 to 64.601%. The 100 completed first-pass and 10 supplemental MusicXML exports passed schema and attack-ledger checks. The grader handles synchronous double stops in the sources even when the catalogue did not flag them. One tie was clipped at the end of the Ravel calibration excerpt. No reference guided inference.

## Reproduce

Use the [setup guide](../getting-started.md) and a clean checkout with no previous artifacts. Inference sources are frozen at `73cb0c6`. The later grader and recovery scripts are also required. The commands below run against that same implementation. The [MusicNet mirror](https://huggingface.co/datasets/DreamyWanderer/MusicNet) revision is pinned in the manifest.

```bash
python -m scripts.fetch models
python -m scripts.adaptation_round audio
python -m scripts.adaptation_round fit
python -m scripts.adaptation_round predict
python -m scripts.adaptation_round verify
python -m scripts.adaptation_recovery
python -m scripts.adaptation_grade
```

The grader verifies the seals before fetching labels. It writes the full per-work counts and metadata to `outputs/adaptation/round-1/results.json`. Seals include timings and identify the specific run. Repeated grading of the saved predictions produced identical results.

| File | SHA-256 |
| --- | --- |
| Calibration | `70ae474cf5747890fc8e52e6d2ddde09b53739ed560820ca7e6af09ed90defe9` |
| First prediction seal | `50147aa85805039cb5908e952bc6aca9bb6671137a7129832a8abe812d0c70c9` |
| Boundary sensitivity seal | `aca3fe29501612c765e55a13fd390b2f2c0a09bc342034cacac8928af5ce771f` |
| Results | `95bffa276293b58dbfe5f74e86efea044ee7662d430587735d484aee820f9f16` |
