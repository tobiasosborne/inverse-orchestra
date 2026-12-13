# When the soloist moves into an orchestra

The [Schubert reader](lied.md) proposed only **18 notes** across the
DuPage performance of *Urlicht*. Asking that reader to listen at six
playback speeds, then checking its pitch candidates against the
instrument classifier, gave **82 proposed notes**. Agreement with a
[separate MIDI performance](singing.md#concert-diagnostic) rose from
18.51% to **67.52% pitch-frame F1**. The first general orchestral voice
assignments reached 46.70% on the same measurement.

This is **development**, on one soloist and an approximate reference.
The model choices, thresholds and range of playback speeds were informed
by the same concert diagnostics, including instrumental false alarms and
the MIDI comparison. No score, timing alignment, vocal metadata or
movement identity enters the reader. A matching frame does not verify a
note onset or a written duration.

## From register to role

The two baritones in the Schubert recordings offer little direct training
for an alto against strings. The original weights do find plausible
pitches in the concert but often assign more probability to silence.
On 94 voiced frames sampled at 5 Hz, 72 of those pitch choices matched the
proxy in *Urlicht*. The reference indicates 684 sung frames in total.

1. [Change playback speed](../../experiments/aria/register.py) by 0, −3,
   −6, −9, −12 and +3 semitones before the vocal reader. Map the frame
   and onset evidence back to concert pitch and time. Zero any pitches
   outside a view’s range. Combine the maximum and mean pitch evidence
   by their geometric mean. These readings of a single signal are
   strongly correlated.
2. [Pool the instrument readings](../../experiments/aria/parts.py)
   by pitch and time. Keep the strongest observation for each of five
   available views. Average the supported views. Permit small differences
   in reported releases and give low-confidence extra proposals less
   weight than repaired notes.
3. [Find one solo line](../../experiments/aria/solo.py). Combine the
   pitch evidence with support for that pitch being a voice. Increase
   the cost of a new note outside sustained passages where both readers
   hear singing. Use the existing note decoder to choose silence,
   continuations, changes and reattacks. Output sounding times and
   pitches. The result carries no words or vowel choices.

A separate [vibrato cue](../../experiments/aria/vibrato.py) demodulates
periodic motion on the flanks of nine partials and subtracts each
partial's self-energy. The cue responds to coordinated motion in a
synthetic test. It did not improve the solo pitch score on this
recording.

## What changes in each movement

I–III report the percentage of all frames declared sung, where lower
is better. IV and V report pitch-set F1 against the aligned proxy. The
same formula is used on every movement with no roster.

| Method | I | II | III | IV | V |
| --- | ---: | ---: | ---: | ---: | ---: |
| General orchestra voice assignments | 2.90 | 0.35 | 0.00 | 46.70 | **50.07** |
| Combined solo line | 1.80 | 1.09 | 1.83 | **67.52** | 31.78 |
| Constant silence cost | 4.59 | 6.65 | 4.99 | 68.39 | 32.44 |
| Original register, constant silence cost | 2.96 | 5.49 | 4.73 | 64.37 | 27.17 |
| One line from instrument votes | 13.23 | 4.76 | 2.93 | 46.06 | 33.73 |
| Register maximum alone | 25.05 | 40.23 | 47.34 | 61.28 | 23.38 |
| Any instrument with register support | 20.50 | 34.54 | 28.39 | 62.86 | 27.89 |
| No duration margins | 1.59 | 0.74 | 0.61 | 66.09 | 30.98 |
| Include periodic motion | 1.76 | 1.05 | 1.65 | 67.22 | 31.75 |
| Remove attack bonus | 1.79 | 0.80 | 1.34 | 67.12 | 31.55 |

The phase and placement check uses the entire audio spectrum and the
separate MIDI arrangement only. The song and instrument readings play
no role in that alignment. On IV the combined estimate matched 448 of
643 predicted and 684 reference pitch frames. Voicing F1 was 81.09%.
Shifting the reference by 30 seconds lowered pitch F1 to 2.26%. In V
the single line matched 1,693 of 2,387 predicted and 8,267 reference
pitch frames. It cannot cover a choir. Keep the orchestral representation
when several people sing simultaneously.

The constant-cost version scores slightly higher in IV but produces
many more false positives across the instrumental movements. The controls
combine different emission scales, smoothing and thresholds. Their
differences are comparisons of specified decoders, not independent
estimates of causal feature importance.

## Reproduction

The following commands require the [original orchestral
observations](symphony.md), local Schubert singer weights and the
[locally held concert and proxy](singing.md). Use separate new
destinations when repeating a study. The reader needs no MIDI.

```bash
python -m scripts.lied_infer data/mahler/{1..5}.mp3 \
  --out outputs/singing/lied-transfer --device cpu
python -m scripts.aria_register data/mahler/{1..5}.mp3 --out runs/aria/register
python -m scripts.aria_infer data/mahler/{1..5}.mp3 \
  --register runs/aria/register \
  --digest ab822abe25e64889a50f5f5cbd234511d0471d6779b46c8a0f8c6a3ec540752f \
  --out outputs/aria/first --workers 4
python -m scripts.aria_proxy outputs/aria/first \
  3c04ce496e2104907020d86c016558d155a61caedd7c8d20d652153bd1465c95 \
  --out outputs/aria/first-proxy \
  --names solo fixed nominal group register pitch steady motion no_attack
```

[Measurement code](../../scripts/aria_proxy.py) opens the MIDI after
verifying the prediction seal. The diagnostic seal is
`9d1c5653d822e0b4919f82f657cd5dc79b07298d910794541bdd74081a00b1e9`.
The original Schubert model concert prediction and diagnostic seals are
`606b12ce0cd382215d40775c26a1df24892a3c7f05841ed43bac7c84ec4d15d8`
and `f49c34957853d62315bf07e106693db3492d092a56abf6d856b53d8a8ebb3fe2`.
Reproduce that comparison with the same proxy command, the original
concert predictions and the single method `adapted`.
