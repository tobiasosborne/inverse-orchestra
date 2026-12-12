# Between two notes

**The largest measured gain came from modeling a join at all.** On 803 transitions from eight recordings, the contextual player reduced the error of the local level curve from 4.707 to 2.930 dB. The same transition applied everywhere reached 2.935 dB. Each new approach won four tracks against the other. The extra context made the joins more varied, but the paired result does not establish a reliable advantage in average error.

The [previous violin experiment](bow.md) changed training data, tone and note motion at the same time. Here the neural instrument, its bow strokes and the random draws stay fixed. All three renditions use the same pitches, starts, nominal holds, piano samples, room and master gain. The previous violin already had an interval-dependent pitch scoop, a quicker attack across a small gap and a release tail.

## Listen

Open `outputs/bow/transitions/night-ferry/listen.html` in a browser. The four synchronized audio channels are the piano and the three violin alternatives. Switch at any instant, mute the piano or loop the short phrases near 11, 29 and 38 seconds. The last loop contains a repeated E followed by a descending leap. The two-way blind option hides the identities of Common and Context. The three-way option includes Previous. No listening results are collected. The comparison uses embedded MP3 streams. For the lossless versions use the WAV files.

| Version | How each change is made | Mix file |
| --- | --- | --- |
| Previous | The original neural player with its note-level attack and release | `original.wav` |
| Common | Apply a median curve learned over all eligible training pairs | `common.wav` |
| Context | Estimate the curve from neighboring examples with similar musical features | `context.wav` |

The player can use the new score without a performance recording. On *Night Ferry* it edited 80 of 84 possible joins across 85 violin notes. Dry violin samples outside the local windows remained identical. The windows covered 30.6% of the timeline, with a maximum extent of 90 ms on either side. The hall can carry those differences beyond the windows. The piano matches the earlier version byte for byte. The full Context mix is 0.18 dB higher in RMS under the common gain. A listener described Context as extraordinarily realistic before the blind comparison was available. This is informal feedback on one performance.

## The learned change

The [fitter](../../scripts/transition_fit.py) used 883 eligible adjacent pairs from the eight violin training tracks in [KRAISLER v1.0](https://doi.org/10.5281/zenodo.21082251), by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae Won and Juhan Nam ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). No recordings or control weights are distributed with the repository.

Each training example describes 37 positions at 5 ms spacing. It records level relative to the two flanks, a brightness proxy based on first differences, and progress from the outgoing to the incoming spectrum. The last quantity is a projection between local spectral templates. Repeated notes whose templates are too similar have no reliable spectral handoff time. They are excluded from that timing diagnostic.

The [context model](../../experiments/bow/transitions.py) weights 48 neighbors by repeated pitch, interval size and direction, register, durations, gap and melodic movement before and after the join. It smooths the local weighted median and enforces a one-way spectral exchange. The bank retains shuffled relative measurements without samples, carrier phase or whole phrases. It does not identify a real bow direction, fingering or string crossing.

The [synthesizer](../../experiments/bow/play.py) continues the outgoing and incoming partials beyond their nominal boundaries using their existing phase and frequency. The renderer blends these carriers, adjusts high-frequency balance and follows the estimated level trajectory relative to the synthesized flanks. It tapers to the untouched note interiors. Long rests and incompatible overlaps are left alone. There is no separate fit to the target recording. The same algorithm renders Common and Context.

## Held-out evaluation

The [test design](../../benchmarks/transitions.md) was committed at `281cf48`. These are excerpts by the same violinist. Mixtures and annotations appeared in an earlier transcription study. The withheld signals here are the dry, isolated violin performances. This evaluates synthesis with supplied nominal pitch and annotated note times, at a constant velocity. Transcription, transfer to other performers and listener preference require separate tests. The [runner](../../scripts/transition_predict.py) saved predictions at `eb0d060` before the [grader](../../scripts/transition_grade.py) retrieved the isolated test audio.

The primary error compares 20 ms RMS windows in dB over ±60 ms, normalized by a line between the outer flanks. Pairs are weighted equally inside a track, then tracks equally. There is no reference time shift. Lower values are closer to the recording.

| Track | Joins | Previous | Common | Context |
| --- | ---: | ---: | ---: | ---: |
| 04 | 133 | 5.028 | 2.846 | 2.792 |
| 05 | 109 | 3.217 | 2.568 | 2.656 |
| 09 | 99 | 4.287 | 3.125 | 3.110 |
| 10 | 97 | 4.736 | 2.482 | 2.502 |
| 14 | 83 | 4.575 | 2.947 | 2.868 |
| 15 | 125 | 3.577 | 2.568 | 2.469 |
| 19 | 51 | 6.651 | 3.348 | 3.395 |
| 20 | 106 | 5.586 | 3.594 | 3.650 |
| **Work mean** | **803** | **4.707** | **2.935** | **2.930** |

The Context improvement over Previous was 1.777 dB, with a 95% paired percentile interval of [1.251, 2.325] dB from 20,000 track resamples. Against Common the improvement was 0.0045 dB [−0.039, +0.049]. Keep both controls. Context is the featured listening example. There is insufficient evidence to replace Common on this metric alone.

| Diagnostic | Previous | Common | Context |
| --- | ---: | ---: | ---: |
| Level error, 749 pitch changes (dB) | 4.709 | 2.913 | 2.906 |
| Level error, 54 repeated notes in seven tracks (dB) | 5.163 | 3.507 | 3.493 |
| Brightness error (dB) | 1.768 | 1.696 | 1.694 |
| Spectral handoff error, pitch changes (unit scale) | .182 | .167 | .166 |

**Why the lower error is incomplete.** After grading, we examined the interquartile range of relative level at the annotated note change. Averaging this spread across the eight tracks gives 5.95 dB in the recordings, 6.61 dB for Previous, 0.19 dB for Common and 1.42 dB for Context. A central estimate can flatten musically important variation. The next test should ask whether phrase-level bowing and correlated choices between connected and detached notes explain the missing variation, while retaining intelligible attacks. These measurements do not show that the result is perceptually indistinguishable from a musician.

## Reproduce

First complete the [duet stages](duet.md#reproduce), [new arrangement](duet.md#from-one-mixed-recording-to-a-new-duet) and [neural violin fit](bow.md#controlled-comparison). The score annotations used as performance controls are local, separate from the withheld dry violin. Run from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.transition_fit
python -m scripts.transition_predict dev
python -m scripts.transition_grade dev
python -m scripts.transition_play
python -m scripts.transition_predict test
python -m scripts.transition_grade test
python -m scripts.transition_spread
python -m scripts.transition_listen
```

The test stage protects first predictions. Use a fresh checkout for a new run. The [listening page](../../scripts/transition_listen.py) requires FFmpeg to build. For a different MIDI use `python -m scripts.transition_play --midi local/piece.mid --out outputs/other-duet`. Give the file a fixed nominal tempo, a single violin line and two piano tracks named `Violin`, `Piano RH` and `Piano LH`. The built-in *Night Ferry* conducting map is disabled for external scores.

| Artifact | First-run SHA-256 |
| --- | --- |
| Transition measurements | `b19a56dd54082c2104f7c925db4c5a43040695d1feee8e2d78a539404c9a2fff` |
| Held-out prediction seal | `d8f401ae90b6712bc446b3deb004abcfe4500995489569cc1fd2f4edf24e8439` |
| Held-out results | `6deb0d4ed66b82c89175f85e5fa93eeff5ff91b35de399f5be6f1b4b3a6f7fa5` |
| Previous | `1125c6e1511205fc8ef34235486ca2bd0cd9848ad2bf1c47827e5e852020eb61` |
| Common | `45c4bb58842337d5296fd760a6e1fe8ec41aed4d13d103ecb39a798fb78ccb5f` |
| Context | `148dd0ef749ac749554ca9aae3e4175bdf7e586e6f4efe239eba2869cbe225c4` |

A second checkout reproduced the fitted measurements, all three mixes, individual stems, predictions and test results byte for byte.
