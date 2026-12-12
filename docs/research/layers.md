# When should synthesis change a note?

**Keep the pitch detector as the baseline.** On isolated oboe, requiring several checks protected most of the detector's correct notes when the room calibration was wrong. The remaining edits added false attacks. This version stays a research diagnostic.

## From recording to a proposed edit

The [protocol](../../benchmarks/layers.md) fixes the comparison. The [listening study](oboe.md) supplied the Iowa oboe and Jan player profiles. The nine test songs from [ChoraleBricks v1.0.1](https://doi.org/10.5281/zenodo.15463260) are development material. The experiment knows that each track contains one oboe. The decoder sees waveforms and fixed models. It never sees the nine note annotations. The calibration and test songs have the same performer.

1. Estimate a fixed performance signal before proposing any notes. Isolated spikes and background remain available for the [raw comparison](oboe.md#separate-the-performance-from-the-capture). The residual cannot add pitches or change to favor an edit.
2. Every 10 ms a detector measures harmonic support for all 35 pitches at nine tuning offsets. It has no player profile. The alternative model projects those same spectra onto the harmonic balances of synthesized candidates. A single level and measured phases are allowed per candidate. For each unit profile the squared dot product with observed magnitudes gives its fitted energy under the sinusoidal approximation. This is cheaper than generating every waveform. It does not evaluate the exact full waveform.
3. Compare the instrument, the adapted player and the player after regularized room compensation. The experiment freezes the channel using a separate two-second calibration signal. A wrong-room control uses an unrelated response on the identical test recording. The data generator adds a diffuse tail, four reflections, high-frequency attenuation, soft compression, 28 dB signal-to-noise ratio and approximately two clicks per second. Room compensation estimates only a linear response.
4. The [review rule](../../experiments/layers.py) requires a room proposal to agree with the uncorrected instrument or player, retain at least 70% of the original detector salience, show comparable waveform periodicity, persist in three of five frames and improve explained energy by over 8%. A failed check keeps the detector. These are correlated measurements, not calibrated posterior probabilities. In the original condition the room stage is the identity and the dry player automatically supports its own proposals.
5. Every method uses the same activity thresholds, five-frame majority filter and amplitude dips to identify reattacks. Compare resulting note events independently. No written rhythm, spelling, instrument recognition or engraving is evaluated.

## Results on 421 note attacks

Pooled F1 in percent. Each cell shows **pitch and onset** followed by **also requiring release**. Match exact MIDI pitch within 100 ms of the annotated attack one-to-one. The release tolerance is the larger of 50 ms or 20% of true duration.

| Method | Original | Simulated room, matching calibration | Same signal, wrong calibration |
| --- | ---: | ---: | ---: |
| Detector | 99.40 / 98.21 | 96.95 / 91.09 | 96.95 / 91.09 |
| Instrument | 71.42 / 59.45 | 54.36 / 35.67 | 54.36 / 35.67 |
| Player | 83.14 / 75.28 | 59.43 / 40.16 | 59.43 / 40.16 |
| Room-compensated player | 83.14 / 75.28 | 77.68 / 65.65 | 54.25 / 31.57 |
| Guarded | 99.17 / 97.97 | 96.48 / 90.64 | 96.24 / 89.94 |

Detector and guarded versions each matched 416 attacks on the original and 397 on degraded audio. They each recovered 77 of 77 attacks on pitches absent from Jan on the original and 74 of 77 under degradation. The guarded system added two, four and six unmatched attacks respectively. The room estimate improved the standalone player by 18.25 points on degraded audio, yet the detector was stronger.

| Correct / predicted events | Detector | Guarded | Guarded wins / ties / losses by work |
| --- | ---: | ---: | ---: |
| Original | 416 / 416 | 416 / 418 | 0 / 7 / 2 |
| Matched | 397 / 398 | 397 / 402 | 0 / 6 / 3 |
| Mismatched | 397 / 398 | 397 / 404 | 0 / 6 / 3 |

The extra predictions on the original affected both Vulpius songs. Matched calibration added one on Bach, two on Telemann and one on the first Vulpius song. The mismatched run added one on the anonymous chorale, three on Telemann and two on the first Vulpius song. Complete per-work counts and veto reasons are in the local results.

| Disputed 10 ms frames | Blocked | Accepted | Helpful accepted | Harmful accepted | Accepted near boundaries or gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 2,195 | 119 | 0 | 6 | 113 |
| Matched | 2,910 | 141 | 1 | 14 | 126 |
| Mismatched | 7,266 | 129 | 1 | 36 | 92 |

The frame diagnostic includes only unique note interiors at least 50 ms from either end. Of blocked edits, 1,715, 2,013 and 5,886 respectively would have replaced a correct interior pitch. None would have corrected an interior pitch. The remaining blocked frames were ungraded. A frame change can split a correct note into two. A future test should verify the entire proposed note and its neighbors and allow a room estimate to explain a tail without creating a new attack.

## How much room information is available?

A fixed linear response can represent the direct path, early reflections and reverberation for a given source and receiver. In an orchestra, model the early paths separately by position and test whether a shared late decay suffices. Compression or moving sources need additional treatment. See the [room response review](https://www.mdpi.com/2076-3417/8/1/16) and [Santos, Peters and Falk on blind estimates for music](https://cnmat.berkeley.edu/sites/default/files/2013_towards_blind_reverberation_time_estimation.pdf).

In a separate exploratory simulation the target is the time for the added exponential tail to fall 60 dB. The source recordings already contain a room. No real hall impulse response is known. The estimates below describe **one decay parameter**. A correct value cannot identify a microphone position, early reflections or a mixing desk.

The [first method](../../scripts/room_decay.py) fits a slope to the first 15 dB of the late tail of a measured response. Its music-only comparator takes the fastest near-linear fall in any of five frequency bands per second, then the median. That rule often selects short musical releases. It substantially underestimated long decays.

| Simulated decay, seconds | Known probe | Music only, fastest falls |
| ---: | ---: | ---: |
| 0.40 | 0.412 | 0.248 |
| 0.90 | 0.923 | 0.305 |
| 1.60 | 1.625 | 0.296 |

After seeing this failure we tested a [pause-based estimator](../../scripts/room_pauses.py) on new simulated tails with independent seeds and the same nine songs. It works backwards from gaps of at least 100 ms near the noise floor, fitting the fall from about 16 to 4 dB above the floor. A track needs two usable gaps. Music-only values are the medians of available song estimates.

| Simulated decay, seconds | Known probe | Fastest falls | Before pauses | Songs with enough pauses |
| ---: | ---: | ---: | ---: | ---: |
| 0.55 | 0.560 | 0.291 | 0.618 | 9 / 9 |
| 1.20 | 1.266 | 0.310 | 1.274 | 7 / 9 |
| 1.90 | 1.941 | 0.300 | 2.175 | 6 / 9 |

The long-tail estimates ranged from 1.58 to 2.58 s. Five of 27 track and room pairs lacked support. Neither blind estimator was used for the note results above. Continuous orchestral passages may have few suitable gaps. A safe fallback is the uncompensated detector.

## Reproduce

Use the [oboe setup](oboe.md#run-locally) to generate the player weights and obtain the recordings. Run from the repository root in the same CPU environment with one OpenBLAS thread.

```bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.layers
python -m scripts.layers_grade
python -m scripts.room_decay
python -m scripts.room_pauses
```

The [inference script](../../scripts/layers.py) refuses to overwrite a run. For an independent replay give the first two commands the same fresh `--out` path. The [grader](../../scripts/layers_grade.py) checks file, model, input and source digests before accessing annotations. First predictions used commit `aedb758`. The output under `outputs/layers/` stays local.

| Artifact | SHA-256 |
| --- | --- |
| First prediction seal | `f6608341f7db526316e39e480250c294dbbf7f64ef5a59a2b0cf67789dea9739` |
| Note comparison | `c730894b14ba0642a6f61160d23e514ff259bf29d0b9855fa5f6e45fe3a7982e` |
| First decay study | `28363a9f11e7146935bc83023c2844555a04710bcd9e7401879e380a1a38d180` |
| Pause follow-up | `212cd61d41fb570761bc0374fa26481e89db11f8b49f5978702a65b4189717ab` |
