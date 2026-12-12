# Two players on one pitch

**First-pass result.** Combining mixture and source evidence improved violin and piano attack F1 from 90.04% to 91.52% on eight unseen performance excerpts. The system recovered both players in 177 of 348 unison comparisons. Exact written-note F1 was only 2.80%. None of the written drafts is a verified edition.

## Experiment

[KRAISLER v1.0](https://doi.org/10.5281/zenodo.21082251) by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae Won and Juhan Nam ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) contains live performances in separate rooms, mixed under three acoustic conditions. Our [preregistered split and controls](../../benchmarks/duet.md) keep every version of one excerpt together. Eight training excerpts provide isolated tracks and labels. Four further excerpts were used to select the approach and thresholds. The test consists of eight other excerpts with 5,459 annotated attacks, each mixed three ways. These are the same two performers. Effects include simulated reverberation, equalization and limiting. This does not measure generalization to different musicians or a live concert hall.

The [separator](../../experiments/duet/separate.py) estimates complementary masks over a 16 kHz mixture spectrogram. It sees local energy, changes in energy, frequency and evidence at harmonically related bins. Half of each training batch preserves synchronized performance. The remainder combines independent crops, gains and speeds. The network has 973,117 parameters. Training 3,000 steps with batches of ten took 216.5 seconds and 1,487,187,968 peak allocated GPU bytes on a single RTX 3090. This excludes running pretrained acoustic models and CPU classifiers.

The original mix and estimated stems give different accounts of an attack. [Candidate generation](../../experiments/duet/events.py) joins nearby same-pitch events, keeping the confidence and timing of each source. Independent [piano and violin models](../../experiments/duet/fusion.py) decide whether that pitch belongs to either or both players. They use 199 features, including note context, three bands of attributed harmonic energy and the behavior of competing sources before and after the attack. Training used 21,282 distinct candidate rows across the training mixtures. A control sees only mixed evidence with the same supervision and classifiers. The fitted models and anonymous events were frozen before any test annotation was fetched.

## Recognizing notes

Percentages are macro F1. Match MIDI pitch and onset within 100 ms one-to-one, requiring the correct instrument unless indicated. Average the three mixes per performance, then the eight performances equally. The piano reference is the Disklavier MIDI. Violin labels are the dataset authors' reviewed annotations. Two zero-duration piano events remain in the denominator per condition. For releases compare against key-up or annotated offset with tolerance max(50 ms, 20% of true duration). Pedal sustain can outlast the physical key press.

| System | Player | Pitch only | Piano | Violin | Player at 50 ms | With release | Unisons recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Register rule | 69.32 | 90.64 | 75.80 | 56.08 | 66.89 | 28.87 | 0 |
| Native grouping | 90.04 | 90.48 | 92.41 | 86.27 | 87.08 | 36.52 | 18 |
| Separated stems alone | 82.58 | 82.88 | 87.59 | 73.99 | 79.52 | 34.32 | 257 |
| Learned on mix alone | 91.02 | 91.27 | 93.18 | 87.99 | 88.04 | 41.27 | 166 |
| Combined evidence | 91.52 | 91.64 | 93.61 | 89.03 | 88.79 | 42.02 | 177 |

The mean gain over native grouping was 1.49 percentage points, positive on all eight excerpts. The paired 95% bootstrap interval was [+0.97, +2.06] points, resampling performances 20,000 times with seed 6251. The gain over the supervised mix-only control was 0.50 points [+0.21, +0.80], with six wins and two losses. The comparison with that control includes both the extra candidate sources and their acoustic evidence. Most of the gain over native grouping is achievable with mixture supervision alone.

| Excerpt | Native | Separated | Learned mix | Combined | Exact written |
| --- | ---: | ---: | ---: | ---: | ---: |
| 04 | 92.12 | 74.49 | 92.35 | 93.28 | 1.92 |
| 05 | 77.88 | 72.10 | 78.13 | 78.48 | 1.06 |
| 09 | 94.70 | 92.85 | 95.23 | 95.64 | 0.74 |
| 10 | 90.74 | 79.69 | 92.33 | 92.26 | 4.15 |
| 14 | 92.97 | 89.38 | 93.89 | 95.02 | 2.89 |
| 15 | 93.68 | 93.56 | 95.40 | 95.87 | 3.59 |
| 19 | 86.47 | 73.66 | 88.47 | 89.40 | 3.24 |
| 20 | 91.72 | 84.94 | 92.35 | 92.23 | 4.78 |

| Mix | Native | Learned mix | Combined | Both players in unison, native | Both players in unison, combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dry | 91.19 | 92.13 | 92.88 | 7 / 116 | 75 / 116 |
| Studio | 90.80 | 91.90 | 92.26 | 7 / 116 | 62 / 116 |
| Hall | 88.12 | 89.03 | 89.43 | 4 / 116 | 40 / 116 |

The unison column measures recall of pairs where both labels were recovered. It does not penalize overprediction. Separated stems alone found the most pairs and also generated many spurious notes. There are only 116 reference pairs observed under three conditions. Excerpt 19 alone supplies 69 of them. The 348 comparisons are not independent trials.

## Writing the score

Before opening the test labels we also [sealed the notation](../../benchmarks/duet-notation.md). A [joint pulse and bar search](../../experiments/duet/pulse.py) predicts playing time, tempo and meter. The [written stage](../../experiments/duet/score.py) considers preceding native attacks for a clipped pickup, quantizes chords, estimates hand assignments across time, interprets short key contact and writes a single chord stream per staff. It assumes a stable meter and cannot fully represent independent inner voices.

The development score reached 49.16% exact written F1, with one severe compound-meter failure. On the held-out performances beat F1 reached 78.69% and downbeat F1 59.53% within 70 ms. Only 3 of 24 mixes had the right initial meter. No complete bar grid was correct. Exact pitch, instrument, bar index and within-bar attack gave 8.54% F1. Requiring written duration reduced this to 2.80%, requiring piano staff to 2.28% and including spelling to 2.27%. Wrong beat units, extra bars, missed pickups and a preference for two beats in music written in four displaced long stretches of otherwise correct attacks. The earlier quartet gain has not solved this more general problem.

Every test export passed MusicXML schema validation, including ties and the piano grand staff. The [publisher](../../scripts/duet_publish.py) verifies the score XML matches the sealed prediction, the written MIDI carries its exact ledger and the engraver reproduces every attack. In the print view a partial opening rest is written as an ordinary rest to avoid a bar-check warning. The separate performance MIDI has a millisecond clock and shortens same-key overlaps to avoid MIDI ambiguity. All 24 test mixes engraved without warnings in 46 pages. These are structural checks on research drafts.

## Reproduce

Use the [research environment](../getting-started.md). Run from a fresh checkout. The asset scripts read specific public ZIP ranges and verify checksums. Inference is designed for local models built in this workspace. The test reference stage refuses to proceed before checking both sets of seals.

```bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.fetch models
python -m scripts.duet_data audio train dev test
python -m scripts.duet_data labels train dev
python -m scripts.duet_data features train dev test
python -m scripts.duet_train
python -m scripts.duet_listen dev train test
python -m scripts.duet_energy train dev test
python -m scripts.duet_candidates train dev test
OMP_NUM_THREADS=5 python -m scripts.duet_fit
OMP_NUM_THREADS=5 python -m scripts.duet_fit --control
python -m scripts.duet_round predict --dev
python -m scripts.duet_round predict
python -m scripts.duet_score write --dev
python -m scripts.duet_score write
python -m scripts.duet_grade --dev
python -m scripts.duet_grade
python -m scripts.duet_publish --dev
python -m scripts.duet_publish
```

Look under `outputs/duet/editions/{dev,test}/ID/condition/` for the printed score, MusicXML, performance MIDI and quantized MIDI. The [grader](../../scripts/duet_grade.py) writes individual and aggregate counts to `outputs/duet/round-1/results.json`. Peak timings vary by machine. These digests identify the first run.

| Artifact | SHA-256 |
| --- | --- |
| Separator | `416fec95c4c4b44b18b60ff08f774e20193ffd6a4ee23f2f5b4b5574a33e1877` |
| Combined event model | `5503b7745a68f2861c6f45308f6dbee834d7ccd9732dee7603eba103734fa48d` |
| Performance seal, 62b7ffd | `d7c43cb9c14be8c00d33d684cb5fa0a0676c35a2d2be20b4de0f2ce6acd4d08b` |
| Written seal, e2a352a | `52b472b9a6902d5fcfbaff495ca393a7da8e27692494443f165b7d0521d853da` |
| Results | `83129544646557e165da471d183a31e34b00fee576da3b456f5dffbfa3103210` |

## From one mixed recording to a new duet

The [one-file transcriber](../../scripts/duet_transcribe.py) accepts a WAV after local training. In the first end-to-end replay, a renamed 50-second development mixture (excerpt 13, dry) produced the identical score MusicXML and performance MIDI as the benchmark. This version commits the result to one reading. Check the audio before trusting the bars.

```bash
python -m scripts.duet_transcribe runs/duo/mixes/13-dry.wav --out outputs/duet/replay
python -m scripts.duet_players outputs/duet/replay
python -m scripts.night_ferry
python -m scripts.night_duet
python -m scripts.duet_concert
```

The [second calibration](../../scripts/duet_players.py) reads only the two estimated sources, fused event times and estimated pulse. It receives no isolated reference recordings or human annotations of excerpt 13. The earlier separation and recognition models learned from eight other excerpts featuring these players. Excerpt 13 was used for development, so it is not an independent transfer benchmark.

The [fitter](../../experiments/duet/players.py) estimates partial amplitudes at attack and sustain, local tuning, piano string inharmonicity and decay, violin vibrato, relative entry timing and variations in tempo. It downweights partials likely shared with another note and smooths across pitches. Of 452 predicted events, 235 piano notes and 163 violin notes supplied usable measurements. The 22 KiB parameter file contains 3,954 numbers. It retains neither audio frames nor the source melody.

The [arrangement](../../scripts/night_duet.py) adapts the original [wind octet](night-ferry.md). Its melody draws on the oboe, flugelhorn and flute. The pianist takes the clarinet figure and bass clarinet line with occasional additional tones. The [renderer](../../experiments/duet/concert.py) generates detuned piano partials, simulated pedaling and hammer attacks, violin bow noise and slides, and new timing deviations. The phrasing plan and stereo room are artistic choices. The room decay was set to 1.52 seconds. None of these are claims about the musicians' intentions or a recovered hall.

The result lasts 47.07 seconds. All 304 attacks have matching MIDI and printed pitches and times. The bank did not contain a matching pitch anchor for 87 attacks. These use interpolated or clamped neighboring profiles. An isolated run with only the bank, new MIDI and synthesis code produced a byte-identical WAV and performance log. This is a feasibility demonstration. It cannot tell us how those musicians would actually play this arrangement.

- The bank SHA-256 is `05fd29bb820fd47319e78e377611759a994a866320577747757ad87e81f912b9`.
- The new MIDI SHA-256 is `256833d3ab0cf8fc1b3c6f07c3ea8d19cc061b7a78078aa91d0fe7131efc0217`.
- The performance WAV SHA-256 is `c5d4b5bc9aeaeda94b38981150bf7f173a0ef5d304cd794b65f5e701ea9c5b95`.

The score, MIDI and lossless performance are under `outputs/duet/night-ferry/`. For a different piece the [player](../../scripts/duet_concert.py) takes `--midi` and `--out`. Use a fixed-tempo concert-pitch MIDI with three named tracks, `Violin`, `Piano RH` and `Piano LH`. The built-in conducting plan is used only for the default piece.

## Meter sensitivity after opening the panel

A seven-speed experiment varied playback pitch and speed together and mapped the resulting beat evidence back to the original time base. Averaging the pulse probabilities gave 3.18% exact written F1 on the now-examined panel. Requiring stronger evidence for a new bar increased that to 8.35% using the original speed alone. It recovered the initial meter in 8 of 24 mixes and no complete bar grid. These are diagnostic variants chosen after observing meter failures. Other exploratory combinations of speed pooling, downbeat cost, tempo smoothing and beat unit traded off accuracy across the development and test materials. None has an independent test.

Run `python -m scripts.duet_tempo` and `python -m scripts.duet_tempo_check` after grading for the two fixed diagnostic comparisons. They write to `outputs/duet/tempo-review/` and leave both seals intact.
