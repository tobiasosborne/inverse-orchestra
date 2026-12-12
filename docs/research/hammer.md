# Can a piano synthesizer teach a transcriber?

We tried to recover quiet piano attacks that disappear under violin notes. The [Night Ferry test](phrase.md) gave a useful clue. Native grouping on Context found every violin attack and missed 25 piano keys. A ringing string can mask another strike at the same pitch, and a violin can start or stop on top of it. Amplitude alone need not reveal the new attack.

## Predict the continuation of an already ringing key

The [player bank](duet.md) estimates tuning and inharmonicity from the separated audio of one KRAISLER development mix. For each of 88 keys we predict the frequencies of eight stretched partials. Each partial has a complex amplitude that rotates with its frequency. [Demodulation](../../experiments/hammer/evidence.py) removes that predicted rotation from a centered 120 ms Hann transform every 20 ms. A sustained sinusoid at the expected frequency then gives a nearly constant complex value.

Two [44,545-parameter convolutional networks](../../experiments/hammer/network.py) see the same amplitudes and the changes over 40 and 100 ms. The control gets the absolute difference of magnitudes. The second gets the magnitude of the complex difference. For instance, if one partial reverses sign with the same amplitude, the first measure is zero and the second is twice the amplitude. A new hammer strike can change this phase. Detuning, vibrato and room reflections can change it too.

Both networks see **mono audio**. The first is a strong amplitude control because it has the same calibrated frequencies, receptive field, octave connections, pitch coordinate, initialization and training batches. No network has access to a score when predicting. The classifier estimates attacks only. It does not supply key-up times, pedal markings, piano hands or written rhythm.

## Generated music

Under the [exercise protocol](../../benchmarks/hammer.md) the [generator](../../experiments/hammer/practice.py) composed 160 random duet exercises with 9,096 piano strikes in about 29 minutes of audio. The pianist plays chords, repeated keys and rests, with varying pedal and timing. A competing violin sometimes doubles the key. Half the examples use the neural violin and half the earlier oscillator instrument. The room decay, balance and background noise vary.

The fit took about 32 seconds for both classifiers together on one RTX 3090 after feature generation. Each received 1,800 updates. An early development run produced false attacks across the keyboard at the file boundaries. Training excluded the first and last ten frames of each crop from the loss. Supplying ten frames of silent context before inference eliminated the edge artifact. We reran both fits with that fix and extended the validation threshold grid above 0.975 before generating any test exercises.

Each model's operating threshold maximized average piano attack F1 on 16 separate validation exercises. We froze both networks and thresholds, generated 32 further scores with 1,847 strikes, and sealed the predictions before grading. Each exercise receives equal weight. The one-to-one matcher requires the exact pitch. All counts below use 100 ms tolerance.

| Detector | Dev threshold | F1 within 100 ms | F1 within 50 ms | Correct | Extra | Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Amplitude | 0.950 | 90.44 | 90.38 | 1,667 | 172 | 180 |
| Complex difference | 0.975 | 94.01 | 94.01 | 1,700 | 69 | 147 |

The mean gain was **3.57 percentage points**, with 26 wins, 2 ties and 4 losses. A paired bootstrap over exercises gave a 95% interval of +2.44 to +4.69 points. The held-out exercises and the training exercises have the same sound generator. This checks the mechanism under controlled conditions.

## Can the detector add useful notes?

For diagnosis, keep every native attack and add a proposed piano key only when the native reader has no piano attack on the same pitch within 100 ms. Do not veto a real unison just because the violin plays that pitch. Night Ferry has 219 scheduled piano attacks in each mix.

| Mix | Native piano F1 | With complex proposals | Additional matches | Additional false positives |
| --- | ---: | ---: | ---: | ---: |
| Context | 93.95 | 97.04 | 19 | 7 |
| Independent | 93.98 | 95.41 | 13 | 8 |
| Phrase | 93.95 | 96.11 | 16 | 8 |

On the eight previously graded real KRAISLER performances the direction reversed. The synthetic-only complex detector scored 66.25% on its own. It added 1,090 attacks to native grouping over 24 mixes and only 285 additional matches. Mean piano F1 fell from **92.41% to 89.49%**. The amplitude-only model scored 65.44% and its additions left the combined system at 85.19%. No such additions are enabled in the [duet reader](duet-cross.md).

## Real training data and an equal-update control

We then trained on three mixes of either one real excerpt (01, 221 annotated piano attacks) or all eight designated KRAISLER training performances. Each method used the same complex representation, including a player bank estimated without labels from development mix 13. The four development performances selected separate thresholds for standalone detection and for proposing missing notes. The real-data budgets count the labeled training performances. Calibration and threshold selection also use data, and the same musicians recur.

For each budget we ran three matched training seeds with 900 real updates. One condition starts from the synthetic model. Another starts from scratch. To control for the extra updates, we also replaced the 1,800 synthetic updates with 1,800 real updates, using the same learning rate schedule and optimizer restart. Each initial model is shared across the three subsequent fits. We average seed scores within a performance. The controls measure how the training signal affects this particular small classifier. Comparing against a detector with extensive prior training answers a different question.

| Labeled training performances | Real only, 900 | Real only, 2,700 | Synthetic then real, 2,700 | Change at equal updates |
| --- | ---: | ---: | ---: | ---: |
| One | 66.17 | 66.36 | 71.68 | +5.32 |
| Eight | 78.68 | 79.97 | 80.74 | +0.77 |

With one performance the synthetic initialization won on all eight historical evaluation works. The paired 95% interval was +2.93 to +7.75 points. With eight, it won on five, with an interval of −0.06 to +1.57 points. These intervals resample eight performances. They do not measure variation across different player banks or repeated synthetic pretraining runs.

With one real training performance the development procedure rejected every addition to native grouping. With eight it admitted a few high-confidence notes. The combined result reached 92.75% against 92.41% for native grouping and 92.59% with the equal-update real-only model. The more complex [Fusion pipeline](duet.md) already scored 93.61% on piano here. All these real duet comparisons are **development on previously opened material**.

## Blind transfer to other recordings

The [external protocol](../../benchmarks/hammer-transfer.md) fixed 24 different works, eight each by Bach, Beethoven and Schubert. We gave all models the first 40 seconds from sample zero of each solo piano recording. All 936 event arrays were sealed before fetching any reference CSV. The 6,716 score-aligned attacks in [MusicNet v1](https://zenodo.org/records/5120004) come from a different collection. These tracks are in MusicNet's nominal training split. They were new to our project tests. The pretrained general detector's exposure is unknown. We used no transposition, timing correction or recording-specific threshold. Every arm completed.

**Synthetic pretraining hurt transfer.** In the primary low-data comparison the gain on the original players reversed to **−8.76 points** versus equal updates on real data alone, with 3 wins and 21 losses. The paired 95% work bootstrap interval was [−12.08, −5.54]. With all eight training performances the difference was −4.12 [−6.17, −2.16]. In each case we average three seed scores within a work and give all 24 works equal weight. The first column below counts an attack within 100 ms and the second uses 50 ms.

| Detector | 100 ms | 50 ms |
| --- | ---: | ---: |
| Synthetic only, amplitude | 52.23 | 42.05 |
| Synthetic only, complex | 27.84 | 23.62 |
| One real performance, 900 updates | 44.74 | 36.82 |
| One real performance, 2,700 updates | 49.03 | 40.09 |
| Synthetic then one real performance | 40.27 | 32.63 |
| Eight real performances, 900 updates | 63.09 | 50.88 |
| Eight real performances, 2,700 updates | 64.43 | 51.10 |
| Synthetic then eight real performances | 60.31 | 48.48 |
| Native grouping, solo piano roster | **82.54** | **67.82** |

Adding the pretrained model's high-confidence proposals to native grouping reached 82.41% with eight real training performances. The one-performance condition still abstained. Recording 2477 was difficult for all models, with only 7.48% even for native grouping. It remains in the results. A separate greedy interval matcher reproduced all 1,872 exact match counts across systems and tolerances.

## Testing the role of tuning

After seeing the scores, we noticed that the synthetic-only phase detector scored 65.79% on Bach but only 6.84% on Beethoven and 10.89% on Schubert. The estimated pitch standard differed between these groups. A frequency mismatch makes a sustained partial look like a changing complex amplitude. This suggested a direct [intervention](../../scripts/hammer_tuning.py).

Keep the WAV, note labels, neural weights and thresholds fixed. Read the recording's tuning in cents from the audio estimator. Subtract the median over the 24 KRAISLER training mixtures (+9.898 cents), convert the difference to a frequency ratio and multiply every analysis frequency by that ratio. For a control, divide by the same ratio. The model still outputs the same absolute MIDI keys. No note names from the target recording are used to estimate this correction.

| Exploratory rerun, piano attack F1 | Opposite shift | Fixed | Adjusted |
| --- | ---: | ---: | ---: |
| Synthetic only, amplitude | 41.84 | 52.23 | 59.59 |
| Synthetic only, complex | 19.00 | 27.84 | 48.69 |
| One performance, real only | 42.55 | 49.03 | 56.94 |
| One performance, synthetic first | 28.00 | 40.27 | 52.72 |
| Eight performances, real only | 56.03 | 64.43 | 70.34 |
| Eight performances, synthetic first | 46.35 | 60.31 | 71.06 |

The correction recovered some of the loss. It did not explain everything. For example, the synthetic-only phase detector still trailed the amplitude detector. Composer, performer, piano, recording era and mastering chain are entangled here. This table is development evidence, separate from the original blind grade.

## Confirmation on fresh works

We [reserved 20 more works](../../benchmarks/piano-tuning.md), excluding every catalogue number from the preceding panel. There were ten Bach works and ten Beethoven works. No further eligible Schubert works remained. We ran the same three frequency grids on each anonymous 40-second prefix, using the same device, weights and decision thresholds. The only recording-specific input to the adjustment was the tuning estimate computed from the audio. The ground truth was kept apart until we saved all 840 predictions. All arms completed. A separate greedy matcher reproduced all 840 attack counts against the 5,024 labels.

The primary detector used synthetic pretraining and all eight real training performances. Its F1 improved by **9.33 percentage points**, with a 95% work bootstrap interval of **+4.25 to +14.88**. This passed the stated test for frequency calibration. There were substantial differences between the two groups of recordings.

| Primary model, attack F1 | Opposite | Fixed | Calibrated | Wins | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bach | 79.94 | 81.96 | 80.80 | 2 | 8 |
| Beethoven | 27.14 | 47.99 | 67.80 | 10 | 0 |
| **Work mean** | **53.54** | **64.97** | **74.30** | **12** | **8** |

The ten Bach recordings were already close to the training instrument's tuning. Their estimates ranged from +10.90 to +14.84 cents, compared with −7.05 to +5.82 cents for Beethoven. Many more works share a recording source than this work-level interval captures. These results do not identify a composer effect or an optimal threshold for changing tuning.

| Secondary model, attack F1 | Opposite | Fixed | Calibrated |
| --- | ---: | ---: | ---: |
| Amplitude, generated exercises | 47.00 | 55.54 | 63.19 |
| Complex, generated exercises | 27.44 | 36.20 | 52.20 |
| One real performance, real only | 44.52 | 50.30 | 58.14 |
| One real performance, synthetic first | 33.60 | 43.93 | 53.38 |
| Eight real performances, real only | 61.14 | 66.95 | 73.46 |

With calibration the eight-performance real-only control reached 73.46%. The difference from 74.30% is small. A post-hoc work bootstrap for the pretraining advantage gave [−0.01, +1.74] points. The one-performance condition still favored real-only training. The confirmation establishes a useful role for **recording-specific calibration** on this sample. It leaves the benefits of synthetic pretraining across instruments unresolved. The new detector remains experimental. The score reader still defaults to native grouping. A useful next test would vary piano tuning, stretch and decay independently during training and compare matched and deliberately mismatched instrument banks on new recordings.

## Reproduction

Complete the [KRAISLER stages](duet.md#reproduce) including the musician bank, the [neural violin](bow.md), the [Night Ferry round trip](phrase.md#reproduce) and the [research environment](../getting-started.md). Use a new local run directory structure for a clean experiment. Predictions, data and models are deliberately excluded from Git. MusicNet is credited above. KRAISLER v1.0 is by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae Won and Juhan Nam ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The [resources page](../resources.md) links the datasets and their terms.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.hammer_data train
python -m scripts.hammer_data dev
python -m scripts.hammer_fit
python -m scripts.hammer_data test
python -m scripts.hammer_test
python -m scripts.hammer_transfer
python -m scripts.hammer_real
python -m scripts.hammer_adapt
python -m scripts.hammer_adapt_grade
python -m scripts.hammer_control
python -m scripts.hammer_panel
python -m scripts.hammer_external
python -m scripts.hammer_external_grade
python -m scripts.hammer_tuning
python -m scripts.tuning_panel
python -m scripts.tuning_test
python -m scripts.phrase_listen --editions --piano
```

The [first panel](../../scripts/hammer_external.py) and [confirmation](../../scripts/tuning_test.py) check inputs and predictions before downloading any annotations. The initial transfer trial evaluates on CPU after acoustic extraction. The exploratory correction used GPU inference, so it also changes the arithmetic backend. The confirmation applies all three conditions on the same backend. The 24 works in the first panel and 19 in the confirmation are in MusicNet's standard training split. Recording 2556 is in its test split. Fitted model hashes can vary when repeating GPU training. The recorded hashes identify the original trials.

| Artifact | First SHA-256 |
| --- | --- |
| Synthetic fits and thresholds | `e84193281ffe710b59907ad37abfabfaf560b592f78046161aab3fd8933b4e2c` |
| Random exercise predictions | `a91473b276f5898edef56fdff095220e577da3b389a191792491bd3ea5091f5f` |
| Random exercise grades | `fa32a597f5c4fe36e7c64ea8ad8cb5397cf3e975d885b0aa1da1c5acb1a0adc8` |
| KRAISLER adaptation predictions | `8a38ba765397f25c82fedbf9826bdfe697f0aca18128ea310d2605feb9324483` |
| Equal-update control predictions | `a6288b117d5fac8962d038724840c61a4b744241eb50ba22a9bec41961e9d79d` |
| First MusicNet piano predictions | `3c99efef6d4ac7c0d70a618baf964f7ed93b06ae14160171a7eab8b0401ac26f` |
| First piano grades | `23413f3bc4dae0aff6e1eedd1d1e6f80ced8497e82198f58d153181074aa4e67` |
| Exploratory tuning grades | `c8ddeb9c55f95b854dc5a0207c0927511f4d05ba66dee5bdd5f10b60675607f4` |
| Tuning confirmation predictions | `e700c5a737974641f7d4a01e698a8e4ef0ce68336b703e596383698161f2ff77` |
| Tuning confirmation grades | `974c33eb0de3fca71cd4e196cce9b942520ef6802681dee92ddd5924a3dd83c8` |
