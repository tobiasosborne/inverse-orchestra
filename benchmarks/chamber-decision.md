# Frozen chamber comparison

The [selection and scoring protocol](chamber-transfer.md) governs. The current reader and the decisions here were developed on ten URMP mixes. Exclude both arrangements of a composition when making development fold predictions. Hyperparameters and rules were chosen on that panel. The separate transfer panel contains 24 recordings across 17 work abbreviations. No test annotation, score, stem or MIDI is used to prepare a prediction. No claim is made about the training history of external acoustic networks.

## Scope of inference

The reader sees one complete mono recording and, for assisted arms, a sorted list of section identifiers. The order and identity of individual players within a section are unknown. All arm names below refer to [the same renderer of written notation](../symphony/chamber.py). Each arm must supply a prediction or a failure record before grading.

- **Main test.** Compare `adapted` to `shared` on work-balanced `section100`. Both have identical pitches, measured onsets, note proposals, vocabulary and player inventory. The hypothesis is that specific tone and register information improves instrument assignment. Require the paired lower 95% work bootstrap limit above zero against `shared`, `permuted` and `other` before crediting an acoustic gain. For promotion into the score reader also require an improvement against all three controls on exact nominal section spans. These are exploratory intervals across a small panel, without a familywise adjustment.
- **Timing interaction.** The same pair using the conventional conductor clock is `calibration` versus `baseline`. Contrast these four scores with the same phrase duration rule. Every clock sees the same unlabelled attack proposals. The complete chamber ranking, pickup decisions and pulse improvements operate independently of the instrument predictions. Keep the highest ranked clock even if the numeric margin is small. Save alternatives and flag a margin below 0.15 or an absent rival for review. A margin is not a calibrated probability.
- **Separate constraints.** `native` uses direct primary probabilities restricted to the roster and range. `independent` uses the common acceptance mask. `trajectory` adds a 24-state search and cross-view balance. `lines` adds the fitted transition score. `shared` then adds the fixed library spectrum. `portfolio` adds the independent synthetic and recorded exercise classifier to the adapted score. `unisons` adds at most one more desk per pitch proposal using the gap and waveform model. `old_lengths` uses the unison inventory without the final phrase-duration rule.
- **No roster.** `audio` and `audio_native` estimate their inventory before the actual roster is presented. Estimate one to six players from the 82nd percentile of simultaneous sounding pitches after shortening each release by at most 25 ms. Rank unordered combinations from the same twelve-family vocabulary, with weak register, homogeneous group and repetition preferences. A second violin or trumpet is conventional. Other repetitions cost 2.4 ranking units, selected during development. The first variant uses a quarter weight on the classifier trained on matched synthetic and recorded notes. The second omits it. Report both exact multiset agreement and transcription quality. The roster-assisted arm remains the primary test.

## Controls and thresholds

The [trained reader](../scripts/chamber_fit.py) uses a common 0.35 note threshold. It links up to 20 recent attacks. A 0.35 second-player threshold applies only to the unison and estimated-inventory arms. The shared spectrum models attack and sustain at three dynamics. The per-chair fit uses deviations from the same spectrum, plus a mean of detector embeddings. It discounts distant pitches and subtracts every anchor within 1.5 seconds of the queried note. A global preliminary line search still sees the entire performance. `permuted` rotates these corrections between desks. `other` uses unrelated development recordings of that instrument. A desk without a donor has zero relative correction.

The `opening` control learns the chair profiles from the opening 35% only, including a separate prefix line search. Apply the corrections after a 1.5 s guard and grade the final 50% separately. This isolates the source of the chair profile. Network analysis, timing and shared proposal extraction still have full-recording context. No test examples are pooled.

The [graded MIDI](../docs/research/chamber-reference.md) supplies exact playback positions. A wrong specified instrument program, invalid channel order or inconsistent concert pitch excludes the affected file's written comparison, preserving all performed attack metrics. Report coverage. Absolute nominal measures assume tick zero begins a bar. Report corroborated measures separately. A MIDI release off the notation grid receives no rounding credit. The printed units cannot always be determined from the sound. Score the actual primary export without correcting it by hand.

## Locked inputs

- Trained reader SHA-256 `8893c9d1c163bdb14e02421f613f659e26188919cdaa2c7ec790ce1e43ac2151`
- Iowa bank SHA-256 `0ca933de932a6b015d229fae4b06bf5dea806741aa330d1e5777aafbd9e14684`
- Exercise classifier SHA-256 `f453341829e2ebd90bff482c36a0904b2ba05c8400c969c4f4492e561f761ad3`
- Use the default pinned models, 16 kHz pitch detection, the mix plus ±2-semitone rate shifts and the GPU backend for the test. The arm and export settings are common to all works.

Save the first prediction seal externally. Grading fetches the missing answer files after checking that seal. Retain every original prediction, including failures, in any later analysis.
