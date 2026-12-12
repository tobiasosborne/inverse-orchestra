# Violin and piano · room transfer

**Question.** Can we improve assignment and unison recovery using a calibrated instrument model while keeping note timing stable across different acoustics?

Use [KRAISLER v1.0](https://doi.org/10.5281/zenodo.21082251) by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae Won and Juhan Nam ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The dataset has 20 excerpts by the same two performers. Three mixes of one performance are correlated conditions, never independent examples. Instrument stems were recorded in separate rooms and the effects are added. This tests transfer between excerpts with the same players and processing variation. It cannot establish unseen performer or real hall transfer.

## Before fetching the development labels

Use a fixed ID split throughout. Assign IDs congruent to 1 or 2 modulo 5 to training, 3 to development, and 4 or 0 to the final panel. The IDs are sampling keys only.

- Train on 01, 02, 06, 07, 11, 12, 16, 17. Isolated tracks and annotations are allowed here.
- Develop on 03, 08, 13, 18. May use these for model choice and refit before the final test.
- Test on 04, 05, 09, 10, 14, 15, 19, 20. Fetch only the mixtures before prediction. Withhold scores, alignments, performance MIDI, beat labels and isolated tracks. Preserve the first prediction of each condition and its hash. Pretraining exposure is unknown.

## Evaluation

- Input is one anonymous mono WAV and the knowledge that a violin and a piano are playing. Do not pass archive identity, acoustic condition, other mixes of the piece, score information, time signature, composer or tempo into the transcriber.
- Strong reference point for pitch and attack is the pinned acoustic detector's repaired proposals. Also compare the native grouped instrument labels mapped to the two-player roster and a simple register assignment. Declare the roster mapping and primary decoder before final inference.
- Primary end point is instrument-aware onset F1. Match MIDI pitch, player and onset within 100 ms one-to-one. Count doubled pitches on separate instruments. Use recorded key times from the piano MIDI, and the published violin note annotations. No estimated shift against the reference. Average the three conditions per piece, then give each piece equal weight. Report paired bootstrap intervals over pieces, per-room and per-piece outcomes, pitch-only F1, 50 ms sensitivity, note releases, instrument-specific counts, double recovery and failures. Missing predictions count as zero. Bind any claim of generalization to this test.
- Report written notation separately if produced. A convincing playback or good onset F1 is not an exact written score. No test score may select the winning tempo, spelling, hands or other reading.
- Keep audio, scores, learned weights and annotations outside Git. Only publish evaluation code, hashes, aggregate measurements and attribution.

## Selection before test inference

The primary result is **fusion** against **grouped**. These rules were fixed after development and before computing any final classifications or opening any evaluation labels.

- **Register** assigns repaired notes at MIDI 65 or above to violin and the rest to piano. **Grouped** uses native grouped events, mapping zero-based GM 40–45 and 48–51 to violin and everything else to piano.
- **Separated** takes all repaired notes on each predicted stem. **Direct** fits the same two independent player decisions and timing regressions as Fusion, using only mixed evidence and no separation. **Fusion** combines mixture and predicted-stem evidence with measured partial energies. Both learned models use a 60% boosted-tree and 40% extra-trees blend, a .48 decision threshold for piano and .35 for violin, and no violin below MIDI 54. Thresholds were selected on the four development excerpts. No development refit.
- The separator trained on remixes of the eight training excerpts for 3,000 steps. The other models trained on the same eight excerpts. All three conditions of one performance stay together. The test condition and piece ID are excluded from inference. Mixture features, harmonic bands and separated candidate events were cached using only anonymous audio and frozen weights. Each test prediction is sealed before the first reference is fetched.
- Unisons are one-to-one pairs of same-pitch reference attacks on piano and violin up to 100 ms apart. Both labeled attacks must be recovered in the full one-to-one matching. A pair receives no credit if only one is recovered. Each condition contains the same reference events. Repeat counts across conditions are not independent.
- For release scoring, compare to actual key release for the piano and annotated end for the violin. Require an absolute error at most 50 ms or 20% of reference duration, whichever is larger. Zero-length reference notes still count. Report failure cases and show the difference between recognition of note events and an edited symbolic score.
