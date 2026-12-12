# Player adaptation on disjoint recordings · round 1

## Decision before running

Does estimating a player’s tone on a separate passage improve the written staff assignment for an unheard passage? The primary comparison is the **unweighted mean of per-work F1** for exact pitch, player, measure, within-bar onset and written duration. Use the fixed, unordered quartet roster for the primary test. Report the audio-only string specialist separately.

Advance the model only if same-recording adaptation beats the shared model and both controls on that primary metric. Show individual wins, ties and losses, the pooled counts, changes of staff and a paired bootstrap interval resampling works. A tie, weak evidence or a reduction in audio error alone is insufficient to change the default.

## Selection

Use the [fixed manifest](adaptation.json) of [QuartSet v1](https://doi.org/10.5281/zenodo.15708701) by Erika Rumbold and George Tzanetakis, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Archive member identifiers, CRC values and input digests identify the material. The [catalogue](https://github.com/erumbold/QuartSet/blob/main/quartset-metadata.csv) supplies eligibility information. No notes, key, tempo, measure count, work or recording identifiers enter the transcriber.

- Exclude the previously studied Mozart K. 465 and Beethoven Op. 18 No. 5, including their other movements.
- Require an opening excerpt numbered 0 and a later excerpt numbered 3 or higher. Each must be at least ten catalogue seconds long, with no flagged chordal playing or clef change. Keep the longest eligible opening per composer and catalogue number, breaking ties in catalogue order. Use the first eligible later clip for fitting.
- Test on the opening, fitting on a separate, later passage. This is offline adaptation. The direction allows an independent check against the beginning of the original recording. Reject duplicate audio and check for overlap. Preserve each test result, including failures.
- Pair every work with another work from a different source using a one-to-one assignment with seeded random costs. The four source labels include archives. They cannot establish that the performers are disjoint. No supervised learning on any target recording is allowed. Pretraining exposure cannot be ruled out.

## Fixed conditions

1. **Shared** uses the procedural family profiles and no player adjustment.
2. **Same** fits bounded adjustments from exposed harmonics on the calibration clip. Part assignments for that fit come from the shared decoder.
3. **Other** transfers the adjustments of the paired unrelated recording.
4. **Shuffled** permutes the same fitted player adjustments, preserving the destination instrument families.

Freeze the code and calibration states before processing test excerpts. Compute one set of acoustic candidates and a single pulse map per recording. Hold selection, timing and register priors constant across conditions. No adaptation on test notes. Hash predictions before opening reference files. Preserve the first pass separately from later experiments. Unsupported cases and score parse failures must be disclosed. Do not select favorable works after grading.

## Additional diagnostics

- Report exact written F1 without staff identity, conditional assignment of correctly timed pitches, player changes from shared and swaps of the two violins. Distinguish changes of label from demonstrated corrections.
- Use [MusicNet](https://doi.org/10.5281/zenodo.5120004) reference onsets only where the corresponding full audio can be matched independently by waveform. Use exact pitch and a 100 ms tolerance with one-to-one matching. Collapse the violins for instrument-family scoring because these labels do not identify their individual desks. Do not infer onset timestamps from the predicted notation.
- Report waveform and Fourier errors on the identical test mixtures, compute time and peak memory. A phase-conditioned resynthesis is diagnostic and may use measured carrier phase. Treat it separately from predictive instrument accuracy.
- Save concert MusicXML and verify it against the internal events. Grade ordinary attacks with exact rational positions after merging ties. Report grace events separately. Give no octave, meter, player permutation or tempo rescaling credit.

## Secondary analysis specified before test inference

A one-parameter tilt-only ablation uses the same calibration estimates as the larger model with all 16 partial corrections disabled. It is an additional diagnostic. The four primary conditions and decision rule above are unchanged.

After locking predictions, compare written-note recall within disjoint groups defined from the calibration score of the same player. Separate repeated pitches, unfamiliar pitches inside the calibration register and pitches outside it. Also report attacks in pitch-class combinations absent from the calibration score and whether the notated key signatures actually differ. An unfamiliar chord is not evidence of a change of key. These reference scores are for grading only.

For score errors, always include the original failed attempt. Assign a zero primary F1 to a missing prediction. When a reference cannot be parsed, flag it explicitly and repair the grader against the identical sealed predictions. The recording-specific diagnostic borrows phase and envelope. The dry-render control uses only proposed notes and frozen synthesis parameters at a common velocity. Neither audio metric may override the score criterion.
