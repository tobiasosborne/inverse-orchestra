# Quartet clock · frozen work split

Can a decoder that considers several plausible clocks recover more *written* music on genuinely different compositions? The first player adaptation panel made very few exact written matches even when the predicted pitches were right. This experiment targets that failure.

## Split before inference

Use [QuartSet v1](https://doi.org/10.5281/zenodo.15708701) by Erika Rumbold and George Tzanetakis, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [catalogue](https://github.com/erumbold/QuartSet/blob/main/quartset-metadata.csv) SHA-256 is `ed216d53e940793ed6a70d8b10f448a01edf14f51cf70652a7419f1071f0cf9d` and the ZIP MD5 is `ba8e1b46c837dfa63d4c33db5cb3fe8a`. Include every excerpt marked No for both Chords and Clef Change. Do not select by speed, duration, number of bars, key or test performance. Some flags have been inaccurate. Score all reference attacks, including any unflagged double stops.

Group by composer and catalogue number across movements and performances. The 13 works in the [previous panel](adaptation.json) or [earlier pilot](quartset.json) are development only. Of their 232 eligible excerpts, hold out Mozart K. 421, Dvořák Op. 96 and Beethoven Op. 132 (39 clips) for iterative development. Use the other 193 for fitting. A final version may refit on all 232 before opening the test.

The remaining **82** clips, from eight catalogue works, are the only primary test. All are new to this project as quartet transcription targets. There is no guarantee of separate performers or recordings absent from the acoustic models' pretraining.

| Work | Clips |
| --- | ---: |
| Beethoven Op. 18 No. 1 | 8 |
| Beethoven Op. 18 No. 6 | 5 |
| Beethoven Op. 59 No. 1 | 6 |
| Beethoven Op. 95 | 7 |
| Beethoven Op. 135 | 14 |
| Brahms Op. 51 No. 1 | 8 |
| Dvořák Op. 51 | 24 |
| Mozart K. 590 | 10 |

## Decision and information boundary

- Both systems receive concert audio and the same unordered roster of two violins, viola and cello. The baseline is the existing string decoder at `3bb7558`. The new system must predict a single score for each clip, including meter and time scale. It may keep alternatives for analysis. No reference-based choice among candidates is allowed.
- The corpus builder assigns anonymous file digests. The transcriber must not receive composer, archive ID, filenames that encode identity, catalogue metadata, score, alignment or timing labels. Original duration and evidence computed directly from audio are permissible. Use features from pretrained models with the same pinned weights for both systems.
- Development access to reference notation, including for clock learning and error analysis, is intentional. Test notation stays inside the archive until both predictions are saved and hashed. Retain the first predictions, all failures and the hash of the source and model state. Later changes guided by the test are development only.
- Primary outcome is exact written-note F1. Match MIDI pitch, player including violin identity, measure index, exact rational onset within the bar and duration after joining ties. Aggregate within each clip, average clips within each work, then weight works equally. A missing prediction scores zero. No staff permutation, tempo rescaling, transposition or post hoc pickup correction. Test reference parse problems are grader failures. Repair against unchanged predictions and disclose remaining exclusions.
- Also report pooled counts, per-work results, 95% paired bootstrap intervals over works, exact written matches without player, elapsed musical position with duration, meter, grid, spelling and grace diagnostics, and evidence of invalid exports. Do not call matched written events a perfect edition. Preserve the baseline if the new mean fails to increase or an improvement depends entirely on one work.
- Runtime and memory must fit a single workstation. Retain an inspectable MusicXML score for each prediction and check exports against the note ledger. The first aim is a reproducible gain, with full accuracy still the long-term requirement.

## Selection before the test

Choose **linked** as the primary model. It uses the original clock ranker from `9675e30`, plus supervised onset, note duration and continuation classifiers and an additional acoustic view of a truncated opening. The player assignment uses a beam of 48 and link weight 0.8. Refit on the development pool after merging the validation fold.

The comparison contains **baseline** (prior string decoder), **clock** (first ranker and initial quantization), **linked**, and **accents** (a secondary combination with relative harmonic and phrase evidence). On the 39 development clips the equal-work primary F1 values were respectively 5.87%, 32.35%, 36.29% and 34.08%. The accent extension had mixed results in cross-validation and lost on the three development works. It cannot replace linked after the test. The additional models diagnose the source of any change.

The manifest SHA-256 is `acd3b7d6fa778495b0c47f15c8ffb35f5e803d049d3946471921e56ca84a2819`. Waveform hashing revealed 188, 37 and 79 unique inputs in fit, validation and test. Duplicate WAVs never cross partitions. Learn once per distinct development WAV and save one prediction per distinct test WAV. Grade every clip against its own reference. Report sensitivity to keeping only the first entry for each hash in catalogue order. Pretrained features were cached before the final model freeze. No prediction on a reserved work was graded or used to select a variant.
