# The first joint test on unfamiliar chamber passages

**Keep the specialist reader.** The new combination increased exact written-note F1 from 25.87% to 30.16% when every work counts equally. A single work with one excerpt accounted for almost that entire improvement. When we pooled the counts across all attacks, the change was slightly negative.

## What was held out

Use [QuartSet v1](https://doi.org/10.5281/zenodo.15708701) by Erika Rumbold and George Tzanetakis ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The [protocol](../../benchmarks/counterpoint.md) reserved the 246 passages excluded from the [previous study](quartet-clock.md) by flags for chords or clef changes. These are new excerpts from 20 familiar works, with possible shared performances. There were 234 distinct audio byte sequences. The prior 314 passages supplied training and development material. No new scores were opened until all four conditions for every waveform were sealed.

Every decoder received the same anonymous waveform and the same unordered string quartet roster. **Linked** reused the historical clock, attack and four-part line decoder. **Calibration** resolved neighboring pitch standards using measured tuning, string registers, open strings and tonality. It also compared each attack with the inferred desk signatures of other notes in the passage, excluding its immediate neighborhood. **Rhythm** combined the learned specialist and accent scores with support from the [new conductor model](conductor.md) for similar bar positions and duration. **Both** made both changes. It was the primary candidate.

The 121 previously opened development and historical test entries used for model selection reproduced Linked's XML exactly. On the historical eight test works, calibration alone raised the average from 24.05% to 30.97%, largely through a semitone ambiguity on one Mozart work. The rhythm change alone reached 26.35%, and the combination reached 33.29%. These numbers guided development and are excluded from the following test.

## Sealed results

All 936 predictions exported successfully. The grader reread MusicXML, counting each attack once at its exact MIDI pitch, player, absolute measure ordinal and rational offset. Written agreement additionally requires exact duration after joining sound-continuing ties. Every work has equal weight in the first three columns. Pooled counts include 30,474 reference notes. Grid agreement requires the full sequence of meters and measure lengths for a clip.

| Reader | Attack F1 | Written F1 | Including spelling | Correct / predicted | Pooled written F1 | Grids / 246 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linked | 33.57 | 25.87 | 24.36 | 7,042 / 27,355 | 24.35 | 83 |
| Calibration | 34.76 | 26.88 | 25.31 | 7,143 / 27,355 | 24.70 | 83 |
| Rhythm | 36.37 | 29.07 | 27.73 | 6,786 / 27,348 | 23.47 | 80 |
| Both | 37.64 | 30.16 | 28.77 | 6,902 / 27,348 | 23.87 | 80 |

The primary change was +4.29 percentage points with a paired 95% work bootstrap interval of −1.39 to +13.80. Nine works improved, ten regressed and one tied. The interaction between changes was +0.09 points. Keeping only the first entry for each distinct waveform gave 26.01% versus 30.40%. No complete edition passed.

In a post-grade sensitivity check, Mozart K. 464 gained 84.38 points and Mozart K. 387 gained 18.88. Removing K. 464 alone reduced the mean gain to 0.07 points. Removing both gave a loss of 0.97 points. The existing note allocator still assumes four single-note lines. It can discard real double stops. A better experiment would expose additional voices and evaluate them separately, keeping both readings of ambiguous pitch and meter available until phrase evidence is strong.

## Reproduce

Start with the [quartet study](quartet-clock.md#reproduce) and [conductor fit](conductor.md). Run from the repository root in the research environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.counterpoint_data
python -m scripts.counterpoint_round --workers 8
python -m scripts.counterpoint_grade "$SEAL"
```

Set `SEAL` to the prediction digest printed by the second command and retain it before running the grader. The versioned acoustic cache reproduced all 300 original observation dictionaries (234 mixture and 66 edge views) array for array. Inference and export took about 62 seconds on eight CPU workers after acoustic caching. The first grade stopped at two files, 2365-4 and 2383-6, where a tie crossed a voice split. The [extended reader](../../scripts/counterpoint_reference.py) routes an open tie to the unique child continuing the same pitch. We kept both reference files unchanged and verified the original seal again before grading all 246 entries. Regrading gave identical results.

| Artifact | SHA-256 |
| --- | --- |
| Catalogue subset and anonymous audio mapping | `bfaabe088fcf60a924b28c101aaa819d4c2c66d2d77c4fd2b57bda846db8eadc` |
| Frozen inputs | `e15f98357acf8009fdda4b81e9997fd1155651163d9988ea1d455395ac8237d2` |
| First prediction seal | `d47df3a00cb99fe6c21ec12883444b53ba0135fae393918db5dbf7674cb6238b` |
| Complete report | `8a8d9f6c33ec6a2cf7a0f7117c233e7b82330e5f4f0b9d9d61e9b86070a9c25a` |
