# When the pulse and the written beat disagree

**Post-opening development.** On the exposed violin and piano panel, keeping a second pulse rate after a pickup and reconsidering a short opening bar raised exact written-note F1 from **39.92% to 43.17%**. The entire gain came from two hall mixes. On Beethoven, clock agreement at labeled attacks rose from **25.92% to 47.01%**. The specialist quartet reader still recovered more complete sequences of written bar lengths. Keep it for quartet excerpts.

The [protocol](../../benchmarks/conductor.md) gives input boundaries and scoring definitions. The fitted parameters exclude each panel's historical evaluation works. We had already seen their grades and inspected failures while developing these rules. The results describe one fixed work-grouped split of exposed material. They cannot establish transfer to new music.

## What the reader hears

The [reader](../../experiments/conductor/reader.py) compares hundreds of possible clocks for a recording. All times entering inference come from the audio.

1. The [pulse bank](../../experiments/conductor/paths.py) keeps the earlier joint pulse and phase estimate. It maps low and high voices to that proposal's accompaniment and melody roles using register. Additional paths track several candidate periods suggested by autocorrelation, including half and double speed. Local tempo can bend or reset. A returning player reduces the cost of a reset.
2. The [bar search](../../experiments/conductor/meters.py) tries several groupings of each pulse path, including duple, simple triple, 3/8 and compound meters. One rival keeps the pickup fixed, splits the later pulse intervals and follows nearby attack and beat peaks. Another tests whether an apparent short upbeat belongs inside the opening bar. A separate dynamic program can change between 2/4, 3/4 and 4/4 on one pulse path. The synthetic change test passes. The real meter changes on duet 15 remain unresolved.
3. [Bar evidence](../../experiments/conductor/acoustics.py) includes bass attacks, releases, returning voices and changes in sounding pitch classes. The ranker samples twelve positions per bar to compare the rhythm and harmony with one and two bars later. It compares repetition on the same phase with repetition displaced by half a bar. It also checks for beat and downbeat peaks that a slower reading would skip.
4. A short clip with sound close to both recording edges also gets [paths constrained by the cuts](../../experiments/quartet/clock.py). The active span must be 1–48 seconds, start within 0.6 seconds of the beginning, and end within 0.65 seconds of the end. The optional [conditional logit fit](../../scripts/conductor_study.py) adjusts only these candidates. It learns from competing clocks for each development recording, rewarding correct bar edges and same-pitch attack alignment. It uses 215 distinct quartet clips and 48 Beethoven recordings.

The first pooled fit applied the short-clip preference to free performances too. It reduced duet exact-grid agreement to 20.83% and quartet agreement to 23.5%. We also examined tree-based and two-stage count and meter rankings during development. The second version limits the learned correction to the clipped paths. The free paths keep the fixed musical priors.

## Results and controls

Percentages weight the eight duet performances, eight catalogue quartet works and four symphonies equally within their respective panels. The two Beethoven columns score the same saved clocks. Only the duet column grades written notes. A complete quartet grid requires every signature and bar length, including the first bar.

| Selection | Duet written F1 | Quartet grid | Beethoven clock by measure | Beethoven clock by quarter field |
| --- | ---: | ---: | ---: | ---: |
| Historical specialist for each panel | 39.92 | 34.02 | 25.92 | 20.62 |
| One joint pulse path with rival groupings | 39.92 | 15.74 | 24.92 | 27.86 |
| All paths, fixed ranking | 43.17 | 25.88 | 28.04 | 25.32 |
| Fit without repetition, entry or harmonic-change ranking terms | 43.17 | 35.37 | 42.27 | 34.03 |
| Fit without repetition ranking terms | 43.17 | 35.06 | 43.95 | 35.70 |
| All paths and full fit | 43.17 | 35.06 | 47.01 | 38.77 |

Removing a ranking feature still leaves the same candidate bank. In particular, the pulse tracker still uses entries to allow tempo resets. The single-path control retains rival groupings but removes alternative tempo paths, the opening revision and the faster post-pickup reading. The full ranker has no fitted correction on the duets.

**KRAISLER.** The [fixed meter reader](metre.md) matched 6,156 attacks out of 15,340 estimates and 15,273 reference attacks. The new reader matched 6,637 out of 15,345 estimates. Player-aware written onset F1 rose from 59.69% to 64.74%. Also requiring the piano hand and pitch spelling gives 37.48% written F1. The 3.25-point gain in the primary metric has a descriptive paired 95% interval of 0.00 to 8.13 points. Six performances tied.

- In hall 14, a short apparent pickup became part of the opening bar. Correct written events rose from 17 to 170. The output still has 18 measures against 17.
- In hall 19, the faster reading after the same pickup recovered 65 measures against the earlier 33. Correct events rose from 22 to 350.
- The other 22 mixtures were unchanged. Initial meter stayed at 21/24 and exact grids rose from 12 to 13. Beat F1 rose from 81.59% to 82.67% and downbeat F1 from 72.82% to 74.08%. Dense repeated attacks in 05 still yield 3/4 against 2/2.

The [duet comparison](../../scripts/conductor_duet.py) retains the hand and duration allocator. All 26 distinct editions across the 24 mixtures passed schema, ledger and MIDI checks. The fixed duet writer accepts one meter with a whole-beat pickup. An unsupported reading counts as a failed edition.

**QuartSet.** Against the [linked reader](quartet-clock.md), initial meter rose from 40.98% to 49.58%. Exact grids rose by 1.04 points with a paired interval of −4.61 to +6.70. Raw grid counts were 28 and 29 of 82. Correct bar counts fell from 74.14% to 52.69%, and correct lengths fell from 49.57% to 41.53%. Brahms Op. 51 No. 1 alone lost four correct length sequences in eight clips. A correct grid appeared among the first eight alternatives for 60 clips. This panel evaluated clocks only.

**Beethoven Symphony Excerpt Dataset.** At each labeled attack, compare the predicted position with the measure coordinate converted to quarter notes, allowing an error of 0.125 quarter. The gain of 21.09 points has a paired interval of +5.20 to +37.13. Agreement on the later half of attacks rose from 21.07% to 44.24%. The original [orchestral reader](mahler.md) and this reader both matched 20 initial meters in 32 recordings. The complete sequence of nominal touched bars and signatures matched in zero and 13 recordings respectively. Twenty-three had that sequence among the first eight candidates.

| Symphony | Historical clock | New clock |
| --- | ---: | ---: |
| 6 | 13.12 | 30.62 |
| 7 | 34.14 | 77.81 |
| 8 | 40.55 | 39.36 |
| 9 | 15.86 | 40.25 |

The measure and `start_quarter` fields disagree by two quarters after the opening chord on all four takes of excerpt 15. We added the quarter-field diagnostic after noticing this. Its gain is 18.15 points on identical predictions. On excerpt 18, all four readings predict 24 bars where the annotation touches six. The historical 11.3% Beethoven result grades notes and instrumentation under a different rule.

Intervals resample whole groups with 20,000 draws and seed 6251. Four symphonies provide very little evidence about unfamiliar works. None of these intervals accounts for choices informed by the earlier grades.

## Using the clock

```python
from pathlib import Path
from experiments.conductor import alternatives, infer

model = Path("outputs/conductor/study/learned.npz")
clock = infer(d, events, model=model)
rivals = alternatives(d, events, limit=8, model=model)
positions_in_quarters = clock.position(onset_seconds)
bar_times_in_seconds = clock.time(clock.bars)
```

Supply `d["beat"]` with two 50 Hz logit curves and optionally `d["env"]` with the amplitude envelope. Supply `orchestra.evidence.Event` objects or rows of onset seconds, release seconds, MIDI pitch and player. Omit `model` for the fixed ranking. Each `Clock` has `meters` per bar, `bars` in quarter notes including the final edge, `pickup` in quarters, aligned `times` and `quarters` pulse knots, and a within-recording ranking score. Conversions extrapolate using the adjacent period. Use `clock.as_dict()` and `Clock.from_dict(...)` for JSON.

## Reproduction

Use the local graded runs of the [duet meter study](metre.md), [quartet clock study](quartet-clock.md) and [Beethoven benchmark](mahler.md). Run from the repository root with fresh output directories. No new audio, downloads or GPU pass are needed.

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.conductor_data --workers 8
python -m scripts.conductor_study all --workers 8
python -m scripts.conductor_duet --workers 6
python -m pytest -q tests/test_conductor.py
```

The measured candidate run used `--dest runs/conductor/bank2` and the study used `--src runs/conductor/bank2`. It generated 275,561 clocks for 420 distinct recordings in 62.9 seconds. Fitting, ranking and grading took 12.6 seconds. Duet export and grading took 11.7 seconds. Peak process RSS was 563 MiB in fitting. The local manifest includes times, model inputs and source hashes. The checkout base was `38e60c0` plus the study sources. The final sensitivity run reproduced the second trial's predictions and exported files byte for byte.

| Local artifact | SHA-256 |
| --- | --- |
| First exploratory clock seal | `eeabcacbf9e357ed12764301144b1c36c24ee57e1819507b5bfa1fbb1348e834` |
| Second trial clock seal | `15843f83ca63efd0693de64b226db06e30a2e426f0cdaa94b6a8a87e04b738b2` |
| Learned correction | `960cc2e5b697ce5e2de8a81a209c7d6e61f31ed67b7fcaf392d7b908a9c7d83e` |
| Final clock seal | `a3a2a499c20d558ce5ce9ec312ef275ef01977e44ac9b485a1e3cbffe1b244e4` |
| Clock report | `0f8cc3cc3785796ff850da338b5ed1e74a5932e4d3fb4a2723b9f9609dec4e83` |
| Duet export seal | `271dd1098af8bdb3b89f888e3a281a1c33fd339b8ec37cf3e4420d84a4e5f237` |
| Duet report | `596d5ed8f713ac1ea3ac0091fcd1c6986618448a26b258914aa1b3938b05420f` |

Keep the data and fitted parameters local. The linked studies give source attribution and license terms. The next test should freeze the reader on new complete performances, measure bar drift on both sides of long pauses and meter changes, and compare the specialist quartet count with the general reader's choice of written unit.
