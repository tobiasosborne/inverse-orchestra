# When the orchestras disagree about time

The two Andante recordings independently led to different bar counts.
A long run in one recording had a sustained 3-to-2 counting error
relative to the other. We can borrow a local pulse from a second
performance and still hear each note and assign each desk separately.

**This experiment uses two recordings of known music.** The [single
recording trial](andante-transfer.md) stays separate. We examined both
earlier results and a pilot alignment while designing this experiment.
These are development comparisons. The synchronizer never sees a
score reference. It listens to the two recordings, then compares
their inferred clocks. The original 3/4 choice fails the literal
meter test in every paired reading. All comparisons below use the
same optional halving of written values, informed by the earlier
DuPage grade.

## What moved

The [1951 performance](../../benchmarks/andante-source.json)
and the [2004 performance](https://archive.org/details/dupageso-2004-05-22)
have 573 and 622 seconds of audio respectively. We found a strong
spectral match at the opening. From about 96 seconds on the DuPage
timeline, the inferred Amsterdam bars shorten to roughly 1.15 seconds.
DuPage remains near 1.95 seconds. Allowing for the difference between
the playing speeds, the counts separate by twelve full bars. By the
next stable passage the two lines are moving together again.

The [local decision](../../experiments/performances/counts.py)
uses only changes in inferred bar phase and tempo continuity in each
performance. When the evidence favors one pulse, transport that part of
the clock and retain the other recording's measured attacks and chair
identities. Preserve time in seconds at both boundaries. An inconclusive
dispute leaves both clocks alone. The stricter control only changes a
count if the difference spans at least two measures. It corrects the
twelve-bar disagreement and leaves the smaller disagreements alone.

## Results

The [grader](../../scripts/andante_reading_grade.py) re-reads both
concert XML files with no fitted shift or scaling. The first two F1
columns cover the same known **342 source attacks in 148 cells of 36
physical measures**. Desk onset requires pitch, desk, bar and rational
position. Exact adds meter, spelling and duration. The remaining columns
are diagnostics against the separate MIDI performance over the full
movement, with a tolerance of 1/12 quarter for onset and a 1/8-quarter
grid for pitch presence. Every percentage refers to the same 3/8
alternative. The nominal MIDI grid has 300 bars.

| Recording and method | Bars | Exact, matches / in-scope proposals | Desk onset | Exact | Proxy section onset | Proxy unique pitch onset | Proxy pitch frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1951, own clock | 312 | 72 / 310 | 46.01 | 22.09 | 12.54 | 22.64 | 25.22 |
| 1951, transport entire other clock | 303 | 44 / 327 | 35.87 | 13.15 | 30.84 | 50.61 | 51.11 |
| 1951, local decisions | 301 | 73 / 339 | 42.00 | 21.44 | **40.22** | **63.35** | **64.02** |
| 1951, changes of at least two bars | 300 | 93 / 341 | 49.78 | **27.23** | 37.43 | 60.05 | 57.99 |
| 2004, own clock | 303 | 57 / 218 | 38.21 | 20.36 | 31.78 | 50.48 | 53.33 |
| 2004, transport entire other clock | 312 | 41 / 258 | 30.33 | 13.67 | 10.24 | 18.42 | 25.18 |
| 2004, local decisions | 304 | 58 / 219 | 38.86 | 20.68 | 31.74 | 50.49 | 53.11 |
| 2004, changes of at least two bars | 303 | 57 / 218 | 38.21 | 20.36 | 31.78 | 50.48 | 53.33 |

The full clock transfer hurt the exact sample in both directions. The
local rules disagree about which smaller changes help. A count of 300
does not establish the right placement of any particular measure. The
sample and the whole-movement proxy favor different policies. Report
both. The `native` control reproduces each original integrated ledger
exactly. All paired controls retain its desk assignments while halving
lengths. The older single-recording shorter edition allowed reassignment,
so its proxy measurements differ slightly.

## Synchronization and controls

The [alignment](../../experiments/performances/warp.py) averages channels
and resamples to 12 kHz in blocks. It estimates tuning from distinct
spectral peaks. Positive local pitch contrast, chroma and changes in
partial energy supply a 25 Hz feature sequence. A coarse path at 5 Hz
constrains a second, fine alignment with local slopes from 1/2 to 2.
No predicted attacks or labels influence either path. For this pair
the mean cosine similarity is 0.712 on 13,176 path knots, 0.482 under
linear stretching, and 0.426 against four circular shifts of the path.

The gate requires mean similarity at least 0.55 and a margin of 0.14
over circular shifts, plus compatible opening, pickup and fixed meter
for clock edits. It can abstain. A [development check](../../scripts/performance_controls.py)
using the twenty BSED excerpts and their four performances compared all
six genuine pairs per excerpt. For each pair we also replaced the
second performance by one of similar length from another excerpt,
without reusing an unordered control pair. All 120 same-excerpt pairs
passed the **spectral gate** and none of the 120 controls passed. The
median margins were 0.356 and 0.056 respectively. Some excerpts share
a symphony and recordings enter multiple comparisons. This checks
eligibility for matching, not note alignment accuracy, count correction
or transfer to new repertoire.

## Limits of the comparison

The synchronization assumes the same traversal from beginning to end.
A cut, an omitted repeat or a long pause can defeat that assumption.
A high mean similarity can coexist with a bad local path. The choice of
which clock to borrow uses local tempo smoothness. It can prefer a
regular miscount over a genuine change of pace and cannot catch an
error the two clocks share. Brief nonzero differences can disappear
when estimating stable spans. The method also removes only fractional
tuning offsets, so crossing a semitone boundary can break a real match.

The [subsequent vocal experiment](bridge.md) checks a second alignment,
relative register and local alternatives. It measures errors over
deliberately removed passages. The original bar-count experiment above
retains the first algorithm and all its original results.

## Local reproduction

Use the two complete original study bundles. The experiment binds both
waveforms to their original seals. The commands create new outputs and
do not modify either first score.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.performance_pair \
  --take data/mahler/2.mp3 outputs/movement/andante \
    f927e8b15cb743ce77f6daa4d70bdf2572af2511b49b15c5eea76d676c013605 \
  --take runs/concert/andante/performance.wav outputs/concert/andante \
    db555d32a43f0bff3cf52a882af011c82f8a3c89b71525622698adbb1adb9b0c \
  --out outputs/performances/pair-1 --workers 6
python -m scripts.performance_controls --out outputs/performances/gate
python -m pytest -q tests/test_performance_pair.py
```

Supply each [paired submission](../../scripts/performance_pair.py)
and its independently saved seal to `scripts.andante_reading_grade`
as in the [original diagnostic](andante-audit.md).

| Record | SHA-256 |
| --- | --- |
| Alignment | `c9efb66b8e65460149c14fcceba7edf023b76c5255007627ea8c8ab5984c3ae1` |
| Left, DuPage | `1b56b73d6895f916743d3460d0239d6bd4a32f4a19bab03e0a332d8c09aeb575` |
| Left grade | `0f5130c49efd679374874d30f7272c42773512103284a4d8c6630beed7ae0a7b` |
| Right, Amsterdam | `bfb33bb59eb1e6b870ac4c97cd80b55cb5de67a96a91a39d81ea2ddb4a733856` |
| Right grade | `6876b5f64b5ff8e951778d9d0b003b8de5d748e4f0874c863c982be296fa7c27` |
| Pairing controls | `0b5ea6e0805a8bd624f5f2b41002703c1168b631a9dba67e174e9c6f0ef92522` |
