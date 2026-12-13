# When one desk plays three against two

**No change in the primary exact score.** In DuPage, a new timing
reader recovered 34 more double-bass notes with the right pitch,
desk, bar, signature, onset and duration. All 34 used a flat where
the print used its equivalent sharp. Exact matches in the complete
reviewed sample stayed at 57. Amsterdam stayed at 72. In a separate
control, revising lengths with an existing algorithm added 22 and 31
exact matches respectively. Keep the two effects separate.

[Design and prior exposure](../../benchmarks/subdivision.md) ·
[First forecasts](../../benchmarks/subdivision-first.json) ·
[How a pitch error differs from a notation error](andante-audit.md)

## Why the first approach missed these figures

The original [quantizer](../../symphony/quantize.py) allows a ternary
grid in 24-tick cells. It groups a 3/8 bar as a single 36-tick cell,
where only binary candidates compete. All parts also have to agree
on one subdivision. This can prevent a line of triplets in one part
even when the rest of the orchestra clearly divides the beat in two.

The [new reader](../../experiments/subdivision/rhythm.py) looks at each
desk independently on an unchanged clock. Divide a measure into
denominator units no longer than a quarter. Within each full unit,
compare a mixture of straight grids with three and six evenly spaced
positions. Use a periodic Gaussian onset density with an outlier
component. Neighboring attacks within 34 ms divide their votes to
avoid counting a chord as several independent observations. A dynamic
program charges for switching subdivision. Short partial beats remain
unchanged.

[Rewriting](../../experiments/subdivision/__init__.py) moves only
supported ternary attacks within 135 ms of the corresponding observed
time. It rejects conflicting same-pitch moves and preserves written
event identity. A short articulation in a regular run can take one
whole slot. Other stops may round to a multiple of that slot. One
control changes only onsets, except where a length must shrink to avoid
an overlap or crossing the end of the score. Voice numbers are reassigned only
where necessary. All 292 [editions](../../scripts/subdivision_predict.py)
passed ledger, MusicXML and MIDI readback before grading. Deterministic
duple-against-triple examples round-trip in 3/8, 3/4, 4/4 and 6/8.

## What reached the page

These are **previously inspected, reference-informed development
cases**. The first comparison takes the same shorter-unit alternative
from each single concert. The printed unit was chosen after the
earlier results. The original automated units still yield zero
exact notes in both concerts. Both calculations below use the same
sample of 342 notes in 148 cells across 36 measures. Most orchestral
desks and measures lie outside the sample.

The [stage audit](../../scripts/andante_stages.py) counts identical
pitch, desk and bar first. Each successive column adds a requirement.
All rows below have the correct meter where the onset already matches.
The final column includes matching spelling. No time warping, pitch
transposition, desk permutation or best-of choice enters the grade.

| Hearing and revision | Predictions in scope | Pitch in bar | Also onset | Also length | Also spelling |
| --- | ---: | ---: | ---: | ---: | ---: |
| DuPage, original | 218 | 137 | 107 | 57 | 57 |
| DuPage, **desk** | 218 | 137 | 128 | 91 | 57 |
| DuPage, common division | 218 | 137 | 129 | 92 | 57 |
| DuPage, onsets only | 218 | 137 | 128 | 57 | 57 |
| DuPage, previous phase and length rules | 218 | 137 | 107 | 81 | 79 |
| Amsterdam, original | 310 | 187 | 150 | 72 | 72 |
| Amsterdam, **desk** | 310 | 187 | 150 | 72 | 72 |
| Amsterdam, common division | 310 | 187 | 153 | 76 | 72 |
| Amsterdam, onsets only | 310 | 187 | 150 | 72 | 72 |
| Amsterdam, previous phase and length rules | 310 | 187 | 150 | 103 | 103 |

On the main DuPage comparison, 1,492 written notes belonged to
unmapped staves and 7,087 to mapped staves outside reviewed cells.
There were 15 unwritten attacks. The corresponding Amsterdam counts
were 1,351, 7,838 and one. The [standard grade](../../scripts/andante_reading_grade.py)
and stage audit give identical onset and final counts.

The bass supplies 108 of the 342 answers. DuPage bass onset matches
went from 19 to 40 and correctly timed spans from one to 35. Amsterdam
bass onsets stayed at 41 and spans at eight. Outside the bass, the
two main comparisons leave correct spans at 56 and 64 out of 234
respectively. This result gives little evidence of a benefit from
choosing the grid separately per desk. With no cost for switching
subdivisions, DuPage lost five exact matches and Amsterdam tied.

### With two recordings

Changing only the grid after the [paired count repair](performances.md)
gives 93 to 102 correctly timed Amsterdam spans and still 93 including
spelling. In the exposed bass figure the recovered Amsterdam attacks
are often separated by about four ticks, but shifted in phase relative
to the estimated beat. Overly fine subdivisions can fit this mismatch
and still assign the wrong subdivisions. On the [paired acoustic
reading](corroboration.md), DuPage moves from 64 to 106 before spelling
and from 64 down to 61 when spelling is required. Amsterdam moves
from 97 to 106 before spelling, retaining 97 after. In the paired
DuPage reading the bass accounts for 45 new timed spans. The rest
of the sample loses three.

### Effects on the existing chamber panel

Using the original 34 audio-only URMP readings, 415 onsets moved
and 570 lengths changed. Pitch, section and elapsed-onset matches fell
from 9,559 to 9,558. Adding exact MIDI durations gave 6,043 matches
both times. The 34 recordings retained 3,659 exact nominal spans.
For the nine exposed Cambini performances, exact elapsed pitch onsets
rose from 6,692 to 6,821 and named duration matches from 3,247 to
3,344, a change from 11.36% to 11.81% F1 with equal work weights.
Only two recordings changed, with a gain of 98 and a loss of one
named span. The single anonymous staff makes the common-division
and per-desk arms identical there. Neither result supports changing
the general reader.

## Reproduction

The local source editions, their receipts and the licensed grading
inputs must already be present. The commands require new destinations.
Use the corresponding receipt from the preceding forecast as each
seal argument.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
python -m pytest -q tests/test_subdivision.py tests/test_andante_stages.py
python -m scripts.subdivision_predict --out outputs/subdivision/first
study=outputs/subdivision/first
python -m scripts.andante_reading_grade "$study/dupage" "$DUPAGE" --out "$study/dupage-grade"
python -m scripts.andante_reading_grade "$study/amsterdam" "$AMSTERDAM" --out "$study/amsterdam-grade"
python -m scripts.andante_stages "$study/dupage" "$DUPAGE" --out "$study/dupage-stages"
python -m scripts.andante_stages "$study/amsterdam" "$AMSTERDAM" --out "$study/amsterdam-stages"
python -m scripts.subdivision_grade "$study/chamber" "$CHAMBER" --out "$study/chamber-grade"
python -m scripts.subdivision_grade "$study/live" "$LIVE" --out "$study/live-grade"
```

| Grade | First SHA-256 |
| --- | --- |
| DuPage | `920b3b7dbc1e8e6e4b1609201bbcd0e0f6b0445a0974a366bd2609f9391a05ad` |
| Amsterdam | `a508f48fcec12195f57f93f99bcfc09034f523e7be11f37026bcf55126154f40` |
| DuPage stages | `a240114cf6e2855be516a732d23b0de8418b86274a6351fe52b49e243e57a7c9` |
| Amsterdam stages | `13eb3c6271d64fc500c341805d26e454072520530717671580a7dc88ef39c052` |
| Chamber | `5fb37ec934a11e2411f3fdef221d97d34e9229e67d49fd61474e9edfe3219e0b` |
| Live | `9d2a523076cb027caca7da188bf889b9e24e74f61b845fe20f7dee397a9eabe9` |
