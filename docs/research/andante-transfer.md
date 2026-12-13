# The Amsterdam Andante

**The first automatic reading failed the exact score test.** On the
1951 Amsterdam performance the reader inferred 3/4 in place of 3/8.
None of the 310 predictions in the reviewed cells matched the literal
meter together with the other required fields. The predeclared
eighth-note alternative gave 72 exact matches against 342 reference
attacks, or **22.09% F1**. The project already knew the piece and this
convention from the DuPage recording. The experiment tests a different
recording, with no companion performance or metadata supplied at inference.

[Protocol](../../benchmarks/andante-transfer.md) ·
[Input catalogue](../../benchmarks/andante-source.json) ·
[Acquisition freeze](../../benchmarks/andante-freeze.json) ·
[Forecast digests](../../benchmarks/andante-forecast.json)

## Scope of the written test

The [printed sample](andante-audit.md) covers 148 part-and-bar cells across
36 measures. We check the concert XML after joining ties. A desk match
requires physical bar ordinal, offset, pitch, duration, spelling, desk and
meter. Onset alone requires the same desk, pitch, bar and offset. All
reported F1s are percentages. Out-of-scope events are excluded and
missing parts remain misses. Only eight of the 21 inferred desks have
counterparts in this particular sample.

In the eighth-note reading 310 predictions are in scope. Another 7,838
are on those same desks outside the sample and 1,351 belong to other
desks. The reader placed 9,499 of its 9,500 proposed events. The sample
has unequal representation across desks and is not an estimate of
whole-movement performance. The source and a second check are described
in the original audit. It has not been independently human certified.

| Reading | Signature | Bars | Notes | Desk onset | Full desk | Section |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `integrated` | 3/4 | 312 | 9,500 | 29.14 | 0.00 | 0.00 |
| `earlier` | 3/4 | 312 | 9,500 | 29.14 | 0.00 | 0.00 |
| `repair` | 3/4 | 312 | 9,500 | 29.14 | 0.00 | 0.00 |
| `cautious` | 3/4 | 312 | 9,500 | 29.14 | 0.00 | 0.00 |
| `legacy` | 3/4 | 312 | 9,487 | 29.14 | 0.00 | 0.00 |
| `local` | 3/4 | 311 | 9,500 | 29.23 | 0.00 | 0.00 |
| `untreated` | 3/4 | 312 | 9,500 | 29.14 | 0.00 | 0.00 |
| `retimed` | 3/4 | 312 | 9,500 | 29.14 | 0.00 | 0.00 |
| `alternative` | 3/4 | 312 | 8,879 | 26.03 | 0.00 | 0.00 |
| `regroup` | 6/8 | 312 | 9,500 | 29.14 | 0.00 | 0.00 |
| `longer` | 3/2 | 312 | 9,500 | 19.20 | 0.00 | 0.00 |
| `rank` | 3/4 | 313 | 9,500 | 29.14 | 0.00 | 0.00 |
| `shorter` | 3/8 | 312 | 9,499 | 46.01 | 22.09 | 22.39 |
| `cautious-shorter` | 3/8 | 312 | 9,499 | 46.01 | 22.09 | 22.39 |
| `rank-shorter` | 3/8 | 313 | 9,499 | 46.01 | 22.39 | 22.70 |

These readings share evidence. The concert XML files of `integrated`,
`earlier`, `repair` and `cautious` have identical bytes. The ranked clock
did change the XML and count but also failed the literal grade. Its
shorter variant changed the correct count by just one note. No comparison
here can establish the superiority of one of those clock models.

| Eighth-note alternative, strict grading | Matched | In-scope predictions | Source attacks |
| --- | ---: | ---: | ---: |
| Cello | 25 | 50 | 71 |
| Double bass | 8 | 92 | 108 |
| Flute I | 0 | 10 | 13 |
| Flute II | 0 | 3 | 6 |
| Flute III | 0 | 0 | 0 |
| Flute IV | 0 | 0 | 0 |
| Trombone I | 0 | 0 | 8 |
| Trombone II | 0 | 0 | 8 |
| Trombone III | 0 | 0 | 8 |
| Trombone IV | 0 | 0 | 0 |
| Viola | 12 | 53 | 46 |
| Violin I | 15 | 49 | 31 |
| Violin II | 12 | 53 | 43 |

The reported meter is present and correct in 108 of the 148 cells of this
alternative. It locates 150 pitches at the exact desk, bar and offset.
The remaining disagreement includes wrong lengths and spellings.

## Whole-movement diagnostic

The separate MIDI realization is provisional. Compare only readings
declaring the **same unit**. Over the whole movement the shorter
interpretation reaches 12.55% section onset F1, 22.67% unique pitch-onset
F1 and 25.20% pitch-frame F1 on this proxy. The corresponding ranked
reading reaches 7.84%, 15.36% and 19.75%. These values go in the opposite
direction to the one-note difference on the print sample. The provisional
guide has 300 physical bars. The two shorter readings have 12 and 13
extra bars. Comparing equal-index boundaries alone misses the surplus
and says nothing about whether the same music is in those measures.

## Reproduction

The [catalogue](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/)
credits the Concertgebouw Orchestra conducted by Otto Klemperer at the
Holland Festival, Amsterdam, July 1951. The source on Liber Liber is
listed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The local study uses the first complete FLAC from the declared list,
110,020,231 stereo frames at 192 kHz. We decoded it to floating point
PCM without tags and retained both digests. The download has no prior
publisher checksum. The source identity rests on the catalogue, URL
and retained bytes. Two channels do not establish independent stereo
evidence. The local listening copy is resampled to 24 kHz. It plays
no part in inference.

The [host](../../scripts/concert_transfer.py) checks the source list,
fresh cache, runtime and 140 individual files exposed to the [offline
worker](../../scripts/concert_read.py). The study uses an RTX 3090.
A synthetic rehearsal first exposed a missing import in the sandbox.
We removed that dependency, then completed all fifteen synthetic exports
before freezing the real test. Commit `f40e3aa` pinned the plan before
acquisition and `9ec9703` pinned the predictions before grading. Work
after this point is development on both recordings.

```bash
python -m scripts.concert_transfer plan
python -m scripts.concert_transfer acquire --digest "$PLAN_DIGEST"
python -m scripts.concert_transfer read --digest "$ACQUISITION_DIGEST"
python -m scripts.concert_transfer verify --digest "$FORECAST_DIGEST"
python -m scripts.andante_reading_grade outputs/concert/andante "$FORECAST_DIGEST" \
  --out outputs/concert/andante-grade --workers 6
```

Keep each printed digest independently and supply it to the next command.
Use the local fitted assets from the corresponding code revision. A
repeat study needs fresh directories and its own digests. The first
grade seal is
`8b331986c78811da9b9e18c3503cef05abef6cc8ec16ab8c7f73ef70fa2039f4`.

We published the automatic reading and the shorter alternative locally
with [the same presentation code](../../scripts/movement_study.py).
Both have 21 parts, editable scores, score and performance MIDI,
editorial dynamics, an independent score readback with 39 players and
a listening desk. The first has a 38-page conductor PDF. LilyPond
compressed page 30 by 1.5 staff spaces. The shorter reading has a
34-page conductor PDF with no engraving warnings. Neither has received
a player or copyist review.
