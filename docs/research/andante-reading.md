# Hearing and spelling the Andante

**The revised Amsterdam study matches 191 exact written events from
341 predictions against 342 printed attacks, or 55.93% F1.** This is
an exposed, deliberately uneven sample of 36 measures. It uses a time
map derived from two concerts and a previously identified choice of
printed unit. On DuPage, 79 of 218 predictions matched, for 28.21%.
Both original automatic readings still score zero on this measure.

Use the local `outputs/andante-desk/index.html` to hear the before and
after readings and inspect the four conductor scores. The reference
data never appear in the player. The base button selects the same
alternative clock as the revision, so the two have the same physical
bar times in each concert. It does not select the original automatic
3/4 reading.

[Clock and unit choices](performances.md) · [Earlier triplet diagnosis](subdivision.md) ·
[Timing design](../../benchmarks/andante-phase.md) ·
[Spelling design](../../benchmarks/andante-spelling.md)

## A difference of a few hundredths of a second

The original method sometimes followed a rapid, even figure on the
wrong subdivision. Allowing triplets helped one performance. In the
other the attacks were spaced regularly but consistently out of phase
with the estimated pulse. The nearest grid point could therefore be a
sixth of a beat away from the correct place.

The [delay estimator](../../experiments/phase_grid/timing.py) compares
21 possible shifts from −20% to +20% of a pulse. At each shift it
combines probabilities for one, two, three, four, six or eight equally
spaced arrivals. A sustained, consistent delay is cheaper than an
abrupt reversal. Simultaneous notes collectively have more weight than
a single note, with diminishing returns as the chord grows. This gives
a working conductor clock. The local subdivision algorithm then listens
to each player's onsets against that clock.

The [writer](../../experiments/phase_grid/write.py) restores the original
clock before exporting the score. It rejects unsupported moves beyond
135 ms and prevents repeated pitches from crossing or collapsing.
No pitch, desk, acoustic interval or selected event is added or deleted.
A separate ablation omits the last chamber duration treatment, retaining
the older [value search](../../experiments/values/). This change alone
accounts for most of the strict gains outside the bass.

### Why there are two timing records

The [first attempt](../../benchmarks/andante-phase-first.json) failed
on 11 of 17 methods in each city, including the primary method. The
first primary results count as zero. A short opening bar produced
empty units preceding tick zero. The timing validator refused the
repeated center positions. We preserved both original trials, ran
six pickup tests and [recorded a separate repair](../../benchmarks/andante-phase-repair.json).
The only change for the new run skipped complete beats lying entirely
before the beginning. All 34 repaired editions passed the ledger,
MusicXML and MIDI checks.

## Where the matches went

The [grade](../../scripts/andante_reading_grade.py) compares literal
bar, offset, pitch, part, meter, note length and spelling after joining
ties. The [stage audit](../../scripts/andante_stages.py) lets us add
those requirements in succession. Onset here includes desk, pitch,
bar and position. Span adds signature and length. Exact adds spelling.
The denominator stays fixed within each city's table.

| Amsterdam, 341 predicted | Onset | Span | Exact | Exact F1 |
| --- | ---: | ---: | ---: | ---: |
| Base | 170 | 93 | 93 | 27.23% |
| Length change alone | 170 | 124 | 124 | 36.31% |
| Triplets and length, fixed pulse | 169 | 134 | 124 | 36.31% |
| Local phase, original length treatment | 218 | 160 | 93 | 27.23% |
| Phase and length | 218 | 191 | 124 | 36.31% |
| Also change key signatures | 218 | 191 | 191 | 55.93% |
| Instead change only individual letters | 218 | 191 | 124 | 36.31% |
| **Both naming decisions** | **218** | **191** | **191** | **55.93%** |

| DuPage, 218 predicted | Onset | Span | Exact | Exact F1 |
| --- | ---: | ---: | ---: | ---: |
| Base | 107 | 57 | 57 | 20.36% |
| Length change alone | 107 | 79 | 79 | 28.21% |
| Triplets and length, fixed pulse | 128 | 113 | 79 | 28.21% |
| Local phase, original length treatment | 130 | 94 | 57 | 20.36% |
| Phase and length | 130 | 116 | 79 | 28.21% |
| Also change key signatures | 130 | 116 | 79 | 28.21% |
| Instead change only individual letters | 130 | 116 | 80 | 28.57% |
| **Both naming decisions** | **130** | **116** | **79** | **28.21%** |

All 67 new Amsterdam spelling matches came from **one repeated
double-bass figure**. Its notes needed sharps where the earlier
draft wrote the equivalent flats. The key path alone recovered them.
Explicit note letters gave no further matches there. The improvement
did not repeat on the other recording. A single grid shared across
desks gave 198 exact Amsterdam matches in another variant, but that
result was secondary. Neither figure estimates recovery over the
entire symphony.

| Printed line | Reference | Amsterdam exact | DuPage exact |
| --- | ---: | ---: | ---: |
| Violin I | 31 | 24 | 23 |
| Violin II | 43 | 25 | 21 |
| Viola | 46 | 34 | 7 |
| Cello | 71 | 33 | 26 |
| Double bass | 108 | 75 | 2 |
| Flutes | 19 | 0 | 0 |
| Trombones | 24 | 0 | 0 |

Of 9,499 Amsterdam written notes, 1,351 were on unmapped desks and
7,807 outside the reviewed cells on mapped desks. One acoustic attack
remained unwritten. The DuPage counts were 8,797, 1,492, 7,087 and
15 respectively. Comparing all other parts together after excluding
the bass gives 116 and 77 matches out of 234 source attacks. Neither
set of results supports issuing these parts for rehearsal.

### Dependence on earlier choices

At the independent single-concert shorter unit the same revision gave
31.60% in Amsterdam and 28.21% in DuPage. Keeping the original unit
gave zero in both. The [paired attack reader](corroboration.md) changed
the candidate list and the inferred key decisions. Its corresponding
strict results were 37.17% and 27.55%. Changes that increase hearing
accuracy do not necessarily improve the engraved score.

On the approximate full-movement MIDI comparison, unique pitch-onset
F1 changed from 60.05% to 60.22% for Amsterdam and 50.48% to 50.36%
for DuPage. Enharmonic spelling cannot change this comparison. The
sample and the whole movement tell very different stories.

## Reproduction

The first timing run used `8f2f713`. The isolated repair published at
`c7fa00b` used the same code except for the pickup fix. Run it at
that revision with the [original paired input bundle](corroboration.md).
For the spelling stage, use the [frozen orthography model](orthography.md)
and the [fifteen choices per recording](../../benchmarks/andante-spelling-first.json).
The 30 results retain every attack and written span for a fixed choice
of input. The [new score encoding](../../symphony/score.py) records
the spelling at the head of each tied note and carries it into the
transposed parts. The automatic reader keeps the legacy encoding by
default. The spelling study ran in a separate source snapshot while
the original concert work was still running. Its published code hashes
identify the exact inputs used there.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
python -m scripts.andante_phase --out outputs/phase-grid/repaired
python -m scripts.andante_ink --out outputs/andante-ink/first
python -m scripts.andante_reading_grade "$RUN" "$SEAL" --out "$RUN-grade"
python -m scripts.andante_stages "$RUN" "$SEAL" --out "$RUN-stages"
python -m scripts.andante_proof --proof amsterdam both
python -m scripts.andante_proof --proof amsterdam original
python -m scripts.andante_proof --proof dupage both
python -m scripts.andante_proof --proof dupage original
python -m scripts.andante_proof
```

Use fresh output paths, the committed input pins and the proper source
version at each stage. Substitute each city directory and its forecast
digest for `RUN` and `SEAL`. A change to the path, source version or
receipt requires a new record. The DuPage revision was also [reflowed](../../scripts/score_spacing.py)
at 93% staff size with smaller margins, preserving its original
edition and all part bytes. The local proof desk shows 30 and 32
Amsterdam pages and 28 and 32 DuPage pages.

| Stage | Amsterdam SHA-256 | DuPage SHA-256 |
| --- | --- | --- |
| First, failed primary | `afd7b1508f4003c86e0a67fe19e0820e4fa2fa9bd03ac1f19e3f9520906d0d3b` | `773f16f8db93611477523396e83fdb23cad5730ff3b1392ca770013ca2f009d8` |
| Pickup repair grade | `ffbad6475c98aff20c825d10e8c7440db38df1a27d1cd91513ebc48c3111f0fe` | `f0dc555a98238fb5d8235ac9849d493804abed84f7ca9dc942670baa17732573` |
| Final grade | `d7862fa8e400ad088ec69dd001016dc0f5285c2b16e66a7bc50529caeb93c8de` | `7a5cac318e1424962783fdac67c0b654344d1360328d8046d92d2c86abaf5379` |
| Final stage audit | `043a49f2e1cdd67b653bdd5ee104ea8adcc6c6340334fe87077023f4425090c0` | `9ee0de5405a7ef8e87486b26cdfa492509fd3597e68e78034a5d578ba2bdf554` |
