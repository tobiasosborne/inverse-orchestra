# When the pulse count slips

A tracker can count three pulses while the players perform two. Even if it immediately recovers the right speed, every subsequent note can land in the wrong measure.

**On 420 synthetic passages with sustained counting errors, the repairer recovered over 99% of absolute count positions in every passage.** It also made harmful edits to 13 of 840 intact passages. All 13 were flagged for review. In random corruptions of 34 chamber clocks, agreement with the original acoustic clock rose from 44–47% to 89–93% by work. These are recovery experiments. The original chamber clock can itself be wrong.

Keep the input clock and inspect flagged edits. The evidence is particularly weak when a long note, silence or genuine tempo reset admits two different counts.

## What changes

The [repairer](../../experiments/time_repair/) takes one proposed performance clock and anonymous attacks in seconds.

```python
from experiments.time_repair import repair

revised, report = repair(clock, attacks, {"beat": beat_logits, "env": envelope})
for section in report["sections"]:
    for edit in section["edits"]:
        print(edit["start"], edit["stop"], edit["old_count"], edit["new_count"])
        print(edit["margin"], edit["review"])
```

Supply an `experiments.conductor.Clock`, acoustic `Attack` objects or numeric rows of start seconds, end seconds, MIDI pitch and optional line number. The detector input has two 50 Hz logit rows for beats and downbeats. The envelope is optional. The repairer reads no titles, score positions, grading labels, instrument names or recorded work identifiers. It returns a monotone clock and JSON-compatible diagnostics. Every proposed acoustic attack retains its time, pitch and assignment.

A count spans one quarter or the denominator unit, whichever is shorter. This is a local search coordinate. A count need not be a conducted beat. Each declared meter change keeps its physical time. The algorithm preserves the signature in every section and does not infer a new global denomination, invent a repeat or fold a performed passage.

1. **Compare rival counts on the same seconds.** In each stable signature, [dynamic programming](../../experiments/time_repair/lattice.py) chooses how many incoming counts to consume and how many to write. A transition can keep a count, double or triple it, or exchange adjacent integers up to five against six in either direction. A state retains the preceding rate and phase within the measure. An interior meter boundary must still land on a complete bar.
2. **Listen for support.** [The evidence](../../experiments/time_repair/signals.py) includes the measured beats actually covered, support at prospective pulses, quiet re-entries, low-register attacks, sustained notes, changing pitch classes and the periodicity of played attacks. Costs favor the existing map and smooth neighboring tempi. A duration-weighted median prevents spurious extra pulses from voting multiple times for their own tempo. Its influence weakens as the tempo distribution broadens.
3. **Check the proposed edit.** Look for a compatible change of rate at a boundary or a one-count discrepancy through an attack gap. Compare the new and old phase and pulse occupancy on that interval. Lock rejected intervals to their original count and solve again. If conflicts persist after five passes, retain the original rate through the section. In a long unmarked rest the location of an edit inside the gap is uncertain. Distribute the change across the gap while retaining the flanking counts.
4. **Treat openings separately.** Protect an existing partial measure. A coherent early downbeat sequence can establish a pickup phase. A preceding attack group can extend a clock that starts late. Starting silence alone gives no such evidence. A trailing partial span is completed to a full measure, with an empty added bar omitted if it contains no attack or release.

For each directional run of changes, the **margin** is the advantage in ranking units over the best path forced to keep the original count throughout that run. Both flanks and the phase are reoptimized by the forward and backward passes. The calculation uses the remaining search space after rejected edits are locked. A margin is uncalibrated. A large value can reflect a long passage. The report includes the affected seconds, count changes, tempo support, changes in note and beat evidence, rejected alternatives and a review flag. A low margin, uncertain pause, disagreement between sources or adjusted opening calls for review. No observations cause an explicit abstention.

## Controls

### Synthetic performance

The [generator](../../scripts/time_repair_synthetic.py) creates held bass, repeated accompaniment, displaced melody, missing attacks and imperfect pulse observations in seven signatures. It also makes changing tempi and meter boundaries. We developed the rule on seeds 0–20. After fixing the code, we ran seeds 100–169 for each condition. The 2,240 trials reuse the same 70 seeds across conditions and test this simulator's assumptions.

Sample each true count start in seconds. Count a hit when the inferred absolute position differs from truth by less than one eighth of a count. In the pickup-phase test the opening pickup must also match. Each trial has equal weight. The input and output columns are percentages. The final column counts trials in which more than 99% of positions were recovered.

| Imposed defect | Trials | Input | Output | Over 99% |
| --- | ---: | ---: | ---: | ---: |
| 24 counts at ratios 2, ½, 3/2, 2/3, 4/3 or 3/4 | 420 | 33.85 | 99.97 | 420 |
| Misleading pulse detector during the rate error | 70 | 33.85 | 99.01 | 69 |
| Pulse detector outage during the rate error | 70 | 33.85 | 99.97 | 70 |
| Rate error within broad rubato | 70 | 33.79 | 94.57 | 60 |
| Extra count through a held pause | 70 | 33.23 | 91.32 | 58 |
| Missing count through a held pause | 70 | 33.22 | 99.93 | 68 |
| One extra or missing count in sounding music | 140 | 33.85 | 99.97 | 140 |
| Two separated errors | 70 | 33.85 | 98.45 | 68 |
| Adjacent errors canceling at the endpoint | 70 | 88.05 | 99.97 | 70 |
| Wrong rate from the start | 70 | 0.51 | 99.97 | 70 |
| Wrong rate at the end | 70 | 88.05 | 99.97 | 70 |
| Clock starts late, pickup attack optional | 70 | 0 | 92.83 | 65 |
| Clock starts late, audible pickup chord | 70 | 0 | 99.97 | 70 |
| Wrong initial bar phase | 70 | 0 | 99.97 | 70 |

Across the 1,400 corrupted trials the mean rose from 32.46% to 98.78%. Nine changes without a review flag still missed the 99% criterion. The clock errors above use exact rational ratios. Slowly accumulating fractional drift and changes in accompaniment can be harder to distinguish.

**Negative controls.** All 70 trials in each of eight intact conditions kept the original clock, including gradual rubato, meter changes, real pickups, changes of subdivision, conflicting pulse evidence and ordinary fermatas. The remaining four conditions exposed false edits.

| Intact condition | False edits out of 70 |
| --- | ---: |
| Temporary tempo reset | 2 |
| Deep hold | 3 |
| Tempo reset with pulse evidence missing | 7 |
| Sustained tempo change | 1 |

All thirteen false edits reduced the hit rate by more than ten percentage points. Averaged over the 840 intact trials it fell from 99.89% to 98.92%. A review flag reports risk without undoing an automatic decision.

### Chamber performances

We reused the exposed [chamber clock study](metre-rank.md) as development data. The [control script](../../scripts/time_repair_chamber.py) reads its first-ranked acoustic maps, attacks and detector evidence. No score MIDI, performance annotations or grades enter this test. Each original map is the comparison target for a known distortion. **None of the 34 undistorted clocks changed.** This does not establish that their count was correct.

In the centered test the distortion covers roughly a third of the recording and shifts subsequent positions by a whole number of measures. In the randomized test it starts away from a prescribed barline, lasts 6–24 counts and is resampled at the faulty count positions with 10 ms timing jitter. Each recording gets three variants per ratio. At each acoustic attack compare to the unmodified map within ⅛ quarter. Average variants within recording, then recordings within each of the 26 work groups. The intervals resample paired work differences 20,000 times.

| Faulty / original rate | Centered before → after | Randomized before → after | Randomized gain in points, 95% interval |
| --- | ---: | ---: | ---: |
| 3/2 | 33.47 → 90.71 | 44.24 → 91.95 | +47.71 [39.26, 55.28] |
| 2/3 | 33.86 → 92.91 | 47.34 → 92.51 | +45.16 [37.64, 51.84] |
| 2 | 33.46 → 82.22 | 46.23 → 89.63 | +43.39 [32.33, 53.30] |
| ½ | 33.47 → 89.96 | 44.44 → 89.36 | +44.92 [36.06, 52.99] |

Three doubled-rate trials deteriorated by more than ten points, one centered and two randomized. The original acoustic timings, including any original mistakes, remain the sole target of this comparison. These percentages must not be read as transcription F1.

## Reproduction and forecast integrity

Source revision `1e67b1bafb4eb33d0d11b0430b30890bd2504af6`. Use the project's CPU test dependencies. Only the chamber trials require the earlier local chamber study. The scripts keep all observations and generated clocks outside Git.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
mkdir -p runs/time-repair/replay
python -m pytest -q tests/test_time_repair.py
python -m scripts.time_repair_synthetic --start 100 --count 70 --out runs/time-repair/replay/synthetic.json
python -m scripts.time_repair_chamber runs/time-repair/replay/centered.json
python -m scripts.time_repair_chamber runs/time-repair/replay/randomized.json --randomized
python -m scripts.time_repair_scale
```

The chamber script prints unweighted trial means. To reproduce the work table, use the recording hashes in its JSON and group by the work field of the [chamber manifest](../../benchmarks/urmp.json) after computation. Bootstrap the 26 differences in their first-occurrence order in the JSON using NumPy's default generator with seed 6251.

The controls took 43.19 seconds on CPU with four workers for the panels and one thread for the [scale test](../../scripts/time_repair_scale.py). On a 30-minute synthetic performance with 68,048 attacks, the clean check took 0.59 seconds and a version with six separated rate defects took 0.53 seconds. Peak resident memory in the scale test was 155 MiB. Every anchor was restored to numerical precision and the clean clock was unchanged. These times exclude audio analysis.

**Separate long forecasts.** The [forecast script](../../scripts/time_repair_blind.py) bound code, detector caches, prior acoustic ledgers and incoming clocks before inference. It verified unchanged attacks and round-tripped each saved clock before sealing. The original works were already exposed elsewhere in the project. This repair experiment used no target references, error maps or grade feedback. The two first choices were sent for separate evaluation. No assessment of their accuracy is made here.

| Local artifact | SHA256 |
| --- | --- |
| Control seal | `f5e1e02485b87391e187f43a78150b57e97384bb4012b7f0940ae27f66f1b671` |
| Forecast freeze | `fe5fbb45f2d57973ce62036f34a73a3c9b1344f00f52c5fcfc2bbe6a0cfbc307` |
| Forecast seal | `2bd744a05aca9ff4df931b60e63e5dbded798caffb0951ad73e86480682341fe` |
| First clock A | `d06ed85ef082446ded51082686d4e56d948c4a513328fd185869dea121ea0ef3` |
| First clock B | `7664ff26299aa32e1d92a3fbfa429cd5c9050c3f9a8fd92e948600853ec33653` |

## What happened on real music

The solver author had no access to the first grades or the [Haydn print
traversal](classical.md#performance-order-for-later-diagnostics). The project
had already seen both works and identified possible tempo aliases. These
are **development results**.

On Haydn, an 8.7-second passage with 15 apparent 6/8 bars became ten. The
solver found two omitted opening attacks, but represented the pickup as
three quarters of a quarter note. It also inserted a bar across a pause
that it flagged as uncertain. The timing improved in one passage and
**exact elapsed matches fell**. In the complete sampled bars of the
performed-order diagnostic, pitch-onset F1 fell from 7.70% to 0.71%.
Spelled part spans fell from 1.28% to zero. A fractional error at the
start affects the entire movement.

We then tested two choices **after seeing the failure**. One re-estimates the pickup by extrapolating the incoming clock’s first
tempo to the measured early onset. It snaps that interval to one
denominator unit in compound meter and half a denominator unit in simple
meter, capped at half a quarter in simple meter. The tolerance is 45%
of that step. This can differ materially from rounding the proposed
length itself. The other accepts only whole-bar count changes with
no review flag, preserving the original pulse map over uncertain gaps.
Neither changes any acoustic event or chair. Both are implemented in a
[separate policy](../../experiments/pulse_policy/). These numbers require
the same absolute quarter positions as the sealed diagnostic. There is
no fitted offset, meter choice or search in the grader's unshifted score.

| Clock | Bars | Pickup, quarters | Pitch and onset F1 | Also section | Also desk | Also duration and spelling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Incoming | 388 | 0 | 7.70 | 5.50 | 4.03 | 1.28 |
| First repair | 385 | ¾ | 0.71 | 0.71 | 0.71 | 0.00 |
| Natural pickup | 385 | ½ | 31.27 | 25.80 | 23.14 | 8.13 |
| Conservative counts | 384 | ¾ | 2.45 | 2.45 | 2.45 | 0.00 |
| Both | 384 | ½ | 47.14 | 38.17 | 35.00 | 15.13 |

The complete windows cover 82 of 1,149½ quarters. Two sampled phrases
appear twice in performance order. The score counts only the notes
falling into the windows on each map, 588 of 9,100 originally and 634 of
9,102 after both changes. A different set of predictions can enter these
denominators as the count changes. The two opening windows still prefer
shifts of +12 and −12 quarters in the separate answer-informed diagnostic,
consistent with a repeated theme. Those shifts are never applied to the
numbers in this table.

The combined reading recovers 268 pitch onsets, 217 with the right section,
199 with the right desk and 86 with the right spelling and length among
634 predictions and 503 reference attacks. The sample starting at print
bar 96 is still a full bar out. All six later complete intervals now have
their strongest pitch agreement at zero shift. This is a result on
the [expanded diagnostic](classical.md#comparing-against-the-performed-order).
The primary test against literal printed bars remains unchanged.

On the DuPage Andante the new solver proposed no change at all, preserving
the entire original ledger including its erroneous unit. On the separate
3/8 reading the fixed-desk re-export places 8,797 of 8,812 proposals.
It retains the 20.36% [partial written F1](andante-audit.md#a-new-full-movement-reading).
This is one fewer note than the version that reassigns desks on the new
grid. All comparisons retain the full original list of acoustic events.

### Recreate these diagnostics

The [reprint command](../../scripts/clock_reprint.py) reads the sealed clock
and checks its input attack digest. Run once in a new output directory.
Use the printed Reprint seal when invoking the post-seal diagnostic.

```bash
first=outputs/time-repair/first
clock_pin=2bd744a05aca9ff4df931b60e63e5dbded798caffb0951ad73e86480682341fe
haydn=outputs/classical/integrated
andante=outputs/movement/andante/predictions/integrated
python -m scripts.clock_reprint "$haydn/ledger.json" "$first" "$clock_pin" a \
  --out outputs/movement/haydn-reclocked
python -m scripts.clock_reprint "$andante/ledger.json" "$first" "$clock_pin" b \
  --out outputs/movement/andante-reclocked --variants
python -m scripts.clock_policy "$first" "$clock_pin" \
  --input a "$haydn/analysis.json" --input b "$andante/analysis.json" \
  --out outputs/time-repair/policies
```

The [policy experiment](../../scripts/clock_policy.py) uses keys `a-00`,
`a-01`, `a-10` and `a-11`, in the last four rows' order. The first
digit enables conservative counts and the second enables subdivision
rounding. Each reprint uses the same original ledger.

```bash
python -m scripts.clock_reprint "$haydn/ledger.json" outputs/time-repair/policies \
  4b4c84ebcf4d31108e58a5c84d24e28afa20ec7cbf1628b1aa7148fcadb3a7e4 \
  a-11 --out outputs/movement/haydn-policy-11
python -m scripts.classical_path_check --extra outputs/movement/haydn-policy-11 \
  --digest fbeca5dd82cec10f0fc6abed923dc1e9cb8dcdf8b761bd38ae179af4f69b6aa5 \
  --out outputs/movement/haydn-policy-11-grade
```

The original Haydn reprint and diagnostic seals are
`4345f251a9ae6de49bb340bb029727011d753e045b7b6f63f8072739eb2bd4cd` and
`8b20ef038a5c1790946e232b294c0dbbba1c024a7b525e8485a0fefc4bff9dde`.
The four policy diagnostic seals are
`6ba44627e5338e2183b212b0d9767b73e201236d1f637500e74a089766648909`,
`da18e25938bc59a3ac19d4b32ca0b4c3017e48687322ffc2a86ec8eb846ba1ac`,
`5c8588b6f4d4450e96d397260abd366ae522773778e371aed89f1fb5d4d44ecf` and
`86e610510412e47faba968120cdd462c55c009052db366831d0b2079ee085080`.
The Andante reprint and grade seals are
`0854ec22be5364bdeac88656a96623cd054f750b97ac44bb3e3a2d50a4ef91be` and
`79f0c0703b442206bf85c2fcdb744dc3f89fd6c370e6edf49b2e50034050ce30`.
