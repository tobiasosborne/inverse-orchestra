# An audio-only score clock for chamber mixtures

The chamber clock raised exact written section-onset F1 from 34.97% to 76.84% on the ten [URMP development recordings](../../benchmarks/chamber-transfer.md) when the metric required nominal absolute bars. Exact durations raised the corresponding result from 23.20% to 44.23%. Both methods use the same acoustic note observations and the same MusicXML quantizer. These are development results on nine works. The held-out audio and references were kept outside the study.

## What the clock reads

`experiments.chamber_meter.infer(d, events)` returns an `experiments.conductor.Clock`. It accepts anonymous onset, release and MIDI pitch rows or attack objects. It uses the 50 Hz pulse evidence and amplitude envelope. The algorithm discards any instrument identifiers passed with the events. `alternatives(d, events)` returns competing meter, phase and tempo interpretations.

- A short repeated tone can be a recording cue. The reader looks for regular recurrence, a gap after the tone and an ensemble entrance in a different register. It also discounts envelope evidence before the first supported musical onset when choosing the opening. The written-score comparison still gives the quantizer every original attack.
- The conductor bank proposes pulse maps. The chamber ranking lets the apparent pulse sit at a different level from the written beat. It prefers a common written signature when two choices have the same bar geometry and tests whether two short groups form one bar. Strong evidence for quarter beats and distinct downbeats supports retaining 2/4. The reader also compares a complete bar beginning with silence and an implicit pickup. Completing an opening preserves the audible barline positions.
- When the detected quarter intervals abruptly double, the clock tests consecutive midpoints against independent pitches and beat evidence. Only a sustained, supported run can add missing quarters. This helps the clock keep its bar count through changes in performance tempo.
- When a held note leads into silence, a weak internal bar boundary can be an unsupported beat count through the pause. The chamber clock requires a synchronized entrance after the gap. It retains regular and odd-meter alternatives when the written length of the hold remains uncertain.
- A small regularized fit uses nearby onset groups to move tempo knots by at most 45 ms. Their quarter coordinates and bar edges are fixed. Every accepted bar edge can be expressed exactly on the score's 24-tick-per-quarter grid.

The rules and their weights were developed on the ten designated recordings. No model is trained on the notes or written score of an input recording. A strong audible pulse can leave signature or pickup choices unresolved.

## Development comparison

Both methods take the rows where the primary acoustic cache has positive repair support. The exported section labels come from a fixed timbre control restricted to the unordered roster. The clock sees only the common note observations and acoustic evidence. Both methods pass their choice to `symphony.quantize.arrange`. The study hashes the first prediction and re-reads the concert-pitch MusicXML before grading. Each method produced valid MusicXML for all 80 candidates across the ten recordings. The first choices use 5,436 fixed attack proposals per method over the panel.

The primary notation results are means over works. The confidence intervals resample paired work differences with 20,000 draws and seed 6251. The elapsed metrics compare exact quarter positions from score tick zero. The nominal absolute metrics require the same ordinal bar, literal signature and rational position in the bar. They use the full MIDI reference denominator. The corroborated metrics have coverage on one work, represented by two arrangements.

| Requirement | Conductor | Chamber clock | 95% work bootstrap for gain |
| --- | ---: | ---: | ---: |
| Exact elapsed section onset | 32.56% | 73.86% | +20.24 to +60.82 pp |
| Exact elapsed section span | 18.20% | 42.33% | +9.70 to +39.18 pp |
| Exact nominal absolute section onset | 34.97% | 76.84% | +20.07 to +63.47 pp |
| Exact nominal absolute section span | 23.20% | 44.23% | +7.52 to +36.50 pp |
| Exact corroborated absolute section onset | 55.97% | 81.61% | One work |
| Exact corroborated absolute section span | 37.10% | 53.24% | One work |
| Meter at the same nominal bar index | 52.01% | 99.07% | +16.87 to +77.78 pp |
| Clock within an eighth of a quarter at each reference onset | 30.98% | 85.16% | +27.65 to +78.26 pp |

The clock-position diagnostic uses 5,494 unambiguous pitch-order links between the score MIDI and the separate performed annotations. No timing map is fitted from these links. Mean absolute bar-count error per recording fell from 6.1 to 0.3 bars. The chamber prediction has three extra bars across two recordings. It gets the first meter right on all ten clips. It retains a regular signature through the long pause in both Nocturne arrangements, where the MIDI marks a 7/8 measure. Removing the unsupported inserted bar still improves the following bars. The exact corroborated onset metric matches 541 of 686 reference attacks and the duration metric matches 353. These effects are on two arrangements of one work.

For nominal absolute onset, the pooled counts are 4,056 correct, 5,416 predicted and 5,713 reference. Requiring exact duration leaves 2,063 correct. The [URMP reference audit](chamber-reference.md) records 1,596 releases outside the diagnostic 96-tick grid. Exact raw MIDI spans are a test of the delivered representation against the available score proxy. Printed rhythm may differ where the MIDI encodes an articulated release.

The conductor's best candidate in hindsight reaches 57.67% nominal absolute onset and 33.55% nominal span when allowed to choose one of eight alternatives independently for each metric and recording. The chamber ceilings are 77.53% and 44.96%. The paired table uses the first candidates throughout. The candidate ceilings only measure the available alternatives.

## Reproduction

Run from the repository root with the pinned primary acoustic caches and local development references installed. Supply a new directory for the freeze. The grade step checks the preserved XML hashes. The report can pair the result with a previously graded development control. References are opened by the grade command after prediction and never provided to the clock.

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study=$(mktemp -d)
python -m scripts.chamber_meter_study predict "$study/conductor" --method baseline --workers 3
python -m scripts.chamber_meter_study predict "$study/chamber" --method chamber --workers 3
python -m scripts.chamber_meter_study grade "$study/conductor" "$study/conductor.json"
python -m scripts.chamber_meter_study grade "$study/chamber" "$study/chamber.json" --against "$study/conductor.json"
python -m pytest -q tests/test_chamber_meter.py tests/test_conductor.py tests/test_symphony_quantize.py
```

The chamber freeze used about 19 MiB of local storage and took 16.5 seconds with three single-threaded CPU workers. The tests cover six synthetic meters, full and partial openings, repeated cues, a detected pulse-octave change, a held pause, and exact rational bar edges.
