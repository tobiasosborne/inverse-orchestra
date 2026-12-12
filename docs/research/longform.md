# Counting bars through a whole movement

**The frozen primary scored zero under the strict measure rule on the independently checked sample.** Both versions of the clock wrote 3/4 where the sample uses 3/8. The new reader improved timing on one attack list under a separate, post hoc scale diagnostic. That gain does not repair the delivered score.

The [protocol](../../benchmarks/longform.md) fixes the first ranked clock from the joint detections as primary. We used the DuPage recording of Movement II, its 50 Hz listening features and the previously sealed attack ledgers. Only start, release, pitch and section enter the new reader from the ledger. We inspected repeating passages and competing clocks in the audio. We saved and hashed the primary and alternatives before the independent assessment. The reader did not receive any Mahler reference, timing annotation, known meter, count or title. No later result changed the choice.

## Independent assessment

The independent grader returned these whole-movement **proxy section-onset scores** after the clocks were sealed. The grader applied the same diagnostic correction for the written time scale to the earlier and revised predictions. This comparison uses reference information and is separate from strict scoring.

| Acoustic attacks | Earlier clock | Long-form clock |
| --- | ---: | ---: |
| Joint, primary | 18.0% | 32.1% |
| Single pass, control | 31.0% | 30.8% |

The conditional gain was 14.1 percentage points with joint detections and −0.2 with single-pass detections. In particular, the second comparison gives little evidence of a benefit. The uncorrected strict result stayed at zero. The ranked list contained a 3/8 interpretation of the same barlines, but the algorithm selected 3/4. The same acoustic pulse times can support both written units when note values and tempo change together. Keep the two evaluations separate.

## Where the count changed

The earlier clocks produced 302 and 303 measures including the pickup. They agreed to 70 ms on 79 of 302 downbeats when compared **at the same ordinal index**. A missing downbeat counted against agreement. The new clocks both produced 303 measures, with a one-quarter pickup. They agree on 293 of 302 downbeats by the same test. Both runs share audio, beat evidence and code. Agreement measures stability to the attack detector and cannot establish the true count.

The primary joined 76 spans at shared boundaries. Six had competing bar counts. The table counts complete bars between each pair of landmarks. The earlier count is rounded to the nearest bar on the earlier continuous map. Votes count candidate paths, some of which use closely related settings.

| Span in seconds | Earlier joint | Selected | Other counts | Votes for selected |
| --- | ---: | ---: | --- | ---: |
| 90.84–134.24 | 20 | 22 | 21, 20 | 4/9 |
| 145.66–179.30 | 15 | 16 | 15 | 5/9 |
| 233.44–247.66 | 7 | 6 | 7 | 8/9 |
| 405.48–440.48 | 15 | 15 | 14, 16 | 4/9 |
| 546.80–585.86 | 17 | 16 | 17 | 8/9 |
| 600.82–620.22 | 8 | 8 | 7 | 6/9 |

Two observations motivated the search. Around 100–120 seconds, notes about 0.215 seconds apart continue while the beat detector sometimes groups them in fours. The surrounding pulse is close to three of these intervals. Around 57, 244 and 551 seconds, a similar harmonic figure fills progressively more time. Extending one bar can explain the slowing without inserting another. These are hypotheses from the recording. The count differences above are predictions.

## How it works

1. A [local spectrum](../../experiments/longform/tempo.py) compares periodicity at the pulse, halves, thirds and quarters using note attacks and two acoustic detector curves. A dynamic program follows tempo over overlapping windows. A sustained run of clear beats and downbeats can overturn an octave error.
2. [Recurrence](../../experiments/longform/recurrence.py) compares octave-independent pitch profiles in the outer registers and the full ensemble. It samples the candidate bar and its surrounding context in local pulses. A matching shorter occurrence, harmonic movement and a quiet hold make a stretched bar more plausible. Repeated isolated tones can establish their own spacing across a gap.
3. Eight [elastic paths](../../experiments/longform/pulses.py) vary the strength of the tempo, pause and repetition evidence. Each tracks frame, preceding interval and bar phase. An independent [conductor](conductor.md) reading on the same anonymous attacks supplies a conservative guide. No fitted correction file is needed.
4. The [phrase search](../../experiments/longform/phrases.py) joins paths at common downbeats, keeping competing counts between them. The score weighs acoustic beat and bar support, rhythmic subdivision, local speed, acceleration, repeated accents and agreement among paths. The [selector](../../experiments/longform/reader.py) favors the guide when the paths cannot meet, disagree strongly about count or lose considerable downbeat support. It also checks for strongly supported local changes between two, three and four pulses. At the edges it can omit isolated clusters of irregular short bursts without credible beat evidence. Neither movement arm excluded any edge attacks.

## Controls and failures

On the exposed KRAISLER panel of 24 mixtures, the proportion of indexed downbeats agreeing with labels to 70 ms rose from 60.07% for the [older meter reader](metre.md) to 63.89%. The previous conductor reader also scored 63.89%. The guide was selected for 23 of the 24 mixtures. The 12 development mixtures remained at 91.17%. On the eight BSED development recordings, agreement at annotated attacks within an eighth of a quarter fell from 35.96% for the original orchestral grid to 13.36%. Seven recordings used the guide. These short excerpts do not support replacing the specialist readers.

A [synthetic stress test](../../scripts/longform_stress.py) starts with 32 triple bars and a one-beat pickup. A central run divides each pulse in thirds while the acoustic pulse signal deliberately groups those attacks in fours. With no corruption, both the guide and the new reader get all 33 measures. For corruptions of 6, 8, 10 and 12 bars, both lose 1, 2, 2 and 3 bars respectively. The later return of the original pulse does not restore the absolute count. A future test should distinguish a real subdivision change from a persistent misleading detector by requiring evidence for a new phrase boundary.

Both selected clocks passed the [score ledger, MusicXML and MIDI checks](../../scripts/longform_check.py). The regular desk allocator is rerun after quantization. It changed 83 desk assignments in the joint arm and 14 in the single arm while preserving every attack's sound and section. The revised joint export contains 8,755 written attacks from 8,812 proposals. The control contains 6,446 from 6,458.

## Reproduction

Use the previously sealed [orchestral run](../../scripts/symphony_round.py), the existing mixture listening cache and the graded duet and BSED development inputs. See the [original orchestral study](mahler.md) for recording credits. The following commands need fresh destination directories. Keep audio, caches, score files and predictions local.

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.longform_exposed --workers 6
python -m scripts.longform_stress
python -m scripts.longform_round
python -m scripts.longform_check "$(sha256sum outputs/longform/round1/seal.json | cut -d' ' -f1)"
python -m pytest -q tests/test_longform.py
```

The [runner](../../scripts/longform_round.py) freezes inputs and settings, saves the primary and up to eight clocks per arm, and verifies its seal. For verification of an existing run, use its separately retained digest. Timings and checkout identifiers affect the run seal. The independent assessments in the first table are supplied by the separate grading workflow. These commands recreate the clock study and export checks.

Use `experiments.longform.infer(d, events)` or `experiments.longform.alternatives(d, events, limit=8)`. The return type and input conventions follow [the conductor API](conductor.md#using-the-clock). The primary took 34.8 seconds and the control 33.4 seconds in parallel on two CPU workers. Peak process RSS was 257 MiB. The freeze records checkout base `c2fd683` and individual hashes of the study sources.

| Preserved artifact | SHA-256 |
| --- | --- |
| Prediction seal | `d12cf04d9c6a4939f4f826876ac242d515b0b084370c5ea32e09df72be5d02a0` |
| Joint primary clock | `87a12aa310997048741b33b58a3eb8cbf428eab12d50af9e152b47a97c2c3424` |
| Single-pass control clock | `c73dc0633dc48c18e1b8b5e365ed5e9106dcb0cf57f56464d33bd86cc6199e51` |
| Export validation | `2bfccfd615f2c0028575b2295e5518b700e0bf28e08cc8addcd886513d2e8856` |
| Exposed control report | `f144ac70d80e82a0bb1b14323e31eb580018b9e85fdb8e32c339bd8268747879` |
