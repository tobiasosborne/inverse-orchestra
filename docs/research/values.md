# Written length after the player lets go

**Development result.** On the 32 historical Beethoven takes the [joint reader](../../benchmarks/symphony-first.md) recovered **1,429 exact desk notes instead of 1,367**, from **11.417% to 11.935% F1**. The first quantizer and the revised reader share all 11,699 pitched predictions and the same 12,248 reference events. Simply changing written durations accounts for the whole gain. A fixed rule came within one correct note of the learned model.

There is a counterexample to using the new reader everywhere. For written notes longer than a quarter, accuracy on matched attacks **fell from 47.3% to 34.3%** after accounting for the clock's scale. Keep both readings available. Test sustained and detached playing separately on the next panel.

## What changed on the page

In excerpt 17, take 1, the second flute sounds C6 for an estimated 100 ms at 3.445 s. The first score gives it a sixteenth. The new reader writes a detached quarter on the downbeat of measure 4. The quarter lasts 378 ms on the inferred clock. The reference confirms the desk, pitch, position and value. The articulation is an inference. This is attack 127 in the joint ledger.

The [revision](../../experiments/values/) takes a `symphony.score.Score`. It keeps all original attacks, their order, acoustic times, confidence, pitch, desk, the subset selected for notation, the keys, meters, barlines and clock.

1. For each attack, compare the phase of surrounding entries over ten quarters at two, three, four and six subdivisions per quarter. Reduce a chord's vote according to how many attacks fall within 40 ms. Strong triplet evidence permits a new onset within 95 ms of the observation. Keep the original starts for a repeated pitch on one desk if a change would collapse or reverse entries.
2. Offer ordinary values, dotted notes, triplets, tied pulses, adjacent desk intervals, the original duration and barlines near the release. Never extend beyond the next attack of the same pitch on that desk or the end of the score.
3. A conditional logit ranks the alternatives for each attack. Its 30 features include contact relative to candidate length in seconds, alignment to the meter, recurrence at the same quarter-note phase, neighboring desk intervals and the fraction of simultaneous players moving on the proposed boundary. Preserve equal spans as chords and assign overlapping spans separate voices. Mark a detached note when contact is under 48% of its written span and the span is at least a sixteenth. No articulation labels were fitted or graded.

```python
import json
from pathlib import Path
from experiments.values import revise

weights = json.loads(Path("runs/values/fit1/model.json").read_text())["full"]
written = revise(score, weights)
lengths_only = revise(score, weights, move=False)
fixed = revise(score)
```

The fixed rule rewards common values, metrical alignment, the next desk entry, repeated intervals and simultaneous changes. It penalizes disagreement with the detected contact. No model file is needed for it.

## Controls and historical result

Follow the [protocol](../../benchmarks/values.md). All these recordings had been opened in prior work. Fit only on joint BSED 01–10. Of 8,343 matched attacks, 7,059 supplied an eligible target. Exclude scales other than powers of two from fitting to avoid turning ordinary beats into false triplets. Exclude absent targets from the fit. Keep every recording and all its notes when scoring. Use 11–12 for model choice and the triplet test. The upstream clock already trained on those two excerpts. Seal every reading before grading 13–20.

Each number below is a percentage. MusicXML grading joins ties and requires exact concert MIDI pitch, meter, absolute bar, rational position and duration. Desk includes both section and desk. Section drops only the desk number. The final column measures values on time-matched attacks after adjusting for scale.

| Joint reading | 01–10 desk F1 | 11–12 desk F1 | 13–20 desk F1 | 13–20 section F1 | 13–20 scaled values |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial quantizer | 12.172 | 0.773 | 11.417 | 13.037 | 62.27 |
| Closest contact in seconds | 5.488 | 0.558 | 7.366 | 8.335 | 42.19 |
| Next desk entry, fallback to contact | 12.291 | 1.159 | 10.682 | 12.060 | 58.20 |
| Fixed rule | 12.227 | 2.060 | 11.926 | 13.638 | 64.16 |
| Refit omitting six ensemble count features | 13.596 | 2.060 | 11.701 | 13.296 | 64.15 |
| Learned values, original starts | 13.669 | 1.502 | 11.935 | 13.655 | 65.66 |
| Learned values and triplet onsets, primary | 13.441 | 2.403 | 11.935 | 13.655 | 65.54 |

The revised starts helped 11–12, from 35 to 56 exact desk events. On 13–20 only 23 onsets moved. Neither strict onset nor exact counts improved over the duration pass. Across the 32 takes, the complete revision beat the initial quantizer on 12, tied on 13 and lost on seven. The mean of passage F1 rose from 11.73% to 12.42%. Averaging paired differences by symphony gives +0.49 percentage points, with a descriptive 95% resampling interval of +0.15 to +0.82. Only four symphonies contribute. We resampled entire symphonies 20,000 times with seed 6251.

| Passage | Initial desk F1 | Revised desk F1 | Exact events gained | Scaled values gained |
| --- | ---: | ---: | ---: | ---: |
| 13 | 0.000 | 0.000 | 0 | +53 |
| 14 | 0.000 | 0.000 | 0 | −68 |
| 15 | 31.994 | 34.268 | +15 | +18 |
| 16 | 27.331 | 27.742 | +8 | +2 |
| 17 | 19.717 | 21.206 | +41 | +54 |
| 18 | 0.965 | 0.450 | −8 | +58 |
| 19 | 0.444 | 0.253 | −3 | +85 |
| 20 | 13.424 | 15.472 | +9 | +10 |

## Separating the errors

**Clock and assignments.** Of 509 proposed bars and 452 reference bars, 264 matched exactly. Ignoring duration, 3,602 written attacks agreed in pitch, meter, bar and position. Requiring section left 2,860 and requiring desk left 2,481. These counts agree before and after revision. Among those exact desk onsets the fraction with correct duration rose from 55.10% to 57.60%. Requiring duration but ignoring player gave 16.87% → 17.91% F1. Restricting to sections with multiple desks gave 9.92% → 10.57% strict desk F1. Notes in extra voices fell from 931 to 278. Joined ties fell from 1,399 to 888. Reducing either count can conceal real polyphony or cut a sustain short.

**Acoustic matches.** Fix the maximum number of one-to-one matches of pitch and optionally section within 100 ms, minimizing total onset error. Keep these attack identities across editions. Obtain reference lengths from the aligned measure fields, rounded to the nearest half tick on the 24-tick quarter. Compare lengths directly. Then, for diagnosis only, map reference attack times through the inferred clock. Pair earlier and later positions spaced half the list of distinct reference onsets apart, take the median slope and round to a nearby simple ratio. Compare again in those units. That single factor cannot correct local drift. It never enters prediction or MusicXML grading.

| Matched attacks | Count | Quarter units, initial → revised | Scaled, initial → revised |
| --- | ---: | ---: | ---: |
| Pitch | 8,067 | 39.41 → 41.12 | 59.77 → 63.12 |
| Pitch and section | 6,488 | 41.31 → 42.79 | 62.27 → 65.54 |

**Where it helped.** The following post-grading breakdown uses scaled values on the 6,488 section matches. Contact is the detector's sounding span divided by the aligned annotation span. It does not measure a musician's intention.

| Group | Matched | Initial correct | Revised correct | Target offered |
| --- | ---: | ---: | ---: | ---: |
| Contact below 50% | 1,103 | 454 | 738 | 1,028 |
| Contact 50–120% | 4,071 | 3,262 | 3,164 | 3,930 |
| Contact above 120% | 1,314 | 324 | 350 | 1,285 |
| Written below a quarter | 4,670 | 2,891 | 3,125 | 4,581 |
| Written quarter | 1,156 | 836 | 900 | 1,131 |
| Written above a quarter | 662 | 313 | 227 | 531 |

Strings gained 102 correct values, winds 96 and brass 17. Timpani lost three. The most useful next comparison is on the 531 longer notes whose targets were available. Determine whether the next desk attack belongs to another voice before penalizing overlap.

## Transfer

The same model applied to the single and doubled-desk Beethoven inputs raised strict desk F1 from 11.716% to 12.241% and from 11.695% to 12.200%, respectively.

On the [earlier QuartSet panel](quartet-clock.md), reuse the roster-assisted linked reader's detected attacks, assignments and clock. Discard its written spans. Re-quantize with the orchestral reader and hold that assignment fixed. This is a comparison within one alternate quantizer. The original specialist score and its historical metric are separate.

| Pooled strict desk F1 | Initial | Fixed | Learned durations | Complete revision |
| --- | ---: | ---: | ---: | ---: |
| All 82 clips | 16.634 | 17.097 | 17.207 | 17.295 |
| 79 distinct recordings | 17.043 | 17.518 | 17.630 | 17.721 |

Five works improved, two tied and one regressed. The paired mean over eight works was +0.64 percentage points with a 95% interval of −0.42 to +2.02. Beethoven Op. 95 gained 4.89 points while Op. 59 No. 1 lost 1.82. This is inconclusive evidence of transfer.

## Reproduce

Use the local historical inputs listed in the protocol, their acoustic caches and original prediction directories. The two prediction commands refuse to overwrite a run. Keep both printed seals before calling the graders. Insert each printed seal in the shell variables below. Replaying a historical run cannot restore blind status.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_values.py
python -m scripts.values_fit runs/values/fit1
python -m scripts.values_predict outputs/values/stable-beethoven runs/values/fit1/model.json --workers 8
python -m scripts.values_predict outputs/values/stable-quartets runs/values/fit1/model.json --workers 8 --quartet
B=0fb9d367bce6069322bdd6e05a8638808b4e5c996bac9a1c1184c79b99371719
Q=48061eaa655e2bb149162290795283cfef45003d680141757b81758ed7ee736f
python -m scripts.values_grade outputs/values/stable-beethoven "$B" --workers 8
python -m scripts.values_grade outputs/values/stable-quartets "$Q" --workers 8
python -m scripts.values_errors outputs/values/stable-beethoven "$B"
python -m scripts.values_errors outputs/values/stable-quartets "$Q" --quartet
```

All 640 Beethoven and 316 quartet editions passed MusicXML, MIDI and ledger checks. The first freeze recorded base revision `0dba289` plus the study and concurrent MusicXML expression changes, with expression disabled. The XML auditor changed during grading. We retained the first files and reissued every edition in an isolated checkout of `a172163` plus this study. Training reproduced the same weights. All 4,780 prediction files were byte-identical across runs, as were the grades apart from the run seal. Compare the prediction digests printed by [values_errors](../../scripts/values_errors.py) across machines. The run seals include resource usage, source hashes and paths.

| SHA-256 | Beethoven | Quartets |
| --- | --- | --- |
| First prediction seal | `a3b1229bf7e5bb0c986c88d8917921502d221f069df85b47fe7bc04b57537ffa` | `c93df636bcab9e7caa381b7f5fedae6be7869f724002fa4c16bbed05efd2879e` |
| Stable replay seal | `0fb9d367bce6069322bdd6e05a8638808b4e5c996bac9a1c1184c79b99371719` | `48061eaa655e2bb149162290795283cfef45003d680141757b81758ed7ee736f` |
| Prediction files in both runs | `8b05b6cc388ff52c7941714c9f0392d7d6f7bd7115082e21878aaf4b0b30afd8` | `74722fe41609fe5b5e3df08149b1fe170c81c3e62e6be54745e067fbee859b26` |

Both fits produced `70192bb5d408aebd9d0e0823952f14ee9d251cb9bb73459235fed8a3dd5e342b`. CPU replay used 2.39 seconds and 168 MiB peak process RSS for fitting. Prediction through export took 10.96 and 2.46 seconds respectively on eight workers with peak worker RSS below 74 MiB. No new audio decoding or GPU work was needed. Timings exclude grading. Agent cost was unavailable.
