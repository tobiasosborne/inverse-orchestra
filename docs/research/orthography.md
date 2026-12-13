# Which key, which spelling?

**Use the longer key estimate as a review candidate. Keep individual spelling suggestions separate.** On real quartet scores with simulated transcription errors, exact bar-signature agreement rose from **49.51% to 60.32%**. The unchanged engraver spelled **93.57%** of surviving notes correctly before revision and **93.52%** afterwards. A separate contextual proposal reached **95.73%**. That last result describes advisory suggestions. The [Andante follow-up](andante-reading.md) explicitly applies them to a new version of the ledger.

Key changes remain difficult. The revision reduced the count on those quartets from 900 changes to 520 against 262 in the source scores. It located only 64 at the exact bar with the correct new signature.

## Using the local checkpoint

```python
from experiments.orthography import load, propose, rekey

model = load(
    "runs/orthography/model/model.json",
    "0fe16d2638207f7ce675073ec3f17192b67ab76e81abbe180c353bc177105a41",
)
revised = rekey(score, model)
names = propose(revised, model)
```

[The API](../../experiments/orthography/) changes only `Bar.fifths` and `Bar.mode`. It retains the clock, bar boundaries, meters, acoustic and written notes, pitches, desks, ties and voice assignments. Calling `rekey(score)` without a model uses a fixed tonal rule. With fewer than three distinct pitched classes or total confidence below 1.5, it retains the incoming reading.

Each proposal is a concert `(step, alteration, octave)` in `score.notes` order, or `None` for unpitched percussion. Supply the intended key path before calling `propose`. The proposals preserve sounding pitch. They neither edit the score nor replace MusicXML, MIDI or LilyPond output. Check simultaneous unisons and tied notes when reviewing them.

## The experiment

[Prepare](../../scripts/orthography_prepare.py) the 1,277 previously installed CC0 OpenScore [songs](https://github.com/OpenScore/Lieder) and [quartets](https://github.com/OpenScore/StringQuartets) from the [symbolic collection](denomination.md). Verify local files against their Git blob IDs. Require the directory surname in the normalized composer credit. Keep all files with the same normalized credit in one partition and remove duplicate onset, duration and pitch sequences up to transposition. An alias or a different arrangement can escape these checks.

| Partition | Files | Credited composers | Bars | Pitched attacks |
| --- | ---: | ---: | ---: | ---: |
| Fit on songs | 788 | 101 | 43,390 | 752,571 |
| Calibrate on songs | 172 | 28 | 7,810 | 136,406 |
| Test on songs | 205 | 22 | 10,873 | 182,398 |
| Transfer to quartets | 50 | 34 | 37,942 | 555,278 |

Excluded files comprised 29 with disagreeing staves, 25 with uncertain credits, six missing an opening key or meter, one unsupported meter and one duplicate. Read pitched attacks once at the beginning of ties and omit grace notes. Map positions to 24 ticks per quarter. Rounding affected 464 song and 1,049 quartet test attacks. **None of the admitted test files provided usable major or minor labels.** We measure the literal signed number of fifths. The mode remains a tonal hypothesis.

[Generate](../../scripts/orthography_inputs.py) three paired observation sets. The clean reading uses only pitches, durations, staff lines and metrical positions, with two quarter notes per second. Remove all keys and spellings before inference. In the disturbed version, remove 20% of attacks in expectation, move 18% by three or six ticks, perturb 24% of lengths and shift 8% of pitches by a semitone, tone or octave. Add spurious neighbors and harmonics at a 19% rate. Vary acoustic contact and confidence. The thin condition drops the lowest-median line when possible, with 28% random deletion, 16% pitch errors, 32% insertions and no confidence advantage for surviving attacks. These are simulations on real compositions. They do not measure performance on new recordings.

Use the same altered notes for all readers. A neutral part represents each source line with extra desks for any overlapping unisons. Build a full score and check that the revision preserves every field outside bar key and mode. [The forecast](../../scripts/orthography_predict.py) was [recorded before grading](https://github.com/tobiasosborne/inverse-orchestra/commit/3f37e279d5a26092eef8fae7042d0f8b9eb949dc).

## Method

1. [Form seven pitch-class distributions](../../experiments/orthography/evidence.py) for each bar. Use activity, highest and lowest chord tones, quarter-position attacks, upward and downward semitone arrivals and the final chord. Compress large counts to limit the vote of repeated notes and doublings.
2. [Fit one shared set of weights](../../scripts/orthography_fit.py) for all twelve rotations relative to each signature's major tonic. Train on clean and disturbed songs. Combine a long reading reaching 50 bars to each side with a shorter one reaching 14 bars. Add fixed major and minor profile evidence. Prefer simpler signatures when the pitch distributions are enharmonically identical. Give a modest bonus to the current estimator's choice if it is constant throughout the input.
3. [Find a signature path](../../experiments/orthography/decode.py) by dynamic programming. Charge for changes and their distance in fifths. Require six bars per region, allowing one shorter region if the entire piece is shorter. Refine each proposed boundary within ten bars using unsmoothed pitch evidence and meter changes. Keep one mode per region, estimated from its tonal distribution, bass and ending. The persistence cost and the profile mixture were selected on the calibration songs.
4. [Fit a separate letter ranking](../../scripts/orthography_letters.py) on 267,455 sampled notes from the fitting songs. Consider alternatives with at most a double accidental. The [features](../../experiments/orthography/spelling.py) include distance on the line of fifths, the current engraver's choice, melodic approaches and departures and the surrounding pitch classes at four time scales. For the shuffle control, permute the proposed names within each combination of pitch class, inferred fifths and mode.

## Held results

Percentages in the next two tables first average within file, then within credited composer and finally across composers. The original reader is `symphony.quantize.keys` recomputed on the same ledger. The single reading forces one learned signature throughout. The fixed rule uses no fitted weights. Independent choices use the learned evidence without persistence or boundary refinement.

| Signature accuracy | Original | Single | Fixed | Independent | Local |
| --- | ---: | ---: | ---: | ---: | ---: |
| Songs, clean | 68.67 | 79.70 | 70.73 | 79.93 | 79.30 |
| Songs, disturbed | 68.25 | 80.12 | 71.36 | 80.34 | 79.18 |
| Songs, thin | 66.57 | 80.34 | 68.18 | 77.53 | 80.41 |
| Quartets, clean | 49.04 | 56.54 | 56.67 | 57.95 | 62.25 |
| Quartets, disturbed | 49.51 | 54.90 | 57.27 | 55.83 | 60.32 |
| Quartets, thin | 48.73 | 55.12 | 56.90 | 55.53 | 62.38 |

On disturbed songs, the local gain over the original was +10.92 points, 95% paired interval [+3.63, +21.28]. The quartet gain was +10.80 points [+7.50, +14.08]. Resample whole composers with paired readings, 20,000 draws and seed 6251. The local estimate lost 0.94 points to a single key on songs and gained 5.42 on quartets. The intervals for those comparisons include zero. Only 24 songs contain an actual signature change, compared with 45 quartets.

[Spelling accuracy](../../scripts/orthography_grade.py) uses original events that retained their source line, MIDI pitch, start and stop ticks. Each source identifier can count only once. The middle two columns use the frozen concert speller. The final two use the separate contextual model. Agreement on step at a fixed sounding pitch determines alteration and octave as well.

| Spelling accuracy | Eligible | Original | After rekey | Shuffled suggestions | Suggestions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Songs, clean | 182,398 | 90.37 | 90.46 | 91.33 | 92.19 |
| Songs, disturbed | 83,777 | 90.16 | 90.35 | 90.87 | 91.89 |
| Songs, thin | 61,790 | 90.44 | 90.02 | 90.54 | 91.76 |
| Quartets, clean | 555,278 | 93.47 | 93.76 | 92.85 | 96.06 |
| Quartets, disturbed | 254,933 | 93.57 | 93.52 | 92.61 | 95.73 |
| Quartets, thin | 193,566 | 93.42 | 93.26 | 92.05 | 95.46 |

Under disturbance the delivered spelling change averaged +0.19 points on songs [−0.74, +1.02] and −0.05 on quartets [−0.40, +0.30]. The proposals improved over the rekeyed spelling by +1.54 points [+0.60, +3.01] and +2.21 [+1.73, +2.66], respectively. They beat shuffled proposals on every quartet composer.

### What the averages conceal

- **Change locations.** In disturbed songs, the printed, original and revised rates were 0.52, 1.00 and 0.27 changes per 100 adjacent bars. In quartets they were 0.69, 2.37 and 1.37. The local reader found six of 55 song changes and 64 of 262 quartet changes at the exact bar with the correct new signature. Within two bars the counts were seven and 90. It got every bar right on 147 disturbed songs and no complete quartet. It got zero bars right on 27 songs and two quartets.
- **Chromatic notes.** Among 54,306 surviving quartet attacks outside the printed diatonic scale, the original got 41,166 correct, the revision 40,587 and the proposals 46,457. Even choosing the better mode separately for each bar under the true signature would let the fixed speller reach only 92.12% pooled over all surviving quartet attacks. A different signature can sometimes give the desired chromatic spelling by accident.
- **Cost of edits.** The [error audit](../../scripts/orthography_errors.py) counted 7,468 changed quartet spellings after rekeying, with 3,778 fixes and 3,690 newly wrong. The proposals changed 12,067 more relative to that reading, fixing 9,296 and breaking 2,771. Sixteen of 3,749 same-pitch, same-onset unison groups had conflicting proposed names. The printed source had seven such groups. A future exporter needs an explicit editorial policy for disagreements.

## Reproduce

Use the local OpenScore files described in the denomination study. No network access or pretrained acoustic model is needed. Use fresh destinations and substitute each printed digest from your own run. The seals include local source revisions and timings.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_orthography*.py
R=runs/orthography/final
python -m scripts.orthography_prepare "$R"
S=68573e57b37d32212c2ff123aaad391c74824d6333a6b6e32c0f4fcd3cdc36e1
python -m scripts.orthography_fit "$R" "$S" runs/orthography/draft
K=422ca93f024c88eef6733f478c072b024799d1bedf0043baae876183b5c3a7a7
python -m scripts.orthography_letters "$R" "$S" runs/orthography/draft "$K" runs/orthography/model
M=runs/orthography/model/model.json
H=0fe16d2638207f7ce675073ec3f17192b67ab76e81abbe180c353bc177105a41
P=outputs/orthography/first
python -m scripts.orthography_predict "$R" "$S" "$M" "$H" "$P"
F=f9f80f2276f89d2e6583e3416e3747640a01e3b9e783f6ed5c9964cfe32fd4bb
python -m scripts.orthography_grade "$R" "$P" "$F" outputs/orthography/grade.json
python -m scripts.orthography_errors "$R" "$P" "$F" outputs/orthography/errors.json
python -m scripts.orthography_publish "$R" "$P" "$F" "$M" outputs/orthography/editions
```

The [model and API](https://github.com/tobiasosborne/inverse-orchestra/commit/28957cdeb8e5658352d2295d3bc02ea50adc0f19) were frozen before the held run. CPU preparation took 18.79 s, key fitting 7.28 s, spelling fitting 23.69 s and prediction 28.49 s with five workers. Peak forecast worker RSS was under 155 MiB. No GPU was used. Agent cost was unavailable.

A three-worker replay from the local archives reproduced the input and answer arrays, 5,568-byte model, 255 forecast files and grade values exactly. The [publication check](../../scripts/orthography_publish.py) issued and re-audited a synthetic 36-bar modulation with a tie and a transposing clarinet, then the shortest disturbed song and quartet with predicted changes. Their 853 and 1,803 notes passed concert and part XML, both MIDI clocks, LilyPond and PDF checks. The neutral rehearsal staves check serialization only.

| Record | SHA-256 |
| --- | --- |
| Combined model seal | `8db0a7220bb924db28e41243a58b6f7997d40d74a7047d682c46cdf16efe05fc` |
| Forecast freeze | `bcc1ec932d82f7714c71f4c474cde09f0c903227d608c57b808718d536640f44` |
| Prediction hashes by basename | `358fb1fd3028ccc8ba858033a22605d1048c8f16acd889375ee7941714fbc9e6` |
| First grade | `7d8c6e7641530f6c9426c33174f6dcd4a77fbbace1f964557bbcb3048919d297` |
| Error audit | `fbc18575a829230213402bc249ee9b88e2209ffd072c20d1e08ed7bc4c311dfa` |
