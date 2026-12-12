# Can we hear a printed note value?

**Keep alternative units.** A prior learned from printed songs improved the probabilities assigned to held-out songs. It gave the same first choices as a simple frequency table on jittered inputs. Transfer to string quartets was inconclusive. The model stays experimental and does not change any score.

Consider a passage with three counts per measure. A reader proposes 3/4. Another proposes 3/8, halves all written lengths and halves the rate in quarters per minute. The musicians make exactly the same sounds. More generally, replacing denominator $d$ with $d'$ and multiplying every quarter-note coordinate by $d/d'$ keeps every performance time, count, grouping, barline and pickup boundary in seconds fixed. This operation cannot resolve a dispute about the pulse rate or the number of counts per bar.

A recording can suggest which convention an engraver might prefer. It cannot determine which equivalent version was on a particular page. In a control with one copy under each of four equally likely printed units, every deterministic choice scores exactly 25%. A set containing two units covers 50%. All 1,254 clean and disturbed inputs in this experiment gave identical predictions after relabeling the input clock in each of the four units. A separate [synthetic test](../../tests/test_denomination.py) starts from two distinct encodings including a chord, a tie and a second voice and checks that even the disturbed observations coincide.

## Experiment

The [frozen protocol](../../benchmarks/denomination.md) uses OpenScore's CC0 [Lieder](https://github.com/OpenScore/Lieder) and [String Quartets](https://github.com/OpenScore/StringQuartets) transcriptions. See the corpus reports by [Gotham and Jonas](https://doi.org/10.17613/1my2-dm23) and [Gotham, Redbond, Bower and Jonas](https://doi.org/10.1145/3625135.3625155). The fetcher pins selected MusicXML files by commit and blob digest. No target recording or score entered the study.

This is a **simulation with known grouping**. We read written durations from MusicXML, join ties, normalize each measure to its numerator in counts and remove the source denominator. In compound meter three counts can make one dotted beat. We sample tempo independently of the label. Disturbed examples include rubato, imperfect clock knots, attack jitter, release changes, 10% deletion and 4% octave insertions. There is no recording-specific timing evidence, audio detector, pedal simulation or attempt to infer actual performance tempi.

| Split | Files selected | Eligible spans | Supported spans |
| --- | ---: | ---: | ---: |
| Songs for fitting | 822 | 811 | 806 |
| Songs for calibration | 175 | 165 | 165 |
| Test songs | 223 | 202 | 200 |
| Transfer quartets | 57 | 425 | 422 |

Use the first eligible 8–24 full bars per song and one such sample per consecutive run in a common signature in the quartets. The two unsupported test songs used seven counts. Three quartet spans used five. The system abstained on all five. For the supported task, average spans within each file, then average the files equally.

**Source audit after sealing.** The original split used surname directories. Two anthology directories cover multiple actual composers. One test file also had an identical MusicXML blob under another name within test. After normalizing for transposition and rounding to five decimal places in counts, four pairs of passages matched, all within their respective splits. No identical normalized passage crossed splits. The stricter diagnostic below drops supported test files whose directory surname is absent from the credited composer or occurs in any fit or calibration credit. It removes 13 song files, including one copy of the duplicate, and no quartets. The first run remains intact. These checks cannot rule out every arrangement or partial quotation.

## What the model uses

1. Start with the denominator frequency for the proposed numerator, adding half a file to each of 2, 4, 8 and 16. The count path, pitches and sounding intervals are the only observations.
2. Merge attacks within one eighth of a count of the first attack in a cluster. Measure attacks per count, gap and sounding-length quantiles, concentrations at whole and half counts, the proportion of short gaps and a release-to-next-attack proxy for detachment. Short gaps can include flourishes. Unmeasured grace notes are omitted. Estimate harmonic activity by changes in attacked pitch-class sets across occupied half-counts.
3. Fit a separate regularized multinomial logistic adjustment to log frequencies for each numerator. Each song's clean and noisy examples carry half weight apiece. Center and scale features on training data, clip to ±2.5 standard deviations and penalize the squared coefficient norm by a factor of 10. Training-only exploration compared penalty strengths. Require ten minority files and a positive fivefold log-score gain grouped by surname directory. Three counts gained 0.0542 nats and six gained 0.0208. Two lost 0.0056. Only the first two gains activated adjustments. For 2, 4, 9 and 12 counts the model reports the frequency table alone.
4. For each numerator separately, take the smaller probability assigned to the correct answer across both conditions of each calibration song. Sort the $m$ scores in ascending order and use rank $\lfloor (m+1)/10\rfloor$ as the inclusion threshold. Rank one selects the smallest score. Rank zero keeps every unit. Always retain the top answer and include at least two when its probability falls below 0.90. Keep all four when fewer than eight full bars or 24 observations remain, onsets span less than four bars or log attack density lies over three training standard deviations from the mean.

This is a split calibration rule for sets, with a nominal 90% target. The two observations from one song are dependent. Composer clustering and transfer between ensembles also limit any exchangeability argument. Measure actual coverage on each panel. A high singleton rate can come from the prevalence of one convention alone.

## Results

Loss is mean negative log probability of the source denominator in nats. Lower is better. The shuffle column gives the expected loss using a different work's evidence with the same numerator. Precision among singleton decisions divides work-weighted correct decisions by work-weighted singleton decisions.

| Panel | Model | Frequency | Shuffle | Top choice | Set coverage | Singleton rate | Singleton precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 song files, clean | 0.2969 | 0.3350 | 0.3607 | 89.00% | 99.00% | 44.50% | 97.75% |
| 200 song files, disturbed | 0.2963 | 0.3350 | 0.3604 | 89.00% | 99.00% | 44.50% | 97.75% |
| 187 songs after credit check, disturbed | 0.3099 | 0.3494 | 0.3725 | 88.24% | 98.93% | 43.85% | 97.56% |
| 57 quartets, clean | 0.6517 | 0.6644 | 0.7036 | 74.36% | 95.66% | 33.62% | 90.94% |
| 57 quartets, disturbed | 0.6521 | 0.6644 | 0.7020 | 74.44% | 95.66% | 35.09% | 92.10% |

On disturbed songs the reduction in loss against frequency was 0.0387 nats with a paired 95% interval of [0.0204, 0.0640]. The stricter subset gave 0.0396 [0.0196, 0.0680]. On quartets the corresponding gain was 0.0123 [−0.0176, 0.0402]. The gain over shuffled quartet evidence was 0.0499 [0.0208, 0.0869]. Intervals resample surname-directory clusters 5,000 times with fitted probabilities and donor scores fixed. Both average losses improved on both panels, but the quartet comparison against frequency is uncertain.

**Rare spellings expose the failure.** On disturbed quartets all 23 spans in 3/8 ranked 3/4 first. Two even returned that wrong answer as a singleton. The same mistake occurred on four of ten spans in 3/2. All 45 spans in 2/2 ranked 2/4 first, though none received a singleton. In six-count quartets set coverage fell to 85.51% by work. On both disturbed panels every forced top choice matched frequency alone.

A post-freeze diagnostic removes the frequency preference between /4 and /8. Divide their posterior odds by their training odds, take logs and average within each work and printed unit. Giving each unit equal weight, the sign identified 72.9% in triple-count songs after the credit check and 56.1% in quartets. There were 41 and 10 song examples respectively, then 40 and 14 quartet work–unit pairs. For six counts the figures were 41.7% and 56.1%, with only two /4 songs. These comparisons describe a weak cue. They do not justify rewriting a new ensemble's meter.

## Using the local prior

Run the fetch, preparation and training commands below once. No model file is distributed.

```python
from experiments.denomination import Model, infer, rescale, segments

prior = Model.load()
decision = infer(clock, events, model=prior)
print(decision.as_dict())
alternatives = [rescale(clock, d) for d in decision.candidates]
for first, stop, result in segments(score, model=prior):
    print(first, stop, result.choice, result.reason)
```

Supply a constant-meter `experiments.conductor.Clock` and rows of start seconds, end seconds and MIDI pitch, or acoustic attack objects. A fourth numeric player column is ignored. Alternatively use `infer(score)` with a `symphony.score.Score`. The latter reads its acoustic attacks and clock, ignoring written note assignments. `segments` returns zero-based half-open bar ranges for mixed paths. Partial outer bars are excluded from feature computation. A singleton makes `choice` an integer, otherwise it is `None`. `rescale` returns a new constant-meter clock retaining the incoming path score. That score is not a new likelihood. Never compare the denomination probabilities across proposed groupings as if they were probabilities of the paths. The test used short passages. Results on longer spans or on actual detector output are extrapolations.

## Reproduction

Use a fresh checkout with the project's CPU test dependencies. Keep all archives, models, predictions and reference labels in the ignored directories. The scripts use exclusive creation for prepared data and first results. Use the seal printed by your run for the last two commands.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.denomination_fetch
python -m scripts.denomination_prepare fit
python -m scripts.denomination_prepare cal
python -m scripts.denomination_train
python -m scripts.denomination_prepare test
python -m scripts.denomination_prepare transfer
SEAL=$(python -m scripts.denomination_predict | awk '{print $NF}')
echo "$SEAL"
python -m scripts.denomination_grade "$SEAL"
python -m scripts.denomination_audit "$SEAL"
python -m pytest -q tests/test_denomination.py
```

The first run used Python 3.12.3 on CPU, one BLAS thread, no GPU and the project's pinned test packages. The working tree extended revision `5457b72bd3611733c60aa90498476312265e00cc`. The seal covers the working source hashes, anonymous inputs and model. The later audit script adds a source to future freezes. Repeated training from the prepared files reproduced the exact model bytes in 3.24 seconds at 133 MiB peak resident memory. First prediction including all relabeling checks took 5.71 seconds at 63 MiB. These times exclude download and score preparation.

| Artifact | First SHA256 |
| --- | --- |
| Local model | `60ec0cc42c0df179158607315194755561911151b330e129c3a9a8214a4e9a26` |
| Freeze | `10abc776063eb0d8ff35a9c31e040010c6b79aec4e9b308ddbb8da84e030a464` |
| Predictions | `b22caf5d66d3d1d9715bf42f7b9a0706af25b806e6401bfd63efa93b2faa45d6` |
| Seal | `53753bd55eaa69b24cfdbf037e611106c64b1b320631a7eb890b98ce0077def7` |
