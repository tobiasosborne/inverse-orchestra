# Choosing a written clock

**Development on 26 previously graded works.** The inputs include a roster-assisted attack ledger and the original chamber pulse as a candidate. With both, nominal section-span F1 on 34 URMP recordings rose from **22.94% to 42.14%**. Omitting the pulse seed gave **32.43%** on the same roster-assisted attacks. Eleven works improved, twelve tied and three regressed for the seeded reader. Five still scored zero. The fixed scoring rules tied the fitted model on the 17 works of Dev B. These are measurements of development progress, conditional on the original acoustic system.

The [original transfer](chamber-transfer.md) was already graded. All 34 recordings are now development material. The first ten had influenced the earlier chamber rules. Here the design, numerical priors and choice of revisions drew on diagnostics across **both** panels. Work exclusions isolate the fitted coefficients and calibration from the omitted composition. They cannot undo those design decisions.

## What reached the page

The [independent grader](../../scripts/chamber_metrics.py) rereads exported concert-pitch MusicXML. A nominal section span requires the exact pitch, section, absolute bar, time signature, rational position and raw MIDI duration. Bar zero starts at MIDI tick zero. The [reference audit](chamber-reference.md) explains the uncertainty of that convention. A pickup may need rests at the beginning of a complete nominal bar. These numbers measure agreement with that encoding, without allowing a shift, stretch, rounded release, alternative selection or corrected bar origin after prediction.

An elapsed match ignores the bar label, counting quarter-note positions from the very beginning. Exact duration still matters for elapsed spans. This separates genuine changes in placement from metre conventions such as 2/2 versus 4/4.

| Development panel | Takes | Works | Elapsed onset | Elapsed span | Nominal onset | Nominal span | Nominal span change, points and 95% resampling interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev A | 10 | 9 | 83.05 → 83.29 | 53.96 → 54.35 | 86.43 → 86.67 | 56.23 → 56.62 | +0.39 [−0.08, 1.05] |
| Dev B | 24 | 17 | 26.03 → 55.86 | 12.89 → 35.87 | 11.18 → 49.51 | 5.31 → 34.48 | +29.17 [14.73, 44.85] |
| All | 34 | 26 | 45.77 → 65.36 | 27.10 → 42.27 | 37.23 → 62.37 | 22.94 → 42.14 | +19.21 [8.71, 30.94] |

On Dev B, removing the seed gave 30.09% nominal span and 32.72% elapsed span. On Dev A this control gave 36.84% and 37.41%. The nominal span gain of 40.63 points for *Pirates* comes entirely from relabelling a three-quarter bar. The elapsed span did not change. The *Fugue* gain is 76.83 points nominal and 19.32 elapsed.

All F1 values in the tables are percentages. Average recordings within work, then average the works equally. Intervals use 20,000 paired work bootstrap draws. They describe the observed variation across works and omit uncertainty from trying multiple designs. Dev B's acoustic section F1 at 100 ms stayed at 91.90%. Pooled over those recordings, correct nominal spans rose from 979 to 6,628 against 18,102 references. The number of placed predictions changed from 17,716 to 17,714.

### What stayed fixed

The inputs are the `unisons` acoustic attack ledgers of the original roster-assisted runs, together with the original 50 Hz beat and downbeat logits and an optional acoustic clock. The [data loader](../../scripts/metre_rank_data.py) checks their hashes. The earlier ten use the original work-omission acoustic runs. The later 24 use the [sealed first transfer](../../benchmarks/chamber-seal.json). Every arm uses identical attack times, releases, pitches and chair assignments. The ranker can tell whether two attacks occupy the same estimated line. It gets no names, titles, roster metadata, MIDI, annotations or grade.

We kept [placement and phrase durations](../../symphony/chamber.py) unchanged. A clock can leave an attack unplaced. Each exported ledger still has to contain the entire original attack sequence. The baseline had to reproduce its original ledger exactly. The final run audited 250 distinct ledgers, MusicXML files, MIDI files and CSV tables with zero failed exports. Identical clock maps were exported once per recording and shared between controls.

## How the ranking works

1. **Track pulses in seconds.** The [pulse reader](../../experiments/metre_rank/pulse.py) combines autocorrelation of detected beats, downbeats and note attacks. Keep up to three distinct period peaks and follow them with dynamic programming on 20 ms frames. Penalize both departures from the estimated tempo and sudden interval changes. Exclude a repeated count-in or short isolated opening noise from clock estimation only. The existing chamber clock can supply another pulse path.
2. **Compare conventions.** The [candidate generator](../../experiments/metre_rank/hypotheses.py) tries quarter counts per pulse from ¼ to 4, including ⅔ and 1½. It considers 2/4, 3/4, 4/4, 2/2, 3/2, 4/2, 3/8, 6/8, 9/8, 12/8 and 6/4 within tempo limits. Each reading gets a complete first measure, testing leading rests in half-quarter increments. One signature applies throughout the passage. The score clock may start before the recording if the initial silence is missing.
3. **Score musical evidence.** Compare pulse and bar accents, secondary accents halfway through a bar, subdivision regularity, duration-weighted onsets, bass and harmonic changes, phrase entries, held notes crossing proposed barlines, closure and [repeated pitch contours](../../experiments/metre_rank/phrases.py). The cut-time term favors a well-supported half-note pulse when the quarters themselves are at a trackable speed. The compound term compares binary and triplet subdivisions of the proposed quarter. These conventions are preferences. An equivalent rescaling of every written value can leave the performance unchanged.
4. **Fit 15 weights.** On training works only, link performance attacks to score onsets using unique partners shared by all longest ordered pitch matches on a reference line. These links come from annotated performances and exact MIDI, a cleaner training signal than the predicted attacks available at inference. A candidate earns a blend of the fraction within ⅛ quarter and a Gaussian timing score of width 0.115 quarter. Multiply by 0.35 plus 0.25 for matching nominal measure length and 0.40 for matching the opening signature. Fit a conditional log-linear ranking to a softmax of 30 times this target. Each work has weight one. A quadratic penalty of 10 times the squared distance from the initial weight vector of twos keeps the small fit near the hand-designed rule. No fitting or reference alignment takes place during inference.
5. **Keep five alternatives.** Collapse tempo variants with identical opening rest and signature whose mean quarter periods lie within 10% of the shortest period in the group. Return the highest score first even for a small margin. Each result includes the contributions to its score, an explicit clock and a list of any pause corrections.
6. **Check pauses and timing.** When a gap covers at least three quarters of a bar and includes over 200 ms of silence, matching contours in adjacent phrases can vote for an omitted or superfluous count. [Require sufficient phase support](../../experiments/metre_rank/pauses.py) and change only the count across that gap. Then use the [existing onset refiner](../../experiments/chamber_meter/timing.py) to move nearby pulse times by at most 45 ms. Neither operation changes an acoustic event or uses a reference.

The training run builds one model per omitted work and a separate model using all 26 works. The latter is for other material only. In every evaluation fold all arrangements of the work stay out. Calibration holds out one additional work at a time inside that fold. The model archive contains no per-recording answers.

## Controls

Each intervention changes one part of the decision on the same panel. Feature ablations zero the named contributions at prediction time, keeping the other fitted weights fixed. Some cues share measurements, so these changes do not add up to independent causal effects.

| Automatic choice | All 26 | Dev A, 9 | Dev B, 17 |
| --- | ---: | ---: | ---: |
| Original chamber clock | 22.94 | 56.23 | 5.31 |
| New first choice | **42.14** | **56.62** | **34.48** |
| Fixed rule weights | 39.56 | 49.17 | 34.48 |
| Remove the original seed and its agreement term | 32.43 | 36.84 | 30.09 |
| Remove secondary accent, tempo, simple, cut-time, compound and short-meter preferences | 27.74 | 49.40 | 16.28 |
| Remove subdivision, duration and sustained-line terms | 29.71 | 42.01 | 23.20 |
| Remove entry, closure, contour, accent, held-line and pause terms | 27.31 | 40.99 | 20.07 |
| Force zero leading rest | 29.22 | 43.45 | 21.68 |
| Skip pause repair | 40.96 | 56.62 | 32.67 |
| Skip local timing refinement | 41.64 | 56.39 | 33.84 |
| Force the [song prior](denomination.md)'s preferred denominator | 39.19 | 56.62 | 29.96 |

**The later-panel gain came from the new readings and scoring rules.** The fitted reweighting tied the fixed rule on that panel. The separate song-prior control deliberately ignores its abstentions. A printed unit preference transferred poorly, especially to cut time. Earlier exploration also sampled timing from playback directions in the existing OpenScore files. Those simulated tempi do not establish how the original music was performed.

### Where the decision matters

- On recordings 28, 29, 32 and 34, 2/2 and 4/4 can share bar lengths in quarters. Recovering 2/2 raised the work's nominal span F1 from zero to 76.83%.
- On 07 the repeated contours supported removing one extra count at each of two gaps. With the new ranker, disabling that repair scored 18.70%. Enabling it scored 49.51%.
- On 35–37 the first choice remained 3/4 in place of 3/2. The third candidates scored 73.35%, 78.03% and 62.78%. Those are separate exports. The first choice scored zero on each.
- On 08 and 43 the opening signature agreed but the absolute positions failed. Changes of meter within a passage remain a limitation, especially on 44. Of 23,815 reference spans, 19,139 had both start and length on the available 24-tick grid. On 11 the representable fraction was only 7.9%. No upper bound adjustment enters the primary grade.

<details>
<summary>All work groups, opening signatures and nominal span F1</summary>

| Recording IDs | Source | Chamber | Ranked | Chamber F1 | Ranked F1 |
| --- | --- | --- | --- | ---: | ---: |
| 01 | 3/4 | 3/4 | 3/4 | 56.36 | 56.36 |
| 03 | 4/4 | 4/4 | 4/4 | 63.35 | 63.35 |
| 05 | 4/4 | 4/4 | 4/4 | 65.03 | 65.03 |
| 13 | 4/4 | 4/4 | 4/4 | 77.46 | 80.28 |
| 17, 18 | 3/4 | 3/4 | 3/4 | 62.19 | 62.19 |
| 26 | 4/4 | 4/4 | 4/4 | 56.69 | 56.69 |
| 31 | 3/4 | 3/4 | 3/4 | 38.39 | 39.42 |
| 38 | 3/4 | 3/4 | 3/4 | 74.90 | 74.90 |
| 42 | 4/4 | 4/4 | 4/4 | 11.73 | 11.37 |
| 02 | 6/8 | 3/4 | 6/8 | 0.00 | 90.57 |
| 04 | 2/4 | 4/4 | 2/4 | 0.00 | 45.84 |
| 07 | 4/4 | 4/4 | 4/4 | 1.07 | 49.51 |
| 08, 12 | 4/4 | 4/4 | 4/4 | 1.15 | 43.71 |
| 09 | 3/4 | 3/4 | 3/4 | 4.02 | 25.76 |
| 11 | 4/4 | 3/4 | 6/8 | 0.00 | 0.00 |
| 14 | 3/4 | 3/4 | 3/4 | 29.19 | 29.19 |
| 15 | 2/4 | 4/4 | 2/4 | 0.00 | 42.86 |
| 19, 20 | 4/4 | 4/4 | 4/4 | 50.63 | 49.82 |
| 21 | 4/4 | 4/4 | 4/4 | 1.56 | 88.96 |
| 24 | 3/4 | 6/8 | 3/4 | 0.00 | 40.63 |
| 28, 29, 32, 34 | 2/2 | 4/4 | 2/2 | 0.00 | 76.83 |
| 33 | 6/8 | 3/4 | 3/4 | 0.00 | 0.00 |
| 35, 36, 37 | 3/2 | 3/4 | 3/4 | 0.00 | 0.00 |
| 40 | 4/2 | 4/4 | 4/4 | 2.51 | 2.51 |
| 43 | 4/4 | 4/4 | 4/4 | 0.00 | 0.00 |
| 44 | 3/4 | 2/4 | 4/4 | 0.09 | 0.00 |

</details>

An average can conceal two very different performances. For *Spring*, recording 08 has zero exact nominal spans while 12 reached 87.42%. Recording 14 lost 10.42 nominal onset points despite a tied span grade. The largest elapsed span losses were 1.62 points on 20 and 33. Only the decision on 07 benefited from pause correction at rank one. The fitted weights changed two first choices, 01 and 05. These individual cases motivate testing the mechanisms on new works.

<details>
<summary>All 34 recordings, before and after the clock change</summary>

| ID | Work | Elapsed onset | Elapsed span | Nominal onset | Nominal span |
| --- | --- | ---: | ---: | ---: | ---: |
| 01 | Jupiter | 95.53 → 95.53 | 56.36 → 56.36 | 95.53 → 95.53 | 56.36 → 56.36 |
| 02 | Sonata | 9.74 → 95.85 | 1.50 → 90.57 | 0.00 → 95.85 | 0.00 → 90.57 |
| 03 | Dance | 90.16 → 90.16 | 63.35 → 63.35 | 90.16 → 90.16 | 63.35 → 63.35 |
| 04 | Allegro | 7.56 → 70.20 | 3.65 → 45.84 | 0.00 → 70.20 | 0.00 → 45.84 |
| 05 | Entertainer | 88.49 → 88.49 | 65.03 → 65.03 | 88.49 → 88.49 | 65.03 → 65.03 |
| 07 | GString | 2.85 → 89.23 | 1.07 → 49.51 | 2.85 → 89.23 | 1.07 → 49.51 |
| 08 | Spring | 8.06 → 7.56 | 0.00 → 0.00 | 8.06 → 7.56 | 0.00 → 0.00 |
| 09 | Jesus | 10.34 → 52.66 | 4.02 → 25.76 | 10.34 → 52.66 | 4.02 → 25.76 |
| 11 | Maria | 3.22 → 3.22 | 0.21 → 0.21 | 0.00 → 0.00 | 0.00 → 0.00 |
| 12 | Spring | 8.85 → 90.11 | 2.31 → 87.42 | 8.85 → 90.11 | 2.31 → 87.42 |
| 13 | Hark | 86.85 → 88.26 | 77.46 → 80.28 | 86.85 → 88.26 | 77.46 → 80.28 |
| 14 | Waltz | 63.71 → 53.29 | 29.19 → 29.19 | 63.71 → 53.29 | 29.19 → 29.19 |
| 15 | Surprise | 2.86 → 92.14 | 0.36 → 42.86 | 0.00 → 92.14 | 0.00 → 42.86 |
| 17 | Nocturne | 64.00 → 64.00 | 42.96 → 42.96 | 94.52 → 94.52 | 63.11 → 63.11 |
| 18 | Nocturne | 60.06 → 60.06 | 40.54 → 40.54 | 90.39 → 90.39 | 61.26 → 61.26 |
| 19 | Pavane | 86.14 → 85.84 | 50.45 → 50.45 | 85.54 → 85.84 | 50.45 → 50.45 |
| 20 | Pavane | 84.14 → 82.38 | 50.81 → 49.19 | 83.85 → 82.38 | 50.81 → 49.19 |
| 21 | Rejouissance | 6.38 → 95.33 | 1.56 → 88.96 | 6.38 → 95.33 | 1.56 → 88.96 |
| 24 | Pirates | 56.84 → 57.54 | 40.63 → 40.63 | 0.00 → 57.54 | 0.00 → 40.63 |
| 26 | King | 78.03 → 78.03 | 56.69 → 56.69 | 78.03 → 78.03 | 56.69 → 56.69 |
| 28 | Fugue | 93.11 → 93.11 | 80.09 → 80.09 | 0.00 → 93.11 | 0.00 → 80.09 |
| 29 | Fugue | 2.33 → 91.17 | 0.89 → 72.40 | 0.00 → 91.17 | 0.00 → 72.40 |
| 31 | Slavonic | 78.22 → 76.25 | 38.39 → 39.42 | 78.22 → 76.25 | 38.39 → 39.42 |
| 32 | Fugue | 85.25 → 91.80 | 81.93 → 87.36 | 0.00 → 91.80 | 0.00 → 87.36 |
| 33 | Elise | 88.08 → 84.85 | 18.99 → 17.37 | 0.00 → 0.00 | 0.00 → 0.00 |
| 34 | Fugue | 79.18 → 79.84 | 67.15 → 67.48 | 0.00 → 79.84 | 0.00 → 67.48 |
| 35 | Rondeau | 6.18 → 6.18 | 1.69 → 1.69 | 0.00 → 0.00 | 0.00 → 0.00 |
| 36 | Rondeau | 6.09 → 6.18 | 1.78 → 1.78 | 0.00 → 0.00 | 0.00 → 0.00 |
| 37 | Rondeau | 5.49 → 5.49 | 1.33 → 1.23 | 0.00 → 0.00 | 0.00 → 0.00 |
| 38 | Jerusalem | 90.04 → 90.04 | 74.90 → 74.90 | 90.04 → 90.04 | 74.90 → 74.90 |
| 40 | Miserere | 16.30 → 16.30 | 6.90 → 6.90 | 5.02 → 5.02 | 2.51 → 2.51 |
| 42 | Arioso | 78.10 → 80.79 | 11.73 → 11.37 | 78.10 → 80.79 | 11.73 → 11.37 |
| 43 | Chorale | 8.41 → 8.41 | 0.00 → 0.00 | 8.41 → 8.41 | 0.00 → 0.00 |
| 44 | K515 | 1.72 → 2.75 | 0.09 → 0.04 | 0.21 → 0.00 | 0.09 → 0.00 |

</details>

## How much to trust a rank

The timing diagnostic asks whether the opening signature is correct and at least half the linked performance attacks lie within ⅛ quarter of their exact score position. Timing success occurred in 71.15% of work-balanced first choices. At least one of the first three succeeded in 82.69%. The first five had the same coverage. For the later works alone these rates were 55.88%, 73.53% and 73.53%. These are diagnostic set coverages. All primary written grades above use the first export.

The pilot assigned over 75% confidence to four recordings. All four failed the timing diagnostic. The revised `confidence` reports the historical success frequency at that **rank**, using inner work omissions. Treat it as historical rank success. Never use it to release or reject an individual score. The timing target can even succeed on an export with very few correct durations. The all-work model's rank-one rate is 71.15%, with a descriptive Wilson interval of 51.95–84.91% treating each composition as one effective observation. The mean probability from the omission models on Dev B was 71.76% against 55.88% observed. The score margin is a separate preference with no probability interpretation.

[Stability test](../../scripts/metre_rank_stability.py) on all recordings. Hold the logits and seed fixed. Six times per recording, remove 4.5% of attacks in expectation, jitter starts with Gaussian standard deviation sampled between 10 and 22 ms and jitter releases by 34 ms standard deviation. The new first reading kept the same signature and stayed within ⅛ quarter of the original map on at least half of the original attacks in 191 of 204 trials. Of 26 recordings stable across all six trials, eight failed the reference timing diagnostic. Consistency cannot settle an ambiguous printed convention.

## Using the ranker

```python
from experiments.metre_rank import Model, rank

model = Model.load("runs/metre-rank/fit/all.npz")
options = rank(d, attacks, seed=clock, model=model, limit=5)
for reading in options:
    print(reading.clock.meters[0], reading.first, reading.margin)
    print(reading.confidence, reading.confidence_interval, reading.pauses)
    print(reading.terms)
```

Supply two 50 Hz logit rows for beats and downbeats in `d["beat"]` and an optional amplitude envelope in `d["env"]`. Use acoustic `Attack` objects or numeric rows of start seconds, end seconds, MIDI pitch and an optional line number. The seed is an optional `experiments.conductor.Clock`. Its source string and score have no effect. Without a fitted model the fixed rule is available with no confidence estimate. `first` is the proposed opening rest in quarters. `terms` sum to the ranking score. `pauses` lists the count changes. Use `reading.as_dict()` to preserve each decision for review.

Use stable-meter passages. A single global period prior can lose the count during a prolonged pause or tempo reset. The first and last partial bars of a cut excerpt need separate interpretation. This experiment does not join mixed-meter sections into a movement.

## Reproduction and integrity

Use the original signed [chamber runs](chamber-transfer.md), acoustic caches and paired grading files locally. The `song_unit` control requires the [separate denomination model](denomination.md). The other inference paths have no dependency on that model. Keep generated files under the ignored `runs/metre-rank/` and `outputs/metre-rank/` directories. Use fresh destinations for each run. The scripts reject overwrites. Record the seals printed by your run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m scripts.metre_rank_train
FIT=$(sha256sum runs/metre-rank/fit/seal.json | cut -d' ' -f1)
python -m scripts.metre_rank_predict "$FIT"
PREDICTION=$(sha256sum outputs/metre-rank/final/seal.json | cut -d' ' -f1)
python -m scripts.metre_rank_grade "$PREDICTION"
python -m scripts.metre_rank_stability "$PREDICTION"
for minutes in 2 10 30; do
    python -m scripts.metre_rank_scale --model runs/metre-rank/fit/all.npz --minutes "$minutes"
done
python -m pytest -q tests/test_metre_rank.py
```

The [trainer](../../scripts/metre_rank_train.py) seals the model assignments. The [predictor](../../scripts/metre_rank_predict.py) checks their bytes without reading the reference files. The [grader](../../scripts/metre_rank_grade.py) verifies the prediction seal before opening the references. The local recording-level report and summary are in `outputs/metre-rank/grade/`.

**History.** The first XML run, preserved at revision `85a5de1`, scored 36.41% over all works. It scored 32.03% on the later works and lost two previously correct readings on the earlier works. After those grades, the second run increased agreement with a seed whose first bar starts at the ensemble entrance and whose accents and subdivisions are supported. It added motif-based pause repair and replaced margin-based confidence with historical rates. It scored 41.64% overall. The existing timing refiner improved both panel averages in that run, so the final version enables it. The final fit reproduced the same all-work model bytes on a second training run. All of these choices are development.

| Artifact | SHA256 |
| --- | --- |
| First prediction seal | `aa4bb999fe19c220d9585a098254f7e779237e7cdf7d4ecfbf5cd96615282241` |
| First grade seal | `a1b632818105af023f2151a04500b1df52b4642c43184a31d09b30a226b87a5f` |
| Second prediction seal | `cc5bdd32bdc34507c793c1ce65a377453285418e8ef387b2e671776084b6920b` |
| Second grade seal | `afea051d97dc2c5f0c7d5fc1a0370a984a78df05a8a52d0c15383938a9757c14` |
| Final model bundle seal | `41fe4f75f0929a1a7c7d7c82edb38a4869587c5e043e2b9868ba003debfb8fc9` |
| All-work model | `09587da4fe5b4aed8e760c99b3f0fd73708282e7c1a14e90aea80db6368473a3` |
| Final prediction seal | `381b1f6f758bb99e5291bc10f70ee03f94378d4a8f516504041ac30cfc18eb6a` |
| Final grade seal | `39ba62cf630accaef0251fe6242173b34c55562de38df92cd9a10949eba216e1` |
| Perturbation seal | `5a61d9f1256d495c6cc7baaea3a95b7019f6808ff74b76dd13aeb6e049989e73` |

### CPU measurements

Python 3.12.3 on an AMD Ryzen Threadripper 3970X, one BLAS thread per worker, no GPU. With cached observations, fitting took 17.18 seconds using five workers for preparation. Prediction including export took 25.73 seconds with six workers, grading 13.89 seconds and the perturbations 18.97 seconds.

The [scale test](../../scripts/metre_rank_scale.py) used 12 synthetic lines in 4/4 with smooth tempo changes, missing beats, false secondary accents and jittered attacks. Standalone ranking without a seed returned the correct signature and number of bars at every length. This measures inference from events and logits, excluding audio analysis and export. Peak resident memory includes the interpreter.

| Duration | Attacks | Bars | One CPU thread | Peak MiB |
| ---: | ---: | ---: | ---: | ---: |
| 2 min | 3,879 | 60 | 0.71 s | 110 |
| 10 min | 20,983 | 300 | 3.11 s | 139 |
| 30 min | 68,048 | 900 | 9.62 s | 205 |
