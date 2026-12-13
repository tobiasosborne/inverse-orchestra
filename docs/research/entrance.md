# Where does written time start?

**Development result.** Changing the written scale and opening of an existing clock raised exact elapsed pitch-onset F1 from **24.23% to 57.74%** on nine live wind-quintet movements. Requiring the exact source MIDI gate as well raised F1 from **4.71% to 11.09%**. The first choice changed on five movements. Four accounted for almost all the improvement.

The result depends on the sample. All nine movements are drawn from three works by one composer, played by one ensemble and sharing a credited MIDI transcriber. Removing the strongest work brings the remaining onset mean below 50%. Keep the original reading available and test the frozen rule on different works and performers.

## What was known

The [earlier live experiment](chamber-live.md) had already exposed the recordings and grades. Its [clock audit](../../scripts/live_clock_audit.py) asked how often the original clock located a performed attack within ⅛ quarter. The answer was 16.28%. With the **reference** selecting a single offset per movement, this rose to 46.83%. Allowing the reference to select both offset and rate gave 86.43%. These diagnostic figures measure timing at known attacks. They cannot be compared directly to F1 on detected pitches.

We examined the historical diagnostics, including the per-movement factors and offsets, and anonymous acoustic features before designing and tuning the rules. We also explored fitting conditional scale preferences on earlier chamber data. A learned scale preference transferred inconsistently. The submitted algorithm uses fixed numerical heuristics and needs no fitted clock weights. The live alignment files and source MIDI were opened for this experiment's scoring only after sealing its first exports. **Every panel here is development material.** The seal preserves the decisions and controls made before that grading step. It cannot restore the earlier blind status.

## One automatic decision

Let $q(t)$ be the existing map from seconds to written quarters. The candidate writes $s(q(t)-a)$ in the body of the movement. The factor $s$ changes the printed note values. The origin $a$ is expressed in the input clock's quarters. In a short opening region the time knots can also move to align the first supported attack. No operation changes the acoustic attack list.

- **Choose a unit.** The [scale rule](../../experiments/entrance/units.py) compares the original unit with half-length values. It measures concentration on quarter and eighth grids, beat and downbeat periodicity, the rate of distinct attack groups and the prevalence of held events. Very short bars and slow proposed quarters incur a penalty. A compound reading with three occupied subdivisions on over half the dotted beats can also compete as a simple pulse with triplets. For example, 6/8 can become 2/4 at a factor of ⅔. There is no general search over faster rates.
- **Find the first supported entrance.** The [opening rule](../../experiments/entrance/opening.py) clusters pitch attacks within 87 ms, discounts detached sounds well before the clock and checks the level of a quiet overlapping detection at the audio boundary. It retains an existing full opening bar when the first event is within 1.2 quarters of the next boundary and no contrary evidence was found. Other candidates include trimming to the nearest half-quarter and keeping the initial origin. A pickup can start at elapsed zero while remaining off the downbeat.
- **Check the opening against a later return.** Compare nine successive pitch sets and the ratios of their inter-attack intervals. Require at least four distinct pitches, a similarity of at least 0.90 and consistent displacement over the last three groups. A match can identify how much the initial clock stretched the phrase. It never folds or deletes the return.
- **Write the first choice.** The [clock transform](../../experiments/entrance/) changes signatures to maintain later physical bar times. It constructs a partial measure where needed and adjusts only the early timing knots if the inferred opening differs from the original by over 0.08 quarter. The candidates' scores are relative preferences within a passage. They carry no probability interpretation.

The reader sees start, end and pitch in seconds and MIDI units, two 50 Hz beat-logit rows, a 50 Hz RMS envelope and the original acoustic clock. It does not read player labels, source titles, identifiers, alignments or the grouping network. The pitch detector and the single anonymous staff were fixed. No training-history guarantee is made about externally trained acoustic models.

## What reached the page

The [grader](../../scripts/entrance_grade.py) rereads the concert MusicXML, joins ties and calls the existing [live metrics](../../scripts/live_grader.py). This study focuses on identical MIDI pitch and elapsed quarter coordinate. The [original benchmark](../../benchmarks/chamber-live.md) also requires the literal MIDI gate length. The named comparison instead adds the supplied note-value length. The original decimal tolerance, unsupported events and duplicated pitches remain in force. No post-prediction correction is allowed.

Values are percentages. Average movements within each work, then the three works equally. Intervals use 20,000 paired work bootstrap samples, seed 6251. With only three works and extensive exploration on the same material these intervals describe this panel.

| Measure | Original | First choice | Change in points | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Acoustic pitch onset within 100 ms | 84.71 | 84.71 | 0.00 | [0.00, 0.00] |
| Clock within ⅛ quarter at reference attacks | 16.28 | 57.35 | +41.07 | [29.94, 56.12] |
| Exact elapsed pitch onset | 24.23 | 57.74 | +33.51 | [25.93, 48.20] |
| Also match raw gate | 4.71 | 11.09 | +6.38 | [5.50, 7.98] |
| Instead match named length | 11.35 | 29.32 | +17.96 | [14.67, 23.86] |

Pooled over the movements, all 23,510 proposals were preserved. The original clock placed 23,503 attacks and the new clock placed 23,495. Exact onset hits rose from 6,692 to 13,722 against 24,820 annotations. Raw gate hits rose from 1,297 to 2,658 and named-length hits from 3,247 to 7,106. The same [reference limitations](chamber-live.md) apply. In particular 15,133 source positions or gate lengths cannot be represented on the 24-tick grid. None received a special allowance.

**Bar positions remain a separate failure.** Only three movements passed the reconciliation required to test the nominal MIDI grid. On those, nominal pitch onset by bar fell from 8.07% to 6.33%. The panel supplies no independently corroborated native print bars. An improved elapsed clock can still give an editor the wrong signature or wrong first measure.

### Controls on identical detections

| Choice | Elapsed onset | Also gate | Instead named | Clock within ⅛ |
| --- | ---: | ---: | ---: | ---: |
| Existing chamber clock | 24.23 | 4.71 | 11.35 | 16.28 |
| Trim to first supported group only | 24.66 | 4.74 | 11.70 | 18.45 |
| New origin only | 31.04 | 5.98 | 15.42 | 26.66 |
| New scale only | 37.39 | 6.59 | 17.51 | 26.78 |
| New scale plus unconditional trim | 51.36 | 9.84 | 25.60 | 49.15 |
| **New first choice** | **57.74** | **11.09** | **29.32** | **57.35** |
| Competing scale, same origin | 6.57 | 0.41 | 2.06 | 0.22 |
| Origin one input quarter earlier | 18.16 | 2.06 | 8.55 | 0.18 |
| Second-ranked reading | 10.20 | 1.15 | 4.30 | 0.31 |
| Finer negative pickup | 59.08 | 11.29 | 30.04 | 55.08 |

The competing-scale control uses ½ when the chosen factor is one and one otherwise. The last control rounds a pre-clock entrance between −0.99 and −0.12 quarter to the nearest sixteenth note. It scored higher on exact note matches, entirely through movement 2081, even as anchor accuracy fell. The headline retains the original frozen choice. These controls have overlapping effects.

### Individual movements and selection sensitivity

| ID | Factor | Origin | Onset before → after | Gate after | Named after | Clock within ⅛ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2075 | 1 | 0 | 75.61 → 75.61 | 14.72 | 40.97 | 69.02 |
| 2076 | ⅔ | 1½ | 4.06 → 81.85 | 16.91 | 47.17 | 89.83 |
| 2077 | 1 | 0 | 78.91 → 78.91 | 19.41 | 36.47 | 75.87 |
| 2078 | 1 | −½ | 22.08 → 83.28 | 16.60 | 49.27 | 73.97 |
| 2079 | ½ | 0 | 4.60 → 88.01 | 12.65 | 35.17 | 94.73 |
| 2080 | 1 | 0 | 16.86 → 16.86 | 1.40 | 7.38 | 0.00 |
| 2081 | 1 | −½ | 3.18 → 3.69 | 0.60 | 1.72 | 20.56 |
| 2082 | 1 | 0 | 5.93 → 5.93 | 0.19 | 1.04 | 0.19 |
| 2083 | ½ | 2 | 6.83 → 85.52 | 17.30 | 44.67 | 91.96 |

On 2076 the reader discounted one quiet overlapping group at the recording boundary and wrote three even subdivisions as triplets. On 2078 the repeated opening suggested a half-quarter correction. Trimming to the first group alone left that movement at 22.08%. On 2083 both a shorter printed unit and a different origin mattered.

The three weakest readings illustrate distinct problems. After the seal, median signed timing error on 2080 moved from about +3.4 quarters early on to +1.4 later. One offset cannot correct that step. On 2081 a small persistent displacement of roughly +0.18 quarter spoiled most exact matches. On 2082 the uncorrected rate left more than 200 quarters of error by the last tenth of the movement. The broad accuracy of the best movements cannot be assumed on even a neighboring movement.

| Quintet | Onset before → after | Gate before → after | Onset mean if this work were left out |
| --- | ---: | ---: | ---: |
| 1 | 52.86 → 78.79 | 11.52 → 17.01 | 47.22 |
| 2 | 14.51 → 62.72 | 2.24 → 10.22 | 55.25 |
| 3 | 5.31 → 31.71 | 0.37 → 6.03 | 70.75 |

The omission column simply removes a work from the final average. It involves no refit. The movements share repertoire, ensemble and editing practice. This panel cannot identify how much the rule depends on any of them.

## Check against earlier chamber work

For the exposed URMP panel we kept the 34 original `unisons` ledgers, including their section assignments. The entrance decision used only their pitch and acoustic times. We tested both the original chamber map and the earlier [work-omission ranker](metre-rank.md). The earlier study used roster assistance. This regression check is distinct from the pitch-only live comparison.

| URMP starting clock | Works | Exact elapsed pitch onset | Exact nominal section span |
| --- | ---: | ---: | ---: |
| Original, earlier panel | 9 | 85.32 → 85.32 | 56.23 → 56.23 |
| Original, later panel | 17 | 28.62 → 34.67 | 5.31 → 7.63 |
| Original, all | 26 | 48.25 → 52.20 | 22.94 → 24.45 |
| Ranked, earlier panel | 9 | 85.56 → 85.56 | 56.62 → 56.62 |
| Ranked, later panel | 17 | 58.36 → 60.09 | 34.48 → 34.48 |
| Ranked, all | 26 | 67.78 → 68.90 | 42.14 → 42.14 |

Across 26 works the paired onset gains were +3.95 points [−0.02, 11.14] and +1.13 [−0.06, 3.44]. The largest gains came on recording 15 with the original seed and 11 with the ranked seed. Recording 08 lost about two points and one point respectively. No overall gain is assured on this sample.

## Use and reproduce

```python
from experiments.entrance import rank

options = rank(d, attacks, seed=clock, limit=5)
for reading in options:
    print(reading.scale, reading.origin, reading.reason, reading.score)
chosen = options[0].clock
```

Supply `d["beat"]` and `d["env"]` at 50 Hz. The event rows can be `Attack` objects or numeric start, end and pitch triples. The optional fourth numeric column is ignored. Use a valid `experiments.conductor.Clock` spanning the performance. The reader does not correct arbitrary local drift. It cannot determine an editor's choice of elapsed zero when several choices give identical sound.

The [input script](../../scripts/entrance_inputs.py) checks the original [pitch-only forecast](../../benchmarks/chamber-live-forecast.json), then recomputes only the waveform envelope and beat logits with the existing local Beat This checkpoint on CPU. [Prediction](../../scripts/entrance_predict.py) verifies the inputs and reuses the original chamber clocks. The original ledgers had to reproduce exactly. Equal clock maps share exports. The run produced 107 distinct scores with no failures across both panels and all controls. The original live metrics also had to reproduce in the independent grader.

Use the original local live-run inputs, predictions, acquired grading files, URMP chamber runs and clock ranker study. The commands require fresh output directories. Retain the seal printed by your prediction run for grading.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m scripts.entrance_inputs
python -m scripts.entrance_predict
SEAL=$(sha256sum outputs/entrance/first/seal.json | cut -d' ' -f1)
python -m scripts.entrance_grade "$SEAL"
python -m pytest -q tests/test_entrance.py
```

The feature stage took 88.31 seconds with five CPU threads and about 1 GiB peak resident memory. Prediction took 18.67 seconds and grading took 8.83 seconds with five workers. No GPU or network was used. The clocks, scores, acoustic inputs and grading records stay local.

| First artifact | SHA256 |
| --- | --- |
| Acoustic input seal | `5f885cee20f890b1f74acf48636a79b87e13185b40af4db20d5f64ffd9414c9a` |
| Prediction freeze | `2651bbedda7bd1f29f627f7e8c0f91db362455f3d3e3444d32bd0cfffb52d1a7` |
| Prediction seal | `d2f4a2fb03a57902a04b8f03fa2a6c83561633a2c04f08eacec03df4fb04a7d6` |
| Grade seal | `9421d8ef5575981613cd25059660b836b629b29d8f3ca2c584b9bca27282b0a5` |
| Summary | `e0df9569bb5d2d86e6665f48e3b91cdfb2e83ed78db54946cd030cbb17c699a7` |
