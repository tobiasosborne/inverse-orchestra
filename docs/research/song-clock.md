# Following a voice through changes of meter

**Neither first reading recovered a single exact vocal note.** On the Amsterdam performance the pitch sequence reached 85.39% F1. The clock placed only 11 of the 129 source attacks at the right elapsed position and pitch. On DuPage the corresponding figures were 65.40% and three attacks. A one-signature control matched more measure shapes than the adaptive reader in both performances.

A downbeat can arrive at exactly the right time and still have the wrong measure number. In the synthetic fermata trials the first clock found **98.25% downbeat F1**. It placed only **39.91% of the true pulses within an eighth of a quarter** of their absolute score positions. Counting one extra beat through a held chord can spoil every later position.

The [song clock](../../experiments/song_clock/) tracks a proposed singer and the accompaniment together. It returns an automatic first reading, alternatives and local evidence for review. The experiment separates the physical time of each boundary, the number of pulses counted through each phrase and the convention used to write the pulses.

## First concert readings

The [edition runner](../../scripts/song_clock_print.py) engraved all ten forecasts before the [separate grader](../../scripts/solo_print_grade.py) opened the references. These are the original **initial** grades on a previously studied work. The method had no access to the print reference. The scores below are now development evidence. No alternative or later correction replaces a first choice.

The [grader](../../scripts/solo_print_grade.py) compares the exported singing line with 129 reference notes. An exact match requires pitch, written duration, absolute bar index, rational offset, signature, bar length and pitch spelling including octave. The simpler onset measures omit duration and spelling. The bar-onset column requires pitch, bar and offset. The adjacent column adds the signature and bar length. The shape count compares signature and length at each shared bar index against the 69 reference bars. The reference spans 263 quarters. All F1 entries are percentages.

| Performance | Reading | Bars | Quarters | Shapes / 69 | Elapsed onset | Also length | Bar onset | Also shape | Exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amsterdam | **First** | 81 | 244 | 31 | 8.24 | 3.00 | 3.75 | 1.50 | **0.00** |
| Amsterdam | One signature | 62 | 247 | 45 | 8.24 | 3.00 | 3.75 | 3.00 | 0.75 |
| Amsterdam | Constant speed | 62 | 247 | 45 | 0.75 | 0.00 | 0.75 | 0.00 | 0.00 |
| Amsterdam | No count edits | 81 | 244 | 31 | 8.24 | 3.00 | 3.75 | 1.50 | 0.00 |
| Amsterdam | Without singer events | 79 | 235 | 22 | 3.01 | 0.75 | 4.51 | 2.26 | 0.00 |
| DuPage | **First** | 97 | 256 | 17 | 2.84 | 1.90 | 1.90 | 0.95 | **0.00** |
| DuPage | One signature | 65 | 257 | 49 | 2.84 | 1.90 | 0.95 | 0.95 | 0.00 |
| DuPage | Constant speed | 65 | 257 | 49 | 0.00 | 0.00 | 0.95 | 0.95 | 0.00 |
| DuPage | No count edits | 97 | 256 | 17 | 2.84 | 1.90 | 1.90 | 0.95 | 0.00 |
| DuPage | Without singer events | 92 | 380⅝ | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

The ordered pitch comparison ignores timing and permits insertions and deletions. Its longest common subsequence had 114 matches among 138 proposed Amsterdam pitches and 69 among 82 DuPage pitches. All these attacks reached the two first vocal exports. The two clocks computed without singer events placed one fewer attack each. The sole exact hit among all ten readings came from the Amsterdam one-signature control.

The first maps both produced too many measures and too few quarters. Amsterdam added 12 bars while losing 19 quarters. DuPage added 28 bars while losing seven quarters. That is consistent with both cumulative pulse-count errors and too many short groupings. Aggregate grades cannot locate the individual errors. The strong simulation result for changing meter did not transfer to the two vocal scores.

**Next single-take experiment.** Count pulses between reliable chord renewals and vocal entrances. Let recurring melodic and harmonic phrases in the same take vote for equal internal counts under different tempi. Estimate a prevailing meter from the performance, allow a strong secondary accent inside a bar, and require independent support for departures from the prevailing meter. Compare with recurrence disabled and with a persistent-meter control. Never provide the reference totals to the reader.

## What the reader hears

Only acoustic observations enter the model. An attack has a start, release, concert pitch, velocity, confidence and a flag for the predicted singer. Orchestral player identities, chairs, source names, titles, prior note placements and prior bar maps are ignored. The two global detector signals are 50 Hz beat and downbeat logits. The mixture envelope supplies local intensity and quiet passages.

During development we surveyed **take A's acoustic observations only**. The survey measured duration, velocity and confidence distributions, temporal coverage, envelope levels, and onset and detector-peak spacings overall and in 20-second windows. It suggested long sustained chords, frequent contiguous vocal notes and intermittent strong detector peaks. These observations informed simulator ranges and the choice to combine signals. Take B had no such survey. The forecasts use the same fixed algorithm, with each take processed in a separate fresh process. There is no alignment, sharing of tempo estimates or selection using the other take. No reference melody, printed score, grade or earlier clock was consulted to produce either forecast. Only the aggregate initial results from the independent grading were used to write the concert comparison above.

## How a reading is built

1. **Look for a new sonority.** Smooth attacks on the 50 Hz grid. Give long, confident arrivals more influence than very short detections. Measure changes in the set of held pitch classes on both sides of an attack, with extra weight on the low register. Compress the influence of multiple copies of a pitch. Separately measure the singer's activity, releases, re-entries and changes of level. The [acoustic features](../../experiments/song_clock/evidence.py) do not move or discard attack records.
2. **Estimate a local tempo.** The [tempo search](../../experiments/song_clock/tempo.py) compares sung durations and intervals between chord changes or detector peaks against small vocabularies of plausible musical values. It adds periodicity of the attack signal at the beat and its subdivisions. A smooth tempo path can reset more readily in a quiet region.
3. **Count and group together.** A [dynamic program](../../experiments/song_clock/follow.py) tracks the last physical pulse length, current meter and position within the bar. A change of signature may occur at any full boundary. A quiet interval can stretch beyond the usual acceleration limit. If the singer holds a syllable but the accompaniment keeps articulating, that motion weighs against stretching. Seven policies vary the preferred pulse speed, local tempo constraint, cost of switching meter, weight of the singer and allowance for delayed arrivals.
4. **Compare bar boundaries and holds.** For each pulse path a [second search](../../experiments/song_clock/bars.py) compares bars of two through six pulses and a possible partial opening. A weak internal pulse can be omitted immediately before a supported new arrival if the singer and another pitch are still sounding and at least three quarters of the active notes clear by the next arrival. Conversely a long interval can accommodate another pulse. A retained rival always leaves the pulse count alone.
5. **Choose a clock.** Rescore all candidates with the same beat, bar, tempo, duration and vocal-alignment criteria. Try eighth, quarter, dotted-quarter and half-note units. A consistent preference for thirds over halves across the passage increases support for compound time. The unit stays global even though the number of pulses per bar may vary. Suppress close duplicates and reserve a place among the alternatives for a rival unit. That reservation never changes the top result.

The primary returns a continuous `experiments.conductor.Clock`. The crossing of a barline and the sounding length of a note have different meanings. Keeping the original acoustic ledger is essential if a musician later corrects the count.

## Reading the uncertainty

The bar graph has a best path and also sums the exponentiated scores of every path. Each local `probability` is the normalized mass for that particular edge, including its meter and count edit. The `downbeat` field sums the mass of all paths that start a full bar at the pulse. Both quantities are conditional on this pulse proposal and scoring rule. Neither was calibrated against musicians' scores.

Two further fields compare the chosen reading with the seven unedited pulse proposals. `count_agreement` measures agreement within 0.35 pulse on the length of this interval. `elapsed_agreement` measures agreement within 0.30 pulse on the accumulated count at its start. `review_bars` uses zero-based indices. It flags any edited bar, edge mass below 0.60, interval agreement below 0.65 or accumulated agreement below 0.60. The alternatives' global score margins are in relative ranking units. Several policies can make the same counting mistake.

## Synthetic controls

The [simulator](../../scripts/song_clock_synthetic.py) makes pitched events, velocities, approximate releases and detector curves. It includes a changing accompaniment, singer timing deviations, missing and spurious detections and false pulse accents. The initial experiments used seeds 0–5. The [frozen check](../../scripts/song_clock_evaluate.py) used seeds 20–23 in each of 12 conditions, giving 48 cases. There are four replications per condition. They share timing patterns and orchestration rules. These are engineering checks, with no claim of independent repertoire coverage.

- **Pulse position** measures the fraction of true pulse starts, including any initial fragment, placed within ⅛ quarter on the elapsed score map.
- **Sung position** applies the same threshold at performed vocal attacks, including attacks hidden from the estimator. This mean uses the 44 cases with a singer.
- **Downbeat F1** compares full downbeats one-to-one within 160 ms, without requiring the same bar number.
- **Indexed bar F1** requires the same ordinal bar, same signature and a start within 160 ms. It includes partial openings.

| Choice | Pulse position | Sung position | Downbeat F1 | Indexed bar F1 |
| --- | ---: | ---: | ---: | ---: |
| First choice | 76.97 | 63.45 | 95.29 | 63.61 |
| Same pulse trajectory, one signature | 76.97 | 63.45 | 54.43 | 19.41 |
| One signature and constant speed | 14.09 | 13.67 | 17.27 | 10.55 |
| No second-stage count edits | 72.85 | 59.97 | 95.23 | 63.09 |
| Search without predicted singer events | 68.32 | 52.97 | 95.79 | 72.04 |

The first control keeps the selected physical pulses and estimates a single meter and phase. The ending can extend to complete its last bar. The second keeps just the two endpoints of that map and interpolates uniformly. The no-edit search still permits tempo changes and long intervals. The no-singer search repeats inference with the same mixture logits and envelope, so the sound of the singer remains in those signals. All numbers are means of case percentages.

**Changing the grouping helped find physical and indexed bars.** The singer improved the mean position estimates, but removing the singer improved indexed bar F1 by 8.43 points. Independent checks of both readings matter. The primary recovered the number of measures in 26 of 48 cases, the one-signature control in 12 and the no-singer control in 32.

| Condition | Pulse position | Sung position | Downbeat F1 | Indexed bar F1 |
| --- | ---: | ---: | ---: | ---: |
| Steady | 100.00 | 98.73 | 100.00 | 100.00 |
| Rubato | 100.00 | 83.89 | 100.00 | 100.00 |
| Changing meter | 99.70 | 86.94 | 99.11 | 61.53 |
| Fermatas | 39.91 | 30.73 | 98.25 | 73.62 |
| Tempo reset | 89.29 | 67.34 | 99.56 | 88.11 |
| Pickup | 100.00 | 82.12 | 99.14 | 84.17 |
| Sparse accompaniment | 42.46 | 35.79 | 85.76 | 26.06 |
| Misleading pulse accents | 72.02 | 59.65 | 80.38 | 26.21 |
| Instrumental | 99.25 | — | 99.55 | 78.64 |
| Displaced chord changes | 87.39 | 71.80 | 86.30 | 47.75 |
| Missing singer events | 92.27 | 79.14 | 96.83 | 77.29 |
| Compound meter | 1.35 | 1.87 | 98.58 | 0.00 |

The compound cases are a sharp failure of denomination. The orchestra's groups of three can also be interpreted as triplets. The algorithm can agree on the bar's physical arrival but disagree on the printed beat and therefore the cumulative quarter position. Across all simulations the model flagged 28.12% of bars on average. Its mean edge mass was 86.61%. High conditional mass does not certify the absolute count.

## Using the reader

```python
from experiments.song_clock import rank

options = rank(d, attacks, limit=5, workers=1)
chosen = options[0]
print(chosen.clock.meters, chosen.clock.pickup)
print(chosen.diagnostics["review_bars"])
print(chosen.diagnostics["terms"])
```

Supply two 50 Hz logit rows in `d["beat"]` and a 50 Hz amplitude envelope in `d["env"]`. The current `Attack` adapter uses part 12 for the predicted soloist. For anonymous numeric input use rows of start seconds, release seconds, MIDI pitch and a binary solo flag, optionally followed by MIDI velocity and confidence in [0, 1]. Each result contains a conductor `Clock`, a relative ranking score and diagnostics. `as_dict()` serializes all three. No model or corpus download is required for ranking available events.

## Reproduction and integrity

The [simulation generator](../../scripts/song_clock_synthetic.py), evaluation and forecast code are fixed at revision `7f6d2c3`. Use the project's CPU dependencies. The simulation requires no recordings or trained parameters. The [forecast](../../scripts/song_clock_blind.py) requires the two specified existing local observation bundles. Both commands require fresh output directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m pytest -q tests/test_song_clock.py
python -m scripts.song_clock_evaluate --start 20 --count 4 --workers 5
python -m scripts.song_clock_blind --workers 5
# Using the logged first forecast and the original local grading materials
python -m scripts.song_clock_print --out outputs/song-clock/editions
```

The [input adapter](../../scripts/song_clock_inputs.py) reads just the acoustic attack collection from each existing ledger. Take A already has the predicted soloist. For take B it removes the old two voice categories and inserts the independently estimated line, retaining even those attacks the previous writer could not place. Both use the cached primary mixture's beat and envelope arrays. The run freezes the inputs and code, hashes the attacks before and after each search, checks each clock's JSON round trip and seals the outputs. The two forecasts and their controls used 48.76 seconds wall time on CPU. The synthetic validation used 230.26 seconds. Both used at most five workers and no GPU.

Each folder under `outputs/song-clock/first/` contains the first `clock.json`, a `report.json` with local uncertainties, and `alternatives.json` including the first choice. The four control clocks are `uniform.json`, `straight.json`, `no_edits.json` and `no_solo.json`. All 14 forecast artifacts verified against the seal. The first clocks and alternatives remain unchanged for independent evaluation.

| Artifact | SHA256 |
| --- | --- |
| Synthetic freeze | `2986e8c852483a350b7c1e4043dc3fc569b646e33d85ab00951932f5eac00080` |
| Synthetic seal | `8b37d6fa1419d6ecc661855ab35b8ae8932f745dd7988f229afbc76fdf4bd144` |
| Forecast freeze | `ff8fc31aa2f834c2dad2a93040dfec1649448008c6a690f2cf6521e9d7ef97c6` |
| Forecast seal | `eaf75e39877e855c27bc868630eae06d45c8c56365ed1d82f0f202f599be5fd1` |
| Take A first clock | `5c39788c0d318f0c911d59a6b6fea42544173e95070a891548be3e332e49fc1a` |
| Take B first clock | `2aad7e8d12b6f82d97a361371e0488f4ca01464c930eabb17333716f96d14a49` |

[Individual edition and grade receipts](../../benchmarks/song-clock-editions.json) bind all ten runs to the [first forecast](../../benchmarks/song-clock.json). The print runner uses that exact forecast digest. A new copy in a different directory can have a different digest because the freeze includes paths.
