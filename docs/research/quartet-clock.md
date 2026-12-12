# A clock for a string quartet

**The first unseen-work result was 24.05% exact written-note F1.** The previous string decoder scored 5.02% on the same panel. Improvement was positive for seven of eight works. Fifteen clips reached 70% or better, but no complete edition passed. Meter, duration and even the absolute pitch standard remain open problems.

## Test design

The [protocol](../../benchmarks/quartet_clock.md) fixes the work split, the measure of success, the information budget and the model choice. The [data builder](../../scripts/quartet_data.py) uses [QuartSet v1](https://doi.org/10.5281/zenodo.15708701) by Erika Rumbold and George Tzanetakis, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original WAVs were unmodified. All editions and fitted models are derived research artifacts and stay local.

We used 193 excerpts to fit and 39 to develop the methods. Ten development works were used for the initial fit and three others for model choice. The last fit allowed all 13 works. It used 225 distinct audio files. Test includes all 82 eligible excerpts from the remaining eight catalogue works. The baseline and three experimental systems saw the same acoustic models and an unordered quartet roster. They had no title, catalogue ID, tempo, key or bar count. No evaluation score was read before verification of the prediction seal. Different performers and disjoint acoustic pretraining cannot be guaranteed.

## How it works

The decoder searches [clocks](../../experiments/quartet/clock.py) at several pulse levels. Each candidate has a meter, bar count and a path through performance time. A Viterbi search permits elastic timing while preserving the number of pulses. Evidence comes from bass notes, attack clusters, releases and predicted beats and downbeats. Boundaries have a strong prior because these are excerpts. A classifier compares onset alignment, subdivision clarity, accent contrasts, notational costs and tempo. A separate [voice model](../../experiments/quartet/events.py) estimates staff probabilities from the acoustic evidence and the changing order of sounding notes.

- **Baseline** is the previous string decoder at `3bb7558`.
- **Clock** selects a clock and uses a beam to place notes on staves with heuristic durations.
- **Linked** was chosen before the final test. It adds [learned onset and release choices](../../experiments/quartet/rhythm.py), [connections between attacks](../../experiments/quartet/links.py), an additional view of cut-off starts and a four-player beam. The last fit used 18,763 aligned notes, 304,724 candidate links and 41,000 clock hypotheses for the first ranker. The training alignments are estimates based on the provided scores, not manually labeled note times.
- **Accents** adds an alternative ranker with harmonic recurrence, within-clip contrasts and conditional logit scores. Its development outcome was weaker. It remained a secondary comparison on the final panel.

The [reader](../../scripts/quartet_reference.py) independently advances each Humdrum voice. It handles part splits, double stops, chords with a tie in just one member, and clipped ties. The old reader agreed on all 227 development excerpts it could handle. Five more required the expanded reader. All 82 test scores parsed. Each ordinary attack must match player, MIDI pitch, measure index, exact rational onset and tied duration. Grace notes are separate. A 2/2 reading and a 4/4 reading can share positions and durations. We therefore also report the exact meter and bar lengths.

## First predictions

Macro percentages average clips within each work and weight works equally. The pooled F1 is calculated from total counts instead. Every arm saw 9,294 reference events.

| Model | Development | Test | Pooled | Correct | Predicted | Meter and lengths | Full grid including key |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 5.87 | 5.02 | 7.92 | 657 | 7,307 | 4 / 82 | 0 / 82 |
| Clock | 32.35 | 22.19 | 27.43 | 2,479 | 8,780 | 28 / 82 | 6 / 82 |
| Linked | 36.29 | 24.05 | 29.67 | 2,692 | 8,852 | 28 / 82 | 6 / 82 |
| Accents | 34.08 | 25.47 | 31.48 | 2,856 | 8,852 | 29 / 82 | 6 / 82 |

| Work | Baseline | Clock | Linked | Accents |
| --- | ---: | ---: | ---: | ---: |
| Mozart K. 590 | 0.00 | 0.22 | 0.31 | 0.31 |
| Dvořák Op. 51 | 9.17 | 37.22 | 39.21 | 37.64 |
| Brahms Op. 51 No. 1 | 14.85 | 54.42 | 57.74 | 57.61 |
| Beethoven Op. 18 No. 1 | 1.69 | 23.06 | 25.58 | 25.62 |
| Beethoven Op. 135 | 1.59 | 3.22 | 3.64 | 17.38 |
| Beethoven Op. 18 No. 6 | 1.44 | 0.60 | 0.84 | 0.18 |
| Beethoven Op. 95 | 8.60 | 27.74 | 33.37 | 33.37 |
| Beethoven Op. 59 No. 1 | 2.81 | 31.08 | 31.68 | 31.68 |

Linked minus baseline was +19.03 percentage points. The 95% paired percentile interval was [+8.10, +29.53] points from 20,000 resamples of eight works using seed 6251. The lowest leave-one-work-out improvement was +15.62 points. Linked beat Clock by 1.85 points, with gains on all eight works. The secondary Accents arm finished 1.43 points ahead of Linked. The primary result stands. Three pairs repeated identical audio within works. Counting the first occurrence of each waveform once gives 23.99% versus 5.05%.

For Linked, ignoring staff identity gave 28.28%. Requiring pitch, player and within-bar attack time but ignoring duration gave 33.49%. Adding pitch spelling to the full task reduced F1 to 23.33%. The key agreed on 24 of 82 excerpts. The new decoder emitted no grace notes and missed all 100. The strongest clip, Brahms 2140-2, scored 95.45% while still using 4/4 in place of 2/2.

**Post-test diagnosis.** Mozart K. 590 is a coherent failure. The system got the meter and count right in nine of ten clips. Across all ten it heard the notes a semitone high, at an estimated tuning roughly 37 to 47 cents below the neighboring equal-tempered pitches. For Beethoven Op. 18 No. 6 the decoder often wrote twice the elapsed musical duration. Neither pitch shifts nor tempo changes receive retrospective credit.

## Reproduce

Use the [research environment](../getting-started.md) and a clean checkout with the published baseline commit in its history. Run from the repository root. Keep generated data private. For development runs execute the optional commands before opening test references.

```bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.fetch models
python -m scripts.quartet_data prepare
python -m scripts.quartet_data development
python -m scripts.quartet_data test
python -m scripts.quartet_edges
OMP_NUM_THREADS=5 python -m scripts.quartet_fit
python -m scripts.quartet_round freeze --dev
OMP_NUM_THREADS=1 python -m scripts.quartet_round predict --dev
python -m scripts.quartet_grade --dev
OMP_NUM_THREADS=5 python -m scripts.quartet_fit --refit
python -m scripts.quartet_round freeze
OMP_NUM_THREADS=1 python -m scripts.quartet_round predict
python -m scripts.quartet_round verify
python -m scripts.quartet_grade
OMP_NUM_THREADS=1 python -m scripts.quartet_score --panel
```

The [runner](../../scripts/quartet_round.py) freezes code, local model, acoustic features and inputs and refuses to replace a sealed run. The [grader](../../scripts/quartet_grade.py) verifies this state before releasing test references. On one RTX 3090, development and test feature extraction took 373 and 146 seconds with some development features cached from earlier work. Edge extraction took another 62 seconds. CPU refitting took 31 seconds. The 316 distinct prediction and validation runs took 31 seconds wall time on six CPU workers, with up to 610,028 KiB peak RSS per process. Downloads, grading and PDF engraving are separate.

All 316 concert MusicXML predictions passed the MusicXML 4.0 schema and a re-read against the note ledger. The [publisher](../../scripts/quartet_score.py) recreated the selected export byte for byte for every clip and generated 82 concert scores and 328 separate player parts. It checked the printed pitches and attack times against the engraver's MIDI and the full ledger against the independent playback MIDI. These are structural checks. The scores are automated drafts. Printed hairpins with unsound endpoints are omitted. For a different short WAV run `python -m scripts.quartet_score excerpt.wav --out outputs/my-quartet` after fitting the model locally. Use only a trusted local fit.

The sealed first run used `c6e4f3b`. These SHA-256 digests identify the run, including timings in the seals.

| Artifact | Digest |
| --- | --- |
| Fitted model | `b894678b6ca93fbdccf7bbdacf8a38df435f34a34df8b2e73dada7bb85ef4322` |
| Development predictions | `775f24b461551f201995ecc7303a798a237ca63295e830d036af47ec5c26ffcf` |
| Test predictions | `5e46e1c60678bcee3278edd18c1870819c15eb22d871d8127b2633d411340702` |
| Test results | `8cf52980940e5bf5102121413b66df67195172e9170500e486d9347471fdd73a` |

## Development follow-up on tuning ambiguity

After grading, a [review script](../../scripts/quartet_review.py) compares two interpretations of the same sounding frequencies when the global tuning estimate is at least 32 cents from the assigned pitches. It uses a broad concert-A prior and a penalty for accidentals in the key signature. It never uses the reference to generate an alternative. The decision rule was motivated by the observed K. 590 failure. It can prefer an incorrect easier key on a genuinely remote-key performance.

On the now-examined panel it suggested a shift on exactly the ten K. 590 clips. Holding timing and player identity fixed, lowering the written pitches one semitone raised their mean written F1 from 0.31% to 54.11%. It suggested no changes on the 39 earlier validation clips. These are development results. No first prediction was changed. Independently, 64 of 82 test excerpts had a close rival pulse path near double or half the primary scale. These warnings included 25 of the 29 factor-of-two errors and many false alarms. They are unsuitable for automatic correction.

After grading, run `python -m scripts.quartet_review` and `python -m scripts.quartet_review --dev`. See `outputs/clock/review/` for the alternative scores and both diagnostics.
