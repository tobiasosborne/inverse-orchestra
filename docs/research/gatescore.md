# Written values with the attacks fixed

**Keep the first reading and compare alternatives.** At fixed onsets the full model recovered 172 more exact URMP section spans. On Cambini it recovered 157 more named values, but the fixed rules beat it on each of the three works. Most of the gain came from connecting notes. The model also filled in real rests and created extra voices.

Two answers can disagree even at the same correct onset. In the nine Cambini movements the full reader got **3,404** MusicNet note values right and **1,396** literal MIDI spans right. Of the 24,246 recognized named values, only 7,340 equal the corresponding gate under the MusicNet decimal convention. A short playback gate can still describe a quarter note.

## Decision before transfer grading

Keep every score clock, bar, key, attack, desk, pitch, written onset and written event count fixed. Only select a duration, infer a detached articulation and reallocate overlapping voices as needed. [Write and audit](../../scripts/gatescore_predict.py) every edition as concert MusicXML and score MIDI. Compare exact rational spans after joining ties. Report the proportion of correct onsets with correct lengths separately from unconditional F1.

This is development on previously exposed material. We explored the URMP errors and selected features and rules on that collection. Withhold all arrangements of each composition together when fitting the numerical coefficients. Use the resulting models on the 34 original audio-only URMP ledgers. The main URMP comparison is elapsed pitch, section, onset and literal MIDI gate. Also inspect desk and nominal bar agreement. URMP supplies no independent printed note-value field.

For the nine earlier Cambini [pitch-only readings](chamber-live.md), keep the original clocks and apply the one common checkpoint fitted on all URMP works with a simulated notation prior. **Named value at the exact elapsed pitch onset** is the primary transfer comparison. Check raw MIDI timing and the original MusicNet decimal gate convention separately. For a simulation check, withhold 24 of the 57 [OpenScore quartet files](denomination.md) by credited composer and test the version without a waveform, with both assigned and collapsed staves.

Compare `full` with `original`, preserving all controls. The model combines 80% of a conditional logit fitted on URMP with 20% of the fit on disturbed performances of printed quartets. The controls include nearest acoustic contact, extending to the next attack, fixed rules, each fit in isolation, a single pass without repetition voting, a refit without the new waveform evidence and shuffled waveform profiles. The simulation has no audio and omits the last two controls. No reference alignment or clock correction enters an edition.

All 814 editions passed the ledger, MusicXML and MIDI checks before grading. The prediction base was `804b118f37886e6fe273b2e9c918129ffd8036d8` plus the study sources recorded by hash.

| First record | SHA-256 |
| --- | --- |
| Common checkpoint | `979134416dc433bf9b645400eac82b34d1b03d0cd6cee2caa245771eae6cb9ee` |
| Fitted models | `f15ef1fc0c97f1dc3dbe1113674714776ec75d83058295b48ddce26bc0bafc09` |
| URMP predictions | `48021dfa0e29bc5d7f8a05f8bb91163f1b2de7a54c1ce4d3c83830632377414c` |
| Cambini predictions | `52e74f23dafe4c27be5f853e670d733da800f4079a45b133069501e45707cff6` |
| Simulated quartet predictions | `8d65ebf0e43dc794fc2ab36919fa2caa3579e2abf86aa9c6a1c4965bafa4ccad` |

## How to try the reader

```python
from experiments.gatescore import load, rewrite

digest = "979134416dc433bf9b645400eac82b34d1b03d0cd6cee2caa245771eae6cb9ee"
model = load("runs/gatescore/fit/model.json", digest)
rules = rewrite(score)
without_wave = rewrite(score, model)
full = rewrite(score, model, audio_path=wav)
quartet_only = rewrite(score, {"contact": model["prior"]})
```

The [API](../../experiments/gatescore/) accepts an existing `symphony.score.Score`. Each call returns a new reading without changing the source. It can change voice numbers where revised spans overlap. The checkpoint is a 7,405-byte JSON file containing coefficients for the alternatives. Use the local fit digest on a new installation.

1. [Offer legal endings](../../experiments/gatescore/values.py). Include simple, dotted and triplet values, tied pulses, adjacent desk intervals, the original duration and barlines near the release. Never cross the end of the score or the next attack of the same pitch on that desk.
2. Estimate contact as the detector's sounding span divided by the time to the next desk entry. Compare similar spacings within twelve quarters on either side. Give more weight to patterns that also agree on the preceding and following intervals. Reduce the influence of the immediate successor in a staff with frequent chords.
3. [Measure the waveform](../../experiments/gatescore/acoustic.py) in twelve-second tiles. Follow eight harmonics of the proposed pitch, subtract local spectral shoulders, and weight the partials by the change at the attack. Probe that decay before and after each proposed release. Other instruments playing the same partials can bias this evidence.
4. [Fit a conditional logit](../../scripts/gatescore_fit.py) comparing only the alternatives for each individual note. Train on unique, correctly placed URMP pitch and section pairs with a positive unambiguous MIDI duration in the candidate set. This supplied 7,377 examples. The printed prior uses 14,856 simulated examples. Fit the contact-only and waveform versions separately.
5. [Select once, then vote once](../../experiments/gatescore/__init__.py). Protect an existing half-interval value when both the note and its peers sound short. With a waveform, check for quiet in the latter half of the interval. Favor finishing a long connected note at the next attack. Let nearby repetitions and parallel entries with similar contact lengths support the same first-pass value. Rebuild chords and overlaps and mark contacts below 48% of a written sixteenth or longer as detached. We did not grade the articulation marks.

The simulation uses the first 8–16 consecutive complete bars in one signature per file. Join sound-continuing ties. Give separate performers their staves, then issue another version of the same observations on one anonymous staff. Vary local tempo, attack timing, shortening of whole phrases, individual truncations, extended releases and missing notes. The clock comes from the simulation. The [generator](../../scripts/gatescore_quartets.py) reads only the previously opened local transcriptions. The first preparation assumed four staves and stopped at a split cello part. The corrected preparation kept that fifth staff. The final split has 33 scores from 22 composers for fitting and 24 scores from 16 other composers for the check.

## Results

All figures below use re-read, tie-joined MusicXML. The [grader](../../scripts/gatescore_grade.py) checks every pitch, chair and duration against the ledger. An exact span requires the correct pitch, onset, duration and any indicated section or desk. Compare multisets so each observation can score only once. **Given onset** means the percentage of already correct onsets whose duration also matches. **Given grid** further limits that denominator to correct onsets that could match a duration representable at 24 ticks per quarter. Unconditional F1 retains the entire reference.

| Panel and target | Correct onsets | Also on grid | Correct spans, original → full | Pooled F1 | Given onset | Given grid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| URMP elapsed section | 9,559 | 7,586 | 6,043 → 6,215 | 25.71 → 26.45 | 63.22 → 65.02 | 79.66 → 81.93 |
| URMP nominal section | 6,483 | 4,674 | 3,659 → 3,770 | 15.57 → 16.04 | 56.44 → 58.15 | 78.28 → 80.66 |
| URMP elapsed desk | 8,705 | 6,964 | 5,609 → 5,755 | 23.87 → 24.49 | 64.43 → 66.11 | 80.54 → 82.64 |
| Cambini named value | 6,692 | 6,654 | 3,247 → 3,404 | 13.44 → 14.09 | 48.52 → 50.87 | 48.80 → 51.16 |
| Cambini raw MIDI | 6,693 | 2,934 | 1,297 → 1,396 | 5.37 → 5.78 | 19.38 → 20.86 | 44.21 → 47.58 |
| Quartet simulation, assigned desks | 5,768 | 5,768 | 4,748 → 4,917 | 79.33 → 82.16 | 82.32 → 85.25 | 82.32 → 85.25 |
| Quartet simulation, pitch only | 5,531 | 5,531 | 3,358 → 3,847 | 56.11 → 64.28 | 60.71 → 69.55 | 60.71 → 69.55 |

**Timing conventions.** Elapsed time starts at MIDI tick zero. Nominal position additionally uses the MIDI-derived signature, absolute measure number and offset within the measure. An initial signature cannot independently corroborate a pickup. The [URMP audit](chamber-reference.md) explains why some gates are impossible on this grid. Among 23,815 MIDI notes only 19,139 have both representable elapsed onsets and durations. Every real reading had 23,187 written events.

For live pitch-only scores, compare the 23,503 emitted notes to three targets separately.

- **Named values** use MusicNet's `note_value` field at the [canonical decimal onset](../../scripts/live_grader.py). Of 24,820 annotations, 574 lack a recognized name and remain misses. We have no independently verified print edition for these results.
- **Literal MIDI** uses each source file's integer tick fractions without rounding. Of 24,832 events, 9,685 have both a representable onset and duration.
- **Decimal gates** use MusicNet's duration field `end_beat`. The historical convention allows 0.005 quarter for decimal serialization. Of 24,820 events, 9,687 have representable spans. The original and revised scores have the same respective numbers of hits as the raw MIDI comparison, with 6,692 matching onsets. Of the recognized names, 13,318 have decimal gates shorter than 90% of the named value.

### Stronger controls

F1 percentages average recordings within composition, then compositions equally. The simulation instead averages files within credited composer and then the 16 held-out composers equally. The two simulated columns have the same 6,126 source notes and 5,844 and 5,843 written predictions respectively. All simulation arms use the version without waveform measurements.

| Method | URMP elapsed section | URMP nominal section | Cambini named | Cambini MIDI | Quartet desk | Quartet pitch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First chamber reader | 26.98 | 22.44 | 11.35 | 4.71 | 77.50 | 53.47 |
| Nearest sounding length | 22.51 | 18.75 | 10.67 | 5.49 | 54.51 | 50.30 |
| Extend to next desk onset | 23.82 | 19.34 | 9.74 | 4.44 | 81.35 | 53.05 |
| Fixed rules | 27.27 | 22.76 | 12.48 | 5.32 | 78.38 | 61.97 |
| Printed quartet fit only | 27.15 | 22.64 | 12.60 | 5.67 | 81.48 | 74.78 |
| URMP fit only | 27.41 | 22.95 | 11.61 | 4.82 | 78.51 | 56.96 |
| No second vote | 27.34 | 22.84 | 11.83 | 5.03 | 79.92 | 61.07 |
| Refit without waveform | 27.33 | 22.87 | 12.05 | 5.05 | — | — |
| Shuffle decay profiles | 27.23 | 22.72 | 11.70 | 4.96 | — | — |
| **Full** | **27.42** | **22.91** | **11.94** | **5.03** | **80.47** | **60.65** |

The shuffle permutes profiles within quintiles of detected length in each recording, with seed 1284. On URMP, adding waveform measurements yielded 44 more elapsed section spans than the refit without them and 51 more than shuffled measurements. The URMP-only fit tied the blend at 6,215 hits. On Cambini, excluding the new waveform measurements recovered 33 more named values than using them.

The full reader improved elapsed URMP F1 on 12 of 26 works, tied on ten and lost on four. The mean paired gain was +0.44 percentage points with a 95% interval of −0.01 to +0.92. Nominal section F1 gained +0.48 points, interval +0.13 to +0.89. For the live named target the mean gain was +0.59 points, interval −0.49 to +2.21. The paired intervals use 20,000 resamples of whole works with seed 6251. The URMP folds overlap in training and only three live works contribute. These intervals are descriptive.

### Where notes changed

The [phrase audit](../../scripts/gatescore_phrases.py) keeps only unambiguous, already correct, representable onsets and values. Require exact desk identity on URMP. Group named live notes by pitch and onset, excluding ambiguous copies. A gap means the target ends before the next distinct reference entry in its part. A join means it ends at that entry. A bar crossing is a span continuing across a nominal barline. A dotted length has the duration of a dotted value, irrespective of how it was engraved. These categories overlap.

| Target | Eligible | Original | Rules | Quartet fit | Full |
| --- | ---: | ---: | ---: | ---: | ---: |
| URMP gap | 1,067 | 583 | 613 | 585 | 616 |
| URMP join | 5,865 | 5,012 | 5,032 | 5,069 | 5,127 |
| URMP bar crossing | 281 | 195 | 194 | 210 | 221 |
| URMP dotted length | 645 | 479 | 466 | 455 | 468 |
| URMP repeated pitch | 1,186 | 909 | 914 | 905 | 912 |
| Cambini gap | 2,538 | 766 | 838 | 619 | 629 |
| Cambini join | 3,540 | 2,231 | 2,464 | 2,698 | 2,495 |
| Cambini dotted length | 709 | 92 | 72 | 67 | 49 |
| Cambini repeated pitch | 1,518 | 595 | 624 | 574 | 547 |

On URMP the full reader changed 1,975 lengths. Notes in voices beyond the first rose from 132 to 384. On Cambini, 4,342 lengths changed and secondary-voice notes rose from 2,017 to 3,985. Some of the apparent gains require more complicated notation. The fixed rule and quartet-only control created 4,535 and 6,332 secondary-voice notes respectively on the pitch roll.

Movements 2075 and 2077 alone gained 114 and 85 named matches. Together they exceed the net gain of 157 across all nine movements. The first quintet improved by 2.21 percentage points, the second fell by 0.49 and the third improved by 0.05. The printed quartet fit had the highest named mean but lost on two of the three works. In a future trial compare the fixed rules and the quartet fit alongside the full method. Preserve separate checks for genuine rests and connected passages.

## Reproduce

Use the local sealed [URMP ledgers](chamber-transfer.md), including [omitted-work development ledgers](chamber.md), the [original live pitch rolls](chamber-live.md) and their audio and references. Use the existing local OpenScore quartet archive from the [denomination study](denomination.md). No downloads are made. Start with fresh destinations. Replace each shell digest with the seal printed by your run. Paths, source revisions and timings affect the seals.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_gatescore*.py
python -m scripts.gatescore_observe runs/gatescore/chamber
U=6a3600814b3424a9e17371d1467a7d1552c2d7a370035e28ff2c7a9aa6778a00
python -m scripts.gatescore_observe runs/gatescore/live --live
L=952a0679547a573a75be477348c167d98695f12c652a03ac8fd461afd73c0e84
python -m scripts.gatescore_quartets runs/gatescore/strings-final
Q=7092e43eb5a5610db31c643cb0373fbd3c9fc73f3ef11b1c17fc4357c4d53a6a
python -m scripts.gatescore_fit runs/gatescore/chamber "$U" runs/gatescore/strings-final "$Q" runs/gatescore/fit
F=f15ef1fc0c97f1dc3dbe1113674714776ec75d83058295b48ddce26bc0bafc09
python -m scripts.gatescore_predict chamber runs/gatescore/chamber "$U" runs/gatescore/fit "$F" outputs/gatescore/chamber
python -m scripts.gatescore_predict live runs/gatescore/live "$L" runs/gatescore/fit "$F" outputs/gatescore/live
python -m scripts.gatescore_predict quartet runs/gatescore/strings-final "$Q" runs/gatescore/fit "$F" outputs/gatescore/quartet
grade_lengths() {
    local dir="outputs/gatescore/$1"
    python -m scripts.gatescore_grade "$dir" "$2" "$dir-grade.json"
    python -m scripts.gatescore_phrases "$dir" "$2" "$dir-phrase.json"
}
grade_lengths chamber 48021dfa0e29bc5d7f8a05f8bb91163f1b2de7a54c1ce4d3c83830632377414c
grade_lengths live 52e74f23dafe4c27be5f853e670d733da800f4079a45b133069501e45707cff6
grade_lengths quartet 8d65ebf0e43dc794fc2ab36919fa2caa3579e2abf86aa9c6a1c4965bafa4ccad
```

On four CPU workers the two waveform caches took 4.18 and 2.85 s, simulations 4.41 s, fitting 19.53 s and the three export runs 20.46, 17.82 and 7.83 s. Peak recorded fit worker RSS was 303 MiB. No GPU was used. Agent cost was unavailable. A three-worker refit and export reproduced the common checkpoint and all 4,070 prediction files byte for byte. Direct API calls on all 43 real inputs reproduced the fixed-rule, quartet-only, contact and waveform ledgers.

The [first decision and predictions](https://github.com/tobiasosborne/inverse-orchestra/commit/3377750f21c7ea9c7d67ed78242a7c2cca99ec2f) were recorded before transfer grading. The three grade reports have SHA-256 digests `fffc9956ffd0ffa05a26fb2e6edd230b5bfb9563d8af6bf89514d361e2537c7b`, `e3665bf284cb200362c7f4dcaa1c6dee69d29faf72f54677d3efaeee70cbdf46` and `7b620673c3b72ade9129319ea25e12a1aa75f5c07916cad497e7f7db76e57359` respectively.
