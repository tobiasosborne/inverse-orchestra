# Which missing parts already have an attack?

**Start with section assignment for clarinet, bassoon, horn and trumpet. Try new attack detection for flute and rapidly repeated strings.** In 32 previously graded Beethoven performances the three-partner reader missed 5,344 section attacks. Of those misses, 3,214 (60.14%) could be covered by the existing pooled pitches and times under perfect selection. Another 542 (10.14%) compete for too few uses of those pitches within a section. The remaining 1,588 (29.72%) have no pooled attack at the right pitch within 100 ms.

The distinction matters for model design. Three-partner decisions cover 75 trumpet notes out of 384. The **295-hit active-row ceiling explicitly permits adding a trumpet label on a pitch already emitted by another section**, even if that earlier label is retained. For flute the corresponding counts are 253 and 261 out of 504. The same intervention has very different potential.

This is a **development diagnosis** of the [published corroboration study](corroboration.md), using its [first predictions](../../benchmarks/corroboration-first.json) on BSED 13–20 only. There are four takes of each of eight excerpts, some from the same symphony. The single-reader baseline gets one recording. The three-partner variant also receives the three other takes and the excerpt grouping. Those extra inputs remain a separate mode. None of the oracle choices is available at transcription time.

## Endpoint and checks

A hit requires the same section and sounding MIDI pitch within 100 ms of the reference attack. Each prediction and each reference can contribute at most one hit. Offsets, spelling, metrical coordinates and desk identity do not enter this score. The [published grader](../../orchestra/grade.py) gives equal weight to recordings within each excerpt and then to the eight excerpts. Counts and recalls in the decomposition pool all reference notes.

| Reader | Correct | Predicted | Reference | Precision | Recall | Pooled F1 | Mean excerpt F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single | 6,490 | 11,714 | 12,260 | 55.40% | 52.94% | 54.14% | 55.02% |
| Three partners | 6,916 | 12,364 | 12,260 | 55.94% | 56.41% | 56.17% | 57.08% |

The [replay](../../scripts/section_headroom_predict.py) checked all original forecast inputs and outputs against the published receipt. Two older Python files differed locally. [Historical verification](../../experiments/provenance/history.py) checked their exact source bytes at the recorded revision. It never substitutes different audio, weights, cached arrays or decisions. We loaded the five protected views per take, traced each pooled row to its contributing observations and replayed the fixed single and three-partner classifiers. **All 64 emitted event arrays agreed exactly**, including onset, release, section, source index and score. We sealed the score matrices, memberships, new peer proposals and controls before opening grading answers. The [new grader](../../scripts/section_headroom_grade.py) checked per-take and per-section hit counts, pooled totals and all eight F1 means against the archived grade.

## Where the misses enter

Consider a pooled attack as one possible time and pitch. The deployed selector can assign it to several sections, but at most once to any particular section. The [oracle](../../experiments/section_headroom/matching.py) uses the same unit of evidence. A candidate in the flute and oboe ranges may support one hit in each. It cannot cover two flute attacks just because both are nearby.

| Cumulative stage | Single hits | Single recall | Three hits | Three recall |
|---|---:|---:|---:|---:|
| Published decisions | 6,490 | 52.94% | 6,916 | 56.41% |
| Relabel with the same number of slots at each active row | 7,959 | 64.92% | 8,351 | 68.12% |
| Allow further sections at those active rows | 8,637 | 70.45% | 8,910 | 72.68% |
| Open all 14,153 pooled rows | 10,130 | 82.63% | 10,130 | 82.63% |
| Any nearby pitch, ignoring contention, **diagnostic only** | 10,672 | 87.05% | 10,672 | 87.05% |

| Incremental source of misses | Single | Share | Three | Share |
|---|---:|---:|---:|---:|
| Recoverable by relabeling existing slots | 1,469 | 25.46% | 1,435 | 26.85% |
| Additional labels needed on active rows | 678 | 11.75% | 559 | 10.46% |
| Additional pooled rows needed | 1,493 | 25.88% | 1,220 | 22.83% |
| Insufficient distinct rows within section | 542 | 9.39% | 542 | 10.14% |
| No pooled pitch in tolerance | 1,588 | 27.52% | 1,588 | 29.72% |
| **Total missed** | **5,770** | **100%** | **5,344** | **100%** |

These differences are nested, conditional capacities. They depend on the order in which the restrictions are relaxed. They do not identify a unique cause for each note. A plausible candidate might be a stray overtone or the wrong instrument at a coincident pitch. A perfect selector could still exploit it under this endpoint.

The fixed-slot calculation represents each reference as a unit of flow, passing through a unique candidate–section pair and then a candidate with capacity equal to the number of its original emitted labels. The optimizer may reroute previous matches. It cannot move notes to a different candidate, and extra slots may remain unmatched. A separate [integer maximum-flow implementation](../../experiments/section_headroom/audit.py) verified both totals. At fixed overall prediction counts these ceilings imply at most 66.40% and 67.83% pooled F1. The single and three-partner readers activate 8,172 and 8,216 distinct source rows respectively. Of these, 2,690 and 2,986 have several labels.

The fixed-slot and active-row oracles respect instrument ranges but can break the 67 ms repeat rule, even at fixed slot counts. The range-constrained and unrestricted pooled oracles tie at 10,130 hits. Neither includes suppression. If only one section could ever use a pooled row, the full-pool ceiling would fall to 8,394. The [spacing check](../../scripts/section_headroom_checks.py) also enforces 67 ms between selected same-pitch attacks in one section. For each section and pitch, sorted assignments suffice because crossing two valid pairs can be uncrossed at a fixed tolerance. A prefix dynamic program skips a source or matches it to a reference after a compatible prefix. This gives **10,117 hits, 82.52% recall**. At perfect precision this would be 90.42% pooled F1. Production scores are far below that optimistic limit.

### The precision side

For each emitted note we also checked which reference pitches were available in its tolerance window. The competition column subtracts actual one-to-one hits from the count that had at least one nearby reference in the right section.

| Unmatched predictions | Other section only | Right section but contended | No nearby reference pitch | Total |
|---|---:|---:|---:|---:|
| Single | 3,885 | 86 | 1,253 | 5,224 |
| Three partners | 4,306 | 87 | 1,055 | 5,448 |

Thus 79.04% of three-partner false positives occur near a true pitch in a different section. An extra wrong label at an otherwise correct doubling also counts here. Some nearby references already have a correct prediction, so these 4,306 events cannot all be redeemed by changing labels. The fixed-slot oracle gives a gain of 1,435 hits.

## Sections and simultaneous notes

In the table, *fixed* gives the attainable range of hits for that section among globally optimal three-partner relabelings at fixed slot counts. Maximize the group first for its upper limit and the complement first for its lower limit, then augment to the global maximum. These limits need not hold simultaneously across sections. *Active* allows extra distinct sections at any three-partner emitted row. *Pool* opens every pooled candidate. *Contended* and *absent* partition what the pool still misses. Each row is a count of reference events.

| Section | Reference | Single | Three | Fixed range | Active | Pool | Contended | Absent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flute | 504 | 250 | 253 | 248–261 | 261 | 309 | 27 | 168 |
| Oboe | 640 | 277 | 313 | 345–423 | 423 | 517 | 14 | 109 |
| Clarinet | 1108 | 467 | 511 | 717–879 | 879 | 1058 | 11 | 39 |
| Bassoon | 1092 | 388 | 430 | 638–788 | 788 | 935 | 65 | 92 |
| Horn | 784 | 226 | 237 | 379–530 | 530 | 660 | 61 | 63 |
| Trumpet | 384 | 53 | 75 | 228–295 | 295 | 317 | 52 | 15 |
| Trombone | 8 | 0 | 0 | 8 | 8 | 8 | 0 | 0 |
| Timpani | 184 | 65 | 77 | 137–162 | 162 | 166 | 5 | 13 |
| Violin | 3440 | 2408 | 2507 | 2357–2582 | 2582 | 2731 | 236 | 473 |
| Viola | 2184 | 934 | 1010 | 1228–1345 | 1345 | 1623 | 67 | 494 |
| Cello | 1164 | 799 | 867 | 863–973 | 973 | 1102 | 4 | 58 |
| Double bass | 768 | 623 | 636 | 630–664 | 664 | 704 | 0 | 64 |
| Winds | 3344 | 1382 | 1507 | 1981–2309 | 2351 | 2819 | 117 | 408 |
| Brass | 1176 | 279 | 312 | 645–802 | 833 | 985 | 113 | 78 |
| Strings | 7556 | 4764 | 5020 | 5159–5493 | 5564 | 6160 | 307 | 1089 |

A fixed range can start below the actual hit count when the optimizer trades that section against another. Strings, winds and brass are family totals, not additional observations. Timpani are separate. Eight trombone references are too few to assess that instrument.

- Winds can gain 844 hits on already active rows. The [family attribution](../../scripts/section_headroom_context.py) allows new labels on rows currently assigned only to strings. Opening those rows first or last among the available families yields exactly 624 additional wind hits either way. Bassoon accounts for 329 of its 358 active-row gains there, clarinet 236 of 368. An apparent string might be a mislabel or a genuine string with a missing partner.
- Brass can gain 521 hits on active rows, versus just 78 absent pitches. Opening mixed-family rows first or last contributes 247–250 of those gains, strings-only rows 176–179 and winds-only rows 94. Each comparison starts from the actual emissions and retains the one-use-per-section rule.
- The missing pitches are much more concentrated for flute and strings. One third of flute references have no pooled onset. For violin, 473 pitches are absent and 236 more are lost to competition. Viola has 494 absent pitches.

### Doubling

Classify a reference note by other labels at the same concert pitch within 1 ms. The rows count individual notes. *Within* means another occurrence in the same section and *across* means an occurrence in a different section. Where equally good one-to-one matches exist, the table gives the tight minimum and maximum contribution of that group to the global total. Do not sum the endpoints of different intervals.

| Other simultaneous labels | Reference | Single hits | Three hits | Three active | Pool | Any nearby pitch |
|---|---:|---:|---:|---:|---:|---:|
| None | 8,162 | 4,645–4,682 | 4,916–4,953 | 5,650–5,700 | 6,659–6,705 | 6,801 |
| Within only | 592 | 121 | 111 | 171 | 237–238 | 458 |
| Across only | 3,150 | 1,530–1,568 | 1,686–1,723 | 2,860–2,910 | 2,998–3,043 | 3,057 |
| Both | 356 | 156–157 | 165–167 | 178–180 | 189–190 | 356 |

Among the 1,157 wind references with any cross-section doubling, three partners match 496. Perfect labels on already active attacks could recover 1,033–1,037. For brass the corresponding counts are 191–192 of 689, with an active-row ceiling of 596. At 50 ms instead of 1 ms the across-only population is 3,148, with 1,691–1,716 actual three-partner hits and 3,012–3,045 possible in the pool. This changes only the definition of a doubling. Matching still uses 100 ms.

A second, stricter check counts identical reference onset, pitch and section tuples with more copies than there are nearby candidates. For groups with at least one nearby candidate, the excess gives a lower bound of **381 of the 542 contention losses**. The rest can involve competition between repetitions. Section labels merge desks and some instrument variants, so the duplicate demand need not correspond to separate audible attacks.

## Earlier candidates and later pruning

There are 64,115 raw observations across five acoustic views. The [pooler](../../experiments/sections/pool.py) fixes an onset pivot within each pitch, takes at most one observation per view within 55 ms and forms a weighted time. The following alternative upper bounds differ in the supply of candidate rows. Each row still has capacity one per section.

| Allowed observations or time choices | Possible hits | Recall |
|---|---:|---:|
| Mono repaired proposals only | 8,153 | 66.50% |
| All mono peaks | 9,604 | 78.34% |
| Repaired proposals across all views | 9,502 | 77.50% |
| Deployed pooled times | 10,130 | 82.63% |
| Pooled time or a selected member's time, same row capacity | 10,171 | 82.96% |
| All raw times across all views, optimistic | 10,730 | 87.52% |

The raw alternatives merge exact time-pitch duplicates but can count slightly different observations of a single physical attack separately. They do not form a nested sequence with pooling. Allowing a different member time per section while preserving the original row capacity adds just 41 hits. There are 1,499 references with no nearby pitch in **any** raw view. Only 89 of the 1,588 pooled absences have a nearby raw observation. Relaxing the global timing test itself changes the pooled oracle from 9,212 at 50 ms to 10,130 at 100 ms, 10,354 at 150 ms and 10,616 at 250 ms. More permissive timing can match other repetitions.

### How many plausible section scores survive?

For each pooled pitch, rank the feasible sections among the twelve learned scores before thresholding. Permit any subset of the first one, two, three or four, still with one-to-one matching. *Rank 1* may have fewer hits than the deployed reader, which can accept multiple sections. These are selection oracles, so none of the extra false alarms is charged here.

| Reading or section | Rank 1 | Rank 2 | Rank 3 | Rank 4 | Full pool |
|---|---:|---:|---:|---:|---:|
| Single, all | 6,017 | 8,019 | 8,840 | 9,428 | 10,130 |
| Three, all | 6,114 | 8,173 | 8,937 | 9,483 | 10,130 |
| Three, flute | 274 | 291 | 308 | 309 | 309 |
| Three, clarinet | 443 | 727 | 812 | 930 | 1,058 |
| Three, bassoon | 307 | 554 | 709 | 802 | 935 |
| Three, horn | 145 | 318 | 431 | 545 | 660 |
| Three, trumpet | 23 | 61 | 116 | 179 | 317 |

Trumpet loses 138 possible hits even when every feasible top-four section choice is available. That suggests testing the section ranking itself. At the published 0.25 threshold, three partners have 6,929 possible hits before the 67 ms suppressor. **The ceiling satisfying both the 0.25 score threshold and 67 ms suppression is 6,921.** The actual greedy rule gets 6,916. Single gives 6,499, 6,493 and 6,490 respectively. Removing suppression alone offers little.

As a diagnostic we replayed [the actual selector](../../experiments/sections/detect.py) at different cutoffs on the frozen three-partner scores. Additional classes keep their original decisions. Lowering the threshold sacrifices precision faster than it recovers useful notes.

| Cutoff | Pre-suppression ceiling | Actual hits | Predicted | Precision | Recall | Mean excerpt F1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.01 | 9,770 | 9,750 | 50,626 | 19.26 | 79.53 | 30.89 |
| 0.05 | 9,048 | 9,027 | 27,704 | 32.58 | 73.63 | 45.72 |
| 0.10 | 8,389 | 8,375 | 20,311 | 41.23 | 68.31 | 52.01 |
| 0.20 | 7,352 | 7,339 | 14,097 | 52.06 | 59.86 | 56.59 |
| 0.25 | 6,929 | 6,916 | 12,364 | 55.94 | 56.41 | 57.08 |
| 0.30 | 6,530 | 6,522 | 10,981 | 59.39 | 53.20 | 56.95 |
| 0.40 | 5,738 | 5,735 | 8,769 | 65.40 | 46.78 | 55.20 |

## Why the excerpt matters

Each row sums four renditions. *Prior hold* is a subset of absent attacks for which an earlier local candidate of the same pitch extends at least 30 ms past the reference onset. This is measured in the full pool, independent of the selected section. It can reflect a different instrument or a release error.

| Excerpt | Reference | Single hits | Three hits | Three active | Pool | Contended | Absent | Prior hold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 1,200 | 1,013 | 1,048 | 1,118 | 1,153 | 26 | 21 | 18 |
| 14 | 2,000 | 584 | 597 | 984 | 1,288 | 34 | 678 | 633 |
| 15 | 684 | 450 | 469 | 497 | 657 | 7 | 20 | 20 |
| 16 | 2,100 | 964 | 1,038 | 1,449 | 1,658 | 118 | 324 | 81 |
| 17 | 3,076 | 1,500 | 1,666 | 2,247 | 2,568 | 153 | 355 | 131 |
| 18 | 1,288 | 961 | 1,039 | 1,143 | 1,220 | 30 | 38 | 23 |
| 19 | 1,504 | 796 | 835 | 1,194 | 1,248 | 165 | 91 | 47 |
| 20 | 408 | 222 | 224 | 278 | 338 | 9 | 61 | 55 |

Excerpt 14 alone contributes 678 absences, including 605 string notes. Of these 678, 522 have a same-section, same-pitch reference attack more than 1 ms and at most 250 ms earlier. Across the panel 874 of the 2,390 such rapid repetitions are absent. So are 819 of 2,505 notes no longer than 125 ms. Among all 1,588 absences, 1,008 have a prior hold. These descriptions overlap. Testing for reattacks under held notes looks especially valuable on 14. In 16 and 17 the problem includes more pitches with no such earlier support.

## Can another recording supply a missing onset?

We [projected attacks](../../experiments/section_headroom/propose.py) from the **single-recording** predictions of the other three takes. Unlike the published adjustment, this experiment permits new pitch-time proposals. It still uses the original [audio-only correspondence](bridge.md), with 94 of 96 directed pairs globally accepted. Only a trusted segment with weight at least 0.20 can contribute. Neither labels nor a reference clock enter the decision.

1. Map each peer attack back to the target, applying the estimated integer transposition. Exclude a proposal whenever the local pool already has that pitch within 100 ms. Group nearby votes around the strongest attack within 85 ms, with one vote per recording. Take a strength-weighted mean time and repeat the exclusion check.
2. Sum the products of alignment trust and the peer's section scores. Keep the highest-scoring feasible trained section. Add 0.15 to its ranking score per further agreeing recording. Thus each new pitch and time emits just one label. Retain all original three-partner decisions.
3. Independently measure local support at the target. A 120 ms Hann spectrum every 10 ms compares eight partials below 5.4 kHz with their flanks. Reward level and increase after the projected onset and subtract a penalty for a competing adjacent semitone or lower octave. The combined ranking is the logarithm of peer support plus a 0.05 floor inside the logarithm, plus three times this local score.
4. Compare the same budget with the peer score alone, the acoustic score alone, target evidence sampled 5 s later, and a circular 5 s displacement of all mapped peer onsets before screening. The last control uses the displaced times for the local test as well. The primary budget rounds 3% of the three-partner event count separately for each take, capped by both available candidate sets.

Each hit change comes from rematching the entire augmented reading one to one. The column *Absent subset* separately matches the additions against the 1,588 references with no nearby pooled pitch, giving the maximum matches there. It is not an attribution of individual new hits to particular labels.

| Ranker, 3% budget | Added | Net section hits | Absent subset | Mean section F1 | Mean pitch F1 |
|---|---:|---:|---:|---:|---:|
| Unchanged three partners | 0 | 0 | 0 | 57.078 | 68.48 |
| Peer support | 373 | 97 | 94 | 56.774 | 68.13 |
| Target acoustics | 373 | 39 | 37 | 56.418 | 67.82 |
| **Combined** | 373 | 71 | 66 | 56.631 | 68.02 |
| Wrong local time | 373 | 81 | 78 | 56.717 | 68.12 |
| Displaced proposals | 373 | 4 | 4 | 56.225 | 67.56 |

The combined rule beats displaced proposals by 0.406 F1 points, but loses 0.143 to peer ranking alone and **0.447 to making no edits**. It improves over no edits on two of eight excerpts. The respective paired 95% intervals are +0.165 to +0.679, −0.275 to −0.028 and −0.805 to −0.082. These are descriptive percentiles of 20,000 draws over excerpts with seed 1843. Related excerpts and repeated development choices limit statistical interpretation.

The combined rule gained 29, 116 and 198 hits at the additional 1%, 5% and 10% budgets, giving mean F1 of 56.974%, 56.356% and 55.452%. Adding all 2,633 real projections yields 344 net hits and 52.548% mean F1. Even if allowed any section once per new proposal, the enlarged pool admits at most 10,609 of 12,260 hits, 479 more than the original. The actual acoustic test supplies no dependable ranking advantage here. We would prioritize local reattack evidence and better section decisions before promoting these new onsets.

## Reproduction and receipts

The [capacity tests](../../tests/test_section_headroom.py) include 150 randomized comparisons to a separate network-flow solver, 60 exhaustive suppression examples, tie bounds, candidate reuse and the projection controls. [Two small end-to-end cases](../../tests/test_section_headroom_context.py) check competing families and repeated labels under a sustain. The full audit requires the private BSED panel, the original models, views, alignment paths and the two archived [corroboration runs](corroboration.md). It requires no new downloads or training.

Run from the root with fresh section-headroom destinations. The first command that uses recordings is the prediction stage. Save its printed digest independently before grading. The shell reads it back below to route a fresh run between stages.

```sh
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -m pytest -q tests/test_section_headroom*.py
ruff check experiments/section_headroom scripts/section_headroom*.py tests/test_section_headroom*.py
ruff format --check experiments/section_headroom scripts/section_headroom*.py tests/test_section_headroom*.py

python -m scripts.section_headroom_predict
table=$(sha256sum runs/section-headroom/first/seal.json | cut -d' ' -f1)
python -m scripts.section_headroom_grade --seal "$table"
study=$(sha256sum outputs/section-headroom/study/seal.json | cut -d' ' -f1)
python -m scripts.section_headroom_checks --seal "$table" --grade "$study"
python -m scripts.section_headroom_context --seal "$table"
```

The main reports under `outputs/section-headroom/{study,limits,context}/report.json` contain the full section, excerpt and control counts. The replay and three audits took about 12, 6, 5 and 7 seconds respectively on CPU. An input preflight initially compared absolute and relative path names. The first incomplete grader also stopped on a variable-order error before producing its report. The corrections left the successful prediction tables intact. A formatting-only rerun of the secondary capacity check produced an identical report.

| Stage | SHA-256 of seal.json |
|---|---|
| Original corroboration forecast | `3848056e98d4f6fdffc91b3851f13296174445110c75c89c8868ec1c53bfb769` |
| Original corroboration grade | `5776e04852809a1316afd29c9eb454e75a980301f1d1c3ab90f2a5ad334ace49` |
| Candidate tables and additions | `1897dc9bff11e2e08d290a7e064d6a682fd6f8e5a207385609b978e74645943d` |
| Main grade | `3d0dc1999d3c85a179e9ba550c93788909a8709639c3d2a8d749b1de44bd6c1c` |
| Spacing, precision and fixed-slot ranges | `b08968c62485f53c3f4448cf5ef7a38e4e127b218f1f8a6ad4e02dea475f094f` |
| Family attribution and onset context | `ea999161ed172e33ab6f70c63c7b319972607d887dc3eeb6cff40988c86bdc01` |

**Manifest limitation.** The two secondary audit manifests do not directly list `experiments/section_headroom/propose.py`, which defines the proposal constants imported by the shared audit module. Both the candidate run and the main grade pin that source. Check those upstream receipts too. Its SHA-256 in this comparison is `48197fb014f68c3be3a382a5183ed51cbacbaab667638e4a1728f032c694ad45`.
