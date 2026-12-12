# Train on the same exercise twice

The training exercise asks whether a compact synthesized instrument teaches a classifier something that recorded examples miss. A small classifier trained on both sources, combined with the original listener, improved the average on a chamber development panel. The interval included zero. Using the new classifier alone cost more than 20 percentage points without a roster.

## What was paired

We generated 96 short [original exercises](../../experiments/portfolio/exercises.py) with two to six concurrent players from twelve instrument families. The 19,957 scheduled attacks include register changes, rests, tuning variation, mixed and related families, and incidental unisons. Each exercise has two performances with the same players, pitches, onsets, nominal holds and velocities. One warps and gates nearby notes from the 2,078 Iowa sustain observations. The other plays oscillators from the [fitted response of the same instruments](library.md). The two takes share the sampled level, filter, early reflection, decay, noise and soft clipping controls. Differences between a gated recorded release and a synthesized one can remain. No test recording enters these exercises.

The [frozen listener](../../scripts/portfolio_listen.py) supplied 17,463 unambiguous matches in the recorded-note mixtures and 16,810 in the synthesized mixtures. An attack needed a unique label at its pitch within 80 ms. Only the 15,893 attacks recovered in both versions enter training. These exercises do not measure the ability to separate simultaneous unisons.

Each [multinomial classifier](../../scripts/portfolio_fit.py) has 3,636 coefficients including intercepts, balanced class weights and the same inputs from the primary pass. These include the listener's learned representation, its class outputs and smooth pitch features. The mixed arm samples exactly one version of each matched attack using seed 42. The first 400-iteration fits exhausted the solver limit twice. A repeat with a limit of 2,400 converged with the same rounded development results.

## Direct classification

These are section-aware onset F1 percentages within 100 ms. The [development test](../../scripts/portfolio_assess.py) uses the ten designated URMP recordings and the same repaired pitch proposals throughout. Average the recordings of a work before averaging the nine works. No tracking, timing changes or duplicate additions are involved.

| Assignment | All twelve classes | Given instruments |
| --- | ---: | ---: |
| Native listener | 79.23 | 81.56 |
| Three observations of the listener | 79.05 | 81.30 |
| Recorded exercises | 55.23 | 64.75 |
| Synthesized exercises | 50.78 | 73.83 |
| Half recorded, half synthesized | 57.49 | 68.98 |
| Three observations and the mixed classifier | 80.58 | 83.19 |

The last row mixes log probabilities with weights 0.60 and 0.40, respectively. Against the native listener the paired 95% work bootstrap intervals were −2.56 to +5.24 percentage points without the roster and −1.61 to +4.69 with it. These are exploratory development results. No result here establishes commercial utility or generalization to new performers.

The [line reader](chamber.md) asks a different question. A weak note classifier can still suggest that a player exists across an entire movement. It uses a lower weight for this group decision. The independent challenge is whether that evidence changes a real written part.

## Reproduction

Follow the [chamber build](chamber.md#build-the-local-models) through fitting the portfolio classifiers. Use the resulting seal to run the diagnostic on the same ten development recordings.

```bash
python -m scripts.portfolio_assess "$PORTFOLIO_SEAL" --fit runs/portfolio/heads
```

The corrected build reproduced all 96 paired training files byte for byte after import sorting. Rendering the exercises on six CPU workers took 72 seconds including reading the scales. Listening to their two versions took 359 seconds on one RTX 3090. The output score and sample data remain local.

| Stage | SHA-256 of seal |
| --- | --- |
| Paired mixtures | `18d4f9995d01cd2c5e163f6bd178317aaf7490a166cbf9373abcde655651c6bf` |
| Observations | `48d96756500959b9bf3b1e5f634093ee19737eda08fcb606876e0e28b608dd3c` |
| Initial fits | `96d3358543bb0af4bb04ae470d89b62a72c02d445ca94d2a25d9003f7060bc90` |
| Converged fits | `1016f8ce88e934c04613aa1af51be56091229e2c9144a68447d9a6b99373c973` |
