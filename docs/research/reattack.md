# When does a note end?

A second pass improves player-aware attack-and-release F1 from **42.02% to 48.95%**, keeping every original pitch, player and attack time. Each of the eight performances improves for each player when its three mixes are averaged. A separate experiment adding violin attacks recovers more repetitions but also cuts through sustained notes. We keep it optional.

This is **development on an already published panel**. We use [KRAISLER v1.0](https://doi.org/10.5281/zenodo.21082251) by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae Won and Juhan Nam ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The [original experiment](duet.md) describes the performers, source separation and first predictions. All methods here start from those sealed Fusion events. The [same split](../../benchmarks/duet.md) keeps each performance and all its mixes together. Eight training IDs supply labels and isolated tracks, four development IDs inform model choice, and the historical eight-ID test panel measures the frozen changes. No refit on development. The same two musicians appear throughout.

## Predicting ends

We cross-fit Fusion's two player classifiers and timing regressors in four folds. Each fold excludes two training performances in all three mixes. The upstream separator stays fixed and has seen all eight training IDs. We match the resulting attacks to the training annotations one-to-one. For each match we offer the original release, the next attack after a 42 ms chord window, and a grid of lengths from 30 ms to six seconds. A boosted classifier learns which ends fall within the release tolerance. We average nearby candidates around its highest-scoring end, weighting by the fourth power of the predicted probability. We cap repeated keys at the next same-player attack.

The timing model uses attack gaps, chord size and the original duration. The full model also looks for changes in activity, onset and offset probabilities, and harmonic levels in the **estimated** source. The primary method uses the full model for piano and averages timing and full probabilities for violin. This choice raised development release F1 from 51.79% to 61.52%. Piano key-up improved from 48.33% to 59.28% and violin from 56.93% to 64.91%.

The table reports macro F1 percentages on the historical eight-ID panel. A correct release requires a one-to-one match on player, MIDI pitch and onset within 100 ms, plus an end within 50 ms or 20% of true duration, whichever is larger. Piano is scored against Disklavier key-up, which can differ from the audible decay under pedal. Violin is scored against the annotated end. The three mixes are averaged within each performance, then the performances receive equal weight.

| Method | Player attack | Both boundaries | Piano key-up | Violin end |
| --- | ---: | ---: | ---: | ---: |
| Original Fusion | 91.522 | 42.016 | 34.245 | 62.915 |
| Next violin attack within six seconds | 91.522 | 44.065 | 34.245 | 70.736 |
| Timing model | 91.522 | 47.373 | 39.778 | 69.455 |
| Full model for both players | 91.522 | 49.018 | 41.658 | 70.476 |
| **Primary** | **91.522** | **48.947** | **41.658** | **70.313** |
| Primary plus new attacks, mixture specialist only | 91.475 | 48.908 | 41.658 | 69.499 |
| Primary plus new attacks, both specialists | 91.554 | 48.964 | 41.658 | 69.870 |

The primary gain was +6.93 percentage points with a paired 95% bootstrap interval of [+5.53, +8.58], resampling whole performances 20,000 times with seed 6251. The piano gain was +7.41 [+4.45, +10.77] and violin +7.40 [+4.63, +9.99]. The gain over timing alone was +1.57 [−0.38, +3.23]. The simple next-attack rule did slightly better on violin here. Most evidence for the value of the acoustic end model comes from piano.

| Excerpt or mix | Original | Primary | Original piano | Primary piano | Original violin | Primary violin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 04 | 44.58 | 50.59 | 32.26 | 39.53 | 56.70 | 61.47 |
| 05 | 49.57 | 54.04 | 44.11 | 46.92 | 74.98 | 87.55 |
| 09 | 43.92 | 49.61 | 38.92 | 44.06 | 69.23 | 77.72 |
| 10 | 38.68 | 43.73 | 23.43 | 25.32 | 59.56 | 68.92 |
| 14 | 34.46 | 43.24 | 26.66 | 35.10 | 57.96 | 67.78 |
| 15 | 31.41 | 37.10 | 21.96 | 26.72 | 80.68 | 91.24 |
| 19 | 47.02 | 58.52 | 47.29 | 63.26 | 46.42 | 49.31 |
| 20 | 46.49 | 54.74 | 39.32 | 52.35 | 57.79 | 58.52 |
| Dry | 44.08 | 50.60 | 36.69 | 43.79 | 63.76 | 71.06 |
| Studio | 42.57 | 49.86 | 35.15 | 43.23 | 62.83 | 70.10 |
| Hall | 39.40 | 46.38 | 30.90 | 37.95 | 62.16 | 69.78 |

## Can we hear another bow attack?

We search every 20 ms inside predicted violin notes and near piano or weak violin attacks. Two classifiers learn to recognize attacks from the first eight partials, neighboring pitches and estimated pitch drift. One trains on the mixture and one on the isolated violin. Both hear **only the mixture** during inference. A second classifier combines their cross-fitted predictions with estimated source evidence and the notes already sounding. We smooth over five frames, discount occupied pitches and close attacks, then admit peaks above the development threshold of 0.25. Existing violin attacks exclude the same pitch within 90 ms. New peaks exclude one another within 100 ms. The mixture-only control removes the isolated-track classifier and retrains the second classifier. Both variants still use the fixed separator.

A repeat pair is two successive occurrences of the same violin pitch with attacks at least 40 ms apart and the second attack no later than 200 ms after the first end. Other pitches may intervene, including ornaments. Both attacks must be recovered. A false split is an unmatched violin attack more than 100 ms inside a same-pitch reference note and over 50 ms before its end. These are performance labels. They cannot establish a written tie.

| System | Violin attack F1 | 50 ms player F1 | Unisons / 348 | Repeat pairs / 726 | False splits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original or primary | 89.026 | 88.791 | 177 | 512 | 164 |
| Mixture specialist only | 88.792 | 88.681 | 179 | 527 | 199 |
| Both specialists | 89.058 | 88.764 | 179 | 528 | 192 |

On development the two specialists added 95 notes for 57 additional matches. Violin attack F1 rose 1.05 points, mostly on one fast passage. On the historical panel they added 127 notes for 60 more matches. The player-aware onset gain was only +0.032 points [−0.085, +0.151], with four wins and four losses. The comparison against the mixture specialist alone was +0.079 [+0.033, +0.127]. All counts include the same performances mixed three ways. Accepting more attacks can lift repeat recall while hurting sustained notes and precise timing. The primary release-only result preserves the original attack list. Written duration and engraving need separate evaluation.

## Reproduction

Start from the local caches, training material and frozen predictions in the [duet reproduction](duet.md#reproduce). The fit and prediction commands preserve prior runs. No true stem, score, performer ID or room label is passed to the inference API.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=""
python -m scripts.reattack_fit
python -m scripts.reattack_round dev
python -m scripts.reattack_grade dev
python -m scripts.reattack_round test
python -m scripts.reattack_grade test
```

The [inference module](../../experiments/reattack/__init__.py) takes the original Fusion array and estimated source maps and levels. For the optional attack search pass the mono 16 kHz mixture and `recover=True`. The output is an array of start seconds, end seconds, MIDI pitch and player (0 piano, 1 violin). Each local `outputs/reattack/<role>/<audio-sha256>.npz` carries the original `fusion`, primary `events`, secondary `reattack` and controls. The independent grader checks the upstream and downstream seals before reading labels. All 36 predictions completed.

| Artifact | SHA-256 |
| --- | --- |
| Model | `512c11d435ee36ded26662c335de337fb563a50fd5e7fb3f69cb569068afb98f` |
| Development prediction seal | `309b702be689781c98fe9a72c0439a5949e2517486348de3e956eb0fed69901b` |
| Historical test prediction seal | `b6684cc70961956cd449eca6c29dfc7ff275d7a54f091160637d9439e710b043` |
| Historical test results | `46624a1a659a362b5bcc0655a374ace4a6b5d3b8e5543d90e7607b65dd537ecf` |

## Do these changes transfer to Beethoven?

This follow-up used the same fitted boundary models on the 22 openings in the [MusicNet transfer study](external-duet.md) after those recordings were graded. It is development evidence. No annotations, score alignments or catalogue identifiers entered the models. The [runner](../../scripts/duet_transfer.py) reconstructed all 22 Fusion event lists from stored waveform evidence, checked them against their first predictions, then ran the same seven arms. The release target here is the score-aligned offset. It can differ considerably from a physical piano key release.

| Method | Player attack | Both boundaries | Violin attack |
| --- | ---: | ---: | ---: |
| Native grouping | 71.13 | 41.04 | 57.31 |
| Original Fusion | 69.34 | 20.29 | 57.98 |
| Next violin attack | 69.34 | 20.21 | 57.98 |
| Timing model | 69.34 | 24.57 | 57.98 |
| Full model | 69.34 | 27.62 | 57.98 |
| Primary | 69.34 | 27.32 | 57.98 |
| New attacks, mixture only | 69.05 | 27.10 | 57.30 |
| New attacks, both specialists | 69.02 | 27.12 | 57.16 |

The primary release change gained 7.04 percentage points over Fusion (seven sonatas improved, one tied, paired 95% work bootstrap interval +3.73 to +11.36). Native grouping still led by 13.72 points. Additional attacks reduced player-aware attack F1 on every sonata. An extra attack should require stronger corroboration before changing a score.

With the [external study](external-duet.md) complete, run `python -m scripts.duet_transfer`. The two MusicNet recordings with apparent pitch discrepancies remain in this table. The runner preserves the original study and stores separate results under `outputs/external-duet/boundaries`.
