# From one mixture to chamber parts

The [reader](../../symphony/chamber.py) accepts one recording and an optional unordered list of instruments. It fits local timbre profiles, searches simultaneous musical lines, estimates a clock, then assigns attacks and written durations separately. A [standalone command](../../scripts/chamber_transcribe.py) engraves the concert score, transposes individual parts and plays the score back with freshly synthesized voices.

## Transcribe a new performance

After building the models below, use a recording of your own. Choose a new output directory each time.

```bash
python -m scripts.chamber_transcribe recital.wav --out outputs/recital
python -m scripts.chamber_transcribe recital.wav --out outputs/recital-roster \
    --player violin --player violin --player viola --player cello
```

The first command estimates one to six players in a twelve-instrument vocabulary. The second supplies four members. Add `--expression` for suggested dynamics and hairpins, `--no-pdf` to skip LilyPond or `--no-playback` to skip the stereo render. Titles and composer names are optional display fields. The command accepts an audio file outside the repository. It checks a private copy and never copies a filename into the classifier.

- Inspect `report.json` for the inferred instrument alternatives, competing clocks, same-desk collisions and observations without a written note. A small ranking gap is a review flag, with no calibrated probability interpretation.
- Open `edition/conductor.pdf` and the player PDFs in `edition/parts/`. The corresponding MusicXML is editable. `edition/score.mid` uses written values. `edition/playback.mid` preserves attack evidence.
- Listen to `readback/mix.wav`. These are newly synthesized sounds using the estimated tempo map and loudness. The performer identities, room and expression are hypotheses.
- Recheck individual notes against `ledger.json` with `python -m scripts.symphony_publish audit outputs/recital/ledger.json outputs/recital/edition`. The top-level report pins both the ledger and the publication manifest.

## Build the local models

Use the [research environment](../getting-started.md) and review the [resource terms](../resources.md). The workstation trial used Linux, Python 3.12 and the GPU builds of PyTorch and torchaudio 2.9.1. We do not distribute weights, samples or generated exercises. The local build needs several GB of space. The following commands are for a fresh run. Retain the seal printed by each stage. The shell checksums below refer to files just produced locally. For an independent verification use separately retained digests.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.fetch models
python -m scripts.library_fit --workers 6
python -m scripts.chamber_prepare --device cuda
python -m scripts.beating_observe runs/beating/r3 --workers 5
BEAT_SEAL=$(sha256sum runs/beating/r3/seal.json | cut -d' ' -f1)
python -m scripts.portfolio_training --workers 6 --out runs/portfolio/paired
PAIRS=$(sha256sum runs/portfolio/paired/seal.json | cut -d' ' -f1)
python -m scripts.portfolio_listen runs/portfolio/paired "$PAIRS" --device cuda
EVIDENCE=$(sha256sum runs/portfolio/evidence/seal.json | cut -d' ' -f1)
python -m scripts.portfolio_fit "$EVIDENCE" --out runs/portfolio/heads
PORTFOLIO_SEAL=$(sha256sum runs/portfolio/heads/seal.json | cut -d' ' -f1)
python -m scripts.chamber_fit "$BEAT_SEAL" "$PORTFOLIO_SEAL"
```

The preparation command retrieves only the ten development mixtures and their reference material, outside the transfer set. CPU listening is available by changing both device flags to `cpu`. Numerical differences between environments can change model bytes. If your local fit differs, supply the independently recorded weight digest as `--digest` when transcribing. Use only a model built from known inputs. On a new machine the output hashes can differ. Keep the seal for your own run.

## Reading the decisions

1. Keep the primary listener's repaired pitches and seconds. Match one observation per pitch across the two speed-shifted passes. A small classifier can reject unsupported attacks. The [unison test](beating.md) has access to all proposals when measuring partials.
2. With no roster, estimate the number of simultaneous lines from their occupied time. Rank unordered instrument combinations using register, [simulated training](portfolio.md), the original detector and conventional instrumentation. Repeated violins and trumpets receive a smaller cost than other repeated instruments. The preference was selected on development and could fail on unusual ensembles.
3. [Search assignments](../../experiments/chamber/trajectory.py) with a 24-state beam. The last note of each player determines the available transitions. Crossings, pitch jumps, acoustic overlaps, gaps and changes of tone affect the path. Brief overlaps are possible. Identical players retain distinct desk numbers.
4. [Fit a profile](../../experiments/chamber/profile.py) using pitch-dependent deviations from the shared spectrum and mean learned embeddings. Subtract nearby events within 1.5 seconds of the query. A separate diagnostic uses only the opening 35% for calibration. A [second-chair model](../../experiments/chamber/doubling.py) tests a pitch in the gaps of the other lines and can add one player.
5. The [chamber clock](chamber-meter.md) considers pickup phase, rate, meter and pauses. The [placement pass](../../symphony/placement.py) preserves ordered repetitions, with a record of unresolved attacks. A repeated half-length contact in the same rhythmic pattern supports an explicit rest. One short release alone is insufficient to change the pattern.

## What happened on development music

There were ten mixtures of nine compositions. For each one, the fitted heads excluded all versions of that composition, including the inner fits used to train the second-player model. Hyperparameters and notation rules were chosen on these works. This is development evidence. The [reserved test](../../benchmarks/chamber-transfer.md) has its own [locked decisions](../../benchmarks/chamber-decision.md).

| Work-balanced F1 | Section at 100 ms | Exact nominal section onset | Also exact length |
| --- | ---: | ---: | ---: |
| Independent labels, common mask | 81.71% | 76.51% | 45.81% |
| Line tracking | 90.68% | 85.30% | 55.69% |
| Shared instrument profiles | 90.97% | 85.44% | 55.69% |
| Recording-specific profiles | 91.43% | 86.02% | 55.93% |
| Also permit unison additions | 91.86% | 86.43% | 56.23% |
| Estimate the roster from audio | 91.86% | 86.43% | 56.23% |

The estimated instrument multiset matched all ten development lists, compared with eight without the extra classifier. The profile gain over shared was +0.47 percentage points on section onset, 95% work interval −0.19 to +1.31. On nominal spans it was +0.24 points, interval −0.09 to +0.64. This is too little evidence to recommend an automatic change on the basis of calibration alone. Requiring [literal MIDI durations](chamber-reference.md) makes some spans impossible to represent on this grid. No rounding credit was awarded.

With the adapted assignments fixed, changing from the general clock to the chamber reader improved the exact nominal span result from 26.66% to 55.93%. With unison additions fixed, using the repeated contact rule instead of the earlier length estimate raised that result from 49.22% to 56.23%. The amount of evidence differs from one work to the next.

For the replay, retain the model seal from the local fit, then run the following.

```bash
python -m scripts.chamber_folds --model-seal "$MODEL_SEAL" --workers 6
python -m scripts.chamber_round --dev --out outputs/chamber/crossfit --workers 6
python -m scripts.chamber_grade outputs/chamber/crossfit "$DEV_SEAL" outputs/chamber/crossfit-grade --dev
```

The development runner first failed to create the parent prediction directory. The next attempt retained all files but overwrote the recording ID with a roster hypothesis in its report. After separating the two fields, all 650 event, ledger, XML, MIDI and audit-table files matched byte for byte. All 160 exports passed. The direct audio-only command reproduced the first development ledger using the corresponding omitted-work model. Keys below are SHA-256 digests.

| Record | Digest |
| --- | --- |
| Trained weights | `8893c9d1c163bdb14e02421f613f659e26188919cdaa2c7ec790ce1e43ac2151` |
| First committed fit seal | `942bdf599be5078e50914026c08974a0cc900e7affec9b7f34f87872c3439b40` |
| Independent fit with frozen inventory rules, identical weights | `dc68ca571c1dd81f3f0be901778a1b67bf921e920b357618f91e648492e17bfd` |
| Omitted-work models | `4a58f816b9f4078cdec97da6f6e6314a14457c6241aa674e2eacf7563f321b29` |
| Development predictions | `ec7a6c282758118c095e32253ebb9b1e69aab5c9b692543949dd7db0b2172c6b` |
| Development grades | `d23e66890c944fadd800781eed36e7ed8e9d7031c1799432c8277ce4bc3cb780` |
