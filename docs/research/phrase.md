# How much should the violinist vary a change of note?

The [first transition model](transitions.md) made each change smoother, but the predicted violin was unusually consistent. On nine Bach recordings we found that the middle half of the measured levels at a change of note spanned **5.98 dB**. Context, the earlier model, gave only **1.67 dB**. Drawing a gesture for each join brought that span to **5.73 dB**. Letting neighboring gestures influence each other gave **5.72 dB**.

This result supports varying the movement. We found little evidence that the short memory itself matters. A varied take also departs further from the specific take in the recording. Keep Context for a central prediction and use the other two players to explore alternative performances.

## What the player learned

The [instrument and oscillator](bow.md) and [score-conditioned median](transitions.md) are unchanged. For each of the eight training recordings we predicted its transition curves using the other seven recordings. The remaining variation includes depth of the change in level, brightness and the moment when one spectrum gives way to another. The [movement model](../../experiments/phrase/dynamics.py) clips unusually large residuals and retains 16 principal components explaining 99.0% of the variance of these smoothed, weighted curves.

There were 883 changes, of which 794 had an eligible predecessor. The independent player resamples a standardized vector of coefficients from the bank. The linked player applies a regularized linear prediction from the previous vector, adds a random innovation, and resets after a break. The innovation scale preserves the fitted covariance. The two players use the same random draws. Their first gesture after each break is identical. The largest singular value of the learned transition matrix was just 0.347. This is one-step dependence between adjacent gestures. The model has no explicit bow direction or knowledge of longer musical phrases.

The [renderer](../../experiments/phrase/performance.py) holds pitch, timing, note bodies, oscillator phases and underlying per-note motion fixed. It changes how the two sets of oscillators meet. The windows are disjoint, at most 90 ms on either side of the change. Every metric below comes from the synthesized signal after the gain limit, filtering and crossfade.

## Transfer to solo Bach

The [protocol](../../benchmarks/phrase.md) specified all nine solo violin tracks in [MusicNet v1](https://zenodo.org/records/5120004) by John Thickstun, Zaid Harchaoui and Sham M. Kakade ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The first 90 seconds of each movement supplied annotated pitches, attacks and releases at constant velocity. We saved all predictions before fetching any evaluation waveforms. The synthesis study had no access to the target loudness, bowing, room or recorded timbre. The labels themselves were aligned to music and may contain errors. This is a conditional rendering task. It does not evaluate recovery of the score.

At each eligible boundary we measured the relative RMS level every 5 ms, using 20 ms windows. The baseline interpolates between the outer flanks of the transition. The primary metric is the continuous ranked probability score (CRPS) in the central ±60 ms. It rewards a predictive distribution that is both well placed and appropriately varied. For one deterministic prediction it equals absolute error. We averaged across times, transitions, recordings within each work, then the three works equally. All nine recordings supplied eligible transitions.

| Work | Recordings | Joins | Context | Independent | Phrase |
| --- | ---: | ---: | ---: | ---: | ---: |
| BWV 1001 | 4 | 813 | 3.119 | 2.462 | 2.460 |
| BWV 1002 | 3 | 1,110 | 3.157 | 2.443 | 2.439 |
| BWV 1006 | 2 | 821 | 3.010 | 2.409 | 2.410 |
| **Work mean, dB** | **9** | **2,744** | **3.095** | **2.438** | **2.437** |

Both 12-take ensembles beat Context on each of the three works and every individual recording. The linked version improved CRPS by 21.3% over Context. The difference between the two ensembles was only 0.0013 dB.

| Secondary measure, dB | Context | Independent | Phrase |
| --- | ---: | ---: | ---: |
| Mean absolute error of one take | 3.095 | 3.985 | 3.988 |
| Interquartile span at the change | 1.671 | 5.734 | 5.718 |
| Absolute error in that span, averaged within work | 4.310 | 1.177 | 1.203 |
| CRPS of 2,445 consecutive level differences | 4.592 | 3.538 | 3.518 |

The recordings span 3.65 to 10.34 dB individually. A single bank can reproduce average variation while missing the specific interpretive character of each performance. Reverberation and alignment uncertainty contribute to these measurements. Perceived realism requires separate listening judgments.

## Night Ferry

The [audition](../../scripts/phrase_play.py) uses the first of the 12 draws, seed 421. The prior Context control and piano were reconstructed to within 0.0000005 peak sample error before scaling. We lowered the **common** master by 1.257 dB to avoid clipping. The original Context master remains intact. Independent and Phrase differ in whole-mix RMS from the comparison's Context by +0.156 and +0.170 dB. The [offline player](../../scripts/phrase_listen.py) switches presynchronized stems, solos the violin and offers blind two- or three-way comparisons. The short loops and measurements are independent of any listener's preference.

We passed just the stereo WAVs into both [duet readers](duet-cross.md). The source MIDI and original score were available to the grading step only. This is a development check on one known synthetic composition. All six readings recovered 24 bars of 6/8. Player-aware attack F1 uses the scheduled note times and 100 ms tolerance. Written F1 requires exact bar, position, duration, player and pitch. The spelling column additionally requires the correct piano hand and written pitch spelling.

| Detector | Take | Attack | Violin attack | Written | With hand and spelling |
| --- | --- | ---: | ---: | ---: | ---: |
| Native | Context | 95.71 | 100.00 | 86.79 | 86.11 |
| Native | Independent | 95.04 | 97.65 | 85.47 | 84.79 |
| Native | Phrase | 95.19 | 98.22 | 85.22 | 84.54 |
| Fusion | Context | 96.27 | 99.42 | 84.41 | 84.07 |
| Fusion | Independent | 96.27 | 99.42 | 87.12 | 86.44 |
| Fusion | Phrase | 96.10 | 99.42 | 85.91 | 85.23 |

## Reproduce

Complete the [transition study](transitions.md#reproduce) including the original Night Ferry comparison. For the optional six transcriptions, install the full research environment and fit the [release model](reattack.md). Keep generated audio, annotations, parameters, predictions and scores local.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.phrase_fit
python -m scripts.phrase_data
python -m scripts.phrase_predict
python -m scripts.phrase_grade
python -m scripts.phrase_play
python -m scripts.phrase_listen
python -m scripts.phrase_roundtrip
python -m scripts.phrase_listen --editions
```

The optional final command uses Poppler to embed the original engraved page and the six audio-only transcriptions with their individual grades. Blind playback hides that information. Open `outputs/phrase/night-ferry/listen.html` or use the 24-bit WAVs in the same folder. The editable round trips are under `outputs/phrase/roundtrip/<detector>/<take>`. To perform another [three-track MIDI](transitions.md#reproduce), use `python -m scripts.phrase_play --midi local/piece.mid --out outputs/another --seed 421 --strength 1`. Strength zero removes the variation. The built-in conducting map is disabled for external MIDI.

| Artifact | First SHA-256 |
| --- | --- |
| Movement bank | `4cd00e1d32907186565808a89b13c7c7c158e888d3bed5dc8933ffbcfabcd3bd` |
| Bach prediction seal | `cdae9d718ecc14dc4a3483b0a5e23dea03ee40288274fd09f17dff67a0dccf1a` |
| Bach report | `bc394881f7947d9e0b8e117bac6464ce68354232f462f3ef261599104aeeed45` |
| Phrase mix | `d5e85dde5db267743c08993c5ec481ae5afb39690572a9069ffb5916eaa12209` |
| Round-trip predictions | `0ea8dbc6b9e01c3e327445648165b1000243886f5af019fd3b2f92eb11f4dc52` |
| Round-trip grades | `1068c01365de089364b75ae604503297f826d4f0d93e59c9c33353ebf470877b` |
