# Fitting the players and room, then playing new music

**Balance transferred. The true concert hall remains unidentified.** On eight later passages in Movement II, the fitted room and players reduced spectral error in every passage compared with gain alone. Five rooms fitted to different recordings gave a lower mean combined error. Signed sample agreement remained close to chance on real recordings.

A **1.1 kB studio profile** fitted to *Calls*, a short passage with six desks, can play a different score with no training waveform at playback. We tried it on *Answers*, a waltz, and *Crossing Light*, a new 24-bar miniature that adds a horn. One independent replay of *Crossing Light* matched all 1,169,141 stereo frames of its saved prediction. That is a reproducibility check. The target comparison below asks the harder question of how close those samples came to the sound we wanted.

## Listen and reuse the fit

Extract `outputs/acoustics/package/files/CrossingLight.zip` and open `CrossingLight/listen/index.html`, or open `outputs/acoustics/listen/files/index.html` locally. Switch takes during the same phrase. Studio A compares the synthetic target with the estimate, level alone, a different hall and reassigned chair controls. The other comparisons change carrier phases or apply the concert profile to the original miniature. A single playback gain per group keeps differences in level audible. This is an open audition without listener preference data.

All performances on the [listening page](../../scripts/acoustics_listen.py) and in the [portable package](../../scripts/acoustics_pack.py) are synthesized. The package also includes the two studio profiles, score ledger, validated MusicXML and MIDI, replay configuration and file digests. The recording, acoustic caches and instrument bank stay separate. We extracted the package, checked all digests, tested the player at desktop and mobile widths and reproduced the saved PCM from its score and profile.

The [profile](../../experiments/acoustics/profile.py) stores a version, native room settings, common gain and color, and a short list of corrections keyed by chair. The color control splits the signal with a first-order low-pass at 1,350 Hz and its complement. A color value of +4 dB adds 2 dB to the high band and removes 2 dB from the low band. Unseen chairs receive only the common settings. The file has no sample arrays, note coordinates, oscillator phases, timing corrections or residuals.

```python
from pathlib import Path
from experiments.acoustics import Profile, dry, fit, perform
from symphony.performance import PerformanceConfig

cfg = PerformanceConfig(mode="performance", bank_path="runs/library/bank.npz", max_workers=1)
take = dry(score, cfg, start_s=0, end_s=12)
result = fit(take, Path("local/recording.wav"))
result.profile.save("outputs/acoustics/my-studio.json")

# A separate process needs only the new score, profile and synthesis settings.
playback = PerformanceConfig(mode="readback", bank_path=cfg.bank_path, max_workers=1)
stereo = perform(new_score, Profile.load("outputs/acoustics/my-studio.json"), playback)
```

[Dry synthesis and mixing](../../experiments/acoustics/stage.py) use the [ensemble renderer](section-play.md) and [Iowa instrument bank](library.md). A dry take contains mono signals for individual players. `DryTake.from_chairs(stems, sample_rate)` also accepts aligned mono arrays indexed by codes such as `S08D01`, treating each chair as one stage position. `mix(take, profile)` always uses the native hall with its limiter off. It returns unnormalized stereo float samples. For several disjoint passages, supply `fit_many` with pairs of dry takes and aligned PCM arrays or complete audio paths. A window includes up to 4.3 seconds of preceding dry synthesis for the hall. Only samples inside the window enter the loss.

## What changes during the search

The [search](../../experiments/acoustics/search.py) holds the score, instrument bank, performance controls, tuning and seed fixed. It changes European versus American seating, stereo width, early-reflection level, late reverberation level and a shared scale for three decay times. It also adjusts common gain and color and the relative gain and color of up to eight chairs with the most dry energy. When all chairs are fitted, subtracting their mean adjustments and adding them to the common settings resolves a redundant parameterization without changing the mix.

Each of five sweeps tries bounded steps in both directions. Step sizes shrink by a factor of 0.59 each sweep. Each choice must improve the loss including a small quadratic penalty on departures from the default controls. The trace records proposed values and costs, including rejected steps. In a fixed hall the chair shelf commutes with the spatializer's linear operations. A cached stereo basis per chair makes those trials cheap. The search checks its final cost against a fresh native player mix, and every graded prediction uses that mixer.

The [objective](../../experiments/acoustics/loss.py) uses these measurements on the original timeline. For arrays $x$ and $y$, define $D(x,y)=\lVert x-y\rVert^2/(\lVert x\rVert^2+\lVert y\rVert^2)$.

- **Signed error** applies $D$ to the actual left and right samples. Equal, unrelated and opposite waveforms typically score 0, about 1 and 2 respectively. The signed-only control uses conventional squared error divided by target energy alone.
- **Power error** applies $D$ to the fourth roots of STFT power at 8, 32 and 128 ms with 50% overlap, then averages the three resolutions. The grader also uses windows longer by a factor of √2 and reports a scale-invariant cosine distance.
- **Combined cost** weights signed error by 22%. The remaining 78% weights power error, a 60 ms amplitude-envelope error and a stereo balance and width error in proportions 76, 15 and 9. The envelope term applies $D$ to the per-channel norms in consecutive blocks. The stereo term averages squared sines of changes in the left/right and mid/side energy angles. Lower is better. Every held-out take is scored with the same weights and no alignment, level fitting or phase adjustment.

During fitting, the primary method sets the signed weight once using the default render's sample correlation with the training target. It uses 250 ms blocks with energy on both sides within 40 dB of their respective maxima. The weight is 0.01 plus 0.21 times the positive part of the lower quartile of these correlations. This rule followed a calibration-only pilot in which a fixed weight drove the color strongly positive on a phase-rotated example. We preserved that pilot and froze the rule before the held-out comparison. The fixed-weight and spectral controls use 0.22 and zero throughout fitting.

## Known perturbations

The [original scores](../../experiments/acoustics/music.py) use two violin desks, viola, cello, flute and clarinet. The chamber-orchestra preset gives 15 players. All scored conditions use the same immutable score for a given piece. Readback uses the velocities specified in these original scores and the score clock. Calls and Answers share no identical chair, pitch, voice, written start and stop tuple. Three of the 450 events in Crossing Light share such a tuple with Calls. Within each phase-matched test, target and estimate share the same dry synthesizer and random streams.

The [target generator](../../scripts/acoustics_material.py) varies chair gains and shelf colors as well as native stage controls. In the first two conditions the true settings lie in the model family. In the phase control, each dry player gets a different constant Fourier phase rotation, preserving the magnitudes, with a second draw on the transfer score. The independent rendering uses a different performance seed, 442.3 Hz tuning, new hall seed, altered high-frequency decay and changes in the synthesizer's harmonic tilt instead of our output shelf.

| Condition | True midband decay, s | Fitted, s | Mean absolute effective gain error, dB | Mean absolute color error, dB |
| --- | ---: | ---: | ---: | ---: |
| A, American seating | 2.56 | 2.55 | 0.44 | 0.88 |
| B, European seating | 1.03 | 1.16 | 0.39 | 0.82 |
| A, rotated phases | 2.56 | 2.55 | 0.74 | 1.97 |

The seating choice matched all three targets. Effective values include the common recorder adjustment. The primary signed weights were .158 and .199 in A and B, and .010 in both unmatched cases. On the independent rendering the fitted shelf and the synthesizer's intrinsic harmonic tilt have different meanings, so a direct parameter-error comparison would be misleading.

### Transfer to different scores

The level-only baseline matches the training RMS and freezes that gain. In the sham fit, the target rotates in time by 38.2% of the passage length. It keeps its Fourier magnitudes and overall level. The wrong-room control retains the fitted chairs and substitutes the opposite synthetic hall. The wrong-chair control substitutes the relative chair settings fitted in the opposite condition while retaining the hall and common controls.

| Held-out audio | Level | Fitted | Fixed weight | Spectral | Signed only | Wrong room | Wrong chairs | Sham |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Answers A | .09253 | .00178 | .00170 | .00167 | .00165 | .12598 | .08875 | .17782 |
| Answers B | .03691 | .00025 | .00026 | .00047 | .00022 | .06201 | .10599 | .24325 |
| Answers rotated | .19032 | .15530 | .21817 | .15818 | .35047 | .21268 | .18386 | .20392 |
| Answers independent | .29445 | .27950 | .27777 | .27950 | .58107 | .30651 | .30033 | .32219 |
| Crossing Light A | .08971 | .00137 | .00130 | .00119 | .00119 | .13261 | .10687 | .20577 |
| Crossing Light B | .04256 | .00020 | .00021 | .00036 | .00018 | .06209 | .13688 | .22715 |
| Crossing Light rotated | .25671 | .23538 | .21565 | .23836 | .34933 | .28772 | .24412 | .31381 |
| Crossing Light independent | .28693 | .28016 | .27896 | .28016 | .58255 | .30696 | .29187 | .33338 |

On Answers A, fitting room and recorder alone scored .03356 and fitting chair and recorder controls alone scored .07309. In contrast, the room-only fit on rotated Crossing Light scored .23416, slightly ahead of the full .23538. Without any calibration, the combined errors on Answers were .09174, .05360, .18987 and .29541 respectively. Separate metrics also tell different stories. On independent Crossing Light the power error fell from .10524 to .09167, but signed error rose from .99338 to .99720. On independent Answers the signed-only search reached a reference-normalized sample error of 1.009 by reducing the output level to 19.34 dB below the target. The guarded fit was 0.48 dB low.

### Stability of the dry sound

The [post-evaluation retest](../../scripts/acoustics_retest.py) fits each profile again on Answers. It preserves all primary predictions. The table compares these fits with the originals learned from Calls. For the last column, apply both to identical dry Crossing Light players before the hall, sum squared sample differences and divide by the first dry playback's energy.

| Condition | Mean gain change, dB | Mean color change, dB | Absolute decay change, s | Dry playback difference |
| --- | ---: | ---: | ---: | ---: |
| A | 0.61 | 1.02 | 0.00 | .00151 |
| B | 0.38 | 0.68 | 0.05 | .00077 |
| Rotated | 1.95 | 6.78 | 0.15 | .23516 |
| Independent | 1.47 | 3.72 | 0.18 | .01993 |

These fits agreed on seating. The unstable color settings on rotated phases show how a plausible mix can hide substantial uncertainty about the players.


In a [second phase experiment](../../scripts/acoustics_phase.py), six additional pairs of random rotations used the same two scores with independent phases at evaluation. The guarded fit had lower spectral error and lower effective gain error than the fixed-weight fit on all six draws. It won the combined comparison on four. The spectral-only fit had the lowest mean error. These are repeated randomizations of two pieces, so they measure sensitivity to carrier phases.

| Fit | Mean combined error | Mean power error | Mean gain error, dB | Mean color error, dB |
| --- | ---: | ---: | ---: | ---: |
| Fixed signed weight | .23969 | .07762 | 3.23 | 7.24 |
| Guarded | .22712 | .06050 | 1.27 | 2.84 |
| Spectral and energy terms | .22539 | .06012 | 1.09 | 2.37 |

## Later passages from real recordings

**Development on existing transcriptions.** The [input builder](../../scripts/acoustics_recording.py) uses the DuPage Movement II audio and the original [joint orchestral ledger](symphony.md). It also uses the four historical performances of each of BSED development excerpts 11 and 12 and the original single-view section classifier. Those excerpts are tuning-corrected versions of two passages from the same Beethoven symphony. We used no aligned annotations or reference scores. See [the earlier study](mahler.md) for recording provenance and license terms.

The concert fit receives four 12-second passages starting at 0, 72, 144 and 216 seconds. Test passages are 12 seconds each, starting every 48 seconds from 264 through 600 seconds. Each BSED performance supplies the first five seconds for calibration and the last five seconds for evaluation, ending at the last complete centisecond. Every evaluation interval also has an independent history for the room. Windows receive equal weight.

The held-out boundary applies to **studio fitting only**. All note candidates, velocity estimates and timestamps come from transcriptions that had access to the full recordings. The main render uses detected starts and releases for the selected notes. The readback control uses written times on the estimated score clock, with additional phrase timing disabled. Both retain the estimated pitches, instrumentation, dynamics and performance clock. This test measures waveform transfer given those choices. It cannot verify the written score.

| Combined error | DuPage II | BSED 11–12 |
| --- | ---: | ---: |
| Renderer defaults | .43133 | .39542 |
| Training level only | .38702 | .39206 |
| Common recorder level and color | .38667 | .39314 |
| Recorder and room | .37957 | .38414 |
| Recorder and chairs | .36760 | .38941 |
| Joint, guarded | .36087 | .37646 |
| Joint, fixed signed weight | .36149 | .37474 |
| Spectral and energy terms alone | .36086 | .37704 |
| Signed error alone | .57618 | .60003 |
| Shifted training target | .36299 | .37086 |
| Wrong room | .35816 | .38830 |
| Wrong chair controls | .38353 | .38149 |
| Permuted fitted chair controls | .40959 | .40840 |
| Foreign room and chairs | .38948 | .39656 |
| Readback, training level | .39213 | .39112 |
| Readback, joint fit | .36708 | .38045 |

A stricter [written-only follow-up](../../scripts/acoustics_written.py) refit both the joint and shifted-target conditions with detected attack and release times disabled and a uniform input velocity of 76. Replacing the unused attack times, velocities, confidence scores and sources with placeholders preserved all 42 dry stems exactly on the first fitting passage. In this more limited mode the combined errors were .44094 for level alone, .41206 for the shifted fit and .40074 for the aligned studio. The aligned fit won against both on all eight later passages. Its absolute error remained higher than in the main study. The score clock and the inferred notes and chairs still come from the recording.

The primary comparison improved the combined error over level alone on 8/8 concert windows and 5/8 Beethoven recordings. BSED 11 take 4 and 12 takes 2 and 3 regressed. For the wrong-room and wrong-chair comparisons, substitute the corresponding controls from BSED 11 take 1 into DuPage and use the cyclic next performance of the same excerpt on Beethoven. Keep the receiving recorder settings. The permutation moves each chair's gain and color together halfway around the sorted list of fitted chairs. For the foreign room and chairs row, use both sets of controls from each donor while retaining the receiving recorder settings. Average over takes 11-1 and 12-1 as donors for DuPage, and over the three other takes of the same excerpt on Beethoven.

| Measure | DuPage level | DuPage joint | BSED level | BSED joint |
| --- | ---: | ---: | ---: | ---: |
| Signed error | .99858 | .99442 | 1.00012 | .99314 |
| Target-normalized squared error | 2.92732 | 2.56306 | 1.95026 | 3.38446 |
| Power error | .23454 | .20335 | .25376 | .22478 |
| Power at alternate resolutions | .2466 | .2145 | .2662 | .2336 |
| Scale-invariant spectral distance | .21273 | .18668 | .23567 | .20545 |

Every real fit put the guarded signed weight at 1%. Average power error fell 13.3% on DuPage and 11.4% on Beethoven. The target-normalized sample error worsened on Beethoven, where the joint renders averaged 2.63 dB above the target. The DuPage fit was nearly tied with the spectral-only control. There is little evidence here for an additional benefit from coherent sample matching on these recordings. Both the score and the simulated pressure waveform remain approximations.

We also [repeated the timing control](../../scripts/acoustics_shifts.py) with target shifts of 17%, 61% and 83% in addition to the earlier 38.2%. On DuPage the four shifted fits averaged .36374 against .36087 aligned. On Beethoven they averaged .37455 against .37646 aligned. Their scale-invariant spectral distances were particularly close, .18670 vs .18668 on DuPage and .20531 vs .20545 on Beethoven. These controls suggest that much of the gain comes from matching broad level, color and decay. It would be premature to infer the stage layout or the individual musicians' sound from these improvements.

Two 61% shifts on BSED excerpt 12 tripped the cache check. Although the largest difference in sample amplitude was only 4.1 × 10⁻⁷, the fourth root of power magnified differences near silence. The combined cost differed by up to 9.3 × 10⁻⁶. We preserved the incomplete run and repeated the experiment with the same tolerance and a [native retry](../../experiments/acoustics/native.py) for those two fits. This slower path rerenders each candidate through the player mixer. No primary fit required a retry. Across the three resolutions, bins with rendered magnitudes at least 80 dB below the peak accounted for over 96% of the absolute changes to the spectral-error numerator in both cases. If the check fails on another recording, use `fit_reference([(take, target)])` from `experiments.acoustics.native`.

### How specific is the concert profile?

In the [passage and donor study](../../scripts/acoustics_stability.py) we repeated the fit separately on each of the four earlier concert windows. Their selected seating layouts split two to two, the recorder gains spanned −8.81 to −5.71 dB and the wet coefficients ranged from .32 to .71. Each single-window fit scored worse than the shared fit on the eight later windows, with combined errors from .36140 to .37427. Replacing the fitted hall with the renderer default scored .36994, dropping the late return scored .37934, and dropping the early reflections scored .36198. The eight donor halls scored from .35797 to .36305. A fitted return could also compensate for incorrect articulation, dynamics and missing notes. This comparison leaves those explanations open.


A [decay sweep](../../scripts/acoustics_decay.py) held the estimated gain, color, seating, width and effect levels fixed. It varied the midband decay and scaled the other two decay times in proportion. The two phase-matched minima recover the planted values on this grid. The real concert curve continues to fall beyond the original search range. The native hall truncates the impulse response at 4.2 seconds even when the decay parameter is longer. No optimum on this curve was substituted for a frozen estimate.

| Midband decay, seconds | 0.60 | 1.03 | 1.75 | 2.56 | 3.00 | 3.56 | 4.20 | 5.00 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Answers A | .03414 | .01607 | .00452 | .00178 | .00227 | .00393 | .00659 | .01049 |
| Answers B | .00122 | .00022 | .00101 | .00249 | .00330 | .00428 | .00533 | .00657 |
| Answers independent | .28700 | .28419 | .28143 | .27999 | .27963 | .27945 | .27951 | .27985 |
| DuPage II | .37388 | .37029 | .36629 | .36328 | .36208 | .36088 | .35982 | .35886 |

**Decision.** Keep these as conditional playback settings. The strongest evidence is for sound transfer under controlled synthesis. The real measurements support a useful level and spectrum adjustment, with little separation between several competing explanations. A decisive next test would use independently measured hall responses and recordings of the same players in different rooms, with a second score held out for blinded listening.

## Reproduction

Run from the root with the [bank](library.md), previously graded acoustic caches for BSED 11 and 12 and the first concert predictions in place. The bank SHA-256 is `0ca933de932a6b015d229fae4b06bf5dea806741aa330d1e5777aafbd9e14684`. Keep audio, ledgers, generated scores, fitted parameters and local packages outside Git. Each stage requires a fresh destination and prints a receipt digest. Record that digest separately before proceeding. The examples below read receipts immediately after creating them. Use the independently retained digests to verify an existing run.

For a new local recording with an already aligned score, the short route is to [calibrate](../../scripts/acoustics_profile.py) and [play](../../scripts/acoustics_play.py). Time windows are in seconds. Omit `--score` on playback to hear Crossing Light. For exact repetition of a performance keep the synthesis preset and seed fixed.

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.acoustics_profile local/recording.wav local/ledger.json --window 0 12 --preset chamber_orchestra
python -m scripts.acoustics_play outputs/acoustics/calibration/files/profile.json \
  --score local/new-ledger.json --dest outputs/acoustics/my-performance
```

The measured study uses separate processes for [material generation](../../scripts/acoustics_material.py), [fitting](../../scripts/acoustics_fit.py), [prediction](../../scripts/acoustics_predict.py) and [assessment](../../scripts/acoustics_grade.py). The concert and Beethoven runs use the same search and their own [fit](../../scripts/acoustics_real_fit.py), [render](../../scripts/acoustics_real_predict.py) and [grade](../../scripts/acoustics_real_grade.py) stages. A receipt includes the source files, checkout base, settings and input and output digests. Wall times and checkout identifiers affect the run hashes.

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
studio_receipt() {
  sha256sum "$1/seal.json" | cut -d' ' -f1
}
python -m scripts.acoustics_material
python -m scripts.acoustics_fit "$(studio_receipt runs/acoustics/material)" --workers 6
python -m scripts.acoustics_predict "$(studio_receipt runs/acoustics/fit)"
python -m scripts.acoustics_grade "$(studio_receipt runs/acoustics/predictions)"

python -m scripts.acoustics_recording --workers 2
python -m scripts.acoustics_real_fit "$(studio_receipt runs/acoustics/recording)" --workers 5
python -m scripts.acoustics_real_predict "$(studio_receipt runs/acoustics/recording-fit)"
python -m scripts.acoustics_real_grade "$(studio_receipt runs/acoustics/recording-predictions)"

python -m scripts.acoustics_play runs/acoustics/fit/files/A/joint.json
python -m scripts.acoustics_listen "$(studio_receipt runs/acoustics/predictions)" \
  "$(studio_receipt runs/acoustics/recording-fit)"
python -m scripts.acoustics_pack "$(studio_receipt outputs/acoustics/play)" \
  "$(studio_receipt outputs/acoustics/listen)"
python -m pytest -q tests/test_acoustics.py
```

The optional checks below are post-evaluation diagnostics. They preserve the first parameters and rankings.

```bash
synthetic=$(studio_receipt outputs/acoustics/synthetic)
recorded=$(studio_receipt outputs/acoustics/recording)
python -m scripts.acoustics_retest "$synthetic"
python -m scripts.acoustics_phase "$synthetic" --workers 1
python -m scripts.acoustics_stability "$recorded" --workers 4
python -m scripts.acoustics_shifts "$recorded" --workers 4
python -m scripts.acoustics_decay "$synthetic" "$recorded"
python -m scripts.acoustics_written "$recorded"
```

The primary synthetic run took 31 seconds to prepare, 334 seconds to fit 32 profiles, 104 seconds to render and 48 seconds to grade. For the nine recordings, the corresponding times were 60, 552, 138 and 9 seconds. Peak process RSS for the real fit was 746 MiB. All synthesis and fitting used CPUs. The commands reuse the original listening features and exclude their extraction cost. The retest, six phase pairs, donor comparison, four-shift sensitivity, decay sweep and written-only follow-up took approximately 4.5, 17.3, 2.5, 6.9, 4.1 and 6.9 minutes respectively. These were separate diagnostics after evaluation.

For an existing run, verify the recorded digest with `experiments.provenance.history.verify_history` against unchanged local sources or their original Git blobs. The local audit preserved 33 completed stage receipts, including the calibration-only pilot, and 1,217 output hashes. Its archived source copies also cover uncommitted pilot code. The aborted timing attempt has a separate, ungraded record. The verification record `runs/acoustics/receipts/all.json` has SHA-256 `40eb2a741f71794cd060423aff64e051159693934ac5b6f90981d839b600acc8`. The packaged playback has SHA-256 `5b2765e623c8b71677c8dd8e62b68d3a013f5dbcecdea8a7a65423738622ff93` for the ZIP and `036b568c842d8b972e391c268d16c0515a0d3628804f3a6c70bf6a62e9150d46` for the unnormalized Studio A estimate's float32 PCM before conversion to listening copies.

| Local receipt | SHA-256 |
| --- | --- |
| Synthetic material | `0759c21add5c3d3e384d388c6f31cc250f76e587db761fe7f459bff4cd508d26` |
| Synthetic profiles | `544bca83f4212b5094187df68fdbd09c8b669b7950a7540faf96c8c667813458` |
| Synthetic predictions | `097101899c1950537d8040e1236f8ada277dd701bdbd401aad159b4b16f44516` |
| Synthetic evaluation | `6eb8a6f988a55bbf458f0e125abff19b4940c1d5e0c92deacee2ed1c9d878775` |
| Recording inputs | `1966c05a52f27023ca3d38e1dca8e9f55810cf8b1dcf723899bbe34027036a3d` |
| Recording profiles | `64dc43e9a9dc30760cba1cc0bdb43a947c16b37e68f31ac8387fc27ada104295` |
| Recording predictions | `46e0b2272bb418ef35e7c702a414f95b507c964fc543b263ae5a1abd98a4f059` |
| Recording evaluation | `5569e4f52d11740319ca00ad6371803a89e45c15acfb98185e7362ce834554d0` |
