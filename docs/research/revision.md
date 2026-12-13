# Can an acoustic residual correct the written notes?

**Keep the chamber reader as the baseline.** On ten development recordings, a small synthesizer found five real omissions among seven proposed insertions. Its twelve edits in total gained four pitch matches within 100 ms but lost two exact written spans. Adding supervised calibration improved pitch F1 over the original reader by 0.243 percentage points in the edited half. At the same edit count, a calibrated detector without synthesis tied its pitch F1 on every work. Signed samples gave no consistent advantage over Fourier magnitudes.

There is evidence for one specific use of synthesis. When assessing an extra note, rendering its neighbors raised average precision from 49.55% to 62.79% across 117 natural opportunities. The difference from using the original detector and voice continuity alone was much less clear. This makes the residual useful for inspecting proposals. We have no evidence here to justify replacing the default score or assigning instruments by waveform fit.

## What was independent

- The [paired exercises](portfolio.md) have known events. We used those events to construct challenges, including the nominal neighbors and plausible alternatives, and to fit an opening sound. This measures discrimination with the right alternatives available.
- The real panel was exactly the ten previously exposed URMP development recordings in [chamber data](../../scripts/chamber_data.py), nine compositions with both arrangements of one work kept together. We started with each roster-assisted, work-excluded `unisons` [chamber estimate](chamber.md). The reader had access to the whole recording, including the later music. Its clock and the allowed instrument inventory were retained. No reference score, annotated attacks or title entered an edit decision.
- For each recording, the **new** player fit used the first 35% only. The first 50% was off limits for edit starts. Gain, phase and small tuning offsets were searched using the later audio being scored. This is inference on heard audio. Its reduction in synthesis loss is in-sample, and only the player template is transferred across the gap.
- [Prediction](../../scripts/revision_round.py) and [grading](../../scripts/revision_grade.py) were separate. We sealed the first natural decisions, variants and exports before reading evaluation answers. Everything following that grade, including calibration and workload studies, is exploratory development. New predictions for those comparisons were also sealed before scoring. The folds protect fitted coefficients from the held-out work. They cannot undo development choices informed by this panel.
- Original ledgers stayed intact. The [writer](../../symphony/chamber.py) reproduced each original from its attacks and selected chamber clock. The same writer placed every alternative against that clock. A substitution preserved timing and velocity in seconds. Quantization, chords and neighboring durations can still change. Export failures were to score as empty. There were none across 460 distinct new MusicXML and MIDI pairs.

### How to read the scores

The [grader](../../scripts/chamber_metrics.py) matches attacks one to one with exact concert pitch and either 50 or 100 ms onset tolerance. Section also requires the instrument family. Late scores restrict both sides to events starting in the second half. Written results use the **whole exported MusicXML**, matching pitch, section, nominal MIDI bar number, signature and rational offset exactly. A span also needs the exact rational duration, with ambiguous reference releases excluded. This does not certify spelling, individual desks, or the correctness of inferred MIDI bar boundaries. The grader separately reports elapsed-position and corroborated-bar scores. Only 686 of 5,713 reference spans had corroborated bars.

F1 percentages below average recordings within each work, then the nine works equally, unless explicitly pooled. Intervals are descriptive paired 95% percentiles from 20,000 draws of whole works with replacement, seed 6251. The many related comparisons and small number of works preclude a confirmatory reading.

## A small recording-specific player

At 16 kHz mono, [fit_players](../../experiments/revision/tone.py) measures partials on opening notes lasting at least 125 ms with confidence at least 0.55. It masks frequencies near simultaneous harmonics, searches ±42 cents and shrinks each chair's median tuning toward the ensemble. Two updates estimate normalized amplitudes for 14 harmonics at 12 register anchors, interpolated by pitch. A prior proportional to harmonic number raised to −1.10 supplies missing information. This compact fit absorbs player, room, microphone and assignment errors together. It cannot identify them individually.

Each note uses a fixed harmonic phase pattern, a rounded attack up to 32 ms and a 55 ms release tail. Two opposing coordinate sweeps fit the surrounding notes. Each note gets nine gains from 0.075 to 1.52 times local RMS, tuning offsets of −18, 0 or +18 cents, and a single phase from projection of the signed residual onto a pair of quadrature waves. No onset search, sampled waveform, source residual, or per-bin correction enters a playback.

For a proposed edit, take the affected notes out, fit the original and the rival on the same background, and restore the scene. The original can keep its existing rendering if better. The [search loss](../../experiments/revision/loss.py) uses the signed sum of the realized oscillators and phase-averaged power for the frequency term.

```text
time       = sum_t (audio[t] - synthesized[t])²
power_j    = sum_i gain_i² (|STFT_j(cos_i)|² + |STFT_j(sin_i)|²) / 2
frequency  = mean_j sum_bins (|STFT_j(audio)| - sqrt(power_j))²
loss       = 0.08 time + 0.92 frequency
benefit    = (loss_original - loss_trial) / target_energy_in_edit_interval
```

The two energy-scaled Hann transforms use 512 and 2,048 samples with half-window hops. The sparse update keeps bins above one millionth of each patch's peak power. The quadrature average is the expected power for independent uniform note phases. It ignores interference between notes. We [rebuild and measure](../../experiments/revision/replay.py) the actual mixed-waveform spectrum separately.

Each note costs an extra 0.005 times interval energy. [Selection](../../experiments/revision/editor.py) takes the largest improving penalized edits with a 200 ms gap, so neither the tail nor a Fourier window reaches the next edit. A second discrete sweep on an overlapping support would require rescoring. Additions need benefit ≥0.048, squared positive residual projection normalized by atom and target energy ≥0.006, view support, little overlap and evidence against an overtone alias. Drops require very weak original support, low confidence and poor corroboration or a conflict. Pitch changes need ≥0.048 and weak original fit. Section changes need ≥0.025 plus agreement and continuity checks.

### What this waveform test can tell us

The signed term has just 8% weight. All partials of one note share a single phase adjustment. We fit the background on the same interval that we score and allow the original to keep the better of two renderings. A short note can appear to explain noise after a gain and tuning search. These choices favor the original and make a negative result specific to this synthesizer and search. A comparison with separate partial phases, equal fitting opportunities, and independent blocks for fitting and judging is still open.

Matched budgets constrain only the number of changes of each kind. The matched rankers omit vetoes that the main policy uses, and similar rankings can select identical notes at these small budgets. Agreement of headline scores cannot establish that the models have learned the same evidence. The [pretrained pitch detector](https://huggingface.co/kobimusic/dettato/blob/a0d1e354d282c4ed458b83b287065587979b053e/README.md) includes URMP solos in its training mixtures. These local work splits cannot exclude prior exposure by that detector.

## Planted challenges

The [paired study](../../scripts/revision_paired.py) uses 96 original exercises with 19,957 scheduled attacks per condition. One rendering warps recorded Iowa sustains. The other plays oscillators fitted to those instruments, with the same nominal music and shared recording effects. Both are constructed mixtures. A seeded permutation (39047) put 32 paired IDs in calibration and 64 in evaluation. We removed nonoverlapping later notes, skipping simultaneous same-pitch doublings. Each comparison challenged the genuine restoration against one range-feasible ±1 semitone, ±12 semitones, or different instrument section where available. We shuffled options before scoring.

Percent choosing the correct note, with 1,242 semitone, 1,219 octave and 1,060 section choices in each held-out condition, follows below. All conditions used the same proposals.

| Loss or control | Recorded semitone | Octave | Section | Oscillator semitone | Octave | Section |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 98.87 | 92.45 | 67.55 | 99.36 | 93.11 | 73.11 |
| Fourier only | 99.03 | 92.70 | 69.25 | 99.19 | 93.19 | 73.58 |
| Signed only | 93.56 | 78.42 | 57.26 | 92.43 | 78.84 | 59.43 |
| Fixed phase | 98.63 | 92.53 | 68.02 | 99.36 | 93.60 | 73.30 |
| No rendered neighbors | 95.73 | 89.01 | 64.72 | 96.14 | 89.75 | 70.47 |
| Generic amplitudes | 98.39 | 83.02 | 50.57 | 98.79 | 85.89 | 54.34 |
| Rotated chair profiles | 98.47 | 85.64 | 44.62 | 98.95 | 86.63 | 42.92 |
| Rotated later audio | 51.05 | 60.62 | 53.11 | 50.08 | 60.54 | 53.02 |

The timing sham circularly shifts the signal from 200 ms before the midpoint to the end by 38.2% of that segment’s length. It preserves room, player and register statistics. An octave choice can remain partly predictable. Generic amplitudes retain tuning, while rotating chairs exchanges both timbre and tuning. The fixed-phase and polarity checks probe sensitivity to absolute phase. Only the Fourier term integrates over independent random phases.

**Winning a forced choice is easier than detecting an omission.** On the calibration pairs, a joint benefit threshold of 0.048 maximized true-positive rate minus false-positive rate against pooled neighboring pitches. With the true note absent, 74.41% of 1,266 genuine restorations passed on the recorded-sustain side. So did 24.56% of semitone and 36.34% of octave substitutes. We then [put the genuine note back](../../scripts/revision_decoys.py) and challenged these already complete chords with the same decoys.

| Test at 0.048 | Missing note recovered | Extra semitone admitted | Extra octave admitted |
|---|---:|---:|---:|
| Recorded sustains | 74.41% | 0.48% | 3.04% |
| Also require positive projection ≥0.006 | 63.59% | 0.48% | 2.63% |
| Instead require signed error reduction | 32.15% | 0.40% | 1.48% |
| Oscillators | 76.22% | 0.24% | 2.13% |
| Also require positive projection ≥0.006 | 62.88% | 0.24% | 1.80% |
| Instead require signed error reduction | 35.23% | 0.16% | 0.90% |

In a corresponding test on the real development estimates we used the annotations **after sealing** to keep only proposed positives with a matching pitch and section within 100 ms and exclude real alternatives. The joint fit accepted 290/409 genuine restorations and won 398/399 semitone, 362/376 octave and 213/306 section comparisons. With rotated chairs that last count fell to 119/306. This selected population omits undetected notes and gives little information about the prevalence of naturally helpful edits.

## Natural revisions of the original score

The [proposal code](../../experiments/revision/candidates.py) uses the cached mixture and two shifted listening passes, including peaks discarded during repair. It checks for a vacant line, continuity and harmonic aliases. Assignment alternatives are votes from the existing independent, lines, shared, trajectory, portfolio and opening estimates, using only distinct proposed changes. Unison copies with the same source are protected.

For diagnosis we asked how a **single** proposal would change the pooled attack match count. Several proposals can compete for one slot.

| Proposed operation | Candidates | Potentially useful | Selected | Outcome among selected |
|---|---:|---:|---:|---|
| Insert | 117 | 45 add a pitch hit | 7 | Five pitch and section hits |
| Remove | 256 | 73 preserve pitch hits | 4 | Three safe, one true hit lost |
| Change pitch | 1,504 | 12 add a pitch hit | 0 | All stayed unchanged |
| Change instrument | 92 | 36 add a section hit | 1 | One true section hit lost |
| Exchange instruments | 6 | 0 add section hits | 0 | All stayed unchanged |

The first sealed policy changed six recordings. All other rows are controls for those decisions. The [matched controls](../../experiments/revision/matching.py) use the same numbers of each edit type per recording with the same temporal separation, changing how proposals are ranked.

| First experiment | Late pitch 100 | Late section 100 | Written onset | Written span |
|---|---:|---:|---:|---:|
| Original | 93.896 | 91.759 | 86.431 | 56.234 |
| Joint, 12 changes | 93.952 | 91.788 | 86.418 | 56.191 |
| Also require both losses to fall, 6 changes | 93.943 | 91.778 | 86.432 | 56.236 |
| Relaxed thresholds without vetoes, 85 changes | 93.964 | 91.721 | 86.261 | 56.109 |
| Matched detector and line prior | 93.988 | 91.794 | 86.471 | 56.259 |
| Matched Fourier only | 93.929 | 91.765 | 86.418 | 56.191 |
| Matched signed only | 93.929 | 91.746 | 86.406 | 56.191 |
| Matched rotated players | 93.929 | 91.765 | 86.418 | 56.191 |
| Matched shifted audio | 93.849 | 91.714 | 86.423 | 56.234 |

Pooled whole-recording counts changed from 5,236 to 5,240 correct pitch attacks and 5,059 to 5,062 correct section attacks, from 5,471 to 5,474 estimates against 5,684 reference attacks. Pooled pitch F1 rose from 93.877% to 93.924% and section F1 from 90.704% to 90.733%. The count of exact written section onsets stayed at 4,700 and spans fell from 2,777 to 2,775. With the relaxed rule, eight of nine pitch switches lost a match.

The [ranking audit](../../scripts/revision_summary.py) compares all 117 insertions independently of the final budget. Average precision for a pitch hit was 62.79% joint, 63.12% Fourier, 51.12% signed, 63.75% fixed phase, 62.56% rotated players, 41.82% shifted timing, 49.55% without neighbors and 59.04% for the original hand-weighted prior. The difference between joint and no neighbors was +13.25 points (interval +2.04 to +21.77). The difference from the prior was +3.75 (−10.17 to +20.10).

### Did the waveform itself improve?

Full reconstructions from the saved controls reduced signed squared error by 7.118, the phase-averaged frequency loss by 12.945 and the realized magnitude loss by 12.907, summed over recordings. The blended loss reduction of 12.479 compares with target sample energy 250.176 over the changed intervals. One deletion increased unpenalized loss on its recording by 0.00155, offset by the per-note charge. Another recording had a net increase in signed error. These energy differences measure reconstruction, with no conversion to pitch accuracy.

The local [listening review generator](../../scripts/revision_review.py) packages all twelve edits in `outputs/revision/listen/NoteReview.zip`. Extract it and open `NoteReview/index.html`. Each synthesized pair has common gain and fades. Neighboring edits can also fall in a snippet. Example 04 moves a viola pitch to violin and reduces both losses, yet loses a correct section match. Examples 08 and 09 restore trombone pitches despite higher signed error. Example 12 restores a tuba note and lowers both losses. The verification script regenerated all twelve full-length diagnostic WAVs from six changed recordings exactly, using the saved controls without loading the input waveform for replay. Only later notes and their immediate context sound in these renders.

## Can calibration recover more notes?

After the first grade, we tested a separate [raw proposal model](../../experiments/revision/detection.py). Fitting a new classifier on other works' cross-fitted chamber decisions would risk an indirect path from a target's annotations through those other predictions. We therefore computed features, context renderings and opening player fits from the raw repaired detector list, anonymous roster and a deterministic voice trajectory. **No supervised chamber acceptance or assignment output entered this feature table.** The old ledger was used only when applying each omitted-work model. The first experiment above is unchanged.

This expanded the opportunities to 2,751 native and 235 supplemental candidates in the later passages, including fainter peaks. For each of nine folds [training](../../scripts/revision_train.py) used the other eight works only. Labels maximize one-to-one pitch matches within 100 ms, favoring native candidates over nearby extras. We standardized on training rows and used ridge logistic regression with penalty 16. The detector has 54 features including view confidence, timbre and voice motion. The joint model adds nine measurements of the candidate, its projection and its margins against semitone and octave alternatives. We trained separate coefficients for each acoustic control.

The [application rule](../../experiments/revision/calibration.py) adds unused candidates at probability ≥0.75 and drops unique existing attacks below 0.25. Doublings stay fixed. New attacks take their chair from the raw trajectory or the supplemental line choice. Their attack confidence field is 1.0, with actual probabilities saved separately. This second study tests the predictive value of residuals as features. It imposes no general requirement that every accepted edit decrease the acoustic loss.

| Work-excluded study | Add / drop | Late pitch 100 | Late section 100 | Written onset | Written span |
|---|---:|---:|---:|---:|---:|
| Original | 0 / 0 | 93.896 | 91.759 | 86.431 | 56.234 |
| Joint | 38 / 10 | 94.139 | 91.998 | 86.564 | 56.315 |
| Detector at same threshold | 27 / 9 | 93.977 | 91.879 | 86.553 | 56.350 |
| Matched detector | 38 / 10 | 94.139 | 91.978 | 86.558 | 56.242 |
| Matched Fourier | 38 / 10 | 94.139 | 91.998 | 86.564 | 56.315 |
| Matched signed | 38 / 10 | 94.060 | 91.928 | 86.543 | 56.300 |
| Matched rotated players | 38 / 10 | 94.120 | 91.968 | 86.548 | 56.267 |
| Matched shifted audio | 38 / 10 | 94.139 | 91.978 | 86.558 | 56.242 |
| Joint with extra benefit veto | 13 / 5 | 94.051 | 91.919 | 86.481 | 56.279 |

Relative to the original, the joint model gained +0.243 points in late pitch (−0.059 to +0.491) and +0.239 in late section (+0.019 to +0.436). Both improved on six works, declined on two and tied on one. At 50 ms, pitch rose from 89.775% to 90.013% and section from 87.761% to 87.994%. Correct written spans rose from 2,777 to 2,795 with an F1 gain of +0.081 points (−0.165 to +0.382). Only three works gained written span F1. The matched detector tied late pitch on all nine works and had the same pooled number of section hits. Its written span count was 2,790. Among supplemental candidates, 78 of 235 were positive. Adding synthesis improved their average precision from 52.97% to 56.01% while worsening log loss from 0.619 to 0.633.

A [post-grade sensitivity check](../../scripts/revision_curve.py) used the same frozen rankings and five independent budgets. It rounded fractions of eligible insertions and deletions separately per recording. Differences below are joint minus detector in percentage points. At 152 edits the joint ranking beats the detector, but both score below the original for late pitch. These rows are diagnostics, with no new operating point selected.

| Fractions added / removed | Edits | Joint late pitch | Δ late pitch | Δ late section | Δ written onset | Δ written span |
|---|---:|---:|---:|---:|---:|---:|
| 5% / 0.25% | 19 | 93.907 | +0.005 | +0.028 | +0.025 | +0.086 |
| 10% / 0.5% | 40 | 93.952 | +0.043 | +0.024 | −0.010 | −0.049 |
| 20% / 1% | 80 | 93.935 | +0.074 | +0.074 | +0.175 | +0.260 |
| 35% / 2% | 152 | 93.857 | +0.181 | +0.267 | +0.089 | +0.160 |
| 50% / 4% | 246 | 93.347 | −0.023 | +0.081 | +0.015 | −0.152 |

## Other reasons to revise a note

Two additional development tests used the same raw trajectory and work exclusions.

- **Repeated pitch.** We [challenged 6,546 potential boundaries](../../experiments/revision/reattack.py) inside sustained notes. Alternatives used up to six common harmonic carriers with either a smooth envelope or a rapid reset, equal numbers of quadrature coefficients and five possible tunings. Each fit used alternating 8 ms blocks of a 160 ms window and predicted the remaining blocks. We reversed the roles and scored the assembled predictions by signed error and 256/1,024-sample magnitude error. This withholds samples from the local coefficient fit only. The context subtraction and boundary detector already heard the whole window. A probability of at least 0.5 and positive total normalized error reduction produced 12 splits for four additional pitch hits. Late pitch, section and written span F1 fell to 93.801%, 91.635% and 56.186%. At 32 splits per panel the detector recovered 18 pitch hits and the joint fit 13.
- **Instrument of an existing pitch.** We [compared all chairs](../../experiments/revision/voices.py), fitting a conditional logistic model that sums the probability over desks of the correct section. The conditional evaluation kept native rows with exactly one matching section for that pitch within 100 ms. The detector got 2,400 of 2,499 correct, the joint model 2,394. On actual unfiltered score decisions, requiring probability ≥0.80, a largely free chair and better acoustic fit moved eight notes. Correct section attacks declined from 5,059 to 5,055, and late section F1 fell to 91.663%.

A plausible next experiment is to widen the *independent source of proposals* for soft notes, retaining the existing detector and a no-neighbor control. Require gains on new compositions both at a fixed edit budget and at an independently chosen cutoff. Count complete written spans as well as attacks. Section reassignment and phase-sensitive vetoes would be poor defaults given the errors here.

## Using the two readers

The direct reader takes a chamber `Score`, finite 16 kHz mono samples and optional observation tables. For full proposal coverage, use the same view tables, source indices and alternative attack tuples as [the input adapter](../../scripts/revision_data.py). The following example accepts a recording path, its SHA-256, its original score and clock, and zero or more alternative tuples of `Attack` objects. It assumes the existing chamber observations are cached.

```python
from pathlib import Path

import soundfile as sf
import soxr

from experiments.chamber.listening import PASSES, Listening
from experiments.revision import revise
from experiments.revision.calibration import Model


def inspect(wav, key, score, clock, alternatives=()):
    listener = Listening()
    d = listener.read(wav, key)
    views = [listener.views.load(v, key) for v in PASSES]
    x, rate = sf.read(wav, dtype="float32", always_2d=True)
    y = soxr.resample(x.mean(1), rate, 16000, quality="HQ")
    evidence = {"observed": d["observed"], "views": views, "alternatives": alternatives}
    result = revise(score, y, evidence, clock=clock)
    before, after = result.audition()
    return result, before, after, y, d, views


def calibrated(model_path, score, clock, y, d, views, roster):
    model = Model.load(Path(model_path))
    return model.apply(score, y, d, views, roster, clock=clock)
```

`result.original` is unchanged. The new `result.score`, `result.selected` indices, `result.proposals`, `result.study.trials` and `result.players.as_dict()` permit inspection. Both readers target chamber ledgers with a nonempty attack list and a chamber-compatible clock. For the second, the roster is an unordered list of section integers including repeats. Supply the original score and corresponding raw detector arrays. The function returns an updated score, add/drop row indices and probabilities. The 2,623-byte `runs/revision/refit/all/joint.npz` uses **all** ten development recordings and has no evaluation of its own. The results above always used omitted-work files under `runs/revision/folds/models/`. The [API check](../../scripts/revision_check.py) reproduced all ten scores and decisions for both variants with their proper folds.

## Reproduction and receipts

The [asset-free tests](../../tests/test_revision.py) include exact local-versus-global objective agreement, prefix isolation, polarity reversal, synthetic substitutions, replay from controls, omitted-work splits and matched budgets.

```sh
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_revision.py
ruff check experiments/revision scripts/revision_*.py tests/test_revision.py
ruff format --check experiments/revision scripts/revision_*.py tests/test_revision.py
```

The full run requires local `runs/portfolio/paired`, the existing ten development recordings, grading annotations, `runs/chamber/dev.json`, listening caches and original cross-fitted chamber estimates. No downloads or accelerators were used. Run in a checkout with fresh revision output directories. Each stage refuses to reuse a directory. Retain the printed prediction digests independently before grading. The shell helper below reads the local seals to pass the new digests between stages. Timings and resource records enter some outputs, so fresh receipts can differ.

```sh
revision_receipt() {
    sha256sum "$1/seal.json" | cut -d' ' -f1
}

python -m scripts.revision_paired --workers 5
python -m scripts.revision_decoys
python -m scripts.revision_bank
bank=$(revision_receipt runs/revision/bank)
python -m scripts.revision_round --seal "$bank"
first=$(revision_receipt outputs/revision/round1)
python -m scripts.revision_grade --seal "$first"
grades=$(revision_receipt outputs/revision/grades1)
python -m scripts.revision_summary --seal "$bank" --grade-seal "$grades"
python -m scripts.revision_review --bank-seal "$bank" --prediction-seal "$first" --grade-seal "$grades"

python -m scripts.revision_raw
raw=$(revision_receipt runs/revision/raw)
python -m scripts.revision_train "$raw"
fit=$(revision_receipt runs/revision/folds)
python -m scripts.revision_crossfit --fit-seal "$fit"
cross=$(revision_receipt outputs/revision/crossfit)
python -m scripts.revision_crossgrade --seal "$cross"
python -m scripts.revision_curve --seal "$cross"
python -m scripts.revision_check --round-seal "$first" --cross-seal "$cross" --fit-seal "$fit"

python -m scripts.revision_splits --seal "$raw"
python -m scripts.revision_split_fit --seal "$(revision_receipt runs/revision/boundaries)"
python -m scripts.revision_split_round --fit-seal "$(revision_receipt runs/revision/reset)" --cross-seal "$cross"
python -m scripts.revision_split_grade --seal "$(revision_receipt outputs/revision/reset)"
python -m scripts.revision_voices --raw-seal "$raw"
python -m scripts.revision_voice_grade "$(revision_receipt outputs/revision/voices)"
python -m scripts.revision_model --seal "$raw"
```

The five-worker paired comparisons took 260 s, the natural candidate bank 105 s, initial export and replay 11 s, raw features for eight arms 152 s, and the API check 45 s. The local revision trees including diagnostics and exports used about 517 MiB. No audio, generated scores, caches or model weights belong in source control.

The first incomplete export in `outputs/revision/primary` stopped before sealing because the stored prefix duration and its reconstruction used different floating-point operation orders. The earlier files were retained. Using the same order reproduced the serialized fit, and the full `round1` run was sealed before grading. A grader preflight also used the wrong manifest for the audio key list. It stopped before loading answers and was corrected to read the bank manifest. No prediction was changed for that repair.

All 23 sealed runs were rechecked with [verify_run](../../experiments/provenance/__init__.py) against the original logged SHA-256 digests, including 2,700 distinct outputs. The local source snapshot covers 74 declared source dependencies. Principal receipts follow.

| Run | SHA-256 of seal.json |
|---|---|
| Original chamber crossfit | `ec7a6c282758118c095e32253ebb9b1e69aab5c9b692543949dd7db0b2172c6b` |
| Paired challenges | `f8a1d7155052c9176af7465696187b98514f71d74d46e90f36f3d1acc8dd7927` |
| Intact-chord controls | `cdfadc724b024cfd68c42480dfd6ca7bc8071d0f997941fd4446311cdf631653` |
| Natural comparisons | `cac25c4e21e56831eee2eef0e62d5643f2344c5bcaf046aff04d27ce011eb5d7` |
| First natural predictions | `36cee4b4374cb835947e9ac690e6f596d515df161b44a7220168e27e73262612` |
| First grades | `307bc2fdfcbb51287507ee6a9067c91fb9590ec477a6531f8920f72c0cc20729` |
| Raw acoustic evidence | `c8ea42ad9015c59280c06fcd23b916f9cb20f92f389e804cd03c71d255fc899f` |
| Omitted-work fits | `478b778969b18a080fe32e6af0f1b6cfa76f18482f475b71cf92297baa3cb45e` |
| Calibrated predictions | `37b0c23a590cd2af0f27e6e0eab26d54ac3680256f23de4df02600755b47dc0c` |
| Calibrated grades | `0e82eaa32a54b498973f9e2df8891667638dae49a282e3aaa5a31b23b3d86599` |
| Edit budgets | `3e323519460b6132fbb2c9aec836bc4bdbb91f3c7c292fbca12e9d87b1ee9009` |
| Repeated pitches | `ab18a877ba7ebaddb0f5acd62c4a483801065b82f496f9e65a7c5e5d3c86c0f7` |
| Section changes | `6e336a6e25cfd17996dc8e7cb30e11f7997a0f6220f3aa4723ea39dc2b70ff66` |
| API and replay | `4d47ce324f998e9b34f229d5fbf93aca2d8d46fc24e0bb9d822c8e37a0ca4464` |
| Listening review | `16f3292c1bc750fe295a6ab81b0e01dca10d427bb28f9bc342a70a0a6c2d9195` |
