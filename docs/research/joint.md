# Inferring the score inside the synthesizer

> Historical run · [Study index](README.md) · Files under `outputs/`, `weights/` and `runs/` are local artifacts.

**The search works. Accuracy remains the problem.** A change to a written pitch, instrument, start tick or end tick now changes the sound the optimizer compares with the recording. The native waveform check made a small improvement to its input score. The complete system fell behind our earlier decoder on strict notation accuracy. I kept both versions.

## Inspect a decision

The locally generated listening page contains five edits. It starts at bar 102 of Urlicht, about 4:40 into movement IV. Listen to the two double-bass octave choices, solo them and switch to the concert. The final waveform check chose A-flat 3 over A-flat 2. Only 12 of 60 draws from a different, faster approximation supported the precise selected symbol. Four supported the earlier symbol. Other draws chose other parts, timing or silence. This is a useful disagreement for human review.

The player selects one large local improvement per movement among substitutions of existing written notes. In each comparison the surrounding parts, final gain and final phase settings are the same. The earlier written alternative uses its own articulation and timing. This is a controlled audition of the symbol, so the player does not reproduce the entire historical search step. It includes a separately selectable concert reference.

The source is the [DuPage Symphony Orchestra with soloists and chorus](https://archive.org/details/dupageso-2004-05-22), Barbara Schubert conducting, 22 May 2004, recorded by Eric Pancer. The input is audio, including movement boundaries from the five files. Titles and credits are supplied for display. Inference does not read a Mahler score, reference MIDI or stems. No notes were manually corrected.

| Movement | Inferred bars | Written attacks | Changes in the final waveform pass | Editable score | Uncertainty |
|---|---:|---:|---:|---|---|
| I | 545 | 13,029 | 169 | `outputs/joint/mahler/1/score.musicxml` | `outputs/joint/mahler/1/uncertainty.csv` |
| II | 293 | 7,087 | 65 | `outputs/joint/mahler/2/score.musicxml` | `outputs/joint/mahler/2/uncertainty.csv` |
| III | 547 | 10,678 | 65 | `outputs/joint/mahler/3/score.musicxml` | `outputs/joint/mahler/3/uncertainty.csv` |
| IV | 106 | 859 | 16 | `outputs/joint/mahler/4/score.musicxml` | `outputs/joint/mahler/4/uncertainty.csv` |
| V | 938 | 12,602 | 129 | `outputs/joint/mahler/5/score.musicxml` | `outputs/joint/mahler/5/uncertainty.csv` |

## What actually changed

**S, written score.** The state holds integer start and end ticks, concert pitch and section, or an explicit rest, for each candidate. There are 12 ticks per inferred pulse. Nearby weak attacks can enter the score. Independent sites permit unisons. The model penalizes fragmented lines, awkward durations, gratuitous ties and incompatible chord boundaries. It rewards continuation and coordinated attacks. It disallows overlapping copies of the same key on a staff and enforces two rhythmic voices per section. The final exporter assigns stems to those voices without requantizing or shortening the chosen notes.

**P, performance.** The renderer looks up clock time from the written ticks on a variable-tempo pulse path. Each candidate gets a bounded timing correction, a held or detached articulation and one gain. Nominal attack and release corrections are limited to 35 ms and 45 ms. The performance files save these deviations and a gate ratio. Replaying a different written duration actually changes the release. A movement-wide loudness curve supplies shared dynamics. A quantized phase angle for each of up to 40 harmonics remains fixed over the note. There is no frame-by-frame phase fitting or unrestricted detail channel in this version.

**I and M, instruments and mix.** The initialization uses the earlier independent oscillator bank, recording tuning, a shared short release, section panning and recording-specific harmonic corrections. Given a provisional written score, the program subtracts other voices, estimates section and register-dependent timbre updates and stereo balance, and tests shrinkage toward the initial bank. A common fader is fitted analytically against sample and Fourier errors. This is a reduced mix model. The previous nonlinear virtual studio is excluded from the per-edit likelihood. Both finalists inherit the shared calibration. Later entrances therefore affect earlier decisions.

**Search.** The [Python proposal engine](../../joint/score.py) builds competing rhythms and labels from the acoustic evidence. The [native solver](../../joint/infer.cpp) updates one site at a time against the residual left by all other sites. It profiles the amplitude in a stereo spectral model and alternates the provisional score with instrument calibration. A [meter search](../../joint/meter.py) proposes alternatives from bass motion, downbeats, recurring accents and shared rubato. Up to two complete interpretations reach the expensive phase.

For those finalists, the [waveform renderer](../../joint/pcm.hpp) tests dropping a sounding note and up to three competitive alternatives per site. It uses actual stereo samples at the source rate and the magnitude spectra of 2,048-sample frames. It recomputes all affected frames including release tails. The local objective weights sample and Fourier error by 0.55 and 0.45 and normalizes by local loudness. A change must lower this cost **and** the joint cost, which adds the spectral residual, detector evidence and score and performance penalties. Earlier proposal stages use a surrogate. The exact test is local and greedy. It does not certify a global optimum.

On the winning paths, 823,165 candidate rows at 62,246 sites led to 173,120 explicit waveform trials and 3,276 accepted updates. Of those, 444 changed a written attack, pitch, part or duration. These included 121 additions, 11 removals, 95 part changes and four octave changes. A single substitution can change more than one field. The remaining acceptances changed gain or articulation. All five winners used the shared rubato adjustment and retained the initial barline grouping. A fast-triple convention chose eighth-note pulses in movement III. The denominator remains a convention because a uniform tempo and note-unit rescaling can leave every sample unchanged.

## How Bayesian is this?

The implementation approximates a regularized conditional distribution. It does not evaluate the exact integral over every possible score, performance, instrument and studio. Neural evidence and spectral evidence come from the same recording and are correlated. Interpret the numbers as model support, without a calibration guarantee.

- Search diagnostics (`outputs/joint/mahler/4/search.json`) contain the beam candidates, relative energy weights, shrinkage trials, score costs and waveform improvements. Beam weights are temperature-scaled relative costs.
- Decisions (`outputs/joint/mahler/4/decisions.csv`) contain local masses at the moment of each final update, conditional on the short list then available. A mass of one can reflect a lack of competing proposals. The earlier sampled presence column uses the first short spectral chain.
- Uncertainty (`outputs/joint/mahler/4/uncertainty.csv`) comes from a separate [marginalization step](../../joint/marginal.py). On the winning clock, the spectral model integrates the bounded quadratic gain likelihood with a truncated Gaussian. It samples gains and score states in random-scan Gibbs sweeps. Six perturbations of section tilt and pan come from a block-diagonal, linearized Laplace approximation. Four burn-in sweeps and ten retained sweeps per perturbation give 60 correlated draws. They are conditional on the chosen beat grid and do not include the full waveform likelihood in each draw. Among 62,246 sites, 14,050 had presence strictly between 25% and 75%.
- Each posterior file includes the state table, site boundaries, score choices and alternative weights. In a label such as `Violin 67 @0+168`, 67 is the MIDI pitch, 0 the starting tick, and 168 the length in internal ticks.

## Independent tests

On 32 recordings of eight passages from [BSED](https://zenodo.org/records/20344500), the earlier acoustic adaptation was trained on passages 01–10. Passages 11–12 were used for development and 13–20 for evaluation. This material has been examined in earlier iterations. These are exploratory paired comparisons. References are opened by the grader after inference. Matching is one-to-one at exact pitch and onset within 100 ms. Strict written credit additionally requires the section, time signature, position within the bar and duration in bar units. There is no reference time warp.

| Condition | Pitch and onset F1 | With section | Strict written |
|---|---:|---:|---:|
| Original decoder | 65.81% | 49.25% | 11.30% |
| Provisional score, original pulse grid | 66.51% | 48.31% | 10.32% |
| Selected interpretation before waveform edits | 66.72% | 48.39% | 5.73% |
| Final automatic interpretation | 66.78% | 48.49% | 5.76% |
| Identical final sound, quarter-note pulse convention | 66.78% | 48.49% | 10.37% |

The literal check lowered local audio cost in 32 of 32 recordings. It added 15 correct section matches and three strict written matches relative to the selected interpretation before that check. The denominator heuristic cost 500 strict matches relative to the quarter-pulse reading. The frozen comparator was rerun after isolating its meter state. It matches the original 1,163 correct written attacks exactly. The detailed results (`outputs/joint/test.json`) contain passage-level changes and descriptive bootstrap intervals. The pitch improvement is uncertain across passages.

The five constrained renders have pooled sample NMSE 1.0112 and frame Fourier magnitude NMSE 0.5004. The phase-sensitive sample error alone is slightly worse than silence. This is a poor recreation of the concert waveform. A sustained note at the right pitch can drift out of phase. The earlier high-detail reconstruction remains the better listening copy. The purpose of this render is to expose the audible consequence of a score edit. The five performance archives together use 4,232,890 bytes including the score, clock, profiles and playing controls.

The [audit](../../joint/audit.py) validated all five MusicXML files against the 4.0 schema, summed every voice, rejoined ties, and checked MIDI note starts and releases as well as equality of the score and synthesis notes. A [separate check](../../joint/check_audio.py) replayed all 243,216,000 stereo frames without the source, then compared with the exported FLACs and independently checked the sample and FFT errors against the concert. Peak replay difference was 5.96e-8 after playback gain. That is reproducibility of the synthesized output, distinct from its error against the concert.

See [getting started](../getting-started.md) for reproduction and the [resource list](../resources.md) for source credits.
