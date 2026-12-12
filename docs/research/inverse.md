# Rebuilding Mahler II by ear and by waveform

> Historical run · [Study index](README.md) · Files under `outputs/`, `weights/` and `runs/` are local artifacts.

**The entire 84:27 performance has a synthetic reconstruction.** The renderer can play it from the saved controls alone. It does not produce a sample-exact copy. It also does not solve orchestral transcription. The most useful finding is that the sound can get much closer while the written notes get slightly worse.

## Listen

- Continuous MP3 with movement chapters (`outputs/resynthesis/Mahler-II-synthetic.mp3`) · 24-bit stereo FLAC album (`outputs/resynthesis/Mahler-II-FLAC.zip`)
- Offline listening desk (`outputs/resynthesis/Listening-desk.html`) · Open the generated file locally in a modern browser. Six sessions contain three Mahler passages and synthetic studies of three early Metallica previews.
- Measured results (`outputs/resynthesis/results.json`) · Independent waveform audit (`outputs/resynthesis/audit.json`) · Instrument and score benchmark (`outputs/resynthesis/test-detail.json`)

In the desk, choose a session and press Play. **Notes** plays the proposed notes with the learned instruments before waveform optimization. **Pre-desk** plays the phase and amplitude fit for the excerpt. **Mixer** plays an independently fitted virtual console, with live trims on its frozen channel contributions. **Album synth** and **Concert** are available on the three Mahler sessions. Listen for changes to sustained inner voices, transient attacks and unvoiced sound. The Album synth has extra layers and a movement-wide mix fit. It can sound quite different from the shorter Mixer experiment.

Switch sources without moving the playhead. Solo and mute, change balance and EQ, double-click a slider to restore it, or save the mix as a WAV. The room and echo returns are separate signals. The browser does not refit the nonlinear signal chain. It remixes compressed previews of the offline model's contributions. The Python mixer reruns the actual processors when you edit its settings.

The source is the [DuPage Symphony Orchestra performance with soloists and chorus](https://archive.org/details/dupageso-2004-05-22), conducted by Barbara Schubert, recorded by Eric Pancer at Edman Memorial Chapel, Wheaton, on 22 May 2004. The archive metadata does not name the soloists. The original source is MP3. All sample comparisons use the locally decoded stereo float signal, at 48 kHz, before playback headroom and encoding. The desk includes separately selectable concert references for Mahler. The album and oscillator replay contain no track of the original audio or recorded residual.

## What the loop actually optimizes

For original stereo samples x and rendered samples y, the time error is the sum of squared sample differences divided by the summed squared original samples. The Fourier error uses the same ratio on the differences between the magnitudes of the two spectra. The phase-sensitive sample error and phase-insensitive spectral error serve different purposes. A second squared error on the complex Fourier coefficients alone would duplicate the sample criterion by Parseval's identity.

The [oscillator loop](../../inverse/wave.py) optimizes 55% time error, 10% block Fourier magnitude, 15% short-time magnitude with a 1,024-sample window, and 20% short-time magnitude with an 8,192-sample window. It renders a waveform for every proposal, differentiates through synthesis, caps partial strength, tries a gradient step and halves a rejected step up to eight times. A step survives only if the combined error falls. Individual terms can rise. Block lengths are about 21.8 seconds with 171 ms crossfades. The two competing note sets get the same 24-step budget. Subsequent tone layers get 16, 14 and 14 steps. There is no convergence guarantee.

For reporting and selection of the master, a second objective uses 55% time error and 45% whole-movement Fourier magnitude error. It uses a zero-padded real FFT per channel, counts conjugate frequencies and pools by original energy. I checked the final float files independently with SciPy against the decoded input, including every sample across the block seams.

| Render stage | Sample error | Fourier magnitude error | Whole-track objective |
|---|---:|---:|---:|
| Initial notes and generic instruments | 1.97986 | 1.01944 | 1.54767 |
| Selected notes and calibrated instruments, before phase fitting | 1.40882 | 0.72301 | 1.10021 |
| Fitted performance | 0.13548 | 0.08378 | 0.11221 |
| First residual tone pass | 0.08609 | 0.05493 | 0.07207 |
| Two more tone passes | 0.06535 | 0.04158 | 0.05466 |
| Master EQ | 0.06521 | 0.04002 | 0.05387 |
| Movement-specific desk blend and EQ | **0.06537** | **0.03939** | **0.05367** |

The pooled objective fell by 96.5% relative to a poor, unsynchronized-phase initialization. A silent prediction scores 1.0. The final error corresponds to a waveform signal-to-error ratio of 11.85 dB. None of these numbers is a perceptual accuracy percentage. The last desk pass slightly worsened sample error while improving the joint criterion.

| Movement | Sample error | Fourier error | Processed fraction |
|---|---:|---:|---:|
| I | 0.02965 | 0.01764 | 25% |
| II | 0.05028 | 0.03522 | 12.5% |
| III | 0.08927 | 0.05283 | 50% |
| IV | 0.06647 | 0.05020 | 12.5% |
| V | 0.09245 | 0.05551 | 50% |

## From a possible score to sound

1. **Propose.** The previous transcriber's [acoustic pass](../../orchestra/listen.py) supplies candidate attacks, pitches, durations, section evidence and estimated tuning. No Mahler score or reference MIDI enters the reconstruction.
2. **Learn instruments.** [The instrument trainer](../../inverse/instruments.py) fits 40-harmonic profiles for attack and sustain, conditioned on register and three dynamic anchors. It uses 4,932 renders from TimGM and FluidR3 and 5,174 player examples from the separately recorded Mozart and Bruckner material in [PHENICX-Anechoic](https://www.upf.edu/web/mtg/phenicx-anechoic). The method is kernel regression. It learns spectral shapes and then adapts them on the target recording. The general shape of the note, performance and synthesis hierarchy has a precedent in [MIDI-DDSP](https://magenta.tensorflow.org/midi-ddsp).
3. **Search discrete alternatives.** [A C++ coordinate search](../../inverse/search.cpp) estimates cheap changes to the spectral residual. It tries activating weak notes, deleting weak detections, changing the instrument, an octave-down alternative, onset and release adjustments. The [calibration pass](../../inverse/analysis.py) estimates stereo balance and pitch-dependent harmonic corrections from confident events. The short decay estimate hit its four-frame cap in each movement, so it provides weak evidence about the actual room.
4. **Render and compare.** Each allowed harmonic drives sinusoidal Hann grains. Their initial phases are procedural. The optimizer adjusts bounded stereo in-phase and quadrature coefficients every 1,024 samples. The synthesis support depends on note frequency, timbre, dynamics and release. A separate oscillator rule covers generic percussion. Edited events scored better than the fixed events on 235 of 236 audio blocks. The selected branch is recorded per block.
5. **Listen to the residual.** [Tone pursuit](../../inverse/detail.py) analyzes the literal remaining error for persistent spectral peaks. It proposes fresh oscillator events, starting their coefficients at zero. It never directly adds the residual waveform to the output. The three passes proposed 14,566, 16,217 and 17,355 tones. They form a separate detail track. A tone can account for resonance, a missing part, a displaced harmonic, or several effects at once.
6. **Mix and master.** [The virtual console](../../inverse/desk.py) processes seven section groups and the detail return for the full album. Each movement uses six three-second clips to fit shared settings. The whole movement then determines the blend between bypass and processed audio. A smooth, bounded stereo EQ uses a constrained least-squares fit over frequency bands. The [complete mix pass](../../inverse/concert.py) can regenerate the album from controls without the recording.

**The cost of fidelity is high.** The five movements contain 142,133,386 complex oscillator controls, or 284,266,772 real values, plus timing, level and timbre data. The controls archive occupies about 1.15 GB. These parameters encode a substantial amount of recording-specific fine detail. They are far richer than MIDI and can compensate for wrong notes. The score alone cannot recreate this sound. The model cannot infer sung words or reliably separate doubled parts. Percussion, distortion, reverberation and recording noise are approximate.

## The studio experiment

Each strip has 19 controls. There is a nonlinear preamp or amp stage acting on the combined notes, cabinet response, second mic with fractional delay, bleed, four EQ bands, linked dynamics, gate, pan, width, gain and parallel sends. Two compressed groups and stereo room and delay returns feed a master with linked compression and soft saturation. The model has a fixed routing graph. A cabinet approximation and a few nonlinearities do not identify a real amp, microphone, console, room, edit history or mastering engineer. Other plausible settings can reproduce a similar mix. Related work includes [Diff-MST](https://arxiv.org/abs/2407.08889) and [reverse engineering mixing graphs](https://arxiv.org/abs/2509.15948).

I held the inferred source tracks fixed, fit the console on the first 18 seconds and measured the final approximately 12 seconds of each excerpt. The track synthesizer had already seen the entire excerpt. Only the desk settings are tested on new time intervals. The numbers use the block objective. Lower is better.

| Excerpt | Unmixed sum | Faders and pan | Full desk |
|---|---:|---:|---:|
| [Hit the Lights](https://music.apple.com/us/album/hit-the-lights/579146130?i=579146160) | 0.21687 | 0.21306 | 0.20988 |
| [For Whom the Bell Tolls](https://music.apple.com/us/album/for-whom-the-bell-tolls/579148345?i=579149036) | 0.11221 | 0.11167 | 0.10967 |
| [Master of Puppets](https://music.apple.com/us/album/master-of-puppets/1275600311?i=1275600554) | 0.13881 | 0.13752 | 0.13523 |
| Mahler I, 1:36 | 0.07472 | 0.07374 | 0.07583 |
| Mahler IV, 0:13 | 0.01511 | 0.01494 | 0.01459 |
| Mahler V, 31:20 | 0.05325 | 0.05305 | 0.05323 |

The three Metallica studies used 29.975-second Apple Music previews of remastered releases. The original preview audio is excluded from the desk. The metal variant adds electric guitar and bass profiles trained on 1,680 independent virtual-instrument examples, kit detection and different instrument assignments. Guitar is one grouped channel. Upper is an uncertain high voice or instrument estimate. The trials test sound reconstruction, with no reference guitar tabs or verified stems.

**Positive control.** In [the recovery test](../../inverse/recovery.py) a hidden instance of the same model mixed the supplied synthetic tracks. A fresh desk then learned from the tracks and the resulting audio. Median held-out loss across the six clips fell from 0.41669 to 0.00170, versus 0.07945 for level and pan alone. This is a same-model control with a longer optimization budget. It demonstrates that the optimizer can approximate an unknown mix given the correct inputs and processor family. It does not prove that the historical signal chain is identifiable.

## Why the score stays separate

On the previous 32 [Beethoven test recordings](https://zenodo.org/records/20344500), the note edits reduced the fitted audio objective from 0.25417 to 0.23261, and won all 43 blocks. Strict written F1 slipped from 11.30% to 11.12%. Treating every first-pass detail tone as another notated attack lowered it to 6.78%. The annotations are aligned estimates and the split contains only eight distinct passages. This is exploratory evidence of a mismatch between the objectives. The original score (`outputs/Mahler-2-draft.pdf`) remains unchanged.

My next experiment would explicitly charge for degrees of freedom in the performance layer. Compare competing scores at a fixed parameter budget, fit instrument and room properties on different phrases, and withhold part of the spectrum from the fit. A plausible score should help predict information it never received. Optimizing every oscillator on the very signal used for scoring makes that distinction impossible.

See [getting started](../getting-started.md) for reproduction and the [resource list](../resources.md) for source credits.
