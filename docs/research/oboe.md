# How much of an oboe transfers?

**A model that knows where the instrument resonates can predict unfamiliar notes.** The 826-weight model cut mean held-out harmonic error from 11.00 to 4.66 dB compared with a 16-weight profile. A table containing all the training notes had almost zero training error and 5.28 dB held-out error. Neither result measures human audibility.

This is an isolated-instrument development study. The [predeclared splits and sources](../../benchmarks/oboe.md) are separate from the [blind transcription test](adaptation.md). The pitch and timing labels used here are allowed only for measuring and conditioning the isolated instrument. The ABX rendering estimates the pitch contour from audio. No part of this experiment changes the transcription default.

## Run locally

From the repository root, use the [CPU environment](../../README.md#try-a-one-note-experiment), with curl and libsndfile. No GPU or neural checkpoint is needed for this experiment.

```bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.solo_material
python -m scripts.oboe
python -m scripts.solo
```

Open `outputs/solo/listen.html` in a browser. The page embeds the samples and works offline. Choose one comparison, then either try 16 blind trials or switch freely with labels. A and B exchange roles randomly on each blind trial and X independently duplicates one of them. The clips share a clock, a 10 ms edge fade, matched RMS and a common peak ceiling. The page reports the exact one-sided binomial tail under fair independent guessing. In a single prespecified session 12/16 correct gives p = 0.0384. Repeating until a positive result invalidates that interpretation. A non-significant result cannot show equivalence. There are no human results yet.

The [materials script](../../scripts/solo_material.py) downloads the ten oboe tracks with their annotations, catalogue and editions from [ChoraleBricks v1.0.1](https://doi.org/10.5281/zenodo.15463260), by Stefan Balke, Axel Berndt and Meinard Müller ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The [range script](../../scripts/oboe.py) fetches Kira Wharton’s [recorded scales](https://theremin.music.uiowa.edu/MISoboe.html) from Lawrence Fritts’ [University of Iowa collection](https://theremin.music.uiowa.edu/MIS.html). Generated audio, fitted weights and reference inputs remain local.

## Hold out the entire pitch class

The scales contain 104 notes from B♭3 to A♭6 at pp, mf or ff. The pp file omits C♯4. To test C, remove every C in every octave at every dynamic. Repeat for all 12 classes. Each recorded sample contributes exactly one out-of-fold estimate. In separate tests withhold all notes in the bottom six semitones, top six semitones or one dynamic.

The [model](../../experiments/oboe.py) measures amplitude at the first sixteen harmonics using three windows near the note center. It adjusts tuning within 45 cents. Grade only harmonics below 15 kHz. Normalize each compared vector to unit Euclidean norm and floor amplitudes at −60 dB when measuring mean absolute log error. Average harmonics within each note, then average notes. The second metric E is the sum of squared differences between the unit vectors, averaged over notes. It puts more weight on the loudest partials. It is dimensionless.

| Model | Values | Train dB | Pitch class dB | Class E | Low dB | High dB | pp dB | mf dB | ff dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed profile | 16 | 10.94 | 11.00 | .450 | 12.50 | 15.59 | 13.19 | 11.29 | 10.10 |
| With dynamics | 32 | 10.26 | 10.34 | .437 | 12.17 | 15.28 | 9.99 | 11.26 | 10.95 |
| Smooth | 266 | 4.28 | 4.93 | .137 | 5.52 | 6.40 | 6.29 | 5.07 | 7.57 |
| Dense | 826 | 3.20 | 4.66 | .114 | 4.83 | 5.65 | 6.11 | 4.88 | 7.18 |
| Nearest note | 1,872 | <.001 | 5.28 | .145 | 8.52 | 7.11 | 6.55 | 6.41 | 6.41 |

The fixed profile estimates one log level per harmonic. Dynamic slopes add 16 values. Smooth adds overlapping frequency bands in absolute Hz, their response to dynamics and broad pitch-dependent corrections for each harmonic. Dense adds 35 narrower pitch centers per harmonic. The four regressions use ridge regularization. Nearest stores 16 levels and two coordinates per recording, with a dynamic step worth three semitones. Its storage count is for the full bank and falls with each holdout. Training error uses all the examples. The [experiment output](../../scripts/oboe.py) includes every individual fold in `range.json`.

| Class withheld | Fixed | Dynamic | Smooth | Dense | Nearest |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 10.66 | 10.32 | 4.67 | 4.87 | 5.11 |
| C♯ | 11.48 | 10.01 | 4.81 | 4.83 | 6.07 |
| D | 11.56 | 11.09 | 3.75 | 4.16 | 6.02 |
| E♭ | 12.47 | 11.78 | 4.40 | 3.64 | 4.54 |
| E | 12.70 | 12.24 | 4.49 | 3.99 | 4.23 |
| F | 11.51 | 10.90 | 5.44 | 5.03 | 5.52 |
| F♯ | 9.69 | 8.81 | 4.90 | 4.47 | 5.62 |
| G | 9.29 | 8.27 | 6.53 | 5.69 | 5.17 |
| A♭ | 12.33 | 11.67 | 6.53 | 6.09 | 6.09 |
| A | 9.84 | 9.14 | 4.04 | 4.23 | 5.05 |
| B♭ | 10.51 | 10.13 | 4.82 | 4.36 | 5.07 |
| B | 9.68 | 9.34 | 4.46 | 4.42 | 4.93 |

The dense model beat smooth on eight pitch classes. The nearest-note table had the smallest linear error when leaving out a dynamic. The dB metric favored dense for pp and mf and nearest for ff. More weights alone do not guarantee better transfer.

## A second player in real phrases

The Iowa model supplies a 266-weight starting point. Fit a separate regularized 266-weight correction on 52 notes from *Du großer Schmerzensmann* (Jan), played by ChoraleBricks performer 08. Predict the other nine chorales by the same performer. The annotations provide note timing and pitch. The model receives rounded MIDI pitch and a common middle dynamic. The player correction therefore has no evidence to learn its own dynamic slopes. Different dates, room coloration, recording gain and playing technique can all contribute to the fitted response.

| Condition | Notes | Iowa dB | Jan alone dB | Adapted dB | Adapted E |
| --- | ---: | ---: | ---: | ---: | ---: |
| All other chorales | 421 | 5.787 | 4.932 | 4.786 | .170 |
| Pitch in Jan | 344 | 5.874 | 4.817 | 4.757 | .166 |
| New pitch inside Jan range | 41 | 5.628 | 4.955 | 4.859 | .140 |
| Outside Jan range | 36 | 5.143 | 6.006 | 4.976 | .241 |
| Different key signature | 304 | 5.840 | 5.078 | 4.914 | .171 |

The signature group overlaps the register groups. Adaptation beat Jan alone on eight of nine works by dB error. On the outside-register group Iowa alone won on linear error (.194 versus .241). The wider bank already contains these pitches, so this measures transfer to a player with limited calibration data. The Iowa folds above measure genuinely unseen pitches.

**Exploratory follow-up.** Withhold all chorales sharing one signature from the player fit. Rotate through the four available signatures and include Jan as a test piece in its turn. All 473 notes receive one out-of-group prediction. The table gives mean absolute dB error.

| Player fit | One flat | No sharps or flats | One sharp | Two sharps | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smooth alone | 4.653 | 4.798 | 4.414 | 5.026 | 4.702 |
| Smooth with Iowa | 4.660 | 4.777 | 4.423 | 5.015 | 4.696 |
| Dense alone | 4.236 | 4.632 | 4.209 | 4.720 | 4.466 |
| Dense with Iowa | 4.264 | 4.604 | 4.200 | 4.687 | 4.449 |

With more player data, the benefit of the Iowa starting point was small. A signature can describe multiple modes or tonal centers. These recordings cover a limited register and four signatures. They cannot establish transfer across all tonalities, instruments or players. Individual results are in `transfer.json` and `signatures.json`.

## How close can the waveform get?

The listening material is the opening eight seconds of *Aus meines Herzens Grunde*. The [reconstruction](../../experiments/solo.py) uses 1,379 overlapping frames at 44.1 kHz. All errors are normalized squared energy before matching playback levels. Spectral error averages the magnitude errors of 512, 2,048 and 8,192 sample STFTs. The optimizer accepts only a reduction of the equally weighted time and spectral objective.

| Method | Waveform | Spectrum | Recording information |
| --- | ---: | ---: | --- |
| Frozen player | .200776 | .197284 | Measured pitch, frame level and 16 phases. The Jan-adapted smooth model supplies harmonic balance. |
| Initial harmonics | .005056 | .003495 | Measured pitch and up to 40 complex harmonic amplitudes per frame. |
| Refined harmonics | .002333 | .001554 | Six accepted updates from the waveform residual at those harmonic frequencies. |
| Largest 16 Fourier bins | .007739 | .007265 | Bin positions and complex values per frame. |
| Largest 64 Fourier bins | .000201 | .000168 | Same playback algorithm with four times as many bins. |
| Largest 256 Fourier bins | .00000342 | .00000230 | 353,024 complex numbers plus indices for 352,800 original samples. |

The full controls in `controls.npz` replay the three listening versions exactly without the original WAV. The large Fourier representation stores more values than the input. Its low error tells us little about the player. The refined harmonic model also tracks the performance itself. For a test with no target performance information, listen to `scale.wav`. The fitted player synthesizes all 35 pitches from note commands with an artificial envelope and vibrato. It still lacks realistic breathing, attacks, transitions and releases.

First results from commit `7fb10e7` were reproduced in a second checkout on CPU. The SHA-256 digests of `range.json`, `transfer.json`, `signatures.json` and `reconstruction.json` were respectively

```text
a6e364dd65c58fe615c8013086edd40448339a6bc70e215c4e341a4ffe559524
6e31f532cda857d02f0dc28a83f163b4c24cb6f9c930d42d4cbd1c8ceeded8ec
010a2a65a3707daa7b389b4e400e8c834adc63467a27b7452872570861b4a738
9e22cf636eabf4abb6e2b4ae927cc961f7b27b09b4a28df4b3c8fc3c30204b86
```
