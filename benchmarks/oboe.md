# Oboe range and listening study

This development experiment separates timbre, performance and waveform capacity. It never trains the quartet decoder. It uses isolated audio. A pitch class is one of 12 semitone residues, while a key is a property of a musical passage.

## Frozen tests for the first profile comparison

Use Kira Wharton’s [University of Iowa oboe scales](https://theremin.music.uiowa.edu/MISoboe.html), from the [sample collection by Lawrence Fritts](https://theremin.music.uiowa.edu/MIS.html). Archive SHA-256 `ec68c95509d539543b2ff25e7f7137c2d0f84132aaaf8acc0b6e8cb7fa3c3d3b`. Inspect the audio to validate note boundaries and pitch labels before fitting. The pp C4–B4 file lacks C♯4. Keep every observed note, with no imputation.

- Use the center of each note. Measure the first 16 harmonic amplitudes below 15 kHz, normalize to unit energy and floor the levels at −60 dB. Grade mean absolute dB error per note and then average notes. Also report linear amplitude error.
- Leave one pitch class out at a time across **all** dynamics. Predict every recorded note once. Separately withhold the lowest six semitones, highest six semitones, and each dynamic in turn. No frames of a withheld note may enter its model. Report every split.
- Compare a pitch-independent profile, a pitch-independent profile with dynamics, a smooth pitch and absolute-frequency model, a denser version, and nearest recorded note. The generalization question concerns the held-out error. A lookup table can reproduce the example it stores.
- Use the complete Iowa set as a starting point for a different oboist in [ChoraleBricks v1.0.1](https://doi.org/10.5281/zenodo.15463260) by Stefan Balke, Axel Berndt and Meinard Müller ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Fit on Jan alone, then use all nine other oboe tracks from performer 08. Compare against fitting Jan alone and using Iowa alone. Report results on unseen pitches, outside the register and under new key signatures. These chorales include prior development material. Score and performance annotations can supply evaluation groups and the conditioning pitch in this isolated-instrument test. Never provide the test harmonic levels to the predictor.

## Separate listening experiment

Use the opening eight seconds of the anonymous chorale. Compare a frozen player response, a time-varying sinusoidal analysis of the target itself, and a high-capacity Fourier approximation. The latter two have access to target timbre and are reconstruction controls. Match RMS levels and use the same headroom for blind listening. Each session has 16 randomized ABX trials of one comparison with no feedback until the end. Report the exact one-sided binomial tail. A listener failing to discriminate these samples does not establish perceptual equivalence. There is no human result until someone actually listens.
