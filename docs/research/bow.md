# A recording and a playable violin

An eight-second reconstruction of a violin passage sounded more convincing to one listener than the first *Night Ferry* violin. These use very different information. This study asks which parts of that advantage a player could take to new music.

## What the first violin knew

The [first duet](duet.md#from-one-mixed-recording-to-a-new-duet) used a single 50-second development mixture. Separation and transcription supplied 167 violin proposals, of which 163 passed the timbre fitter. Only ten supplied vibrato measurements. We fitted one attack and one sustain shape across 32 harmonics at 24 pitch anchors. The entire violin state contained 1,635 stored numbers including the pitch locations and counts. Synthesis used one vibrato rate and depth as its starting point. The 3,000 neural updates in the duet study trained the separator. There was no neural optimization of the original violin tone.

The [oboe study](oboe.md) found that Iowa scale recordings helped predict pitches under sparse calibration. But the high-fidelity harmonic listening condition bypassed that model entirely. It measured the actual performance's changing pitch, amplitudes and phases. A new performance has none of those target measurements.

## Repeat the same listening test on violin

The [phrase experiment](../../scripts/bow_phrase.py) uses the isolated dry violin of development excerpt 13, released for this follow-up **after** the previous duet study. It uses no pitch annotations. The prefix is eight seconds, including the original lead-in. The capture heuristic is fixed before tracking. At each of 1,379 frames, up to 40 complex harmonic coefficients follow the estimated pitch. Six accepted residual updates reduced normalized waveform error from 3.19% to 1.94%, and spectral error from 2.34% to 1.39%. The raw waveform residual was 1.95%. The comparable original oboe harmonic fit left 0.23%. The performances differ. Neither number establishes audibility or performance on another piece.

The first eight seconds in `outputs/bow/listen.wav` are the processed violin recording. After one second the fitted oscillators replay the phrase. The local controls replay the reconstruction exactly. The new player below does not receive this recording, its analysis or its coefficients.

## A learned response that can play other notes

The [new model](../../experiments/bow/network.py) learns how the relative strengths of 40 partials and nine bands of bow noise vary through a note. Its inputs describe pitch, elapsed and remaining time, current intonation and loudness. It has 82,321 neural parameters. The [training code](../../scripts/bow_train.py) made 4,800 updates of 512 sampled frames on one RTX 3090. The fitting run took 23.4 seconds after analysis.

Training used only the eight designated dry violin training tracks in [KRAISLER v1.0](https://doi.org/10.5281/zenodo.21082251), by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae Won and Juhan Nam ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The dataset has one violinist. This is a new, supervised player experiment, distinct from estimating the original player from a single mixture. The 1,100 annotated notes supplied 44,203 usable frames across 1,033 notes after filtering short, overlapping and poorly supported regions.

The [renderer](../../experiments/bow/play.py) also uses a shuffled library of 912 measured, note-relative intonation and loudness curves. It selects a nearby gesture by pitch, duration and dynamic, warps it to the new hold and conditions the network every 10 ms. Oscillators and filtered noise produce the audio. The bank retains aggregate partial variation but no source audio, frame phases or original phrase order. Gesture selection, transitions, noise color and the bowing interpretation remain approximate. The network predicts spectral response. The motion library supplies much of the expression.

## Transfer diagnostics

The test of spectral shape used tracks 03, 08 and 18, all development material. The earlier fit used track 13. Neither fit used the three evaluation tracks to learn its timbre. The diagnostic uses annotated note times and pitches, with up to 32 partials below 7.2 kHz on relatively clear frames. Normalize each compared vector to unit norm and floor harmonic levels at −60 dB. Average frames per note, notes per track and finally the three tracks equally. A total of 386 notes contributed. The second metric is squared distance between unit vectors, emphasizing strong harmonics. Lower is better for both.

| Condition | Harmonic MAE, dB | Squared distance |
| --- | ---: | ---: |
| Original profiles from estimated source | 8.47 | .221 |
| Original fitter given clean source audio, same inferred notes | 7.61 | .204 |
| Neural response with fixed +12 cents and neutral level | 7.26 | .224 |
| Neural response with measured frame intonation and level | 6.60 | .195 |

Cleaner separation helped. The neutral neural response improved dB error but slightly worsened linear error relative to the original. The best diagnostic borrowed motion from each target. Its score cannot be attributed to the autonomous rendition. The diagnostics do not test perceived realism, timing or the quality of generated bow gestures. No preference result for the new model is assumed.

## Controlled comparison

The two *Night Ferry* versions have the same 85 violin starts, duration controls, MIDI pitches and dynamic cues. They use identical piano samples, seating, room response and master gain. The new violin was matched to the old dry violin RMS. The complete mixes differ in RMS by 0.24 dB. Switching versions requires no new fit. The earlier violin received the estimated mixture only. This experiment changes both the source material and the model, so a listening preference cannot by itself isolate the cause.

After running [the duet study](duet.md#reproduce) and [the new arrangement](duet.md#from-one-mixed-recording-to-a-new-duet), run

```bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.bow_data
python -m scripts.bow_phrase
python -m scripts.bow_train
python -m scripts.bow_evaluate
python -m scripts.bow_play
python -m scripts.bow_listen
```

Open `outputs/bow/comparison/listen.html` to switch either violin on the same playback clock. You can mute the piano and randomize which version is A. This is a listening aid with no recorded votes. The preview uses MP3 tracks encoded locally with FFmpeg. Use the WAV files for lossless audio.

All material stays under `runs/bow/` and `outputs/bow/`. The comparison folder contains `previous.wav`, `night-ferry.wav`, `old-solo.wav`, `new-solo.wav` and `piano.wav`. The latter three are stereo contributions including the hall. The replay check separately regenerates the first mix with its original peak scaling and verifies its SHA-256 digest. These are the new model's first-run digests.

| Artifact | SHA-256 |
| --- | --- |
| Neural response | `8c89580a595e7f2a9858f81a99343baf6d154d09372b04ba832193a00e233162` |
| Motion library | `b25adb23b8f2c03eb37a89c4c4f7082d248cc07df4fa03a0619e14655e7993ef` |
| New rendition | `1125c6e1511205fc8ef34235486ca2bd0cd9848ad2bf1c47827e5e852020eb61` |
