# Player substitution experiment

Run `make players` from the repository root after installing the [test environment](../README.md#try-a-one-note-experiment). No recordings, third-party sound banks or trained weights are needed for this control.

## The question

Can a parameter estimated from an exposed solo change one player in a full ensemble while preserving every note and every other player's sound?

[The example](../scripts/players.py) generates an original eight-second phrase. The first violin plays alone for the first two seconds. Two violins, viola, cello, oboe, clarinet, horn and trombone join in the ensemble passage. The first violin plays different pitches there. The score, chair identities, onset times, velocity and articulation stay fixed.

One hidden change makes Violin I brighter by 3.4 dB per octave. A search over integer values from −6 to +6 dB per octave fits only the solo. It minimizes the mean of two normalized squared errors, one on the waveform and one on Fourier magnitudes. The renderer then applies the selected adjustment to the rest of the phrase without fitting again.

## Listen and inspect

In `outputs/players/` compare `shared.wav`, `target.wav` and `adapted.wav` at the same playback gain. Listen to the exposed note first, then the ensemble. The floating-point WAVs share one scale.

| File | Meaning |
| --- | --- |
| `score.json` | One event list for all three renders |
| `shared.json`, `target.json`, `adapted.json` | Independent player controls keyed by chair |
| `report.json` | Renderer version, tuning, sample rate, bank provenance, calibration trace and held-out losses |

In the procedural control the fitted tilt was +3 dB per octave. Mean held-out mixture error fell from 0.03440 to 0.000444. The script checks exact replay on the same machine and verifies that the other seven stems stay identical. The [tests](../tests/test_ensemble.py) also cover crossing, unison, repetition, silence, octave changes and invalid states.

## Model boundary

[Library](../inverse/ensemble.py) supplies an additive model with attack and sustain envelopes. The built-in profiles are hand-designed approximations. The rendering is dry and monophonic per stem, with no attempt to identify a real hall. A player can change tuning, vibrato rate and depth, spectral tilt and attack time. The note interface uses MIDI pitch and velocity, seconds and an articulation label. The default sample rate is 24 kHz with A4 at 440 Hz.

To use locally fitted harmonic envelopes from [inverse.instruments](../inverse/instruments.py), first follow the [profile setup](getting-started.md#prepare-the-orchestral-models). Then run the same control in a separate output directory.

```bash
python -m scripts.players --profiles runs/inverse/instruments.npz -o outputs/players-fitted
```

The target and the estimate use the same synthesizer with known timing and phase. There is only one unknown parameter. This is a positive control for the software. The [quartet trial](research/adaptation.md) found better harmonic predictions but no improvement in written transcription. The [oboe study](research/oboe.md) separates transferable harmonic shape from performance-specific reconstruction.
