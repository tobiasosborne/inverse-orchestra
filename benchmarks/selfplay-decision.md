# Synthetic teaching decisions

Use the [original protocol](selfplay.md), published at `39bca39`. The
teaching and selection exercises, audio front end, fitted listener
and thresholds below precede the new evaluation recordings. Their
author also created the reserved work. This is a simulated development
study of a known rendering family.

## Teaching, tuning and comparisons

The first four scores have four arrangements each, transposed by 0,
−3, +3 and +1 semitones with playback-speed factors 1, 0.92, 1.08 and
0.96. Octave-fold into playable registers. Rotate instrumental roles
between arrangements. In the choral exercise replace the additional
vocal lines with instruments, retaining at most one singer in each
mix. The [arranger](../experiments/selfplay/music.py) also supplies
a new 5/8 selection piece, Copper, with a soloist, harp and low pedal.
Use Copper and Crossing Light for development only. No themes from
the evaluation score supply teaching attacks.

A first development run missed coincident attacks in Copper, including
an oboe doubling the violin. The [supplement](../experiments/selfplay/doubles.py)
therefore adds eight denser arrangements of the four teaching works,
attempting a second desk at 64% of pitched attacks subject to range,
occupancy and instrument constraints. This gave 819 simultaneous
multi-section pitch groups across those eight dry scores. Preserve
the supplement as a control. It did not raise development mean F1.

The [frozen listener](../experiments/selfplay/front.py) observes the
mix, two channels and two speed variants. Use its standard pooled
candidate list for every reading. Keep all original playable ranges
and the 67 ms same-section, same-key suppression. The drum branch
is unchanged and sees 24 kHz mixes throughout. All reported events
come from acoustic proposals. No answer attacks may be added.

For fitting only, group simultaneous reference attacks at exactly the
same pitch and time. Assign each group to at most one acoustic proposal
within 100 ms by maximum-cardinality matching. Resolve ties by onset
distance plus 20 ms times one minus proposal support. A simultaneous
group can teach several binary section labels. A nearby repeated
attack cannot supply a second target at the same proposal.

Each learned condition averages three small neural classifiers with
112 and 64 hidden units, SiLU nonlinearities, dropout and 21 binary
outputs. Use seeds 0, 1 and 2, AdamW and 18 epochs on CPU. Standardize
features from the corresponding training pool. Use no absolute time,
waveform length, known lineup, meter, performer or room identity in
the features. Select one threshold per reading by equal-weight mean
100 ms section F1 across the four development takes on a 0.10–0.55
grid in 0.025 steps. The Near and Far models use that same development
panel. No matching information selects their outputs during inference.

| Reading | Rule and selected threshold | Development section F1 |
| --- | --- | ---: |
| `single` | Original joint reader at 0.25, extra labels 0.36 | 44.00% |
| `cut` | Original scores at 0.20, same ratio for extra labels | 44.06% |
| `numeric` | Calibrate detector features alone, 0.275 | 57.01% |
| `mono_features` | Detector and harmonic templates, 0.225 | 55.61% |
| `spatial` | Detector and local stereo cues, 0.225 | 60.22% |
| `motion` | Add periodic pitch-motion evidence to the primary features, 0.30 | 59.30% |
| `replace` | Primary label ranking at exactly the original inventory and multiplicities | 49.71% |
| `doubled` | Primary model trained with the denser supplement, 0.475 | 58.75% |
| `one` | Near training only, 0.275 | 54.15% |
| `two` | Far training only, 0.20 | 57.31% |
| **`pooled`** | **Both rooms, initial arrangements, 0.325** | **60.88%** |

The primary system stays `pooled` regardless of which variant wins.
It combines the original detector evidence with local stereo attack
features and agreement with harmonic templates over the whole instrument
vocabulary. The template array is compiled from the synthetic banks
before evaluation. The arm called `mono_features` removes the newly
measured spatial cues. The underlying five-view detector still uses
both channels. Exploratory trees, extra motion and local continuity
smoothing informed development. None selects or combines the held
forecasts after grading.

## Isolation and first forecasts

Use [the renderer](../scripts/selfplay_audio.py) only after publishing
this decision and the complete code. Give each room the same dry
rendering using the prescribed new seed. Save two ordinary 24-bit
stereo WAVs under their content hashes. Retain neither their room
mapping nor the command ledger in the listener’s files.

Start a separate process and new temporary working tree for each
take. Copy only runtime code, verified weights, provenance dependencies,
the fitted calibration bundle and a single file `take.wav`. Disable
online model fetching. The generator, voice instructions, synthesis
banks, old recordings, first score, other waveform, room mapping,
teaching examples and grading code stay outside that directory.
Every one of the eleven readings is returned for each take.
Use the same CUDA acoustic settings as for teaching with a bounded
allocator. Save failures if they occur. Publish the seal before the
grader regenerates the source commands and both synthetic waveforms.
Verify their digests match the anonymous takes. Only then identify
which of `one` and `two` matches each room.

## Pinned SHA-256 values

| Artifact | Digest |
| --- | --- |
| Teaching and development seal | `8e04e2ff533f259e9971437752e05a7193c058faa8f46d032fffce9a1b08819a` |
| Teaching observations seal | `a897f1ab183e240dc9aa751945d246a17d37a0730b3152902bcb8b978b983647` |
| Additional unisons seal | `b49aa5456ed4b895185c6894397694512ba5f8b7c53afe48058904a4941abaeb` |
| Additional observations seal | `29dabb65b3803684d009c30a48c3d7ddccb31722f758ef0d014f2f636c9997a6` |
| Model bundle | `95c97431d9a7a555b855485ee4215e4159562d1d0119127e102543f7d9c7a83e` |
| Fit seal | `3ad148ad5406b4152f2a6ed6e0cc18c5ba7ab05282701c21fd6f1a0d08c0ecfb` |
