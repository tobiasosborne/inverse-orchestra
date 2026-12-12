# Architecture

The project maintains two linked descriptions of a performance. One says **what a player should read**. The other says **how that player sounded on this recording**. A change to either description can alter the reconstructed waveform.

## Current implementation

```mermaid
flowchart TD
    A[Mixed audio] --> B[Acoustic evidence and beat estimates]
    B --> C[Player assignments and rhythm hypotheses]
    C --> D[Written score]
    D --> E[Engraved score, parts and playback]
    D --> F[Performance controls and synthesis]
    F --> G[Waveform and spectral errors]
    A --> G
    G -->|Joint search only| C
    E --> H[Offline score grader]
    I[Reference score] --> H
```

The branches share code but run as different experiments. The complete feedback loop exists in the joint search. The string reconstruction is a diagnostic. Its final gain optimizer cannot change the notation.

### 1. Listen

[Listener](../orchestra/listen.py) runs Dettato and Beat This! on the mixed recording. It retains candidate attacks, releases, competing instrument probabilities, embeddings, tuning and pulse evidence. File hashes identify cached observations. Invalidate the cache when changing weights or preprocessing.

### 2. Follow the players

[Chorale decoding](../orchestra/chorale.py) fits a comparatively regular set of ordered monophonic lines. [String decoding](../strings/players.py) distinguishes several players of the same instrument. Its beam search remembers each player’s last attack through silence, and allows voice crossings. Short windows of exposed harmonics yield estimates of tuning, spectral shape, vibrato and attack.

The [general chamber reader](../experiments/chamber/read.py) adds pitch-dependent player profiles to a search over simultaneous lines. Its inventory stage can estimate the roster or take one from a caller. The application stores each selected observation, including its performed interval, in a [shared score](../symphony/score.py). [Ordered placement](../symphony/placement.py) gives each written note a reference to its original attack. A same-key conflict that cannot fit on the chosen grid remains in the audit.

For the larger orchestral baseline, [section classification](../orchestra/evidence.py) and [voice allocation](../orchestra/notation.py) work at section level. A section is not an individual musician. That distinction matters for divisi and unisons.

### 3. Decide what to write

[Event](../orchestra/evidence.py) carries performance time and pitch. [Grid](../orchestra/pulse.py) relates musical ticks to recording seconds. [Score and Chord](../orchestra/notation.py) describe parts and written spans. [Interpretation](../orchestra/interpret.py) tests pulse levels, meter, phrase boundaries, releases and repeated figures. [Edition](../edition/notation.py) shares rhythmic decisions between MusicXML and LilyPond. Separate checks read the exported files back and compare the recovered events.

[The symphonic edition](../symphony/engraving/) reads integer ticks at 24 per quarter note. It exports a concert score, transposed parts and separate performance and score MIDI. Independent readers join ties and check pitches, bar spans and voices. A score-bound [editorial plan](../symphony/expression/) can add suggestions to the printed pages without changing the sealed attacks.

### 4. Render and compare

- [Section playback](../symphony/performance/) expands written desks to individual musicians. Readback follows the score clock, while performance mode schedules the selected attacks by their estimated sounding times.

- [The additive library](../inverse/ensemble.py) keeps family profiles, player controls and performed note events separate. [The substitution experiment](player-library.md) tests this boundary.
- [Instrument templates](../inverse/instruments.py) estimate harmonic envelopes for attack and sustain, conditioned on pitch and velocity.
- [Waveform reconstruction](../inverse/wave.py) optimizes oscillator controls against samples and several Fourier resolutions. [The mixing desk](../inverse/desk.py) models gain, filtering, dynamics, effects and sends.
- [Score proposals](../joint/score.py) and [native search](../joint/infer.cpp) compare alternative pitches, times, parts and omissions. [PCM evaluation](../joint/pcm.hpp) tests proposed changes against the waveform.
- [String reconstruction](../strings/inverse.py) borrows phase and envelope information from the observed mixture. Independent playback of the written notes is a stronger check of what the notation itself explains.

### 5. Check whether an edit survives model disagreement

The [experimental oboe decoder](../experiments/layers.py) keeps the detector hypothesis and records why competing pitches pass or fail. It separates likely capture noise once before inference. It tests a shared instrument, a fitted player and a fixed room response against the same evidence. Poor room calibration cannot revise the instrument or the performance target. A synthesis proposal needs acoustic, periodic and temporal support before it can change a pitch. The [first test](research/layers.md) found that these checks reduced the damage from a wrong room model. The acoustic detector remains the preferred baseline. This experiment runs separately from the ensemble decoders.

## Boundary between reusable and fitted state

The following separation is the intended design for the next experiments. The current modules implement pieces of it.

| State | Shared across recordings | Specific to a take |
| --- | --- | --- |
| Instrument | Response versus pitch, dynamic and articulation | Constrained changes in resonance and attack |
| Musician | Distributions of tuning, bow or breath behavior | Individual timing, vibrato and expression |
| Section | Model of correlated players | Size, seating, tuning spread and synchrony |
| Room | Families of early reflections and decay | Source position, microphone responses and common room parameters |
| Production | Differentiable processor families | Routing, gain, equalization and dynamics |

Keep the score editable and the adaptation inspectable. A fitted room response should not have enough freedom to synthesize a missing melody. Any improvement in reconstruction must be reported alongside an independent measure of transcription quality.
