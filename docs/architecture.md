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

The [workbench](workbench.md) is the user-facing path. The default
orchestral reader follows [Movement](../symphony/movement.py) through
the [typed score](../symphony/score.py), publication and readback.
An editorial alternative always starts from a saved hearing. The
[repository of trials](research/README.md) records which experimental
readers changed a score, which only measured it and which failed.

### 1. Listen

[Listener](../orchestra/listen.py) runs Dettato and Beat This! on the mixed recording. It retains candidate attacks, releases, competing instrument probabilities, embeddings, tuning and pulse evidence. The orchestral [acoustic views](../experiments/sections/views.py) combine a downmix, available stereo channels and playback-speed variations. The cache binds audio and producer fingerprints to the arrays. [The orchestral adapter](../experiments/orchestral_evidence/listen.py) rechecks their content before use.

### 2. Follow the players

[Chorale decoding](../orchestra/chorale.py) fits a comparatively regular set of ordered monophonic lines. [String decoding](../strings/players.py) distinguishes several players of the same instrument. Its beam search remembers each player’s last attack through silence, and allows voice crossings. Short windows of exposed harmonics yield estimates of tuning, spectral shape, vibrato and attack.

The [general chamber reader](../experiments/chamber/read.py) adds pitch-dependent player profiles to a search over simultaneous lines. Its inventory stage can estimate the roster or take one from a caller. The application stores each selected observation, including its performed interval, in a [shared score](../symphony/score.py). [Ordered placement](../symphony/placement.py) gives each written note a reference to its original attack. A same-key conflict that cannot fit on the chosen grid remains in the audit.

The [orchestral section classifier](../experiments/sections/detect.py)
can give several sections a common pitch and onset. Identifying a
specific musician at a unison requires additional evidence. The
[capacity audit](research/section-headroom.md) separates unavailable
pitches, competing copies and assignment errors. An optional
[multi-performance experiment](research/corroboration.md) uses other
recordings of the work. Its performance estimates have a different
input budget from the single-waveform reader.

### 3. Decide what to write

In the current reader, a [clock](../experiments/conductor/clock.py)
maps recording seconds to rational musical positions. A performance
attack owns pitch, chair, loudness and sounding interval. A written
note references an attack and stores its own ticks and voice. It
can also specify an explicit concert spelling. The
[Andante revision](research/andante-reading.md) illustrates how key,
spelling, pulse phase and written duration can change independently.
Older experiments use [Grid](../orchestra/pulse.py) and
[Chord](../orchestra/notation.py) with their own export conventions.

[The symphonic edition](../symphony/engraving/) reads integer ticks at 24 per quarter note. It exports a concert score, transposed parts and separate performance and score MIDI. Independent readers join ties and check pitches, bar spans and voices. A score-bound [editorial plan](../symphony/expression/) can add suggestions to the printed pages without changing the sealed attacks.

### 4. Render and compare

- [Supplied MIDI](research/play-midi.md) enters through a separate
  scheduling path. The player decodes tempo, gates, section assignments
  and controls and can apply a [fitted profile](research/visiting.md).
  When testing transcription of a synthetic piece, mount only a waveform
  and the reader's dependencies. Keep MIDI and renderer receipts with
  the grader.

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
