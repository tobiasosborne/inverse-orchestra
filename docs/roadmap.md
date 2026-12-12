# Research plan

**Long-term criterion.** Given a previously unseen orchestral recording, generate a playable conductor’s score and parts on one workstation. Measure the accuracy of individual written events, the coherence of the edition and the cost of the run. Mahler’s Second Symphony is the long-term integration case. It does not have a complete verified note-level answer key here.

## 1. Establish an instrument library

Start with two violins, viola, cello, oboe, clarinet, horn and trombone. Reuse an instrument family across players while giving every player a persistent identity.

- Define a common interface for pitch, onset, release, velocity, articulation and performance controls. Include sample rate, tuning reference, parameter units, model version and provenance.
- Establish an additive baseline from [harmonic profiles](../inverse/instruments.py). Measure exposure and uncertainty when another player shares a partial. Save shared parameters and recording-specific adjustments separately.
- Test transposition, unison, silence, crossed voices and repeated attacks using original synthetic signals. A saved state should replay deterministically within a reported tolerance.

**Progress.** The [eight-player control](player-library.md) renders a fixed phrase with interchangeable players and verifies exact replay. The remaining work is to estimate uncertain partials in real mixtures and share the player state with the transcription decoders.

The [violin transition study](research/transitions.md) holds the note bodies, accompaniment and room fixed. The [Bach follow-up](research/phrase.md) restored the average spread of transition levels. Individual performances varied much more than the model predicts. Next, fit a player’s preferred depth and frequency of bow changes from the first minute and predict them in a later passage. Compare the same gestures in two rooms to measure how much apparent articulation is due to the room.

## 2. Test adaptation on unheard music

**Hypothesis.** A compact per-player model fitted to one passage will improve staff assignment on a disjoint passage from the same recording.

1. Choose recordings and split by work and performer before examining results. Publish the selection criteria and file hashes where allowed.
2. Hold the acoustic note candidates fixed. Compare a shared model, one adapted to the target passage, one adapted to an unrelated recording and one with shuffled player identities.
3. Fit on exposed notes in the first passage. Freeze the adjustments. Predict the second passage, including notes in different registers and at different dynamic levels.
4. Report part-aware written-note F1, onset F1, player swaps, waveform and spectral errors, runtime and peak memory. Aggregate by work and show individual failures.

**Decision.** Promote adaptation only if it improves held-out score accuracy over the shared model and both controls. Retain the shared model when the adaptation is unsupported. Estimate the sensitivity to performer and microphone changes before expanding the library.

**Round 1.** The [frozen quartet panel](research/adaptation.md) failed the promotion criterion. Retain the shared model. Test several pulse scales, bar lengths and pickup positions before committing to a written grid. Check instrument transfer independently on isolated notes across registers.

**Duets.** [The original separation gain reversed](research/external-duet.md) on 22 additional recordings. [Separating key release from written duration](research/duet-cross.md) protects the score from one source of error. The [pulse reader](research/metre.md) needs competing opening phases, multiple tempo scales and meter changes. Keep absolute score positions in every transfer test. The next [piano experiment](research/hammer.md) should compare several simulated instruments and a recording-specific fit under matched training budgets.

## 3. Separate the room from the musicians

Fit a common room decay with source-dependent early reflections. Add microphone placement, gain, EQ, compression and bus effects one component at a time. Use [the existing console](../inverse/desk.py) and [recovery test](../inverse/recovery.py) as controls.

**Deliverable.** Recover known settings from a synthetic session and predict a held-out passage from a real session. Report parameter ambiguities. A close waveform fit alone does not establish that the microphone placement or individual instruments were recovered.

**Progress.** The [solo room study](research/layers.md) measured decay with a known probe and tested a music-only estimator on pauses. It kept the detector as the fallback when the fitted player disagreed. Next, estimate uncertainty in shared decay and section-specific early reflections on real ensembles. Check complete note edits against neighboring attacks before accepting them.

## 4. Close the score loop

Compare competing written hypotheses with the same renderer. Allow pitch, player, silence, doubling, release and barline changes. Limit each local optimization to a fixed compute budget so every hypothesis gets a comparable trial. Record rejected edits alongside accepted edits.

Test whether a musical editor can rank plausible pulse, phrase and bowing choices using the audio evidence. Preserve attack identities and keep proposed editorial changes reversible. Compare every version with the same [evaluation protocol](evaluation.md).

**Deliverable.** An uncertain passage can be auditioned with a different player, score reading or mix, with a record of what changed and why.

## 5. Scale to orchestral forces

| Repertoire | New difficulty | Evidence needed before scaling up |
| --- | --- | --- |
| Unfamiliar quartets | Similar timbres and crossings | Successful frozen runs on new works and performers |
| Piano and strings | Sustained polyphony and pedal | Independent instrumental parts despite overlapping harmonics |
| Chamber orchestra | Several players per line | Section size, unisons and divisi tested separately |
| Beethoven symphonies | Dense textures and variable recording conditions | Reproducible gains over the existing orchestral benchmark |
| Mahler II | Large forces, offstage sound, soloists and chorus | Printable parts, error maps and musician review by passage |

Use recordings for learning only under terms that permit that use. Keep the final test set out of the library, including recordings used to choose thresholds. Each benchmark becomes development material once its errors guide a change.
