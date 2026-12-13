# The road to Mahler II

**The goal is to turn one concert recording of Mahler’s Second Symphony into a playable conductor’s score and individual parts on one workstation.** Our first complete Mahler target is **Movement II, Andante moderato**. Movement IV, *Urlicht*, gives us a shorter test of solo voice against an orchestra while the instrumental work proceeds.

The same research should give us a second capability. Learn the sound of the musicians and room from one recording, then have those musicians play a different score with no source audio at playback.

[Next experiments](docs/roadmap.md) · [Architecture](docs/architecture.md) · [Evaluation protocol](docs/evaluation.md) · [Results and reproductions](docs/research/README.md)

## Current result

The [first full study edition](docs/research/symphony.md) cleared the export tests for all five movements. Its [Movement II audit](docs/research/andante-audit.md) shows why the playable-movement milestone remains open. On the exposed Beethoven panel, section-aware onset F1 improved by 4.53 percentage points pooled while exact written F1 slipped by 0.22 points against the same notation reader. The [chamber trial](docs/research/chamber-transfer.md) separated player assignment from the clock choice on new music. The blind audio-only output reached 85.54% section-aware onset F1 and 4.55% exact nominal written span F1. Line continuity helped. Fitting each chair failed the [promotion criterion](benchmarks/chamber-decision.md). Prioritize the meter, opening position and duration bottlenecks while testing complete orchestral movements.

## What we can already do

We have [rendered all five movements](docs/research/mahler.md). The draft exposes the distance to a playable edition. On a separate Beethoven test the orchestral system scored 11.3% written-note F1 under the historical scoring rule. We still lack a complete, verified note-level answer key for Mahler II.

Two findings set the priorities.

- **Measure the recording.** On [20 previously unused solo piano works](docs/research/hammer.md#confirmation-on-fresh-works), calibrating the frequencies of a small detector raised attack F1 from 64.97% to 74.30%. Ten Beethoven recordings improved and eight of ten Bach recordings regressed. We need to learn when to trust an adjustment.
- **Keep several readings of musical time alive.** A better pulse reader raised exact written-note F1 from 2.80% to 39.92% on [previously examined duets](docs/research/metre.md). Transfer to another collection was inconclusive. An incorrect pickup can displace an entire movement even when most attacks are right.

## Start these experiments in parallel

| Work | Next experiment | Evidence to bring back |
| --- | --- | --- |
| Instrument laboratory | Extend violin and oboe models through the bowed strings, flute, clarinet, bassoon and brass. Generate exercises across registers, dynamics, articulations and transitions. | Held-out players and pitches, matched real-only training, blind auditions and reproducible performances of new scores. |
| Recording calibration | Estimate tuning, string stretch, decay and spectral response from exposed passages. Fit the shared room separately. | Predict a disjoint passage. Compare the shared model, the correct fit and a deliberately mismatched fit on identical note candidates. |
| Musical time | Track competing pulse rates, bar lengths and pickup positions across phrases. Allow fermatas, tempo resets and meter changes. | Exact written events, bar drift and duration errors on fresh works. Check whether a local error corrupts later bars. |
| Mahler evaluation | Use the opening low strings of I and the voice in IV as development cases. Prepare an independently checked grading sample for II spanning sparse and dense passages. | Frozen excerpt selection, reference coverage, an error map by staff and a reproducible baseline. Keep the final recording and grading material out of development. |

**First integration test.** On the same fresh chamber recordings, run the baseline, calibration alone, the new rhythm reader alone and both together. Save all four predictions before grading. This tells us which changes reach the page and whether they help each other. Keep acoustic releases and written lengths [separate](docs/research/duet-cross.md).

## How the orchestra should work

Maintain a written score and a separate account of how it was played. A proposed edit must be traceable from the engraved note through the performance controls to the audio it changes.

| Layer | What it explains |
| --- | --- |
| Instrument | Excitation, resonances, partials, tuning and decay |
| Player | Attack, bow or breath, articulation, vibrato and phrasing |
| Section | Desks, shared lines, timing differences, unisons and divisi |
| Conductor | Pulse, rubato, synchronization and large-scale dynamics |
| Environment | Source positions, early reflections and shared reverberation |
| Recording | Microphones, mixing, equalization and compression |
| Score | Voices, instrumentation, meter, written durations, spelling and expression |

Use small specialist networks to propose several readings. Render the disputed passage and its neighbors with physically informed synthesizers. Compare the waveform, spectrum and musical plausibility, then revise the score and performance controls. Give competing edits equal compute. Batch the renders on the GPU, cache unchanged material and revisit uncertain passages first.

Preserve alternatives when the audio cannot distinguish them. A lower reconstruction loss gives us a candidate to audition. Change the transcriber when the proposed method also improves held-out notation.

**Learn across performances.** On training works, fit several recordings jointly with one shared score and separate performers, conductors, halls and recording chains. Compare with independent fits at the same compute budget. An inner line masked in one performance may be exposed in another. Keep the primary evaluation strictly single-recording and report any roster-assisted or multi-recording run separately.

## Milestones

These are evidence requirements for claiming progress. Harder repertoire can supply development cases from the outset.

1. **A reusable ensemble.** Calibrate players from audio, freeze their parameters and perform an unfamiliar score. Verify that changing one player leaves the other dry parts intact. Measure what carries over to another register, work, performer and room.
2. **Chamber music.** Progress from violin and piano through piano trio, string quartet, wind quintet and mixed ensembles. Target **at least 90% exact written-note F1** averaged by work on a predeclared blind panel. Report complete movements, worst passages, unisons, crossings and meter failures separately.
3. **Orchestral sections.** Move from chamber orchestra through Mozart, Haydn, Beethoven, Schubert and Brahms. Distinguish a soloist, a section in unison, divided desks and different instruments doubling one line. Beat the frozen Beethoven baseline under the same rules, then validate a complete classical symphonic movement on fresh material.
4. **One playable Mahler movement.** Deliver all of II with a conductor’s score, transposed parts, editable MusicXML, playback and flagged uncertainties. Ask musicians to rehearse from the first edition. Record blocking errors and editing time before any corrections.
5. **The complete symphony.** Apply the same review to all five movements and their transitions. Resolve the forces unique to the finale and publish passage-level results alongside the aggregate.

| Mahler movement | Main challenge |
| --- | --- |
| I · Allegro maestoso | Rapid low strings, dense counterpoint and abrupt changes of texture |
| II · Andante moderato | Dance pulse, expressive timing, recurring material and string–wind exchanges |
| III · Scherzo | Continuous motion and interlocking inner voices |
| IV · Urlicht | Following a vocal soloist through overlapping orchestral lines |
| V · Finale | Soloists, chorus, organ, percussion, offstage forces and full orchestra |

## How we schedule the work

In roughly ten hours we ran experiments spanning synthesis, transcription and engraving. **Forecast one experiment cycle at a time.** Estimate time to the next decision from comparable runs, the longest chain of dependent work and the load on the shared GPU. Revisit the forecast after each cycle. The time it takes to test an idea is measurable. How many ideas it will take to solve the problem remains open.

- Run independent instrument fits, rhythm research, benchmark preparation and export checks concurrently. Give each experiment its own output directory. Schedule GPU-heavy runs around memory limits while CPU preparation and grading continue.
- Use a research lead for new hypotheses, ambiguous failures and integration. Once a workflow has a reproducible command, a known-good fixture and an automatic check, delegate repeated variants, data checks and regression runs to lower-cost agents. Escalate unexpected results with the smallest reproducible case.
- Record wall time, GPU time, peak memory and agent cost where available. Publish the decision, controls and reproducible commands at each tested milestone. Update this plan when evidence changes a priority.

## What counts as success

- **Scientific accuracy.** Keep references outside inference. Hash the first prediction before opening them. Match pitch, part, absolute bar, rational onset and written duration after joining ties. Count doublings separately. Report coverage, uncertainty and failures. Once a grade informs a change, label that material development.
- **Perceptual fidelity.** Blindly compare the recording with playback generated from the recovered score and fitted models. Report timing, waveform and spectral errors separately from listening preferences.
- **Professional utility.** Validate the printed score, individual parts, MusicXML and MIDI against the same note ledger. Measure rehearsal interruptions and the corrections musicians need. Identify editorial choices that cannot be uniquely recovered from audio.

The chamber target is an intermediate milestone. A high average can still hide an unusable part. The final test is whether musicians can rehearse the symphony from the delivered edition with minimal intervention.
