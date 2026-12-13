# The road to Mahler II

**The goal is to turn one concert recording of Mahler’s Second Symphony into a playable conductor’s score and individual parts on one workstation.** Our first complete Mahler target is **Movement II, Andante moderato**. Movement IV, *Urlicht*, gives us a shorter test of solo voice against an orchestra while the instrumental work proceeds.

The same research should give us a second capability. Learn the sound of the musicians and room from one recording, then have those musicians play a different score with no source audio at playback.

[Next experiments](docs/roadmap.md) · [Architecture](docs/architecture.md) · [Evaluation protocol](docs/evaluation.md) · [Results and reproductions](docs/research/README.md)

## Current result

The [project handoff](HANDOFF.md) records the pause point, local editions
and next decisions. The [matched comparison](docs/research/frontier.md)
supports further work on section assignment. A higher section score
alone does not establish that the written rhythm or player parts improved.

We can engrave and replay every movement. A musician would still
need substantial corrections to rehearse one. In the [first complete
edition](docs/research/symphony.md) the second movement was read as
3/4. The print uses 3/8. This single difference rules out every
strict match even where the pitches and barlines agree. The [audit](docs/research/andante-audit.md)
covers only 342 attacks in 36 measures. It heavily weights a repeated
double-bass figure.

The [new-composition experiment](docs/research/visiting.md) reached a
different milestone. A wordless singer and instrumental models can play
an original score using compact settings fitted to two real concerts.
The shared controls explain much of the gain. Distinguishing a player's
choices from the acoustics of the recording remains open.

The [Amsterdam draft](docs/research/festival.md) completes a second
concert. The [conditional Andante revision](docs/research/andante-reading.md)
reached 191 exact matches in the reviewed sample, with a large gain
from one bass line. The [new Scherzo sample](docs/research/scherzo-print.md)
gave the shorter-unit revision 14 exact hits out of 176, all strings.
The original readings of both movements scored zero against the print.
The next high-value tests are cumulative timing and internal voices,
particularly in winds and brass.

The [controlled return trip](docs/research/tern.md) exposed a different
failure on a new composition. A listener taught on synthetic performances
recovered far more of the harp while losing most cello and horn attacks.
Test a specialist that can defer to another reader for the rest of the
orchestra. Verify it on new compositions, including music without a harp.

## What we can already do

| Strand | Completed evidence | Remaining limitation |
| --- | --- | --- |
| Instruments | [Twelve orchestral instruments and four plucked variants](docs/research/library.md), [additional colours](docs/research/colours.md), [vowel and choir models](docs/research/cantabile.md) | Sparse pitch coverage, missing articulations and limited independent player tests |
| Performed notes | [85.54% audio-only section and attack F1](docs/research/chamber-transfer.md) on new chamber mixtures | Only 4.55% exact written span F1 on nominal MIDI bars in the same comparison |
| Musical time | [Twelve-bar disagreement](docs/research/performances.md) found across two conductors, [repeated phrases](docs/research/reprise.md) identified in a long Haydn recording | [Two attempts at live transfer](docs/research/clock-transfer.md) failed to justify a new clock |
| Synthesis in the search | [Literal sample prediction](docs/research/phase-fit.md) helped on short pitch decisions | Natural score changes rarely improved on the detector at equal edit budgets |
| Voice | [Solo](docs/research/urlicht.md) and [choral](docs/research/choir-read.md) pitch tracking in concerts | Voice identity, unisons, sung text and written meter remain uncertain |
| Presentation | [Reproducible local transcription](docs/workbench.md), verified parts, [listening library](docs/research/study-library.md) | No rehearsal or independent human edition review yet |

## Start these experiments in parallel

1. **Resolve time before length.** On new complete recordings, measure
   the beat count and the phase of each passage. Publish literal elapsed
   coordinates and an origin-centered comparison declared in advance.
   Diagnose repeats, pickups and internal count changes separately.
   Track [simultaneous subdivisions](docs/research/subdivision.md) and
   [voice-local values](docs/research/gatescore.md) only after locating
   the pulse.
2. **Listen for missing parts.** The [capacity audit](docs/research/section-headroom.md)
   separated absent pitches from missed assignments. Transferring extra
   attacks from another recording reduced F1. Test independent evidence
   for quiet winds and brass at pitches already heard in the strings.
   Count correct additions and losses separately. Hold out works and
   players together whenever the sources allow it.
3. **Teach by playing.** Estimate register, transitions, articulation and
   room settings separately. Render unrelated teaching scores. Check
   [a different original score](benchmarks/selfplay.md) under matched
   and mismatched rooms. Require an improvement in live music before
   changing the production listener.
4. **Test what reaches the stand.** Separate pitch, desk, bar, signature,
   duration and [spelling](docs/research/orthography.md) errors. Expand
   print coverage beyond repeated strings. Use the [predeclared Scherzo
   sample](benchmarks/scherzo-print.md) and mark every unresolved cell.
   Keep the final orchestral evaluation recording out of development.

**Next integration decision.** Freeze all candidate timing and naming
choices together. Compare them on one new work with one fixed hearing
and independently prepared notation, including a reading without edits.
Keep the tests of multiple recordings and supplied performers separate.
Do not promote a rule that improves the pitch proxy but loses printed
notes, or a gain attributable to only one repeated figure.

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
