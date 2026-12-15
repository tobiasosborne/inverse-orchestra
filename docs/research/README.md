# Experiment reports

[Project handoff](../../HANDOFF.md) · [Illustrated guide](../field-guide.html) · [Matched comparisons and prior work](frontier.md)

These are historical observations from local runs. Measurements describe the code, recordings and evaluation choices used at the time. See [getting started](../getting-started.md) and [evaluation](../evaluation.md) for shared setup. The studies below include experiment-specific commands. Local artifact paths are relative to the project root and are excluded from Git.

| Study | Question | Main observation |
| --- | --- | --- |
| [A quartet by ear](quartet-by-ear.md) | Why does a fitted quartet sound computer generated? | Its upper harmonics move together. Copying the real movement in made it much better, and at least one more ingredient is missing. |
| [The differentiable chain](../../chain/README.md) | Can an instrument model adapt to an unseen player from 16 seconds? | Harmonic error fell from 6.67 to 5.70 dB by adapting the Iowa bank. The same kind of model reaches 3.42 dB when fitted to the test passage itself. |
| [Public system comparisons](frontier.md) | Are the orchestral labels competitive? | On 32 Beethoven takes, section F1 at 50 ms reached 49.14% against 20.21% for Dettato and 21.64% for YourMT3+. On the published PHENICX test, pitch-onset F1 trailed Dettato by 6.79 points. |
| [The Tern, back to a score](tern.md) | Does teaching on synthetic music help transcribe a new piece? | Section and pitch F1 within 100 ms rose from 52.26% to 60.09% on four renders of one score. Both readers recovered 18 bars each time, with the right meter in one render. |
| [Repeated strokes](renewal.md) | Can a new bow stroke be heard within an apparent sustain? | The 105 additions gave 32 more hits, all on one Beethoven excerpt. Shifting the waveform features gave 37. |
| [Missing pitches or missing players?](section-headroom.md) | How many misses can the candidate pool explain? | Of 5,344 missed section attacks, 1,588 had no nearby pitch. Additional attack proposals from other performances reduced F1 at every tested budget. |
| [Play a MIDI file](play-midi.md) | Can the orchestra interpret a supplied score? | A concert-pitch MIDI bridge follows explicit tempo and gate events. The same 243-note miniature plays with four different sets of sounds. |
| [Instrument motion](part-motion.md) | Does following an instrument through recurring material help? | The single-recording F1 fell from 55.02% to 54.60%. Changing only the section labels yielded no net additional hits. |
| [Following both concerts](count-disputes.md) | Can audio alone locate changes in relative bar count? | The first Scherzo change spanned Amsterdam 4:31 to 5:11. Neither of the last two movements gave enough agreement to call a change. |
| [The Amsterdam book](festival.md) | What reaches a second full Mahler study? | 300 conductor pages, 110 parts and 71 minutes of readback. The issue's MIDI proxy gave 2.48% pooled elapsed pitch-onset F1. |
| [Scherzo print sample](scherzo-print.md) | Do the Andante notation changes recur in a separate print sample? | Zero exact matches for the original. Given the shorter unit, a different length treatment raised matches from 3 to 14 out of 176. |
| [Four lines in the finale](choir-read.md) | How much of the choir can a listener follow in context? | The four-line estimate reached 64.70% aligned pitch-set F1. Requiring the right voice too lowered F1 to 39.70%. |
| [Offline listening library](study-library.md) | How can musicians find the relevant performances and parts? | One local page links the score books, movement readbacks, original works and comparison tools. |
| [Can players teach the listener?](selfplay.md) | Does training on new synthetic performances help recover another composition? | Mean instrument and onset F1 rose from 46.81% to 48.36% across two rooms. Correct attack counts fell in both. |
| [A Lantern in the Reeds](visiting.md) | Can models fitted to an existing concert play an original piece? | Two portable sets of 22 controls played a new score without source audio. The shared studio adjustment explained much of the measured gain. |
| [Independent orchestral votes](corroboration.md) | Can extra performances supply missing instrumental evidence? | On eight exposed Beethoven excerpts, one, two and four recordings gave 55.02%, 56.14% and 57.08% section-aware attack F1. |
| [Hear the revised bass](andante-example.md) | What does the triplet correction sound like? | A level-matched ten-second comparison of the concert and two synthetic readings isolates a deliberately selected phrase. |
| [Revising the Andante](andante-reading.md) | How much reaches the printed score? | At an alternative clock, exact Amsterdam desk F1 reached 55.93% in 36 examined measures. All 67 hits gained from the key change came from one bass figure. |
| [Key and letter choices](orthography.md) | Can printed scores teach a listener to resolve enharmonic choices? | On disturbed string quartets, key signature agreement rose from 49.51% to 60.32%. Choosing a contextual letter had a separate effect on spelling. |
| [Simultaneous triplets and straight rhythms](subdivision.md) | Does a local subdivision fix a fast bass figure? | A DuPage draft recovered 34 more correct bass spans. All 34 used a different enharmonic spelling from the print. |
| [Written note lengths](gatescore.md) | Does a local release determine the written note? | On nine live movements the named-duration gain was small and uncertain. The strongest mean came from simulated quartet training. |
| [Returning phrases in a vocal work](song-clock-phrases.md) | Does a recurring phrase settle the bar count? | The prevailing-meter rule lifted exact vocal hits from zero to eight and four. Removing recurrence did not change those counts. |
| [Counting through a sung phrase](song-clock.md) | Can the singer disambiguate changing meter? | Both first readings still failed the exact printed-note test. On simulations the reader often found the downbeat without recovering its index. |
| [The same singer’s part in two concerts](bridge.md) | Does aligned vocal evidence travel? | Ordered pitch matches rose from 69 to 93 in DuPage and slipped from 114 to 111 in Amsterdam. The test ignores bar positions. |
| [Withheld waveform samples](phase-fit.md) | Does phase matter when predicting a missing block of actual sound? | Separate partial phases helped identify stable pitches. Most changes to a strong score were still the same as the detector’s choices. |
| [Editing from the acoustic residual](revision.md) | Does synthesizing neighbours help decide a missing note? | Average precision rose from 49.55% to 62.79% on 117 development opportunities. At matched edit counts the detector alone tied the calibrated system. |
| [Paired listening desk](duo-desk.md) | Where do the Andante readings disagree? | Four linked audio tracks let a listener switch performances and compare both drafts at matched times. |
| [Two performances](performances.md) | Can a second recording reveal a local miscount? | The two clocks diverged by twelve bars. Restricting edits to large differences raised a conditional Amsterdam sample grade from 22.09% to 27.23%. |
| [The 1951 Andante](andante-transfer.md) | Does the first orchestral clock transfer to a second recording? | The automatic unit was wrong. A predeclared shorter alternative reached 22.09% strict F1 in the reviewed cells. |
| [Eight new ensemble works](clock-transfer.md) | Was the first-count gain general? | On 21 complete recordings the new method regressed from 8.19% to 7.17% on exact pitch-onset F1. |
| [The first count](entrance.md) | Does an independent estimate of scale and origin help? | On the exposed wind quintets, exact elapsed pitch-onset F1 rose from 24.23% to 57.74%. Printed bar agreement did not follow. |
| [Live wind quintets](chamber-live.md) | Does the meter ranker transfer to nine new movements? | 84.71% acoustic pitch-onset F1. The new clock lowered exact elapsed onset F1 from 24.23% to 17.71%. |
| [Low strings](foundation.md) | Can a separate listener recover missing bass notes? | Combined cello and bass F1 rose from 61.67% to 64.22%, with fewer correct hits. Keep the existing detector. |
| [Local timing repairs](time-repair.md) | Can a brief tempo error displace an entire movement? | A first repair hurt Haydn. Two later changes raised elapsed pitch-onset F1 from 7.70% to 47.14% on sampled passages, with any printed-repeat comparison kept separate. |
| [Echo desk](echo-desk.md) | How can a musician check a disagreement in a reprise? | Listen to either performance at the same bar position and inspect the corresponding printed parts. |
| [Repeated phrases](reprise.md) | Can an unfolded score reveal its own repeats? | Two development hypotheses in Haydn span eight and 41 bars. Only about one fifth of the notes agree in desk, exact start and duration. |
| [Haydn transfer](classical.md) | Can the orchestra read a new complete movement? | The first reader recovered just 2 of 457 attacks with all written details in sampled part-and-measure cells. The performance contains repeated material. |
| [Still Water, First Light](cantabile.md) | Can a wordless singer and choir perform from controls alone? | A 292 kB instrument lowered harmonic-level error against a fixed vowel model on four of five held singers. |
| [Vocal listening desk](voice-desk.md) | What did the singer do before and after notation? | Switch at the same instant, isolate voice or accompaniment and inspect a lost opening attack. |
| [Urlicht in Amsterdam](urlicht.md) | Does a vocal melody transfer and reach the printed page? | 114 of 129 pitches recovered in order, but no exact written matches. The recovered solo and ensemble can be played from local models. |
| [Printed solo staff](urlicht-print.md) | How reliable is the separate Urlicht reference? | The proxy catches an accidental error and shortens 55 of 129 written note lengths. |
| [Operatic solo line](aria.md) | Can a model trained on baritones find an alto? | Combining pitch and instrumental evidence improved a DuPage vocal pitch proxy to 67.52% in IV. A single line loses much of the choir in V. |
| [Voice transfer checks](lied-sensitivity.md) | How much does accompanying piano or performer overlap matter? | Opposite-performer fits reached 75.64% pitch F1 on exposed material. Excluding unisons left a substantial advantage over smoothing. |
| [Winterreise](lied.md) | Can the reader follow an accompanied soloist on new songs? | 82.56% pitch F1 against 62.04% with smoothing, on seven held-out songs from the same two performers of each part. |
| [Singing over an orchestra](singing.md) | Does a dominant singer detector follow a real soloist? | 89.32% pitch F1 on held-out alto mixtures, with low recall in a separate *Urlicht* diagnostic. |
| [Meter ranking](metre-rank.md) | Do phrase boundaries, rests and note lengths identify the written unit? | On 17 exposed works with a roster, exact nominal span F1 increased from 5.31% to 34.48% during development. |
| [Orchestral colours](colours.md) | Can measured timpani, harp, piccolo and percussion replace synthetic defaults? | Held-out timpani spectra improved. Harp and piccolo results varied with register. |
| [Chamber transfer](chamber-transfer.md) | How well did the frozen reader work on unfamiliar pieces? | The audio-only grade was 85.54% for section-aware attacks and 4.55% on exact nominal written spans. |
| [Full study edition](symphony.md) | Can every movement be read, printed and played back? | Five drafts reached publication. Better attack identification on Beethoven did not reliably improve the written score. |
| [Mahler II baseline](mahler.md) | How far can a general decoder get? | A plausible full score still lost most written events on a separate Beethoven test. |
| [Synthetic training](simulation.md) | Can mixed virtual instruments improve identification? | Real attacks helped a simple classifier. Gains in the complete system were small. |
| [Inverse synthesis](inverse.md) | Can explicit instruments and a recording chain recreate a performance? | Flexible oscillators reduced reconstruction error. Performance fidelity and score fidelity diverged. |
| [Joint inference](joint.md) | Can the sound of an edit guide the score search? | Local waveform checks helped slightly. Pulse interpretation dominated written accuracy. |
| [Wind quartet pilot](chorale.md) | Can a constrained ensemble decoder resolve unisons? | A full development excerpt passed. New pieces revealed meter and timbre errors. |
| [Wind editions](wind.md) | Can those notes become playable parts? | The revised editions recovered the measured rhythms. Editorial choices still differed. |
| [String quartet study](strings.md) | Can we follow two players of the same instrument? | Transfer failed before refinement. The revised readings passed the structural test on these examples. |
| [Player adaptation](adaptation.md) | Does fitting a recording help on a different passage? | Harmonic predictions improved on ten completed excerpts. Written accuracy remained low. |
| [Oboe range and listening](oboe.md) | Does more capacity help on unheard notes? | A frequency-aware instrument predicted held-out pitches better than a table of recordings. |
| [Pitch decisions and room response](layers.md) | When should synthesis change a note? | Several checks limited the loss from a bad room calibration. The plain detector still led. |
| [Night Ferry](night-ferry.md) | Can the same instruments play an entirely new piece? | Eight models frozen before composition played all 517 attacks of an original miniature without access to the recordings. |
| [Quartet clocks](quartet-clock.md) | Can competing pulse paths survive new repertoire? | The primary system improved on seven of eight works. Global pitch and duration errors still defeated entire movements. |
| [Violin and piano](duet.md) | Can source separation recover both instruments at unisons? | Fusing two acoustic views raised player-aware onset F1 on all eight excerpts. Notation still failed. |
| [Violin follow-up](bow.md) | How much can a player carry over to new music? | Spectral prediction benefited from measured movement. The autonomous performance uses a learned response and a library of relative gestures. |
| [Between two notes](transitions.md) | Can a learned transition connect independently generated notes? | A shared transition and a contextual one both reduced level error. The contextual player retained more variation. |
| [Bowing across notes](phrase.md) | How much should each join vary? | Variation improved level forecasts on all three Bach works. Carrying state from the previous note added very little. |
| [Duet transfer](external-duet.md) | Does source separation help on another collection? | Native grouping beat Fusion across eight Beethoven sonatas on average. |
| [Key and bow releases](reattack.md) | Can note ends improve while preserving every attack? | Yes on both panels. Adding violin attacks also introduced false splits. |
| [Duet pulse](metre.md) | Can a reader recover written bars from performance timing? | Exact written F1 improved substantially on the exposed duet panel. External transfer was inconclusive. |
| [From a WAV to a duet](duet-cross.md) | Which timing estimate belongs on the page? | Better key releases helped performance MIDI. Passing those ends to the notation heuristic slightly reduced accuracy. |
| [Synthetic piano training](hammer.md) | Can a fitted piano help recognize keys in new music? | Pretraining hurt on unfamiliar instruments. Calibrating the analysis frequencies improved attack F1 on a further 20 works on average. |
| [The Turning Stair](library.md) | Can a compact instrument model play an unseen pitch? | Twelve instruments and four plucked variants rendered from learned parameters. Mean error fell on the primary external panel, with important exceptions among the strings. |
| [Performance clock](conductor.md) | How much does comparing pulse rates across phrases help? | On exposed recordings the result varied by ensemble. Short excerpt assumptions failed on longer performances. |
| [Beethoven written audit](beethoven-written.md) | Can a local match hide a missed bar? | All historical counts reproduced. Requiring the actual bar reduced the earlier score substantially. |
| [Mahler grader](mahler-reference-grader.md) | How do we check a partial written reference? | Assess complete, preselected part and measure cells. Retain instrument doublings and report coverage. |
| [Provenance](provenance.md) | Can we reproduce an older section model? | A CPU refit reproduced the stored model byte for byte from the original cached training evidence. |
| [Ensemble publishing](symphony-publish.md) | Can a single score support concert and transposed parts? | Independent readers check written spans, ties, players and tempo. |
| [Orchestral rendering](section-play.md) | How does an inferred score sound? | Individual simulated players can replay the score or the estimated performance timing. |
| [Expression](expression.md) | Which ensemble contours justify printed suggestions? | The sidecar makes every accepted level and hairpin auditable. |
| [Counterpoint](counterpoint.md) | Does the quartet follow-up generalize across excerpts? | One work accounted for much of the gain. Pooled agreement fell. |
| [Harmonic evidence](resonance.md) | Can the instrument bank identify pitches in a mixture? | Section assignments improved slightly on Beethoven, with no clear advantage for local calibration. |
| [Long-form pulse](longform.md) | Does the clock survive a full movement? | Recurring phrases helped some positions while the literal unit remained wrong. |
| [Andante audit](andante-audit.md) | How much does beat scaling explain? | The strict grade is zero. There is also local drift after a diagnostic change of scale. |
| [Printed beat units](denomination.md) | Can conventions resolve equivalent units? | A learned prior helped on songs, with uncertain transfer to quartets. |
| [Written values](values.md) | Can we infer duration independently of the observed release? | Short contacts improved while long notes regressed. |
| [Chamber grading](chamber-reference.md) | How much score information does the MIDI establish? | The performed and written references support different decisions. |
| [New orchestral attack reader](polyphony.md) | Does better timing help detect more notes? | Releases improved while section F1 on the historical passages fell. |
| [Chamber workflow](chamber.md) | Can a recording supply its own list of players? | One command estimates the ensemble, prints a study edition and synthesizes playback. |
| [Paired instrument training](portfolio.md) | What does a synthesized tone add? | Combining predictions helped slightly on development, with an inconclusive interval. |
| [Hearing unisons](beating.md) | Can one pitch reveal two players? | Phase and partial structure helped in ranking. Chorus and hidden octaves remain confounders. |
| [Chamber beat tracking](chamber-meter.md) | Can a first cue or held note move the bar grid? | Nominal bar and onset agreement improved markedly on the ten development examples. |
| [Movement evidence](orchestral-evidence.md) | Does moving a processing boundary change selected events? | The identity of each selected Movement II attack survived two tested block sizes. |
| [Studio calibration](acoustics.md) | Can a fitted hall and player controls transfer to another piece? | Synthetic rooms were recoverable with matched phase. Other halls fit the real concert about as well. |
| [Study desk](study-desk.md) | How can we inspect and hear the drafts? | Follow the printed pages and loop measures locally. |

The historical numbers are a starting point for the [next experiments](../roadmap.md). Use new material for claims about generalization.
