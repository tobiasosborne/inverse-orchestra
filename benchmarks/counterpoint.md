# Quartet integration test · previously excluded passages

Do recording calibration and a new reading of musical time help the same written score? The [quartet clock study](quartet_clock.md) deliberately avoided excerpts whose catalogue entries indicated chords or a clef change. This study reserves that entire remaining stratum, including difficult textures. It tests **new excerpts from familiar works**. Earlier clips from the same movements, players and recordings may have informed the models. The primary evidence for new-work transfer must come from a different panel.

## Information boundary

Use the exact [QuartSet v1](https://doi.org/10.5281/zenodo.15708701) archive and catalogue from the previous study, by Erika Rumbold and George Tzanetakis ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The catalogue and an audio-only inventory gave 246 clips, 234 distinct WAV digests and 20 catalogue works. No digest appeared in the previous 314 examples or earlier adaptation or string caches. Keep every clip in this stratum. Do not open their Humdrum files until all four outputs and failure records are sealed. The archive is local. Membership in a sealed evaluation panel is enforced by the research scripts and working procedure.

Give the decoders the anonymous waveform or acoustic observations from it, and the same unordered roster of two violins, a viola and a cello. Do not pass archive IDs, work or musician names, durations from a catalogue, flags, time signatures, keys, measure counts, reference notes or evidence from a different clip in this panel. Compute acoustic caches once. Develop and compare methods using the already opened quartet material, keeping works together in any internal split. Freeze model choices, configuration, source files and the inputs before the new predictions. Record the first attempt, including failures, by its hash. Keep the exposed panel separate from the archived [older results](../docs/research/quartet-clock.md).

## Four readings

1. **Linked** uses the previously selected quartet clock and voice decoder.
2. **Calibration** adjusts the acoustic evidence from the recording with the original rhythm reader.
3. **Rhythm** reads the original evidence with the new rhythm choice.
4. **Both** applies both changes. This is the primary candidate, chosen before scoring.

All four predictions must be exported as MusicXML and checked against the same note ledger. Count missing or invalid predictions as empty. Report any reference parsing failures explicitly. If a reader needs repair, leave predictions fixed. The primary outcome is the change from Linked to Both in exact written-note F1. Match player identity, pitch, measure index, exact rational onset and duration after joining sound-continuing ties. Every event may match at most once. No part permutation, tempo rescaling, transposition or pickup correction against the answers. Also report attacks without duration, agreement on meter and measure lengths, and the effect of duplicated audio.

Average clips within a work and then give each work equal weight. Estimate a paired 95% work bootstrap interval using 20,000 draws and seed 6251. Report the two individual changes and the interaction. Treat any positive result as evidence on this stratum only. No automatic change to the default reader on the strength of this panel alone.
