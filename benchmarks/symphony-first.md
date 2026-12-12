# First integration of the orchestral reader

## What counts as a prediction

Inputs are anonymous concert audio, the general orchestral section vocabulary and previously fitted models. The reader receives no work-specific instrument list, bar count, key, meter, reference MIDI, score or alignment. Keep the two violin desks separate where the audio supports them. Movement boundaries come from the supplied audio files. Supply human-facing titles, recording and movement credits only at publication.

Use the same [verified historical section model](../docs/research/provenance.md) for all approaches. The new classifiers train on BSED 01–10, always excluding all real takes of the current pair of excerpts from the first stage during fitting. This holds out passages, with possible shared symphonies. For grading, exclude training and calibration movements from the primary historical split. This is **development** on a corpus that has already been opened. We explored thresholds on it before freezing this trial. None of these comparisons is a fresh blind validation.

## Decisions for the first new scores

- **Single view.** The original orchestral attack detector, followed by the new clock and note allocator.
- **Joint.** Listen to the unmodified mixture, each distinct stereo channel and two speed changes (−2 and +2 semitones). Invert the shifts, gather nearby proposals, and estimate all section memberships independently. Use a weighted average of a gradient-boosted classifier (0.45), random forest (0.35) and the original pooled prior (0.20). Use a 0.25 threshold per section. Preserve separate acoustic colors without training labels through their detector scores. Suppress duplicates per instrument, retaining a coincident different section.
- **Desks.** The joint reader with an additional threshold of 0.30 to place two players from one section on the same pitch. This is an experimental control. The joint reader is the primary candidate.

Use the [conductor](conductor.md) and its second fitted model for all three readings. Assign desks using temporal continuity, register order and overlap. Interpret straight and ternary subdivisions separately. Keep every heard onset and release available after assigning written lengths. Check the effect of using the original and new attack lists with the *same* clock as a distinct diagnostic if needed.

Save MusicXML, a machine-readable ledger including the performance clock, MIDI and audit records, or a failure record for each arm. Seal audio, evidence, models, settings and predictions before grading. Inspect exported pitches, assignments, ties, meters and time maps. Never repair a score against a reference and present it as a new blind prediction.

## Evaluation

1. Reproduce the [historical Beethoven](../docs/research/beethoven-written.md) grade and calculate the primary new metric, exact written section F1 including absolute bar across the 32 old evaluation recordings. Also report player-aware pitch onset F1 within 100 ms, strict desk F1, per-passage failures and average by passage. Use pooled counts for comparison to the published historical numbers. Keep the first grade and its definition.
2. On the [DuPage performance](https://archive.org/details/dupageso-2004-05-22), seal Movement II before opening the independently assembled [local sample](../docs/research/mahler-reference-grader.md). Report uneven coverage, measure drift, and the difference between staff and section matches. Also check the complete movement against the historical pitch-activity proxy. Its alignment and loss of player identities limit interpretation. No score-specific fixes in the decoder.
3. Reserve the [1951 Concertgebouw performance directed by Otto Klemperer](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/) as a separate transfer experiment, subject to availability. Use the same movement uncut. Lock the final general settings independently before reading its audio, and keep the first output. This is a new recording of the same work. Treat all DuPage-informed choices as development. The catalogue lists CC BY-NC-SA 4.0. Keep recordings, answers, generated scores and parameter files local.
