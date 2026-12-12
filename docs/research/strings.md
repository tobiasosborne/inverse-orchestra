# String quartet transcription · first experiment

> Historical run · [Study index](README.md) · Files under `outputs/`, `weights/` and `runs/` are local artifacts.

Three mono excerpts cover two works, each eight bars long. The two performances of Mozart’s *Dissonance* Quartet, K. 465, share the same target. The other work is the third movement of Beethoven’s Op. 18 No. 5. All are from Erika Rumbold and George Tzanetakis, [QuartSet v1](https://doi.org/10.5281/zenodo.15708701), adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The WAV files are unaltered archive members. Local modifications include newly inferred notation, edited phrasing, harmonic resynthesis, playback and analysis. See the [dataset paper](https://doi.org/10.5281/zenodo.17497288) and input manifest (`outputs/strings/selection.json`).

## What the tests showed

| Excerpt | First-pass correct written notes | First-pass predictions | Revised correct written notes | Separate grace notes |
|---|---:|---:|---:|---:|
| Mozart 1788-0, development | 20/99 | 99 | 99/99 | None |
| Mozart 1792-0, performance transfer | 0/99 | 102 | 99/99 | None |
| Beethoven 2482-0, different work | 0/73 | 74 | 73/73 | 6/6 |

For a written note, the instrument and numbered staff, exact pitch, measure index, rational beat position and duration must all agree. Tied continuations belong to one attack. Matching is one-to-one and the violin identities are never swapped for credit. The table applies to both the audio-only string model and the model supplied with two violins, viola and cello in an unordered list. Frozen scores (`outputs/strings/initial.json`) and development reruns (`outputs/strings/revised.json`) also include pitch-only staff-independent comparisons at the same written timings and results with barlines ignored.

**The frozen model failed the blind tests.** On the first Mozart performance, all 99 attacks were already at the correct absolute positions in musical time with the right pitches, durations and players. A 4/4 reading instead of 3/4 displaced the barlines. The other Mozart recording also confused the pulse level, produced extra attacks and inferred a second cello in the audio-only condition. The Beethoven pass missed notes sounding at the start of the clip and then lost the grid. Zero exact written matches does not mean zero pitches were heard.

The [predeclared protocol](../../benchmarks/README.md), frozen source hashes (`outputs/strings/frozen/freeze.json`), run manifest (`outputs/strings/frozen/predictions.json`) and all first predictions are preserved. The six first MusicXML outputs were hashed before opening any reference scores. Each run started a fresh process. Per-recording acoustic features were reused between the two modes. A third-party model's prior exposure to public repertoire cannot be excluded.

**The revised cases are development examples.** After reading the grades and references I changed the decoder. All 271 measured events, plus six graces, now pass both modes. The strict check also includes spelling, order and attachment of grace notes, meter, key signature, bar lengths, rests and no extra notes. Dynamics, slur endpoints, articulation, engraving choices, microtiming and exact waveform reproduction are outside that definition. The score for each revised WAV was identical between audio-only and roster runs. A new process with a renamed WAV and the pretrained weights, with no reference, feature cache, piece metadata or roster, reproduced each revised reading. This tests that inference is automatic. It does not undo the influence of benchmark-aware development.

| Revised marks | Matched dynamics and wedge starts | Matched slur endpoints | Matched articulation marks |
|---|---:|---:|---:|
| Mozart, each performance | 24/24 | 28/32 with 36 proposed | No marks required or proposed |
| Beethoven | 4/4 | 41/48 with 46 proposed | 26/26 |

These are comparisons of individual marks. Slur pairing and bow direction require player review. In Beethoven five rapid grace attacks were individually detected. The sixth was inferred from parallel movement plus harmonic evidence where a player shared a pitch with the viola. Its support is ambiguous in mono.

## Musical and acoustic model

- The acoustic front end uses [Dettato](https://github.com/kobimusic/dettato) and [Beat This!](https://github.com/CPJKU/beat_this). The new [player decoder](../../strings/players.py) is specialized for up to four mostly monophonic bowed string lines. It infers ensemble size from sustained polyphony and compares possible violin, viola and cello combinations with a soft prior favoring duplicated upper strings. It distinguishes a player's identity from the instrument family. Beam search permits silence, entries, crossing, overlapping unison detections and sustained notes. It cannot reliably count perfectly merged unisons or write double stops.
- Short windows of exposed harmonics yield player-specific spectral profiles, pitch spread, tuning, attack-to-sustain ratio and a vibrato proxy. The decoder scores the assignments again with these estimated profiles. In this experiment the refinement changed no final staff assignment in the revised examples. The gain from musician modeling remains unproven.
- The [revised acoustic pass](../../strings/revisit.py) tests leading silence on already-active clip edges, suppresses nested detections, looks for bow changes and recovers ornaments. The [pulse search](../../strings/rhythm.py) scores long runs of repeated bass pitches, subdivisions, regular downbeat peaks and bar phase. The [notation pass](../../strings/notation.py) estimates dynamic changes, suggests slurs and portato, and spells chromatic lines in context. The first-pass source remains available separately.
- [Harmonic reconstruction](../../strings/inverse.py) tracks partials on the original performance clock, then hill-climbs per-player gains against a sum of normalized waveform and spectral-magnitude squared errors. It uses measured phase and amplitude and is a diagnostic. The gains do not decide the score. The loss is nonzero and the estimated player audio can leak. The *Written score* listening mode independently renders MIDI using TimGM6mb. The MIDI file named Playback contains the principal event grid. Audition additionally realizes grace figures, borrowing time from the preceding note.
- The [independent grader](../../scripts/strings_grade.py) parses the selected files' monophonic [Humdrum kern](https://www.humdrum.org/rep/kern/) spines. It reopens the printed MusicXML, checks the MusicXML 4.0 schema, compares player parts and the concert score, and round-trips measured notes through MIDI. It does not warp a prediction to the reference.

Reproduction is documented in the [evaluation protocol](../evaluation.md).
